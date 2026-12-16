#!/usr/bin/env python3
"""Standalone Colab L4/A100 transfer worker (stdlib bootstrap, HF_TOKEN preferred).

Locally --make-code-bundle PATH packages code, frozen OOD corpus, splits and
vocabulary. Upload PATH and PATH.sha256 to the bucket at --code-bundle-path
and its .sha256 sibling. Run this file alone remotely with a fresh --root.
Use the same run tag for both GPUs; the second worker also summarizes its peer.
"""
import argparse
import base64
import gzip
import hashlib
import importlib.util
import io
import json
import math
import os
from pathlib import Path
import re
import shutil
import statistics
import subprocess
import sys
import tarfile
import time

CORPUS = 'runs/phase3/corpus_360'
OOD = 'runs/phase3/ood_transfer_60.json'
VOCAB = 'configs/v3_action_vocab.json'
SEARCH = 'envs/tinygrad_rsi/zero_ast_search.py'
BUNDLE = 'v3/v3_zero_ast_transfer_bundle.tar.gz'
GPUS = ('l4', 'a100')


def sha(path):
  with path.open('rb') as f: return hashlib.file_digest(f, 'sha256').hexdigest()


def kernel_ids(lab):
  keys = [r['kernel_hash'] for r in json.loads((lab/OOD).read_text())['kernels']]
  index = json.loads((lab/CORPUS/'index.json').read_text())['kernels']
  have = {r['kernel_hash'] for r in index if (lab/CORPUS/r['ast_file']).is_file()}
  if len(keys) != 60 or len(set(keys)) != 60 or not set(keys) <= have:
    raise ValueError('expected exactly 60 unique OOD kernels covered by corpus_360')
  return keys


def bundle(path):
  lab = Path(__file__).resolve().parents[1]
  kernel_ids(lab)
  files = [lab/f for f in (SEARCH, OOD, VOCAB, 'data/splits.json', 'configs/target_pin.toml',
           'envs/__init__.py', 'scripts/__init__.py', 'scripts/gpu_guard.py',
           'scripts/colab_v2_selective_worker.py', 'scripts/colab_v2_multistep_worker.py')]
  files += [lab/'envs/tinygrad_rsi'/f for f in ('__init__.py', 'canonicalize.py', 'tg_worker.py', 'jepa_search.py', 'workloads.py')]
  files += [Path(__file__).resolve(), *lab.glob('models/*.py'), lab/CORPUS/'index.json', *lab.glob(CORPUS+'/*.pkl')]
  path.parent.mkdir(parents=True, exist_ok=True)
  buf = io.BytesIO()
  with gzip.GzipFile(filename='', mode='wb', fileobj=buf, mtime=0) as gz:
    with tarfile.open(fileobj=gz, mode='w') as tf:
      for f in sorted(files):
        data = f.read_bytes()
        info = tarfile.TarInfo('src/'+f.relative_to(lab).as_posix())
        info.size = len(data)
        tf.addfile(info, io.BytesIO(data))
  path.write_bytes(buf.getvalue())
  digest = sha(path)
  Path(str(path)+'.sha256').write_text(f'{digest}  {path.name}\n')
  return dict(bundle=str(path), sha256=digest, n_files=len(files))


def build_plan(a):
  tag = a.gpu_tag
  common = ['.venv/bin/python', SEARCH, '--device', 'cuda', '--checkpoint', 'axis_jepa.pt', '--vocab', VOCAB,
            '--kernels', OOD, '--corpus', CORPUS, '--beam4-cache', f'beam4_cache_{tag}.json',
            '--beam-width', '24', '--horizon', '4', '--branch-factor', '24', '--alpha-legal', '0.25',
            '--min-legal-prob', '0.15', '--replay-buffer', '64', '--compile-workers', '8', '--top-k', '2']
  selective = ['--seed-root-legal', '--selective-mode', 'expand_k', '--selective-expand-k', '6', '--selective-q-val', '0.90']
  selective += ['--tau-val', str(a.tau_val)] if a.tau_val is not None else ['--val-lance', 'data/traces.lance']
  runs = []
  for name, flags in [('axis_zero_ast_k2', ['--seed-root-legal']), ('axis_zero_ast_sel_k2_k6', selective),
                      ('axis_pure_zero_ast_k2', ['--pure-zero-ast'])]:
    runs.append(dict(name=name, cmd=common+flags+['--out-dir', 'out', '--out-file', name+'.json']))
  return dict(plan_only=a.plan_only, gpu_tag=tag, run_tag=a.run_tag, n_runs=len(runs), runs=runs,
              bucket_dest=f'{a.bucket}/v3/{a.run_tag}/{tag}', checkpoint_path=a.checkpoint_path,
              code_bundle_path=a.code_bundle_path, bundled_inputs=[CORPUS, OOD, VOCAB, 'data/splits.json'],
              beam4_cache=f'phase3/{tag}/beam4_cache_{tag}.json', kernels=60,
              val_lance='traces.lance' if a.tau_val is None else None, tau_val=a.tau_val)


def summarize(doc, keys):
  rows = doc['kernels']
  if (doc.get('errors') or [r['kernel_hash'] for r in rows] != keys or
      not all(r['beam4_cached'] and r['beam4_wall_s'] > 0 for r in rows)):
    raise ValueError('incomplete or invalid transfer results')
  # Reject any kernel whose heuristic or selected candidate suffered >3% clock drift.
  def drifted_selected(r):
    if r.get('drift_rejected'): return True
    if not r.get('fallback_heuristic') and r.get('selected_replay'):
      for t in r.get('timed') or []:
        if t.get('replay') == r.get('selected_replay') and t.get('drift_rejected'): return True
    return False
  clean = [r for r in rows if r['valid'] and not drifted_selected(r)]
  if not clean: raise ValueError('no drift-free valid transfer results')
  n_drift_timed = sum(1 for r in rows for t in r.get('timed') or [] if t.get('drift_rejected') or t.get('reason') == 'clock_drift')
  n_drift_selected = sum(1 for r in rows if r.get('valid') and drifted_selected(r))
  n_drift_invalidated = sum(1 for r in rows if not r.get('valid') and r.get('drift_rejected'))
  b4 = [r['beam4_best_us']/r['method_best_us'] for r in clean if r['beam4_valid']]
  wall = sum(r['method_wall_s'] for r in rows)
  beam_wall = sum(r['beam4_wall_s'] for r in rows)
  # Gate-3 bad-candidate definition (v21_summary): slower among num-ok, drift-free timings.
  bad = [t['us'] > r['heuristic_us'] for r in clean for t in r['timed']
         if t.get('us') is not None and math.isfinite(t['us']) and not t.get('drift_rejected') and
         not any(s in (t.get('reason') or '') for s in ('numerical', 'compile', 'error', 'clock_drift'))]
  return dict(kernels=len(rows), n_valid=len(clean),
              geomean_speedup_vs_heuristic=statistics.geometric_mean(r['speedup_vs_heuristic'] for r in clean),
              pct_of_beam4=100*statistics.geometric_mean(b4) if b4 else None, n_beam4_valid=len(b4),
              wall_s=wall, beam4_wall_s=beam_wall, wall_pct_of_beam4=100*wall/beam_wall,
              bad_cand_rate=sum(bad)/len(bad) if bad else None, bad_cand_count=sum(bad), bad_cand_denominator=len(bad),
              n_drift_rejected_timed=n_drift_timed, n_drift_rejected_selected=n_drift_selected,
              n_drift_rejected_invalidated=n_drift_invalidated,
              replay_legal_rate=statistics.fmean(r['replay_legal_rate'] for r in rows),
              mean_latent_beam_gpu_s=statistics.fmean(r['latent_beam_gpu_s'] for r in rows), selective=doc.get('selective'))


def provisioner(lab, name):
  spec = importlib.util.spec_from_file_location(name, lab/'scripts'/(name+'.py'))
  module = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(module)
  return module


def execute(a, plan, token):
  root = a.root.resolve()
  if root.exists() and any(root.iterdir()): raise ValueError('use a fresh --root')
  root.mkdir(parents=True, exist_ok=True)
  lab = root/'src'
  env = dict(os.environ, PYTHONUNBUFFERED='1', PYTHONNOUSERSITE='1', OMP_NUM_THREADS='4')
  for k in ('HF_TOKEN', 'PYTHONPATH', 'VIRTUAL_ENV'): env.pop(k, None)
  if not shutil.which('uv'):
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'uv'], env=env, check=True)
  hf = ['uv', 'tool', 'run', '--from', 'huggingface_hub>=2.7', 'hf', 'buckets']
  def transfer(op, src, dst, required=True):
    # The token never enters argv, GPU/provisioning children, or streamed output.
    return subprocess.run([*hf, op, src, dst], env=dict(env, HF_TOKEN=token), check=required,
                          stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=1800).returncode == 0
  archive = root/'transfer.tar.gz'
  for suffix in ('', '.sha256'):
    transfer('cp', f'{a.bucket}/{a.code_bundle_path}{suffix}', str(archive)+suffix)
  digest = sha(archive)
  if digest != Path(str(archive)+'.sha256').read_text().split()[0]: raise ValueError('bundle checksum mismatch')
  with tarfile.open(archive) as tf: tf.extractall(root, filter='data')
  keys = kernel_ids(lab)
  v2 = provisioner(lab, 'colab_v2_selective_worker')
  v2.SECRETS.extend([token, base64.b64encode(token.encode()).decode()])
  gpu = v2.detect_gpu()
  if v2.tag_from_name(gpu['name']) != a.gpu_tag: raise ValueError('GPU does not match BEAM cache tag')
  uv = v2.ensure_base_tools(env)['uv_path']
  tg = v2.provision_tinygrad(root, uv, env)
  # Selective v2 used CPU torch. Use the CUDA provisioner shared with Stage 2 instead.
  train = provisioner(lab, 'colab_v2_multistep_worker')
  train.SECRETS.extend(v2.SECRETS)
  train.JEPA_DEPS = v2.JEPA_DEPS
  ml = train.provision_jepa(root, uv, env)
  if not ml['versions']['cuda']: raise RuntimeError('lab torch has no CUDA runtime')
  cache = lab/Path(plan['beam4_cache']).name
  transfer('cp', f"{a.bucket}/{plan['beam4_cache']}", cache)
  if v2.beam4_coverage(cache, keys).get('covered') != 60: raise ValueError('incomplete BEAM=4 cache')
  transfer('cp', f'{a.bucket}/{a.checkpoint_path}', lab/'axis_jepa.pt')
  if plan['val_lance']: transfer('sync', a.bucket+'/traces.lance', lab/'data/traces.lance')
  cuda = next((p for p in ('/usr/local/cuda', '/opt/cuda') if Path(p).exists()), None)
  if not cuda: raise RuntimeError('Colab CUDA toolkit missing')
  env.update(IN_NIX_SHELL='colab-ubuntu', CUDA_PATH=cuda, CC='clang', DEV='CUDA',
             GPU_GUARD_ALLOW_NO_PERSIST='1', GPU_GUARD_ALLOW_NAMES='python,python3,python3.12',
             LD_LIBRARY_PATH=':'.join(filter(None, ['/usr/lib64-nvidia', cuda+'/lib64', env.get('LD_LIBRARY_PATH')])))
  out = lab/'out'
  out.mkdir()
  dest = plan['bucket_dest']
  summary = dict(gpu_tag=a.gpu_tag, gpu=gpu, run_tag=a.run_tag, checkpoint_sha256=sha(lab/'axis_jepa.pt'),
                 checkpoint_path=a.checkpoint_path, beam4_cache_sha256=sha(cache),
                 bundle_sha256=digest, tinygrad_sha=tg['head'], versions=ml['versions'], tau_val=a.tau_val,
                 guard_relaxations=dict(GPU_GUARD_ALLOW_NO_PERSIST='1', GPU_GUARD_ALLOW_NAMES='python,python3,python3.12'),
                 methods={})
  def write(name, data):
    (out/name).write_text(json.dumps(v2.redact(data), indent=2, allow_nan=False)+'\n')
  for run in plan['runs']:
    if summary['methods']:
      # Wait for passive-cooled datacenter GPUs (e.g. L4) to cool below 60C between runs (strict <= 80C guard intact).
      t_cool = time.monotonic()
      while time.monotonic() - t_cool < 180:
        try:
          if float(v2.detect_gpu().get('temperature.gpu', 0)) <= 60.0: break
        except Exception: break
        time.sleep(5)
    print('starting', run['name'], flush=True)
    rc = v2.sh(run['cmd'], cwd=lab, env=env, timeout=a.timeout, check=False)
    path = out/(run['name']+'.json')
    if path.is_file(): path.write_text(v2.scrub(path.read_text()))
    if rc:
      transfer('sync', out, dest)
      raise RuntimeError(f"{run['name']} failed ({rc})")
    doc = json.loads(path.read_text())
    summary['methods'][run['name']] = summarize(doc, keys)
    write('transfer_summary.json', summary)
    transfer('sync', out, dest)
  combined = {a.gpu_tag: summary}
  peer = next(g for g in GPUS if g != a.gpu_tag)
  if transfer('cp', f'{a.bucket}/v3/{a.run_tag}/{peer}/transfer_summary.json', root/'peer.json', required=False):
    other = json.loads((root/'peer.json').read_text())
    if (other['gpu_tag'] == peer and other['methods'].keys() == summary['methods'].keys() and
        all(other[k] == summary[k] for k in ('checkpoint_sha256', 'bundle_sha256', 'tau_val', 'run_tag'))):
      combined[peer] = other
  write('cross_gpu_transfer.json', dict(complete=len(combined)==2, gpus=combined))
  transfer('sync', out, dest)
  return summary


def main(argv=None):
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument('--plan-only', action='store_true')
  p.add_argument('--make-code-bundle', type=Path)
  p.add_argument('--code-bundle-path', default=BUNDLE)
  p.add_argument('--gpu-tag', choices=GPUS, default='l4')
  p.add_argument('--bucket', default=os.environ.get('TINY_RSI_HF_BUCKET', 'hf://buckets/your-org/tiny-rsi-traces'))
  p.add_argument('--checkpoint-path', default='v3/stage2_v1/finetune_s42/axis_jepa.pt')
  p.add_argument('--run-tag', default='stage3_transfer')
  p.add_argument('--root', type=Path, default=Path('/tmp/tiny-rsi-v3-transfer'))
  p.add_argument('--hf-token')
  p.add_argument('--tau-val', type=float)
  p.add_argument('--timeout', type=int, default=7200)
  a = p.parse_args(argv)
  a.bucket = a.bucket.rstrip('/')
  if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._-]*', a.run_tag): p.error('invalid run tag')
  if a.tau_val is not None and not math.isfinite(a.tau_val): p.error('invalid tau')
  token = a.hf_token or os.environ.get('HF_TOKEN')
  if not (a.plan_only or a.make_code_bundle or token): p.error('provide HF_TOKEN')
  def show(msg):
    for secret in (a.hf_token, os.environ.get('HF_TOKEN')):
      if secret:
        for form in (secret, base64.b64encode(secret.encode()).decode()): msg = msg.replace(form, '***')
    print(msg, flush=True)
  try:
    if a.make_code_bundle:
      path = a.make_code_bundle.resolve()
      if path.name == 'splits.json' or 'virgin' in str(path).lower(): raise ValueError('protected bundle path')
      result = bundle(path)
    else:
      plan = build_plan(a)
      result = plan if a.plan_only else execute(a, plan, token)
    show(json.dumps(result, allow_nan=False))
  except Exception as exc:
    show(f'{type(exc).__name__}: {exc}')
    return 1
  return 0


if __name__ == '__main__': raise SystemExit(main())
