#!/usr/bin/env python3
"""tiny-rsi v2.1 H1-Causal: exact 2x2 LeCun causal ablation around B2_AB2_scratch / JEPA_scratch (standalone stdlib Colab launcher).

  variants  B2_AB2_SIGReg  supervised encoder + critic (no predictor / InvDyn) + lambda_sig * SIGReg(Z)     [kind supervised]
            JEPA_noInvDyn  full AB2 JEPA (encoder + predictor + SIGReg + critic), lambda_inv = 0.0          [kind jepa]
            JEPA_noSIGReg  full AB2 JEPA (encoder + predictor + InvDyn + critic), lambda_sig = 0.0          [kind jepa]
  x seeds   42, 43, 44  ->  9 runs of `models/ssl_pretrain.py --mode scratch --variant V` (AB2 configs, 40 epochs, batch 64,
            AdamW 3e-4 / wd 0.05 / warmup 5 % cosine, val_critic_rank selection) on the sm_120-ONLY 89,986-row table
            (gpu_id GPU-09046acc-1f65-978a-ea60-bcc39589ef07; enforced at bundle time, after download, and inside every training).

From the repo checkout (local, offline):
  python3 src/scripts/colab_v21_causal_worker.py --plan-only [--variants JEPA_noSIGReg --seeds 42]
  python3 src/scripts/colab_v21_causal_worker.py --make-bundle /tmp/v21_causal.tar.gz
  hf buckets cp /tmp/v21_causal.tar.gz        $TINY_RSI_HF_BUCKET/v21/causal_bundle.tar.gz
  hf buckets cp /tmp/v21_causal.tar.gz.sha256 $TINY_RSI_HF_BUCKET/v21/causal_bundle.tar.gz.sha256
On Colab (G4 / A100 high-mem, HF_TOKEN in the environment), run this one file:
  python3 colab_v21_causal_worker.py --parallel 3 --run-tag <unique-id> [--variants JEPA_noInvDyn,JEPA_noSIGReg] [--resume]
--resume skips every run whose hf://.../v21/causal/<run-tag>/<run_name>/summary.json already exists (its summary.json and
virgin_eval.json are fetched so causal_ablation_summary.json still covers it); a 60 s stdout heartbeat
("[v21-causal <elapsed>s] heartbeat active=[...]", flush=True) keeps the Colab CLI websocket alive during long silent training.
Per run: train -> offline test_ood check (881 kernels) -> ONE-SHOT virgin OOD eval (240 kernels, ledger shard
virgin_eval_ledger_v21_h1.json) -> immediate upload of best_*.pt / summary.json / virgin_eval.json / train.log to
$TINY_RSI_HF_BUCKET/v21/causal/<run-tag>/<run_name>. Finally causal_ablation_summary.json (median + IQR over seeds).
HF_TOKEN is passed only to `hf` subprocesses and is redacted from every log line. --plan-only never imports torch.
"""
import argparse
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import statistics
import subprocess
import sys
import tarfile
import tempfile
import threading
import time

BUCKET = os.environ.get("TINY_RSI_HF_BUCKET", "hf://buckets/your-org/tiny-rsi-traces")
VARIANTS = ('B2_AB2_SIGReg', 'JEPA_noInvDyn', 'JEPA_noSIGReg')
SEEDS = (42, 43, 44)
SM120_GPU_ID = 'GPU-09046acc-1f65-978a-ea60-bcc39589ef07'
SM120_ROWS = 89986
TEST_OOD_KERNELS = 881
VIRGIN_KERNELS = 240
LEDGER = 'virgin_eval_ledger_v21_h1.json'
SM120_SRC = 'runs/phase3/traces_backup_5060ti/traces.lance.bak-20261212T204623-8440'
SM120_DST = 'data/traces_sm120.lance'
VIRGIN_LANCE = 'data/virgin_ood_traces.lance'
VIRGIN_LOCK = 'data/track_c_virgin_corpus/virgin_ood_lock.json'
# AB2 hyperparameters these runs inherit unchanged from configs/phase2_{jepa_ablation2,supervised_ab2}.toml (recorded in the plan)
AB2 = {'arch': 'GraphEncoder 4-layer graph transformer d_model=256 z_dim=256 heads=8 ffn_mult=3 dropout=0.1; critic head_hidden=512',
       'jepa': {'d_action': 128, 'pred_hidden': 1024, 'pred_blocks': 2, 'lambda_sig': 0.015, 'lambda_inv': 0.15, 'lambda_pred': 1.0,
                'lambda_val': 2.0, 'lambda_critic_true': 1.0, 'lambda_step_delta': 0.5, 'lambda_rank': 1.0, 'valid_neg_weight': 5.0,
                'terminal_critic_only': True, 'invdyn_label_smoothing': 0.05, 'max_h': 4, 'root_only': True},
       'supervised': {'lambda_rank': 1.0, 'valid_neg_weight': 5.0, 'max_h': 1, 'root_g0_for_h1': True},
       'sigreg': {'univariate': 'lejepa EppsPulley(n_points=17)', 'multivariate': 'SlicingUnivariateTest(num_slices=1024)'},
       'train': {'epochs': 40, 'batch_size': 64, 'kernel_group_size': 4, 'optimizer': 'AdamW(betas=(0.9,0.95))', 'lr': 3e-4,
                 'weight_decay': 0.05, 'warmup_frac': 0.05, 'schedule': 'linear warmup + cosine (min 0.05)', 'grad_clip': 1.0,
                 'select_metric': 'val_critic_rank', 'bf16_autocast': True}}
VARIANT_OVERRIDES = {'B2_AB2_SIGReg': {'kind': 'supervised', 'lambda_sig': 0.015, 'sig_num_slices': 1024, 'sig_n_points': 17},
                     'JEPA_noInvDyn': {'kind': 'jepa', 'lambda_inv': 0.0},
                     'JEPA_noSIGReg': {'kind': 'jepa', 'lambda_sig': 0.0}}
DESIGN = {'factors': {'SIGReg': 'lambda_sig 0.015 vs 0', 'world_model': 'predictor+InvDyn (JEPA) vs none (B2)'},
          'cells': {'B2_AB2_scratch': 'reference (runs/track_c/g4_f100, no SIGReg, no predictor)', 'B2_AB2_SIGReg': 'this worker',
                    'JEPA_noSIGReg': 'this worker', 'JEPA_scratch': 'reference (runs/track_c/g4_f100, full AB2 JEPA)',
                    'JEPA_noInvDyn': 'this worker (InvDyn single-factor ablation)'}}
METRICS = ('spearman', 'rollout_regret', 'valid_auroc', 'mae')

LANCE_INFO = r'''
import json, sys, lance, pyarrow.compute as pc
ds = lance.dataset(sys.argv[1]); names = ds.schema.names
t = ds.to_table(columns=[c for c in ("gpu_id", "kernel_hash", "model_family") if c in names])
u = lambda c: sorted(str(x) for x in pc.unique(t[c]).to_pylist()) if c in names else None
print(json.dumps({"rows": ds.count_rows(), "gpu_ids": u("gpu_id"), "kernel_hashes": u("kernel_hash"), "families": u("model_family")}))
'''


def run_name(variant, seed): return f'{variant}_f1_s{seed}'


def plan(a):
  runs = []
  for seed in a.seeds:                       # seed-major: every wave of --parallel 3 holds one run of each variant
    for variant in a.variants:
      name = run_name(variant, seed); rd = f'results/{name}'
      train = ['.venv/bin/python', 'models/ssl_pretrain.py', '--mode', 'scratch', '--variant', variant, '--lance', SM120_DST,
               '--splits', 'data/splits.json', '--out-dir', 'results', '--device', 'cuda', '--label-frac', '1.0', '--seed', str(seed),
               '--epochs', str(a.epochs), '--require-gpu-id', SM120_GPU_ID, '--expect-rows', str(SM120_ROWS)]
      virgin = ['.venv/bin/python', 'models/ssl_pretrain.py', '--mode', 'evaluate', '--checkpoint', f'{rd}/best_{name}.pt',
                '--out-dir', rd, '--device', 'cuda', '--virgin-lance', VIRGIN_LANCE, '--virgin-lock', VIRGIN_LOCK,
                '--final-virgin-eval', '--ledger', f'results/{LEDGER}']
      runs.append(dict(tag=name, run_name=name, variant=variant, seed=seed, overrides=VARIANT_OVERRIDES[variant], dir=rd,
                       train_cmd=train, virgin_cmd=virgin))
  dest = f'{a.bucket}/v21/causal/{a.run_tag}'
  return dict(worker='H1-Causal', version='v2.1', parallel=a.parallel, epochs=a.epochs, epochs_match_ab2=a.epochs == 40,
              n_runs=len(runs), runs=runs, bundle=a.bundle_uri, destination=dest, variants=list(a.variants), seeds=list(a.seeds),
              resume=bool(a.resume), resume_checks=[f'{dest}/{r["run_name"]}/summary.json' for r in runs] if a.resume else [],
              heartbeat_s=a.heartbeat_s,
              data={'train_lance': SM120_DST, 'gpu_id': SM120_GPU_ID, 'rows': SM120_ROWS, 'test_ood_kernels': TEST_OOD_KERNELS,
                    'virgin_kernels': VIRGIN_KERNELS, 'virgin_ledger': LEDGER}, ab2=AB2, design=DESIGN)


# ---------------------------------------------------------------------------------------------------------------- data guards
def lance_info(path, python):
  out = subprocess.run([str(python), '-c', LANCE_INFO, str(path)], capture_output=True, text=True)
  if out.returncode: raise RuntimeError(f'lance inspection of {path} failed: {out.stderr.strip()[-800:]}')
  return json.loads(out.stdout.strip().splitlines()[-1])


def validate_sm120(info, expect_rows=SM120_ROWS, gpu_id=SM120_GPU_ID):
  """Zero cross-GPU leakage: exactly one gpu_id (the sm_120 RTX 5060 Ti) and exactly the AB2 row count."""
  if info.get('gpu_ids') != [gpu_id]:
    raise ValueError(f'sm_120-only guard: gpu_ids={info.get("gpu_ids")} (required exactly [{gpu_id}]; A100/L4 rows are forbidden)')
  if int(info['rows']) != int(expect_rows): raise ValueError(f'sm_120-only guard: {info["rows"]} rows != {expect_rows}')
  return info


def validate_test_ood(info, splits_path, expect=TEST_OOD_KERNELS):
  sp = json.loads(Path(splits_path).read_text()); sp = sp.get('splits', sp)
  n = len(set(info['kernel_hashes']) & set(sp['test_ood']))
  if n != expect: raise ValueError(f'test_ood kernels present in the training table: {n} != {expect}')
  return n


def validate_virgin(info, lock_path, expect=VIRGIN_KERNELS, gpu_id=SM120_GPU_ID):
  lock = json.loads(Path(lock_path).read_text()); allowed = set(lock['kernel_hashes'])
  if hashlib.sha256('\n'.join(sorted(allowed)).encode()).hexdigest() != lock['kernel_hash_sha256']: raise ValueError('virgin lock digest mismatch')
  ks = set(info['kernel_hashes'])
  if not ks <= allowed or len(ks) != expect or len(allowed) != expect:
    raise ValueError(f'virgin OOD table: {len(ks)} kernels (lock {len(allowed)}, expected {expect}; extra {len(ks - allowed)})')
  if info.get('gpu_ids') != [gpu_id]: raise ValueError(f'virgin OOD gpu_ids={info.get("gpu_ids")} != [{gpu_id}]')
  return len(ks)


def _sha256(p):
  with open(p, 'rb') as fh: return hashlib.file_digest(fh, 'sha256').hexdigest()


def bundle(path, jl=None, python=None, expect_rows=SM120_ROWS, virgin_kernels=VIRGIN_KERNELS, test_ood_kernels=TEST_OOD_KERNELS):
  path = Path(path); jl = Path(jl) if jl else Path(__file__).resolve().parents[1]
  python = python or (jl / '.venv/bin/python' if (jl / '.venv/bin/python').exists() else sys.executable)
  src, vl, lock, splits = jl / SM120_SRC, jl / VIRGIN_LANCE, jl / VIRGIN_LOCK, jl / 'data/splits.json'
  info = validate_sm120(lance_info(src, python), expect_rows)
  n_ood = validate_test_ood(info, splits, test_ood_kernels)
  n_virgin = validate_virgin(lance_info(vl, python), lock, virgin_kernels)
  items = [*sorted((jl / 'models').glob('*.py')), *sorted((jl / 'configs').glob('*.toml')), jl / 'envs/tinygrad_rsi/canonicalize.py',
           jl / 'pyproject.toml', jl / 'uv.lock', splits, vl, lock]
  with tarfile.open(path, 'w:gz') as tf:
    for f in items: tf.add(f, arcname=str(f.relative_to(jl)))
    tf.add(src, arcname=SM120_DST)
  sha = _sha256(path)
  Path(str(path) + '.sha256').write_text(sha + '  ' + path.name + '\n')
  meta = dict(bundle=str(path), sha256=sha, bytes=path.stat().st_size, sm120_rows=info['rows'], gpu_ids=info['gpu_ids'],
              test_ood_kernels=n_ood, virgin_kernels=n_virgin, splits_sha256=_sha256(splits), members=[str(f.relative_to(jl)) for f in items] + [SM120_DST])
  print(json.dumps(meta, indent=1))
  return meta


# ---------------------------------------------------------------------------------------------------------------- redaction
def scrub(line, secret):
  if secret: line = line.replace(secret, '[REDACTED]')
  return re.sub(r'hf_[A-Za-z0-9_-]{6,}', '[REDACTED]', line)


def run_cmd(argv, *, cwd, base_env, secret=None, auth=False, log=None, say=print):
  """Run argv with HF_TOKEN removed from the child env unless auth=True (only `hf` bucket I/O); every output line is scrubbed."""
  child = {k: v for k, v in base_env.items() if k != 'HF_TOKEN'}
  if auth and secret: child['HF_TOKEN'] = secret
  with subprocess.Popen(list(map(str, argv)), cwd=cwd, env=child, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                        text=True, errors='replace') as p:
    for line in p.stdout:
      line = scrub(line, secret).rstrip()
      if log: print(line, file=log, flush=True)
      else: say(line)
    if p.wait(): raise RuntimeError(scrub(f'{" ".join(map(str, argv[:4]))} failed (exit {p.returncode})', secret))


# ---------------------------------------------------------------------------------------------------------------- summary
def _stats(vals):
  v = sorted(x for x in vals if isinstance(x, (int, float)))
  if not v: return {'n': 0, 'median': None, 'iqr': None, 'values': []}
  q = statistics.quantiles(v, n=4, method='inclusive') if len(v) > 1 else [v[0], v[0], v[0]]
  return {'n': len(v), 'median': statistics.median(v), 'q1': q[0], 'q3': q[2], 'iqr': q[2] - q[0], 'values': v}


def summarize(results, job, failures=()):
  results = Path(results); per_run, agg = {}, {}
  for r in job['runs']:
    d = results / r['run_name']; s, v = d / 'summary.json', d / 'virgin_eval.json'
    if not s.exists(): continue
    S = json.loads(s.read_text()); V = json.loads(v.read_text()) if v.exists() else {}
    dg = S.get('diagnostics', {})
    per_run[r['run_name']] = {'variant': r['variant'], 'seed': r['seed'],
                              'test_ood': {k: S.get('test_ood', {}).get(k) for k in (*METRICS, 'n_kernels', 'n_rows')},
                              'virgin_ood': {k: V.get('virgin_ood', {}).get(k) for k in (*METRICS, 'n_kernels', 'n_rows')},
                              'val': {k: S.get('val', {}).get(k) for k in METRICS},
                              'diagnostics': {k: dg.get(k) for k in ('effective_rank', 'invdyn_op_acc', 'invdyn_axis_acc', 'valid_auroc',
                                                                     'best_epoch', 'best_select_value', 'select_metric')},
                              'params': S.get('params'), 'provenance': S.get('provenance'),
                              'checkpoint_sha256': V.get('checkpoint_sha256')}
  for variant in job.get('variants') or sorted({r['variant'] for r in job['runs']}):
    rs = [x for x in per_run.values() if x['variant'] == variant]
    agg[variant] = {'n_seeds': len(rs), **{split: {m: _stats([x[split][m] for x in rs]) for m in METRICS} for split in ('test_ood', 'virgin_ood', 'val')},
                    'effective_rank': _stats([x['diagnostics']['effective_rank'] for x in rs]),
                    'invdyn_op_acc': _stats([x['diagnostics']['invdyn_op_acc'] for x in rs])}
  out = {'worker': 'H1-Causal', 'version': 'v2.1', 'time': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
         'design': DESIGN, 'ab2': AB2, 'data': job.get('data'), 'aggregate': agg, 'runs': per_run, 'failures': list(failures),
         'note': 'median + IQR over seeds; selection on VAL only (val_critic_rank); test_ood offline, virgin OOD one-shot (ledgered)'}
  (results / 'causal_ablation_summary.json').write_text(json.dumps(out, indent=1))
  return out


# ---------------------------------------------------------------------------------------------------------------- resume / heartbeat
def resume_filter(runs, dest, uploaded):
  """Split runs into (todo, skipped): a run is skipped iff uploaded(f'{dest}/{run_name}/summary.json') is truthy (already uploaded)."""
  todo, skipped = [], []
  for r in runs: (skipped if uploaded(f'{dest}/{r["run_name"]}/summary.json') else todo).append(r)
  return todo, skipped


def start_heartbeat(active, every, say, t0=None, lock=None):
  """Daemon thread printing '[v21-causal <elapsed>s] heartbeat active=[...]' every `every` s (Colab drops silent websockets).
  `active` is a live set of running run names; returns the stop Event."""
  stop, t0, lock = threading.Event(), time.time() if t0 is None else t0, lock or threading.Lock()
  def beat():
    while not stop.wait(every):
      with lock: names = sorted(active)
      say(f'[v21-causal {time.time() - t0:.0f}s] heartbeat active={names}')
  threading.Thread(target=beat, daemon=True, name='v21-causal-heartbeat').start()
  return stop


# ---------------------------------------------------------------------------------------------------------------- execution
def execute(a, job):
  root = Path(tempfile.mkdtemp(prefix='v21causal-', dir=a.work_parent)); jl = root / 'lab'; jl.mkdir()
  secret = os.environ.get('HF_TOKEN'); env = dict(os.environ); env.pop('HF_TOKEN', None)
  if not secret: print('warning: HF_TOKEN unset; bucket I/O may fail', flush=True)
  plock = threading.Lock()

  def say(msg):
    with plock: print(scrub(str(msg), secret), flush=True)

  def cmd(argv, *, auth=False, cwd=root, log=None):
    run_cmd(argv, cwd=cwd, base_env=env, secret=secret, auth=auth, log=log, say=say)

  active, alock = {'setup'}, threading.Lock()
  hb_stop = start_heartbeat(active, a.heartbeat_s, say, lock=alock)

  uv = shutil.which('uv')
  if not uv:
    cmd([sys.executable, '-m', 'pip', 'install', '-q', 'uv']); uv = shutil.which('uv') or str(Path(sys.executable).with_name('uv'))
  hf = [uv, 'tool', 'run', '--from', 'huggingface_hub>=2.7', 'hf', 'buckets']
  tgz = root / 'payload.tar.gz'; checksum = root / 'payload.sha256'
  for uri, dst in [(a.bundle_uri, tgz), (a.bundle_uri + '.sha256', checksum)]: cmd([*hf, 'cp', uri, dst], auth=True)
  sha = _sha256(tgz)
  if sha != checksum.read_text().split()[0]: raise ValueError('bundle digest mismatch')
  with tarfile.open(tgz) as tf: tf.extractall(jl, filter='data')
  cmd([uv, 'sync', '--frozen', '--python', '3.12'], cwd=jl)
  py = jl / '.venv/bin/python'
  cmd([py, '-c', 'import torch, lejepa, lance; print("torch", torch.__version__, "cuda", torch.cuda.is_available(), '
       'torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)'], cwd=jl)
  info = validate_sm120(lance_info(jl / SM120_DST, py))                        # cross-GPU leakage guard (again, post-download)
  validate_test_ood(info, jl / 'data/splits.json')
  validate_virgin(lance_info(jl / VIRGIN_LANCE, py), jl / VIRGIN_LOCK)
  say(f'sm_120-only guard OK: {info["rows"]} rows, gpu_ids={info["gpu_ids"]}')
  dest = job['destination']; results = jl / 'results'; results.mkdir()
  ledger = results / LEDGER
  try: cmd([*hf, 'cp', f'{dest}/{LEDGER}', ledger], auth=True)              # resume: never re-evaluate a ledgered checkpoint
  except RuntimeError: say(f'no existing {LEDGER} at {dest} (fresh run-tag)')
  runs, skipped = list(job['runs']), []
  if a.resume:
    def uploaded(uri):
      dst = results / Path(uri).parent.name / 'summary.json'; dst.parent.mkdir(parents=True, exist_ok=True)
      try: cmd([*hf, 'cp', uri, dst], auth=True)
      except RuntimeError: return False
      try: cmd([*hf, 'cp', uri.rsplit('/', 1)[0] + '/virgin_eval.json', dst.parent / 'virgin_eval.json'], auth=True)
      except RuntimeError: say(f'resume: {uri} present but no virgin_eval.json alongside it')
      return True
    runs, skipped = resume_filter(runs, dest, uploaded)
    say(f'resume: skipping {len(skipped)} already-uploaded runs {[r["run_name"] for r in skipped]}; {len(runs)} to run')
  (results / 'plan.json').write_text(json.dumps(dict(**job, bundle_sha256=sha, resumed_skipped=[r['run_name'] for r in skipped]), indent=2))
  vlock = threading.Lock()                                                   # serialize ledger read-modify-write (one-shot policy)
  failures, completed = [], []

  def launch(task):
    d = jl / task['dir']; d.mkdir(parents=True, exist_ok=True); name = task['run_name']
    with alock: active.add(name)
    try: _launch(task, d, name)
    finally:
      with alock: active.discard(name)

  def _launch(task, d, name):
    with (d / 'train.log').open('a') as f:
      say(f'start {name}')
      cmd(task['train_cmd'], cwd=jl, log=f)
      S = json.loads((d / 'summary.json').read_text())
      n_ood = S.get('test_ood', {}).get('n_kernels')
      if n_ood != TEST_OOD_KERNELS: raise RuntimeError(f'{name}: offline test_ood covered {n_ood} kernels != {TEST_OOD_KERNELS}')
      ck = d / f'best_{name}.pt'; ck_sha = _sha256(ck)
      with vlock:
        led = json.loads(ledger.read_text()) if ledger.exists() else {'entries': []}
        if any(e.get('checkpoint_sha256') == ck_sha and e.get('what') == 'evaluate' for e in led['entries']):
          raise RuntimeError(f'{name}: checkpoint {ck_sha[:12]} already virgin-evaluated (one-shot policy)')
        cmd(task['virgin_cmd'], cwd=jl, log=f)
        cmd([*hf, 'cp', ledger, f'{dest}/{LEDGER}'], auth=True)
      shutil.copyfile(d / f'virgin_eval_{name}.json', d / 'virgin_eval.json')
      V = json.loads((d / 'virgin_eval.json').read_text())
      if V['virgin_ood'].get('n_kernels') != VIRGIN_KERNELS: raise RuntimeError(f'{name}: virgin eval covered {V["virgin_ood"].get("n_kernels")} kernels')
    cmd([*hf, 'sync', d, f'{dest}/{name}'], auth=True)
    say(f'uploaded {name} -> {dest}/{name}')

  with alock: active.discard('setup')
  tasks = iter(runs)
  with ThreadPoolExecutor(max_workers=a.parallel) as pool:
    inflight = {pool.submit(launch, t): t for _, t in zip(range(a.parallel), tasks)}
    while inflight:
      done, _ = wait(inflight, return_when=FIRST_COMPLETED)
      for fut in done:
        t = inflight.pop(fut)
        if fut.exception() is not None:
          failures.append({'run': t['run_name'], 'error': scrub(str(fut.exception()), secret)}); say(f'FAILED {t["run_name"]}: {fut.exception()}')
        else: completed.append(t['run_name'])
        if len(failures) >= a.parallel and not completed:      # bounded: a broken env/OOM must not burn through all 9 runs
          say('aborting: first wave failed completely (broken environment?)'); tasks = iter(())
        for nt in [t2 for _, t2 in zip(range(1), tasks)]: inflight[pool.submit(launch, nt)] = nt
  hb_stop.set()
  summ = summarize(results, dict(job, variants=sorted({r['variant'] for r in job['runs']})), failures)
  for name in ('causal_ablation_summary.json', 'plan.json', LEDGER):
    if (results / name).exists(): cmd([*hf, 'cp', results / name, f'{dest}/{name}'], auth=True)
  say(json.dumps({'done': len(summ['runs']), 'resumed_skipped': [r['run_name'] for r in skipped], 'failures': failures, 'destination': dest}))
  if failures: raise SystemExit(1)


def parse(argv=None):
  p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  p.add_argument('--plan-only', action='store_true'); p.add_argument('--make-bundle', type=Path)
  p.add_argument('--variants', nargs='+', default=list(VARIANTS), help=f'comma- and/or space-separated subset of {",".join(VARIANTS)}')
  p.add_argument('--seeds', type=int, nargs='+', default=list(SEEDS))
  p.add_argument('--parallel', type=int, default=3); p.add_argument('--epochs', type=int, default=40)
  p.add_argument('--bucket', default=BUCKET); p.add_argument('--bundle-uri'); p.add_argument('--run-tag', default='v21h1')
  p.add_argument('--resume', action='store_true', help='skip runs whose <run-tag>/<run_name>/summary.json is already in the bucket')
  p.add_argument('--heartbeat-s', type=float, default=60.0, help='stdout heartbeat period (Colab drops silent websockets)')
  p.add_argument('--work-parent', default=None); p.add_argument('--python', default=None, help='python with lance for --make-bundle checks')
  a = p.parse_args(argv); a.bundle_uri = a.bundle_uri or a.bucket + '/v21/causal_bundle.tar.gz'
  a.variants = [v.strip() for x in a.variants for v in x.split(',') if v.strip()]
  if bad := [v for v in a.variants if v not in VARIANTS]: p.error(f'unknown variant(s) {bad}; choose from {list(VARIANTS)}')
  if not a.variants or a.heartbeat_s <= 0: p.error('invalid plan')
  if a.parallel < 1 or a.epochs < 1 or len(set(a.seeds)) != len(a.seeds) or len(set(a.variants)) != len(a.variants): p.error('invalid plan')
  if not re.fullmatch('[a-zA-Z0-9_-]+', a.run_tag): p.error('invalid run-tag')
  return a


def main(argv=None):
  a = parse(argv); job = plan(a)
  if a.plan_only: print(json.dumps(job, indent=2)); return job
  if a.make_bundle: return bundle(a.make_bundle, python=a.python)
  execute(a, job)


if __name__ == '__main__': main()
