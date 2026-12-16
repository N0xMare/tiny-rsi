"""AxisGraphJEPA whole-model benchmark. Run the lab interpreter inside nix develop.

Use the v2.2 extraction, audited native BEAM cache replay, TinyJit timing and
workloads unchanged. Only selection changes. Search runs in its own lab process
so its CUDA context is gone before final compilation. N counts extra steps.
"""
import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

if __package__:
  from . import whole_model_crossover_bench as base
else:
  import whole_model_crossover_bench as base

LAB = base.LAB
MODELS = ('llama_decode', 'resnet18_train')
V3 = 'axis_zero_ast_k2'
REFERENCE = LAB/'runs/v22/whole_model_crossover.json'
crossover, total_time = base.crossover, base.total_time


def select(folder, checkpoint):
  index = folder/'index.json'
  entries = json.loads(index.read_text())['kernels']
  cache = folder/'search'
  cache.mkdir()
  env = dict(os.environ, XDG_CACHE_HOME=str(cache), CUDA_CACHE_PATH=str(cache/'driver'),
             PYTHONDONTWRITEBYTECODE='1', PYTHONNOUSERSITE='1', DEV='CUDA')
  for key in ('CACHEDB', 'PYTHONPATH', 'JITBEAM', 'IGNORE_OOB', 'HF_TOKEN'):
    env.pop(key, None)
  result = folder/'search.json'
  subprocess.run([sys.executable, LAB/'envs/tinygrad_rsi/zero_ast_search.py', '--device', 'cuda',
                  '--checkpoint', checkpoint, '--vocab', LAB/'configs/v3_action_vocab.json',
                  '--corpus', folder, '--kernels', index, '--out-file', result,
                  '--seed-root-legal', '--beam-width', '24', '--branch-factor', '24', '--horizon', '4',
                  '--alpha-legal', '0.25', '--min-legal-prob', '0.15', '--replay-buffer', '64',
                  '--top-k', '2', '--compile-workers', '2', '--warmup', '2', '--repeats', '7'],
                 check=True, env=env, stdout=sys.stderr)
  data = json.loads(result.read_text())
  if data.get('errors') or data['offline'] or data['device'] != 'cuda': raise RuntimeError('invalid live search')
  for e, r in zip(entries, data['kernels'], strict=True):
    if e['kernel_hash'] != r['kernel_hash'] or not r['valid']: raise RuntimeError('unverified winner')
    # [] in a fallback record is a sentinel, NOT the heuristic's Opt list.
    fallback = r['fallback_heuristic']
    e.update(winner=e['heuristic'] if fallback else r['selected_replay'], fallback=fallback,
             atol=r['num_tol_atol'], rtol=r['num_tol_rtol'])
  (folder/'winners.json').write_text(json.dumps(entries))
  return data


def measure(job, folder, checkpoint):
  if job['dry']:
    # DEV=NULL: exercise real extraction, key checks, seeding and TinyJit capture.
    row = base.measure(job, folder)
    row.update(status='synthetic', valid=False, allclose=None)
  else:
    folder.mkdir()
    extract = base.launch(job, folder, 'extract')['t_extract_s']
    start = time.perf_counter()
    search = select(folder, checkpoint)
    elapsed = time.perf_counter() - start
    info = base.launch(job, folder, 'jit')
    row = dict(job, **info, status='measured', t_extract_s=extract, t_jepa_search_s=elapsed,
               cold_compile_s=extract+elapsed+info['t_jit_compile_s'], checkpoint_sha256=search['checkpoint_sha256'],
               selections=search['kernels'])
  row['regime'] = V3
  return row


def verify(reference, files):
  import numpy as np
  eb = base.real.EB
  parity = eb.compare_outputs(reference, files)
  parity['finite'] = all(bool(np.isfinite(eb._np_load(f)).all()) for group in (reference, files) for f in group['0'])
  parity['bitexact'] = parity['allclose'] and all(Path(a['path']).read_bytes() == Path(b['path']).read_bytes()
                                                 for a, b in zip(reference['0'], files['0'], strict=True))
  return parity


def compare(row, references):
  """A = v3, B = matched historical baseline. Never substitute another workload."""
  wanted = (*base.REGIMES, *base.PT[1:])
  matched = {}
  for r in references:
    name = r['regime']
    if name not in wanted or (r['workload'], r['dtype']) != (row['workload'], row['dtype']): continue
    if not r.get('valid') or r.get('drift_rejected') or r.get('allclose') is False or r.get('parity_allclose') is False: continue
    if name in matched: raise ValueError(f'duplicate reference: {name}')
    matched[name] = r
  row['missing_v22'] = [name for name in wanted if name not in matched]
  row['cold_speedup_vs_v22_jepa'] = None
  if not row['valid']: return []
  # Some v2.2 files have no ResNet rows. The measured parity control is
  # still an exact stock comparator, but is not a historical result.
  if base.STOCK not in matched and 'stock' in row: matched[base.STOCK] = row['stock']
  cold, step = row['cold_compile_s'], row['steady_ms_median']
  row['below_20s'] = cold < 20
  row['total_s'] = {str(n): total_time(cold, step, n) for n in base.STEPS}
  out = []
  for name, r in matched.items():
    c, t = r['cold_compile_s'], r['steady_ms_median']
    if not all(math.isfinite(x) and x > 0 for x in (cold, step, c, t)): raise ValueError('invalid timing')
    if name == base.JEPA: row['cold_speedup_vs_v22_jepa'] = c/cold
    out.append(dict(a=V3, b=name, workload=row['workload'], dtype=row['dtype'], baseline_cold_s=c,
                    source='live_stock' if name in row['missing_v22'] else 'v22',
                    baseline_step_ms=t, **crossover(cold, step, c, t)))
  return out


def benchmark(a):
  refs = json.loads(a.v22_json.read_text())['rows'] if not a.dry_run or a.v22_json.exists() else []
  report = dict(dry_run=a.dry_run, ok=True, rows=[], crossovers=[], formula='T(N) = T_cold + N * t_step',
                v22_json=str(a.v22_json), flush_bytes=base.FLUSH, warmup=3, repeats=15)
  for model in a.models:
    dt = a.resnet_dtype if model == 'resnet18_train' else a.dtype
    job = dict(workload=model, dtype=dt, regime=base.JEPA, dry=a.dry_run, warmup=3, repeats=15)
    with tempfile.TemporaryDirectory(prefix='v3_bench_') as tmp:
      folder = Path(tmp)
      if not a.dry_run: stock = base.measure(dict(job, regime=base.STOCK), folder/'stock')
      row = measure(job, folder/'axis', a.checkpoint)
      row['cfg'] = base.real.WORKLOADS[model]['tiny' if a.dry_run else 'cfg']
      if not a.dry_run:
        parity = verify(stock.pop('output_files'), row.pop('output_files'))
        row.update(stock=stock, parity=parity, valid=parity['finite'] and parity['allclose'], allclose=parity['allclose'])
        report['ok'] &= row['valid']
    report['crossovers'].extend(compare(row, refs))
    report['rows'].append(row)
  return report


def main(argv=None):
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument('--models', nargs='+', choices=MODELS, default=MODELS)
  p.add_argument('--dtype', choices=('bf16', 'fp32'), default='bf16')
  p.add_argument('--resnet-dtype', choices=('bf16', 'fp32'), default='bf16')
  p.add_argument('--checkpoint', type=Path, default=LAB/'runs/v3/stage2_v1/finetune_s42/axis_jepa.pt')
  p.add_argument('--v22-json', type=Path, default=REFERENCE)
  p.add_argument('--out-json', type=Path)
  p.add_argument('--dry-run', action='store_true')
  a = p.parse_args(argv)
  if a.out_json:
    path = a.out_json.resolve()
    if path.name == 'splits.json' or 'virgin' in str(path).lower() or path in (a.v22_json.resolve(), a.checkpoint.resolve()):
      p.error('protected output path')
  if not a.dry_run and (os.environ.get('CUDA_VISIBLE_DEVICES') == '' or not a.checkpoint.is_file()):
    p.error('live run requires GPU and --checkpoint; use --dry-run for CPU')
  if not a.dry_run:
    os.environ.update(GPU_GUARD_ALLOW_NO_PERSIST='0', GPU_GUARD_ALLOW_NAMES='')
  report = benchmark(a)
  if a.out_json: base.real.EB.atomic_write_json(a.out_json, report)
  print(json.dumps(report, allow_nan=False))
  return int(not report['ok'])


if __name__ == '__main__': raise SystemExit(main())
