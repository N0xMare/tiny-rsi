"""Whole-model Axis search, with fresh processes for cold modes and one shared
CUDA runner across workloads for warm_daemon_cuda. As in Phase 1, extraction
and JIT clocks exclude tinygrad process setup/model construction; search includes
its helper startup, stabilization, verification and teardown. N is extra steps.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
import multiprocessing
import os
from pathlib import Path
import tempfile
from time import perf_counter

if __package__:
  from . import whole_model_v3_bench as phase1
else:
  import whole_model_v3_bench as phase1

base, LAB = phase1.base, phase1.LAB
WARM = 'warm_daemon_cuda'
CPU = 'cold_cpu_search'
MODES = (CPU, WARM, 'cold_cuda_fast')


def account(row, mode, init):
  model = row['t_extract_s'] + row['t_jepa_search_s'] + row['t_jit_compile_s']
  cold = model if mode == WARM else model+init
  row.update(mode=mode, search_device='cpu' if mode == CPU else 'cuda', regime=mode,
             daemon_init_s=init, model_cold_s=model, warm_daemon_cold_s=model, end_to_end_cold_s=model+init,
             cold_process_s=model+init, cold_compile_s=cold, below_20s=cold < 20 if row['valid'] else None,
             below_25s=cold < 25 if row['valid'] else None)
  return row


def compare(row, v22, v3):
  out = phase1.compare(row, v22)
  for item in out: item['a'] = row['mode']
  matched = [r for r in v3 if r['regime'] == phase1.V3 and r['workload'] == row['workload'] and r['dtype'] == row['dtype']
             and r.get('valid') and not r.get('drift_rejected') and r.get('allclose') is not False
             and r.get('parity', {}).get('finite', True) and r.get('parity', {}).get('allclose', True)]
  if len(matched) > 1: raise ValueError('duplicate Phase 1 baseline')
  row['missing_v3'] = not matched
  if row['valid'] and matched:
    ref = matched[0]
    cold, step = ref['cold_compile_s'], ref['steady_ms_median']
    if not all(0 < x < math.inf for x in (cold, step)): raise ValueError('invalid Phase 1 timing')
    out.append(dict(a=row['mode'], b=phase1.V3, source='v3_phase1', workload=row['workload'], dtype=row['dtype'],
                    baseline_cold_s=cold, baseline_step_ms=step,
                    **base.crossover(row['cold_compile_s'], row['steady_ms_median'], cold, step)))
  return out


def measure(a, model, mode, runner):
  dt = a.resnet_dtype if model == 'resnet18_train' else a.dtype
  job = dict(workload=model, dtype=dt, regime=base.JEPA, dry=a.dry_run, warmup=3, repeats=15)
  with tempfile.TemporaryDirectory(prefix='v3_fast_') as tmp:
    folder = Path(tmp)/'axis'
    if a.dry_run:
      row = base.measure(job, folder)
      row.update(status='synthetic', valid=False, allclose=None, parity=dict(finite=None, allclose=None),
                 t_search_load_s=None, t_search_infer_s=None, t_search_compile_time_s=None)
    else:
      stock = base.measure(dict(job, regime=base.STOCK), Path(tmp)/'stock')
      folder.mkdir()
      extract = base.launch(job, folder, 'extract')['t_extract_s']
      search = runner.search(folder, top_k=a.top_k, compile_workers=a.compile_workers,
                             repeats=a.search_repeats, warmup=a.search_warmup)
      info = base.launch(job, folder, 'jit')
      parity = phase1.verify(stock.pop('output_files'), info.pop('output_files'))
      row = dict(job, **info, **search, stock=stock, status='measured', t_extract_s=extract, parity=parity,
                 valid=parity['finite'] and parity['allclose'], allclose=parity['allclose'])
    row['cfg'] = base.real.WORKLOADS[model]['tiny' if a.dry_run else 'cfg']
    return account(row, mode, 0. if a.dry_run else runner.daemon_init_s)


def _session(a, mode, models, started):
  # Keep torch in an ancestor of each guarded tinygrad process. No torch work
  # overlaps GPU timing; exit the process (and CUDA context) between sessions.
  from envs.tinygrad_rsi.zero_ast_daemon import WarmAxisSearchRunner
  with WarmAxisSearchRunner(a.checkpoint, 'cpu' if mode == CPU else 'cuda', started=started) as runner:
    return [measure(a, model, mode, runner) for model in models]


def benchmark(a):
  def references(path):
    return json.loads(path.read_text())['rows'] if path.exists() or not a.dry_run else []
  v22, v3 = references(a.v22_json), references(a.v3_json)
  report = dict(dry_run=a.dry_run, ok=True, rows=[], crossovers=[], formula='T(N) = T_cold + N * t_step',
                cold_basis='Phase 1 extract + full search + JIT; add daemon_init_s except warm_daemon_cuda',
                flush_bytes=base.FLUSH, allow_test_size=False, warmup=3, repeats=15, top_k=a.top_k,
                compile_workers=a.compile_workers, search_repeats=a.search_repeats, search_warmup=a.search_warmup)
  for mode in a.modes:
    for models in ([a.models] if mode == WARM else [[m] for m in a.models]):
      if a.dry_run: rows = [measure(a, m, mode, None) for m in models]
      else:
        started = perf_counter()
        with ProcessPoolExecutor(1, mp_context=multiprocessing.get_context('spawn')) as proc:
          rows = proc.submit(_session, a, mode, models, started).result()
      for row in rows:
        report['crossovers'].extend(compare(row, v22, v3))
        report['rows'].append(row)
        report['ok'] &= a.dry_run or row['valid']
  return report


def main(argv=None):
  p = argparse.ArgumentParser(description=__doc__)
  modes = p.add_mutually_exclusive_group()
  modes.add_argument('--mode', dest='modes', nargs=1, choices=MODES)
  modes.add_argument('--modes', nargs='+', choices=MODES)
  p.add_argument('--search-device', choices=('cpu','cuda'))
  p.add_argument('--models', nargs='+', choices=phase1.MODELS, default=phase1.MODELS)
  p.add_argument('--dtype', choices=('bf16','fp32'), default='bf16')
  p.add_argument('--resnet-dtype', choices=('bf16','fp32'), default='fp32')
  p.add_argument('--top-k', type=int, choices=(1,2), default=2)
  p.add_argument('--compile-workers', type=int, default=8)
  p.add_argument('--search-repeats', type=int, default=3)
  p.add_argument('--search-warmup', type=int, default=1)
  p.add_argument('--checkpoint', type=Path, default=LAB/'runs/v3/stage2/finetune_s42/axis_jepa.pt')
  p.add_argument('--v22-json', type=Path, default=phase1.REFERENCE)
  p.add_argument('--v3-json', type=Path, default=LAB/'runs/v3/whole_model_v3.json')
  p.add_argument('--out-json', type=Path)
  p.add_argument('--dry-run', action='store_true')
  a = p.parse_args(argv)
  if not a.modes: a.modes = ['cold_cuda_fast' if a.search_device == 'cuda' else CPU]
  if a.search_device and any((m == CPU) != (a.search_device == 'cpu') for m in a.modes): p.error('device/mode mismatch')
  if a.search_repeats < 3 or min(a.compile_workers, a.search_warmup) < 1: p.error('invalid search budget')
  if a.out_json:
    path = a.out_json.resolve()
    if path.name == 'splits.json' or 'virgin' in str(path).lower() or path in (a.v22_json.resolve(), a.v3_json.resolve(), a.checkpoint.resolve()):
      p.error('protected output path')
  if not a.dry_run:
    if os.environ.get('CUDA_VISIBLE_DEVICES') == '' or not a.checkpoint.is_file(): p.error('live run requires GPU and checkpoint')
    os.environ.update(GPU_GUARD_ALLOW_NO_PERSIST='0', GPU_GUARD_ALLOW_NAMES='')
  report = benchmark(a)
  if a.out_json: base.real.EB.atomic_write_json(a.out_json, report)
  print(json.dumps(report, allow_nan=False))
  return int(not report['ok'])


if __name__ == '__main__': raise SystemExit(main())
