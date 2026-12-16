#!/usr/bin/env python3
"""OOD-only BEAM oracle. Run under nix develop; --dry-run never starts a helper.

Output follows beam4_cache_60.json (hash -> measurement). Ratios are paired
on valid kernels; speedup is cached BEAM4 us / live us, wall ratio is live
search seconds / cached search seconds. Ties are within 1% of parity.
"""
from __future__ import annotations

import argparse, json, math, os, select, shlex, statistics, subprocess, sys, tempfile, time
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

if __package__:
  from . import jepa_search as search
else:
  import jepa_search as search

LAB = search.JEPA_LAB
RUNS = LAB / 'runs'
FLAGS = dict(DEV='CUDA', BEAM_PADTO='1', IGNORE_BEAM_CACHE='1', BEAM_UOPS_MAX='6000',
             BEAM_UPCAST_MAX='256', BEAM_LOCAL_MAX='1024', CACHELEVEL='0')


def atomic_save(path, records):
  path.parent.mkdir(parents=True, exist_ok=True)
  with tempfile.NamedTemporaryFile('w', dir=path.parent, delete=False) as f:
    try:
      json.dump(records, f, indent=1, allow_nan=False)
      f.flush()
      os.fsync(f.fileno())
      os.replace(f.name, path)
    finally:
      Path(f.name).unlink(missing_ok=True)


def kernel_list(path, splits):
  doc = json.loads(path.read_text())
  def keys(items): return [x['kernel_hash'] if isinstance(x, dict) else x for x in items]
  hashes = keys(doc['kernels'] if isinstance(doc, dict) else doc)
  sp = json.loads(splits.read_text())['splits']
  ood = set(keys(sp['test_ood'])) - set(keys(sp.get('train', []))) - set(keys(sp.get('val', [])))
  if not hashes or len(set(hashes)) != len(hashes) or not set(hashes) <= ood:
    raise ValueError('expected a nonempty, unique, 100% test_ood kernel list')
  return hashes


def positive(x):
  return type(x) in (int, float) and math.isfinite(x) and x > 0


def valid(row):
  return row.get('valid') is True and all(positive(row.get(k)) for k in ('us', 'wall_s', 'heuristic_us'))


def checked(row):
  # Do not let a stale valid flag bypass the telemetry or correctness gates
  # on resume. The historical BEAM4 cache lacks these fields, so uses valid().
  def within(key, limit=math.inf):
    x = row.get(key)
    return type(x) in (int, float) and math.isfinite(x) and 0 <= x <= limit
  return (valid(row) and not row.get('reason') and within('clock_drift_gfx_pct', 3) and within('clock_drift_mem_pct', 3)
          and within('max_temp_c', 80) and all(within(k) for k in ('iqr', 'heuristic_iqr', 'num_err', 'heuristic_num_err'))
          and isinstance(row.get('replay'), list))


def scrubbed_calls(timer, original, *args, **kwargs):
  # Stock BEAM only clears L2 on devices with invalidate_caches. Route
  # every internal repeat through the same scrub as the final replay.
  kwargs['clear_l2'] = False
  times = original(*args, **kwargs)
  while True:
    timer.sync()
    timer.scrub()
    timer.sync()
    try: elapsed = next(times)
    finally: timer.sync()
    yield elapsed


def summarize(records, cache):
  good = {k:r for k,r in records.items() if valid(r)}
  paired = [k for k in good if valid(cache.get(k, {}))]
  ratios = [cache[k]['us'] / good[k]['us'] for k in paired]
  wins, losses = sum(x > 1.01 for x in ratios), sum(x < 0.99 for x in ratios)
  return dict(n_valid=len(good), n_paired=len(paired),
              geomean_vs_heuristic=statistics.geometric_mean(r['heuristic_us']/r['us'] for r in good.values()) if good else None,
              geomean_vs_beam4=statistics.geometric_mean(ratios) if paired else None,
              wall_ratio=sum(good[k]['wall_s'] for k in paired)/sum(cache[k]['wall_s'] for k in paired) if paired else None,
              wins=wins, ties=len(paired)-wins-losses, losses=losses)


# Only instantiated in the tinygrad interpreter. The stock _Helper acquires
# GpuGuard before creating GpuTimer and releases it in close(). Never nest a
# second lock in the controller. Check each attempt before publishing it:
# _Helper.close alone would suppress guard postflight exceptions.
class OracleHelper(search._Helper):
  def time(self, kh, seqs):
    result = super().time(kh, seqs)
    self.iqr = result['results'][0].get('iqr')  # stock beam4 drops it
    return result

  def beam4(self, kh, amt=16):
    from tinygrad.codegen.opt import search as opt_search
    if any(os.environ.get(k) != v for k, v in FLAGS.items()) or self.timer.scrub_bytes != 96 * 1024**2:
      raise RuntimeError('unexpected BEAM environment or scrub buffer')
    guard, timer = self.guard, self.timer
    pre = guard.preflight()
    if not pre['ok']: raise RuntimeError(str(pre['problems']))
    kb = self._k(kh)['kb']
    window = self.W.ClockWindow(guard, timer)
    mark_start = len(guard._marks)
    window.begin()
    heur = kb.check_and_time(kb.heur_prg, kb.heur_tc)
    window.end()
    meta = self._tol_meta(kb, kb.heur_tc)
    row = dict(valid=False, reason='invalid_heuristic', heuristic_us=heur['median'], heuristic_iqr=heur['iqr'],
               heuristic_num_err=heur['err'], heuristic_tolerances=meta)
    if not heur['ok'] or not positive(heur['median']): return row

    from functools import partial
    scrubbed = partial(scrubbed_calls, timer, opt_search.time_call)
    with patch.object(opt_search, 'time_call', scrubbed):
      # Full-size beam_search, then numerical check against noopt, loaded
      # clock marks and 7-repeat median + IQR via _Helper.time.
      row.update(super().beam4(kh, amt=amt), iqr=self.iqr)
    marks = guard._marks[mark_start:]
    post = guard.preflight()
    if not post['ok']: raise RuntimeError(str(post['problems']))
    if len(marks) < 4: raise RuntimeError('missing heuristic or replay clock marks')
    if any(m['foreign_compute_apps'] or m['gpu']['persistence_mode'] != 'Enabled' for m in marks):
      raise RuntimeError('GPU isolation lost')
    def samples(key):
      values = [m['gpu'][key] for m in marks]
      if not all(map(positive, values)): raise RuntimeError(f'missing GPU telemetry: {key}')
      return values
    def drift(name):
      xs = samples('clocks.current.' + name)
      return 100 * (max(xs) - min(xs)) / max(xs)
    row.update(clock_drift_gfx_pct=drift('graphics'), clock_drift_mem_pct=drift('memory'),
               max_temp_c=max(samples('temperature.gpu')))
    if row['max_temp_c'] > 80: raise RuntimeError('temperature exceeded 80 C')
    return row


@contextmanager
def backend_for(args):
  # SubprocessBackend hardcodes the jepa_search.py entrypoint. Its python
  # parameter lets us swap only the helper class, retaining the stock RPC,
  # compile-pool lifecycle, guard and venv isolation. No target files edited.
  with tempfile.TemporaryDirectory() as tmp:
    launcher = Path(tmp) / 'oracle-python'
    cmd = shlex.join([str(search.TG_PY), '-B', str(Path(__file__).resolve())])
    launcher.write_text(f'#!/bin/sh\nshift\nexec {cmd} "$@"\n')
    launcher.chmod(0o700)
    extra = ['--beam4-parallel', str(args.beam_parallel), '--padto', '--repeats', '7', '--warmup', '2']
    with patch.dict(os.environ, {**FLAGS, 'PYTHONDONTWRITEBYTECODE':'1', 'GPU_GUARD_ALLOW_NO_PERSIST':'0',
                                 'GPU_GUARD_ALLOW_NAMES':''}):
      backend = search.SubprocessBackend(args.corpus.resolve(), python=launcher, extra_args=extra,
                                          use_nix=not (os.getenv('IN_NIX_SHELL') and os.getenv('CUDA_PATH')))
    try: yield backend
    finally: backend.close()


def finite_json(obj):
  if isinstance(obj, float) and not math.isfinite(obj): return None
  if isinstance(obj, dict): return {k:finite_json(v) for k,v in obj.items()}
  if isinstance(obj, list): return [finite_json(v) for v in obj]
  return obj


def _call_with_timeout(backend, kh, beam, timeout_s):
  """RPC call to backend with hard wall-clock timeout; returns (row, timed_out)."""
  if not timeout_s or timeout_s <= 0 or not hasattr(backend, 'p') or backend.p is None:
    return finite_json(backend._call('beam4', kh=kh, amt=beam)), False
  t0 = time.perf_counter()
  backend.p.stdin.write(json.dumps({'cmd': 'beam4', 'kh': kh, 'amt': beam}) + '\n')
  backend.p.stdin.flush()
  fd = backend.p.stdout.fileno()
  ready, _, _ = select.select([fd], [], [], float(timeout_s))
  if not ready:
    wall = time.perf_counter() - t0
    pid = str(backend.p.pid)
    try: subprocess.run(['pkill', '-9', '-P', pid], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except Exception: pass
    try: backend.p.kill()
    except Exception: pass
    try: backend.p.wait(timeout=5)
    except Exception: pass
    return {'valid': False, 'reason': f'per_kernel_timeout_{int(timeout_s)}s', 'wall_s': wall, 'us': None, 'heuristic_us': None, 'replay': []}, True
  line = backend.p.stdout.readline()
  if not line:
    raise RuntimeError('helper died unexpectedly')
  resp = json.loads(line)
  if not resp.get('ok'):
    return {'valid': False, 'reason': f"helper_error:{resp.get('error', '')}", 'wall_s': time.perf_counter() - t0}, False
  resp.pop('ok', None)
  return finite_json(resp), False


def measure(backend, kh, beam, timeout_s=0):
  timed_out = False
  for attempt in range(1, 4):
    row, timed_out = _call_with_timeout(backend, kh, beam, timeout_s)
    row.update(beam=beam, attempts=attempt)
    if timed_out:
      break
    drift = [row.get(k) for k in ('clock_drift_gfx_pct', 'clock_drift_mem_pct')]
    if row.get('reason', '').startswith('clock_drift') or any(x is not None and x > 3 for x in drift):
      row.update(valid=False, reason='clock_drift')
      continue
    if row.get('valid') and not checked(row):
      row.update(valid=False, reason='missing_or_invalid_measurement')
    break
  return row, timed_out


def main(argv=None):
  ap = argparse.ArgumentParser(description=__doc__)
  ap.add_argument('--kernels', type=Path, default=RUNS / 'phase3/ood_transfer_60.json')
  ap.add_argument('--beam4-cache', type=Path, default=RUNS / 'phase2/search/beam4_cache_60.json')
  ap.add_argument('--out', type=Path, default=RUNS / 'v3/beam16_oracle_60.json')
  ap.add_argument('--splits', type=Path, default=LAB / 'data/splits.json')
  ap.add_argument('--corpus', type=Path, default=LAB / 'data/phase1_corpus')
  ap.add_argument('--beam', type=int, default=16)
  ap.add_argument('--beam-parallel', type=int, default=20)
  ap.add_argument('--per-kernel-timeout', type=int, default=0, help='hard wall-clock timeout per kernel in seconds (0=none)')
  ap.add_argument('--sort-by-beam4-wall', action='store_true', help='run fastest cached beam4 kernels first')
  ap.add_argument('--dry-run', action='store_true')
  ap.add_argument('--resume', action='store_true')
  args = ap.parse_args(argv)
  if args.beam < 1 or args.beam_parallel < 0: ap.error('invalid beam or parallelism')
  if args.out.resolve() in {p.resolve() for p in (args.splits, args.kernels, args.beam4_cache)}:
    ap.error('output path aliases a read-only input')
  hashes = kernel_list(args.kernels, args.splits)
  cache = json.loads(args.beam4_cache.read_text())
  if args.out.exists() and not (args.resume or args.dry_run): ap.error('output exists; use --resume')
  records = json.loads(args.out.read_text()) if args.resume and args.out.exists() else {}
  if records.keys() - set(hashes): ap.error('unexpected kernels in resume file')
  for r in records.values():
    if r.get('beam', args.beam) != args.beam or r.get('parallel', args.beam_parallel) != args.beam_parallel:
      ap.error('incompatible beam or parallelism in resume file')
  todo = [k for k in hashes if not checked(records.get(k, {})) and not str(records.get(k, {}).get('reason', '')).startswith('per_kernel_timeout_')]
  if args.sort_by_beam4_wall:
    todo.sort(key=lambda k: float(cache.get(k, {}).get('wall_s') or 1e9))
  # Verify the effective flags, including the settings _Helper forces before
  # tinygrad imports. tg_worker contains only stdlib imports at module scope.
  if __package__: from . import tg_worker
  else: import tg_worker
  if any(FLAGS[k] != tg_worker.ENV_DEFAULTS[k] for k in FLAGS if k not in ('DEV', 'BEAM_PADTO')):
    raise RuntimeError('helper env defaults changed')
  if tg_worker.L2_SCRUB_BYTES != 96 * 1024**2: raise RuntimeError('helper scrub size changed')
  plan = dict(dry_run=args.dry_run, kernels=len(hashes), test_ood=len(hashes), pending=len(todo),
              skipped=len(hashes)-len(todo), beam=args.beam, beam_parallel=args.beam_parallel,
              env=FLAGS, allow_test_size=False, scrub_bytes=tg_worker.L2_SCRUB_BYTES,
              max_drift_pct=3, retries=2, out=str(args.out), cached_beam4=len(cache.keys() & set(hashes)))
  print(json.dumps(plan), flush=True)
  if args.dry_run: return 0
  if todo:
    idx = 0
    while idx < len(todo):
      with backend_for(args) as backend:
        while idx < len(todo):
          kh = todo[idx]
          row, timed_out = measure(backend, kh, args.beam, args.per_kernel_timeout)
          records[kh] = row
          atomic_save(args.out, records)
          print(json.dumps(dict(kernel_hash=kh, **records[kh])), flush=True)
          idx += 1
          if timed_out:
            break
  summary = summarize(records, cache)
  print(json.dumps(summary))
  return int(summary['n_valid'] != len(hashes))


if __name__ == '__main__':
  if '--helper' in sys.argv:
    with patch.object(search, '_Helper', OracleHelper): sys.exit(search.main())
  sys.exit(main())
