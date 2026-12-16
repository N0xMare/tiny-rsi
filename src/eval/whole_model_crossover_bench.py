"""Whole-model cold start vs TinyJit replay. Run in the repo flake with src/.venv/bin/python.

JEPA uses three separate tinygrad processes: trace the actual BEAM dispatches,
score/time the raw kernels via jepa_search RPC, then compile from a fresh cache
containing only verified winners. Cold includes extraction, search, seeding,
first execution and capture (plus initial prefill for decode). Model/inputs and
CUDA context construction are excluded from the final compile, as for PyTorch.
N counts *additional* steps after cold, i.e. tokens for single-token decode.
--dry-run exercises extraction and real cache replay on scaled DEV=NULL models;
all times and winners in that mode are fixtures, never GPU results.
"""
from __future__ import annotations
import argparse, contextlib, itertools, json, math, os, pickle, subprocess, sys, tempfile, time
from pathlib import Path

SCRIPT = Path(__file__).resolve()
LAB = SCRIPT.parents[1]
sys.path[:0] = [str(SCRIPT.parent), str(LAB), str(LAB / 'envs/tinygrad_rsi')]
import real_model_e2e_bench as real

PATCH = LAB / 'runs/v21/worktrees/v21-r3-cap-guarded'
CKPT = LAB / 'runs/phase2/jepa_ab2/best_jepa_ab2.pt'
STOCK, PATCHED, JEPA, BEAM4 = REGIMES = ('tinygrad_beam0_stock', 'tinygrad_beam0_patched', 'tinygrad_jepa_beam', 'tinygrad_beam4_stock')
PT = ('pytorch_eager', 'pytorch_compile_default', 'pytorch_compile_max_autotune')
STEPS = (100, 1000, 10000, 100000, 1000000)
FLUSH = 96 * 1024**2


def total_time(cold_s, step_ms, n):
  return cold_s + n * step_ms / 1000


def crossover(cold_a, step_a_ms, cold_b, step_b_ms):
  """Compare A to B for N>=0. Negative algebraic roots are not crossovers."""
  dc, ds = cold_b - cold_a, step_a_ms - step_b_ms
  root = dc * 1000 / ds if ds else None
  if not ds: case = 'tie' if not dc else 'equal_speed'
  elif root > 0: case = 'finite'
  else: case = 'a_dominates' if ds < 0 else 'b_dominates'
  return {'case': case, 'n_star': root if root is not None and root >= 0 else None,
          'eventual_winner': ('A' if ds < 0 else 'B') if ds else ('A' if dc > 0 else 'B' if dc < 0 else 'tie'),
          'b_breaks_even': dc <= 0 or ds > 0}


def comparisons(rows):
  for row in rows:
    c, m = row['cold_compile_s'], row['steady_ms_median']
    if not (math.isfinite(c) and c >= 0 and math.isfinite(m) and m > 0): raise ValueError('invalid timing')
    row['total_s'] = {str(n): total_time(c, m, n) for n in STEPS}
  return [dict(a=a['regime'], b=b['regime'], workload=a['workload'], dtype=a['dtype'],
               **crossover(a['cold_compile_s'], a['steady_ms_median'], b['cold_compile_s'], b['steady_ms_median']))
          for a, b in itertools.combinations(rows, 2)]


# ---- tinygrad-target venv only ---------------------------------------------------------------
def cache_key(s, amt, allow_test_size):
  if amt != 4 or allow_test_size is not False: raise RuntimeError('expected full-grid BEAM=4')
  return dict(ast=s.ast.key, amt=amt, allow_test_size=False, device=s.ren.target.device, suffix=s.ren.suffix)


def capture(folder):
  """Pair the original pre-rewrite UOp required by KernelBench with the postrange key."""
  import tinygrad.codegen as cg
  from tinygrad.codegen.opt import search
  from tinygrad.codegen.opt.heuristic import hand_coded_optimizations
  import tg_worker as W
  stack, kernels = [], {}
  rewrite = cg.full_rewrite_to_sink
  def track(ast, *args, **kwargs):
    stack.append(ast)
    try: return rewrite(ast, *args, **kwargs)
    finally: stack.pop()
  def record(s, amt, allow_test_size=True):
    key = cache_key(s, amt, allow_test_size)
    kh = key['ast'].hex()
    heuristic = hand_coded_optimizations(s.copy())
    entry = dict(kernel_hash=kh, ast_file=kh+'.pkl', key=dict(key, ast=kh),
                 heuristic=[W.opt_to_replay(o) for o in heuristic.applied_opts])
    if kernels.setdefault(kh, entry) != entry: raise RuntimeError('ambiguous kernel')
    (folder / entry['ast_file']).write_bytes(pickle.dumps(stack[-1]))
    return heuristic
  cg.full_rewrite_to_sink, search.beam_search = track, record
  return kernels


def verify_scheduler(scheduler, entry):
  key = cache_key(scheduler, 4, False)
  if dict(key, ast=key['ast'].hex()) != entry['key']:
    raise RuntimeError(f"scheduler changed after extraction: {entry['kernel_hash']}")


def seed_and_audit(entries):
  """The real beam_search must call diskcache_get and return exactly the recorded Opt list."""
  from tinygrad.codegen.opt import search
  from tinygrad.helpers import diskcache_put, diskcache_get
  import tg_worker as W
  expected, hits = {}, set()
  for e in entries:
    kh = e['kernel_hash']; key = dict(e['key'], ast=bytes.fromhex(kh))
    opts = tuple(W.replay_to_opt(x) for x in e['winner'])
    if diskcache_get('beam_search', key) is not None: raise RuntimeError('nonempty cold cache')
    diskcache_put('beam_search', key, opts)
    expected[kh] = key, opts
  def checked_get(table, key):
    val = diskcache_get(table, key)
    if table == 'beam_search':
      kh = key['ast'].hex()
      if expected.get(kh) != (key, val): raise RuntimeError(f'JEPA cache miss or mismatch: {kh}')
      hits.add(kh)
    return val
  native = search.beam_search
  def verified(s, amt, allow_test_size=True):
    key = cache_key(s, amt, allow_test_size); kh = key['ast'].hex()
    if kh not in expected or expected[kh][0] != key: raise RuntimeError(f'unsearched kernel {kh}')
    ret = native(s, amt, allow_test_size)
    if kh not in hits or tuple(ret.applied_opts) != expected[kh][1]: raise RuntimeError('native replay mismatch')
    return ret
  search.diskcache_get, search.beam_search = checked_get, verified
  return hits


def scrub_stock_search(timer):
  # Keep the stock candidate set, timing events, stopping rule and selection.
  # Replace only the optional device-specific invalidation with our 96 MiB scrub.
  from tinygrad.codegen.opt import search
  native = search.time_call
  def timed(call, var_vals=None, timeout=None, clear_l2=False):
    samples = native(call, var_vals, timeout=timeout, clear_l2=False)
    while True:
      timer.sync(); timer.scrub(); timer.sync()
      sample = next(samples); timer.sync()
      yield sample
  search.time_call = timed


def model_worker(job, folder, guard):
  from tinygrad import Device, Context, TinyJit
  import tg_worker as W
  dry, extract = job['dry'], job['phase'] == 'extract'
  regime, warmup, repeats = job['regime'], job['warmup'], job['repeats']
  dev = Device[Device.DEFAULT]
  if dry and Device.DEFAULT != 'NULL': raise RuntimeError('dry-run requires NULL')
  w = real.build(job['workload'], job['dtype'], 0, tiny=dry)
  kind = w['kind']; args = () if kind == 'prefill' else w['args']
  step = TinyJit(w['train_step' if kind == 'train' else kind])
  def call(): return step(*args)
  if not dry:
    timer = W.GpuTimer('CUDA', repeats, warmup)
    if timer.scrub_bytes != FLUSH: raise RuntimeError('wrong L2 flush size')
    timer.stabilize()
    cold_window = W.ClockWindow(guard, timer); cold_window.begin()
    timer.scrub()
  dev.synchronize(); start = time.perf_counter()
  if extract: corpus = capture(folder)
  elif regime == JEPA:
    entries = json.loads((folder / 'winners.json').read_text())
    if dry:  # exercise the exact KernelBench preopt path without constructing a CUDA timer
      for e in entries:
        ast = pickle.loads((folder / e['ast_file']).read_bytes())
        verify_scheduler(W.base_scheduler(W.preopt_sink(ast, dev.renderer), dev.renderer), e)
    hits = seed_and_audit(entries)
  elif regime == BEAM4: scrub_stock_search(timer)
  with Context(BEAM=4 if regime in (JEPA, BEAM4) else 0):
    prefill = w['prefill']().realize() if kind == 'decode' else None
    first = call(); second = call()  # eager, then capture and execute
    dev.synchronize(); cold = time.perf_counter() - start
  if step.captured is None: raise RuntimeError('TinyJit did not capture')
  res = dict(t_jit_compile_s=cold, jit_captured=True)
  if not dry:
    cold_window.end(); res['cold_clocks'] = check_window(cold_window)
  if extract:
    if not corpus: raise RuntimeError('no BEAM dispatches')
    (folder / 'index.json').write_text(json.dumps({'kernels': list(corpus.values())}))
    return {'t_extract_s': cold}  # includes capture and per-AST serialization
  if regime == JEPA:
    if hits != {e['kernel_hash'] for e in entries}: raise RuntimeError('incomplete JEPA cache coverage')
    res.update(n_unique_kernels=len(entries), n_jepa_hits_in_jit=len(hits), cache_hit_rate=len(hits)/len(entries),
               cache_key_example=entries[0]['key'], scheduler_keys_verified=True, n_heuristic_fallbacks=sum(e['fallback'] for e in entries))
  if dry:
    call(); dev.synchronize()
    return res
  # Snapshot the replayed model, not a separate eager model. Captured loss storage is reused.
  files = []
  def save(t):
    path = folder / f'out{len(files)}.bin'; path.write_bytes(real.EB._out_bytes(t))
    files.append(dict(path=str(path), dtype=t.dtype.name, shape=list(t.shape)))
  if kind == 'train':
    save(first); save(second)
    for _ in range(real.TRAIN_STEPS-2): save(call())
    save(w['head']().contiguous().realize())
  else:
    if prefill is not None: save(prefill)
    save(call())
  for _ in range(warmup): call()
  dev.synchronize(); window = W.ClockWindow(guard, timer); window.begin()
  samples = []
  for _ in range(repeats):
    dev.synchronize(); timer.scrub(); dev.synchronize()
    start = time.perf_counter(); call(); dev.synchronize()
    samples.append(1000 * (time.perf_counter()-start))
  window.end(); stats = real.EB._stats(samples)
  return dict(res, steady_ms_median=stats['median'], steady_ms_iqr=stats['iqr'], steady_times_ms=samples,
              steady_clocks=check_window(window), output_files={'0': files})


def check_window(window):
  gfx, mem, temp, mhz = window.drift()
  if max(gfx, mem) > 3 or temp > 80: raise RuntimeError(f'unsafe timing window {gfx=} {mem=} {temp=}')
  return dict(graphics_drift_pct=gfx, memory_drift_pct=mem, temp_c=temp, graphics_mhz=mhz)


def search_rpc(job, folder):
  """Serve the existing JEPA backend, checking each reconstructed scheduler before scoring."""
  import jepa_search as js
  out, sys.stdout = sys.stdout, sys.stderr
  helper = js._Helper(folder, False, job['repeats'], job['warmup'], True)
  try:
    real.EB._assert_isolation(job['tree'])
    for line in sys.stdin:
      req = json.loads(line); cmd = req.pop('cmd')
      if cmd == 'quit': break
      if cmd == 'load':
        kh = req['kh']; st = helper._k(kh)
        verify_scheduler(st['base'], helper.index[kh])
      if cmd not in ('load', 'time', 'expand', 'validate'): raise ValueError(cmd)
      result = getattr(helper, cmd)(**req)
      if cmd == 'load': result['heuristic_replay'] = [helper.W.opt_to_replay(o) for o in st['heur'].applied_opts]
      print(json.dumps(dict(result, ok=True)), file=out, flush=True)
  finally:
    helper.close()
    if not helper.guard.report.get('ok'): raise RuntimeError(f'search guard rejected: {helper.guard.report.get("problems")}')


def worker(path):
  job = json.loads(path.read_text()); folder = path.parent
  if job['phase'] == 'search': return search_rpc(job, folder)
  from scripts.gpu_guard import GpuGuard
  with (contextlib.nullcontext() if job['dry'] else GpuGuard(timeout_s=120)) as guard:
    real.EB._assert_isolation(job['tree'])
    result = model_worker(job, folder, guard)
  (folder / 'result.json').write_text(json.dumps(result))


# ---- src controller ---------------------------------------------------------------------
def launch(job, folder, phase):
  tree = PATCH if job['regime'] == PATCHED else real.TG_REPO
  path = folder / 'job.json'; path.write_text(json.dumps(dict(job, phase=phase, tree=str(tree))))
  cache = folder / phase; cache.mkdir()
  env = os.environ.copy()
  for k in ('CACHEDB', 'JITBEAM', 'BEAM_MIN_PROGRESS', 'IGNORE_OOB', 'PARALLEL', 'CUDA_CACHE_PATH'):
    env.pop(k, None)
  env.update(XDG_CACHE_HOME=str(cache), CUDA_CACHE_PATH=str(cache/'driver'), PYTHONPATH=str(tree), PYTHONNOUSERSITE='1',
             PYTHONDONTWRITEBYTECODE='1', PYTHONPYCACHEPREFIX=str(cache/'pyc'), DEV='NULL' if job['dry'] else 'CUDA',
             JIT='1', CACHELEVEL='2', BEAM='0', BEAM_ESTIMATE='0', IGNORE_JIT_FIRST_BEAM='0', BEAM_PADTO='0',
             IGNORE_BEAM_CACHE=str(int(job['regime']==BEAM4)), BEAM_UOPS_MAX='6000', BEAM_UPCAST_MAX='256', BEAM_LOCAL_MAX='1024')
  if job['dry']:
    if phase == 'search': raise RuntimeError('no CUDA search in dry-run')
    env.update(CUDA_VISIBLE_DEVICES='', PARALLEL='0')
  cmd = [str(real.TG_PY), str(SCRIPT), '--worker', str(path)]
  if phase == 'search': return subprocess.Popen(cmd, env=env, text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
  subprocess.run(cmd, env=env, check=True, stdout=sys.stderr)
  return json.loads((folder / 'result.json').read_text())


def select(job, folder):
  entries = json.loads((folder / 'index.json').read_text())['kernels']
  if job['dry']:
    for e in entries: e.update(winner=e['heuristic'], fallback=True)
  else:
    import jepa_search as js
    class Backend(js.SubprocessBackend):
      def __init__(self): self.p = launch(job, folder, 'search')
      def load(self, kh):
        data = super().load(kh); self.heuristic = data.pop('heuristic_replay')
        return data
    backend = Backend()
    try:
      # The helper inherited the real device mask. Only the controller loads torch.
      with cpu_scoring():
        import torch
        torch.set_num_threads(2)
        model, scaler, _ = js.load_checkpoint(CKPT)
        searcher = js.JepaBeamSearcher(model, scaler, backend, mode='encoder_score', top_k=4, calibrate=True)
        for e in entries:
          record = searcher.search_kernel(e['kernel_hash'], beam4=False)
          if not record['valid']: raise RuntimeError(f"no numerically valid winner for {e['kernel_hash']}")
          fallback = record['fallback_heuristic']
          e.update(winner=backend.heuristic if fallback else record['selected_replay'], fallback=fallback,
                   atol=record['num_tol_atol'], rtol=record['num_tol_rtol'])
    finally: backend.close()
    if backend.p.returncode != 0: raise RuntimeError('search worker failed')
  (folder / 'winners.json').write_text(json.dumps(entries))
  return entries


@contextlib.contextmanager
def cpu_scoring():
  old = os.environ.get('CUDA_VISIBLE_DEVICES'); os.environ['CUDA_VISIBLE_DEVICES'] = ''
  try: yield
  finally:
    if old is None: os.environ.pop('CUDA_VISIBLE_DEVICES')
    else: os.environ['CUDA_VISIBLE_DEVICES'] = old


def measure(job, folder):
  folder.mkdir(); extract = search = 0.
  if job['regime'] == JEPA:
    extract = launch(job, folder, 'extract')['t_extract_s']
    start = time.perf_counter(); winners = select(job, folder); search = time.perf_counter()-start
  if job['dry']:
    info = launch(job, folder, 'jit') if job['regime'] == JEPA else {}
    jit, step = [(1., 3.), (1.1, 2.9), (1.2, 2.), (2., 1.9)][REGIMES.index(job['regime'])]
    if job['regime'] == JEPA: extract, search = .5, 10.
    info.update(t_jit_compile_s=jit, steady_ms_median=step, steady_ms_iqr=.1)
  else: info = launch(job, folder, 'jit')
  if job['regime'] == JEPA:
    info['selections'] = [{k:v for k,v in e.items() if k not in ('ast_file','key','heuristic')} for e in winners]
  return dict(job, **info, t_extract_s=extract, t_jepa_search_s=search, cold_compile_s=extract+search+info['t_jit_compile_s'])


def benchmark(args):
  pt_rows = json.loads(args.pytorch_json.read_text())['rows'] if args.pytorch_json else []
  report = dict(mode='dry_run' if args.dry_run else 'whole_model_crossover', rows=[], crossovers=[], steps=STEPS,
                hygiene=dict(allow_test_size=False, BEAM_ESTIMATE=0, l2_flush_bytes=FLUSH, warmup=args.warmup, repeats=args.repeats,
                             fresh_xdg_cache=True, sync='Device.synchronize', cold='first execution + capture; decode includes prefill'),
                jepa=dict(checkpoint=str(CKPT), mode='encoder_score', top_k=4, calibrated=True),
                synthetic_tinygrad=args.dry_run, ok=True)
  for name, dt in itertools.product(args.models, args.dtypes):
    group = []
    with tempfile.TemporaryDirectory(prefix='crossover_') as td:
      for regime in REGIMES:
        job = dict(workload=name, dtype=dt, regime=regime, dry=args.dry_run, warmup=args.warmup, repeats=args.repeats)
        row = measure(job, Path(td)/regime)
        if args.dry_run: row.update(status='synthetic', valid=False, allclose=None)
        else:
          files = row.pop('output_files')
          if regime == STOCK: reference = files
          import numpy as np
          parity = real.EB.compare_outputs(reference, files)
          parity['finite'] = all(bool(np.isfinite(real.EB._np_load(f)).all()) for fs in (reference, files) for f in fs['0'])
          parity['allclose'] &= parity['finite']
          row.update(status='measured', valid=parity['allclose'], allclose=parity['allclose'], parity=parity)
          report['ok'] &= row['valid']
        group.append(row)
    for r in pt_rows:
      if (r['workload'],r['dtype']) != (name,dt) or r['mode'] not in PT: continue
      if not r['valid'] or r.get('drift_rejected') or not r.get('parity_allclose'): continue
      if any(x['regime']==r['mode'] for x in group): raise ValueError('duplicate PyTorch row')
      group.append(dict(r, regime=r['mode']))
    report['rows'].extend(group)
    report['crossovers'].extend(comparisons([r for r in group if r['valid'] or r['status']=='synthetic']))
  report['tinygrad_imported'] = 'tinygrad' in sys.modules
  if report['tinygrad_imported']: raise RuntimeError('tinygrad imported by controller')
  return report


def main():
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument('--worker', type=Path, help=argparse.SUPPRESS)
  p.add_argument('--dry-run', action='store_true')
  p.add_argument('--models', nargs='+', choices=real.WORKLOADS, default=['llama_decode','mnist_convnet_train'])
  p.add_argument('--dtypes', nargs='+', choices=real.DEFAULT_DTYPES, default=['bf16'])
  p.add_argument('--warmup', type=int, default=3); p.add_argument('--repeats', type=int, default=15)
  p.add_argument('--pytorch-json', type=Path); p.add_argument('--out-json', type=Path)
  a = p.parse_args()
  if a.worker: return worker(a.worker)
  if not a.dry_run and os.environ.get('CUDA_VISIBLE_DEVICES') == '': p.error('GPU hidden; use --dry-run')
  if a.warmup < 1 or a.repeats < 2: p.error('need >=1 warmup and >=2 repeats')
  report = benchmark(a)
  if a.out_json: real.EB.atomic_write_json(a.out_json, report)
  print(json.dumps(report, allow_nan=False))
  return 0 if report['ok'] else 1


if __name__ == '__main__': raise SystemExit(main())
