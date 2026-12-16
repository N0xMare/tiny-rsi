"""Persistent Axis inference; one isolated, guarded tinygrad session per model.

The helper and its spawn workers must not import zero_ast_search (imports torch).
Only schedules, never device buffers, are retained across kernels.
"""
import base64
import hashlib
import json
import math
import os
from pathlib import Path
import pickle
import subprocess
import sys
from time import perf_counter

if __package__:
  from . import jepa_search as js
else:
  import jepa_search as js

LAB = js.JEPA_LAB
FLUSH = 96 * 1024**2


def entries(folder):
  rows = json.loads((folder/'index.json').read_text())['kernels']
  seen = set()
  for e in rows:
    kh = e['kernel_hash']
    if kh in seen or e['key']['ast'] != kh or e['key']['allow_test_size'] is not False:
      raise ValueError('duplicate or inconsistent full-grid kernel key')
    seen.add(kh)
  if not seen: raise ValueError('empty kernel index')
  return rows


def choose(kh, heuristic, results):
  """First schedule is mandatory, and wins ties. Fail closed on missing telemetry."""
  for r in results:
    drift = [r['clock_drift_gfx_pct'], r['clock_drift_mem_pct']]
    if r['drift_rejected'] or any(not 0 <= x <= 3 for x in drift):
      r.update(valid=False, reason='clock_drift')
    if not 0 < r['max_temp_c'] <= 80: raise RuntimeError('unsafe temperature')
    if r['valid'] and not (0 < r['us'] < math.inf and 0 <= r['iqr'] < math.inf):
      r.update(valid=False, reason='bad_timing')
  if not results or results[0]['replay'] != heuristic or not results[0]['valid']:
    raise RuntimeError(f'unverified heuristic for {kh}')
  best = min((r for r in results if r['valid']), key=lambda r: r['us'])
  return dict(kernel_hash=kh, valid=True, fallback_heuristic=best is results[0], selected_replay=best['replay'],
              num_tol_atol=best['tol_atol'], num_tol_rtol=best['tol_rtol'], out_dtypes=best['out_dtypes'],
              heuristic_us=results[0]['us'], selected_us=best['us'], timed=results)


# ---- tinygrad interpreter only ---------------------------------------------------------------
def _reference(task):
  # Like KernelBench, don't impose a candidate UOp cutoff on mandatory references.
  import tg_worker as W
  idx, kh, sink, opts = task
  s = W.base_scheduler(pickle.loads(sink), W._W['ren'])
  for opt in opts: s.apply_opt(W.replay_to_opt(opt))
  start = perf_counter()
  prg = W.compile_sched(s)
  ms = (perf_counter()-start)*1000
  return idx, pickle.dumps(prg), ms, None, '', None


def submit(pool, W, plans):
  """CompilePool.run accepts only one sink. Queue the entire model on the same
  spawn pool before waiting, so even K=1 can occupy all compile workers."""
  jobs = {}
  for kh, (sink, schedules) in plans.items():
    jobs[kh] = [pool.pool.apply_async(_reference if i <= 0 else W._pool_compile, ((i, kh, sink, seq),))
                for i, seq in enumerate([[], *schedules], -1)]
  return jobs


def _bench(W, timer, ast, heuristic, hprg, nprg):
  # KernelBench eagerly compiles both programs in __init__. Inject only those
  # two calls, in this single-threaded helper, retaining its actual reference
  # execution, input generation, poisoning, comparisons and full-grid timer.
  from unittest.mock import patch
  programs = iter(((heuristic, hprg), ([], nprg)))
  def compiled(s):
    expected, prg = next(programs)
    if [W.opt_to_replay(o) for o in s.applied_opts] != expected: raise RuntimeError('reference replay mismatch')
    return prg
  with patch.object(W, 'compile_sched', compiled):
    return W.KernelBench(timer, ast)


class _BatchHelper(js._Helper):
  def roots(self):
    import canonicalize as C
    from tinygrad.codegen.opt.search import get_kernel_actions
    from eval.whole_model_crossover_bench import verify_scheduler
    self.states = {}
    roots = {}
    for e in entries(self.corpus):
      kh = e['kernel_hash']
      ast = pickle.loads((self.corpus/e['ast_file']).read_bytes())
      sink = self.W.preopt_sink(ast, self.ren)
      base = self.W.base_scheduler(sink, self.ren)
      verify_scheduler(base, e)
      self.states[kh] = (ast, pickle.dumps(sink), base)
      roots[kh] = dict(graph=base64.b64encode(C.serialize_graph(base)).decode(),
                       legal=[self.W.opt_to_replay(s.applied_opts[-1]) for s in
                              get_kernel_actions(base, include_0=False).values()])
    return dict(roots=roots, spec=self.spec)

  def schedules(self, kh, proposals, k):
    base = self.states[kh][2]
    seqs = [self.index[kh]['heuristic']]
    seen = {base.ast.replace(arg=None).key}
    for seq in proposals:
      s = base.copy()
      for depth, action in enumerate(seq):
        try: s.apply_opt(self.W.replay_to_opt(action))
        except Exception:
          # A failed apply can mutate the scheduler. Rebuild the legal prefix.
          seq = seq[:depth]
          s = self._apply(base, seq)
          break
      key = s.ast.replace(arg=None).key
      if not seq or key in seen: continue
      seen.add(key)
      seqs.append(seq)
      if len(seqs) == k+1: break
    return seqs

  def measure(self, kh, schedules, jobs):
    W = self.W
    compiled = [job.get(timeout=3*W.COMPILE_TIMEOUT_S) for job in jobs]
    noopt, *timed = compiled
    kb = _bench(W, self.timer, self.states[kh][0], schedules[0], pickle.loads(timed[0][1]), pickle.loads(noopt[1]))
    window = W.ClockWindow(self.guard, self.timer)
    window.begin()
    results = []
    for seq, (_, blob, ms, _, reason, _) in zip(schedules, timed, strict=True):
      tc = any(a[0] == 'TC' for a in seq)
      row = dict(replay=seq, compile_ms=ms, reason=reason, valid=False, us=None, iqr=None, num_err=None,
                 **self._tol_meta(kb, tc))
      results.append(row)
      if blob is None: continue
      try:
        m = kb.check_and_time(pickle.loads(blob), tc)
      except Exception as exc:
        # Surface asynchronous device errors. Only a clean sync allows us to
        # discard an unsupported candidate and fall back to a verified result.
        self.timer.sync()
        row.update(reason=f'launch_error:{type(exc).__name__}')
        continue
      if not m['ok']:
        row.update(reason=m.get('reason', 'numerical_mismatch'))
      elif len(m['times']) != self.timer.repeats or not all(0 < t < math.inf for t in m['times']):
        row.update(reason='bad_timing')
      else: row.update(valid=True, us=m['median'], iqr=m['iqr'], num_err=m['err'])
    window.end()
    gfx, mem, temp, _ = window.drift()
    if self.timer.gate_timeouts or any(not all(0 < x < math.inf for x in sample) for sample in window.samples):
      raise RuntimeError('bad GPU timing window')
    for r in results:
      r.update(clock_drift_gfx_pct=gfx, clock_drift_mem_pct=mem, max_temp_c=temp, drift_rejected=max(gfx, mem)>3)
    return choose(kh, schedules[0], results)

  def batch(self, proposals, top_k, workers):
    if (self.timer.scrub_bytes != FLUSH or not self.guard.require_persistence or
        self.timer.repeats < 3 or self.timer.warmup < 1): raise RuntimeError('unsafe GPU configuration')
    plans = {kh:(sink, self.schedules(kh, proposals[kh], top_k)) for kh, (_, sink, _) in self.states.items()}
    os.environ['ALLOW_DEVICE_USAGE'] = '0'
    pool = self.W.CompilePool(self.ren, workers)
    try:
      jobs = submit(pool, self.W, plans)
      results = [self.measure(kh, seqs, jobs[kh]) for kh, (_, seqs) in plans.items()]
      self.timer.sync()
      # Guard postflight compares first and last marks. Also reject a transient
      # excursion between otherwise individually stable kernel windows.
      for clock in ('graphics', 'memory'):
        values = [m['gpu']['clocks.current.'+clock] for m in self.guard._marks]
        if 100*(max(values)-min(values))/max(values) > 3: raise RuntimeError('clock_drift across batch')
      return dict(kernels=results)
    except BaseException:
      pool.pool.terminate()
      raise
    finally: pool.close()


def _helper(folder, repeats, warmup):
  out, sys.stdout = sys.stdout, sys.stderr
  h = _BatchHelper(folder, False, repeats, warmup, True)
  try:
    from eval.whole_model_crossover_bench import real
    real.EB._assert_isolation(str(js.REPO/'tinygrad-target'))
    for line in sys.stdin:
      req = json.loads(line)
      cmd = req.pop('cmd')
      if cmd == 'quit': break
      result = {'roots':h.roots, 'batch':h.batch}[cmd](**req)
      for mark in h.guard._marks:
        if mark['foreign_compute_apps'] or mark['gpu']['persistence_mode'] != 'Enabled':
          raise RuntimeError('foreign GPU process or persistence disabled')
      print(json.dumps(dict(result, ok=True), allow_nan=False), file=out, flush=True)
  finally:
    h.close()
    if not h.guard.report.get('ok'): raise RuntimeError('search guard rejected session')


# ---- lab interpreter -----------------------------------------------------------------------
class BatchBackend(js.SubprocessBackend):
  def __init__(self, folder, repeats, warmup):
    cache = folder/'search'
    cache.mkdir()
    env = dict(os.environ, DEV='CUDA', PYTHONPATH=str(js.REPO/'tinygrad-target'), PYTHONNOUSERSITE='1',
               PYTHONDONTWRITEBYTECODE='1', XDG_CACHE_HOME=str(cache), CUDA_CACHE_PATH=str(cache/'driver'),
               GPU_GUARD_ALLOW_NO_PERSIST='0', GPU_GUARD_ALLOW_NAMES='', BEAM='0', BEAM_ESTIMATE='0')
    for key in ('CACHEDB', 'JITBEAM', 'IGNORE_OOB', 'HF_TOKEN'): env.pop(key, None)
    self.p = subprocess.Popen([js.TG_PY, '-B', Path(__file__).resolve(), '--helper', folder.resolve(), str(repeats), str(warmup)],
                              cwd=js.REPO, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)

  def close(self):
    super().close()
    self.p.stdin.close()
    self.p.stdout.close()
    if self.p.wait(): raise RuntimeError('tinygrad helper failed or guard rejected search')


class WarmAxisSearchRunner:
  def __init__(self, checkpoint, device='cpu', *, backend=BatchBackend, started=None):
    start = perf_counter() if started is None else started
    if device not in ('cpu','cuda'): raise ValueError(device)
    if __package__:
      from . import zero_ast_search as z
    else:
      import zero_ast_search as z
    from scripts.gpu_guard import GpuGuard
    from contextlib import nullcontext
    self.z, self.device, self.backend = z, device, backend
    z.torch.set_num_threads(2)
    self.digest = hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest()
    self.model, self.scaler, self.vocab = z.load_checkpoint(checkpoint, LAB/'configs/v3_action_vocab.json', LAB/'data/splits.json')
    with (GpuGuard(timeout_s=120, require_persistence=True, allowed_names=()) if device == 'cuda' else nullcontext()) as guard:
      self.model.to(device)
      self._warmup()
      self._sync()
      if guard:
        guard.mark()
        self._warmup()
        self._sync()
        guard.mark()
    self.daemon_init_s = perf_counter()-start

  def _warmup(self):
    g = dict(nodes=[dict(op='CONST', op_id=1), dict(op='RANGE', op_id=2, axis_type=2, is_reduce=False)],
             edges=dict(src=[0], dst=[1], slot=[0]), graph_features=dict(full_shape=[8], axis_types=[2], reduce_mask=[False]))
    with self.z.torch.inference_mode():
      b = self.z.collate_axis_graphs([g], [self.z.gpu_spec_features([0.]*8)], self.scaler)
      actions = {k:v[:1].unsqueeze(0).to(self.device) for k,v in self.vocab.tensors.items()}
      self.model(b.to(self.device), actions)

  def _sync(self):
    if self.device == 'cuda': self.z.torch.cuda.synchronize()

  def _infer(self, roots, spec):
    proposals = {}
    with self.z.torch.inference_mode():
      for kh, root in roots.items():
        pool = self.z.zero_ast_beam_rollout(self.model, js._decode(root['graph']), self.vocab, root_legal=root['legal'],
                                            scaler=self.scaler, gpu_spec=spec, beam_width=24, branch_factor=24, horizon=4)
        proposals[kh] = pool.top(64, dedup_commuting=True, depth_stratified=True)
    return proposals

  def search(self, folder, *, top_k=2, compile_workers=8, repeats=3, warmup=1):
    if self.model is None: raise RuntimeError('runner closed')
    if top_k not in (1,2) or compile_workers < 1 or repeats < 3 or warmup < 1: raise ValueError('invalid search budget')
    start = perf_counter()
    rows = entries(folder)
    helper = self.backend(folder, repeats, warmup)
    try:
      data = helper._call('roots')
      loaded = perf_counter()
      try: proposals = self._infer(**data)
      finally:
        self._sync()
        if self.device == 'cuda': self.z.torch.cuda.empty_cache()
      inferred = perf_counter()
      records = helper._call('batch', proposals=proposals, top_k=top_k, workers=compile_workers)['kernels']
    finally: helper.close()
    compiled = perf_counter()
    for e,r in zip(rows, records, strict=True):
      if e['kernel_hash'] != r['kernel_hash'] or not r['valid']: raise RuntimeError('invalid winner')
      e.update(winner=r['selected_replay'], fallback=r['fallback_heuristic'], atol=r['num_tol_atol'], rtol=r['num_tol_rtol'])
    (folder/'winners.json').write_text(json.dumps(rows))
    return dict(selections=records, checkpoint_sha256=self.digest, t_search_load_s=loaded-start,
                t_search_infer_s=inferred-loaded, t_search_compile_time_s=compiled-inferred, t_jepa_search_s=perf_counter()-start)

  def close(self):
    if self.model is not None:
      self._sync()
      self.model = None

  def __enter__(self): return self
  def __exit__(self, *args): self.close()


if __name__ == '__main__' and sys.argv[1:2] == ['--helper']:
  _helper(Path(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]))
