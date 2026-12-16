#!/usr/bin/env python3
"""Decoupled BEAM harvester engine (Worker 2B). STDLIB + TINYGRAD ONLY -- runs in tinygrad-target/.venv via `nix develop`.

Architecture (outside tinygrad's beam_search pool):
  * main process  = the single GPU timer (sole CUDA context), holds scripts/gpu_guard.GpuGuard.
  * compile pool  = multiprocessing 'spawn' workers that never open a device: they receive the pickled renderer,
                    rebuild the Scheduler from the pickled pre-opt sink, apply opts and run get_optimized_ast + to_program
                    under a SIGALRM 10 s timeout; hung workers are recycled by a parent-side watchdog.
Timing: persistent 96 MiB L2 scrub before every repeat, full launch grid (allow_test_size=False, never shrunk),
stream gated by cuStreamWaitValue32 so the CUDA events bracket only the kernel (host submit latency excluded).
Output: JSONL records (base64 graphs) consumed by harvester.py (src venv) -> Lance.

Modes: beam | retime | replay-one | compile-batch | replay-batch | make-fixture | gpuinfo

Wave 3 / Worker 3A changes:
  * numerical reference = the UNOPTIMIZED (noopt, applied_opts=()) kernel, run through tinygrad's standard HCQ path; the
    heuristic (hand_coded_optimizations) is still timed for heuristic_us AND checked against noopt.
  * strict tolerances (f32 1e-4/1e-3, f16/bf16 1e-2/1e-2, ints/bools exact); schedules containing OptOps.TC on kernels with
    bf16/f16 operands use explicit TC rounding tolerances (bf16 0.25/0.05, f16 0.05/0.02); NaN/Inf, shape/dtype, unwritten
    outputs always fail closed. `tc_used` is recorded per row.
  * BEAM_PADTO=1 by default (--padto/--no-padto) in main + compile-worker env so PADTO actions are harvested.
  * retime uses the same loaded ClockWindow (reference-load warmup + loaded g.mark()) as beam.
  * throughput: candidates are launched with a direct cuLaunchKernel on the same compute stream (no per-candidate HCQ glue
    compile/link, which was ~40 ms/candidate), candidates are timed as soon as their compile completes (CPU compile overlaps
    GPU timing), and the numerical check uses bytes fast-path + memoryview decoding. Hygiene is unchanged.
"""
from __future__ import annotations
import argparse, base64, ctypes, hashlib, json, math, os, pickle, random, signal, statistics, sys, threading, time, traceback, uuid
from pathlib import Path

HERE = Path(__file__).resolve().parent
JEPA_LAB = HERE.parents[1]
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(JEPA_LAB))

ENV_DEFAULTS = {"IGNORE_BEAM_CACHE": "1", "BEAM_UOPS_MAX": "6000", "BEAM_UPCAST_MAX": "256", "BEAM_LOCAL_MAX": "1024",
                "CACHELEVEL": "0", "PARALLEL": "0"}
BACKENDS = {"cuda": ("CUDA", "cuda_nvrtc"), "ptx": ("CUDA:PTX", "cuda_ptx")}
L2_SCRUB_BYTES = 96 * 1024 * 1024
COMPILE_TIMEOUT_S = 10
# (atol, rtol) per float dtype, keyed by tinygrad's DType.name ('f32', 'f16', 'bf16', ...). Ints/bools: exact.
# NOTE: tinygrad 0.14 names are short ('f32'); the previous long-name keys ('float') made every float output fall into the
# bit-exact branch, so any re-associated fp32 reduction was flagged numerical_mismatch with num_err_max=inf.
TOL = {"f32": (1e-4, 1e-3), "f64": (1e-4, 1e-3), "f16": (1e-2, 1e-2), "bf16": (1e-2, 1e-2)}
# explicit tensor-core rounding tolerances, only for schedules containing OptOps.TC on kernels with bf16/f16 operands
TC_TOL = {"bf16": (0.25, 0.05), "f16": (0.05, 0.02)}
def _tol(dt, tc_tol=None):
  from tinygrad import dtypes
  if not dtypes.is_float(dt): return None
  if tc_tol is not None: return tc_tol
  if dt.name in TOL: return TOL[dt.name]
  return (1e-2, 1e-2) if dt.itemsize <= 2 else (1e-4, 1e-3)   # other narrow floats (fp8 etc.) -> fp16-class tolerance

def _setup_env(backend: str, padto: bool = True):
  for k, v in ENV_DEFAULTS.items(): os.environ[k] = v   # forced: compile timings must be real/uncached
  os.environ["DEV"] = BACKENDS[backend][0]
  # must be set before tinygrad.codegen.opt.search is imported (its action list is built at import); spawn workers inherit it
  os.environ["BEAM_PADTO"] = "1" if padto else "0"

def emit(fh, rec: dict):
  fh.write(json.dumps(rec, default=str) + "\n"); fh.flush()

# ---------------------------------------------------------------------------------------------------- opt (de)serialization
def opt_to_replay(opt) -> list:
  def enc(a):
    if isinstance(a, tuple): return {"t": [enc(x) for x in a]}
    if hasattr(a, "name") and type(a).__name__ == "AxisType": return {"ax": a.name}
    return a
  return [opt.op.name, opt.axis, enc(opt.arg)]

def replay_to_opt(r):
  from tinygrad.codegen.opt import Opt, OptOps
  from tinygrad.uop.ops import AxisType
  def dec(a):
    if isinstance(a, dict) and "t" in a: return tuple(dec(x) for x in a["t"])
    if isinstance(a, dict) and "ax" in a: return AxisType[a["ax"]]
    return a
  return Opt(OptOps[r[0]], r[1], dec(r[2]))

def encode_opts_list(opts, base_sched) -> list[dict]:
  """applied_opts_json payload: canonical encoding per step + exact replay triple."""
  import canonicalize as C
  out, s = [], base_sched.copy()
  for o in opts:
    d = C.encode_opt_action(o, s); d["replay"] = opt_to_replay(o); out.append(d)
    try: s.apply_opt(o)
    except Exception: pass
  return out

# ---------------------------------------------------------------------------------------------------- AST -> scheduler
class _Cap(Exception): pass

def preopt_sink(ast, ren):
  """The sink exactly as tinygrad's apply_opts (and hence beam_search) receives it."""
  import tinygrad.codegen as cg
  orig = cg.apply_opts
  def fake(sink, ren, beam=0): raise _Cap(sink)
  cg.apply_opts = fake
  try: cg.full_rewrite_to_sink(ast, ren, optimize=True)
  except _Cap as e: return e.args[0]
  finally: cg.apply_opts = orig
  raise RuntimeError("apply_opts not reached")

def base_scheduler(sink, ren):
  from tinygrad.codegen.opt.postrange import Scheduler
  s = Scheduler(sink, ren); s.convert_weak_to_global(); return s

def compile_sched(s, name: str = "test"):
  from dataclasses import replace
  from tinygrad.uop.ops import Ops
  from tinygrad.dtype import AddrSpace
  from tinygrad.codegen import to_program
  ast = s.get_optimized_ast(name_override=name)
  dev = s.ren.target.device
  ast = ast.substitute({p: p.replace(arg=replace(p.arg, device=dev)) for p in ast.toposort() if p.op is Ops.PARAM and p.addrspace is not AddrSpace.ALU})
  return to_program(ast, s.ren)

# ---------------------------------------------------------------------------------------------------- compile pool (CPU)
_W: dict = {}
def _pool_init(ren_pkl: bytes):
  _W["ren"] = pickle.loads(ren_pkl); _W["sinks"] = {}

class _Held:
  """Context wrapper for an already-entered GpuGuard (so __exit__ postflight still runs)."""
  def __init__(self, g): self.g = g
  def __enter__(self): return self.g
  def __exit__(self, *a): return self.g.__exit__(*a)

class _Timeout(Exception): pass
def _alarm(signum, frame): raise _Timeout()

def _pool_compile(task):
  """task = (cand_id, sink_key, sink_pkl|None, opts_replay) -> (cand_id, prg_pkl|None, compile_ms, uops, err, graph_t1|None)"""
  cand_id, key, sink_pkl, opts = task
  import canonicalize as C
  ren = _W["ren"]
  if sink_pkl is not None: _W["sinks"] = {key: pickle.loads(sink_pkl)}
  old = signal.signal(signal.SIGALRM, _alarm); signal.alarm(COMPILE_TIMEOUT_S)
  t0 = time.perf_counter(); graph = None
  try:
    s = base_scheduler(_W["sinks"][key], ren)
    for o in opts: s.apply_opt(replay_to_opt(o))
    graph = C.serialize_graph(s)
    t0 = time.perf_counter()
    prg = compile_sched(s)
    cms = (time.perf_counter() - t0) * 1e3
    signal.alarm(0)
    nu = len(prg.src[1].src)
    if nu >= int(os.environ.get("BEAM_UOPS_MAX", "6000")): return cand_id, None, cms, nu, "too_many_uops", graph
    return cand_id, pickle.dumps(prg), cms, nu, "", graph
  except _Timeout: return cand_id, None, (time.perf_counter() - t0) * 1e3, -1, "compile_timeout", graph
  except Exception as e:
    signal.alarm(0)
    kind = "opt_error" if type(e).__name__ == "KernelOptError" else "compile_error"
    return cand_id, None, (time.perf_counter() - t0) * 1e3, -1, f"{kind}:{type(e).__name__}:{str(e)[:200]}", graph
  finally:
    signal.alarm(0); signal.signal(signal.SIGALRM, old)

class CompilePool:
  def __init__(self, ren, workers: int):
    import multiprocessing as mp
    self.ctx, self.ren_pkl, self.workers = mp.get_context("spawn"), pickle.dumps(ren), workers
    self.recycles = self.hangs = 0; self._sent: set = set(); self._start()
  def _start(self):
    self.pool = self.ctx.Pool(self.workers, _pool_init, (self.ren_pkl,), maxtasksperchild=64); self._sent = set()
  def run_iter(self, key: str, sink_pkl: bytes, cands: list[tuple[int, list]]):
    """Submit all candidates, then yield (cid, result) in submission order as each compile finishes, so the GPU timer can
    measure candidate i while workers still compile i+1.. (CPU compile overlapped with GPU timing)."""
    asyncs = [(cid, self.pool.apply_async(_pool_compile, ((cid, key, sink_pkl, opts),))) for cid, opts in cands]
    deadline = time.monotonic() + COMPILE_TIMEOUT_S * 3 + 5 * math.ceil(len(cands) / self.workers) * COMPILE_TIMEOUT_S
    hung = False
    try:
      for cid, a in asyncs:
        try: r = a.get(timeout=max(1.0, deadline - time.monotonic()))
        except Exception as e:   # hung worker (SIGALRM not delivered) or crash -> recycle the pool
          r = (cid, None, float("nan"), -1, f"worker_hang:{type(e).__name__}", None); self.hangs += 1; hung = True
        yield cid, r
    finally:
      if hung: self.pool.terminate(); self.pool.join(); self.recycles += 1; self._start()
  def run(self, key: str, sink_pkl: bytes, cands: list[tuple[int, list]]) -> dict:
    return dict(self.run_iter(key, sink_pkl, cands))
  def close(self):
    self.pool.close(); self.pool.join()

# ---------------------------------------------------------------------------------------------------- GPU timer
def _fmt_of(dt):
  n = dt.name if hasattr(dt, "name") else str(dt)
  return n

def decode_values(mv: memoryview, dt):
  """Zero-Python-loop decode to a sequence of floats/ints (bf16 widened to f32 by byte interleave, exact)."""
  name = dt.name
  b = mv.cast("B") if mv.format != "B" or mv.ndim != 1 else mv
  if name in ("bf16", "bfloat16"):
    w = bytearray(len(b) * 2); w[2::4] = b[0::2]; w[3::4] = b[1::2]   # little-endian: bf16 bits -> high half of f32
    return memoryview(w).cast("f")
  if dt.fmt is None: return b
  return b.cast(dt.fmt)

def compare(ref: memoryview, out: memoryview, dt, tc_tol=None) -> tuple[bool, float]:
  """Fail-closed numerical check of one output buffer. Returns (ok, max_abs_err). Same byte length is required (shape/dtype);
  NaN/Inf must match the reference exactly (NaN<->NaN, same-signed Inf); unwritten (poisoned 0xff) outputs decode as NaN."""
  rb, ob = bytes(ref), bytes(out)
  if len(rb) != len(ob): return False, float("inf")
  tol = _tol(dt, tc_tol)
  if tol is None or (dt.fmt is None and dt.name not in ("bf16", "bfloat16")):
    eq = rb == ob; return eq, 0.0 if eq else float("inf")
  if rb == ob: return True, 0.0   # bit-identical (NaN/Inf positions identical too)
  r, o = decode_values(memoryview(rb), dt), decode_values(memoryview(ob), dt)
  atol, rtol = tol
  err, ok = 0.0, True
  isfin = math.isfinite
  for a, b in zip(o, r):
    if not (isfin(a) and isfin(b)):
      if not ((a != a and b != b) or a == b): ok = False; err = float("inf")
      continue
    d = abs(a - b)
    if d > err: err = d
    if d > atol + rtol * abs(b): ok = False
  return ok, err

def stats(xs: list[float]) -> tuple[float, float, float]:
  med = statistics.median(xs)
  q = statistics.quantiles(xs, n=4, method="inclusive") if len(xs) >= 2 else [med, med, med]
  mean = statistics.fmean(xs); cv = (statistics.pstdev(xs) / mean) if mean > 0 else float("nan")
  return med, q[2] - q[0], cv

class DirectLaunch:
  """One kernel launch = exactly what tinygrad's HCQ glue does for CUDA (cuLaunchKernel on the compute stream
  dev.streams[0] with the same module/function, grid and args) but without compiling a per-candidate host-glue ELF.
  The kernel module comes from CUDADevice.function (cuModuleLoadData of the compiled lib)."""
  def __init__(self, timer, prg, args, var_vals=None):
    from tinygrad.uop.ops import sym_infer
    from tinygrad.dtype import AddrSpace
    cu, var_vals = timer.cuda, var_vals or {}
    self.cu, self.stream = cu, timer.stream
    call = prg.call(*args)
    self.func = ctypes.cast(ctypes.c_void_p(int.from_bytes(timer.dev.function(prg.src[3].arg, prg.src[0].arg.function_name), "little")), cu.CUfunction)
    self.name = prg.src[0].arg.function_name
    self._vals = []
    for p in prg.kernel_params:
      if p.addrspace is AddrSpace.ALU:
        a = call.scalar_arg(p); v = var_vals[a.expr] if a.is_variable else sym_infer(a, var_vals)
        ct = {1: ctypes.c_uint8, 2: ctypes.c_uint16, 4: ctypes.c_uint32, 8: ctypes.c_uint64}[p.dtype.itemsize]
        self._vals.append(ct(int(v) & ((1 << (8 * p.dtype.itemsize)) - 1)))
      else:
        self._vals.append(ctypes.c_uint64(int(args[p.arg.slot].buffer.ensure_allocated().get_buf(timer.device))))
    self._params = (ctypes.c_void_p * max(1, len(self._vals)))(*[ctypes.addressof(v) for v in self._vals])
    gs, ls = prg.arg.launch_dims(call)
    self.gs = tuple(int(sym_infer(x, var_vals)) for x in gs); self.ls = tuple(int(sym_infer(x, var_vals)) for x in ls)
  def __call__(self):
    r = self.cu.cuLaunchKernel(self.func, *self.gs, *self.ls, 0, self.stream, self._params, None)
    if r != 0: raise RuntimeError(f"cuLaunchKernel failed: CUDA error {r}")

class GpuTimer:
  def __init__(self, device: str, repeats=7, warmup=2):
    from tinygrad import Device, Tensor, dtypes
    from tinygrad.runtime.autogen import cuda
    from tinygrad.uop.ops import UOp
    self.cuda, self.dev, self.repeats, self.warmup = cuda, Device[device], repeats, warmup
    self.device = self.dev.device; self.ren = self.dev.renderer
    self.stream = self.dev.streams[0]
    self.e0, self.e1 = cuda.CUevent(), cuda.CUevent()
    for e in (self.e0, self.e1): assert cuda.cuEventCreate(ctypes.byref(e), 0) == 0
    hp = ctypes.c_void_p(); assert cuda.cuMemHostAlloc(ctypes.byref(hp), 4096, 0x02) == 0
    self.dflag = cuda.CUdeviceptr(); assert cuda.cuMemHostGetDevicePointer_v2(ctypes.byref(self.dflag), hp, 0) == 0
    self.flag = (ctypes.c_uint32 * 1).from_address(hp.value)
    self.gate_timeouts = 0; self.scrub_count = 0
    # persistent 96 MiB L2 scrub buffer + in-place (read+write) increment kernel over it
    n = L2_SCRUB_BYTES // 4
    self.scrub_buf = UOp.new_buffer(self.device, n, dtypes.float32)
    from tinygrad.codegen import to_program
    t = Tensor.empty(n, device=self.device)
    ast = (t + 1).schedule_linear().src[0].without_after.src[0]
    prg = to_program(ast, self.ren)
    self.scrub_lin = self.link(prg, [self.scrub_buf, self.scrub_buf])
    self.scrub_launch = DirectLaunch(self, prg, [self.scrub_buf, self.scrub_buf])   # same read+write 96 MiB kernel, direct
    self.scrub_bytes = self.scrub_buf.buffer.nbytes
    # power-heavy reference load (2048^3 fp32 matmul, hand-coded opts) used for warmup + clock sampling under load
    N = 2048
    hb = [UOp.new_buffer(self.device, N * N, dtypes.float32) for _ in range(3)]
    hast = (Tensor.empty(N, N, device=self.device) @ Tensor.empty(N, N, device=self.device)).schedule_linear().src[-1].without_after.src[0]
    hprg = to_program(hast, self.ren)
    self.heavy_lin = self.link(hprg, hb); self._heavy_bufs = hb; self.heavy_launch = DirectLaunch(self, hprg, hb)
    self.sync(); t0 = time.perf_counter()
    for _ in range(3): self.scrub(); self.heavy_launch()
    self.sync(); self.load_iter_s = max((time.perf_counter() - t0) / 3, 1e-4)

  def link(self, prg, args, var_vals=None):
    from tinygrad.uop.ops import UOp, Ops
    from tinygrad.codegen.compile import compile_linear
    from tinygrad.engine.realize import link_linear
    return link_linear(compile_linear(UOp(Ops.LINEAR, src=(prg.call(*args),)), beam=0, profile=False))

  def run(self, lin, var_vals=None):
    if isinstance(lin, DirectLaunch): return lin()
    from tinygrad.engine.realize import pm_exec, ExecContext
    ctx = ExecContext(var_vals or {}, update_stats=False, wait=False, cache=True)
    for c in lin.src: pm_exec.rewrite(c.without_after, ctx)

  def scrub(self): self.scrub_launch(); self.scrub_count += 1
  def sync(self): self.dev.synchronize()

  def time_once(self, lin, var_vals=None) -> float:
    cu = self.cuda
    self.sync(); self.scrub()                      # L2 flush (stream-ordered before the timed kernel)
    self.flag[0] = 0
    assert cu.cuStreamWaitValue32_v2(self.stream, self.dflag, 1, cu.CU_STREAM_WAIT_VALUE_GEQ) == 0
    wd = threading.Timer(2.0, self._release_timeout); wd.start()
    cu.cuEventRecord(self.e0, self.stream); self.run(lin, var_vals); cu.cuEventRecord(self.e1, self.stream)
    self.flag[0] = 1; wd.cancel()
    assert cu.cuEventSynchronize(self.e1) == 0
    self.sync()
    ms = ctypes.c_float(); assert cu.cuEventElapsedTime(ctypes.byref(ms), self.e0, self.e1) == 0
    return ms.value * 1e3
  def _release_timeout(self): self.gate_timeouts += 1; self.flag[0] = 1

  def time_lin(self, lin, var_vals=None) -> list[float]:
    for _ in range(self.warmup): self.run(lin, var_vals)
    self.sync()
    return [self.time_once(lin, var_vals) for _ in range(self.repeats)]

  def stabilize(self, min_s=4.0, max_s=30.0, tol_pct=1.0, window=4):
    """Sustained-load warmup until GPU Boost settles: a cold RTX 5060 Ti boosts to ~2.86 GHz and decays to ~2.65-2.69 GHz
    within a few seconds of load (power/thermal), which is what made the first kernel's window drift 6.3%."""
    from scripts.gpu_guard import query_gpus
    t0, hist = time.monotonic(), []
    while True:
      self.load(0.5, sync=False)                      # sample the clock while the reference load is running
      hist.append(float(query_gpus()[0]["clocks.current.graphics"] or 0)); self.sync()
      w = hist[-window:]
      el = time.monotonic() - t0
      if el >= min_s and len(w) == window and (max(w) - min(w)) / max(max(w), 1) * 100 <= tol_pct: break
      if el >= max_s: break
    self.stabilization = {"seconds": time.monotonic() - t0, "clock_trace_mhz": hist, "stable": (max(w) - min(w)) / max(max(w), 1) * 100 <= tol_pct}
    return self.stabilization

  def load(self, seconds: float, sync=True):
    """Enqueue ~`seconds` of (L2 scrub + 2048^3 matmul) reference load; asynchronous unless sync."""
    for _ in range(max(1, math.ceil(seconds / self.load_iter_s))): self.scrub(); self.heavy_launch()
    if sync: self.sync()

  def warm_gpu(self, seconds=1.5):
    t = time.monotonic()
    while time.monotonic() - t < seconds: self.load(min(0.1, seconds))

def gpu_spec(device: str) -> tuple[list[float], dict]:
  from tinygrad import Device
  from tinygrad.runtime.autogen import cuda
  dev = Device[device]
  def attr(a):
    v = ctypes.c_int(); r = cuda.cuDeviceGetAttribute(ctypes.byref(v), a, dev.cu_device); return v.value if r == 0 else None
  sm = attr(cuda.CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT); l2 = attr(cuda.CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE)
  bus = attr(cuda.CU_DEVICE_ATTRIBUTE_GLOBAL_MEMORY_BUS_WIDTH); smem = attr(cuda.CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR)
  maj, mnr = attr(cuda.CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR), attr(cuda.CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR)
  tot = ctypes.c_size_t(); cuda.cuDeviceTotalMem_v2(ctypes.byref(tot), dev.cu_device)
  from scripts.gpu_guard import query_gpus
  g = query_gpus()[0]
  gclk, mclk = float(g["clocks.max.graphics"]), float(g["clocks.max.memory"])
  mem_bw = mclk * 2 * (bus or 0) / 8 / 1000.0                       # GDDR7: smi reports half data-rate clock
  fp32 = (sm or 0) * 128 * 2 * gclk / 1e6                           # 128 FP32 lanes/SM (Blackwell)
  fp16 = fp32 * 4.0 if (maj or 0) >= 8 else fp32 * 2                 # dense FP16 tensor (fp32 acc) estimate
  spec = [float(sm), (l2 or 0) / 2**20, mem_bw, fp16, fp32, (smem or 0) / 1024, tot.value / 2**30, maj + mnr / 10]
  info = {"name": g["name"], "uuid": g["uuid"], "sm_count": sm, "l2_bytes": l2, "bus_width": bus, "max_graphics_mhz": gclk,
          "max_memory_mhz": mclk, "smem_per_sm": smem, "vram_bytes": tot.value, "cc": f"{maj}.{mnr}",
          "fp16_tflops_note": "derived estimate: 4x fp32 FMA peak", "renderer": type(dev.renderer).__name__}
  return spec, info

# ---------------------------------------------------------------------------------------------------- per-kernel harness
class KernelBench:
  """Deterministic inputs, UNOPTIMIZED (noopt) reference, numerical check + timing for one kernel AST."""
  def __init__(self, timer: GpuTimer, ast):
    from tinygrad.uop.ops import Ops, UOp
    from tinygrad.dtype import AddrSpace
    self.t, self.ast = timer, ast
    self.sink = preopt_sink(ast, timer.ren)
    self.base = base_scheduler(self.sink, timer.ren)
    self.var_vals = {p.expr: int(p.vmax + p.vmin) // 2 for p in self.base.ast.variables()}
    params = {p.arg.slot: p for p in self.base.ast.backward_slice if p.op is Ops.PARAM and p.arg.slot >= 0}
    from tinygrad import dtypes
    self.args = [UOp.const(0, dtypes.int)] * (max(params, default=-1) + 1)
    self.params = params
    for i, p in params.items():
      self.args[i] = UOp.const(self.var_vals[p.expr], p.dtype) if p.addrspace is AddrSpace.ALU else UOp.new_buffer(timer.device, p.max_numel(), p.dtype)
    from tinygrad.codegen.opt.heuristic import hand_coded_optimizations
    from tinygrad.codegen.opt import OptOps
    self.heur = hand_coded_optimizations(self.base.copy())
    hprg = compile_sched(self.heur)
    nprg = compile_sched(self.base.copy())                 # noopt reference: applied_opts == ()
    assert not self.base.applied_opts
    self.outs = list(nprg.arg.outs); self.ins = [i for i in nprg.arg.ins]
    if sorted(hprg.arg.outs) != sorted(self.outs): raise RuntimeError("heuristic/noopt output slots differ")
    self.init = {}
    for i, p in params.items():
      if p.addrspace is AddrSpace.ALU: continue
      self.init[i] = self._make_input(i, p)
    # reference through tinygrad's standard (HCQ-linked) execution path, independent of the DirectLaunch used for timing
    self._restore(sentinel_outs=True); nlin = timer.link(nprg, self.args)
    timer.run(nlin, self.var_vals); timer.sync()
    self.ref = {i: bytes(self.args[i].buffer.as_memoryview()) for i in self.outs}
    for i in self.outs:   # the noopt reference must actually have been written (outputs were poisoned with 0xff)
      if self.ref[i] == b"\xff" * len(self.ref[i]): raise RuntimeError(f"noopt reference output {i} unwritten")
    if set(self.ins) & set(self.outs): self._restore()
    self.noopt_prg = nprg; self.heur_prg = hprg
    self.heur_tc = any(o.op is OptOps.TC for o in self.heur.applied_opts)
    pdt = {self._dt(i).name for i in params if params[i].addrspace is not AddrSpace.ALU}
    self.half_kind = "bf16" if "bf16" in pdt else ("f16" if "f16" in pdt else None)

  def _dt(self, i):
    d = self.params[i].dtype; return d.base if hasattr(d, "base") else d

  def tc_tol(self, tc_used: bool):
    """Explicit TC rounding tolerance iff the schedule uses OptOps.TC on a kernel with bf16/f16 operands, else None (strict)."""
    return TC_TOL[self.half_kind] if tc_used and self.half_kind else None

  def _make_input(self, slot, p):
    from tinygrad import Tensor, dtypes
    from tinygrad.helpers import Context
    n = p.max_numel(); dt = p.dtype.base if hasattr(p.dtype, "base") else p.dtype
    with Context(BEAM=0, DEBUG=0):
      Tensor.manual_seed(1234 + slot)
      if dtypes.is_float(dt): t = (Tensor.rand(n, device=self.t.device) * 2 - 1).cast(dt)
      elif dt == dtypes.bool: t = Tensor.rand(n, device=self.t.device) < 0.5
      else: t = Tensor.randint(n, low=0, high=4, device=self.t.device).cast(dt)
      t = t.contiguous().realize()
    from tinygrad.device import Buffer
    src = t.uop.base.buffer
    keep = Buffer(self.t.device, src.nbytes).ensure_allocated(); keep.copy_from(src)
    return keep

  def _restore(self, sentinel_outs=False):
    from tinygrad.device import Buffer
    for i, b in self.init.items():
      dst = self.args[i].buffer.ensure_allocated()
      if sentinel_outs and i in self.outs and i not in self.ins:
        dst.copy_from(Buffer("PYTHON", dst.nbytes, initial_value=b"\xff" * dst.nbytes))
      elif i in self.ins or not sentinel_outs: dst.copy_from(b)
    # copy_from enqueues on tinygrad's COPY stream while kernels run on the COMPUTE stream (no cross-stream dependency):
    # without this barrier the poison/input copies race the kernel (root cause of the sum(1) NaN "mismatches").
    self.t.sync()

  def check_and_time(self, prg, tc_used: bool = False) -> dict:
    t = self.t
    if sorted(prg.arg.outs) != sorted(self.outs): return {"ok": False, "err": float("inf"), "median": float("nan"), "iqr": float("nan"),
                                                         "cv": float("nan"), "times": [], "reason": "output_slots_differ"}
    lin = DirectLaunch(t, prg, self.args, self.var_vals)
    self._restore(sentinel_outs=True)                     # outputs poisoned -> unwritten elements are caught
    t.run(lin, self.var_vals); t.sync()
    ok, err, tt = True, 0.0, self.tc_tol(tc_used)
    for i in self.outs:
      o, e = compare(memoryview(self.ref[i]), self.args[i].buffer.as_memoryview(), self._dt(i), tt)
      ok &= o; err = max(err, e)
    if set(self.ins) & set(self.outs): self._restore()
    tms = t.time_lin(lin, self.var_vals)
    med, iqr, cv = stats(tms)
    return {"ok": ok, "err": err, "median": med, "iqr": iqr, "cv": cv, "times": tms, "tc_tol": tt}

# ---------------------------------------------------------------------------------------------------- corpus
def load_corpus(corpus: Path, max_kernels: int | None, skip: set[str], only: set[str] | None = None) -> list[dict]:
  idx = json.loads((corpus / "index.json").read_text())["kernels"]
  ks = [k for k in idx if k["kernel_hash"] not in skip and (only is None or k["kernel_hash"] in only)]
  return ks[:max_kernels] if max_kernels else ks

def _snap(g):
  m = g.mark()["gpu"]; return float(m["clocks.current.graphics"] or 0), float(m["clocks.current.memory"] or 0), float(m["temperature.gpu"] or 0)

class ClockWindow:
  """Per-kernel clock window. RTX 5060 Ti DVFS is load-dependent (idle/memory-bound load -> ~2.86 GHz boost, power-heavy
  compute -> ~2.65-2.69 GHz), so clocks are always sampled UNDER the same reference load: every timed block is preceded by
  a ~40 ms reference-load warmup and each g.mark() is taken while ~80 ms of reference load is in flight."""
  def __init__(self, g, timer, warm_s=0.04): self.g, self.t, self.warm_s, self.samples = g, timer, warm_s, []
  def begin(self):
    self.t.load(self.warm_s, sync=False); self.t.load(0.08, sync=False)  # warmup + load covering the nvidia-smi sample
    self.samples.append(_snap(self.g)); self.t.sync()
  def end(self):
    self.t.load(0.08, sync=False); self.samples.append(_snap(self.g)); self.t.sync()
  def drift(self):
    gf = [s[0] for s in self.samples]; mm = [s[1] for s in self.samples]
    d = lambda xs: (max(xs) - min(xs)) / max(max(xs), 1) * 100 if xs else 0.0
    return d(gf), d(mm), max((s[2] for s in self.samples), default=0.0), statistics.median(gf) if gf else 0.0

# ---------------------------------------------------------------------------------------------------- beam mode
def beam_kernel(k, corpus, timer, pool, g, args, meta, fh) -> dict:
  import canonicalize as C
  from tinygrad.codegen.opt.search import get_kernel_actions
  t_k = time.perf_counter()
  ast = pickle.loads((corpus / k["ast_file"]).read_bytes())
  from tinygrad.codegen.opt import OptOps
  kb = KernelBench(timer, ast)
  # per-kernel clock/temperature window
  cw = ClockWindow(g, timer)
  cw.begin(); hres = kb.check_and_time(kb.heur_prg, kb.heur_tc); cw.end()
  heuristic_us = hres["median"]
  sink_pkl, key = pickle.dumps(kb.sink), k["kernel_hash"]
  rng = random.Random(int(hashlib.sha256(key.encode()).hexdigest()[:8], 16))
  beam = [(kb.base, float("inf"))]; rows, lib_cache = [], {}
  n_cands = n_valid = 0; compile_ms_all = []
  for step in range(args.max_steps):
    cands = []
    for parent, _ in beam:
      g_t = C.serialize_graph(parent)
      for s2 in get_kernel_actions(parent, include_0=False).values():
        cands.append((parent, g_t, s2))
    if not cands: break
    if len(cands) > args.max_cands_per_step: cands = rng.sample(cands, args.max_cands_per_step)
    tasks = [(i, [opt_to_replay(o) for o in c[2].applied_opts]) for i, c in enumerate(cands)]
    timed = []; cw.begin()
    for i, (cid, res_i) in enumerate(pool.run_iter(key, sink_pkl, tasks)):   # time each candidate as soon as it compiled
      parent, g_t, s2 = cands[cid]
      _, prg_pkl, cms, nu, err, g_t1 = res_i
      a = s2.applied_opts[-1]
      tc_used = any(o.op is OptOps.TC for o in s2.applied_opts)
      row = dict(meta, transition_id=str(uuid.uuid4()), kernel_hash=key, model_family=k.get("model_family", ""), step=step,
                 uop_graph_t=base64.b64encode(g_t).decode(), uop_graph_t1=base64.b64encode(g_t1 or b"").decode(),
                 opt_action=C.encode_opt_action(a, parent), applied_opts_json=json.dumps(encode_opts_list(s2.applied_opts, kb.base)),
                 valid=False, invalid_reason=err or "", compile_ms=cms, exec_us_median=None, exec_us_iqr=None, exec_us_cv=None,
                 heuristic_us=heuristic_us, log_speedup=None, num_err_max=None, uops=nu, tc_used=tc_used)
      n_cands += 1
      if prg_pkl is not None:
        compile_ms_all.append(cms)
        prg = pickle.loads(prg_pkl); lib = hashlib.sha256(prg.src[3].arg).hexdigest()
        try:
          r = lib_cache.get((lib, tc_used)) or kb.check_and_time(prg, tc_used); lib_cache[(lib, tc_used)] = r
          row.update(exec_us_median=r["median"], exec_us_iqr=r["iqr"], exec_us_cv=r["cv"], num_err_max=r["err"])
          if not r["ok"]: row["invalid_reason"] = "numerical_mismatch_tc" if r.get("tc_tol") else "numerical_mismatch"
          elif not math.isfinite(r["median"]) or r["median"] <= 0: row["invalid_reason"] = "bad_timing"
          else:
            row["valid"] = True; row["log_speedup"] = math.log(heuristic_us / r["median"]); timed.append((s2, r["median"]))
        except Exception as e:
          row["invalid_reason"] = f"runtime_error:{type(e).__name__}:{str(e)[:160]}"
          try: timer.sync()
          except Exception: pass
      n_valid += row["valid"]
      rows.append(row)
    cw.end()
    timed.sort(key=lambda x: x[1])
    if not timed or (beam[0][1] - timed[0][1]) < 0.01: 
      if timed and timed[0][1] < beam[0][1]: beam = timed[:1]
      break
    beam = timed[:args.beam_width]
  d_gfx, d_mem, tmax, gmed = cw.drift()
  drift_bad = d_gfx > 3.0 or d_mem > 3.0 or tmax > 80.0
  for row in rows:
    row.update(gpu_clock_mhz=gmed, gpu_temp_c=tmax)
    if drift_bad and row["valid"]: row["valid"] = False; row["invalid_reason"] = f"clock_drift:{d_gfx:.2f}%gfx/{d_mem:.2f}%mem"
  best = min([r["exec_us_median"] for r in rows if r["valid"]], default=None)
  done = {"type": "kernel_done", "kernel_hash": key, "n_transitions": len(rows), "n_valid": sum(r["valid"] for r in rows),
          "heuristic_us": heuristic_us, "heuristic_cv": hres["cv"], "heuristic_ok": hres["ok"], "heuristic_err": hres["err"],
          "heuristic_tc": kb.heur_tc, "reference": "noopt", "best_us": best,
          "n_padto": sum(r["opt_action"]["op_name"] == "PADTO" for r in rows), "n_tc": sum(r["tc_used"] for r in rows),
          "best_log_speedup": math.log(heuristic_us / best) if best else None, "compile_ms": compile_ms_all,
          "clock_drift_gfx_pct": d_gfx, "clock_drift_mem_pct": d_mem, "drift_rejected": drift_bad,
          "clock_samples_mhz": [x[0] for x in cw.samples], "max_temp_c": tmax,
          "wall_s": time.perf_counter() - t_k, "scrub_bytes": timer.scrub_bytes}
  return rows, done

def beam_kernel_retry(k, corpus, timer, pool, g, args, meta, fh, max_attempts=3) -> dict:
  """Clock hygiene: if the kernel's clock window drifted > 3 % (GPU Boost decay under sustained load), discard ALL its
  measurements and re-run the kernel (fresh warmup) up to `max_attempts`; only the final attempt's rows are emitted."""
  hist, samples = [], []
  for attempt in range(max_attempts):
    rows, done = beam_kernel(k, corpus, timer, pool, g, args, meta, fh)
    hist.append(round(done["clock_drift_gfx_pct"], 2)); samples.append(done["clock_samples_mhz"])
    if not done["drift_rejected"]: break
    timer.warm_gpu(0.3)
  done.update(attempts=attempt + 1, drift_history_pct=hist, drift_attempt_samples_mhz=samples)
  for row in rows: emit(fh, {"type": "transition", **row})
  emit(fh, done); return done

def retime_kernel(k, corpus, timer, g, args, fh):
  """Gate-0 CV: re-time heuristic (+ optional explicit schedules) in `--retime-passes` independent passes."""
  ast = pickle.loads((corpus / k["ast_file"]).read_bytes())
  from tinygrad.codegen.opt import OptOps
  kb = KernelBench(timer, ast)
  scheds = [("heuristic", kb.heur_prg, [opt_to_replay(o) for o in kb.heur.applied_opts], kb.heur_tc)]
  for sj in k.get("_schedules", []):
    s = kb.base.copy()
    for o in sj: s.apply_opt(replay_to_opt(o))
    scheds.append(("given", compile_sched(s), sj, any(o.op is OptOps.TC for o in s.applied_opts)))
  for name, prg, opts, tc in scheds:
    meds, oks, errs = [], [], []
    cw = ClockWindow(g, timer)     # same loaded clock sampling as beam: reference-load warmup + g.mark() under load
    cw.begin()
    for _ in range(args.retime_passes):
      r = kb.check_and_time(prg, tc); meds.append(r["median"]); oks.append(r["ok"]); errs.append(r["err"])
    cw.end()
    d_gfx, d_mem, tmax, gmed = cw.drift()
    emit(fh, {"type": "retime", "kernel_hash": k["kernel_hash"], "schedule": name, "opts": opts, "pass_medians_us": meds,
              "cv_across_passes": statistics.pstdev(meds) / statistics.fmean(meds) if len(meds) > 1 else 0.0,
              "numerical_ok": all(oks), "num_err_max": max(errs), "reference": "noopt", "tc_used": tc,
              "clock_drift_gfx_pct": d_gfx, "clock_drift_mem_pct": d_mem, "max_temp_c": tmax, "gpu_clock_mhz": gmed,
              "clock_samples_mhz": [x[0] for x in cw.samples], "drift_rejected": d_gfx > 3.0 or d_mem > 3.0 or tmax > 80.0})

# ---------------------------------------------------------------------------------------------------- replay-one (ncu helper)
def replay_one(args) -> int:
  """Replay ONE schedule of one corpus kernel (for offline `ncu`): deterministic inputs, compile with the given replay opts,
  launch `--replay-launches` times via DirectLaunch on the compute stream, synchronize, print a JSON line.
  The candidate kernel is always named `test` (compile_sched name_override) so ncu can filter with --kernel-name regex:^test$.
  NO GpuGuard here: the caller (ncu_enricher.py) must hold the exclusive lock and sets TINYRSI_GUARD_HELD=1 (fail closed)."""
  if os.environ.get("TINYRSI_GUARD_HELD") != "1":
    print(json.dumps({"type": "replay_error", "error": "TINYRSI_GUARD_HELD!=1: caller must hold the GpuGuard"})); return 4
  from types import SimpleNamespace
  from tinygrad import Device, Tensor, dtypes
  from tinygrad.uop.ops import Ops, UOp
  from tinygrad.dtype import AddrSpace
  from tinygrad.helpers import Context
  from tinygrad.runtime.autogen import cuda
  k = next(x for x in load_corpus(args.corpus, None, set()) if x["kernel_hash"] == args.kernel_hash)
  ast = pickle.loads((args.corpus / k["ast_file"]).read_bytes())
  dev = Device["CUDA"]; ren = dev.renderer
  s = base_scheduler(preopt_sink(ast, ren), ren)
  opts = json.loads(args.opts_json) if args.opts_json else []
  for o in opts: s.apply_opt(replay_to_opt(o))
  prg = compile_sched(s)
  params = {p.arg.slot: p for p in s.ast.backward_slice if p.op is Ops.PARAM and p.arg.slot >= 0}
  var_vals = {p.expr: int(p.vmax + p.vmin) // 2 for p in s.ast.variables()}
  a = [UOp.const(0, dtypes.int)] * (max(params, default=-1) + 1)
  for i, p in params.items():
    if p.addrspace is AddrSpace.ALU: a[i] = UOp.const(var_vals[p.expr], p.dtype); continue
    dt = p.dtype.base if hasattr(p.dtype, "base") else p.dtype; n = p.max_numel()
    a[i] = UOp.new_buffer(dev.device, n, dt)
    with Context(BEAM=0, DEBUG=0):
      Tensor.manual_seed(1234 + i)
      if dtypes.is_float(dt): t = (Tensor.rand(n, device=dev.device) * 2 - 1).cast(dt)
      elif dt == dtypes.bool: t = Tensor.rand(n, device=dev.device) < 0.5
      else: t = Tensor.randint(n, low=0, high=4, device=dev.device).cast(dt)
      t = t.contiguous().realize()
    a[i].buffer.ensure_allocated().copy_from(t.uop.base.buffer)
  dev.synchronize()
  lin = DirectLaunch(SimpleNamespace(cuda=cuda, stream=dev.streams[0], dev=dev, device=dev.device), prg, a, var_vals)
  for _ in range(args.replay_launches): lin()
  dev.synchronize()
  print(json.dumps({"type": "replay_one", "kernel_hash": args.kernel_hash, "function_name": lin.name, "global_size": lin.gs,
                    "local_size": lin.ls, "launches": args.replay_launches, "n_opts": len(opts)}))
  return 0

# ---------------------------------------------------------------------------------------------------- batched ncu helpers (Worker 3D)
# compile-batch: CPU-only (never opens a CUDA context: the renderer is built from the fully specified target DEV=CUDA::<arch>,
#   identical CUDARenderer/NVRTC(ptx=True) as Device["CUDA"].renderer), so it can run concurrently with an ncu session.
#   Every schedule of a batch gets a unique entry name hzprof_<idx:04d>; one pickle per batch is written atomically.
# replay-batch: opens the CUDA device ONCE, launches each precompiled kernel exactly once (cuModuleLoadData ->
#   cuLaunchKernel -> sync -> cuModuleUnload, buffers freed after every kernel) for a single `ncu --kernel-name regex:^hzprof_`.
TEMPLATE_MAX_ELEMS = 1 << 24      # per-dtype deterministic input template (tiled for bigger buffers) -> bounded VRAM

def _pool_compile_named(task):
  """task = (idx, sink_pkl, opts_replay, name) -> (idx, payload|None, err). payload has everything replay-batch needs."""
  idx, sink_pkl, opts, name = task
  from tinygrad import dtypes
  from tinygrad.uop.ops import Ops, UOp, sym_infer
  from tinygrad.dtype import AddrSpace
  old = signal.signal(signal.SIGALRM, _alarm); signal.alarm(COMPILE_TIMEOUT_S)
  try:
    s = base_scheduler(pickle.loads(sink_pkl), _W["ren"])
    for o in opts: s.apply_opt(replay_to_opt(o))
    prg = compile_sched(s, name)
    signal.alarm(0)
    # identical buffer/var construction as replay_one (lazy buffers: nothing is allocated, no device is opened)
    params = {p.arg.slot: p for p in s.ast.backward_slice if p.op is Ops.PARAM and p.arg.slot >= 0}
    var_vals = {p.expr: int(p.vmax + p.vmin) // 2 for p in s.ast.variables()}
    a = [UOp.const(0, dtypes.int)] * (max(params, default=-1) + 1); bufs = {}
    for i, p in params.items():
      if p.addrspace is AddrSpace.ALU: a[i] = UOp.const(var_vals[p.expr], p.dtype); continue
      dt = p.dtype.base if hasattr(p.dtype, "base") else p.dtype; n = p.max_numel()
      a[i] = UOp.new_buffer(s.ren.target.device, n, dt); bufs[i] = (dt, int(n))
    call = prg.call(*a); kargs = []
    for p in prg.kernel_params:
      if p.addrspace is AddrSpace.ALU:
        sa = call.scalar_arg(p); v = var_vals[sa.expr] if sa.is_variable else sym_infer(sa, var_vals)
        kargs.append(("val", p.dtype.itemsize, int(v) & ((1 << (8 * p.dtype.itemsize)) - 1)))
      else: kargs.append(("buf", p.arg.slot))
    gs, ls = prg.arg.launch_dims(call)
    fn = prg.src[0].arg.function_name
    if fn != name: raise RuntimeError(f"function name {fn!r} != {name!r}")
    return idx, {"func_name": fn, "lib": prg.src[3].arg, "global_size": tuple(int(sym_infer(x, var_vals)) for x in gs),
                 "local_size": tuple(int(sym_infer(x, var_vals)) for x in ls), "bufs": bufs, "kargs": kargs}, ""
  except _Timeout: return idx, None, "compile_timeout"
  except Exception as e: return idx, None, f"compile_error:{type(e).__name__}:{str(e)[:300]}"
  finally:
    signal.alarm(0); signal.signal(signal.SIGALRM, old)

def compile_batch(args) -> int:
  """--todo-json [{transition_id, kernel_hash, opts:[replay triples]}...] -> --batch-dir/batch_00000.pkl ... (B rows each).
  Pickle = list of (idx, transition_id, kernel_hash, func_name, ptx_bytes, global_size, local_size, arg_specs) + errors."""
  import multiprocessing as mp
  from tinygrad.device import Device
  ren = Device.renderer_for("CUDA")                 # device NOT opened (DEV carries the arch)
  todo = json.loads(args.todo_json.read_text()); args.batch_dir.mkdir(parents=True, exist_ok=True)
  ks = {k["kernel_hash"]: k for k in load_corpus(args.corpus, None, set())}
  sinks: dict[str, bytes] = {}
  B = args.batch_size; nb = math.ceil(len(todo) / B) if todo else 0
  ctx = mp.get_context("spawn")
  with ctx.Pool(args.workers, _pool_init, (pickle.dumps(ren),), maxtasksperchild=256) as pool:
    for b in range(nb):
      t0 = time.perf_counter(); rows = todo[b * B:(b + 1) * B]; tasks, pre_err = [], {}
      for i, r in enumerate(rows):
        h = r["kernel_hash"]
        try:
          if h not in sinks:
            ast = pickle.loads((args.corpus / ks[h]["ast_file"]).read_bytes()); sinks[h] = pickle.dumps(preopt_sink(ast, ren))
          tasks.append((i, sinks[h], r["opts"], f"hzprof_{i:04d}"))
        except Exception as e: pre_err[i] = f"preopt_error:{type(e).__name__}:{str(e)[:300]}"
      res = {i: (p, e) for i, p, e in pool.imap_unordered(_pool_compile_named, tasks)}
      entries, errors = [], []
      for i, r in enumerate(rows):
        p, e = res.get(i, (None, pre_err.get(i, "missing")))
        if p is None: errors.append({"idx": i, "transition_id": r["transition_id"], "error": e}); continue
        entries.append({"idx": i, "transition_id": r["transition_id"], "kernel_hash": r["kernel_hash"], **p})
      out = args.batch_dir / f"batch_{b:05d}.pkl"; tmp = out.with_suffix(".tmp")
      tmp.write_bytes(pickle.dumps({"batch": b, "entries": entries, "errors": errors})); os.replace(tmp, out)
      meta = out.with_suffix(".json"); tmp = out.with_suffix(".jtmp")   # tinygrad-free sidecar for the src enricher
      tmp.write_text(json.dumps({"batch": b, "pkl": out.name, "errors": errors, "entries": [{k: e[k] for k in
                     ("idx", "transition_id", "kernel_hash", "func_name", "global_size", "local_size")} for e in entries]}))
      os.replace(tmp, meta)
      print(json.dumps({"type": "compiled_batch", "batch": b, "n": len(rows), "ok": len(entries), "errors": len(errors),
                        "wall_s": round(time.perf_counter() - t0, 3)}), flush=True)
  return 0

def replay_batch(args) -> int:
  """Launch every precompiled kernel of --batch-file exactly once (for ONE ncu session). Deterministic inputs: per-dtype
  template of the same distribution as replay_one (floats U(-1,1), bool p=0.5, ints randint[0,4)), tiled into each buffer.
  NO GpuGuard here: the caller (ncu_enricher.py) must hold the exclusive lock and sets TINYRSI_GUARD_HELD=1 (fail closed)."""
  if os.environ.get("TINYRSI_GUARD_HELD") != "1":
    print(json.dumps({"type": "replay_error", "error": "TINYRSI_GUARD_HELD!=1: caller must hold the GpuGuard"})); return 4
  from tinygrad import Device, Tensor, dtypes
  from tinygrad.helpers import Context
  from tinygrad.runtime.autogen import cuda as cu
  def check(r, what):
    if r != 0: raise RuntimeError(f"{what} failed: CUDA error {r}")
  batch = pickle.loads(args.batch_file.read_bytes())
  dev = Device["CUDA"]; stream = dev.streams[0]
  need: dict = {}
  for e in batch["entries"]:
    for dt, n in e["bufs"].values(): need[dt] = max(need.get(dt, 0), min(n, TEMPLATE_MAX_ELEMS))
  tmpl = {}
  with Context(BEAM=0, DEBUG=0):
    for j, (dt, n) in enumerate(sorted(need.items(), key=lambda x: str(x[0]))):
      Tensor.manual_seed(1234 + j)
      if dtypes.is_float(dt): t = (Tensor.rand(n, device=dev.device) * 2 - 1).cast(dt)
      elif dt == dtypes.bool: t = Tensor.rand(n, device=dev.device) < 0.5
      else: t = Tensor.randint(n, low=0, high=4, device=dev.device).cast(dt)
      t = t.contiguous().realize(); buf = t.uop.base.buffer.ensure_allocated()
      tmpl[dt] = (t, int(buf.get_buf(dev.device)), n * dt.itemsize)
  dev.synchronize(); check(cu.cuCtxSetCurrent(dev.context), "cuCtxSetCurrent")
  n_ok = 0
  for e in batch["entries"]:
    ptrs, mod = {}, None
    try:
      for slot, (dt, n) in e["bufs"].items():
        nb = max(1, n * dt.itemsize); p = cu.CUdeviceptr()
        check(cu.cuMemAlloc_v2(ctypes.byref(p), nb), "cuMemAlloc"); ptrs[slot] = p
        src, tb = tmpl[dt][1], tmpl[dt][2]; off = 0
        while off < n * dt.itemsize:
          c = min(tb, n * dt.itemsize - off); check(cu.cuMemcpyDtoD_v2(cu.CUdeviceptr(p.value + off), cu.CUdeviceptr(src), c), "cuMemcpyDtoD"); off += c
      check(cu.cuCtxSynchronize(), "cuCtxSynchronize")
      mod = cu.CUmodule(); check(cu.cuModuleLoadData(ctypes.byref(mod), e["lib"]), "cuModuleLoadData")
      func = cu.CUfunction(); check(cu.cuModuleGetFunction(ctypes.byref(func), mod, e["func_name"].encode()), "cuModuleGetFunction")
      vals = []
      for ka in e["kargs"]:
        if ka[0] == "buf": vals.append(ctypes.c_uint64(ptrs[ka[1]].value))
        else: vals.append({1: ctypes.c_uint8, 2: ctypes.c_uint16, 4: ctypes.c_uint32, 8: ctypes.c_uint64}[ka[1]](ka[2]))
      params = (ctypes.c_void_p * max(1, len(vals)))(*[ctypes.addressof(v) for v in vals])
      check(cu.cuLaunchKernel(func, *e["global_size"], *e["local_size"], 0, stream, params, None), "cuLaunchKernel")
      check(cu.cuStreamSynchronize(stream), "cuStreamSynchronize")
      n_ok += 1
    except Exception as ex:
      print(json.dumps({"type": "replay_batch_error", "idx": e["idx"], "transition_id": e["transition_id"], "error": f"{type(ex).__name__}: {str(ex)[:300]}"}), flush=True)
      try: cu.cuCtxSynchronize()
      except Exception: pass
    finally:
      if mod is not None: cu.cuModuleUnload(mod)
      for p in ptrs.values(): cu.cuMemFree_v2(p)
  dev.synchronize()
  print(json.dumps({"type": "replay_batch", "batch": batch.get("batch"), "n": len(batch["entries"]), "ok": n_ok}), flush=True)
  return 0

# ---------------------------------------------------------------------------------------------------- fixture
def make_fixture(out: Path):
  """Tiny synthetic 4-family corpus (matmul, reduce-sum, elementwise, softmax) in the phase0_corpus index format."""
  from tinygrad import Tensor
  out.mkdir(parents=True, exist_ok=True)
  try: import canonicalize as C
  except Exception: C = None
  def asts(t):
    return [c.without_after.src[0] for c in t.schedule_linear().src if c.without_after.src[0].op.name == "SINK"]
  if os.environ.get("TINYRSI_FIXTURE") == "irregular":   # PADTO check: irregular matmul M=333, K=113, N=77
    fams = {"matmul_irregular": lambda: asts(Tensor.empty(333, 113) @ Tensor.empty(113, 77))}
  else: fams = {}
  fams = fams or {"matmul": lambda: asts(Tensor.empty(512, 512) @ Tensor.empty(512, 512)),
          "reduce_sum": lambda: asts(Tensor.empty(2048, 1024).sum(1)),
          "elementwise": lambda: asts(Tensor.empty(1 << 20) * Tensor.empty(1 << 20) + Tensor.empty(1 << 20)),
          "softmax": lambda: asts(Tensor.empty(512, 1024).softmax(-1))}
  ks = []
  for fam, fn in fams.items():
    a = fn()[-1]
    h = C.canonicalize_ast(a)["kernel_hash"] if C else hashlib.sha256(pickle.dumps(a)).hexdigest()[:16]
    f = f"{fam}_{h}.pkl"; (out / f).write_bytes(pickle.dumps(a))
    ks.append({"kernel_hash": h, "model_family": f"synthetic_{fam}", "kernel_name": fam, "ast_file": f})
  (out / "index.json").write_text(json.dumps({"kernels": ks}, indent=1))
  print(json.dumps({"fixture": str(out), "kernels": ks}))

# ---------------------------------------------------------------------------------------------------- main
def main(argv=None):
  ap = argparse.ArgumentParser()
  ap.add_argument("--mode", choices=["beam", "retime", "replay-one", "compile-batch", "replay-batch", "make-fixture", "gpuinfo"], default="beam")
  ap.add_argument("--corpus", type=Path); ap.add_argument("--out", type=Path)
  ap.add_argument("--padto", action=argparse.BooleanOptionalAction, default=True, help="BEAM_PADTO=1 (default on)")
  ap.add_argument("--kernel-hash", help="replay-one: corpus kernel"); ap.add_argument("--opts-json", help="replay-one: JSON list of replay triples")
  ap.add_argument("--replay-launches", type=int, default=2)
  ap.add_argument("--batch-file", type=Path, help="replay-batch: pickle from compile-batch")
  ap.add_argument("--todo-json", type=Path, help="compile-batch: JSON rows"); ap.add_argument("--batch-dir", type=Path)
  ap.add_argument("--batch-size", type=int, default=48); ap.add_argument("--arch", default="sm_120", help="compile-batch target arch")
  ap.add_argument("--backend", choices=list(BACKENDS), default="cuda")
  ap.add_argument("--beam-width", type=int, default=4); ap.add_argument("--max-steps", type=int, default=4)
  ap.add_argument("--max-cands-per-step", type=int, default=32); ap.add_argument("--workers", type=int, default=12)
  ap.add_argument("--repeats", type=int, default=7); ap.add_argument("--warmup", type=int, default=2)
  ap.add_argument("--max-kernels", type=int, default=0); ap.add_argument("--skip-hashes", type=Path)
  ap.add_argument("--only-hashes", type=Path, help="retime: JSON {kernel_hash: [[replay opts]...]} or list of hashes")
  ap.add_argument("--retime-passes", type=int, default=5); ap.add_argument("--lock-timeout", type=float, default=120)
  args = ap.parse_args(argv)
  _setup_env(args.backend, args.padto)
  if args.mode == "replay-one": return replay_one(args)
  if args.mode == "replay-batch": return replay_batch(args)
  if args.mode == "compile-batch":
    os.environ["DEV"] = f"CUDA::{args.arch}"      # fully specified target -> renderer without opening the device
    return compile_batch(args)
  if args.out is None: ap.error("--out is required")
  if args.mode == "make-fixture": return make_fixture(args.out)
  from scripts.gpu_guard import GpuGuard, GpuGuardError
  backend_mode = BACKENDS[args.backend][1]
  device = "CUDA"   # DEV=CUDA vs DEV=CUDA:PTX selects the renderer; the device (sole CUDA context) is the same
  args.out.parent.mkdir(parents=True, exist_ok=True)
  fh = open(args.out, "a")
  t_start = time.perf_counter(); summary = {"type": "summary", "backend_mode": backend_mode, "kernels_done": 0, "kernel_errors": []}
  pool = None
  deadline = time.monotonic() + args.lock_timeout
  while True:   # fail closed, but wait (up to --lock-timeout) for the lock / foreign GPU jobs to finish
    g = GpuGuard(timeout_s=max(0.0, deadline - time.monotonic()))
    try: g.__enter__(); break
    except GpuGuardError as e:
      if time.monotonic() >= deadline:
        summary["guard_error"] = str(e); emit(fh, summary); fh.close(); return 3
      time.sleep(5)
  try:
    with _Held(g):
      timer = GpuTimer(device, args.repeats, args.warmup)
      spec, info = gpu_spec(device)
      want = "PTXRenderer" if args.backend == "ptx" else "CUDARenderer"
      if info["renderer"] != want: raise RuntimeError(f"renderer {info['renderer']} != {want} for backend {args.backend}")
      emit(fh, {"type": "gpu_info", "gpu_spec": spec, "info": info, "backend_mode": backend_mode, "env": {k: os.environ[k] for k in [*ENV_DEFAULTS, "BEAM_PADTO"]}, "reference": "noopt",
                "l2_scrub_bytes": timer.scrub_bytes, "allow_test_size": False, "guard_pre": g.report.get("pre", {}).get("gpu")})
      if args.mode == "gpuinfo": return 0
      emit(fh, {"type": "stabilization", **timer.stabilize()})
      skip = set(json.loads(args.skip_hashes.read_text())) if args.skip_hashes else set()
      only = None; sched_map = {}
      if args.only_hashes:
        o = json.loads(args.only_hashes.read_text()); only = set(o); sched_map = o if isinstance(o, dict) else {}
      ks = load_corpus(args.corpus, args.max_kernels or None, skip, only)
      meta = {"backend_mode": backend_mode, "gpu_id": info["uuid"], "gpu_spec": spec}
      if args.mode == "beam": pool = CompilePool(timer.ren, args.workers)
      for k in ks:
        try:
          if args.mode == "beam": beam_kernel_retry(k, args.corpus, timer, pool, g, args, meta, fh)
          else:
            k = dict(k, _schedules=sched_map.get(k["kernel_hash"], [])); retime_kernel(k, args.corpus, timer, g, args, fh)
          summary["kernels_done"] += 1
        except Exception as e:
          summary["kernel_errors"].append({"kernel_hash": k["kernel_hash"], "error": f"{type(e).__name__}: {e}", "tb": traceback.format_exc()[-1500:]})
          emit(fh, {"type": "kernel_error", "kernel_hash": k["kernel_hash"], "error": f"{type(e).__name__}: {e}"})
      summary.update(stabilization=timer.stabilization, gate_timeouts=timer.gate_timeouts, l2_scrubs=timer.scrub_count, l2_scrub_bytes=timer.scrub_bytes)
  except GpuGuardError as e:
    summary["guard_error"] = str(e)
  finally:
    if pool is not None:
      summary.update(pool_recycles=pool.recycles, worker_hangs=pool.hangs); pool.close()
    summary.update(wall_s=time.perf_counter() - t_start, guard={k: g.report.get(k) for k in ("graphics_clock_drift_pct", "memory_clock_drift_pct", "max_temp_c", "problems", "ok")})
    emit(fh, summary); fh.close()
  return 0

if __name__ == "__main__":
  sys.exit(main() or 0)
