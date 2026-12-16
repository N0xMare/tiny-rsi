#!/usr/bin/env python3
"""End-to-end model-step benchmark: base vs patched tinygrad (Worker 6A, Track A -- the "George Hotz" systems-realism check).

Per-kernel geomeans can hide end-to-end regressions (launch/dispatch overhead, fusion changes, compile-time blowups). This tool
measures, for whole model blocks built from src/envs/tinygrad_rsi/workloads.py helpers (Llama GQA attention + SwiGLU,
Whisper encoder layer, ResNet-50 bottleneck, MoE router + experts), on --base-repo and --patch-repo:
  compile_s       : cold-start schedule + codegen + compile + first realize wall time (CACHELEVEL=0 IGNORE_BEAM_CACHE=1, fresh
                    process per tree, input generation excluded), plus kernels launched.
  step_ms_median  : steady-state realized step wall time (TinyJit replay incl. all fused kernels + host/HCQ dispatch), each repeat
                    preceded by Device.synchronize() + a 96 MiB L2 scrub (tg_worker.GpuTimer) + synchronize, wall clock taken only
                    after the closing synchronize; repeats=15 warmup=3; median + IQR; inside GpuGuard + tg_worker.ClockWindow (loaded
                    clock sampling); a timed window with graphics/memory clock drift > 3 % or temp > 80 C is retried, then rejected.
  sum_kernel_us   : informational eager profile pass (GlobalCounters.time_sum_s with DEBUG=2), never inside the timed loop.
  numerics        : outputs (and all leaf gradients for *_fwd_bwd) for 3 seeds are written to disk by each tree and compared by the
                    controller: exact dtype + shape match, NaN/Inf positions equal, |patch-base| <= atol + rtol*|base| (explicit E2E_TOL),
                    and the JIT replay output must be bit-identical to the eager first-realize output (no lazy-eval illusion).
Hygiene: only non-timing phases (compile, numerics) may see idle->active clock changes; the guard's postflight drift is recorded
as a warning for them, while timed windows strictly enforce <= 3 % LOADED drift (ClockWindow). allow_test_size never applies (whole
model steps at full size). BEAM is 0 unless --beam.

Venv isolation: the controller (src/.venv; stdlib + numpy for comparisons; never tinygrad/torch) launches the helper as
  nix develop <repo> --command env PYTHONPATH=<tree> PYTHONPYCACHEPREFIX=<tmp> PYTHONDONTWRITEBYTECODE=1 DEV=CUDA \
      tinygrad-target/.venv/bin/python e2e_bench.py --helper --job J --result R
Modes:
  --list-workloads                     static registry (CPU, no helper)
  --dry-run                            helper with DEV=NULL + CUDA_VISIBLE_DEVICES="": builds every graph, counts leaves/kernels,
                                       NULL-renderer codegen time (no GPU)
  --summarize-verify verify_*.json ... time-weighted speedup sum(base_us)/sum(patch_us) + compile-time delta (pure CPU)
  default                              GPU benchmark base vs patch (needs the exclusive GPU lock)

  CUDA_VISIBLE_DEVICES="" src/.venv/bin/python src/eval/e2e_bench.py --summarize-verify src/runs/tier2/verify_p1.json
  src/.venv/bin/python src/eval/e2e_bench.py --base-repo tinygrad-target --patch-repo src/runs/tier2/worktrees/p1-tc-multi-reduce \
      --out-json src/runs/tier2/e2e_p1.json
"""
from __future__ import annotations
import argparse, json, math, os, shlex, shutil, statistics, subprocess, sys, tempfile, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
JEPA_LAB = HERE.parent
REPO = JEPA_LAB.parent
ENVS = JEPA_LAB / "envs" / "tinygrad_rsi"
TG_REPO = REPO / "tinygrad-target"
TG_PY = TG_REPO / ".venv" / "bin" / "python"
L2_SCRUB_BYTES = 96 * 1024 * 1024
DRIFT_PCT, MAX_TEMP_C = 3.0, 80.0
SEEDS = (0, 1, 2)
DTYPES = ("fp16", "bf16", "fp32")
# explicit base-vs-patch tolerances for whole blocks (different schedules re-associate reductions; TC changes product rounding)
E2E_TOL = {"f32": (1e-3, 1e-3), "f64": (1e-6, 1e-6), "f16": (5e-2, 2e-2), "bf16": (0.25, 0.05)}

# static registry (controller-visible; builders live in the helper). family = workloads.py family; ood = held-out OOD family
WORKLOADS = {
  "llama_block_fwd":     {"family": "llama", "ood": True, "kind": "fwd", "desc": "Llama-3-8B decoder block, TP=2 slice: RMSNorm+GQA(16/4,hd128, interleaved RoPE, causal)+o_proj+res; RMSNorm+SwiGLU(I=7168)+res",
                          "cfg": {"B": 1, "T": 512, "D": 4096, "nh": 16, "nkv": 4, "hd": 128, "I": 7168}},
  "llama_block_fwd_bwd": {"family": "llama", "ood": True, "kind": "fwd_bwd", "desc": "Llama-3-8B decoder block, TP=4 slice, forward + grads of all leaves (loss=mean(out^2))",
                          "cfg": {"B": 1, "T": 256, "D": 4096, "nh": 8, "nkv": 2, "hd": 128, "I": 3584}},
  "whisper_block_fwd":   {"family": "whisper", "ood": True, "kind": "fwd", "desc": "Whisper-small encoder layer: LN+MHA(12 heads, biases, no k bias)+res; LN+GELU MLP(4D)+res",
                          "cfg": {"B": 1, "Te": 1500, "D": 768, "H": 12}},
  "resnet_block_fwd":    {"family": "resnet", "ood": False, "kind": "fwd", "desc": "ResNet-50 bottleneck (in-distribution control): 1x1-BN-ReLU, 3x3-BN-ReLU, 1x1-BN, +res, ReLU",
                          "cfg": {"B": 16, "C": 256, "Cm": 64, "HW": 56}},
  "moe_block_fwd":       {"family": "moe_synth", "ood": True, "kind": "fwd", "desc": "MoE layer on prime dims: router softmax top-k gates + dense gated SwiGLU experts + residual",
                          "cfg": {"N": 333, "D": 1021, "E": 8, "k": 2, "F": 2053}},
}

def atomic_write_json(path, obj) -> None:
  path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
  fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
  with os.fdopen(fd, "w") as f: json.dump(obj, f, indent=1, default=str, allow_nan=True); f.flush(); os.fsync(f.fileno())
  os.replace(tmp, path)

def _stats(xs: list[float]) -> dict:
  med = statistics.median(xs)
  q = statistics.quantiles(xs, n=4, method="inclusive") if len(xs) >= 2 else [med, med, med]
  return {"median": med, "iqr": q[2] - q[0], "q1": q[0], "q3": q[2], "n": len(xs)}

# ====================================================================================================== --summarize-verify (CPU)
def _geomean(xs): return math.exp(sum(math.log(x) for x in xs) / len(xs)) if xs else float("nan")

def summarize_verify(paths: list[Path]) -> dict:
  """verify_patch.py reports -> time-weighted total speedup Σbase_us/Σpatch_us (the end-to-end-relevant number: long kernels
  dominate), next to the per-kernel geomean, per family, and a compile-time delta (per-kernel compile fields if present, else the
  process-replay helper wall time, which compiles the identical kernel set with hand_coded_optimizations on each tree)."""
  files, pooled = [], []
  for p in paths:
    d = json.loads(Path(p).read_text())
    rows = ((d.get("gates") or {}).get("ood_perf") or {}).get("per_kernel") or []
    ok = [r for r in rows if r.get("valid", True) and isinstance(r.get("base_us"), (int, float)) and isinstance(r.get("patch_us"), (int, float))
          and r["base_us"] > 0 and r["patch_us"] > 0 and math.isfinite(r["base_us"]) and math.isfinite(r["patch_us"])]
    fams: dict = {}
    for r in ok: fams.setdefault(r.get("model_family"), []).append(r)
    sb, sp = sum(r["base_us"] for r in ok), sum(r["patch_us"] for r in ok)
    comp: dict = {"source": None}
    kb = [r.get("base_compile_s") for r in rows]; kp = [r.get("patch_compile_s") for r in rows]
    if rows and all(isinstance(x, (int, float)) for x in kb + kp):
      comp.update(source="per_kernel_compile_s", compile_s_base=sum(kb), compile_s_patch=sum(kp))
    else:
      cmds = {c.get("tag"): c for c in d.get("commands", []) if isinstance(c, dict)}
      if "replay_base" in cmds and "replay_patch" in cmds:
        comp.update(source="process_replay_helper_wall_s (proxy)", compile_s_base=cmds["replay_base"].get("wall_s"), compile_s_patch=cmds["replay_patch"].get("wall_s"))
    if isinstance(comp.get("compile_s_base"), (int, float)) and isinstance(comp.get("compile_s_patch"), (int, float)) and comp["compile_s_base"] > 0:
      comp["compile_delta_s"] = comp["compile_s_patch"] - comp["compile_s_base"]
      comp["compile_overhead_pct"] = 100.0 * comp["compile_delta_s"] / comp["compile_s_base"]
    f = {"file": str(p), "branch": d.get("branch"), "patch_accepted": d.get("patch_accepted"), "n_rows": len(rows), "n_valid": len(ok),
         "sum_base_us": sb, "sum_patch_us": sp, "time_weighted_speedup": sb / sp if sp > 0 else float("nan"),
         "geomean_speedup": _geomean([r["base_us"] / r["patch_us"] for r in ok]),
         "per_family": {fa: {"n": len(rs), "sum_base_us": sum(r["base_us"] for r in rs), "sum_patch_us": sum(r["patch_us"] for r in rs),
                             "time_weighted_speedup": sum(r["base_us"] for r in rs) / sum(r["patch_us"] for r in rs)} for fa, rs in sorted(fams.items(), key=lambda x: str(x[0]))},
         "compile": comp}
    files.append(f); pooled += ok
    sb2, sp2 = sum(r["base_us"] for r in pooled), sum(r["patch_us"] for r in pooled)
  return {"mode": "summarize_verify", "files": files, "pooled": {"n_valid": len(pooled), "time_weighted_speedup": (sb2 / sp2) if pooled else float("nan"),
          "note": "pooled across files; only meaningful when all files evaluate the same patch"}}

def summarize_markdown(s: dict) -> str:
  L = ["| verify json | n | Σbase_us | Σpatch_us | time-weighted × | geomean × | compile_s base | compile_s patch | compile Δ% |", "|---|---|---|---|---|---|---|---|---|"]
  g = lambda x, f="{:.4f}": "—" if not isinstance(x, (int, float)) else f.format(x)
  for f in s["files"]:
    c = f["compile"]
    L.append(f"| {Path(f['file']).name} | {f['n_valid']} | {g(f['sum_base_us'], '{:.1f}')} | {g(f['sum_patch_us'], '{:.1f}')} | {g(f['time_weighted_speedup'])} | "
             f"{g(f['geomean_speedup'])} | {g(c.get('compile_s_base'), '{:.2f}')} | {g(c.get('compile_s_patch'), '{:.2f}')} | {g(c.get('compile_overhead_pct'), '{:+.2f}')} |")
  return "\n".join(L) + "\n"

# ====================================================================================================== helper (tinygrad venv)
def _leaf_scale(shape) -> float:
  """Keep activations O(1) through deep blocks: 1-D (norm gains, biases, BN stats) use U(0.5,1.5); weights use U(-1,1)/sqrt(fan_in)."""
  if len(shape) == 1: return 0.0
  if len(shape) == 4 and shape[2] == shape[3] and shape[2] <= 7: return 1.0 / math.sqrt(math.prod(shape[1:]))   # conv weight
  if len(shape) == 2: return 1.0 / math.sqrt(shape[0])
  if len(shape) == 3 and shape[0] <= 64: return 1.0 / math.sqrt(shape[1])                                       # (E,D,F) / (B,T,D)
  return 1.0

class _Leaves:
  """Replaces workloads._E. mode 'empty': Tensor.empty (DEV=NULL dry runs); 'record': seeded realized random leaves;
  'replay': hands out the given tensors in order (the TinyJit arguments)."""
  def __init__(self, mode: str, seed: int = 0, given=None):
    self.mode, self.seed, self.given, self.made = mode, seed, list(given or []), []
  def __call__(self, *shape, dt, grad=False):
    from tinygrad import Tensor
    import workloads as WL
    dtype = WL._dt(dt) if isinstance(dt, str) else dt
    if self.mode == "replay":
      t = self.given[len(self.made)]
      if tuple(t.shape) != tuple(shape) or t.dtype != dtype: raise RuntimeError(f"leaf {len(self.made)} mismatch {t.shape}/{t.dtype} vs {shape}/{dtype}")
    elif self.mode == "empty": t = Tensor.empty(*shape, dtype=dtype)
    else:
      from tinygrad import dtypes
      from tinygrad.helpers import Context
      with Context(BEAM=0, DEBUG=0):
        Tensor.manual_seed(1234 + len(self.made) + 7919 * self.seed)
        s = _leaf_scale(shape); r = Tensor.rand(*shape, dtype=dtypes.float32)
        t = ((r + 0.5) if s == 0.0 else (r * 2 - 1) * s).cast(dtype).contiguous().realize()
    self.made.append(t); return t

def build_workload(name: str, dt: str, leaves: _Leaves) -> list:
  import workloads as WL
  WL._E = leaves                         # every workloads.py builder resolves _E from module globals at call time
  E, c = leaves, WORKLOADS[name]["cfg"]
  if name.startswith("llama_block"):
    (h1,) = WL._gqa_attn_block("llama", c["B"], c["T"], c["D"], c["nh"], c["nkv"], c["hd"], dt, False, False, WL._rope_interleaved, None)
    h = WL._rmsnorm(h1, E(c["D"], dt=dt))
    out = h1 + ((h @ E(c["D"], c["I"], dt=dt)).silu() * (h @ E(c["D"], c["I"], dt=dt))) @ E(c["I"], c["D"], dt=dt)
    if name.endswith("fwd_bwd"): return [out] + WL._grads(WL._loss(out), list(leaves.made))
    return [out]
  if name == "whisper_block_fwd":
    B, Te, D, H = c["B"], c["Te"], c["D"], c["H"]; hd = D // H
    x = E(B, Te, D, dt=dt); h = WL._layernorm(x, E(D, dt=dt), E(D, dt=dt))
    q = (h @ E(D, D, dt=dt) + E(D, dt=dt)).reshape(B, Te, H, hd).transpose(1, 2)
    k = (h @ E(D, D, dt=dt)).reshape(B, Te, H, hd).transpose(1, 2)
    v = (h @ E(D, D, dt=dt) + E(D, dt=dt)).reshape(B, Te, H, hd).transpose(1, 2)
    x = x + WL._attn(q, k, v).transpose(1, 2).reshape(B, Te, D) @ E(D, D, dt=dt) + E(D, dt=dt)
    h = WL._layernorm(x, E(D, dt=dt), E(D, dt=dt))
    return [x + (h @ E(D, 4 * D, dt=dt) + E(4 * D, dt=dt)).gelu() @ E(4 * D, D, dt=dt) + E(D, dt=dt)]
  if name == "resnet_block_fwd":
    B, C, Cm, HW = c["B"], c["C"], c["Cm"], c["HW"]
    bn = lambda y, ch: y.batchnorm(E(ch, dt=dt), E(ch, dt=dt), E(ch, dt=dt), E(ch, dt=dt))
    x = E(B, C, HW, HW, dt=dt)
    y = bn(x.conv2d(E(Cm, C, 1, 1, dt=dt)), Cm).relu()
    y = bn(y.conv2d(E(Cm, Cm, 3, 3, dt=dt), padding=1), Cm).relu()
    return [(bn(y.conv2d(E(C, Cm, 1, 1, dt=dt)), C) + x).relu()]
  if name == "moe_block_fwd":
    N, D, NE, K, F = c["N"], c["D"], c["E"], c["k"], c["F"]
    x = E(N, D, dt=dt)
    p = (x @ E(D, NE, dt=dt)).float().softmax(-1)
    thr = p.topk(K, dim=-1)[0][:, -1:]
    g = (p >= thr).where(p, 0.0); g = g / g.sum(-1, keepdim=True)
    xe = x.unsqueeze(0).expand(NE, N, D)
    y = ((xe @ E(NE, D, F, dt=dt)).silu() * (xe @ E(NE, D, F, dt=dt))) @ E(NE, F, D, dt=dt)
    return [x + (g.T.reshape(NE, N, 1).cast(y.dtype) * y).sum(0)]
  raise KeyError(name)

def _assert_isolation(tree: str) -> str:
  import tinygrad
  f = Path(tinygrad.__file__).resolve()
  if Path(tree).resolve() not in f.parents: raise RuntimeError(f"tinygrad imported from {f}, expected under {tree}")
  if "torch" in sys.modules: raise RuntimeError("torch loaded in the tinygrad helper (venv isolation violated)")
  return str(f)

def _out_bytes(t) -> bytes: return bytes(t.uop.base.buffer.as_memoryview())

def _h_dry(job: dict) -> dict:
  from tinygrad import Tensor
  out = {}
  for name, dt in job["items"]:
    rec: dict = {"workload": name, "dtype": dt}
    try:
      lv = _Leaves("empty"); t0 = time.perf_counter(); outs = build_workload(name, dt, lv); rec["build_s"] = time.perf_counter() - t0
      rec.update(n_leaves=len(lv.made), leaf_bytes=sum(math.prod(t.shape) * t.dtype.itemsize for t in lv.made), n_outputs=len(outs),
                 out_shapes=[list(o.shape) for o in outs], out_dtypes=[o.dtype.name for o in outs])
      t0 = time.perf_counter(); lin = outs[0].schedule_linear(*outs[1:]); rec["schedule_s"] = time.perf_counter() - t0
      rec["n_kernels"] = len(lin.src)
      if job.get("null_realize", True):
        from tinygrad.helpers import GlobalCounters
        outs = build_workload(name, dt, _Leaves("empty")); k0 = GlobalCounters.kernel_count
        t0 = time.perf_counter(); Tensor.realize(*outs); rec["null_compile_s"] = time.perf_counter() - t0
        rec["null_kernels_run"] = GlobalCounters.kernel_count - k0
      rec["ok"] = True
    except Exception as e:
      import traceback
      rec.update(ok=False, error=f"{type(e).__name__}: {e}"[:400], traceback=traceback.format_exc()[-1500:])
    out[f"{name}:{dt}"] = rec
  return {"items": out}

def _h_bench(job: dict) -> dict:
  sys.path.insert(0, str(JEPA_LAB))
  import tg_worker as W
  from scripts.gpu_guard import GpuGuard, GpuGuardError
  from tinygrad import Tensor, Device, TinyJit
  from tinygrad.helpers import GlobalCounters, Context, getenv
  name, dt, work = job["workload"], job["dtype"], Path(job["work"])
  res: dict = {"workload": name, "dtype": dt, "env": {k: os.environ.get(k) for k in ("DEV", "CACHELEVEL", "IGNORE_BEAM_CACHE", "BEAM", "JIT")}}
  g = GpuGuard(timeout_s=job.get("lock_timeout", 120)); g.__enter__()
  try:
    res["tinygrad_file"] = _assert_isolation(job["tree"])
    dev = Device["CUDA"]; res["jit"] = getenv("JIT", 1)
    # ---- cold start: compile + first realize (inputs generated + synchronized first, excluded) -----------------------------------
    t0 = time.perf_counter(); leaves = list(_make_leaves(name, dt, job["seeds"][0])); dev.synchronize()
    res["leaf_gen_s"] = time.perf_counter() - t0       # seeded realized leaves (RNG kernels) -- excluded from compile_s
    k0 = GlobalCounters.kernel_count
    t0 = time.perf_counter(); outs = [o.contiguous() for o in build_workload(name, dt, _Leaves("replay", given=leaves))]; Tensor.realize(*outs); dev.synchronize()
    res["compile_s"] = time.perf_counter() - t0; res["cold_kernels"] = GlobalCounters.kernel_count - k0
    eager0 = [_out_bytes(o) for o in outs]
    res.update(n_leaves=len(leaves), out_dtypes=[o.dtype.name for o in outs], out_shapes=[list(o.shape) for o in outs])
    del outs
    # ---- informational eager profile: per-kernel device time sum (DEBUG=2 waits per kernel; never timed) -------------------------
    try:
      import contextlib, io
      ts0 = GlobalCounters.time_sum_s
      with Context(DEBUG=2), contextlib.redirect_stdout(io.StringIO()):
        o = [t.contiguous() for t in build_workload(name, dt, _Leaves("replay", given=leaves))]; Tensor.realize(*o); dev.synchronize()
      res["sum_kernel_us_eager"] = (GlobalCounters.time_sum_s - ts0) * 1e6; del o
    except Exception as e: res["sum_kernel_us_eager_error"] = str(e)[:200]
    # ---- steady state: TinyJit step ----------------------------------------------------------------------------------------------
    @TinyJit
    def step(*args):
      return [o.contiguous() for o in build_workload(name, dt, _Leaves("replay", given=args))]
    timer = W.GpuTimer("CUDA", job["repeats"], job["warmup"]); res["stabilization"] = timer.stabilize(); res["l2_scrub_bytes"] = timer.scrub_bytes
    hist = []
    for attempt in range(job.get("max_attempts", 3)):
      for _ in range(job["warmup"]): step(*leaves)
      dev.synchronize()
      cw = W.ClockWindow(g, timer); cw.begin(); times = []
      for _ in range(job["repeats"]):
        dev.synchronize(); timer.scrub(); dev.synchronize()
        t0 = time.perf_counter(); o = step(*leaves); dev.synchronize(); times.append((time.perf_counter() - t0) * 1e3)
      cw.end(); d_gfx, d_mem, tmax, gmed = cw.drift(); hist.append({"gfx": d_gfx, "mem": d_mem, "tmax": tmax})
      rejected = d_gfx > DRIFT_PCT or d_mem > DRIFT_PCT or tmax > MAX_TEMP_C
      if not rejected: break
      timer.warm_gpu(0.5)
    st = _stats(times)
    res.update(step_ms_median=st["median"], step_ms_iqr=st["iqr"], step_ms_q1=st["q1"], step_ms_q3=st["q3"], step_times_ms=times,
               clock_drift_gfx_pct=d_gfx, clock_drift_mem_pct=d_mem, max_temp_c=tmax, gpu_clock_mhz=gmed, drift_rejected=rejected,
               attempts=attempt + 1, drift_history=hist, repeats=job["repeats"], warmup=job["warmup"])
    jit0 = [_out_bytes(x) for x in o]
    res["jit_replay_bitexact_vs_eager"] = jit0 == eager0
    # ---- numerics: outputs per seed through the JIT (fresh leaves) ---------------------------------------------------------------
    files = {}
    for s in job["seeds"]:
      lvs = leaves if s == job["seeds"][0] else [l for l in _make_leaves(name, dt, s)]
      o = step(*lvs); dev.synchronize()
      fl = []
      for i, x in enumerate(o):
        p = work / f"{job['tag']}_s{s}_o{i}.bin"; p.write_bytes(_out_bytes(x)); fl.append({"path": str(p), "dtype": x.dtype.name, "shape": list(x.shape)})
      files[str(s)] = fl
      if s != job["seeds"][0]: del lvs
    res["output_files"] = files
  finally:
    try: g.__exit__(None, None, None)
    except GpuGuardError as e:    # postflight compares idle preflight vs end: memory-clock idle->active changes are non-fatal here;
      probs = [p for p in g.report.get("problems", []) if "clock drift" not in p]   # timed windows were gated by ClockWindow
      res["guard_postflight_warning"] = str(e)[:300]
      if probs: res["guard_fatal"] = probs
    res["guard"] = {k: g.report.get(k) for k in ("graphics_clock_drift_pct", "memory_clock_drift_pct", "max_temp_c", "problems", "ok")}
  return res

def _make_leaves(name, dt, seed):
  lv = _Leaves("record", seed=seed); build_workload(name, dt, lv); return lv.made

def helper_main(job_path: Path, result_path: Path) -> int:
  job = json.loads(Path(job_path).read_text()); t0 = time.time(); rc = 0
  sys.path.insert(0, str(ENVS))
  try:
    os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
    from tinygrad import Device  # noqa: F401  (env vars were set by the controller before interpreter start)
    tf = _assert_isolation(job["tree"])
    res = _h_dry(job) if job["mode"] == "dry" else _h_bench(job)
    res["tinygrad_file"] = tf; _assert_isolation(job["tree"])
  except BaseException as e:
    import traceback
    res = {"error": f"{type(e).__name__}: {e}"[:1000], "traceback": traceback.format_exc()[-3000:]}; rc = 2
  res.update(mode=job["mode"], tree=job["tree"], helper_wall_s=round(time.time() - t0, 2), python=sys.executable, torch_loaded="torch" in sys.modules)
  atomic_write_json(result_path, res)
  return rc

# ====================================================================================================== controller
def run_helper(tree: Path, job: dict, gpu: bool, work: Path, tag: str, use_nix: bool = True, extra_env: dict | None = None,
               timeout_s: int = 4 * 3600, dev: str = "CUDA") -> tuple[dict, dict]:
  job = dict(job, tree=str(Path(tree).resolve()), tag=tag, work=str(work))
  jp, rp, pyc = work / f"{tag}.job.json", work / f"{tag}.result.json", work / f"pycache_{tag}"
  atomic_write_json(jp, job)
  if rp.exists(): rp.unlink()
  envs = [f"PYTHONPATH={Path(tree).resolve()}", f"PYTHONPYCACHEPREFIX={pyc}", "PYTHONDONTWRITEBYTECODE=1", "PYTHONNOUSERSITE=1",
          f"DEV={dev if gpu else 'NULL'}"] + [f"{k}={v}" for k, v in (extra_env or {}).items()]
  if not gpu: envs.append("CUDA_VISIBLE_DEVICES=")
  cmd = ["env", *envs, str(TG_PY), str(Path(__file__).resolve()), "--helper", "--job", str(jp), "--result", str(rp)]
  if use_nix: cmd = ["nix", "develop", str(REPO), "--command"] + cmd
  env = dict(os.environ); env.pop("PYTHONPATH", None)
  if gpu: env.pop("CUDA_VISIBLE_DEVICES", None)
  else: env["CUDA_VISIBLE_DEVICES"] = ""
  rec = {"tag": tag, "cmd": shlex.join(cmd), "gpu": gpu}; t0 = time.time()
  try:
    p = subprocess.run(cmd, cwd=str(REPO), env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=timeout_s)
    rec.update(returncode=p.returncode, stderr_tail=p.stderr[-2000:])
  except subprocess.TimeoutExpired: rec.update(returncode=None, error="timeout")
  rec["wall_s"] = round(time.time() - t0, 2); shutil.rmtree(pyc, ignore_errors=True)
  out = json.loads(rp.read_text()) if rp.exists() else {"error": f"no helper result (rc={rec.get('returncode')}): {rec.get('stderr_tail', '')[-800:]}"}
  return out, rec

def _np_load(f: dict):
  import numpy as np
  raw = np.fromfile(f["path"], dtype=np.uint16 if f["dtype"] in ("bf16", "bfloat16") else
                    {"f16": np.float16, "f32": np.float32, "f64": np.float64, "i32": np.int32, "i64": np.int64, "bool": np.bool_, "u8": np.uint8}.get(f["dtype"], np.uint8))
  if f["dtype"] in ("bf16", "bfloat16"): raw = (raw.astype(np.uint32) << 16).view(np.float32)
  return raw

def compare_outputs(base_files: dict, patch_files: dict) -> dict:
  """Per seed / output: dtype + shape must match exactly; NaN/Inf positions equal; |p-b| <= atol + rtol*|b| (E2E_TOL)."""
  import numpy as np
  res = {"dtype_match": True, "shape_match": True, "allclose": True, "max_output_err": 0.0, "max_rel_err": 0.0, "per_seed": {}, "tolerances": E2E_TOL}
  if set(base_files) != set(patch_files): res.update(allclose=False, error="seed sets differ"); return res
  for s in sorted(base_files):
    bl, pl = base_files[s], patch_files[s]
    if len(bl) != len(pl): res.update(allclose=False, shape_match=False); continue
    rows = []
    for bf, pf in zip(bl, pl):
      r = {"dtype": bf["dtype"], "patch_dtype": pf["dtype"], "shape": bf["shape"]}
      if bf["dtype"] != pf["dtype"]: res["dtype_match"] = res["allclose"] = False; rows.append(r); continue
      if bf["shape"] != pf["shape"]: res["shape_match"] = res["allclose"] = False; rows.append(r); continue
      b, p = _np_load(bf).astype(np.float64), _np_load(pf).astype(np.float64)
      fb, fp = np.isfinite(b), np.isfinite(p)
      nonfin_ok = bool(np.array_equal(fb, fp) and np.array_equal(np.isnan(b), np.isnan(p)) and np.array_equal(b[~fb & ~np.isnan(b)], p[~fp & ~np.isnan(p)]))
      d = np.abs(p - b)[fb & fp]; ref = np.abs(b[fb & fp])
      atol, rtol = E2E_TOL.get(bf["dtype"], (0.0, 0.0))
      ok = nonfin_ok and bool(np.all(d <= atol + rtol * ref))
      mx = float(d.max()) if d.size else 0.0; rm = mx / float(ref.max()) if ref.size and ref.max() > 0 else 0.0
      r.update(max_abs_err=mx, rel_err=rm, nonfinite_ok=nonfin_ok, ok=ok, atol=atol, rtol=rtol)
      res["max_output_err"] = max(res["max_output_err"], mx); res["max_rel_err"] = max(res["max_rel_err"], rm); res["allclose"] &= ok
      rows.append(r)
    res["per_seed"][s] = rows
  return res

def bench_row(name: str, dt: str, b: dict, p: dict, num: dict) -> dict:
  row = {"workload": name, "dtype": dt, "family": WORKLOADS[name]["family"], "ood": WORKLOADS[name]["ood"],
         "step_ms_base": b.get("step_ms_median"), "step_ms_patch": p.get("step_ms_median"), "step_iqr_base": b.get("step_ms_iqr"),
         "step_iqr_patch": p.get("step_ms_iqr"), "compile_s_base": b.get("compile_s"), "compile_s_patch": p.get("compile_s"),
         "sum_kernel_us_base": b.get("sum_kernel_us_eager"), "sum_kernel_us_patch": p.get("sum_kernel_us_eager"),
         "kernels_base": b.get("cold_kernels"), "kernels_patch": p.get("cold_kernels"), "max_output_err": num.get("max_output_err"),
         "dtype_match": num.get("dtype_match") and b.get("out_dtypes") == p.get("out_dtypes"), "allclose": num.get("allclose"),
         "jit_bitexact": bool(b.get("jit_replay_bitexact_vs_eager") and p.get("jit_replay_bitexact_vs_eager")),
         "drift_rejected": bool(b.get("drift_rejected") or p.get("drift_rejected")), "errors": [x for x in (b.get("error"), p.get("error")) if x]}
  if row["step_ms_base"] and row["step_ms_patch"]: row["speedup_x"] = row["step_ms_base"] / row["step_ms_patch"]
  if row["compile_s_base"] and row["compile_s_patch"]: row["compile_overhead_pct"] = 100 * (row["compile_s_patch"] / row["compile_s_base"] - 1)
  row["valid"] = not row["errors"] and not row["drift_rejected"] and bool(row["allclose"]) and bool(row["dtype_match"]) and row["jit_bitexact"]
  return row

def bench_markdown(rows: list[dict]) -> str:
  g = lambda x, f="{:.3f}": "—" if not isinstance(x, (int, float)) else f.format(x)
  L = ["| workload | dtype | step_ms base | step_ms patch | speedup_x | compile_s base | compile_s patch | compile Δ% | max_output_err | dtype_match | valid |",
       "|---|---|---|---|---|---|---|---|---|---|---|"]
  for r in rows:
    L.append(f"| {r['workload']} | {r['dtype']} | {g(r['step_ms_base'])} ±{g(r['step_iqr_base'])} | {g(r['step_ms_patch'])} ±{g(r['step_iqr_patch'])} | "
             f"{g(r.get('speedup_x'), '{:.4f}')} | {g(r['compile_s_base'], '{:.2f}')} | {g(r['compile_s_patch'], '{:.2f}')} | {g(r.get('compile_overhead_pct'), '{:+.1f}')} | "
             f"{g(r['max_output_err'], '{:.3g}')} | {r['dtype_match']} | {r['valid']} |")
  v = [r for r in rows if r["valid"] and r.get("speedup_x")]
  if v:
    tb, tp = sum(r["step_ms_base"] for r in v), sum(r["step_ms_patch"] for r in v)
    L += ["", f"total step time (valid rows): base {tb:.3f} ms, patch {tp:.3f} ms → {tb / tp:.4f}× ; geomean {_geomean([r['speedup_x'] for r in v]):.4f}×"]
  return "\n".join(L) + "\n"

def parse_items(workloads: list[str], dtypes: list[str]) -> list[tuple[str, str]]:
  for w in workloads:
    if w not in WORKLOADS: raise SystemExit(f"unknown workload {w!r}; choose from {list(WORKLOADS)}")
  for d in dtypes:
    if d not in DTYPES: raise SystemExit(f"unknown dtype {d!r}")
  return [(w, d) for w in workloads for d in dtypes]

def build_parser():
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument("--helper", action="store_true"); ap.add_argument("--job"); ap.add_argument("--result")
  ap.add_argument("--list-workloads", action="store_true"); ap.add_argument("--dry-run", action="store_true")
  ap.add_argument("--summarize-verify", nargs="+", type=Path)
  ap.add_argument("--base-repo", type=Path, default=TG_REPO); ap.add_argument("--patch-repo", type=Path)
  ap.add_argument("--workloads", nargs="+", default=list(WORKLOADS)); ap.add_argument("--dtypes", nargs="+", default=["bf16", "fp32"])
  ap.add_argument("--repeats", type=int, default=15); ap.add_argument("--warmup", type=int, default=3)
  ap.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS)); ap.add_argument("--beam", type=int, default=0)
  ap.add_argument("--no-null-realize", action="store_true"); ap.add_argument("--no-nix", action="store_true")
  ap.add_argument("--dev", default="CUDA", help="tinygrad DEV backend for GPU benchmark (e.g. CUDA or CUDA:PTX)")
  ap.add_argument("--lock-timeout", type=float, default=120); ap.add_argument("--work-dir", type=Path); ap.add_argument("--keep-outputs", action="store_true")
  ap.add_argument("--out-json", type=Path)
  return ap

def main(argv=None) -> int:
  args = build_parser().parse_args(argv)
  if args.helper: return helper_main(Path(args.job), Path(args.result))
  if args.list_workloads:
    print(json.dumps({"workloads": WORKLOADS, "dtypes": list(DTYPES), "default_dtypes": ["bf16", "fp32"]}, indent=1)); return 0
  if args.summarize_verify:
    s = summarize_verify(args.summarize_verify); md = summarize_markdown(s)
    if args.out_json: atomic_write_json(args.out_json, s); args.out_json.with_suffix(".md").write_text(md)
    print(md); return 0
  items = parse_items(args.workloads, args.dtypes)
  work = Path(args.work_dir or tempfile.mkdtemp(prefix="e2e_bench_", dir="/tmp")); work.mkdir(parents=True, exist_ok=True)
  if args.dry_run:
    trees = [("base", args.base_repo)] + ([("patch", args.patch_repo)] if args.patch_repo else [])
    rep = {"mode": "dry_run", "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "trees": {}, "commands": []}
    for tag, tree in trees:
      r, c = run_helper(tree, {"mode": "dry", "items": items, "null_realize": not args.no_null_realize}, False, work, f"dry_{tag}", not args.no_nix)
      rep["trees"][tag] = r; rep["commands"].append(c)
    ok = all(not r.get("error") and all(i.get("ok") for i in r.get("items", {}).values()) for r in rep["trees"].values())
    rep["ok"] = ok
    if args.out_json: atomic_write_json(args.out_json, rep)
    print(json.dumps({t: {k: {f: v.get(f) for f in ("ok", "n_leaves", "n_kernels", "null_compile_s", "out_dtypes", "error")} for k, v in r.get("items", {}).items()} | ({"error": r["error"]} if r.get("error") else {})
                      for t, r in rep["trees"].items()}, indent=1))
    return 0 if ok else 1
  if not args.patch_repo: raise SystemExit("--patch-repo is required for the GPU benchmark")
  if os.environ.get("CUDA_VISIBLE_DEVICES") == "": raise SystemExit("GPU benchmark requested but CUDA_VISIBLE_DEVICES='' (use --dry-run)")
  env = {"CACHELEVEL": "0", "IGNORE_BEAM_CACHE": "1", "BEAM": str(args.beam)}
  rows, raw, cmds = [], {}, []
  for name, dt in items:
    pair = {}
    for tag, tree in (("base", args.base_repo), ("patch", args.patch_repo)):
      job = {"mode": "bench", "workload": name, "dtype": dt, "repeats": args.repeats, "warmup": args.warmup, "seeds": args.seeds, "lock_timeout": args.lock_timeout}
      r, c = run_helper(tree, job, True, work, f"{tag}_{name}_{dt}", not args.no_nix, env, dev=args.dev); pair[tag] = r; cmds.append(c)
    num = compare_outputs(pair["base"].get("output_files", {}), pair["patch"].get("output_files", {})) \
          if pair["base"].get("output_files") and pair["patch"].get("output_files") else {"allclose": False, "dtype_match": False}
    rows.append(bench_row(name, dt, pair["base"], pair["patch"], num))
    raw[f"{name}:{dt}"] = {"base": {k: v for k, v in pair["base"].items() if k != "output_files"},
                           "patch": {k: v for k, v in pair["patch"].items() if k != "output_files"}, "numerics": num}
    if not args.keep_outputs:
      for f in work.glob(f"*_{name}_{dt}_s*_o*.bin"): f.unlink()
  md = bench_markdown(rows)
  rep = {"mode": "e2e_bench", "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "base_repo": str(args.base_repo), "patch_repo": str(args.patch_repo), "dev": args.dev,
         "hygiene": {"l2_scrub_bytes": L2_SCRUB_BYTES, "repeats": args.repeats, "warmup": args.warmup, "drift_reject_pct": DRIFT_PCT, "max_temp_c": MAX_TEMP_C,
                     "allow_test_size": False, "jit": "TinyJit", "sync": "Device.synchronize before/after every timed step", "env": env},
         "rows": rows, "raw": raw, "commands": cmds, "markdown": md}
  if args.out_json: atomic_write_json(args.out_json, rep); args.out_json.with_suffix(".md").write_text(md)
  print(md)
  return 0 if all(r["valid"] for r in rows) else 1

if __name__ == "__main__":
  sys.exit(main())
