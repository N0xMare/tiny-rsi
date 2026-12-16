#!/usr/bin/env python3
"""Independent tensor-core (TC) precision audit vs a TRUE fp64 reference (Worker 6A, Track A).

Question (Worker 4V2 caveat): several `OptOps.TC` schedules passed the numerical gate only through the `rtol` term while their
absolute error exceeded `atol` (e.g. bf16 err 1.0 > atol 0.25). Is that benign narrow-float rounding, or a padding/masking bug?

For each selected kernel the helper evaluates, on IDENTICAL input bytes (tg_worker / verify_patch seed rule
`Tensor.manual_seed(1234 + slot + 7919*seed)`, U(-1,1) cast to the param dtype):
  1. `tc`     : the candidate TC schedule (search replay or patched opts) on DEV=CUDA (poisoned 0xff outputs => unwritten = NaN),
  2. `noopt`  : the UNOPTIMIZED kernel (applied_opts == ()) on DEV=CUDA -- the reference used by every gate so far,
  3. `fp64`   : the TRUE mathematical value: the kernel AST with every concrete float dtype (f16/bf16/f32 params, loads, elementwise
                ops, casts, reduce accumulators, stores) rewritten to float64. Narrow inputs upcast exactly (f16/bf16 -> f64 is
                lossless), so this is the exact sum of exact products up to ~1e-16 relative (independent of reduction order).
                Run on --ref-device (CUDA, or CPU for dry runs); integer/bool/index math is untouched (no BITCAST allowed).
  4. `fp64acc`: the AST-FAITHFUL reference: only REDUCE accumulators widened to float64 (cast back to the original accumulator
                dtype afterwards); every elementwise op keeps its narrow dtype (e.g. the bf16 MUL before the f32 reduce). It shows
                what the kernel *as written* computes with an exact accumulation.
Reported (max over seeds): err_tc_vs_noopt, err_tc_vs_fp64, err_noopt_vs_fp64, err_*_vs_fp64acc, ref_max_abs, rel_err_vs_fp64
(= max|x-fp64| / max|fp64|), max/mean error in output-dtype ULPs at the fp64 value, frac of elements where TC is closer to fp64
than noopt, and a verdict:
  suspect_bug     : non-finite mismatch vs fp64, or tc max-ULP error > max(2 x noopt max-ULP error, 4 ULP)
  benign_rounding : otherwise (tc_closer_to_fp64 tells whether TC is even MORE accurate than the scalar noopt kernel)

Venv isolation: the controller (src/.venv, STDLIB ONLY here) never imports tinygrad/torch; the helper runs in
tinygrad-target/.venv via `nix develop <repo> --command env PYTHONPATH=<tree> PYTHONPYCACHEPREFIX=<tmp> PYTHONDONTWRITEBYTECODE=1 ...`.
GPU runs hold scripts/gpu_guard.GpuGuard. `--dry-run` never touches the GPU (CUDA_VISIBLE_DEVICES="", DEV=CPU): TC schedules are
applied + rendered with an offline CUDARenderer(sm_120); noopt / fp64 / fp64acc run on CPU; plus a self-test that checks the AST
upcast on a synthetic bf16 GEMM against an exact Python (math.fsum) reference.

  CUDA_VISIBLE_DEVICES="" src/.venv/bin/python src/eval/tc_fp64_check.py \
     --search-json src/runs/phase2/search_ab2/search_bench_jepa_ab2_encoder_k4_cal.json --list        # selection only (CPU)
  src/.venv/bin/python src/eval/tc_fp64_check.py --search-json ... --out-json src/runs/tier2/tc_fp64_check.json  # GPU
  CUDA_VISIBLE_DEVICES="" src/.venv/bin/python src/eval/tc_fp64_check.py --search-json ... --dry-run --top-n 1          # CPU
"""
from __future__ import annotations
import argparse, json, math, os, pickle, shlex, shutil, subprocess, sys, tempfile, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
JEPA_LAB = HERE.parent
REPO = JEPA_LAB.parent
ENVS = JEPA_LAB / "envs" / "tinygrad_rsi"
TG_REPO = REPO / "tinygrad-target"
TG_PY = TG_REPO / ".venv" / "bin" / "python"
DEFAULT_CORPUS = JEPA_LAB / "data" / "phase1_corpus"
SEED_STRIDE = 7919
DEFAULT_MIN_ERR = 0.05
MANT_BITS = {"f16": 10, "half": 10, "bf16": 7, "bfloat16": 7, "f32": 23, "float": 23, "f64": 52, "double": 52}
MIN_EXP = {"f16": -14, "half": -14, "bf16": -126, "bfloat16": -126, "f32": -126, "float": -126, "f64": -1022, "double": -1022}
MAX_CHECK_ELEMS = 1 << 23

def atomic_write_json(path, obj) -> None:
  path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
  fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
  with os.fdopen(fd, "w") as f: json.dump(obj, f, indent=1, default=str, allow_nan=True); f.flush(); os.fsync(f.fileno())
  os.replace(tmp, path)

# ====================================================================================================== selection (controller)
def _has_tc(replay) -> bool:
  return any(isinstance(o, (list, tuple)) and o and o[0] == "TC" for o in (replay or []))

def select_from_search(d: dict, min_err: float = DEFAULT_MIN_ERR, top_n: int | None = None) -> list[dict]:
  """search_bench_*.json -> TC kernels to audit. The audited schedule is the timed TC candidate with the largest num_err (the one
  that set num_err_max). Default: num_err_max > min_err OR num_err_max > num_tol_atol (passed only via rtol). --top-n: the N
  highest-error TC kernels regardless of threshold. Sorted by error (desc), ties by kernel hash."""
  out = []
  for k in d.get("kernels", []):
    if not k.get("tc_used"): continue
    tc_timed = [t for t in k.get("timed", []) if t.get("tc_used") and _has_tc(t.get("replay")) and t.get("valid", True)]
    worst = max(tc_timed, key=lambda t: (t.get("num_err") or 0.0), default=None)
    sel = k.get("selected_replay") or []
    replay = worst["replay"] if worst else (sel if _has_tc(sel) else None)
    err = float(k.get("num_err_max") or 0.0); atol = k.get("num_tol_atol"); rtol = k.get("num_tol_rtol")
    out.append({"kernel_hash": k["kernel_hash"], "model_family": k.get("model_family"), "replay": replay, "num_err_max": err,
                "candidate_num_err": worst.get("num_err") if worst else None, "candidate_us": worst.get("us") if worst else None,
                "tol_atol": atol, "tol_rtol": rtol, "out_dtypes": k.get("out_dtypes"),
                "exceeds_atol": atol is not None and err > float(atol), "selected_is_tc": _has_tc(sel), "source": "search_json"})
  out.sort(key=lambda r: (-r["num_err_max"], r["kernel_hash"]))
  if top_n is not None: return out[:top_n]
  return [r for r in out if r["num_err_max"] > min_err or r["exceeds_atol"]]

def select_from_verify(d: dict, top_n: int | None = None) -> list[dict]:
  """verify_patch.py report -> every stage kernel whose PATCHED schedule (ood_perf per_kernel patch_opts) contains OptOps.TC.
  verify reports carry no per-kernel TC error, so all TC kernels are audited (optionally the --top-n slowest under the patch)."""
  rows = ((d.get("gates") or {}).get("ood_perf") or {}).get("per_kernel") or []
  out = [{"kernel_hash": r["kernel_hash"], "model_family": r.get("model_family"), "replay": r.get("patch_opts"), "num_err_max": None,
          "candidate_us": r.get("patch_us"), "base_opts": r.get("base_opts"), "exceeds_atol": None, "source": "verify_json"}
         for r in rows if _has_tc(r.get("patch_opts"))]
  out.sort(key=lambda r: (-(r["candidate_us"] or 0.0), r["kernel_hash"]))
  return out[:top_n] if top_n is not None else out

# ====================================================================================================== metrics (stdlib, both sides)
def ulp(x: float, dt: str) -> float:
  m, emin = MANT_BITS.get(dt, 23), MIN_EXP.get(dt, -126)
  if x == 0 or not math.isfinite(x): return 2.0 ** (emin - m)
  return 2.0 ** (max(math.frexp(abs(x))[1] - 1, emin) - m)

def err_stats(x, ref, out_dt: str, floor_rel: float = 2.0 ** -8) -> dict:
  """x vs ref (sequences of floats). max/mean abs error, rel = max_abs / max|ref|, error in output-dtype ULPs at
  max(|ref|, floor_rel * max|ref|) (the floor stops exact-zero / cancelled refs, e.g. relu zeros, from producing denormal-ULP
  blowups), non-finite mismatches (NaN<->NaN and same-signed Inf are matches)."""
  n = len(ref); assert len(x) == n, "length mismatch"
  isfin = math.isfinite
  ref_max = max((abs(b) for b in ref if isfin(b)), default=0.0)
  fl = ref_max * floor_rel
  mx = sm = mxu = smu = 0.0; nonfin = 0; nf = 0
  for a, b in zip(x, ref):
    if not (isfin(a) and isfin(b)):
      if not ((a != a and b != b) or a == b): nonfin += 1
      continue
    d = abs(a - b); u = d / ulp(max(abs(b), fl), out_dt); nf += 1
    sm += d; smu += u
    if d > mx: mx = d
    if u > mxu: mxu = u
  return {"n": n, "max_abs": mx, "mean_abs": sm / max(nf, 1), "ref_max_abs": ref_max, "rel_max": mx / ref_max if ref_max > 0 else (0.0 if mx == 0 else math.inf),
          "max_ulp": mxu, "mean_ulp": smu / max(nf, 1), "nonfinite_mismatch": nonfin, "ulp_floor_rel": floor_rel}

def closer_frac(tc, noopt, ref) -> dict:
  c = e = n = 0
  for a, b, r in zip(tc, noopt, ref):
    if not (math.isfinite(a) and math.isfinite(b) and math.isfinite(r)): continue
    da, db = abs(a - r), abs(b - r); n += 1
    if da < db: c += 1
    elif da == db: e += 1
  return {"frac_tc_closer": c / max(n, 1), "frac_tie": e / max(n, 1), "frac_noopt_closer": (n - c - e) / max(n, 1)}

def verdict(tc_vs_fp64: dict, noopt_vs_fp64: dict) -> dict:
  bug = tc_vs_fp64["nonfinite_mismatch"] > noopt_vs_fp64["nonfinite_mismatch"] or \
        tc_vs_fp64["max_ulp"] > max(2.0 * noopt_vs_fp64["max_ulp"], 4.0)
  return {"verdict": "suspect_bug" if bug else "benign_rounding", "tc_closer_to_fp64": tc_vs_fp64["mean_abs"] <= noopt_vs_fp64["mean_abs"],
          "rule": "suspect_bug iff nonfinite mismatch vs fp64 (beyond noopt's) or tc max_ulp > max(2*noopt max_ulp, 4)"}

# ====================================================================================================== helper (tinygrad venv)
class UpcastError(RuntimeError): pass

def upcast_ast(ast, mode: str = "full", to: str = "f64"):
  """Rewrite a kernel AST for a high-precision reference WITHOUT changing index/mask/integer semantics.
  mode='full': every concrete narrow float dtype (f16/bf16/f32, scalar or vector) -> `to` (PARAM arg dtype, INDEX/LOAD dtype,
               ALU ops, CAST target, REDUCE accumulator). Weak consts adapt to their consumer. BITCAST on floats is refused.
  mode='acc' : only REDUCE accumulators with a float dtype are widened: REDUCE(cast_to(x)) then cast back to the original dtype."""
  import dataclasses
  from tinygrad import dtypes
  from tinygrad.dtype import DType
  from tinygrad.uop.ops import Ops, UOp
  T = {"f64": dtypes.float64, "f32": dtypes.float32}[to]
  narrow = {d for d in (dtypes.float16, dtypes.bfloat16, dtypes.float32) if d.itemsize < T.itemsize}
  def up(dt):
    if not isinstance(dt, DType): return dt
    if getattr(dt, "count", 1) > 1 and dt.scalar() in narrow: return T.vec(dt.count)   # (vector dtypes, if present)
    return T if dt in narrow else dt
  mp: dict = {}
  for u in ast.toposort():
    src = tuple(mp[s] for s in u.src)
    if mode == "full":
      if u.op is Ops.BITCAST and (up(u.dtype) != u.dtype or any(up(s.dtype) != s.dtype for s in u.src)):
        raise UpcastError("BITCAST on a float value: upcast would change bit-level semantics")
      arg = u.arg
      if u.op is Ops.PARAM and hasattr(arg, "dtype"): arg = dataclasses.replace(arg, dtype=up(arg.dtype))
      elif isinstance(arg, DType): arg = up(arg)
      # dtype is derived (dtype_from_uop) from op/src/arg: PARAM/CAST/CONST args carry it, ALU/INDEX/REDUCE follow their srcs
      if u.op is Ops.CONST and u.dtype in narrow: nu = UOp.const(T, u.arg) if hasattr(UOp, "const") else u
      else: nu = u.replace(src=src, arg=arg)
      if nu.dtype != up(u.dtype): raise UpcastError(f"{u.op} dtype {nu.dtype} != expected {up(u.dtype)}")
      mp[u] = nu
    elif mode == "acc":
      if u.op is Ops.REDUCE and u.dtype in narrow:
        r = UOp(Ops.REDUCE, (src[0].cast(T),) + src[1:], u.arg)
        mp[u] = r.cast(u.dtype)
      else: mp[u] = u if src == u.src else u.replace(src=src)
    else: raise ValueError(mode)
  return mp[ast]

def ast_float_dtypes(ast) -> list[str]:
  from tinygrad import dtypes
  sc = lambda d: d.scalar() if hasattr(d, "scalar") else d
  return sorted({sc(u.dtype).name for u in ast.toposort() if dtypes.is_float(sc(u.dtype)) and sc(u.dtype) != dtypes.weakfloat})

def _tgw():
  sys.path.insert(0, str(ENVS)); sys.path.insert(0, str(JEPA_LAB))
  import tg_worker as W
  return W

def _assert_isolation(tree: str) -> str:
  import tinygrad
  f = Path(tinygrad.__file__).resolve()
  if Path(tree).resolve() not in f.parents: raise RuntimeError(f"tinygrad imported from {f}, expected under {tree}")
  if "torch" in sys.modules: raise RuntimeError("torch loaded in the tinygrad helper (venv isolation violated)")
  return str(f)

class _Prog:
  """One compiled kernel + its argument buffers on a device; run() goes through tinygrad's standard (HCQ-linked) path."""
  def __init__(self, W, sched, device: str, compile_only: bool = False):
    from tinygrad import dtypes
    from tinygrad.dtype import AddrSpace
    from tinygrad.uop.ops import Ops, UOp
    self.W, self.device = W, device
    self.prg = W.compile_sched(sched)
    ast = sched.ast
    self.var_vals = {p.expr: int(p.vmax + p.vmin) // 2 for p in ast.variables()}
    self.params = {p.arg.slot: p for p in ast.backward_slice if p.op is Ops.PARAM and p.arg.slot >= 0}
    self.outs, self.ins = sorted(self.prg.arg.outs), list(self.prg.arg.ins)
    if compile_only: return
    self.args = [UOp.const(0, dtypes.int)] * (max(self.params, default=-1) + 1)
    for i, p in self.params.items():
      self.args[i] = UOp.const(self.var_vals[p.expr], p.dtype) if p.addrspace is AddrSpace.ALU else UOp.new_buffer(device, p.max_numel(), p.dtype)
    self.lin = W.GpuTimer.link(None, self.prg, self.args)
  def dt(self, i):
    d = self.params[i].dtype; return d.base if hasattr(d, "base") else d
  def buf_slots(self):
    from tinygrad.dtype import AddrSpace
    return [i for i, p in self.params.items() if p.addrspace is not AddrSpace.ALU]
  def run(self, inputs: dict[int, bytes]) -> dict[int, bytes]:
    from tinygrad import Device
    from tinygrad.device import Buffer
    for i in self.buf_slots():
      dst = self.args[i].buffer.ensure_allocated()
      data = inputs[i] if (i in self.ins or i not in self.outs) else b"\xff" * dst.nbytes   # poison pure outputs
      if len(data) != dst.nbytes: raise RuntimeError(f"slot {i}: {len(data)} bytes != {dst.nbytes}")
      dst.copy_from(Buffer("PYTHON", dst.nbytes, initial_value=data))
    Device[self.device].synchronize()
    self.W.GpuTimer.run(None, self.lin, self.var_vals); Device[self.device].synchronize()
    return {i: bytes(self.args[i].buffer.as_memoryview()) for i in self.outs}

def _gen_inputs(W, params: dict, device: str, seed: int) -> dict[int, bytes]:
  """verify_patch / tg_worker seed rule; bytes in the param's native dtype."""
  from tinygrad import Tensor, dtypes
  from tinygrad.dtype import AddrSpace
  from tinygrad.helpers import Context
  out = {}
  for i, p in params.items():
    if p.addrspace is AddrSpace.ALU: continue
    n = p.max_numel(); dt = p.dtype.base if hasattr(p.dtype, "base") else p.dtype
    with Context(BEAM=0, DEBUG=0):
      Tensor.manual_seed(1234 + i + SEED_STRIDE * seed)
      if dtypes.is_float(dt): t = (Tensor.rand(n, device=device) * 2 - 1).cast(dt)
      elif dt == dtypes.bool: t = Tensor.rand(n, device=device) < 0.5
      else: t = Tensor.randint(n, low=0, high=4, device=device).cast(dt)
      out[i] = bytes(t.contiguous().realize().uop.base.buffer.as_memoryview())
  return out

def _to_wide(W, data: bytes, src_dt, dst_dt) -> bytes:
  """Exact upcast of a float buffer (f16/bf16/f32 -> f64/f32); non-float or same dtype: unchanged bytes."""
  import array
  if src_dt == dst_dt: return data
  vals = W.decode_values(memoryview(data), src_dt)
  return array.array("d" if dst_dt.itemsize == 8 else "f", vals).tobytes()

def _decode(W, data: bytes, dt, max_elems: int):
  v = W.decode_values(memoryview(data), dt)
  n = len(v); step = max(1, -(-n // max_elems))
  return (list(v) if step == 1 else list(v[::step])), step

def _audit_kernel(W, job: dict, cand: dict, ast, ren, dev_name: str, ref_dev: str, ref_ren, dry: bool) -> dict:
  from tinygrad.codegen.opt import OptOps
  from tinygrad.codegen.opt.heuristic import hand_coded_optimizations
  rec: dict = {"kernel_hash": cand["kernel_hash"], "model_family": cand.get("model_family"), "replay": cand.get("replay"), "ok": False}
  base = W.base_scheduler(W.preopt_sink(ast, ren), ren)
  tc = base.copy()
  for o in cand.get("replay") or []: tc.apply_opt(W.replay_to_opt(o))
  rec["tc_used"] = any(o.op is OptOps.TC for o in tc.applied_opts)
  if not rec["tc_used"]: rec["reason"] = "candidate schedule has no OptOps.TC"; return rec
  ast64, ast_acc = upcast_ast(ast, "full", job.get("ref_dtype", "f64")), upcast_ast(ast, "acc", job.get("ref_dtype", "f64"))
  rec["fp64_ast_float_dtypes"], rec["fp64acc_ast_float_dtypes"] = ast_float_dtypes(ast64), ast_float_dtypes(ast_acc)
  if dry:   # TC schedule: apply + render with the offline CUDARenderer; numerics on CPU
    tprg = _Prog(W, tc, dev_name, compile_only=True)
    rec["tc_src_bytes"] = len(tprg.prg.src[2].arg) if len(tprg.prg.src) > 2 else None
    noopt_dev = ref_dev
    nsched = W.base_scheduler(W.preopt_sink(ast, ref_ren), ref_ren)
    noopt = _Prog(W, hand_coded_optimizations(nsched) if job.get("dry_noopt_heuristic") else nsched, noopt_dev)
    tcp = None
  else:
    tcp, noopt = _Prog(W, tc, dev_name), _Prog(W, base.copy(), dev_name)
    if tcp.outs != noopt.outs: rec["reason"] = "output_slots_differ"; return rec
  def ref_prog(a):
    s = W.base_scheduler(W.preopt_sink(a, ref_ren), ref_ren)
    return _Prog(W, hand_coded_optimizations(s) if job.get("ref_opts", "heuristic") == "heuristic" else s, ref_dev)
  r64, racc = ref_prog(ast64), ref_prog(ast_acc)
  outs = noopt.outs
  rec["out_dtypes"] = [noopt.dt(i).name for i in outs]; rec["ref_dtype"] = r64.dt(outs[0]).name
  if any(r64.dt(i) == noopt.dt(i) and noopt.dt(i).itemsize < 8 and job.get("ref_dtype", "f64") == "f64" for i in outs):
    rec["reason"] = "fp64 AST still has narrow output dtype"; return rec
  pairs = ["tc_vs_noopt", "tc_vs_fp64", "noopt_vs_fp64", "tc_vs_fp64acc", "noopt_vs_fp64acc", "fp64acc_vs_fp64"]
  agg: dict = {}; per_seed = []
  for seed in job.get("seeds", [0]):
    raw = _gen_inputs(W, noopt.params, noopt.device, seed)
    wide = {i: _to_wide(W, b, noopt.dt(i), r64.dt(i)) for i, b in raw.items()}
    wacc = {i: _to_wide(W, b, noopt.dt(i), racc.dt(i)) for i, b in raw.items()}
    o_no = noopt.run(raw); o_64 = r64.run(wide); o_acc = racc.run(wacc)
    o_tc = tcp.run(raw) if tcp is not None else None
    srec: dict = {"seed": seed}
    for i in outs:
      odt = noopt.dt(i).name; me = job.get("max_check_elems", MAX_CHECK_ELEMS)
      if o_no[i] == b"\xff" * len(o_no[i]): rec["reason"] = f"noopt output {i} unwritten"; return rec
      v_no, step = _decode(W, o_no[i], noopt.dt(i), me); v64, _ = _decode(W, o_64[i], r64.dt(i), me); vacc, _ = _decode(W, o_acc[i], racc.dt(i), me)
      st = {"noopt_vs_fp64": err_stats(v_no, v64, odt), "noopt_vs_fp64acc": err_stats(v_no, vacc, odt), "fp64acc_vs_fp64": err_stats(vacc, v64, odt)}
      if o_tc is not None:
        v_tc, _ = _decode(W, o_tc[i], tcp.dt(i), me)
        st.update(tc_vs_noopt=err_stats(v_tc, v_no, odt), tc_vs_fp64=err_stats(v_tc, v64, odt), tc_vs_fp64acc=err_stats(v_tc, vacc, odt))
        st["closer"] = closer_frac(v_tc, v_no, v64)
      srec[f"out{i}"] = dict(st, sample_stride=step, out_dtype=odt)
      for k in pairs:
        if k not in st: continue
        a = agg.setdefault(k, {"max_abs": 0.0, "rel_max": 0.0, "max_ulp": 0.0, "mean_ulp": 0.0, "mean_abs": 0.0, "nonfinite_mismatch": 0, "ref_max_abs": 0.0})
        for m in ("max_abs", "rel_max", "max_ulp", "mean_ulp", "mean_abs", "ref_max_abs"): a[m] = max(a[m], st[k][m])
        a["nonfinite_mismatch"] += st[k]["nonfinite_mismatch"]
      if "closer" in st: rec.setdefault("closer_per_seed", []).append(st["closer"])
    per_seed.append(srec)
  rec["per_seed"] = per_seed; rec["agg"] = agg
  rec["ref_max_abs"] = agg["noopt_vs_fp64"]["ref_max_abs"]
  rec["err_noopt_vs_fp64"] = agg["noopt_vs_fp64"]["max_abs"]
  if "tc_vs_fp64" in agg:
    rec.update(err_tc_vs_noopt=agg["tc_vs_noopt"]["max_abs"], err_tc_vs_fp64=agg["tc_vs_fp64"]["max_abs"],
               rel_err_vs_fp64=agg["tc_vs_fp64"]["rel_max"], rel_err_noopt_vs_fp64=agg["noopt_vs_fp64"]["rel_max"],
               err_tc_vs_fp64acc=agg["tc_vs_fp64acc"]["max_abs"], tc_max_ulp_vs_fp64=agg["tc_vs_fp64"]["max_ulp"],
               noopt_max_ulp_vs_fp64=agg["noopt_vs_fp64"]["max_ulp"])
    rec.update(verdict({"nonfinite_mismatch": agg["tc_vs_fp64"]["nonfinite_mismatch"], "max_ulp": agg["tc_vs_fp64"]["max_ulp"], "mean_abs": agg["tc_vs_fp64"]["mean_abs"]},
                       {"nonfinite_mismatch": agg["noopt_vs_fp64"]["nonfinite_mismatch"], "max_ulp": agg["noopt_vs_fp64"]["max_ulp"], "mean_abs": agg["noopt_vs_fp64"]["mean_abs"]}))
  else: rec["verdict"] = "dry_run_no_tc_execution"
  rec["ok"] = True
  return rec

def _selftest(W, ref_dev: str) -> dict:
  """Synthetic bf16 GEMM+bias+relu kernel on CPU: the full-upcast AST must contain only f64 floats and match an exact
  math.fsum reference to <= 1e-12 relative; the acc-only AST must keep its bf16 elementwise ops."""
  from tinygrad import Tensor, dtypes, Device
  M, K, N = 8, 96, 12
  a, b, c = (Tensor.empty(M, K, dtype=dtypes.bfloat16, device=ref_dev), Tensor.empty(K, N, dtype=dtypes.bfloat16, device=ref_dev),
             Tensor.empty(N, dtype=dtypes.bfloat16, device=ref_dev))
  lin = ((a @ b) + c).relu().schedule_linear()
  ast = lin.src[-1].without_after.src[0]
  ren = Device[ref_dev].renderer
  a64, aacc = upcast_ast(ast, "full"), upcast_ast(ast, "acc")
  out = {"orig_float_dtypes": ast_float_dtypes(ast), "fp64_float_dtypes": ast_float_dtypes(a64), "fp64acc_float_dtypes": ast_float_dtypes(aacc)}
  s64 = W.base_scheduler(W.preopt_sink(a64, ren), ren); p64 = _Prog(W, s64, ref_dev)
  sn = W.base_scheduler(W.preopt_sink(ast, ren), ren); pn = _Prog(W, sn, ref_dev)
  raw = _gen_inputs(W, pn.params, ref_dev, 0)
  wide = {i: _to_wide(W, d, pn.dt(i), p64.dt(i)) for i, d in raw.items()}
  o64, on = p64.run(wide), pn.run(raw)
  (oi,) = pn.outs
  vals = {i: list(W.decode_values(memoryview(raw[i]), pn.dt(i))) for i in raw}
  shapes = {i: pn.params[i].max_numel() for i in raw}
  ia = next(i for i in raw if shapes[i] == M * K); ib = next(i for i in raw if shapes[i] == K * N); ic = next(i for i in raw if shapes[i] == N and i != oi)
  exact = [max(0.0, math.fsum([vals[ia][m * K + k] * vals[ib][k * N + n] for k in range(K)] + [vals[ic][n]])) for m in range(M) for n in range(N)]
  v64 = list(W.decode_values(memoryview(o64[oi]), p64.dt(oi))); vn = list(W.decode_values(memoryview(on[oi]), pn.dt(oi)))
  e64 = err_stats(v64, exact, "f64"); en = err_stats(vn, exact, "bf16")
  out.update(fp64_vs_exact=e64, noopt_bf16_vs_exact=en,
             ok=(out["fp64_float_dtypes"] == ["f64"] and "bf16" in out["fp64acc_float_dtypes"] and e64["rel_max"] <= 1e-12 and e64["nonfinite_mismatch"] == 0))
  return out

def helper_main(job_path: Path, result_path: Path) -> int:
  job = json.loads(Path(job_path).read_text()); t0 = time.time(); rc = 0
  W = _tgw()
  for k, v in W.ENV_DEFAULTS.items(): os.environ[k] = v
  os.environ["BEAM_PADTO"] = "1"; dry = bool(job.get("dry_run"))
  os.environ["DEV"] = "CPU" if dry else "CUDA"
  res: dict = {"kernels": [], "dry_run": dry}
  guard = None
  try:
    from tinygrad import Device
    from tinygrad.helpers import Target
    from tinygrad.renderer.cstyle import CUDARenderer
    res["tinygrad_file"] = _assert_isolation(job["tree"])
    if not dry:
      sys.path.insert(0, str(JEPA_LAB)); from scripts.gpu_guard import GpuGuard
      guard = GpuGuard(timeout_s=job.get("lock_timeout", 120)); guard.__enter__()
    ref_dev = "CPU" if dry else job.get("ref_device", "CUDA")
    dev_name = "CUDA"
    ren = CUDARenderer(Target(device="CUDA", arch=job.get("arch", "sm_120"))) if dry else Device["CUDA"].renderer
    ref_ren = Device[ref_dev].renderer
    res.update(device=dev_name, ref_device=ref_dev, renderer=type(ren).__name__ + (" offline" if dry else ""), ref_renderer=type(ref_ren).__name__)
    if job.get("selftest"): res["selftest"] = _selftest(W, "CPU")
    corpus = Path(job["corpus"]); idx = {k["kernel_hash"]: k for k in W.load_corpus(corpus, None, set())}
    for cand in job.get("candidates", []):
      t1 = time.time()
      try:
        ast = pickle.loads((corpus / idx[cand["kernel_hash"]]["ast_file"]).read_bytes())
        rec = _audit_kernel(W, job, cand, ast, ren, dev_name, ref_dev, ref_ren, dry)
      except Exception as e:
        import traceback
        rec = {"kernel_hash": cand["kernel_hash"], "ok": False, "reason": f"{type(e).__name__}: {e}"[:400], "traceback": traceback.format_exc()[-1500:]}
      rec["wall_s"] = round(time.time() - t1, 2); res["kernels"].append(rec)
      print(json.dumps({"done": cand["kernel_hash"][:12], "verdict": rec.get("verdict"), "wall_s": rec["wall_s"]}), file=sys.stderr, flush=True)
    _assert_isolation(job["tree"])
  except BaseException as e:
    import traceback
    res.update(error=f"{type(e).__name__}: {e}"[:1000], traceback=traceback.format_exc()[-3000:]); rc = 2
  finally:
    if guard is not None:
      try: guard.__exit__(None, None, None); res["guard"] = {k: guard.report.get(k) for k in ("graphics_clock_drift_pct", "max_temp_c", "problems", "ok")}
      except Exception as e: res["guard_error"] = str(e)[:300]
  res.update(helper_wall_s=round(time.time() - t0, 2), python=sys.executable, torch_loaded="torch" in sys.modules)
  atomic_write_json(result_path, res)
  return rc

# ====================================================================================================== controller
def run_helper(tree: Path, job: dict, gpu: bool, use_nix: bool = True, work: Path | None = None, timeout_s: int = 6 * 3600) -> tuple[dict, dict]:
  work = Path(work or tempfile.mkdtemp(prefix="tc_fp64_", dir="/tmp")); work.mkdir(parents=True, exist_ok=True)
  job = dict(job, tree=str(Path(tree).resolve()))
  jp, rp, pyc = work / "job.json", work / "result.json", work / "pycache"
  atomic_write_json(jp, job)
  if rp.exists(): rp.unlink()
  envs = [f"PYTHONPATH={Path(tree).resolve()}", f"PYTHONPYCACHEPREFIX={pyc}", "PYTHONDONTWRITEBYTECODE=1", "PYTHONNOUSERSITE=1",
          f"DEV={'CUDA' if gpu else 'CPU'}"]
  if not gpu: envs.append("CUDA_VISIBLE_DEVICES=")
  cmd = ["env", *envs, str(TG_PY), str(Path(__file__).resolve()), "--helper", "--job", str(jp), "--result", str(rp)]
  if use_nix: cmd = ["nix", "develop", str(REPO), "--command"] + cmd
  env = dict(os.environ); env.pop("PYTHONPATH", None)
  if gpu: env.pop("CUDA_VISIBLE_DEVICES", None)
  else: env["CUDA_VISIBLE_DEVICES"] = ""
  t0 = time.time(); rec = {"cmd": shlex.join(cmd), "gpu": gpu}
  try:
    p = subprocess.run(cmd, cwd=str(REPO), env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=timeout_s)
    rec.update(returncode=p.returncode, stderr_tail=p.stderr[-3000:])
  except subprocess.TimeoutExpired: rec.update(returncode=None, error="timeout")
  rec["wall_s"] = round(time.time() - t0, 2)
  shutil.rmtree(pyc, ignore_errors=True)
  out = json.loads(rp.read_text()) if rp.exists() else {"error": f"helper produced no result: {rec.get('stderr_tail', '')[-800:]}"}
  return out, rec

def markdown(rep: dict) -> str:
  L = [f"# TC fp64 precision audit ({'DRY RUN, CPU' if rep['dry_run'] else 'CUDA'})", "",
       f"source `{rep['source']}` · {len(rep['candidates'])} kernels · seeds {rep['seeds']} · ref `{rep['ref_dtype']}` on {rep.get('ref_device')}", "",
       "| kernel | family | gate err | atol | err tc/noopt | err tc/fp64 | err noopt/fp64 | ref max | rel tc/fp64 | ulp tc | ulp noopt | tc closer | verdict |",
       "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
  f = lambda x: "—" if x is None else (f"{x:.3g}" if isinstance(x, (int, float)) else str(x))
  for k in rep["results"]:
    c = next((c for c in rep["candidates"] if c["kernel_hash"] == k["kernel_hash"]), {})
    L.append(f"| `{k['kernel_hash'][:12]}` | {k.get('model_family') or c.get('model_family')} | {f(c.get('num_err_max'))} | {f(c.get('tol_atol'))} | "
             f"{f(k.get('err_tc_vs_noopt'))} | {f(k.get('err_tc_vs_fp64'))} | {f(k.get('err_noopt_vs_fp64'))} | {f(k.get('ref_max_abs'))} | "
             f"{f(k.get('rel_err_vs_fp64'))} | {f(k.get('tc_max_ulp_vs_fp64'))} | {f(k.get('noopt_max_ulp_vs_fp64'))} | {f(k.get('tc_closer_to_fp64'))} | "
             f"{k.get('verdict') or k.get('reason')} |")
  L += ["", f"summary: {json.dumps(rep.get('summary'))}", ""]
  return "\n".join(L)

def build_parser():
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument("--helper", action="store_true"); ap.add_argument("--job"); ap.add_argument("--result")
  src = ap.add_mutually_exclusive_group()
  src.add_argument("--search-json", type=Path); src.add_argument("--verify-json", type=Path)
  ap.add_argument("--min-err", type=float, default=DEFAULT_MIN_ERR); ap.add_argument("--top-n", type=int)
  ap.add_argument("--kernels", nargs="*", help="restrict to these kernel-hash prefixes (after selection)")
  ap.add_argument("--tree", type=Path, default=TG_REPO, help="tinygrad tree to evaluate (patch worktree for --verify-json)")
  ap.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS)
  ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
  ap.add_argument("--ref-device", choices=("CUDA", "CPU"), default="CUDA"); ap.add_argument("--ref-dtype", choices=("f64", "f32"), default="f64")
  ap.add_argument("--ref-opts", choices=("heuristic", "noopt"), default="heuristic", help="schedule of the fp64 reference kernel (reassociation in fp64 is ~1e-16)")
  ap.add_argument("--max-check-elems", type=int, default=MAX_CHECK_ELEMS)
  ap.add_argument("--list", action="store_true", help="print the selection and exit (CPU, no helper)")
  ap.add_argument("--dry-run", action="store_true", help="CPU only (CUDA_VISIBLE_DEVICES=''): offline TC render + CPU noopt/fp64 + upcast self-test")
  ap.add_argument("--no-selftest", action="store_true"); ap.add_argument("--no-nix", action="store_true")
  ap.add_argument("--lock-timeout", type=float, default=120); ap.add_argument("--work-dir", type=Path)
  ap.add_argument("--out-json", type=Path)
  return ap

def main(argv=None) -> int:
  args = build_parser().parse_args(argv)
  if args.helper: return helper_main(Path(args.job), Path(args.result))
  if args.search_json: cands, source = select_from_search(json.loads(args.search_json.read_text()), args.min_err, args.top_n), str(args.search_json)
  elif args.verify_json: cands, source = select_from_verify(json.loads(args.verify_json.read_text()), args.top_n), str(args.verify_json)
  else: cands, source = [], "selftest_only"
  if args.kernels: cands = [c for c in cands if any(c["kernel_hash"].startswith(p) for p in args.kernels)]
  if args.list:
    print(json.dumps([{k: c.get(k) for k in ("kernel_hash", "model_family", "num_err_max", "tol_atol", "exceeds_atol", "out_dtypes", "replay")} for c in cands], indent=1))
    return 0
  if not args.dry_run and os.environ.get("CUDA_VISIBLE_DEVICES") == "" and not cands:
    print("nothing selected", file=sys.stderr); return 1
  job = {"candidates": cands, "corpus": str(args.corpus.resolve()), "seeds": args.seeds, "ref_device": args.ref_device, "ref_dtype": args.ref_dtype,
         "ref_opts": args.ref_opts, "max_check_elems": args.max_check_elems, "dry_run": args.dry_run, "selftest": args.dry_run and not args.no_selftest,
         "lock_timeout": args.lock_timeout}
  res, cmd = run_helper(args.tree, job, gpu=not args.dry_run, use_nix=not args.no_nix, work=args.work_dir)
  results = res.get("kernels", [])
  verd = [r.get("verdict") for r in results]
  rep = {"tool": "tc_fp64_check", "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "source": source, "tree": str(args.tree),
         "dry_run": args.dry_run, "seeds": args.seeds, "ref_dtype": args.ref_dtype, "ref_device": res.get("ref_device"), "candidates": cands,
         "results": results, "selftest": res.get("selftest"), "helper_error": res.get("error"), "guard": res.get("guard"), "command": cmd,
         "summary": {"n_selected": len(cands), "n_ok": sum(bool(r.get("ok")) for r in results), "n_benign": verd.count("benign_rounding"),
                     "n_suspect_bug": verd.count("suspect_bug"), "n_tc_closer_to_fp64": sum(bool(r.get("tc_closer_to_fp64")) for r in results)}}
  if args.out_json:
    atomic_write_json(args.out_json, rep); args.out_json.with_suffix(".md").write_text(markdown(rep))
  print(markdown(rep))
  ok = not res.get("error") and all(r.get("ok") for r in results) and (rep["selftest"] or {}).get("ok", True)
  return 0 if ok else 1

if __name__ == "__main__":
  sys.exit(main())
