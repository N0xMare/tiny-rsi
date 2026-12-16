#!/usr/bin/env python3
"""Real full-model E2E benchmark: stock vs patched tinygrad on REAL tinygrad model classes with seeded random weights (zero checkpoint
downloads) -- Worker H4-PRs (tiny-rsi v2.1). Complements e2e_bench.py (single blocks) with whole models:

  llama_decode       extra/models/llama.py Transformer, 6 layers (dim 512, GQA 8/4 heads, SwiGLU 1536, vocab 4096, ctx 256): real prefill
                     (T=64, causal mask, KV-cache fill) as the cold step, then the @TinyJit KV-cache DECODE step (1 token, bound symbolic
                     start_pos Variable, exactly like llama.py's forward_jit) as the steady-state step. Decoding the same token at the same
                     bound position rewrites the same cache row -> every replay is idempotent (clean repeats + bit-exactness).
  llama_prefill      same model, @TinyJit prefill step (64 tokens at start_pos=0; idempotent cache rows 0..63) as the steady-state step.
  resnet18_train     extra/models/resnet.py ResNet-18 (100 classes), B=16 x 3x64x64, Context(TRAINING=1) forward + sparse CE (f32 logits)
                     + backward + nn.optim.AdamW update (f32 optimizer state, update cast to param dtype) in one @TinyJit step.
  mnist_convnet_train examples/beautiful_mnist.py Model (4 conv + 2 BN + linear), B=256 x 1x28x28, same AdamW full training step.
dtypes: fp16 / bf16 / fp32 (ALL parameters, inputs and KV cache cast; reductions accumulate as tinygrad's stock dtype rules dictate --
the patches never change dtypes, which numerics verify). A dtype the device cannot run (renderer.supported_dtypes() or a functional
probe fails, e.g. bf16 on some sm_75 stacks) is reported as `skipped` with the reason, never a crash.

Per tree (fresh process each, CACHELEVEL=0 IGNORE_BEAM_CACHE=1, BEAM=0):
  cold_s          : schedule + codegen + compile + first execution of the first real step (prefill / first JIT training step), weights
                    + inputs generated, realized and synchronized BEFORE the clock starts.
  step_ms_*       : steady-state @TinyJit step, `warmup` (3) untimed replays, then `repeats` (15) timed replays, each preceded by
                    Device.synchronize() + 96 MiB L2 scrub (tg_worker.GpuTimer) + Device.synchronize(), wall clock read only after the
                    closing synchronize; median + IQR; inside scripts/gpu_guard.GpuGuard (exclusive lock) and tg_worker.ClockWindow:
                    windows with loaded clock drift > 3 % or temp > 80 C are retried (max 3) then REJECTED (row invalid).
  numerics        : per seed, output bytes written to disk; the controller checks dtype + shape equality and |patch-base| <= atol +
                    rtol*|base| (e2e_bench.E2E_TOL; explicit, logged). Decode/prefill: logits. Training: per-step losses + final
                    fc/linear weights after `train_steps` (4) steps.
  jit_bitexact    : decode/prefill: JIT replay output bytes == first (eager) call output bytes. training: a fresh model trained
                    EAGERLY (no TinyJit) for the same 4 steps from the same seed must give bit-identical losses + weights to the
                    TinyJit model (call 1 eager, 2 capture, 3-4 replay) -- no lazy-eval / stale-buffer illusion.

Venv isolation: controller = src/.venv (stdlib; numpy only inside compare); helper = tinygrad-target/.venv via
  nix develop <repo> --command env PYTHONPATH=<tree> ... DEV=CUDA tinygrad-target/.venv/bin/python real_model_e2e_bench.py --helper ...
with a strict assertion that `tinygrad` resolves inside <tree> and torch is not loaded.

  src/.venv/bin/python src/eval/real_model_e2e_bench.py --list
  src/.venv/bin/python src/eval/real_model_e2e_bench.py --plan-only --patch-repo src/runs/v21/worktrees/v21-r3-cap-guarded
  CUDA_VISIBLE_DEVICES="" src/.venv/bin/python src/eval/real_model_e2e_bench.py --dry-run [--tiny] [--no-nix]   # DEV=NULL, CPU
  src/.venv/bin/python src/eval/real_model_e2e_bench.py --patch-repo <tree> --out-json runs/v21/real_e2e_<patch>.json   # GPU
"""
from __future__ import annotations
import argparse, json, os, shlex, shutil, subprocess, sys, tempfile, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import e2e_bench as EB   # noqa: E402  (stdlib-only at import; shares atomic_write_json/_stats/compare_outputs/E2E_TOL/_out_bytes/_assert_isolation)

JEPA_LAB, REPO = HERE.parent, HERE.parent.parent
TG_REPO = REPO / "tinygrad-target"
TG_PY = TG_REPO / ".venv" / "bin" / "python"
DTYPES = ("fp16", "bf16", "fp32")
DEFAULT_DTYPES = ("bf16", "fp32")
TRAIN_STEPS = 4
WORKLOADS = {
  "llama_decode":   {"source": "extra/models/llama.py:Transformer", "kind": "decode", "desc": "6-layer Llama (GQA, RoPE, SwiGLU, RMSNorm): prefill cold step + @TinyJit KV-cache decode step",
                     "cfg": {"dim": 512, "hidden_dim": 1536, "n_heads": 8, "n_kv_heads": 4, "n_layers": 6, "vocab_size": 4096, "max_context": 256, "T": 64},
                     "tiny": {"dim": 64, "hidden_dim": 128, "n_heads": 4, "n_kv_heads": 2, "n_layers": 2, "vocab_size": 128, "max_context": 32, "T": 8}},
  "llama_prefill":  {"source": "extra/models/llama.py:Transformer", "kind": "prefill", "desc": "same 6-layer Llama, @TinyJit 64-token prefill (causal mask + KV-cache write)",
                     "cfg": {"dim": 512, "hidden_dim": 1536, "n_heads": 8, "n_kv_heads": 4, "n_layers": 6, "vocab_size": 4096, "max_context": 256, "T": 64},
                     "tiny": {"dim": 64, "hidden_dim": 128, "n_heads": 4, "n_kv_heads": 2, "n_layers": 2, "vocab_size": 128, "max_context": 32, "T": 8}},
  "resnet18_train": {"source": "extra/models/resnet.py:ResNet(18)", "kind": "train", "desc": "ResNet-18 full training step: fwd + CE + backward + AdamW update",
                     "cfg": {"B": 16, "HW": 64, "classes": 100}, "tiny": {"B": 2, "HW": 32, "classes": 10}},
  "mnist_convnet_train": {"source": "examples/beautiful_mnist.py:Model", "kind": "train", "desc": "beautiful_mnist ConvNet full training step: fwd + CE + backward + AdamW update",
                     "cfg": {"B": 256}, "tiny": {"B": 8}},
}
REQUIRED_ROW_KEYS = ("workload", "dtype", "status", "cold_s_base", "cold_s_patch", "step_ms_base", "step_ms_patch", "step_iqr_base", "step_iqr_patch",
                     "speedup_x", "allclose", "dtype_match", "jit_bitexact", "drift_rejected", "valid", "errors")

# ====================================================================================================== helper (tinygrad venv)
def _tdt(dt):
  from tinygrad import dtypes
  return {"fp16": dtypes.half, "bf16": dtypes.bfloat16, "fp32": dtypes.float32}[dt]

def _cast_model(model, dtype):
  from tinygrad import dtypes
  from tinygrad.nn.state import get_state_dict
  for v in get_state_dict(model).values():
    if dtypes.is_float(v.dtype) and v.dtype != dtype: v.replace(v.cast(dtype).contiguous()).realize()

def dtype_support(dt: str) -> tuple[bool, str]:
  """renderer capability + functional probe (tiny matmul + reduce + exp in dt, result must be finite); never raises."""
  import math
  try:
    from tinygrad import Tensor, Device
    d = _tdt(dt); ren = Device[Device.DEFAULT].renderer
    if d not in ren.supported_dtypes(): return False, f"{d} not in {type(ren).__name__}.supported_dtypes()"
    # finite in every dtype: 0.05*0.05*32 = 0.08 per element, 32*32*2**0.08 ~ 1.08e3 (fp16 max 65504). Tensor.ones gave 2**32 = inf in fp16
    a = Tensor.full((32, 32), 0.05, dtype=d).contiguous()
    v = ((a @ a).exp2().sum()).realize()
    if Device.DEFAULT != "NULL" and not math.isfinite(x:=float(v.item())): return False, f"functional probe not finite in {d}: {x}"
    return True, "ok"
  except Exception as e: return False, f"{type(e).__name__}: {e}"[:300]

def build(name: str, dt: str, seed: int, tiny: bool = False):
  """Returns a dict with the model, its seeded inputs and the step closures for workload `name`."""
  from tinygrad import Tensor, nn, Variable, Context
  c = WORKLOADS[name]["tiny" if tiny else "cfg"]; d = _tdt(dt)
  with Context(BEAM=0, DEBUG=0):
    Tensor.manual_seed(1234 + 7919 * seed)
    if WORKLOADS[name]["kind"] in ("decode", "prefill"):
      from extra.models.llama import Transformer
      m = Transformer(c["dim"], c["hidden_dim"], c["n_heads"], c["n_layers"], 1e-5, c["vocab_size"], n_kv_heads=c["n_kv_heads"],
                      max_context=c["max_context"], jit=False)
      _cast_model(m, d)
      toks = Tensor.randint(1, c["T"], high=c["vocab_size"]).realize(); tok = Tensor.randint(1, 1, high=c["vocab_size"]).realize()
      nan = float("nan")
      sp = Variable("start_pos", 1, c["max_context"] - 1).bind(c["T"])
      prefill = lambda: m.forward(toks, 0, nan, 0, 0.8, 0.0, 0.0).contiguous()
      decode = lambda t, p: m.forward(t, p, nan, 0, 0.8, 0.0, 0.0).contiguous()
      return {"model": m, "kind": WORKLOADS[name]["kind"], "prefill": prefill, "decode": decode, "args": (tok, sp), "toks": toks}
    if name == "resnet18_train":
      from extra.models.resnet import ResNet
      m = ResNet(18, num_classes=c["classes"]); head = lambda: m.fc.weight
      X = Tensor.rand(c["B"], 3, c["HW"], c["HW"]).cast(d).realize(); Y = Tensor.randint(c["B"], high=c["classes"]).realize()
    else:
      from examples.beautiful_mnist import Model
      m = Model(); head = lambda: m.layers[-1].weight
      X = Tensor.randn(c["B"], 1, 28, 28).cast(d).realize(); Y = Tensor.randint(c["B"], high=10).realize()
    _cast_model(m, d)
    opt = nn.optim.AdamW(nn.state.get_parameters(m), lr=1e-3)
  def train_step(x, y):
    with Context(TRAINING=1):
      opt.zero_grad()
      loss = m(x).float().sparse_categorical_crossentropy(y).backward()
      # realize loss + grads, then the optimizer update: two HCQ batches instead of one. tinygrad d9597fdd7 deadlocks on CUDA (NVRTC and PTX)
      # when ResNet-18's bf16 backward and update are one 620-kernel batch (host spins in the launch glue at 99% CPU, GPU idle); same math/dtypes
      Tensor.realize(loss, *[p.grad for p in opt.params if p.grad is not None])
      opt.step()
      return loss
  return {"model": m, "kind": "train", "train_step": train_step, "args": (X, Y), "head": head, "opt": opt}

def _run_train(w, steps: int, jit) -> tuple[list[bytes], object]:
  f = jit(w["train_step"]) if jit else w["train_step"]
  losses = []
  for _ in range(steps): l = f(*w["args"]); losses.append(EB._out_bytes(l))
  return losses, f

def _h_dry(job: dict) -> dict:
  from tinygrad import Device, GlobalCounters, TinyJit
  out = {}
  for name, dt in job["items"]:
    rec = {"workload": name, "dtype": dt}; t0 = time.perf_counter(); k0 = GlobalCounters.kernel_count
    try:
      ok, why = dtype_support(dt); rec["dtype_support"] = why
      w = build(name, dt, 0, job.get("tiny", False))
      if w["kind"] == "train":
        f = TinyJit(w["train_step"])
        for _ in range(3): l = f(*w["args"])   # eager, capture, replay on NULL
        rec.update(out_dtypes=[l.dtype.name, w["head"]().dtype.name], n_params=len(w["opt"].params))
      else:
        p = w["prefill"]().realize(); f = TinyJit(w["decode"])
        for _ in range(3): o = f(*w["args"])
        rec.update(out_dtypes=[p.dtype.name, o.dtype.name], logits_shape=list(o.shape))
      Device[Device.DEFAULT].synchronize()
      rec.update(ok=True, n_kernels=GlobalCounters.kernel_count - k0, null_wall_s=round(time.perf_counter() - t0, 3), jit_captured=f.captured is not None)
    except Exception as e:
      import traceback
      rec.update(ok=False, error=f"{type(e).__name__}: {e}"[:600], traceback=traceback.format_exc()[-1500:])
    out[f"{name}:{dt}"] = rec
  return {"items": out}

def _h_smoke(job: dict) -> dict:
  """DEV=CPU real execution of the tiny configs: exercises the exact numerics / jit_bitexact code paths of _h_bench (no guard, no timing)."""
  import math, struct
  from tinygrad import TinyJit
  out = {}
  for name, dt in job["items"]:
    rec = {"workload": name, "dtype": dt}
    try:
      ok, why = dtype_support(dt); rec["dtype_support"] = why
      if not ok: rec.update(ok=True, skipped=why); out[f"{name}:{dt}"] = rec; continue
      w = build(name, dt, 0, True)
      if w["kind"] == "train":
        jl, _ = _run_train(w, TRAIN_STEPS, TinyJit); jh = EB._out_bytes(w["head"]().contiguous().realize())
        we = build(name, dt, 0, True); el, _ = _run_train(we, TRAIN_STEPS, None); eh = EB._out_bytes(we["head"]().contiguous().realize())
        losses = [struct.unpack("f", b)[0] for b in jl]
        rec.update(jit_bitexact=(jl == el and jh == eh), losses=losses, finite=all(math.isfinite(x) for x in losses), out_dtypes=["f32", w["head"]().dtype.name])
      else:
        p = w["prefill"]().realize(); f = TinyJit(w["prefill"] if w["kind"] == "prefill" else w["decode"]); args = () if w["kind"] == "prefill" else w["args"]
        first = EB._out_bytes(f(*args))
        for _ in range(3): o = f(*args)
        rec.update(jit_bitexact=EB._out_bytes(o) == first, finite=bool(o.float().isfinite().all().item()), out_dtypes=[p.dtype.name, o.dtype.name])
      rec["ok"] = bool(rec["jit_bitexact"] and rec["finite"])
    except Exception as e:
      import traceback
      rec.update(ok=False, error=f"{type(e).__name__}: {e}"[:600], traceback=traceback.format_exc()[-1500:])
    out[f"{name}:{dt}"] = rec
  return {"items": out}

def _h_bench(job: dict) -> dict:
  sys.path.insert(0, str(JEPA_LAB / "envs" / "tinygrad_rsi")); sys.path.insert(0, str(JEPA_LAB))
  import tg_worker as W
  from scripts.gpu_guard import GpuGuard, GpuGuardError
  from tinygrad import Device, TinyJit, GlobalCounters
  name, dt, work = job["workload"], job["dtype"], Path(job["work"])
  res: dict = {"workload": name, "dtype": dt, "env": {k: os.environ.get(k) for k in ("DEV", "CACHELEVEL", "IGNORE_BEAM_CACHE", "BEAM", "JIT")}}
  ok, why = dtype_support(dt); res["dtype_support"] = why
  if not ok: res["skipped"] = f"dtype {dt} unsupported on this device: {why}"; return res
  g = GpuGuard(timeout_s=job.get("lock_timeout", 120)); g.__enter__()
  try:
    res["tinygrad_file"] = EB._assert_isolation(job["tree"]); dev = Device[Device.DEFAULT]
    seed0 = job["seeds"][0]
    # ---- cold: build + realize weights/inputs (excluded), then time the first real step -------------------------------------------
    t0 = time.perf_counter(); w = build(name, dt, seed0); dev.synchronize(); res["build_s"] = time.perf_counter() - t0
    k0 = GlobalCounters.kernel_count
    if w["kind"] == "train":
      step = TinyJit(w["train_step"])
      t0 = time.perf_counter(); l = step(*w["args"]); dev.synchronize(); res["cold_s"] = time.perf_counter() - t0
      losses = [EB._out_bytes(l)]
      for _ in range(TRAIN_STEPS - 1): l = step(*w["args"]); losses.append(EB._out_bytes(l))
      head = EB._out_bytes(w["head"]().contiguous().realize())
      # eager twin from the same seed (built after the JIT model so cold_s stays a true cold compile)
      we = build(name, dt, seed0); el, _ = _run_train(we, TRAIN_STEPS, None); ehead = EB._out_bytes(we["head"]().contiguous().realize())
      res["jit_replay_bitexact_vs_eager"] = (el == losses and ehead == head); del we
      outs0 = [(b"".join(losses), "f32", [TRAIN_STEPS]), (head, w["head"]().dtype.name, list(w["head"]().shape))]
      call = lambda: step(*w["args"])
    else:
      t0 = time.perf_counter(); p = w["prefill"]().realize(); dev.synchronize(); res["cold_s"] = time.perf_counter() - t0
      pb = (EB._out_bytes(p), p.dtype.name, list(p.shape))
      step = TinyJit(w["prefill"] if w["kind"] == "prefill" else w["decode"]); args = () if w["kind"] == "prefill" else w["args"]
      t0 = time.perf_counter(); o = step(*args); dev.synchronize(); res["first_step_s"] = time.perf_counter() - t0
      first = EB._out_bytes(o)
      for _ in range(3): o = step(*args)
      dev.synchronize(); res["jit_replay_bitexact_vs_eager"] = EB._out_bytes(o) == first
      outs0 = [pb, (EB._out_bytes(o), o.dtype.name, list(o.shape))]
      call = lambda: step(*args)
    res["cold_kernels"] = GlobalCounters.kernel_count - k0
    # ---- steady state ---------------------------------------------------------------------------------------------------------------
    timer = W.GpuTimer("CUDA", job["repeats"], job["warmup"]); res["stabilization"] = timer.stabilize(); res["l2_scrub_bytes"] = timer.scrub_bytes
    hist = []
    for attempt in range(job.get("max_attempts", 3)):
      for _ in range(job["warmup"]): call()
      dev.synchronize(); cw = W.ClockWindow(g, timer); cw.begin(); times = []
      for _ in range(job["repeats"]):
        dev.synchronize(); timer.scrub(); dev.synchronize()
        t0 = time.perf_counter(); call(); dev.synchronize(); times.append((time.perf_counter() - t0) * 1e3)
      cw.end(); d_gfx, d_mem, tmax, gmed = cw.drift(); hist.append({"gfx": d_gfx, "mem": d_mem, "tmax": tmax})
      rejected = d_gfx > EB.DRIFT_PCT or d_mem > EB.DRIFT_PCT or tmax > EB.MAX_TEMP_C
      if not rejected: break
      timer.warm_gpu(0.5)
    st = EB._stats(times)
    res.update(step_ms_median=st["median"], step_ms_iqr=st["iqr"], step_ms_q1=st["q1"], step_ms_q3=st["q3"], step_times_ms=times, clock_drift_gfx_pct=d_gfx,
               clock_drift_mem_pct=d_mem, max_temp_c=tmax, gpu_clock_mhz=gmed, drift_rejected=rejected, attempts=attempt + 1, drift_history=hist,
               repeats=job["repeats"], warmup=job["warmup"], train_steps=TRAIN_STEPS if w["kind"] == "train" else None)
    # ---- numerics files (seed0 from above; further seeds rebuilt) -------------------------------------------------------------------
    files = {}
    for s in job["seeds"]:
      if s == seed0: outs = outs0
      else:
        ws = build(name, dt, s)
        if ws["kind"] == "train":
          ls, _ = _run_train(ws, TRAIN_STEPS, TinyJit); h = ws["head"]().contiguous().realize()
          outs = [(b"".join(ls), "f32", [TRAIN_STEPS]), (EB._out_bytes(h), h.dtype.name, list(h.shape))]
        else:
          p = ws["prefill"]().realize(); o = ws["decode"](*ws["args"]).realize() if ws["kind"] == "decode" else p
          outs = [(EB._out_bytes(p), p.dtype.name, list(p.shape)), (EB._out_bytes(o), o.dtype.name, list(o.shape))]
        del ws
      fl = []
      for i, (b, dn, shp) in enumerate(outs):
        fp = work / f"{job['tag']}_s{s}_o{i}.bin"; fp.write_bytes(b); fl.append({"path": str(fp), "dtype": dn, "shape": shp})
      files[str(s)] = fl
    res["output_files"] = files
  finally:
    try: g.__exit__(None, None, None)
    except GpuGuardError as e:
      probs = [p for p in g.report.get("problems", []) if "clock drift" not in p]
      res["guard_postflight_warning"] = str(e)[:300]
      if probs: res["guard_fatal"] = probs
    res["guard"] = {k: g.report.get(k) for k in ("graphics_clock_drift_pct", "memory_clock_drift_pct", "max_temp_c", "problems", "ok")}
  return res

def helper_main(job_path: Path, result_path: Path) -> int:
  job = json.loads(Path(job_path).read_text()); t0 = time.time(); rc = 0
  try:
    tf = EB._assert_isolation(job["tree"])
    res = {"dry": _h_dry, "smoke": _h_smoke}.get(job["mode"], _h_bench)(job)
    res["tinygrad_file"] = tf; EB._assert_isolation(job["tree"])
  except BaseException as e:
    import traceback
    res = {"error": f"{type(e).__name__}: {e}"[:1000], "traceback": traceback.format_exc()[-3000:]}; rc = 2
  res.update(mode=job["mode"], tree=job["tree"], helper_wall_s=round(time.time() - t0, 2), python=sys.executable, torch_loaded="torch" in sys.modules)
  EB.atomic_write_json(result_path, res)
  return rc

# ====================================================================================================== controller (src venv)
def helper_cmd(tree: Path, jp: Path, rp: Path, pyc: Path, gpu: bool, dev: str, use_nix: bool, extra_env: dict | None = None) -> list[str]:
  envs = [f"PYTHONPATH={Path(tree).resolve()}", f"PYTHONPYCACHEPREFIX={pyc}", "PYTHONDONTWRITEBYTECODE=1", "PYTHONNOUSERSITE=1",
          f"DEV={dev if gpu or dev == 'CPU' else 'NULL'}"] + [f"{k}={v}" for k, v in (extra_env or {}).items()] + ([] if gpu else ["CUDA_VISIBLE_DEVICES="])
  cmd = ["env", *envs, str(TG_PY), str(Path(__file__).resolve()), "--helper", "--job", str(jp), "--result", str(rp)]
  return (["nix", "develop", str(REPO), "--command"] + cmd) if use_nix else cmd

def run_helper(tree: Path, job: dict, gpu: bool, work: Path, tag: str, use_nix=True, extra_env=None, dev="CUDA", timeout_s=4 * 3600):
  job = dict(job, tree=str(Path(tree).resolve()), tag=tag, work=str(work))
  jp, rp, pyc = work / f"{tag}.job.json", work / f"{tag}.result.json", work / f"pycache_{tag}"
  EB.atomic_write_json(jp, job)
  if rp.exists(): rp.unlink()
  cmd = helper_cmd(tree, jp, rp, pyc, gpu, dev, use_nix, extra_env)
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

def bench_row(name: str, dt: str, b: dict, p: dict, num: dict) -> dict:
  skipped = b.get("skipped") or p.get("skipped")
  row = {"workload": name, "dtype": dt, "kind": WORKLOADS[name]["kind"], "source": WORKLOADS[name]["source"], "status": "skipped" if skipped else "measured",
         "skip_reason": skipped, "cold_s_base": b.get("cold_s"), "cold_s_patch": p.get("cold_s"), "step_ms_base": b.get("step_ms_median"),
         "step_ms_patch": p.get("step_ms_median"), "step_iqr_base": b.get("step_ms_iqr"), "step_iqr_patch": p.get("step_ms_iqr"),
         "kernels_base": b.get("cold_kernels"), "kernels_patch": p.get("cold_kernels"), "speedup_x": None, "cold_overhead_pct": None,
         "max_output_err": num.get("max_output_err"), "allclose": bool(num.get("allclose")), "dtype_match": bool(num.get("dtype_match")),
         "jit_bitexact": bool(b.get("jit_replay_bitexact_vs_eager") and p.get("jit_replay_bitexact_vs_eager")),
         "drift_rejected": bool(b.get("drift_rejected") or p.get("drift_rejected")), "errors": [x for x in (b.get("error"), p.get("error")) if x]}
  if row["step_ms_base"] and row["step_ms_patch"]: row["speedup_x"] = row["step_ms_base"] / row["step_ms_patch"]
  if row["cold_s_base"] and row["cold_s_patch"]: row["cold_overhead_pct"] = 100 * (row["cold_s_patch"] / row["cold_s_base"] - 1)
  row["valid"] = (not skipped and not row["errors"] and not row["drift_rejected"] and row["allclose"] and row["dtype_match"] and row["jit_bitexact"])
  return row

def validate_report(rep: dict) -> list[str]:
  """Schema check of a GPU report (pure). Returns a list of problems (empty = valid)."""
  probs = [f"missing top-level {k}" for k in ("mode", "base_repo", "patch_repo", "hygiene", "rows") if k not in rep]
  h = rep.get("hygiene", {})
  if h.get("l2_scrub_bytes") != EB.L2_SCRUB_BYTES: probs.append("hygiene.l2_scrub_bytes != 96 MiB")
  if h.get("allow_test_size") is not False: probs.append("hygiene.allow_test_size must be False")
  for i, r in enumerate(rep.get("rows", [])):
    probs += [f"row {i}: missing {k}" for k in REQUIRED_ROW_KEYS if k not in r]
    if r.get("valid") and not (r.get("allclose") and r.get("dtype_match") and r.get("jit_bitexact") and not r.get("drift_rejected")): probs.append(f"row {i}: valid but gate failed")
    if r.get("status") not in ("measured", "skipped"): probs.append(f"row {i}: bad status")
  return probs

def markdown(rows: list[dict]) -> str:
  g = lambda x, f="{:.3f}": "—" if not isinstance(x, (int, float)) else f.format(x)
  L = ["| workload | dtype | cold_s base | cold_s patch | step_ms base ±IQR | step_ms patch ±IQR | speedup_x | allclose | dtype | jit_bitexact | valid |", "|---|---|---|---|---|---|---|---|---|---|---|"]
  for r in rows:
    L.append(f"| {r['workload']} | {r['dtype']} | {g(r['cold_s_base'], '{:.2f}')} | {g(r['cold_s_patch'], '{:.2f}')} | {g(r['step_ms_base'])} ±{g(r['step_iqr_base'])} | "
             f"{g(r['step_ms_patch'])} ±{g(r['step_iqr_patch'])} | {g(r['speedup_x'], '{:.4f}')} | {r['allclose']} | {r['dtype_match']} | {r['jit_bitexact']} | "
             f"{'skipped' if r['status'] == 'skipped' else r['valid']} |")
  v = [r for r in rows if r["valid"]]
  if v: L += ["", f"geomean speedup (valid rows): {EB._geomean([r['speedup_x'] for r in v]):.4f}x over {len(v)} rows"]
  return "\n".join(L) + "\n"

def parse_items(workloads, dtypes) -> list[tuple[str, str]]:
  for w in workloads:
    if w not in WORKLOADS: raise SystemExit(f"unknown workload {w!r}; choose from {list(WORKLOADS)}")
  for d in dtypes:
    if d not in DTYPES: raise SystemExit(f"unknown dtype {d!r}; choose from {list(DTYPES)}")
  return [(w, d) for w in workloads for d in dtypes]

def build_parser():
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument("--helper", action="store_true"); ap.add_argument("--job"); ap.add_argument("--result")
  ap.add_argument("--list", action="store_true"); ap.add_argument("--plan-only", action="store_true"); ap.add_argument("--dry-run", action="store_true")
  ap.add_argument("--cpu-smoke", action="store_true", help="DEV=CPU real execution of the tiny configs (numerics/jit_bitexact code paths, no GPU)")
  ap.add_argument("--tiny", action="store_true", help="with --dry-run: scaled-down configs (unit tests)")
  ap.add_argument("--validate", type=Path, help="schema-check an existing report JSON")
  ap.add_argument("--base-repo", type=Path, default=TG_REPO); ap.add_argument("--patch-repo", type=Path)
  ap.add_argument("--workloads", nargs="+", default=list(WORKLOADS)); ap.add_argument("--dtypes", nargs="+", default=list(DEFAULT_DTYPES))
  ap.add_argument("--repeats", type=int, default=15); ap.add_argument("--warmup", type=int, default=3)
  ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1]); ap.add_argument("--no-nix", action="store_true")
  ap.add_argument("--dev", default="CUDA", choices=["CUDA", "CUDA:PTX"]); ap.add_argument("--lock-timeout", type=float, default=120)
  ap.add_argument("--work-dir", type=Path); ap.add_argument("--keep-outputs", action="store_true"); ap.add_argument("--out-json", type=Path)
  return ap

def main(argv=None) -> int:
  a = build_parser().parse_args(argv)
  if a.helper: return helper_main(Path(a.job), Path(a.result))
  if a.list: print(json.dumps({"workloads": WORKLOADS, "dtypes": list(DTYPES), "default_dtypes": list(DEFAULT_DTYPES), "train_steps": TRAIN_STEPS}, indent=1)); return 0
  if a.validate:
    probs = validate_report(json.loads(a.validate.read_text())); print(json.dumps({"ok": not probs, "problems": probs}, indent=1)); return 0 if not probs else 1
  items = parse_items(a.workloads, a.dtypes)
  env = {"CACHELEVEL": "0", "IGNORE_BEAM_CACHE": "1", "BEAM": "0"}
  if a.plan_only:
    trees = [("base", a.base_repo)] + ([("patch", a.patch_repo)] if a.patch_repo else [])
    print(json.dumps({"plan_only": True, "items": [f"{w}:{d}" for w, d in items], "trees": {t: str(p) for t, p in trees}, "env": env, "dev": a.dev,
                      "hygiene": {"repeats": a.repeats, "warmup": a.warmup, "l2_scrub_bytes": EB.L2_SCRUB_BYTES, "drift_reject_pct": EB.DRIFT_PCT,
                                  "max_temp_c": EB.MAX_TEMP_C, "allow_test_size": False, "lock": "scripts/gpu_guard.GpuGuard (exclusive)"},
                      "tolerances": EB.E2E_TOL, "seeds": a.seeds,
                      "helper_cmd_example": shlex.join(helper_cmd(a.patch_repo or a.base_repo, Path("<job>"), Path("<result>"), Path("<pyc>"), True, a.dev, not a.no_nix, env))}, indent=1))
    return 0
  work = Path(a.work_dir or tempfile.mkdtemp(prefix="real_e2e_", dir="/tmp")); work.mkdir(parents=True, exist_ok=True)
  if a.dry_run or a.cpu_smoke:
    mode, dev = ("smoke", "CPU") if a.cpu_smoke else ("dry", "NULL")
    trees = [("base", a.base_repo)] + ([("patch", a.patch_repo)] if a.patch_repo else [])
    rep = {"mode": "cpu_smoke" if a.cpu_smoke else "dry_run", "tiny": a.tiny or a.cpu_smoke, "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "trees": {}, "commands": []}
    for tag, tree in trees:
      r, c = run_helper(tree, {"mode": mode, "items": items, "tiny": a.tiny}, False, work, f"{mode}_{tag}", not a.no_nix, dev=dev, timeout_s=3600)
      rep["trees"][tag] = r; rep["commands"].append(c)
    rep["ok"] = all(not r.get("error") and r.get("items") and all(i.get("ok") for i in r["items"].values()) for r in rep["trees"].values())
    if a.out_json: EB.atomic_write_json(a.out_json, rep)
    print(json.dumps({t: r.get("error") or {k: {f: v.get(f) for f in ("ok", "n_kernels", "out_dtypes", "null_wall_s", "jit_captured", "jit_bitexact", "finite", "skipped", "error") if f in v} for k, v in r["items"].items()}
                      for t, r in rep["trees"].items()} | {"ok": rep["ok"]}, indent=1))
    return 0 if rep["ok"] else 1
  if not a.patch_repo: raise SystemExit("--patch-repo is required for the GPU benchmark")
  if os.environ.get("CUDA_VISIBLE_DEVICES") == "": raise SystemExit("GPU benchmark requested but CUDA_VISIBLE_DEVICES='' (use --dry-run / --plan-only)")
  rows, raw, cmds = [], {}, []
  for name, dt in items:
    pair = {}
    for tag, tree in (("base", a.base_repo), ("patch", a.patch_repo)):
      job = {"mode": "bench", "workload": name, "dtype": dt, "repeats": a.repeats, "warmup": a.warmup, "seeds": a.seeds, "lock_timeout": a.lock_timeout}
      r, c = run_helper(tree, job, True, work, f"{tag}_{name}_{dt}", not a.no_nix, env, dev=a.dev); pair[tag] = r; cmds.append(c)
    num = EB.compare_outputs(pair["base"]["output_files"], pair["patch"]["output_files"]) \
          if pair["base"].get("output_files") and pair["patch"].get("output_files") else {"allclose": False, "dtype_match": False}
    rows.append(bench_row(name, dt, pair["base"], pair["patch"], num))
    raw[f"{name}:{dt}"] = {k: {kk: vv for kk, vv in v.items() if kk != "output_files"} for k, v in pair.items()} | {"numerics": num}
    if not a.keep_outputs:
      for f in work.glob(f"*_{name}_{dt}_s*_o*.bin"): f.unlink()
  md = markdown(rows)
  rep = {"mode": "real_model_e2e_bench", "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "base_repo": str(a.base_repo), "patch_repo": str(a.patch_repo), "dev": a.dev,
         "hygiene": {"l2_scrub_bytes": EB.L2_SCRUB_BYTES, "repeats": a.repeats, "warmup": a.warmup, "drift_reject_pct": EB.DRIFT_PCT, "max_temp_c": EB.MAX_TEMP_C,
                     "allow_test_size": False, "jit": "TinyJit", "sync": "Device.synchronize before/after every timed step", "env": env, "train_steps": TRAIN_STEPS},
         "tolerances": EB.E2E_TOL, "rows": rows, "raw": raw, "commands": cmds, "markdown": md}
  rep["schema_problems"] = validate_report(rep)
  if a.out_json: EB.atomic_write_json(a.out_json, rep); a.out_json.with_suffix(".md").write_text(md)
  print(md)
  return 0 if all(r["valid"] or r["status"] == "skipped" for r in rows) and not rep["schema_problems"] else 1

if __name__ == "__main__":
  sys.exit(main())
