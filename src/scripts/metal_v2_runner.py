#!/usr/bin/env python3
"""V2 cross-vendor Tier-2 verification on an Apple M1 Max (DEV=METAL) -- Worker V2-D-CrossArch.

One file, two roles (stdlib only at top level; tinygrad / numpy are imported only inside the remote modes that run in their venvs):
  LOCAL orchestrator (Linux, never touches the local GPU: CUDA_VISIBLE_DEVICES=""): ssh/scp to <mac-host> (--host, else TINY_RSI_MAC_SSH / TINY_RSI_METAL_HOST), ALL remote
    state strictly inside ~/tiny-rsi-metal (uv cache, uv-managed CPython 3.12, tinygrad cache via XDG_CACHE_HOME, TMPDIR, venvs, clones,
    outputs), every remote execution wrapped in `caffeinate -dimsu`, long steps launched detached (nohup) and polled so an SSH drop
    never kills a measurement. Results + logs are copied back into src/runs/v2/metal/.
  REMOTE modes (`--remote <mode>`, run on the Mac):
    specs       (venv-tg)   Device['METAL'] renderer/arch/tensor cores/supported dtypes + bf16/fp16 functional probes -> metal_device.json
    gate0-run   (venv-tg)   Step 2a: 15 representative ops, TinyJit, Device.synchronize() + 96 MiB scrub + synchronize around every
                            timed call, wall clock after the closing sync -> gate0_run<i>.json (one process per independent run)
    gate0-agg   (any)       5 runs -> metal_gate0_cv.json: per op median, IQR, exact CV% across the 5 run medians (+ within-run CV)
    e2e-helper  (venv-tg)   Step 2b helper: one tree x one whole-block workload (e2e_bench.build_workload) -> cold compile, TinyJit
                            steady-state step (15 repeats, 3 warmup, scrub+sync), JIT-vs-eager bit-exactness, per-seed outputs
    e2e         (venv-test) Step 2b controller: per item runs base(master) -> p1 -> p2-p4 -> combined -> base again (ABA noise floor),
                            numpy allclose (e2e_bench.E2E_TOL) of each patch vs base, base-vs-base determinism -> metal_e2e.json
    tests       (venv-test) Step 2c: upstream tinygrad suites with DEV=METAL (test/null with DEV=NULL as upstream CI) on
                            combined-v2-coalesced AND master (baseline attribution) -> metal_upstream_tests.json
Remote layout (~/tiny-rsi-metal): tinygrad/ (clone @ d9597fdd7, pinned+verified), worktrees/<patch>/ (git worktree + git apply --index,
  sha256-verified), venv-tg/ (CPython 3.12, ZERO packages; the tree is selected with PYTHONPATH and asserted at import), venv-test/
  (numpy, pytest, pytest-xdist, hypothesis, torch==2.9.1 CPU wheel for the test_ops oracle; never used to run timed code), lab/ (this file,
  e2e_bench.py, workloads.py, patches), out/, logs/.
Honesty notes: macOS exposes no GPU clock/temperature telemetry to non-root users, so the CUDA clock-drift gate cannot be applied;
  instead we log `pmset -g therm`/power source per run, report the real CV%, and bracket every E2E item with two base measurements
  (base_ab_drift_pct). Rows whose |patch-base| is within the run-to-run noise are labelled `within_noise` rather than claimed.

  CUDA_VISIBLE_DEVICES="" src/.venv/bin/python src/scripts/metal_v2_runner.py --plan-only
  CUDA_VISIBLE_DEVICES="" src/.venv/bin/python src/scripts/metal_v2_runner.py --steps provision specs gate0 e2e tests fetch
"""
from __future__ import annotations
import argparse, json, math, os, shlex, statistics, subprocess, sys, time
from pathlib import Path

TG_REPO = "https://github.com/tinygrad/tinygrad.git"
TG_SHA = "d9597fdd7bdf485cd24957164503076a3d83be30"
HOST = os.environ.get("TINY_RSI_MAC_SSH") or os.environ.get("TINY_RSI_METAL_HOST") or "user@apple-silicon-host"   # --host overrides
REMOTE_DIRNAME = "tiny-rsi-metal"
PATCHES = ("p1-tc-multi-reduce", "p2-p4-coalesced", "combined-v2-coalesced")
WORKLOADS = ("llama_block_fwd", "llama_block_fwd_bwd", "whisper_block_fwd", "resnet_block_fwd", "moe_block_fwd")
L2_SCRUB_BYTES = 96 * 1024 * 1024
TEST_DEPS = ["numpy", "pytest", "pytest-xdist", "hypothesis>=6.148.9", "torch==2.9.1"]
UPSTREAM_TESTS = [("null_linearizer", "test/null/test_linearizer.py", "NULL"), ("null_process_replay", "test/null/test_process_replay.py", "NULL"),
                  ("runtime_linearizer", "test/runtime/test_linearizer.py", "METAL"), ("runtime_linearizer_dumb", "test/runtime/test_linearizer_dumb.py", "METAL"),
                  ("runtime_search", "test/runtime/test_search.py", "METAL"), ("runtime_tensor_cores", "test/runtime/test_tensor_cores.py", "METAL"),
                  ("runtime_ops", "test/runtime/test_ops.py", "METAL")]
STEPS = ("provision", "specs", "gate0", "e2e", "tests", "fetch")
HERE = Path(__file__).resolve().parent
JEPA_LAB = HERE.parent
LOCAL_OUT = JEPA_LAB / "runs" / "v2" / "metal"
PATCH_DIR = JEPA_LAB / "runs" / "v2" / "tier2_patches"
LAB_FILES = {"metal_v2_runner.py": HERE / "metal_v2_runner.py", "e2e_bench.py": JEPA_LAB / "eval" / "e2e_bench.py",
             "workloads.py": JEPA_LAB / "envs" / "tinygrad_rsi" / "workloads.py"}

def now(): return time.strftime("%Y-%m-%dT%H:%M:%S%z")
def jdump(path, obj):
  path = Path(path); path.parent.mkdir(parents=True, exist_ok=True); tmp = path.with_suffix(path.suffix + ".tmp")
  tmp.write_text(json.dumps(obj, indent=1, default=str)); os.replace(tmp, path)

def stats(xs: list[float]) -> dict:
  xs = sorted(float(x) for x in xs); n = len(xs)
  if n == 0: return {"n": 0}
  q = statistics.quantiles(xs, n=4, method="inclusive") if n > 1 else [xs[0]] * 3
  mean = statistics.fmean(xs); sd = statistics.stdev(xs) if n > 1 else 0.0
  return {"n": n, "median": statistics.median(xs), "q1": q[0], "q3": q[2], "iqr": q[2] - q[0], "mean": mean, "stdev": sd,
          "cv_pct": 100.0 * sd / mean if mean else float("nan"), "iqr_over_median_pct": 100.0 * (q[2] - q[0]) / statistics.median(xs), "min": xs[0], "max": xs[-1]}

def sh_out(cmd: list[str]) -> str:
  try: return subprocess.run(cmd, capture_output=True, text=True, timeout=60).stdout.strip()
  except Exception as e: return f"<{type(e).__name__}: {e}>"

def mac_state() -> dict:
  """Thermal / power state (no root needed). There is no GPU clock/temp telemetry for non-root users on macOS."""
  return {"t": now(), "therm": sh_out(["pmset", "-g", "therm"])[-400:], "batt": sh_out(["pmset", "-g", "batt"])[-200:],
          "lowpowermode": sh_out(["bash", "-c", "pmset -g | grep -i lowpowermode || true"])}

# ====================================================================================================== REMOTE: tinygrad side (venv-tg)
def _assert_tree(tree: str) -> str:
  import tinygrad
  f = Path(tinygrad.__file__).resolve()
  if Path(tree).resolve() not in f.parents: raise RuntimeError(f"tinygrad imported from {f}, expected under {tree}")
  for m in ("torch", "numpy"):
    if m in sys.modules: raise RuntimeError(f"{m} loaded in the zero-ML-deps tinygrad process")
  return str(f)

class Scrubber:
  """96 MiB read+write pass (3x the 32 MiB L2 of the CUDA reference; > 2x the M1 Max 48 MiB SLC) as a captured TinyJit program."""
  def __init__(self):
    from tinygrad import Tensor, TinyJit, dtypes
    self.buf = Tensor.ones(L2_SCRUB_BYTES // 4, dtype=dtypes.float32).contiguous().realize()
    self.fn = TinyJit(lambda x: (x * 1.0001 + 1.0).contiguous())
    for _ in range(3): self.out = self.fn(self.buf)
  def __call__(self): self.out = self.fn(self.buf)

def remote_specs(out: Path) -> dict:
  from tinygrad import Tensor, Device, dtypes
  tree = os.environ["PYTHONPATH"].split(":")[0]; res = {"tinygrad_file": _assert_tree(tree), "env_DEV": os.environ.get("DEV")}
  d = Device["METAL"]; ren = d.renderer
  res.update(device=Device.DEFAULT, renderer=type(ren).__name__, arch=getattr(d, "arch", None),
             tensor_cores=[f"{tc.dtype_in.name}->{tc.dtype_out.name} {tc.dims}" for tc in ren.tensor_cores],
             supported_dtypes=sorted(x.name for x in ren.supported_dtypes()) if hasattr(ren, "supported_dtypes") else None)
  try:
    import tinygrad.runtime.ops_metal as om
    res["mtl_device_name"] = om.objc.msg("UTF8String", om.ctypes.c_char_p)(d.sysdevice.name()).decode()
  except Exception as e: res["mtl_device_name_error"] = str(e)[:200]
  probes = {}
  for name, dt in (("fp32", dtypes.float32), ("fp16", dtypes.float16), ("bf16", dtypes.bfloat16)):
    p = {"in_renderer_supported_dtypes": (dt.name in (res["supported_dtypes"] or [])) if res["supported_dtypes"] else None}
    try:
      Tensor.manual_seed(0)
      a, b = Tensor.rand(64, 64, dtype=dtypes.float32), Tensor.rand(64, 64, dtype=dtypes.float32)
      ref = (a @ b).tolist(); got = (a.cast(dt) @ b.cast(dt)).float().tolist()
      err = max(abs(x - y) for rr, gg in zip(ref, got) for x, y in zip(rr, gg))
      p.update(matmul_ok=True, max_abs_err_vs_fp32=err)
      x = (Tensor.rand(1024, dtype=dtypes.float32).cast(dt) * 3 + 1).exp2().sum().float().item(); p["elementwise_reduce_ok"] = math.isfinite(x)
    except Exception as e: p.update(matmul_ok=False, error=f"{type(e).__name__}: {e}"[:400])
    probes[name] = p
  res["dtype_probes"] = probes
  sp = sh_out(["system_profiler", "SPDisplaysDataType", "SPHardwareDataType"])
  grab = lambda key: next((l.split(":", 1)[1].strip() for l in sp.splitlines() if l.strip().startswith(key + ":")), None)
  res["hardware"] = {"chip": sh_out(["sysctl", "-n", "machdep.cpu.brand_string"]), "model": sh_out(["sysctl", "-n", "hw.model"]),
                     "mem_bytes": int(sh_out(["sysctl", "-n", "hw.memsize"]) or 0), "ncpu": sh_out(["sysctl", "-n", "hw.ncpu"]),
                     "perf_cores": sh_out(["sysctl", "-n", "hw.perflevel0.physicalcpu"]), "eff_cores": sh_out(["sysctl", "-n", "hw.perflevel1.physicalcpu"]),
                     "gpu_cores": grab("Total Number of Cores"), "metal_support": grab("Metal Support"), "chipset_model": grab("Chipset Model"),
                     "macos": sh_out(["sw_vers", "-productVersion"]) + " (" + sh_out(["sw_vers", "-buildVersion"]) + ")", "kernel": sh_out(["uname", "-r"]),
                     "displays_attached": sp.count("Resolution:"), "state": mac_state()}
  # M1 (Apple7 / G13) has no native bf16 ALUs: MSL `bfloat` is emulated by the compiler (native bf16 arrives with Apple9/M3-class GPUs).
  res["bf16_native_on_this_gpu"] = bool(res["arch"] and res["arch"].startswith("Apple") and int(res["arch"][5:]) >= 9)
  res["e2e_dtypes_chosen"] = ["fp16", "fp32"] if not res["bf16_native_on_this_gpu"] else ["fp16", "bf16"]
  jdump(out, res); print(json.dumps(res, indent=1)); return res

GATE0_OPS = [  # (name, dtype, input shapes, fn) -- 15 representative tinygrad ops / workload fragments
  ("matmul_2048_fp32", "fp32", [(2048, 2048), (2048, 2048)], lambda a, b: a @ b),
  ("matmul_2048_fp16_tc", "fp16", [(2048, 2048), (2048, 2048)], lambda a, b: a @ b),
  ("matmul_4096_fp16_tc", "fp16", [(4096, 4096), (4096, 4096)], lambda a, b: a @ b),
  ("bmm_16x512x512x128_fp16", "fp16", [(16, 512, 512), (16, 512, 128)], lambda a, b: a @ b),
  ("swiglu_512x4096x7168_fp16", "fp16", [(512, 4096), (4096, 7168), (4096, 7168)], lambda x, w1, w3: (x @ w1).silu() * (x @ w3)),
  ("conv3x3_16x64x56_fp16", "fp16", [(16, 64, 56, 56), (64, 64, 3, 3)], lambda x, w: x.conv2d(w, padding=1)),
  ("conv1x1_16x256x56_fp32", "fp32", [(16, 256, 56, 56), (64, 256, 1, 1)], lambda x, w: x.conv2d(w)),
  ("softmax_4096x4096_fp32", "fp32", [(4096, 4096)], lambda x: x.softmax(-1)),
  ("layernorm_8192x1024_fp16", "fp16", [(8192, 1024)], lambda x: x.layernorm()),
  ("rmsnorm_8192x4096_fp32", "fp32", [(8192, 4096)], lambda x: x * (x.square().mean(-1, keepdim=True) + 1e-6).rsqrt()),
  ("sum_64M_fp32", "fp32", [(64 * 1024 * 1024,)], lambda x: x.sum()),
  ("rowsum_4096x8192_fp32", "fp32", [(4096, 8192)], lambda x: x.sum(1)),
  ("add_32M_fp32", "fp32", [(32 * 1024 * 1024,), (32 * 1024 * 1024,)], lambda a, b: a + b),
  ("transpose_4096_fp32", "fp32", [(4096, 4096)], lambda x: x.T),
  ("sdpa_1x16x1024x128_fp16", "fp16", [(1, 16, 1024, 128)] * 3, lambda q, k, v: q.scaled_dot_product_attention(k, v, is_causal=True)),
]

def remote_gate0_run(out: Path, run_idx: int, repeats: int, warmup: int) -> dict:
  from tinygrad import Tensor, Device, TinyJit, dtypes
  tree = os.environ["PYTHONPATH"].split(":")[0]
  dev = Device["METAL"]; DT = {"fp32": dtypes.float32, "fp16": dtypes.float16}
  res = {"run_idx": run_idx, "tinygrad_file": _assert_tree(tree), "repeats": repeats, "warmup": warmup, "l2_scrub_bytes": L2_SCRUB_BYTES,
         "env": {k: os.environ.get(k) for k in ("DEV", "BEAM", "CACHELEVEL", "JIT")}, "state_before": mac_state(), "ops": {}}
  scrub = Scrubber(); dev.synchronize()
  for name, dt, shapes, fn in GATE0_OPS:
    rec: dict = {"dtype": dt, "shapes": shapes}
    try:
      Tensor.manual_seed(run_idx * 1000 + len(res["ops"]))
      xs = [(Tensor.rand(*s, dtype=dtypes.float32) * 2 - 1).cast(DT[dt]).contiguous().realize() for s in shapes]
      jf = TinyJit(lambda *a, fn=fn: fn(*a).contiguous())
      dev.synchronize()
      for _ in range(warmup): o = jf(*xs)
      dev.synchronize(); times = []
      for _ in range(repeats):
        dev.synchronize(); scrub(); dev.synchronize()
        t0 = time.perf_counter(); o = jf(*xs); dev.synchronize(); times.append((time.perf_counter() - t0) * 1e3)
      chk = o.float().sum().item()        # read back: the timed program really executed (no lazy-eval illusion)
      rec.update(times_ms=times, **{f"{k}_ms" if k in ("median", "q1", "q3", "iqr", "mean", "stdev", "min", "max") else k: v for k, v in stats(times).items()},
                 checksum=chk, checksum_finite=math.isfinite(chk), jit_captured=bool(getattr(jf, "captured", None) is not None))
      del xs, o, jf
    except Exception as e:
      import traceback
      rec.update(error=f"{type(e).__name__}: {e}"[:400], traceback=traceback.format_exc()[-1200:])
    res["ops"][name] = rec; print(f"run{run_idx} {name}: {rec.get('median_ms', rec.get('error'))}", flush=True)
  res["state_after"] = mac_state(); jdump(out, res); return res

def gate0_aggregate(run_files: list[Path], out: Path, specs: dict | None = None) -> dict:
  runs = [json.loads(Path(f).read_text()) for f in run_files]
  ops = {}
  for name in runs[0]["ops"]:
    meds = [r["ops"][name].get("median_ms") for r in runs]
    errs = [r["ops"][name].get("error") for r in runs if r["ops"][name].get("error")]
    if errs or any(m is None for m in meds): ops[name] = {"error": errs[:2] or "missing"}; continue
    between = stats(meds); pooled = stats([t for r in runs for t in r["ops"][name]["times_ms"]])
    ops[name] = {"dtype": runs[0]["ops"][name]["dtype"], "run_medians_ms": meds, "median_ms": between["median"], "q1_ms": between["q1"], "q3_ms": between["q3"],
                 "iqr_ms": between["iqr"], "cv_pct_between_runs": between["cv_pct"], "iqr_over_median_pct_between_runs": between["iqr_over_median_pct"],
                 "within_run_cv_pct": [r["ops"][name]["cv_pct"] for r in runs], "within_run_cv_pct_median": statistics.median(r["ops"][name]["cv_pct"] for r in runs),
                 "pooled_samples": {k: pooled[k] for k in ("n", "median", "q1", "q3", "iqr", "cv_pct")}, "checksums_finite": all(r["ops"][name]["checksum_finite"] for r in runs)}
  ok = [v for v in ops.values() if "error" not in v]
  cvs = [v["cv_pct_between_runs"] for v in ok]
  res = {"step": "2a_metal_gate0_calibration", "created_at": now(), "device": "METAL", "n_runs": len(runs), "repeats_per_run": runs[0]["repeats"],
         "warmup": runs[0]["warmup"], "l2_scrub_bytes": L2_SCRUB_BYTES, "hygiene": "TinyJit per op; Device.synchronize() -> 96 MiB scrub -> synchronize -> "
         "t0 -> call -> synchronize -> t1; each run is an independent process; readback checksum after timing",
         "cv_definition": "100 * stdev(5 per-run medians) / mean(5 per-run medians) (sample stdev, n-1)",
         "summary": {"ops_ok": len(ok), "ops_total": len(ops), "cv_pct_median": statistics.median(cvs) if cvs else None, "cv_pct_max": max(cvs) if cvs else None,
                     "ops_cv_le_1pct": sum(c <= 1 for c in cvs), "ops_cv_le_3pct": sum(c <= 3 for c in cvs), "ops_cv_gt_3pct": [k for k, v in ops.items() if "error" not in v and v["cv_pct_between_runs"] > 3],
                     "gate_3pct_pass": bool(cvs) and all(c <= 3 for c in cvs)},
         "caveats": ["personal laptop: macOS WindowServer + background daemons share the GPU; no exclusive lock exists on macOS",
                     "no GPU clock/temperature telemetry without root, so the CUDA >3% clock-drift rejection cannot be applied; pmset therm/batt logged per run",
                     "wall-clock after Device.synchronize() includes Metal command-buffer submit/complete latency (~tens of us)"],
         "per_run_state": [{"run": r["run_idx"], "before": r["state_before"], "after": r["state_after"]} for r in runs], "ops": ops}
  if specs: res["device_specs"] = specs
  jdump(out, res); return res

def remote_e2e_helper(job_path: Path, result_path: Path) -> int:
  job = json.loads(job_path.read_text()); t_start = time.time(); rc = 0
  sys.path.insert(0, job["lab"])
  res: dict = {"workload": job["workload"], "dtype": job["dtype"], "tag": job["tag"]}
  try:
    import e2e_bench as EB
    from tinygrad import Tensor, Device, TinyJit
    from tinygrad.helpers import GlobalCounters, getenv
    res["tinygrad_file"] = _assert_tree(job["tree"]); res["env"] = {k: os.environ.get(k) for k in ("DEV", "CACHELEVEL", "IGNORE_BEAM_CACHE", "BEAM", "JIT")}
    name, dt, work = job["workload"], job["dtype"], Path(job["work"]); dev = Device["METAL"]; res["jit"] = getenv("JIT", 1)
    res["state_before"] = mac_state()
    t0 = time.perf_counter(); leaves = list(EB._make_leaves(name, dt, job["seeds"][0])); dev.synchronize(); res["leaf_gen_s"] = time.perf_counter() - t0
    k0 = GlobalCounters.kernel_count
    t0 = time.perf_counter(); outs = [o.contiguous() for o in EB.build_workload(name, dt, EB._Leaves("replay", given=leaves))]; Tensor.realize(*outs); dev.synchronize()
    res["compile_s"] = time.perf_counter() - t0; res["cold_kernels"] = GlobalCounters.kernel_count - k0
    eager0 = [EB._out_bytes(o) for o in outs]
    res.update(n_leaves=len(leaves), out_dtypes=[o.dtype.name for o in outs], out_shapes=[list(o.shape) for o in outs]); del outs
    @TinyJit
    def step(*args): return [o.contiguous() for o in EB.build_workload(name, dt, EB._Leaves("replay", given=args))]
    scrub = Scrubber()
    for _ in range(job["warmup"]): o = step(*leaves)
    dev.synchronize(); times = []
    for _ in range(job["repeats"]):
      dev.synchronize(); scrub(); dev.synchronize()
      t0 = time.perf_counter(); o = step(*leaves); dev.synchronize(); times.append((time.perf_counter() - t0) * 1e3)
    st = stats(times)
    res.update(step_ms_median=st["median"], step_ms_iqr=st["iqr"], step_ms_q1=st["q1"], step_ms_q3=st["q3"], step_cv_pct=st["cv_pct"], step_times_ms=times,
               repeats=job["repeats"], warmup=job["warmup"], l2_scrub_bytes=L2_SCRUB_BYTES)
    try: res["jit_kernels"] = len(step.captured._linear.src)
    except Exception: res["jit_kernels"] = None
    res["jit_replay_bitexact_vs_eager"] = [EB._out_bytes(x) for x in o] == eager0
    files = {}
    for s in job["seeds"]:
      lvs = leaves if s == job["seeds"][0] else list(EB._make_leaves(name, dt, s))
      o = step(*lvs); dev.synchronize(); fl = []
      for i, x in enumerate(o):
        p = work / f"{job['tag']}_s{s}_o{i}.bin"; p.write_bytes(EB._out_bytes(x)); fl.append({"path": str(p), "dtype": x.dtype.name, "shape": list(x.shape)})
      files[str(s)] = fl
    res["output_files"] = files; res["state_after"] = mac_state()
  except BaseException as e:
    import traceback
    res.update(error=f"{type(e).__name__}: {e}"[:1000], traceback=traceback.format_exc()[-3000:]); rc = 2
  res.update(helper_wall_s=round(time.time() - t_start, 2), python=sys.executable, torch_loaded="torch" in sys.modules, numpy_loaded="numpy" in sys.modules)
  jdump(result_path, res); return rc

# ====================================================================================================== REMOTE: controllers (venv-test)
def _rpaths():
  base = Path(os.environ.get("TRM_BASE", str(Path.home() / REMOTE_DIRNAME)))
  return base, base / "venv-tg" / "bin" / "python", base / "venv-test" / "bin" / "python", base / "lab"

def _tree(base: Path, name: str) -> Path: return base / "tinygrad" if name == "master" else base / "worktrees" / name

def _tg_env(tree: Path, dev: str = "METAL", extra: dict | None = None) -> dict:
  env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "VIRTUAL_ENV")}
  env.update(PYTHONPATH=str(tree), DEV=dev, PYTHONDONTWRITEBYTECODE="1", PYTHONNOUSERSITE="1", **(extra or {}))
  return env

def remote_e2e(out: Path, dtypes_: list[str], workloads: list[str], patches: list[str], repeats: int, warmup: int, seeds: list[int], timeout_s: int) -> dict:
  base, tg_py, _, lab = _rpaths(); sys.path.insert(0, str(lab))
  import e2e_bench as EB
  work = base / "work" / "e2e"; work.mkdir(parents=True, exist_ok=True)
  order = ["base_a", *patches, "base_b"]
  prev = json.loads(out.read_text()) if out.exists() else {}
  rows, raw = list(prev.get("rows", [])), dict(prev.get("raw", {}))
  done_items = {f"{r['workload']}:{r['dtype']}" for r in rows if r.get("_complete")}
  for name in workloads:
    for dt in dtypes_:
      key = f"{name}:{dt}"
      if key in done_items: print(f"skip {key} (done)", flush=True); continue
      pair = {}
      for tag in order:
        tree = _tree(base, "master" if tag.startswith("base") else tag)
        job = {"workload": name, "dtype": dt, "tag": f"{tag}_{name}_{dt}", "tree": str(tree), "lab": str(lab), "work": str(work),
               "repeats": repeats, "warmup": warmup, "seeds": seeds}
        jp, rp = work / f"{job['tag']}.job.json", work / f"{job['tag']}.result.json"; jdump(jp, job)
        if rp.exists(): rp.unlink()
        cmd = [str(tg_py), str(lab / "metal_v2_runner.py"), "--remote", "e2e-helper", "--job", str(jp), "--result", str(rp)]
        t0 = time.time()
        try: p = subprocess.run(cmd, env=_tg_env(tree, extra={"CACHELEVEL": "0", "IGNORE_BEAM_CACHE": "1", "BEAM": "0"}), capture_output=True, text=True, timeout=timeout_s); prc, err = p.returncode, p.stderr[-1500:]
        except subprocess.TimeoutExpired: prc, err = None, "timeout"
        r = json.loads(rp.read_text()) if rp.exists() else {"error": f"no result rc={prc}: {err[-600:]}"}
        r["proc"] = {"returncode": prc, "wall_s": round(time.time() - t0, 1), "stderr_tail": err[-600:]}
        pair[tag] = r
        print(f"{key} {tag}: step_ms={r.get('step_ms_median')} cv={r.get('step_cv_pct')} compile_s={r.get('compile_s')} err={r.get('error', '')[:120]}", flush=True)
      ba, bb = pair["base_a"], pair["base_b"]
      have = lambda x: bool(x.get("output_files"))
      det = EB.compare_outputs(ba["output_files"], bb["output_files"]) if have(ba) and have(bb) else {"allclose": False}
      base_bitexact = None
      if have(ba) and have(bb):
        base_bitexact = all(Path(f1["path"]).read_bytes() == Path(f2["path"]).read_bytes() for s in ba["output_files"] for f1, f2 in zip(ba["output_files"][s], bb["output_files"][s]))
      bt = (ba.get("step_times_ms") or []) + (bb.get("step_times_ms") or []); bst = stats(bt) if bt else {}
      drift = 100 * (bb["step_ms_median"] / ba["step_ms_median"] - 1) if ba.get("step_ms_median") and bb.get("step_ms_median") else None
      for p in patches:
        pr = pair[p]
        num = EB.compare_outputs(ba["output_files"], pr["output_files"]) if have(ba) and have(pr) else {"allclose": False, "dtype_match": False}
        patch_bitexact_vs_base = all(Path(f1["path"]).read_bytes() == Path(f2["path"]).read_bytes() for s in ba["output_files"] for f1, f2 in zip(ba["output_files"][s], pr["output_files"][s])) if have(ba) and have(pr) else None
        row = {"workload": name, "dtype": dt, "patch": p, "family": EB.WORKLOADS[name]["family"], "ood": EB.WORKLOADS[name]["ood"],
               "step_ms_base": bst.get("median"), "step_iqr_base": bst.get("iqr"), "step_ms_base_a": ba.get("step_ms_median"), "step_ms_base_b": bb.get("step_ms_median"),
               "base_ab_drift_pct": drift, "step_ms_patch": pr.get("step_ms_median"), "step_iqr_patch": pr.get("step_ms_iqr"),
               "step_cv_pct_patch": pr.get("step_cv_pct"), "compile_s_base": ba.get("compile_s"), "compile_s_patch": pr.get("compile_s"),
               "kernels_base": ba.get("cold_kernels"), "kernels_patch": pr.get("cold_kernels"), "jit_kernels_base": ba.get("jit_kernels"), "jit_kernels_patch": pr.get("jit_kernels"),
               "max_output_err": num.get("max_output_err"), "max_rel_err": num.get("max_rel_err"), "allclose": num.get("allclose"),
               "dtype_match": bool(num.get("dtype_match")) and ba.get("out_dtypes") == pr.get("out_dtypes"), "out_dtypes": pr.get("out_dtypes"),
               "patch_bitexact_vs_base": patch_bitexact_vs_base, "jit_bitexact": bool(ba.get("jit_replay_bitexact_vs_eager") and pr.get("jit_replay_bitexact_vs_eager")),
               "base_deterministic_bitexact": base_bitexact, "errors": [x for x in (ba.get("error"), pr.get("error"), bb.get("error")) if x]}
        if row["step_ms_base"] and row["step_ms_patch"]:
          row["speedup_x"] = row["step_ms_base"] / row["step_ms_patch"]
          row["speedup_x_vs_base_a"] = row["step_ms_base_a"] / row["step_ms_patch"]
          lo_b, hi_b = min(ba["step_ms_q1"], bb["step_ms_q1"]), max(ba["step_ms_q3"], bb["step_ms_q3"])
          row["significance"] = ("faster" if pr["step_ms_q3"] < lo_b else "slower" if pr["step_ms_q1"] > hi_b else "within_noise")
        if row["compile_s_base"] and row["compile_s_patch"]: row["compile_overhead_pct"] = 100 * (row["compile_s_patch"] / row["compile_s_base"] - 1)
        row["valid"] = not row["errors"] and bool(row["allclose"]) and row["dtype_match"] and row["jit_bitexact"]
        row["_complete"] = True
        rows = [x for x in rows if not (x["workload"] == name and x["dtype"] == dt and x["patch"] == p)] + [row]
      raw[key] = {t: {k: v for k, v in r.items() if k not in ("output_files", "traceback")} | ({"traceback": r["traceback"]} if r.get("traceback") else {}) for t, r in pair.items()}
      raw[key]["base_determinism"] = det
      for f in work.glob(f"*_{name}_{dt}_s*_o*.bin"): f.unlink()
      jdump(out, _e2e_doc(rows, raw, patches, dtypes_, workloads, repeats, warmup, seeds))
  doc = _e2e_doc(rows, raw, patches, dtypes_, workloads, repeats, warmup, seeds); jdump(out, doc); return doc

def _gm(xs):
  xs = [x for x in xs if isinstance(x, (int, float)) and x > 0]
  return math.exp(sum(math.log(x) for x in xs) / len(xs)) if xs else None

def _e2e_doc(rows, raw, patches, dtypes_, workloads, repeats, warmup, seeds) -> dict:
  per = {}
  for p in patches:
    rs = [r for r in rows if r["patch"] == p]; v = [r for r in rs if r["valid"] and r.get("speedup_x")]
    per[p] = {"rows": len(rs), "valid": len(v), "geomean_speedup_valid": _gm([r["speedup_x"] for r in v]),
              "total_step_speedup_valid": (sum(r["step_ms_base"] for r in v) / sum(r["step_ms_patch"] for r in v)) if v else None,
              "faster": [f"{r['workload']}:{r['dtype']}" for r in v if r.get("significance") == "faster"],
              "slower": [f"{r['workload']}:{r['dtype']}" for r in v if r.get("significance") == "slower"],
              "bitexact_vs_base": sum(bool(r.get("patch_bitexact_vs_base")) for r in rs), "allclose_fail": sum(not r.get("allclose") for r in rs),
              "jit_bitexact_fail": sum(not r.get("jit_bitexact") for r in rs)}
  return {"step": "2b_metal_tier2_whole_block_tinyjit_e2e", "created_at": now(), "device": "METAL", "tinygrad_sha": TG_SHA, "patches": list(patches),
          "dtypes": list(dtypes_), "workloads": list(workloads), "order_per_item": ["base_a(master)", *patches, "base_b(master)"],
          "hygiene": {"repeats": repeats, "warmup": warmup, "seeds": seeds, "l2_scrub_bytes": L2_SCRUB_BYTES, "jit": "TinyJit",
                      "sync": "Device.synchronize() before scrub, after scrub, and after every timed step", "env": {"CACHELEVEL": "0", "IGNORE_BEAM_CACHE": "1", "BEAM": "0"},
                      "base_reference": "median of pooled base_a+base_b step times (ABA bracket)", "significance": "faster/slower only if patch IQR does not overlap the pooled base IQR range",
                      "tolerances": "e2e_bench.E2E_TOL (f16 atol 5e-2 rtol 2e-2, f32 1e-3/1e-3)", "clock_telemetry": "unavailable on macOS without root (pmset therm logged)"},
          "per_patch": per, "rows": rows, "raw": raw}

def _junit(xml_path: Path) -> dict:
  import xml.etree.ElementTree as ET
  if not xml_path.exists(): return {"junit": None}
  r = ET.parse(xml_path).getroot(); suites = [r] if r.tag == "testsuite" else list(r.iter("testsuite"))
  tot = {k: sum(int(s.get(k, 0)) for s in suites) for k in ("tests", "failures", "errors", "skipped")}
  bad = []
  for tc in r.iter("testcase"):
    for kind in ("failure", "error"):
      e = tc.find(kind)
      if e is not None: bad.append({"id": f"{tc.get('classname')}::{tc.get('name')}", "kind": kind, "msg": (e.get("message") or "")[:300]})
  tot["passed"] = tot["tests"] - tot["failures"] - tot["errors"] - tot["skipped"]; tot["failed_ids"] = bad
  return tot

def remote_tests(out: Path, trees: list[str], timeout_s: int, workers: int) -> dict:
  base, _, test_py, _ = _rpaths(); res = {}
  logs = out.parent / "test_logs"; logs.mkdir(parents=True, exist_ok=True)
  for label in trees:
    tree = _tree(base, label); res[label] = []
    for suite, path, dev in UPSTREAM_TESTS:
      xml, logf = logs / f"junit_{label}_{suite}.xml", logs / f"{label}_{suite}.log"
      if xml.exists(): xml.unlink()
      extra = {"SPEC": "2"} if dev == "NULL" else {}
      xd = ["-n", str(workers)] if suite in ("runtime_ops", "runtime_tensor_cores", "runtime_linearizer") else []
      cmd = [str(test_py), "-m", "pytest", path, "-q", "-rfE", "-p", "no:cacheprovider", *xd, f"--junitxml={xml}"]
      t0 = time.time()
      with open(logf, "w") as lf:
        try: rc = subprocess.run(cmd, cwd=str(tree), env=_tg_env(tree, dev, extra), stdout=lf, stderr=subprocess.STDOUT, timeout=timeout_s).returncode
        except subprocess.TimeoutExpired: rc = None
      r = {"suite": suite, "path": path, "dev": dev, "returncode": rc, "timed_out": rc is None, "wall_s": round(time.time() - t0, 1), "xdist_workers": workers if xd else 0, **_junit(xml)}
      res[label].append(r)
      print(f"{label}:{suite} DEV={dev} passed={r.get('passed')} failed={r.get('failures')} errors={r.get('errors')} skipped={r.get('skipped')} rc={rc} {r['wall_s']}s", flush=True)
      jdump(out, {"step": "2c_upstream_tests_metal", "partial": True, "results": res})
  cmp = {}
  if "master" in res and "combined-v2-coalesced" in res:
    for c, m in zip(res["combined-v2-coalesced"], res["master"]):
      fc = {x["id"] for x in c.get("failed_ids", [])}; fm = {x["id"] for x in m.get("failed_ids", [])}
      cmp[c["suite"]] = {"new_failures_vs_master": sorted(fc - fm), "fixed_vs_master": sorted(fm - fc), "preexisting_failures": sorted(fc & fm),
                         "passed_combined": c.get("passed"), "passed_master": m.get("passed")}
  doc = {"step": "2c_upstream_tests_metal", "created_at": now(), "tinygrad_sha": TG_SHA, "trees": trees, "results": res, "regressions_vs_master": cmp,
         "no_new_failures": all(not v["new_failures_vs_master"] for v in cmp.values()) if cmp else None,
         "note": "test/null suites run with DEV=NULL SPEC=2 (upstream CI convention); runtime suites with DEV=METAL; test_ops uses torch CPU as oracle"}
  jdump(out, doc); return doc

# ====================================================================================================== LOCAL orchestrator
class Remote:
  def __init__(self, host: str, log_dir: Path, dry: bool = False):
    self.host, self.log_dir, self.dry = host, log_dir, dry; self.cmds: list[dict] = []
    self.home = None if dry else self.ssh("echo $HOME", timeout=30).strip()
    self.base = os.environ.get("TINY_RSI_METAL_BASE") or f"{self.home or '$HOME'}/{REMOTE_DIRNAME}"   # dry/plan-only: remote $HOME placeholder
  def preamble(self) -> str:
    b = self.base
    return (f"set -euo pipefail; export B={b}; export TRM_BASE={b}; export PATH=/opt/homebrew/bin:/usr/bin:/bin:/usr/sbin:/sbin; "
            f"export UV_CACHE_DIR=$B/.uv-cache UV_PYTHON_INSTALL_DIR=$B/.uv-python UV_PYTHON_PREFERENCE=only-managed UV_NO_PROGRESS=1 "
            f"XDG_CACHE_HOME=$B/.cache TMPDIR=$B/tmp PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 HYPOTHESIS_STORAGE_DIRECTORY=$B/tmp/hypothesis; "
            f"mkdir -p $B/tmp $B/.cache $B/logs $B/out; cd $B; ")
  def ssh(self, cmd: str, timeout: float = 600, check: bool = True) -> str:
    rec = {"t": now(), "kind": "ssh", "cmd": cmd[:2000]}; self.cmds.append(rec)
    if self.dry: return ""
    p = subprocess.run(["ssh", "-o", "BatchMode=yes", "-o", "ServerAliveInterval=30", self.host, cmd], capture_output=True, text=True, timeout=timeout)
    rec["rc"] = p.returncode
    if check and p.returncode != 0: raise RuntimeError(f"ssh rc={p.returncode}: {cmd[:300]}\n{p.stdout[-1500:]}\n{p.stderr[-1500:]}")
    return p.stdout
  def scp_to(self, files: list[Path], rdir: str):
    self.cmds.append({"t": now(), "kind": "scp_to", "files": [str(f) for f in files], "dest": rdir})
    if not self.dry: subprocess.run(["scp", "-q", "-o", "BatchMode=yes", *map(str, files), f"{self.host}:{rdir}/"], check=True, timeout=300)
  def scp_from(self, rpath: str, local: Path):
    self.cmds.append({"t": now(), "kind": "scp_from", "src": rpath, "dest": str(local)})
    if not self.dry: local.mkdir(parents=True, exist_ok=True); subprocess.run(["scp", "-q", "-r", "-o", "BatchMode=yes", f"{self.host}:{rpath}", str(local)], check=True, timeout=600)
  def run_step(self, name: str, body: str, timeout_s: float, poll_s: float = 20) -> int:
    """Detached (nohup) `caffeinate -dimsu bash script` on the Mac; poll for the rc file; mirror the log locally."""
    script = f"#!/bin/bash\n{self.preamble()}\n{body}\n"
    self.cmds.append({"t": now(), "kind": "step", "name": name, "script": script})
    if self.dry: return 0
    lp = self.log_dir / f"{name}.log"; lp.parent.mkdir(parents=True, exist_ok=True)
    sp, rl, rcf = f"{self.base}/logs/{name}.sh", f"{self.base}/logs/{name}.log", f"{self.base}/logs/{name}.rc"
    p = subprocess.run(["ssh", "-o", "BatchMode=yes", self.host, f"mkdir -p {self.base}/logs && rm -f {rcf} && cat > {sp} && chmod +x {sp}"], input=script, text=True, timeout=60)
    if p.returncode: raise RuntimeError(f"could not write remote script {sp}")
    self.ssh(f"cd {self.base} && nohup caffeinate -dimsu /bin/bash -c '{sp} > {rl} 2>&1; echo $? > {rcf}' > /dev/null 2>&1 &", timeout=60)
    t0, last = time.time(), 0
    while True:
      time.sleep(poll_s)
      try: rc_txt = self.ssh(f"cat {rcf} 2>/dev/null || true", timeout=60, check=False).strip()
      except Exception: rc_txt = ""
      try:
        txt = subprocess.run(["ssh", "-o", "BatchMode=yes", self.host, f"cat {rl} 2>/dev/null"], capture_output=True, text=True, timeout=120).stdout
        lp.write_text(txt)
        new = txt.splitlines()[last:]; last += len(new)
        for l in new[-15:]: print(f"  [{name}] {l[:300]}", flush=True)
      except Exception as e: print(f"  [{name}] log poll failed: {e}", flush=True)
      if rc_txt: return int(rc_txt)
      if time.time() - t0 > timeout_s:
        self.ssh(f"pkill -f {sp} || true", check=False); return -9

def step_bodies(a, base: str) -> dict:
  q = shlex.quote
  wt = "\n".join(f"""if [ -d $B/worktrees/{p} ]; then git -C $B/tinygrad worktree remove --force $B/worktrees/{p}; fi
git -C $B/tinygrad worktree add -q --detach $B/worktrees/{p} {TG_SHA}
want=$(python3 -c "import json;print(json.load(open('$B/lab/patches_manifest.json'))['patches']['{p}']['patch_sha256'])")
got=$(shasum -a 256 $B/lab/{p}.patch | cut -d' ' -f1); [ "$want" = "$got" ] || {{ echo "sha256 mismatch {p}"; exit 3; }}
git -C $B/worktrees/{p} apply --index $B/lab/{p}.patch && echo "applied {p}: $(git -C $B/worktrees/{p} diff --cached --shortstat)" """ for p in PATCHES)
  tgpy, tspy, runner = "$B/venv-tg/bin/python", "$B/venv-test/bin/python", "$B/lab/metal_v2_runner.py"
  tg_env = "env PYTHONPATH=$B/tinygrad DEV=METAL"
  dts = " ".join(a.dtypes) if a.dtypes else "$(" + f"{tspy} -c \"import json;print(' '.join(json.load(open('$B/out/metal_device.json'))['e2e_dtypes_chosen']))\"" + ")"
  return {
    "provision": f"""
echo "== host"; sw_vers; uname -a; sysctl -n machdep.cpu.brand_string hw.memsize hw.ncpu
[ -d $B/tinygrad/.git ] || git clone -q --filter=blob:none {TG_REPO} $B/tinygrad
git -C $B/tinygrad cat-file -e {TG_SHA}^{{commit}} 2>/dev/null || git -C $B/tinygrad fetch -q origin
git -C $B/tinygrad checkout -q --detach {TG_SHA}; test "$(git -C $B/tinygrad rev-parse HEAD)" = "{TG_SHA}"; echo "tinygrad HEAD $(git -C $B/tinygrad rev-parse HEAD)"
mkdir -p $B/worktrees
{wt}
[ -x {tgpy} ] || uv venv -q --python 3.12 $B/venv-tg
[ -x {tspy} ] || uv venv -q --python 3.12 $B/venv-test
uv pip install -q --python {tspy} {' '.join(q(x) for x in TEST_DEPS)}
echo "venv-tg freeze (must be empty):"; uv pip freeze --python {tgpy}; test -z "$(uv pip freeze --python {tgpy})"
{tgpy} -c "import sys;print('venv-tg', sys.version)"; {tspy} -c "import sys,numpy,torch,pytest;print('venv-test', sys.version.split()[0], numpy.__version__, torch.__version__, pytest.__version__)"
{tspy} -I -c "import tinygrad" 2>/dev/null && {{ echo "tinygrad must not be installed in venv-test"; exit 4; }} || true
echo PROVISION_OK""",
    "specs": f"""
pmset -g therm || true; pmset -g batt || true
{tg_env} {tgpy} {runner} --remote specs --out $B/out/metal_device.json""",
    "gate0": "\n".join([f"{tg_env} BEAM=0 {tgpy} {runner} --remote gate0-run --run-idx {i} --gate0-repeats {a.gate0_repeats} --warmup 3 --out $B/out/gate0/gate0_run{i}.json && sleep {a.gate0_gap_s}"
                        for i in range(a.gate0_runs)] + [f"{tspy} {runner} --remote gate0-agg --out $B/out/metal_gate0_cv.json " + " ".join(f"$B/out/gate0/gate0_run{i}.json" for i in range(a.gate0_runs))]),
    "e2e": f"{tspy} {runner} --remote e2e --out $B/out/{a.e2e_out} --dtypes {dts} --workloads {' '.join(a.workloads)} --patches {' '.join(PATCHES)} --repeats {a.repeats} --warmup {a.warmup}",
    "tests": f"{tspy} {runner} --remote tests --out $B/out/metal_upstream_tests.json --trees combined-v2-coalesced{'' if a.no_master_tests else ' master'} --test-timeout-s {a.test_timeout_s} --test-workers {a.test_workers}",
  }

def build_parser():
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument("--remote", choices=["specs", "gate0-run", "gate0-agg", "e2e-helper", "e2e", "tests"])
  ap.add_argument("--out"); ap.add_argument("--job"); ap.add_argument("--result"); ap.add_argument("inputs", nargs="*")
  ap.add_argument("--run-idx", type=int, default=0); ap.add_argument("--trees", nargs="+", default=["combined-v2-coalesced", "master"])
  ap.add_argument("--host", default=HOST); ap.add_argument("--steps", nargs="+", default=list(STEPS), choices=list(STEPS))
  ap.add_argument("--plan-only", action="store_true", help="print the resolved plan (remote scripts included) and exit: no ssh, no GPU")
  ap.add_argument("--gate0-runs", type=int, default=5); ap.add_argument("--gate0-repeats", type=int, default=25); ap.add_argument("--gate0-gap-s", type=int, default=10)
  ap.add_argument("--dtypes", nargs="*", default=None, help="E2E dtypes (default: chosen by the specs step: fp16+fp32 unless bf16 is native)")
  ap.add_argument("--workloads", nargs="+", default=list(WORKLOADS)); ap.add_argument("--patches", nargs="+", default=list(PATCHES))
  ap.add_argument("--repeats", type=int, default=15); ap.add_argument("--warmup", type=int, default=3); ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
  ap.add_argument("--helper-timeout-s", type=int, default=3600); ap.add_argument("--e2e-out", default="metal_e2e.json", help="E2E output file name (remote out/)")
  ap.add_argument("--no-master-tests", action="store_true"); ap.add_argument("--test-timeout-s", type=int, default=3600); ap.add_argument("--test-workers", type=int, default=6)
  ap.add_argument("--local-out", default=str(LOCAL_OUT))
  return ap

def main(argv=None) -> int:
  a = build_parser().parse_args(argv)
  if a.remote == "specs": remote_specs(Path(a.out)); return 0
  if a.remote == "gate0-run": remote_gate0_run(Path(a.out), a.run_idx, a.gate0_repeats, a.warmup); return 0
  if a.remote == "gate0-agg":
    sp = Path(a.out).parent / "metal_device.json"; specs = json.loads(sp.read_text()) if sp.exists() else None
    r = gate0_aggregate([Path(x) for x in a.inputs], Path(a.out), specs); print(json.dumps(r["summary"], indent=1)); return 0
  if a.remote == "e2e-helper": return remote_e2e_helper(Path(a.job), Path(a.result))
  if a.remote == "e2e":
    d = remote_e2e(Path(a.out), a.dtypes or ["fp16", "fp32"], a.workloads, a.patches, a.repeats, a.warmup, a.seeds, a.helper_timeout_s)
    print(json.dumps(d["per_patch"], indent=1)); return 0
  if a.remote == "tests":
    d = remote_tests(Path(a.out), a.trees, a.test_timeout_s, a.test_workers); return 0 if d.get("no_new_failures") is not False else 1
  # ---------------- local orchestrator
  if os.environ.get("CUDA_VISIBLE_DEVICES") != "": os.environ["CUDA_VISIBLE_DEVICES"] = ""   # this worker never touches the local GPU
  local_out = Path(a.local_out)
  rem = Remote(a.host, local_out / "logs", dry=a.plan_only)
  bodies = step_bodies(a, rem.base)
  if a.plan_only:
    print(json.dumps({"plan_only": True, "host": a.host, "remote_base": rem.base, "tinygrad_sha": TG_SHA, "steps": a.steps, "patches": list(PATCHES),
                      "workloads": a.workloads, "dtypes": a.dtypes or "auto (fp16+fp32 unless bf16 native; logged in metal_device.json)",
                      "gate0": {"ops": [o[0] for o in GATE0_OPS], "runs": a.gate0_runs, "repeats": a.gate0_repeats, "l2_scrub_bytes": L2_SCRUB_BYTES},
                      "upstream_tests": [{"suite": s, "path": p, "dev": d} for s, p, d in UPSTREAM_TESTS],
                      "scp_files": [str(p) for p in LAB_FILES.values()] + [str(PATCH_DIR / f"{p}.patch") for p in PATCHES] + [str(PATCH_DIR / "patches_manifest.json")],
                      "wrap": "nohup caffeinate -dimsu /bin/bash <script>", "remote_scripts": {s: bodies[s] for s in a.steps if s in bodies},
                      "local_out": str(local_out)}, indent=1))
    return 0
  man_p = local_out / f"metal_runner_log_{'_'.join(a.steps)}.json"
  man = {"started_at": now(), "host": a.host, "remote_base": rem.base, "steps": {}, "argv": sys.argv}
  rc_all = 0
  try:
    for s in a.steps:
      t0 = time.time(); print(f"== step {s}", flush=True)
      if s == "provision":
        rem.ssh(f"mkdir -p {rem.base}/lab {rem.base}/logs {rem.base}/out", timeout=60)
        rem.scp_to(list(LAB_FILES.values()) + [PATCH_DIR / f"{p}.patch" for p in PATCHES] + [PATCH_DIR / "patches_manifest.json"], f"{rem.base}/lab")
      if s in ("e2e", "tests") and "provision" not in a.steps: rem.scp_to([LAB_FILES["metal_v2_runner.py"]], f"{rem.base}/lab")   # keep the remote runner in sync
      if s == "fetch":
        rem.scp_from(f"{rem.base}/out/.", local_out); rem.scp_from(f"{rem.base}/logs/.", local_out / "logs"); rc = 0
      else:
        rc = rem.run_step(s, bodies[s], timeout_s={"provision": 3600, "specs": 600, "gate0": 7200, "e2e": 6 * 3600, "tests": 4 * 3600}[s])
      man["steps"][s] = {"rc": rc, "wall_s": round(time.time() - t0, 1)}; jdump(man_p, man | {"commands": rem.cmds})
      print(f"== step {s} rc={rc} ({time.time() - t0:.0f}s)", flush=True)
      if rc != 0:
        rc_all = rc
        if s in ("provision", "specs"): break
  finally:
    try:
      if "fetch" in a.steps and man["steps"].get("fetch") is None: rem.scp_from(f"{rem.base}/out/.", local_out); rem.scp_from(f"{rem.base}/logs/.", local_out / "logs")
    except Exception as e: print(f"fetch failed: {e}")
    man["finished_at"] = now(); jdump(man_p, man | {"commands": rem.cmds})
  return 0 if rc_all == 0 else 1

if __name__ == "__main__":
  sys.exit(main())
