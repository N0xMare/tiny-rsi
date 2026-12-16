#!/usr/bin/env python3
"""Worker 1C — independent Wave-1 Day-1 stack verifier.

Run (from repo root):
  nix develop . --command src/.venv/bin/python src/eval/verify_wave1.py

Orchestrator runs in src/.venv (numpy only, never torch in-process); every GPU workload runs as a
clean subprocess (tinygrad in tinygrad-target/.venv, torch in src/.venv). The orchestrator holds the
exclusive gpu_guard lock across all GPU gates; GPU subprocesses run GpuGuard with GPU_GUARD_HELD=1 so
they do preflight / mark() / postflight drift checks themselves.
Writes src/runs/wave1/wave1_verify_manifest.json.
"""
from __future__ import annotations

import csv, io, json, os, platform, shutil, subprocess, sys, tempfile, time, tomllib, traceback
from pathlib import Path

import numpy as np

ROOT = Path(os.environ.get("TINY_RSI_ROOT", str(Path(__file__).resolve().parents[2])))
LAB = ROOT / "src"
TG = ROOT / "tinygrad-target"
TG_PY = TG / ".venv/bin/python"
LAB_PY = LAB / ".venv/bin/python"
GUARD = LAB / "scripts/gpu_guard.py"
MANIFEST = LAB / "runs/wave1/wave1_verify_manifest.json"
N, REPEATS, FLUSH_MIB = 512, 7, 96
ATOL, RTOL = 1e-5, 1e-4               # softmax outputs in [0,1]; fp32 accumulate expected
ML_PKGS = {"torch", "numpy", "pylance", "lance", "lightgbm", "scikit-learn", "scipy", "pyarrow", "duckdb",
           "lejepa", "jax", "tensorflow", "pandas", "triton"}
NCU_METRICS = ["sm__warps_active.avg.pct_of_peak_sustained_active", "lts__t_sector_hit_rate.pct",
               "dram__throughput.avg.pct_of_peak_sustained_elapsed", "sm__throughput.avg.pct_of_peak_sustained_elapsed",
               "gpu__time_duration.sum"]
# Documented diagnostic override (NOT applied in the as-specified runs): the flake dev shell exports CC=gcc
# (stdenv) and cc-wrapper hardening (stackprotector) => tinygrad's clang host glue references __stack_chk_guard.
HOSTGLUE_OVERRIDE = {"CC": "clang", "NIX_HARDENING_ENABLE": ""}

sys.path.insert(0, str(LAB))
from scripts.gpu_guard import GpuGuard, GpuGuardError  # noqa: E402  (stdlib-only module)

TMP = Path(tempfile.mkdtemp(prefix="wave1_verify_"))
M: dict = {"worker": "1C", "role": "independent verifier & eval gatekeeper", "script": str(Path(__file__).resolve()),
           "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "host": platform.node(),
           "nix_shell": {k: os.environ.get(k) for k in ("IN_NIX_SHELL", "CUDA_PATH", "LIBC_PATH", "CC", "NIX_HARDENING_ENABLE")},
           "commands": [], "gates": {}, "failures": [], "created_files": [str(MANIFEST)], "temp_files": []}


def run(cmd, env_extra=None, timeout=600, cwd=None, drop=()):
    env = {k: v for k, v in os.environ.items() if k not in drop}
    env.update(env_extra or {})
    t = time.perf_counter()
    try:
        r = subprocess.run([str(c) for c in cmd], capture_output=True, text=True, timeout=timeout, env=env, cwd=cwd)
        rc, out, err = r.returncode, r.stdout, r.stderr
    except subprocess.TimeoutExpired as e:
        rc, out, err = -999, e.stdout or "", f"TIMEOUT after {timeout}s"
    M["commands"].append({"cmd": " ".join(map(str, cmd)), "env_extra": env_extra or {}, "env_dropped": list(drop),
                          "rc": rc, "wall_s": round(time.perf_counter() - t, 3)})
    return rc, out if isinstance(out, str) else out.decode(), err if isinstance(err, str) else err.decode()


def last_json(text):
    for line in reversed(text.strip().splitlines()):
        if line.startswith("{"):
            try: return json.loads(line)
            except json.JSONDecodeError: pass
    return None


def tail(s, n=12): return "\n".join(s.strip().splitlines()[-n:])


def fail(gate, msg): M["failures"].append({"gate": gate, "error": msg})


# ------------------------------------------------------------------------------------------------ gate 1
def gate1():
    g = {"checks": {}}
    pin = tomllib.loads((LAB / "configs/target_pin.toml").read_text())["target"]["pinned_sha"]
    _, head, _ = run(["git", "-C", TG, "rev-parse", "HEAD"])
    _, porc, _ = run(["git", "-C", TG, "status", "--porcelain"])
    g.update(pinned_sha=pin, head=head.strip(), porcelain=porc)
    g["checks"]["head_matches_pin"] = head.strip() == pin == "d9597fdd7bdf485cd24957164503076a3d83be30"
    g["checks"]["worktree_clean"] = porc.strip() == ""
    lister = "import importlib.metadata as m,json,sys;print(json.dumps({'py':sys.version,'prefix':sys.prefix,'pkgs':sorted({d.metadata['Name'].lower():d.version for d in m.distributions()}.items())}))"
    for name, py in (("tinygrad_venv", TG_PY), ("src_venv", LAB_PY)):
        rc, out, err = run([py, "-c", lister], drop=("PYTHONPATH",))
        info = last_json(out) or {"error": tail(err)}
        g[name] = info
    tg_pkgs = dict(g["tinygrad_venv"].get("pkgs", []))
    lab_pkgs = dict(g["src_venv"].get("pkgs", []))
    g["checks"]["tinygrad_venv_only_tinygrad"] = set(tg_pkgs) == {"tinygrad"}
    g["checks"]["tinygrad_venv_no_ml_pkgs"] = not (set(tg_pkgs) & ML_PKGS)
    g["checks"]["tinygrad_venv_py312"] = g["tinygrad_venv"].get("py", "").startswith("3.12")
    cfg = (TG / ".venv/pyvenv.cfg").read_text()
    g["checks"]["tinygrad_venv_no_system_site"] = "include-system-site-packages = false" in cfg
    rc, _, err = run([TG_PY, "-c", "import torch"], drop=("PYTHONPATH",))
    g["checks"]["tinygrad_venv_cannot_import_torch"] = rc != 0 and "ModuleNotFoundError" in err
    g["checks"]["src_venv_no_tinygrad_dist"] = "tinygrad" not in lab_pkgs
    rc, _, err = run([LAB_PY, "-c", "import tinygrad"], drop=("PYTHONPATH",), cwd="/tmp")
    g["checks"]["src_venv_cannot_import_tinygrad"] = rc != 0 and "ModuleNotFoundError" in err
    pths = [p for p in (LAB / ".venv/lib/python3.12/site-packages").glob("*.pth") if "tinygrad" in p.read_text()]
    g["checks"]["src_venv_no_tinygrad_pth"] = not pths
    g["checks"]["src_venv_py312"] = g["src_venv"].get("py", "").startswith("3.12")
    g["versions"] = {"tinygrad": tg_pkgs.get("tinygrad"), **{k: lab_pkgs.get(k) for k in
                     ("torch", "lejepa", "pylance", "pyarrow", "duckdb", "lightgbm", "numpy", "scikit-learn", "scipy")}}
    g["passed"] = all(g["checks"].values())
    for k, v in g["checks"].items():
        if not v: fail("1_isolation_pin", f"check {k} failed")
    return g


# ------------------------------------------------------------------------------------------------ gate 2
TG_BENCH = r'''
import os, sys, json, time, statistics, importlib.util, traceback
res = {"ok": False}
try:
  spec = importlib.util.spec_from_file_location("gpu_guard", os.environ["GPU_GUARD_PATH"])
  gg = importlib.util.module_from_spec(spec); sys.modules["gpu_guard"] = gg; spec.loader.exec_module(gg)
  inp, outp, N, REP, FLUSH_MIB = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
  assert "torch" not in sys.modules
  with gg.GpuGuard() as guard:
    from tinygrad import Tensor, Device, TinyJit, dtypes
    from tinygrad.helpers import IGNORE_BEAM_CACHE, BEAM, DEV
    dev = Device["CUDA"]
    raw = open(inp, "rb").read()
    A = Tensor(raw[:N*N*4], device="CUDA").bitcast(dtypes.float32).reshape(N, N).realize()
    B = Tensor(raw[N*N*4:], device="CUDA").bitcast(dtypes.float32).reshape(N, N).realize()
    flush = Tensor.zeros(FLUSH_MIB*1024*1024//4, dtype=dtypes.float32, device="CUDA").contiguous().realize()
    dev.synchronize()
    def f(a, b): return (a @ b).softmax(-1)
    t0 = time.perf_counter(); out = f(A, B).realize(); dev.synchronize(); cold = time.perf_counter() - t0
    host = bytes(out.data()); open(outp, "wb").write(host)
    def do_flush(): flush.assign(flush + 1.0).realize(); dev.synchronize()
    def timed(fn, reps):
      ts = []
      for _ in range(reps):
        do_flush()
        t = time.perf_counter(); r = fn(); r.realize(); dev.synchronize(); ts.append(time.perf_counter() - t)
      return ts
    jf = TinyJit(lambda a, b: f(a, b).realize())
    for _ in range(3): jf(A, B); f(A, B).realize()            # warmup (JIT captures on 2nd call)
    dev.synchronize()
    guard.mark()
    eager = timed(lambda: f(A, B), REP)
    jit = timed(lambda: jf(A, B), REP)
    guard.mark()
    out2 = bytes(f(A, B).realize().data()); dev.synchronize()
  def stats(ts):
    q = statistics.quantiles(ts, n=4, method="inclusive")
    return {"median_ms": statistics.median(ts)*1e3, "q1_ms": q[0]*1e3, "q3_ms": q[2]*1e3, "iqr_ms": (q[2]-q[0])*1e3,
            "all_ms": [t*1e3 for t in ts]}
  rep = guard.report
  res = {"ok": True, "renderer": type(dev.renderer).__name__, "compiler": type(dev.compiler).__name__,
         "arch": getattr(dev, "arch", None) or getattr(dev.renderer, "arch", None), "DEV": repr(DEV),
         "IGNORE_BEAM_CACHE": IGNORE_BEAM_CACHE.value, "BEAM": BEAM.value,
         "cold_compile_run_ms": cold*1e3, "env_CC": os.environ.get("CC"), "env_NIX_HARDENING_ENABLE": os.environ.get("NIX_HARDENING_ENABLE"), "warm_eager": stats(eager), "warm_jit": stats(jit),
         "repeat_bitwise_identical": host == out2, "torch_imported": "torch" in sys.modules,
         "guard": {"graphics_clock_drift_pct": rep.get("graphics_clock_drift_pct"),
                   "memory_clock_drift_pct": rep.get("memory_clock_drift_pct"), "max_temp_c": rep.get("max_temp_c"),
                   "drift_source": rep.get("drift_source"), "ok": rep.get("ok"), "problems": rep.get("problems"),
                   "mark_clocks_mhz": [m["gpu"]["clocks.current.graphics"] for m in rep.get("marks", [])]}}
except BaseException as e:
  res = {"ok": False, "error": f"{type(e).__name__}: {e}", "traceback_tail": traceback.format_exc().splitlines()[-6:]}
print(json.dumps(res, default=str))
'''


def tg_run(label, env_extra, inp, outp, use_override):
    cache = TMP / f"cachedb_{label}"; cache.mkdir()
    env = {"IGNORE_BEAM_CACHE": "1", "CACHEDB": str(cache / "cache.db"), "GPU_GUARD_HELD": "1",
           "GPU_GUARD_PATH": str(GUARD), **env_extra, **(HOSTGLUE_OVERRIDE if use_override else {})}
    best = None
    for attempt in range(3):                      # reject + rerun on clock drift > 3 %
        rc, out, err = run([TG_PY, TMP / "tg_bench.py", inp, outp, N, REPEATS, FLUSH_MIB], env, timeout=600, cwd=TG,
                           drop=("PYTHONPATH", "CUDA", "DEV", "PTX", "BEAM"))
        r = last_json(out) or {"ok": False, "error": f"no JSON (rc={rc})", "stderr_tail": tail(err)}
        r.update(rc=rc, env=env_extra, hostglue_override=HOSTGLUE_OVERRIDE if use_override else None, attempt=attempt)
        if not r["ok"] and "stderr_tail" not in r: r["stderr_tail"] = tail(err, 6)
        best = r
        if not r["ok"] and "drift" not in str(r.get("error", "")): break
        if r["ok"]: break
    return best


def gate2(have_lock):
    g = {"variants": {}, "numerics": {}, "settings": {"N": N, "repeats": REPEATS, "flush_mib": FLUSH_MIB,
         "IGNORE_BEAM_CACHE": 1, "fresh_CACHEDB_per_variant": True, "atol": ATOL, "rtol": RTOL,
         "timing": "wall-clock perf_counter between Device['CUDA'].synchronize() calls; 96 MiB flush+sync before each rep",
         "allow_test_size": "n/a (no BEAM search in this gate)"}}
    (TMP / "tg_bench.py").write_text(TG_BENCH)
    rng = np.random.default_rng(20261211)
    A = (rng.standard_normal((N, N)) / N ** 0.25).astype(np.float32)
    B = (rng.standard_normal((N, N)) / N ** 0.25).astype(np.float32)
    inp = TMP / "inputs.bin"; inp.write_bytes(A.tobytes() + B.tobytes())
    def sm(x): e = np.exp(x - x.max(-1, keepdims=True)); return e / e.sum(-1, keepdims=True)
    ref32 = sm(A @ B).astype(np.float32)
    ref64 = sm(A.astype(np.float64) @ B.astype(np.float64))
    g["reference"] = {"impl": f"numpy {np.__version__} fp32 (BLAS sgemm) in src/.venv", "seed": 20261211,
                      "ref32_vs_ref64_max_abs_err": float(np.abs(ref32 - ref64).max())}
    variants = [  # (label, env, override, role) -- plain nix develop env, no CC / NIX_HARDENING_ENABLE overrides
        ("DEV=CUDA", {"DEV": "CUDA"}, False, "nvrtc"),
        ("DEV=CUDA:PTX", {"DEV": "CUDA:PTX"}, False, "ptx"),
    ]
    outs = {}
    for label, env, ov, role in variants:
        outp = TMP / f"out_{label.replace(':', '_').replace('=', '_')}.bin"
        r = tg_run(label.replace(":", "_").replace("=", "_"), env, inp, outp, ov); r["role"] = role
        if r["ok"]:
            o = np.frombuffer(outp.read_bytes(), dtype=np.float32).reshape(N, N); outs[label] = o
            r["max_abs_err_vs_numpy_fp32"] = float(np.abs(o - ref32).max())
            r["max_abs_err_vs_fp64"] = float(np.abs(o - ref64).max())
            r["allclose_vs_numpy_fp32"] = bool(np.allclose(o, ref32, atol=ATOL, rtol=RTOL))
            r["finite"] = bool(np.isfinite(o).all()); r["row_sum_max_dev"] = float(np.abs(o.sum(-1) - 1).max())
        cdb = TMP / f"cachedb_{label.replace(':', '_').replace('=', '_')}" / "cache.db"
        r["private_cachedb_fresh"] = True   # directory created empty by tg_run immediately before this subprocess
        r["private_cachedb_bytes_after"] = cdb.stat().st_size if cdb.exists() else 0
        g["variants"][label] = r
    pairs = [("DEV=CUDA", "DEV=CUDA:PTX")]
    for a, b in pairs:
        if a in outs and b in outs:
            g["numerics"][f"{a}__vs__{b}"] = {"max_abs_err": float(np.abs(outs[a] - outs[b]).max()),
                                              "allclose": bool(np.allclose(outs[a], outs[b], atol=ATOL, rtol=RTOL))}
    def ok(label, renderer):
        r = g["variants"][label]
        return bool(r.get("ok") and r.get("renderer") == renderer and r.get("allclose_vs_numpy_fp32") and r.get("finite")
                    and r.get("guard", {}).get("ok") and not r.get("torch_imported"))
    g["nvrtc_ok"] = ok("DEV=CUDA", "CUDARenderer")
    g["ptx_ok"] = ok("DEV=CUDA:PTX", "PTXRenderer")
    g["both_compiled_fresh"] = all(g["variants"][k].get("private_cachedb_bytes_after", 0) > 0 for k in ("DEV=CUDA", "DEV=CUDA:PTX"))
    g["passed"] = bool(g["nvrtc_ok"] and g["ptx_ok"] and g["both_compiled_fresh"] and all(v["allclose"] for v in g["numerics"].values())
                       and len(g["numerics"]) == 1)
    for label, r in g["variants"].items():
        if not r.get("ok"): fail("2_tinygrad_bench", f"{label}: {r.get('error')} | {r.get('stderr_tail', '')[-400:]}")
    return g


# ------------------------------------------------------------------------------------------------ gate 3
NCU_PROG = r'''
import sys
from tinygrad import Tensor, Device, dtypes
N = 512
raw = open(sys.argv[1], "rb").read()
A = Tensor(raw[:N*N*4], device="CUDA").bitcast(dtypes.float32).reshape(N, N).realize()
B = Tensor(raw[N*N*4:], device="CUDA").bitcast(dtypes.float32).reshape(N, N).realize()
C = (A @ B).realize(); Device["CUDA"].synchronize(); _ = C.data()
print("NCU_TARGET_DONE", Device["CUDA"].renderer.__class__.__name__)
'''


def gate3(override):
    g = {"metrics_requested": NCU_METRICS, "hostglue_override": HOSTGLUE_OVERRIDE if override else None,
         "note": "offline (no timing loop), exclusive lock held, single 512x512 fp32 matmul under DEV=CUDA (NVRTC)"}
    (TMP / "ncu_prog.py").write_text(NCU_PROG)
    cache = TMP / "cachedb_ncu"; cache.mkdir(exist_ok=True)
    log = TMP / "ncu_log.csv"
    rc, out, err = run(["ncu", "--metrics", ",".join(NCU_METRICS), "--csv", "--page", "raw", "--log-file", log,
                        "--target-processes", "all", TG_PY, TMP / "ncu_prog.py", TMP / "inputs.bin"],
                       {"DEV": "CUDA", "IGNORE_BEAM_CACHE": "1", "CACHEDB": str(cache / "cache.db"),
                        **(HOSTGLUE_OVERRIDE if override else {})}, timeout=900, cwd=TG,
                       drop=("PYTHONPATH", "CUDA", "PTX", "BEAM"))
    _, ver, _ = run(["ncu", "--version"])
    g["ncu_version"] = tail(ver, 1); g["ncu_path"] = shutil.which("ncu"); g["exit_code"] = rc
    g["uid"] = os.getuid(); g["non_root"] = os.getuid() != 0
    text = (log.read_text() if log.exists() else "") + out + err
    g["ERR_NVGPUCTRPERM_count"] = text.count("ERR_NVGPUCTRPERM")
    g["target_stdout_tail"] = tail(out, 3)
    kernels = []
    if log.exists():
        rows = [l for l in log.read_text().splitlines() if l.startswith('"')]
        if rows:
            rdr = list(csv.DictReader(io.StringIO("\n".join(rows))))
            for row in rdr[1:] if rdr and rdr[0].get("ID", "").strip() == "" else rdr:   # skip units row
                k = {"id": row.get("ID"), "kernel": row.get("Kernel Name"), "grid": row.get("Grid Size"),
                     "block": row.get("Block Size"), "metrics": {}}
                for m in NCU_METRICS:
                    try: k["metrics"][m] = float(str(row.get(m, "")).replace(",", ""))
                    except ValueError: k["metrics"][m] = row.get(m)
                kernels.append(k)
            units = rdr[0] if rdr and rdr[0].get("ID", "").strip() == "" else {}
            g["metric_units"] = {m: units.get(m) for m in NCU_METRICS}
    g["kernels"] = kernels
    mm = [k for k in kernels if (k["kernel"] or "").startswith("r_")] or kernels
    target = mm[-1] if mm else None
    g["captured_matmul_kernel"] = target
    numeric = {m: v for m, v in (target or {}).get("metrics", {}).items() if isinstance(v, float)}
    g["numeric_counter_count"] = len(numeric)
    g["no_kernels_profiled_warning"] = "No kernels were profiled" in text
    g["protobuf_check_failure"] = [l for l in text.splitlines() if "descriptor" in l and ("Check failed" in l or "Invalid" in l)][:3]
    # control: ncu on a non-CUDA, non-tinygrad binary, to localize injection crashes to ncu itself vs. tinygrad
    ls = os.path.realpath(shutil.which("ls"))
    crc, cout, cerr = run(["ncu", "--metrics", "gpu__time_duration.sum", ls, "/"], timeout=120)
    g["control_ncu_on_ls"] = {"rc": crc, "protobuf_check_failure": "Check failed: GeneratedDatabase()" in cout + cerr,
                              "tail": tail(cout + cerr, 4)}
    g["protobuf_error_count"] = text.count("Check failed") + text.count("descriptor_database")
    g["target_ran_tinygrad"] = "NCU_TARGET_DONE CUDARenderer" in text
    g["passed"] = bool(rc == 0 and g["ERR_NVGPUCTRPERM_count"] == 0 and g["protobuf_error_count"] == 0 and len(numeric) >= 3
                       and g["non_root"] and g["target_ran_tinygrad"] and not g["no_kernels_profiled_warning"])
    if not g["passed"]:
        g["stderr_tail"] = tail(err + "\n" + (log.read_text() if log.exists() else ""), 15)
        fail("3_ncu", f"rc={rc} perm_errs={g['ERR_NVGPUCTRPERM_count']} numeric={len(numeric)}: {g.get('stderr_tail', '')[-600:]}")
    return g


# ------------------------------------------------------------------------------------------------ gate 4
ML_PROG = r'''
import json, os, sys, time, shutil, traceback, importlib.metadata as md
res = {}
def step(name, fn):
  try: res[name] = {"ok": True, **fn()}
  except BaseException as e: res[name] = {"ok": False, "error": f"{type(e).__name__}: {e}", "tb": traceback.format_exc().splitlines()[-5:]}
def t_torch():
  import torch
  d = {"torch": torch.__version__, "cuda_runtime": torch.version.cuda, "available": torch.cuda.is_available()}
  d["device"] = torch.cuda.get_device_name(0); d["capability"] = list(torch.cuda.get_device_capability(0))
  d["arch_list"] = torch.cuda.get_arch_list()
  g = torch.Generator(device="cuda").manual_seed(0)
  a = torch.randn(1024, 1024, device="cuda", dtype=torch.bfloat16, generator=g)
  b = torch.randn(1024, 1024, device="cuda", dtype=torch.bfloat16, generator=g)
  c = a @ b; torch.cuda.synchronize()
  ref = a.float() @ b.float(); torch.cuda.synchronize()
  d["out_dtype"] = str(c.dtype); d["finite"] = bool(torch.isfinite(c).all())
  d["max_rel_err_vs_fp32"] = float(((c.float() - ref).abs().max() / ref.abs().max()).item())
  assert d["available"] and tuple(d["capability"]) == (12, 0) and "sm_120" in d["arch_list"] and d["finite"]
  assert c.dtype == torch.bfloat16 and d["max_rel_err_vs_fp32"] < 2e-2
  return d
def t_lejepa():
  import torch, lejepa
  torch.manual_seed(0)
  try:
    uni = lejepa.univariate.EppsPulley(num_points=17); kw = "num_points"; spec_err = None
  except TypeError as e:   # task spec says num_points; installed lejepa 0.0.1 names it n_points
    spec_err = f"{type(e).__name__}: {e}"; uni = lejepa.univariate.EppsPulley(n_points=17); kw = "n_points"
  loss_fn = lejepa.multivariate.SlicingUnivariateTest(univariate_test=uni, num_slices=1024).cuda()
  x = torch.randn(256, 256, device="cuda", requires_grad=True)
  loss = loss_fn(x); loss.backward(); torch.cuda.synchronize()
  gr = x.grad
  d = {"lejepa": md.version("lejepa"), "eppspulley_kwarg_used": kw, "spec_kwarg_num_points_error": spec_err,
       "eppspulley_n_points": uni.n_points, "loss": float(loss), "loss_shape": list(loss.shape),
       "grad_finite": bool(torch.isfinite(gr).all()), "grad_abs_mean": float(gr.abs().mean()), "grad_nonzero_frac": float((gr != 0).float().mean())}
  assert torch.isfinite(loss).all() and d["grad_finite"] and d["grad_abs_mean"] > 0
  return d
def t_lake():
  import pyarrow as pa, lance, duckdb
  p = "/tmp/wave1_lance_smoke.lance"; shutil.rmtree(p, ignore_errors=True)
  n = 64
  tbl = pa.table({"kernel_id": pa.array([f"k{i}" for i in range(n)]),
                  "uop_graph": pa.array([bytes([i % 256]) * (i + 1) for i in range(n)], type=pa.binary()),
                  "axis": pa.array([{"axis_type": ["GLOBAL", "LOCAL", "REDUCE"][i % 3], "is_reduce": i % 3 == 2} for i in range(n)]),
                  "time_us": pa.array([float(i) * 1.5 for i in range(n)], type=pa.float64())})
  ds = lance.write_dataset(tbl, p)
  v0 = ds.version
  def enrich(batch):
    t = batch.column("time_us").to_numpy()
    return pa.RecordBatch.from_arrays([pa.array(t * 0.5, type=pa.float64()), pa.array(t > 40.0)],
                                      names=["ncu_dram_pct", "ncu_flag"])
  ds.add_columns(enrich, read_columns=["time_us"])
  ds = lance.dataset(p)
  frags_data_files = [len(f.data_files()) for f in ds.get_fragments()]
  schema = [f.name for f in ds.schema]
  arrow_ds = ds.to_table()
  con = duckdb.connect()
  con.register("t", arrow_ds)
  row = con.execute("SELECT count(*), sum(ncu_dram_pct), sum(CAST(ncu_flag AS INT)), sum(octet_length(uop_graph)), "
                    "sum(CASE WHEN axis.is_reduce THEN 1 ELSE 0 END), any_value(axis.axis_type) FROM t").fetchone()
  dl = lance.dataset(p)
  row2 = duckdb.sql("SELECT count(*) FROM dl WHERE ncu_flag").fetchall()[0]
  exp_sum = sum(i * 1.5 * 0.5 for i in range(n)); exp_flag = sum(1 for i in range(n) if i * 1.5 > 40)
  d = {"pylance": lance.__version__, "pyarrow": pa.__version__, "duckdb": duckdb.__version__,
       "versions": [v0, ds.version], "schema": schema, "data_files_per_fragment": frags_data_files,
       "duckdb_row": [row[0], row[1], row[2], row[3], row[4]], "duckdb_lance_scan_flag_count": row2[0]}
  assert row[0] == n and abs(row[1] - exp_sum) < 1e-9 and row[2] == exp_flag == row2[0]
  assert row[3] == sum(range(1, n + 1)) and row[4] == sum(1 for i in range(n) if i % 3 == 2)
  assert all(k >= 2 for k in frags_data_files), "add_columns did not append a new data file (not zero-copy)"
  shutil.rmtree(p); d["cleaned_up"] = not os.path.exists(p)
  return d
def t_lgbm():
  import numpy as np, lightgbm as lgb
  rng = np.random.default_rng(0)
  X = rng.standard_normal((2000, 8)); y = X[:, 0] * 2 + np.sin(X[:, 1]) + 0.1 * rng.standard_normal(2000)
  m = lgb.LGBMRegressor(n_estimators=100, learning_rate=0.1, verbose=-1, random_state=0).fit(X[:1500], y[:1500])
  p = m.predict(X[1500:]); r2 = 1 - ((p - y[1500:]) ** 2).sum() / ((y[1500:] - y[1500:].mean()) ** 2).sum()
  assert r2 > 0.8
  return {"lightgbm": lgb.__version__, "holdout_r2_synthetic": float(r2)}
step("torch_sm120", t_torch); step("lejepa_sigreg", t_lejepa); step("lance_arrow_duckdb", t_lake); step("lightgbm", t_lgbm)
print(json.dumps(res, default=str))
'''


def gate4():
    (TMP / "ml_prog.py").write_text(ML_PROG)
    rc, out, err = run([LAB_PY, TMP / "ml_prog.py"], {"GPU_GUARD_HELD": "1"}, timeout=900, cwd="/tmp", drop=("PYTHONPATH",))
    r = last_json(out) or {}
    g = {"rc": rc, "results": r}
    if not r: g["stderr_tail"] = tail(err)
    g["passed"] = bool(rc == 0 and r and all(v.get("ok") for v in r.values()))
    if not g["passed"]:
        fail("4_ml_stack", f"rc={rc}; " + "; ".join(f"{k}: {v.get('error')}" for k, v in r.items() if not v.get("ok")) + tail(err, 4))
    g["lance_tmp_removed"] = not Path("/tmp/wave1_lance_smoke.lance").exists()
    return g


# ------------------------------------------------------------------------------------------------ gate 5
GUARD_PROG = r'''
import json, sys, time
sys.path.insert(0, sys.argv[1])
from scripts.gpu_guard import GpuGuard, GpuGuardError
import torch
res = {}
try:
  with GpuGuard() as g:
    a = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16); b = torch.randn_like(a)
    t = time.perf_counter()
    while time.perf_counter() - t < 2.0: c = a @ b
    torch.cuda.synchronize(); g.mark()
    t = time.perf_counter(); n = 0
    while time.perf_counter() - t < 3.0: c = a @ b; n += 1
    torch.cuda.synchronize(); g.mark()
  rep = g.report
  res = {"ok": True, "iters": n, "drift_source": rep["drift_source"], "graphics_clock_drift_pct": rep["graphics_clock_drift_pct"],
         "memory_clock_drift_pct": rep["memory_clock_drift_pct"], "max_temp_c": rep["max_temp_c"], "problems": rep["problems"],
         "mark_clocks": [(m["gpu"]["clocks.current.graphics"], m["gpu"]["clocks.current.memory"], m["gpu"]["temperature.gpu"]) for m in rep["marks"]]}
except GpuGuardError as e:
  res = {"ok": False, "error": str(e)}
print(json.dumps(res, default=str))
'''


def gate5_inside_lock():
    g = {}
    rc, out, err = run([LAB_PY, GUARD, "--check"], drop=("PYTHONPATH",))
    chk = json.loads(out) if out.strip().startswith("{") else {"error": tail(out + err)}
    g["check_rc"] = rc
    g["check"] = {"ok": chk.get("ok"), "rm_profiling_admin_only": chk.get("rm_profiling_admin_only"),
                  "persistence_mode": chk.get("gpu", {}).get("persistence_mode"), "gpu": chk.get("gpu"),
                  "foreign_compute_apps": chk.get("foreign_compute_apps"), "problems": chk.get("problems")}
    (TMP / "guard_prog.py").write_text(GUARD_PROG)
    rc2, out2, err2 = run([LAB_PY, TMP / "guard_prog.py", LAB], {"GPU_GUARD_HELD": "1"}, timeout=300, cwd="/tmp", drop=("PYTHONPATH",))
    g["mark_drift_test"] = last_json(out2) or {"ok": False, "error": tail(err2)}
    return g


def gate5_after_release(g):
    rc, out, _ = run([LAB_PY, GUARD, "--check", "--lock"], drop=("PYTHONPATH",))
    try: g["lock_acquirable_after_release"] = json.loads(out).get("lock", {}).get("acquirable")
    except json.JSONDecodeError: g["lock_acquirable_after_release"] = None
    c = g["check"]
    g["checks"] = {"check_ok": c["ok"] is True and g["check_rc"] == 0, "rm_profiling_admin_only_0": c["rm_profiling_admin_only"] == 0,
                   "persistence_on": c["persistence_mode"] == "Enabled", "mark_drift_ok": g["mark_drift_test"].get("ok") is True,
                   "lock_released_ok": g["lock_acquirable_after_release"] is True}
    g["passed"] = all(g["checks"].values())
    for k, v in g["checks"].items():
        if not v: fail("5_gpu_guard", f"check {k} failed: {g['mark_drift_test'] if k == 'mark_drift_ok' else c}")
    return g


def main():
    M["gates"]["1_isolation_pin"] = gate1()
    lock = GpuGuard(timeout_s=600)
    try:
        lock.acquire()
        pre = lock.preflight(); M["gpu_preflight"] = {"ok": pre["ok"], "problems": pre["problems"], "gpu": pre["gpu"]}
        if not pre["ok"]: raise GpuGuardError("preflight failed: " + "; ".join(pre["problems"]))
        for name, fn in (("2_tinygrad_bench", lambda: gate2(True)),
                         ("3_ncu", lambda: gate3(False)),
                         ("4_ml_stack", gate4), ("5_gpu_guard", gate5_inside_lock)):
            try: M["gates"][name] = fn()
            except Exception as e:
                M["gates"][name] = {"passed": False, "exception": traceback.format_exc().splitlines()[-6:]}
                fail(name, f"{type(e).__name__}: {e}")
    except GpuGuardError as e:
        fail("gpu_lock", str(e))
    finally:
        lock.release()
    if "check" in M["gates"].get("5_gpu_guard", {}):
        M["gates"]["5_gpu_guard"] = gate5_after_release(M["gates"]["5_gpu_guard"])
    gates = M["gates"]
    M["gate_passed"] = {k: bool(v.get("passed")) for k, v in gates.items()}
    M["all_passed"] = len(gates) == 5 and all(M["gate_passed"].values())
    g2 = gates.get("2_tinygrad_bench", {})
    shutil.rmtree(TMP, ignore_errors=True)
    M["temp_files"] = [str(TMP), "/tmp/wave1_lance_smoke.lance"]
    M["temp_cleaned"] = not TMP.exists() and not Path("/tmp/wave1_lance_smoke.lance").exists()
    M["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST.write_text(json.dumps(M, indent=2, default=str))
    print(json.dumps({"all_passed": M["all_passed"], "gate_passed": M["gate_passed"],
                      "failures": M["failures"]}, indent=2, default=str))
    return 0 if M["all_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
