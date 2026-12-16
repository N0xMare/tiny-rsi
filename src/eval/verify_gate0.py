#!/usr/bin/env python3
"""Worker 2C -- independent Gate 0 verifier & eval gatekeeper (Wave 2 / Phase 0).

Orchestrator runs in src/.venv (lance/duckdb/pyarrow imported lazily). GPU/tinygrad work is delegated by subprocess to
tinygrad-target/.venv: (a) `tg_worker.py --mode retime` (5 separate invocations; GpuGuard held inside, 96 MiB L2 scrub,
allow_test_size=False, DEV=CUDA), (b) unittest test_canonicalize.py, (c) this file in `--diag-worker` mode (stdlib+tinygrad
only) to re-execute failing transitions for the mismatch diagnosis. Never imports tinygrad in the src venv.

Run:  nix develop . --command src/.venv/bin/python src/eval/verify_gate0.py
"""
from __future__ import annotations
import argparse, json, math, os, random, shutil, statistics, subprocess, sys, tempfile, time
from pathlib import Path

JEPA_LAB = Path(__file__).resolve().parents[1]
ROOT = JEPA_LAB.parent
TG = ROOT / "tinygrad-target"
TG_PY = TG / ".venv" / "bin" / "python"
LAB_PY = JEPA_LAB / ".venv" / "bin" / "python"
ENVS = JEPA_LAB / "envs" / "tinygrad_rsi"
CORPUS = JEPA_LAB / "data" / "phase0_corpus"
TRACES = JEPA_LAB / "data" / "phase0_traces.lance"
CMP = JEPA_LAB / "data" / "phase0_nvrtc_vs_ptx.lance"
MANIFEST = JEPA_LAB / "runs" / "phase0" / "gate0_manifest.json"
PIN_SHA = "d9597fdd7bdf485cd24957164503076a3d83be30"
CV_GATE = 0.025
N_KERNELS, N_RUNS = 20, 5
OPTOPS = {"TC": 1, "SPLIT": 2, "PADTO": 3, "SWAP": 4}           # tinygrad 0.14.0 codegen/opt/__init__.py OptOps (auto())
AXIS_TYPES = {1: "DEVICE", 2: "GLOBAL", 3: "LOCAL", 4: "WARP", 5: "WEAK", 6: "LOOP", 7: "UPCAST", 8: "PLACEHOLDER"}
BANNED_PKGS = ("torch", "numpy", "scipy", "scikit", "sklearn", "lightgbm", "xgboost", "jax", "tensorflow", "pandas", "lejepa",
               "pyarrow", "pylance", "lance", "duckdb", "triton", "nvidia", "transformers", "onnx", "cupy", "polars")

def pct(xs, q):
  xs = sorted(xs)
  if not xs: return None
  k = (len(xs) - 1) * q; f = math.floor(k); c = min(f + 1, len(xs) - 1)
  return xs[f] + (xs[c] - xs[f]) * (k - f)

def summ(xs):
  xs = [x for x in xs if x is not None and math.isfinite(x)]
  if not xs: return None
  return {"n": len(xs), "median": statistics.median(xs), "p25": pct(xs, .25), "p75": pct(xs, .75), "iqr": pct(xs, .75) - pct(xs, .25),
          "p90": pct(xs, .9), "min": min(xs), "max": max(xs)}

def sh(cmd, timeout=1800, env=None, cwd=ROOT):
  t0 = time.time()
  try:
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, env=env, cwd=cwd)
    return {"rc": p.returncode, "out": p.stdout, "err": p.stderr, "wall_s": time.time() - t0, "timeout": False}
  except subprocess.TimeoutExpired as e:
    return {"rc": None, "out": e.stdout or "", "err": e.stderr or "", "wall_s": time.time() - t0, "timeout": True}

# ================================================================================================== diag worker (tinygrad venv)
def diag_worker(spec_path: str, out_path: str, backend: str):
  """stdlib + tinygrad only. Re-executes heuristic / base / given schedules of a kernel and compares outputs pairwise."""
  sys.path.insert(0, str(ENVS)); sys.path.insert(0, str(JEPA_LAB))
  import tg_worker as W
  W._setup_env(backend)
  from scripts.gpu_guard import GpuGuard, GpuGuardError
  spec = json.loads(Path(spec_path).read_text()); res = {"backend": backend, "kernels": []}
  g = GpuGuard(timeout_s=900); g.__enter__()     # exclusive GPU (correctness-only re-execution; no timing taken here)
  try:
    timer = W.GpuTimer("CUDA", repeats=1, warmup=0)
    import pickle
    from tinygrad.uop.ops import Ops
    for item in spec:
      kh = item["kernel_hash"]; rec = {"kernel_hash": kh, "schedules": {}}
      try:
        ast = pickle.loads((CORPUS / f"{kh}.pkl").read_bytes())
        kb = W.KernelBench(timer, ast)
        rec["reduce_dtypes"] = sorted({u.dtype.name for u in kb.base.ast.toposort() if u.op is Ops.REDUCE})
        rec["heuristic_opts"] = [W.opt_to_replay(o) for o in kb.heur.applied_opts]
        rec["heuristic_uses_tc"] = any(o.op.name == "TC" for o in kb.heur.applied_opts)
        rec["reduce_input_chain"] = [{"reduce": u.dtype.name, "src": [[s.op.name, s.dtype.name, [[t.op.name, t.dtype.name] for t in s.src]] for s in u.src[:1]]}
                                     for u in kb.base.ast.toposort() if u.op is Ops.REDUCE]
        rec["outs"] = {str(i): kb.params[i].dtype.base.name if hasattr(kb.params[i].dtype, "base") else kb.params[i].dtype.name for i in kb.outs}
        def run(prg):
          lin = timer.link(prg, kb.args); kb._restore(sentinel_outs=True); timer.run(lin, kb.var_vals); timer.sync()
          o = {}
          for i in kb.outs:
            dt = kb.params[i].dtype.base if hasattr(kb.params[i].dtype, "base") else kb.params[i].dtype
            o[i] = (W.decode_values(kb.args[i].buffer.as_memoryview(), dt), dt)
          if set(kb.ins) & set(kb.outs): kb._restore()
          return o
        outs = {"heuristic": run(kb.heur_prg), "base_no_opts": run(W.compile_sched(kb.base.copy()))}
        outs["heuristic_rerun"] = run(kb.heur_prg)
        for name, replay in item["schedules"].items():
          try:
            s = kb.base.copy()
            for r in replay: s.apply_opt(W.replay_to_opt(r))
            outs[name] = run(W.compile_sched(s))
          except Exception as e: rec["schedules"][name] = {"error": f"{type(e).__name__}: {e}", "replay": replay}
        def cmp(a, b):
          worst = {"max_abs": 0.0, "n_bad": 0, "n": 0, "n_nan": 0, "n_diff": 0}
          for i in a:
            va, dt = a[i]; vb, _ = b[i]; atol, rtol = W._tol(dt) or (0.0, 0.0)
            for x, y in zip(va, vb):
              worst["n"] += 1
              if not (math.isfinite(x) and math.isfinite(y)):
                worst["n_nan"] += 1; continue
              d = abs(x - y)
              if d > atol + rtol * abs(y): worst["n_bad"] += 1
              if d > 0: worst["n_diff"] += 1
              if d > worst["max_abs"]:
                ulp = 2.0 ** (math.floor(math.log2(abs(y))) - 7) if y != 0 else float("nan")   # bf16 ulp at the reference value
                worst.update(max_abs=d, at_ref_value=y, at_out_value=x, err_in_bf16_ulps_at_max=d / ulp)
          worst["max_abs_ref"] = max((abs(v) for i in b for v in b[i][0] if math.isfinite(v)), default=0.0)
          return worst
        for name in outs:
          if name == "heuristic": continue
          rec["schedules"][name] = {"vs_heuristic": cmp(outs[name], outs["heuristic"]), "vs_base_no_opts": cmp(outs[name], outs["base_no_opts"]),
                                    "replay": item["schedules"].get(name)}
      except Exception as e:
        import traceback; rec["error"] = f"{type(e).__name__}: {e}"; rec["tb"] = traceback.format_exc()[-1200:]
      res["kernels"].append(rec)
  finally:
    try: g.__exit__(None, None, None)
    except GpuGuardError as e: res["guard_postflight_note"] = f"{e} (irrelevant: no timing in diag mode, clocks idle between checks)"
  Path(out_path).write_text(json.dumps(res, default=str))

# ================================================================================================== audit 1: hygiene
def corpus_index():
  return {k["kernel_hash"]: k for k in json.loads((CORPUS / "index.json").read_text())["kernels"]}

def primary_dtype(k):
  fl = [d for d in k["param_dtypes"] if d in ("f32", "f16", "bf16")]
  return max(set(fl), key=fl.count) if fl else k["param_dtypes"][0]

def bucket(us): return "<30us" if us < 30 else ("30-100us" if us < 100 else ">=100us")

def select_kernels(con, idx):
  """Deterministic, pre-registered selection (uses only heuristic runtimes from the harvested traces; no split info used):
  7/7/6 per family, evenly spaced over the family's heuristic-runtime order, then dtype coverage repair."""
  rows = con.sql("select kernel_hash, model_family, median(heuristic_us) h from tr group by all").fetchall()
  fam = {}
  for kh, f, h in rows: fam.setdefault(f, []).append((h, kh))
  sel = []
  for f, n in (("resnet", 7), ("gpt2", 7), ("qwen_block", 6)):
    ks = sorted(fam.get(f, []))
    picks = sorted({round(i * (len(ks) - 1) / (n - 1)) for i in range(n)})
    chosen = [ks[i] for i in picks]
    have = {primary_dtype(idx[kh]) for _, kh in chosen}
    for dt in sorted({primary_dtype(idx[kh]) for _, kh in ks} - have):   # repair: swap a neighbour of the most common dtype
      cands = [(h, kh) for h, kh in ks if primary_dtype(idx[kh]) == dt and (h, kh) not in chosen]
      if not cands: continue
      cnt = {}
      for _, kh in chosen: cnt[primary_dtype(idx[kh])] = cnt.get(primary_dtype(idx[kh]), 0) + 1
      common = max(cnt, key=cnt.get)
      c = cands[len(cands) // 2]
      j = min((j for j, (h, kh) in enumerate(chosen) if primary_dtype(idx[kh]) == common), key=lambda j: abs(math.log(chosen[j][0] / c[0])))
      chosen[j] = c
    sel += [(f, h, kh) for h, kh in chosen]
  return sel

def gpu_clock_snapshot():
  r = sh(["nvidia-smi", "--query-gpu=clocks.current.graphics,clocks.current.memory,temperature.gpu,persistence_mode,clocks_throttle_reasons.active",
          "--format=csv,noheader,nounits"], timeout=30)
  return r["out"].strip()

def audit_hygiene(con, idx, tmp: Path):
  sel = select_kernels(con, idx)
  hashes = [kh for _, _, kh in sel]
  (tmp / "only.json").write_text(json.dumps(hashes))
  runs = []
  for r in range(N_RUNS):
    out = tmp / f"retime_run{r}.jsonl"
    cmd = [str(TG_PY), str(ENVS / "tg_worker.py"), "--mode", "retime", "--backend", "cuda", "--corpus", str(CORPUS), "--out", str(out),
           "--only-hashes", str(tmp / "only.json"), "--retime-passes", "5", "--repeats", "7", "--warmup", "2", "--lock-timeout", "900"]
    pre = gpu_clock_snapshot()
    p = sh(cmd, timeout=1800)
    post = gpu_clock_snapshot()
    recs = [json.loads(l) for l in out.read_text().splitlines() if l.strip()] if out.exists() else []
    runs.append({"run": r, "cmd": " ".join(cmd), "rc": p["rc"], "timeout": p["timeout"], "wall_s": p["wall_s"], "stderr_tail": p["err"][-1500:],
                 "smi_pre": pre, "smi_post": post, "recs": recs})
  # ---- aggregate
  crashes, numfail, drift_rejected = [], [], []
  per = {kh: {"run_medians": [], "within_run_cv": [], "numerical_ok": [], "kernel_clock_drift_pct": []} for kh in hashes}
  clocks_all, guard_drifts, stab = [], [], []
  for R in runs:
    if R["rc"] != 0 or R["timeout"]: crashes.append({"run": R["run"], "rc": R["rc"], "timeout": R["timeout"], "stderr_tail": R["stderr_tail"][-400:]})
    summary = next((x for x in R["recs"] if x.get("type") == "summary"), None)
    if summary is None: crashes.append({"run": R["run"], "error": "no summary record (process died?)"})
    else:
      if summary.get("guard_error"):
        if "clock drift" in summary["guard_error"] and "preflight" not in summary["guard_error"]: drift_rejected.append({"run": R["run"], "guard_error": summary["guard_error"]})
        else: crashes.append({"run": R["run"], "guard_error": summary["guard_error"]})
      for e in summary.get("kernel_errors", []): crashes.append({"run": R["run"], "kernel_error": e["kernel_hash"], "error": e["error"]})
      if summary.get("gate_timeouts"): crashes.append({"run": R["run"], "gate_timeouts": summary["gate_timeouts"]})
      g = summary.get("guard") or {}
      guard_drifts.append({"run": R["run"], **g})
      st = summary.get("stabilization") or {}
      stab.append({"run": R["run"], "seconds": st.get("seconds"), "stable": st.get("stable"), "trace_tail_mhz": (st.get("clock_trace_mhz") or [])[-4:]})
      clocks_all += [c for c in (st.get("clock_trace_mhz") or [])[-4:] if c]
    seen = set()
    for x in R["recs"]:
      if x.get("type") == "retime" and x.get("schedule") == "heuristic":
        kh = x["kernel_hash"]; seen.add(kh); m = x["pass_medians_us"]
        per[kh]["run_medians"].append(statistics.median(m)); per[kh]["within_run_cv"].append(x["cv_across_passes"])
        per[kh]["numerical_ok"].append(x["numerical_ok"]); per[kh]["kernel_clock_drift_pct"].append(x["clock_drift_gfx_pct"])
        if not x["numerical_ok"]: numfail.append({"run": R["run"], "kernel_hash": kh})
    for kh in set(hashes) - seen:
      if summary is not None and not any(c.get("kernel_error") == kh and c["run"] == R["run"] for c in crashes):
        crashes.append({"run": R["run"], "missing_kernel": kh})
  table = []
  for f, h, kh in sel:
    p = per[kh]; m = p["run_medians"]
    cv = statistics.pstdev(m) / statistics.fmean(m) if len(m) == N_RUNS else None
    med = statistics.median(m) if m else None
    table.append({"kernel_hash": kh, "model_family": f, "kernel_name": idx[kh]["kernel_name"], "workload": idx[kh]["workload"],
                  "primary_dtype": primary_dtype(idx[kh]), "trace_heuristic_us": h, "exec_us_median_5run": med,
                  "bucket": bucket(med) if med else None, "run_medians_us": m, "across_run_cv": cv,
                  "within_run_cv_median": statistics.median(p["within_run_cv"]) if p["within_run_cv"] else None,
                  "numerical_ok_all_runs": all(p["numerical_ok"]) and len(p["numerical_ok"]) == N_RUNS,
                  "max_kernel_clock_drift_pct": max(p["kernel_clock_drift_pct"], default=None)})
  cvs = [t["across_run_cv"] for t in table if t["across_run_cv"] is not None]
  wcvs = [t["within_run_cv_median"] for t in table if t["within_run_cv_median"] is not None]
  by_bucket = {}
  for b in ("<30us", "30-100us", ">=100us"):
    xs = [t["across_run_cv"] for t in table if t["bucket"] == b and t["across_run_cv"] is not None]
    ws = [t["within_run_cv_median"] for t in table if t["bucket"] == b and t["within_run_cv_median"] is not None]
    by_bucket[b] = {"n": len(xs), "median_across_run_cv": statistics.median(xs) if xs else None, "max_across_run_cv": max(xs, default=None),
                    "median_within_run_cv": statistics.median(ws) if ws else None}
  by_family = {}
  for f in ("resnet", "gpt2", "qwen_block"):
    xs = [t["across_run_cv"] for t in table if t["model_family"] == f and t["across_run_cv"] is not None]
    by_family[f] = {"n": len(xs), "median_across_run_cv": statistics.median(xs) if xs else None}
  # systematic run-level offsets (clock state per process) vs kernel-level noise
  run_ratio = []
  for r in range(N_RUNS):
    rs = [t["run_medians_us"][r] / t["exec_us_median_5run"] for t in table if len(t["run_medians_us"]) == N_RUNS]
    run_ratio.append(statistics.median(rs) if rs else None)
  med_cv = statistics.median(cvs) if len(cvs) == N_KERNELS else None
  rej = {d["run"] for d in drift_rejected}; clean = [r for r in range(N_RUNS) if r not in rej]
  ccv = [statistics.pstdev([t["run_medians_us"][r] for r in clean]) / statistics.fmean([t["run_medians_us"][r] for r in clean])
         for t in table if len(t["run_medians_us"]) == N_RUNS and len(clean) >= 2]
  clean_only = {"clean_runs": clean, "median_across_run_cv": statistics.median(ccv) if ccv else None, "p90_across_run_cv": pct(ccv, .9)}
  diag = []
  if med_cv is not None and med_cv > CV_GATE:
    rr = [x for x in run_ratio if x]
    if rr and (max(rr) - min(rr)) > 0.02: diag.append(f"run-level offset {100*(max(rr)-min(rr)):.1f}% across processes -> clock/boost state differs between runs (unlocked GPU clock drift)")
    short = [t for t in table if t["exec_us_median_5run"] and t["exec_us_median_5run"] < 20]
    if short and statistics.median([t["across_run_cv"] for t in short]) > CV_GATE: diag.append(f"{len(short)} kernels < 20 us with median CV {statistics.median([t['across_run_cv'] for t in short]):.3f} -> ultra-short kernel timing floor")
    if wcvs and statistics.median(wcvs) > CV_GATE: diag.append("within-run CV also high -> desktop/launch jitter inside a process")
  passed = med_cv is not None and med_cv <= CV_GATE and not crashes and not numfail and not drift_rejected
  return {
    "criterion": "median across-5-run CV <= 2.5% AND 0 deadlocks/crashes AND 0 numerical failures",
    "selection": {"method": "per family evenly spaced over heuristic_us order from phase0_traces (7 resnet / 7 gpt2 / 6 qwen_block) + dtype coverage repair",
                  "dtype_counts": {d: sum(1 for t in table if t["primary_dtype"] == d) for d in ("f32", "f16", "bf16")},
                  "bucket_counts": {b: sum(1 for t in table if t["bucket"] == b) for b in by_bucket}},
    "protocol": {"invocations": N_RUNS, "separate_processes": True, "tool": "tg_worker.py --mode retime --backend cuda (DEV=CUDA)",
                 "per_invocation": "GpuGuard held in-process, sustained-load clock stabilization, 5 passes x (2 warmup + 7 timed), 96 MiB L2 scrub before every timed repeat, allow_test_size=False, device sync around every timed region, CUDA events",
                 "exec_us_median_per_run": "median of the 5 pass medians in that invocation",
                 "within_run_cv": "pstdev/mean of the 5 pass medians inside one invocation (median over runs)",
                 "across_run_cv": "pstdev/mean of the 5 per-invocation medians"},
    "median_across_run_cv": med_cv, "p90_across_run_cv": pct(cvs, .9), "max_across_run_cv": max(cvs, default=None),
    "median_within_run_cv": statistics.median(wcvs) if wcvs else None,
    "by_runtime_bucket": by_bucket, "by_family": by_family, "run_level_median_ratio_to_5run_median": run_ratio,
    "gpu_clock_mhz": {"stabilized_trace_tail": {"min": min(clocks_all, default=None), "max": max(clocks_all, default=None),
                                               "median": statistics.median(clocks_all) if clocks_all else None},
                      "per_run_stabilization": stab, "per_run_guard": guard_drifts,
                      "nvidia_smi_idle_pre_post": [{"run": R["run"], "pre": R["smi_pre"], "post": R["smi_post"]} for R in runs]},
    "clock_drift_rejected_runs": drift_rejected, "n_clock_drift_rejected_runs": len(drift_rejected),
    "note_drift_rule": "AGENTS.md: reject runs with clock drift > 3% -> any rejected run means fewer than 5 valid runs -> primary test fails",
    "clean_runs_only_informational": clean_only,
    "crashes_deadlocks": crashes, "n_crashes_deadlocks": len(crashes), "numerical_failures": numfail, "n_numerical_failures": len(numfail),
    "high_cv_diagnosis": diag or None, "per_kernel": table, "passed": passed,
    "commands": [R["cmd"] for R in runs], "wall_s": [R["wall_s"] for R in runs],
  }

# ================================================================================================== audit 2: unit tests & isolation
def audit_isolation():
  t = sh([str(TG_PY), "-m", "unittest", "-v", str(JEPA_LAB / "tests" / "test_canonicalize.py")], timeout=900)
  tail = (t["err"] + t["out"]).strip().splitlines()
  ran = next((l for l in tail if l.startswith("Ran ")), None)
  ok_line = tail[-1] if tail else ""
  failed = [l for l in tail if l.endswith("... FAIL") or l.endswith("... ERROR")]
  head = sh(["git", "-C", str(TG), "rev-parse", "HEAD"])["out"].strip()
  st = sh(["git", "-C", str(TG), "status", "--porcelain", "--untracked-files=all"])["out"]
  st_lines = [l for l in st.splitlines() if l.strip()]
  ignored_venv = sh(["git", "-C", str(TG), "check-ignore", ".venv"])["out"].strip()
  sp = list((TG / ".venv" / "lib").glob("python3*/site-packages"))
  dists = sorted({p.name.split("-")[0].lower() for s in sp for p in s.glob("*.dist-info")})
  leaked = [d for d in dists if any(d == b or d.startswith(b) for b in BANNED_PKGS)]
  imp = sh([str(TG_PY), "-c", "import importlib.util as u, json; print(json.dumps({m: u.find_spec(m) is not None for m in ['torch','numpy','scipy','sklearn','lightgbm','lejepa','pyarrow','lance','duckdb','pandas','jax']}))"])
  try: imp_res = json.loads(imp["out"])
  except Exception: imp_res = {"error": imp["err"][-300:]}
  pyver = sh([str(TG_PY), "--version"])["out"].strip()
  unit_ok = t["rc"] == 0 and ok_line.startswith("OK") and not failed
  iso_ok = head == PIN_SHA and not st_lines and not leaked and not any(imp_res.get(k) for k in imp_res if k != "error")
  return {"unit_tests": {"cmd": f"{TG_PY} -m unittest -v src/tests/test_canonicalize.py", "rc": t["rc"], "ran": ran, "result": ok_line,
                         "failed": failed, "passed": unit_ok},
          "tinygrad_target": {"head": head, "pinned_sha": PIN_SHA, "head_matches_pin": head == PIN_SHA, "git_status_porcelain": st_lines,
                              "clean": not st_lines, ".venv_gitignored": bool(ignored_venv), "python": pyver,
                              "installed_dists": dists, "ml_packages_leaked": leaked, "ml_import_probe": imp_res},
          "passed": unit_ok and iso_ok}

# ================================================================================================== audit 3: lance
def check_graph(g):
  errs = []
  nodes = g.get("nodes") or []; e = g.get("edges") or {}
  if not nodes: errs.append("empty nodes")
  src, dst = e.get("src") or [], e.get("dst") or []
  if not src or len(src) != len(dst): errs.append("empty/mismatched edges")
  n = len(nodes)
  if any(not (0 <= x < n) for x in src + dst): errs.append("edge index out of range")
  n_rng = 0
  for nd in nodes:
    if not isinstance(nd.get("is_reduce"), bool): errs.append("is_reduce not bool"); break
    at = nd.get("axis_type")
    if nd["op"] == "RANGE":
      n_rng += 1
      if at not in AXIS_TYPES: errs.append(f"RANGE with invalid axis_type {at}"); break
    elif at != 0: errs.append(f"non-RANGE node with axis_type {at}"); break
    if nd["op"] == "REDUCE" and not nd["is_reduce"]: errs.append("REDUCE node not is_reduce"); break
  gf = g.get("graph_features") or {}
  ats = gf.get("axis_types") or []
  if any(a not in AXIS_TYPES for a in ats): errs.append("graph_features.axis_types invalid")
  if len(gf.get("reduce_mask") or []) != len(ats): errs.append("reduce_mask/axis_types length mismatch")
  has_red_node = any(nd["op"] == "REDUCE" for nd in nodes)
  if has_red_node and not any(gf.get("reduce_mask") or []): errs.append("REDUCE op but no reduce axis")
  return errs, {"n_nodes": n, "n_edges": len(src), "n_range": n_rng, "axis_types": ats, "reduce_mask": gf.get("reduce_mask"),
                "applied_opts_len": gf.get("applied_opts_len")}

def audit_lance(con):
  import lance
  sys.path.insert(0, str(ENVS))
  from lance_schema import TRACES_SCHEMA
  from canonicalize import deserialize_graph            # pure zlib+json path; tinygrad imported lazily only elsewhere
  tinygrad_loaded = "tinygrad" in sys.modules
  out = {}
  for name, path in (("phase0_traces", TRACES), ("phase0_nvrtc_vs_ptx", CMP)):
    ds = lance.dataset(str(path)); tbl = ds.to_table(); con.register("x", tbl)
    r = {"uri": str(path.relative_to(ROOT)), "lance_version": ds.version, "rows": tbl.num_rows,
         "schema_exact_match": ds.schema.equals(TRACES_SCHEMA, check_metadata=False),
         "schema_diff": None if ds.schema.equals(TRACES_SCHEMA) else [str(f) for f in ds.schema if f not in TRACES_SCHEMA]}
    q = lambda s: con.sql(s).fetchall()
    r["unique_kernel_hash"] = q("select count(distinct kernel_hash) from x")[0][0]
    r["unique_transition_id"] = q("select count(distinct transition_id) from x")[0][0]
    r["by_backend_family"] = [list(z) for z in q("select backend_mode, model_family, count(*), count(distinct kernel_hash), sum(valid::int) from x group by all order by all")]
    r["valid_rows"] = q("select sum(valid::int) from x")[0][0]
    bad = lambda c: f"({c} is null or isnan({c}) or isinf({c}))"
    r["bad_heuristic_us_all_rows"] = q(f"select count(*) from x where {bad('heuristic_us')}")[0][0]
    r["bad_on_valid_rows"] = {c: q(f"select count(*) from x where valid and {bad(c)}")[0][0] for c in ("exec_us_median", "log_speedup", "num_err_max")}
    r["nonpositive_exec_on_valid"] = q("select count(*) from x where valid and exec_us_median <= 0")[0][0]
    r["null_counts_other"] = {c: q(f"select count(*) from x where {c} is null")[0][0] for c in ("transition_id", "kernel_hash", "uop_graph_t", "uop_graph_t1", "opt_action", "applied_opts_json", "valid")}
    r["log_speedup_consistency_max_abs"] = q("select max(abs(log_speedup - ln(heuristic_us/exec_us_median))) from x where valid")[0][0]
    r["exec_cv_valid"] = dict(zip(("median", "p90", "max"), q("select median(exec_us_cv), quantile_cont(exec_us_cv, 0.9), max(exec_us_cv) from x where valid")[0]))
    r["gpu_clock_mhz"] = dict(zip(("min", "median", "max"), q("select min(gpu_clock_mhz), median(gpu_clock_mhz), max(gpu_clock_mhz) from x")[0]))
    r["gpu_temp_c_max"] = q("select max(gpu_temp_c) from x")[0][0]
    # opt_action / applied_opts_json
    ops = dict(q("select opt_action.op_name, count(*) from x group by 1"))
    enum_bad = q("select count(*) from x where " + " or ".join(f"(opt_action.op_name='{k}' and opt_action.op_enum<>{v})" for k, v in OPTOPS.items()) + f" or opt_action.op_name not in ({','.join(repr(k) for k in OPTOPS)})")[0][0]
    js_bad, last_mismatch, len_mismatch = 0, 0, 0
    for tid, step, js, opn in q("select transition_id, step, applied_opts_json, opt_action.op_name from x"):
      try:
        L = json.loads(js); assert isinstance(L, list) and L
        if L[-1]["op_name"] != opn: last_mismatch += 1
      except Exception: js_bad += 1
    r["opt_action"] = {"op_counts": ops, "ops_present": sorted(ops), "ops_missing_from_grammar": sorted(set(OPTOPS) - set(ops)),
                       "outside_grammar_or_bad_enum": enum_bad, "covers_all_4_ops": set(ops) == set(OPTOPS),
                       "applied_opts_json_invalid": js_bad, "last_applied_op_ne_opt_action": last_mismatch,
                       "axis_type_values": dict(q("select opt_action.axis_type, count(*) from x group by 1 order by 1"))}
    # graph deserialization sample
    rnd = random.Random(20261211); ids = sorted(rnd.sample(range(tbl.num_rows), min(50, tbl.num_rows)))
    samp = tbl.take(ids).to_pylist(); gerr, sizes, same_graph, opts_len_ok = [], [], 0, 0
    for row in samp:
      gs = {}
      for col in ("uop_graph_t", "uop_graph_t1"):
        try:
          g = deserialize_graph(row[col]); e, info = check_graph(g); gs[col] = info
          if e: gerr.append({"transition_id": row["transition_id"], "col": col, "errors": e})
          sizes.append(info["n_nodes"])
        except Exception as ex: gerr.append({"transition_id": row["transition_id"], "col": col, "errors": [f"deserialize: {ex}"]})
      if row["uop_graph_t"] == row["uop_graph_t1"]: same_graph += 1
      if len(gs) == 2 and gs["uop_graph_t1"]["applied_opts_len"] == gs["uop_graph_t"]["applied_opts_len"] + 1: opts_len_ok += 1
    r["graph_sample"] = {"n_rows": len(samp), "n_graphs": 2 * len(samp), "errors": gerr, "n_errors": len(gerr),
                         "n_nodes": summ(sizes), "rows_t_eq_t1_bytes": same_graph, "rows_t1_applied_opts_eq_t_plus_1": opts_len_ok,
                         "tinygrad_imported_in_lab_venv": tinygrad_loaded or "tinygrad" in sys.modules}
    r["passed"] = (r["schema_exact_match"] and r["bad_heuristic_us_all_rows"] == 0 and not any(r["bad_on_valid_rows"].values())
                   and r["nonpositive_exec_on_valid"] == 0 and not any(r["null_counts_other"].values()) and enum_bad == 0 and js_bad == 0
                   and not gerr and r["unique_transition_id"] == r["rows"] and not r["graph_sample"]["tinygrad_imported_in_lab_venv"])
    out[name] = r
    con.unregister("x")
  return out

def audit_backends(con):
  import lance
  con.register("c", lance.dataset(str(CMP)).to_table(columns=["kernel_hash", "model_family", "backend_mode", "applied_opts_json", "valid", "invalid_reason", "compile_ms", "exec_us_median", "exec_us_cv", "heuristic_us", "num_err_max", "gpu_clock_mhz"]))
  q = lambda s: con.sql(s).fetchall()
  per = {}
  for b, n, v, cm, cp, cv, mm, ne, clk in q("""select backend_mode, count(*), avg(valid::int), median(compile_ms), quantile_cont(compile_ms,0.9),
        median(exec_us_cv) filter (where valid), count(*) filter (where invalid_reason='numerical_mismatch'), max(num_err_max) filter (where valid), median(gpu_clock_mhz)
        from c group by 1 order by 1"""):
    per[b] = {"rows": n, "valid_rate": v, "compile_ms_median": cm, "compile_ms_p90": cp, "exec_cv_median_valid": cv, "numerical_mismatch": mm,
              "max_num_err_valid": ne, "gpu_clock_mhz_median": clk}
  pair = q("""with a as (select kernel_hash, applied_opts_json j, median(exec_us_median) e from c where valid and backend_mode='cuda_nvrtc' group by all),
                  b as (select kernel_hash, applied_opts_json j, median(exec_us_median) e from c where valid and backend_mode='cuda_ptx' group by all)
              select count(*), median(b.e/a.e), quantile_cont(b.e/a.e,0.1), quantile_cont(b.e/a.e,0.25), quantile_cont(b.e/a.e,0.75), quantile_cont(b.e/a.e,0.9),
                     avg((b.e>a.e)::int) from a join b using (kernel_hash, j)""")[0]
  heur = q("""with h as (select kernel_hash, backend_mode, median(heuristic_us) h, min(exec_us_median) filter (where valid) best from c group by all)
              select count(*), median(p.h/n.h), quantile_cont(p.h/n.h,0.1), quantile_cont(p.h/n.h,0.9), median(p.best/n.best),
                     median(least(n.best,n.h)/n.h), median(least(p.best,p.h)/p.h)
              from h n join h p on n.kernel_hash=p.kernel_hash and n.backend_mode='cuda_nvrtc' and p.backend_mode='cuda_ptx'""")[0]
  fam = [list(z) for z in q("""with a as (select kernel_hash, model_family f, applied_opts_json j, median(exec_us_median) e from c where valid and backend_mode='cuda_nvrtc' group by all),
                  b as (select kernel_hash, applied_opts_json j, median(exec_us_median) e from c where valid and backend_mode='cuda_ptx' group by all)
              select f, count(*), median(b.e/a.e) from a join b using (kernel_hash, j) group by f order by f""")]
  con.unregister("c")
  return {"per_backend": per,
          "same_schedule_pairs": {"n": pair[0], "ptx_over_nvrtc_median": pair[1], "p10": pair[2], "p25": pair[3], "p75": pair[4], "p90": pair[5], "frac_ptx_slower": pair[6], "by_family": fam},
          "heuristic_ptx_over_nvrtc": {"kernels": heur[0], "median": heur[1], "p10": heur[2], "p90": heur[3]},
          "best_found_ptx_over_nvrtc_median": heur[4], "best_vs_heuristic_median": {"cuda_nvrtc": heur[5], "cuda_ptx": heur[6]}}

# ================================================================================================== audit 4: mismatches
def audit_mismatches(con, idx, tmp: Path):
  import lance
  q = lambda s: con.sql(s).fetchall()
  res = {}
  out_dtype = lambda kh: idx[kh]["param_dtypes"][0] if kh in idx else None
  con.create_function("out_dtype", out_dtype, ["VARCHAR"], "VARCHAR")
  con.create_function("kname", lambda kh: idx[kh]["kernel_name"] if kh in idx else None, ["VARCHAR"], "VARCHAR")
  diag_spec = {}
  for name, path in (("phase0_traces", TRACES), ("phase0_nvrtc_vs_ptx", CMP)):
    con.register("m", lance.dataset(str(path)).to_table(columns=["transition_id", "kernel_hash", "model_family", "backend_mode", "step", "opt_action", "applied_opts_json", "valid", "invalid_reason", "num_err_max", "exec_us_median", "heuristic_us"]))
    r = {"n_invalid": q("select count(*) from m where not valid")[0][0]}
    r["by_backend_family_reason"] = [list(z) for z in q("select backend_mode, model_family, invalid_reason, count(*) from m where not valid group by all order by all")]
    r["by_op"] = [list(z) for z in q("select opt_action.op_name, opt_action.is_reduce, count(*) from m where not valid group by all order by all")]
    r["by_out_dtype"] = [list(z) for z in q("select out_dtype(kernel_hash), count(*) filter (where not valid), count(*) from m group by 1 order by 1")]
    r["by_step"] = [list(z) for z in q("select step, count(*) filter (where not valid), count(*) from m group by 1 order by 1")]
    r["num_err_max_invalid"] = [list(z) for z in q("select num_err_max, count(*) from m where not valid group by 1 order by 1")]
    r["num_err_max_valid_same_kernels"] = [list(z) for z in q("select num_err_max, count(*) from m where valid and kernel_hash in (select kernel_hash from m where not valid) group by 1 order by 1")]
    r["by_kernel"] = [list(z) for z in q("""select kernel_hash, kname(kernel_hash), backend_mode, count(*) filter (where not valid), count(*), any_value(heuristic_us)
                                             from m where kernel_hash in (select kernel_hash from m where not valid) group by all order by all""")]
    r["infinite_or_nan_err_invalid"] = q("select count(*) from m where not valid and (isnan(num_err_max) or isinf(num_err_max))")[0][0]
    res[name] = r
    # pick failing + passing transitions per kernel (first 2 failing by err desc, 1 passing) for re-execution
    for kh, *_ in r["by_kernel"]:
      if kh in diag_spec: continue
      fails = q(f"select transition_id, applied_opts_json, num_err_max from m where kernel_hash='{kh}' and not valid and backend_mode='cuda_nvrtc' order by num_err_max desc, transition_id limit 2")
      oks = q(f"select transition_id, applied_opts_json from m where kernel_hash='{kh}' and valid and backend_mode='cuda_nvrtc' order by transition_id limit 1")
      sch = {}
      for tid, js, e in fails: sch[f"fail_{tid[:8]}_err{e}"] = [d["replay"] for d in json.loads(js)]
      for tid, js in oks: sch[f"pass_{tid[:8]}"] = [d["replay"] for d in json.loads(js)]
      diag_spec[kh] = {"kernel_hash": kh, "schedules": sch}
    con.unregister("m")
  spec_p = tmp / "diag_spec.json"; spec_p.write_text(json.dumps(list(diag_spec.values())))
  rex = {}
  for be in ("cuda", "ptx"):
    op = tmp / f"diag_{be}.json"
    p = sh([str(TG_PY), str(Path(__file__).resolve()), "--diag-worker", str(spec_p), str(op), be], timeout=1800)
    rex[be] = json.loads(op.read_text()) if op.exists() else {"error": p["err"][-1500:], "rc": p["rc"]}
  res["reexecution"] = rex
  return res

# ================================================================================================== main
def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--diag-worker", nargs=3, metavar=("SPEC", "OUT", "BACKEND"))
  ap.add_argument("--skip-hygiene", action="store_true")
  a = ap.parse_args()
  if a.diag_worker: return diag_worker(*a.diag_worker)
  import duckdb, lance
  tmp = Path(tempfile.mkdtemp(prefix="gate0_2c_"))
  con = duckdb.connect()
  con.register("tr", lance.dataset(str(TRACES)).to_table(columns=["kernel_hash", "model_family", "heuristic_us"]))
  idx = corpus_index()
  t0 = time.time(); M = {"worker": "2C", "phase": "phase0", "wave": 2, "role": "Independent Gate 0 Verifier & Eval Gatekeeper",
                        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "tinygrad_sha": PIN_SHA,
                        "created_files": ["src/eval/verify_gate0.py", "src/runs/phase0/gate0_manifest.json"],
                        "command": "nix develop . --command src/.venv/bin/python src/eval/verify_gate0.py",
                        "versions": {"lance": lance.__version__, "duckdb": duckdb.__version__, "python": sys.version.split()[0]}, "failures": []}
  try:
    M["audit2_isolation"] = audit_isolation(); print("audit2 done", M["audit2_isolation"]["passed"], flush=True)
    M["audit3_lance"] = audit_lance(con); print("audit3 done", flush=True)
    M["audit3_backend_head_to_head"] = audit_backends(con); print("audit3b done", flush=True)
    M["audit4_mismatches"] = audit_mismatches(con, idx, tmp); print("audit4 done", flush=True)
    if not a.skip_hygiene: M["audit1_hygiene"] = audit_hygiene(con, idx, tmp); print("audit1 done", M["audit1_hygiene"]["passed"], flush=True)
  except Exception as e:
    import traceback; M["failures"].append({"error": f"{type(e).__name__}: {e}", "tb": traceback.format_exc()[-2000:]})
  finally:
    shutil.rmtree(tmp, ignore_errors=True); M["tmp_cleaned"] = not tmp.exists()
  h = M.get("audit1_hygiene", {})
  M["gate0_passed"] = bool(h.get("passed")) and bool(M.get("audit2_isolation", {}).get("passed")) and not M["failures"]
  M["wall_s"] = time.time() - t0
  prev = json.loads(MANIFEST.read_text()) if MANIFEST.exists() else {}
  hist = prev.get("hygiene_attempt_history", [])
  if "audit1_hygiene" in prev:
    ph = prev["audit1_hygiene"]
    hist.append({k: ph.get(k) for k in ("median_across_run_cv", "p90_across_run_cv", "median_within_run_cv", "n_crashes_deadlocks",
                                        "n_numerical_failures", "n_clock_drift_rejected_runs", "clock_drift_rejected_runs", "crashes_deadlocks", "passed")} | {"manifest_created_at": prev.get("created_at")})
  if "audit1_hygiene" in M: M["hygiene_attempt_history"] = hist          # every earlier attempt stays disclosed
  elif hist: M["hygiene_attempt_history"] = hist
  if "audit1_hygiene" not in M and "audit1_hygiene" in prev: M["audit1_hygiene"] = prev["audit1_hygiene"]; M["hygiene_attempt_history"] = hist[:-1]
  for k in ("analysis", "backend_recommendation"):          # human-written conclusions are preserved across reruns
    if k in prev: M[k] = prev[k]
  MANIFEST.parent.mkdir(parents=True, exist_ok=True); MANIFEST.write_text(json.dumps(M, indent=1, default=str))
  print(json.dumps({"gate0_passed": M["gate0_passed"], "median_across_run_cv": h.get("median_across_run_cv"), "failures": M["failures"]}, default=str))

if __name__ == "__main__":
  sys.exit(main() or 0)
