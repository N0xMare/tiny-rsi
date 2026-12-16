#!/usr/bin/env python3
"""Offline ncu enricher (Worker 3A; batched single-ncu-session mode by Worker 3D: CPU precompile outside ncu with unique
hzprof_XXXX entry names via `tg_worker.py --mode compile-batch`, ONE `ncu --clock-control none` per --batch-size rows via
`--mode replay-batch`, single-row replay-one fallback for any missed row). Runs in src/.venv. For a stratified ~5 % sample of valid transitions it replays the
single schedule with `tg_worker.py --mode replay-one` (tinygrad-target/.venv, via `nix develop --command ncu ...`; strictly
isolated venvs, subprocess + CSV only) and appends 6 `ncu_*` columns to the Lance dataset with a zero-copy merge (new
column files only; existing graph/data files are never rewritten).

Hygiene: offline only, holds the exclusive GpuGuard for the whole profiling session (never concurrent with a timing job),
never inside a timing loop. Sampling per model_family over valid rows: fastest 1 % + slowest 1 % (by log_speedup) + random
3 % (scaled by --sample-frac / 0.05), deduped by transition_id. Checkpoint/resume via a JSON sidecar.
"""
from __future__ import annotations
import argparse, csv, io, json, math, os, random, shutil, subprocess, sys, tempfile, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
JEPA_LAB = HERE.parents[1]; REPO = JEPA_LAB.parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(JEPA_LAB))
from lance_schema import NCU_FIELDS, NCU_SCHEMA  # noqa: E402

BASE_METRICS = {"ncu_dram_pct": "dram__throughput.avg.pct_of_peak_sustained_elapsed",
                "ncu_l2_hit_pct": "lts__t_sector_hit_rate.pct",
                "ncu_sm_occupancy": "sm__warps_active.avg.pct_of_peak_sustained_active",
                "ncu_sm_throughput_pct": "sm__throughput.avg.pct_of_peak_sustained_elapsed"}
# real smsp__warp_issue_stalled_* reasons on sm_120 (ncu 2026.4 --query-metrics --chip gb206); 'selected' is not a stall
STALL_REASONS = ["barrier", "branch_resolving", "dispatch_stall", "drain", "lg_throttle", "long_scoreboard", "math_pipe_throttle",
                 "membar", "mio_throttle", "misc", "no_instruction", "not_selected", "short_scoreboard", "sleeping", "tex_throttle", "wait"]
STALL_METRICS = {r: f"smsp__warp_issue_stalled_{r}_per_warp_active.pct" for r in STALL_REASONS}
DEV_OF = {"cuda_nvrtc": "cuda", "cuda_ptx": "ptx"}

def in_nix() -> bool: return bool(os.environ.get("IN_NIX_SHELL") and os.environ.get("CUDA_PATH"))

# ---------------------------------------------------------------------------------------------------- sampling
def stratified_sample(rows: list[dict], frac: float, seed: int, max_samples: int = 0, max_exec_ms: float = 0.0) -> list[dict]:
  """max_exec_ms > 0 drops pathological schedules (exec_us_median > max_exec_ms ms; ~25x ncu multi-pass replay makes them cost
  30-60 s/kernel) BEFORE the per-family fastest/slowest/random strata are taken."""
  rng = random.Random(seed); scale = frac / 0.05
  fams: dict[str, list[dict]] = {}
  for r in rows:
    if max_exec_ms > 0 and (r.get("exec_us_median") is None or r["exec_us_median"] > max_exec_ms * 1e3): continue
    if r["valid"] and r["log_speedup"] is not None and math.isfinite(r["log_speedup"]): fams.setdefault(r["model_family"], []).append(r)
  per_fam = []
  for fam in sorted(fams):
    rs = sorted(fams[fam], key=lambda r: (-r["log_speedup"], r["transition_id"]))   # fastest first
    n = len(rs); k_ext = max(1, math.ceil(0.01 * scale * n)); k_rand = max(1, math.ceil(0.03 * scale * n))
    fast = [dict(r, stratum="fastest") for r in rs[:k_ext]]; slow = [dict(r, stratum="slowest") for r in rs[::-1][:k_ext]]
    seen = {r["transition_id"] for r in fast}; slow = [r for r in slow if r["transition_id"] not in seen]; seen |= {r["transition_id"] for r in slow}
    pool = [r for r in rs if r["transition_id"] not in seen]
    rand = [dict(r, stratum="random") for r in rng.sample(pool, min(k_rand, len(pool)))]
    order = []   # interleave strata so a --max-samples prefix stays stratified
    for i in range(max(len(fast), len(slow), len(rand))):
      strata = [[fast[i]] if i < len(fast) else [], [slow[i]] if i < len(slow) else [], rand[3 * i:3 * i + 3]]
      rot = len(per_fam) % 3                     # rotate the leading stratum per family so short prefixes cover all strata
      for st in strata[rot:] + strata[:rot]: order += st
    order += rand[3 * max(len(fast), len(slow)):]
    dedup, s2 = [], set()
    for r in order:
      if r["transition_id"] not in s2: s2.add(r["transition_id"]); dedup.append(r)
    per_fam.append(dedup)
  out = []   # round-robin across families
  for i in range(max((len(x) for x in per_fam), default=0)):
    out += [x[i] for x in per_fam if i < len(x)]
  return out[:max_samples] if max_samples else out

# ---------------------------------------------------------------------------------------------------- ncu
NCU_OPTS = {"clock_control": "none", "replay_mode": "kernel", "cache_control": "all"}   # set from CLI in main()
def ncu_base(kernel_regex: str) -> list[str]:
  metrics = ",".join([*BASE_METRICS.values(), *STALL_METRICS.values()])
  return ["ncu", "--csv", "--page", "raw", "--print-units", "base", "--clock-control", NCU_OPTS["clock_control"],
          "--replay-mode", NCU_OPTS["replay_mode"], "--cache-control", NCU_OPTS["cache_control"], "--metrics", metrics,
          "--kernel-name", kernel_regex]

def ncu_cmd(row: dict, corpus: Path) -> list[str]:
  replay = [d["replay"] for d in json.loads(row["applied_opts_json"])]
  cmd = [*ncu_base("regex:^test$"),
         "--launch-skip", "1", "--launch-count", "1", "--target-processes", "all",
         str(REPO / "tinygrad-target/.venv/bin/python"), str(HERE / "tg_worker.py"), "--mode", "replay-one",
         "--corpus", str(corpus), "--kernel-hash", row["kernel_hash"], "--opts-json", json.dumps(replay),
         "--backend", DEV_OF[row["backend_mode"]]]
  return cmd if in_nix() else ["nix", "develop", str(REPO), "--command", *cmd]

def _num(v: str):
  v = (v or "").replace(",", "").strip()
  try: return float(v)
  except ValueError: return None

def _parse_metrics(m: dict) -> dict:
  out = {k: _num(m.get(v)) for k, v in BASE_METRICS.items()}
  stalls = {r: _num(m.get(v)) for r, v in STALL_METRICS.items()}
  stalls = {r: x for r, x in stalls.items() if x is not None and math.isfinite(x)}
  out["ncu_top_stall_reason"] = max(stalls, key=stalls.get) if stalls and max(stalls.values()) > 0 else None
  out["stalls"] = stalls; out["kernel_name"] = m.get("Kernel Name")
  return out

def parse_ncu_csv_all(text: str) -> list[dict]:
  lines = [l for l in text.splitlines() if l.startswith('"')]
  rec = list(csv.reader(io.StringIO("\n".join(lines))))
  if len(rec) < 3: raise RuntimeError("ncu produced no kernel rows")
  hdr = rec[0]                        # rec[1] = units row
  return [_parse_metrics(dict(zip(hdr, vals))) for vals in rec[2:]]

def parse_ncu_csv(text: str) -> dict: return parse_ncu_csv_all(text)[0]

# ---------------------------------------------------------------------------------------------------- batched ncu (Worker 3D)
TG_PY = REPO / "tinygrad-target/.venv/bin/python"
def _nix(cmd: list[str]) -> list[str]: return cmd if in_nix() else ["nix", "develop", str(REPO), "--command", *cmd]

def start_compile(todo: list[dict], corpus: Path, tmpdir: Path, batch_size: int, workers: int) -> subprocess.Popen:
  """CPU-only precompile (never opens a CUDA context) of all todo rows into tmpdir/batch_*.pkl, pipelined with ncu."""
  tj = tmpdir / "todo.json"
  tj.write_text(json.dumps([{"transition_id": r["transition_id"], "kernel_hash": r["kernel_hash"],
                             "opts": [d["replay"] for d in json.loads(r["applied_opts_json"])]} for r in todo]))
  cmd = _nix([str(TG_PY), str(HERE / "tg_worker.py"), "--mode", "compile-batch", "--corpus", str(corpus), "--todo-json", str(tj),
              "--batch-dir", str(tmpdir), "--batch-size", str(batch_size), "--workers", str(workers)])
  return subprocess.Popen(cmd, cwd=REPO, stdout=open(tmpdir / "compile.log", "w"), stderr=subprocess.STDOUT)

def wait_batch(path: Path, proc: subprocess.Popen, timeout: float = 1800) -> dict:
  t0 = time.monotonic()
  while not path.exists():
    if proc.poll() is not None and not path.exists(): raise RuntimeError(f"compile-batch exited rc={proc.returncode} without {path.name}")
    if time.monotonic() - t0 > timeout: raise RuntimeError(f"timeout waiting for {path.name}")
    time.sleep(0.05)
  return json.loads(path.read_text())

def profile_batch(batch_file: Path, entries: list[dict], timeout: float = 1800) -> tuple[dict, str]:
  """ONE ncu session for a whole precompiled batch; returns {transition_id: metrics} matched 1:1 by unique hzprof_ name."""
  env = dict(os.environ, TINYRSI_GUARD_HELD="1")
  cmd = _nix([*ncu_base("regex:^hzprof_"), "--target-processes", "all", str(TG_PY), str(HERE / "tg_worker.py"),
              "--mode", "replay-batch", "--batch-file", str(batch_file)])
  r = subprocess.run(cmd, capture_output=True, text=True, cwd=REPO, env=env, timeout=timeout)
  if r.returncode != 0: raise RuntimeError(f"ncu rc={r.returncode}: {(r.stderr or r.stdout)[-800:]}")
  by_name = {e["func_name"]: e["transition_id"] for e in entries}
  out, seen = {}, {}
  for m in parse_ncu_csv_all(r.stdout):
    n = m["kernel_name"]
    seen[n] = seen.get(n, 0) + 1
    if n in by_name: out[by_name[n]] = m
  dup = {n for n, c in seen.items() if c > 1}       # a name profiled twice is ambiguous -> drop (falls back to replay-one)
  for n in dup: out.pop(by_name.get(n), None)
  return out, r.stdout

def profile_row(row: dict, corpus: Path, timeout: float = 600) -> dict:
  env = dict(os.environ, TINYRSI_GUARD_HELD="1")
  t0 = time.perf_counter()
  r = subprocess.run(ncu_cmd(row, corpus), capture_output=True, text=True, cwd=REPO, env=env, timeout=timeout)
  if r.returncode != 0: raise RuntimeError(f"ncu rc={r.returncode}: {(r.stderr or r.stdout)[-800:]}")
  res = parse_ncu_csv(r.stdout); res["wall_s"] = time.perf_counter() - t0
  if res["kernel_name"] != "test": raise RuntimeError(f"profiled wrong kernel {res['kernel_name']!r}")
  return res

# ---------------------------------------------------------------------------------------------------- lance (zero-copy)
def data_files_snapshot(uri: str) -> dict:
  d = Path(uri) / "data"
  return {f.name: (f.stat().st_size, f.stat().st_mtime_ns) for f in d.iterdir()} if d.is_dir() else {}

def write_ncu_columns(uri: str, results: dict) -> dict:
  """Add/replace the 6 ncu_* columns by transition_id with Lance merge (writes only new column files per fragment)."""
  import lance, pyarrow as pa
  ds = lance.dataset(uri)
  before = data_files_snapshot(uri); v0 = ds.version
  old_files = {f.fragment_id: [df.path for df in f.data_files()] for f in ds.get_fragments()}
  have = [n for n, _ in NCU_FIELDS if n in ds.schema.names]
  if have: ds.drop_columns(have); ds = lance.dataset(uri)       # metadata-only (re-enrichment)
  tids = ds.to_table(columns=["transition_id"]).column(0).to_pylist()
  cols = {n: [] for n, _ in NCU_FIELDS}
  for t in tids:
    r = results.get(t)
    ok = bool(r and r.get("ok"))
    cols["ncu_profiled"].append(ok)
    for k in ("ncu_dram_pct", "ncu_l2_hit_pct", "ncu_sm_occupancy", "ncu_sm_throughput_pct", "ncu_top_stall_reason"):
      cols[k].append(r.get(k) if ok else None)
  right = pa.table({"transition_id": pa.array(tids, pa.string()), **{n: pa.array(cols[n], t) for n, t in NCU_FIELDS}})
  ds.merge(right, left_on="transition_id")
  ds = lance.dataset(uri); after = data_files_snapshot(uri)
  new_files = {f.fragment_id: [df.path for df in f.data_files()] for f in ds.get_fragments()}
  untouched = all(before[f] == after.get(f) for f in before)
  kept_refs = all(set(old_files[fid]) <= set(new_files.get(fid, [])) for fid in old_files) if not have else None
  return {"version_before": v0, "version_after": ds.version, "data_files_before": len(before), "data_files_after": len(after),
          "new_data_files": len(set(after) - set(before)), "fragments": len(new_files),
          "existing_files_unchanged": untouched, "existing_fragment_data_files_still_referenced": kept_refs,
          "zero_copy": untouched and (kept_refs is not False)}

# ---------------------------------------------------------------------------------------------------- main
def acquire_guard(timeout_s: float):
  from scripts.gpu_guard import GpuGuard, GpuGuardError
  deadline = time.monotonic() + timeout_s
  while True:
    g = GpuGuard(timeout_s=max(0.0, deadline - time.monotonic()))
    try: g.__enter__(); return g
    except GpuGuardError:
      if time.monotonic() >= deadline: raise
      time.sleep(5)

def main(argv=None) -> int:
  import lance
  ap = argparse.ArgumentParser()
  ap.add_argument("--lance", required=True); ap.add_argument("--corpus", type=Path, required=True)
  ap.add_argument("--sample-frac", type=float, default=0.05); ap.add_argument("--seed", type=int, default=42)
  ap.add_argument("--max-samples", type=int, default=0); ap.add_argument("--checkpoint", type=Path)
  ap.add_argument("--lock-timeout", type=float, default=1800); ap.add_argument("--summary", type=Path)
  ap.add_argument("--dry-run", action="store_true", help="only print the sample")
  ap.add_argument("--batch-size", type=int, default=48, help="rows per ncu session (0 = legacy one ncu per row)")
  ap.add_argument("--workers", type=int, default=12, help="CPU compile workers (outside ncu)")
  ap.add_argument("--clock-control", default="none", choices=["none", "base"]); ap.add_argument("--replay-mode", default="kernel", choices=["kernel", "application"])
  ap.add_argument("--cache-control", default="all", choices=["all", "none"])
  ap.add_argument("--only-tids", type=Path, help="JSON list/dict of transition_ids to profile instead of the stratified sample")
  ap.add_argument("--max-exec-ms", type=float, default=25.0, help="exclude schedules slower than this before sampling (0 = off)")
  ap.add_argument("--no-merge", action="store_true", help="checkpoint only; do not write ncu_* columns to --lance")
  args = ap.parse_args(argv)
  NCU_OPTS.update(clock_control=args.clock_control, replay_mode=args.replay_mode, cache_control=args.cache_control)
  ckpt = args.checkpoint or Path(str(args.lance).rstrip("/") + ".ncu_ckpt.json")
  cols = ["transition_id", "kernel_hash", "model_family", "backend_mode", "valid", "log_speedup", "applied_opts_json", "exec_us_median"]
  rows = lance.dataset(args.lance).to_table(columns=cols).to_pylist()
  known = {k["kernel_hash"] for k in json.loads((args.corpus / "index.json").read_text())["kernels"]}
  rows = [r for r in rows if r["kernel_hash"] in known]
  if args.only_tids:
    want = list(json.loads(args.only_tids.read_text())); byid = {r["transition_id"]: r for r in rows}
    sample = [dict(byid[t], stratum="explicit") for t in want if t in byid]
  else: sample = stratified_sample(rows, args.sample_frac, args.seed, args.max_samples, args.max_exec_ms)
  if args.dry_run:
    print(json.dumps([{k: r[k] for k in ("transition_id", "model_family", "stratum", "log_speedup")} for r in sample])); return 0
  results = json.loads(ckpt.read_text()) if ckpt.exists() else {}
  todo = [r for r in sample if r["transition_id"] not in results]
  t0 = time.perf_counter(); guard_report = None; failures = []; guard_exit_note = None; batch_log = []
  def single(r, why=None):
    try:
      res = profile_row(r, args.corpus); res.update(ok=True, mode="single", **({"fallback_reason": why} if why else {}))
    except Exception as e:
      res = {"ok": False, "mode": "single", "error": f"{type(e).__name__}: {str(e)[:500]}", **({"fallback_reason": why} if why else {})}
      failures.append({"transition_id": r["transition_id"], **res})
    res.update(model_family=r["model_family"], stratum=r["stratum"], kernel_hash=r["kernel_hash"])
    results[r["transition_id"]] = res
  if todo:
    g = acquire_guard(args.lock_timeout)
    try:
      if args.batch_size <= 0:
        for r in todo:
          single(r); ckpt.write_text(json.dumps(results, indent=1))     # checkpoint after every sample
      else:
        todo = sorted(todo, key=lambda r: r["kernel_hash"])            # rows sharing a kernel -> same batch (one preopt sink)
        tmpdir = Path(tempfile.mkdtemp(prefix="ncu_batch_")); proc = None
        try:
          proc = start_compile(todo, args.corpus, tmpdir, args.batch_size, args.workers)
          for b in range(math.ceil(len(todo) / args.batch_size)):
            rows_b = todo[b * args.batch_size:(b + 1) * args.batch_size]; tb = time.perf_counter()
            bf = tmpdir / f"batch_{b:05d}.pkl"
            try:
              batch = wait_batch(bf.with_suffix(".json"), proc); t_c = time.perf_counter() - tb
              got, _ = profile_batch(bf, batch["entries"]) if batch["entries"] else ({}, "")
            except Exception as e:
              batch, got, t_c = {"entries": [], "errors": [{"error": f"{type(e).__name__}: {str(e)[:300]}"}]}, {}, 0.0
            dt = time.perf_counter() - tb
            fn = {e["transition_id"]: e["func_name"] for e in batch["entries"]}
            missing = []
            for r in rows_b:
              m = got.get(r["transition_id"])
              if m is not None:
                m.update(ok=True, mode="batch", batch=b, wall_s=dt / len(rows_b),
                         model_family=r["model_family"], stratum=r["stratum"], kernel_hash=r["kernel_hash"])
                results[r["transition_id"]] = m
              else: missing.append(r)
            for r in missing:                                           # never silently lose a row: single-row fallback
              single(r, why="compile_error" if r["transition_id"] not in fn else "missing_in_batch_csv")
            ckpt.write_text(json.dumps(results, indent=1))             # checkpoint after every batch
            batch_log.append({"batch": b, "n": len(rows_b), "batched_ok": len(rows_b) - len(missing), "fallback": len(missing),
                              "wait_compile_s": round(t_c, 3), "wall_s": round(time.perf_counter() - tb, 3),
                              "compile_errors": batch.get("errors", [])[:5]})
            print(json.dumps({"type": "batch_done", **batch_log[-1], "done": len(results)}), file=sys.stderr, flush=True)
        finally:
          if proc is not None and proc.poll() is None: proc.terminate(); proc.wait(30)
          shutil.rmtree(tmpdir, ignore_errors=True)
    finally:
      try: g.__exit__(None, None, None)
      except Exception as e: guard_exit_note = str(e)   # informational: no timing here (offline ncu counters only)
      guard_report = {k: g.report.get(k) for k in ("graphics_clock_drift_pct", "max_temp_c", "problems", "ok")}
  sel = {r["transition_id"]: results[r["transition_id"]] for r in sample if r["transition_id"] in results}
  zc = None if args.no_merge else write_ncu_columns(args.lance, sel)
  out = {"lance": args.lance, "sample_size": len(sample), "profiled_ok": sum(v.get("ok", False) for v in sel.values()),
         "resumed": len(sample) - len(todo), "failures": failures, "wall_s": time.perf_counter() - t0, "zero_copy": zc,
         "profiled_this_run": len(todo), "s_per_sample": (time.perf_counter() - t0) / len(todo) if todo else None,
         "batch_size": args.batch_size, "ncu_opts": dict(NCU_OPTS), "batches": batch_log,
         "n_fallback": sum(x["fallback"] for x in batch_log),
         "strata": {s: sum(v.get("stratum") == s for v in sel.values()) for s in ("fastest", "slowest", "random")},
         "guard": guard_report, "guard_exit_note": guard_exit_note, "checkpoint": str(ckpt), "metrics": {**BASE_METRICS, "stall": STALL_METRICS}}
  if args.summary: args.summary.write_text(json.dumps(out, indent=1, default=str))
  print(json.dumps(out, default=str))
  return 0 if out["profiled_ok"] == len(sample) and (zc is None or zc["zero_copy"]) else 1

if __name__ == "__main__":
  sys.exit(main())
