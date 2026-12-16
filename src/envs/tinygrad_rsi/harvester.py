#!/usr/bin/env python3
"""Harvester orchestrator (Worker 2B). Runs in src/.venv; drives tg_worker.py in tinygrad-target/.venv via
`nix develop --command` (subprocess + JSONL only, no venv mixing) and appends transitions to Lance."""
from __future__ import annotations
import argparse, json, os, statistics, subprocess, sys, tempfile, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
JEPA_LAB = HERE.parents[1]; REPO = JEPA_LAB.parent
sys.path.insert(0, str(HERE))
from lance_schema import append_to_lance, existing_kernel_hashes  # noqa: E402

BACKEND_MODE = {"cuda": "cuda_nvrtc", "ptx": "cuda_ptx"}

def worker_cmd(args, out_jsonl: Path, skip_file: Path) -> list[str]:
  py = str(REPO / "tinygrad-target/.venv/bin/python")
  cmd = [py, str(HERE / "tg_worker.py"), "--mode", args.mode, "--corpus", str(args.corpus), "--out", str(out_jsonl),
         "--backend", args.backend, "--beam-width", str(args.beam_width), "--max-steps", str(args.max_steps),
         "--max-cands-per-step", str(args.max_cands_per_step), "--workers", str(args.workers), "--skip-hashes", str(skip_file),
         "--lock-timeout", str(args.lock_timeout), "--padto" if args.padto else "--no-padto"]
  if args.max_kernels: cmd += ["--max-kernels", str(args.max_kernels)]
  in_shell = os.environ.get("IN_NIX_SHELL") and os.environ.get("CUDA_PATH")
  return cmd if in_shell else ["nix", "develop", str(REPO), "--command", *cmd]

def main(argv=None) -> int:
  ap = argparse.ArgumentParser()
  ap.add_argument("--corpus", type=Path, required=True); ap.add_argument("--out", required=True)
  ap.add_argument("--backend", choices=["cuda", "ptx"], default="cuda"); ap.add_argument("--mode", choices=["beam"], default="beam")
  ap.add_argument("--beam-width", type=int, default=4); ap.add_argument("--max-steps", type=int, default=4)
  ap.add_argument("--max-cands-per-step", type=int, default=32); ap.add_argument("--workers", type=int, default=12)
  ap.add_argument("--padto", action=argparse.BooleanOptionalAction, default=True, help="harvest PADTO actions (BEAM_PADTO=1)")
  ap.add_argument("--checkpoint-every", type=int, default=10); ap.add_argument("--max-kernels", type=int, default=0)
  ap.add_argument("--lock-timeout", type=float, default=600); ap.add_argument("--summary", type=Path)
  ap.add_argument("--keep-jsonl", type=Path, help="copy of the raw worker stream")
  args = ap.parse_args(argv)
  bm = BACKEND_MODE[args.backend]
  done = existing_kernel_hashes(args.out, bm)               # checkpoint / resume
  tmp = Path(tempfile.mkdtemp(prefix="harvest_"))
  skip_file, out_jsonl = tmp / "skip.json", args.keep_jsonl or (tmp / "stream.jsonl")
  skip_file.write_text(json.dumps(sorted(done))); out_jsonl.write_text("")
  t0 = time.perf_counter()
  env = dict(os.environ, BEAM_PADTO="1" if args.padto else "0")
  proc = subprocess.Popen(worker_cmd(args, out_jsonl, skip_file), stdout=open(tmp / "worker.log", "w"), stderr=subprocess.STDOUT, cwd=REPO, env=env)
  pending, kernel_buf, kd, written, gpu_info, summary, errors = [], 0, [], 0, None, None, []
  ops, reasons, n_tc = {}, {}, 0
  def flush():
    nonlocal pending, written, kernel_buf
    written += append_to_lance(args.out, pending); pending, kernel_buf = [], 0
  with open(out_jsonl) as fh:
    buf = ""
    while True:
      chunk = fh.readline()
      if not chunk:
        if proc.poll() is not None:
          rest = fh.read()
          if not rest: break
          chunk = rest
        else: time.sleep(0.2); continue
      buf += chunk
      if not buf.endswith("\n"): continue
      for line in buf.splitlines():
        if not line.strip(): continue
        r = json.loads(line); t = r.pop("type")
        if t == "transition":
          pending.append(r); on = (r.get("opt_action") or {}).get("op_name"); ops[on] = ops.get(on, 0) + 1
          n_tc += bool(r.get("tc_used")); rs = (r.get("invalid_reason") or "").split(":")[0]
          if rs: reasons[rs] = reasons.get(rs, 0) + 1
        elif t == "kernel_done":
          kd.append(r); kernel_buf += 1
          if kernel_buf >= args.checkpoint_every: flush()
        elif t == "gpu_info": gpu_info = r
        elif t == "kernel_error": errors.append(r)
        elif t == "summary": summary = r
      buf = ""
  flush()
  wall = time.perf_counter() - t0
  ncomp = [c for k in kd for c in k["compile_ms"]]
  n_tr = sum(k["n_transitions"] for k in kd); n_val = sum(k["n_valid"] for k in kd)
  sp = [k["best_log_speedup"] for k in kd if k["best_log_speedup"] is not None]
  out = {"backend_mode": bm, "out": args.out, "returncode": proc.returncode, "wall_s": wall, "kernels_done": len(kd),
         "kernels_skipped_resume": len(done), "kernel_errors": errors, "rows_written": written, "transitions": n_tr,
         "throughput_transitions_per_s": n_tr / wall if wall else None, "valid_rate": n_val / n_tr if n_tr else None,
         "compile_ms_median": statistics.median(ncomp) if ncomp else None,
         "best_log_speedup": {"median": statistics.median(sp), "min": min(sp), "max": max(sp)} if sp else None,
         "clock_drift_rejections": sum(bool(k["drift_rejected"]) for k in kd),
         "deadlock_count": (summary or {}).get("worker_hangs", None), "pool_recycles": (summary or {}).get("pool_recycles"),
         "gate_timeouts": (summary or {}).get("gate_timeouts"), "l2_scrub_bytes": (summary or {}).get("l2_scrub_bytes"),
         "l2_scrubs": (summary or {}).get("l2_scrubs"), "guard": (summary or {}).get("guard"), "guard_error": (summary or {}).get("guard_error"),
         "op_counts": ops, "tc_used_rows": n_tc, "invalid_reasons": reasons, "padto": args.padto, "reference": "noopt",
         "heuristic_not_ok": sum(not k.get("heuristic_ok", True) for k in kd), "attempts": [k.get("attempts") for k in kd],
         "gpu_spec": (gpu_info or {}).get("gpu_spec"), "gpu_info": (gpu_info or {}).get("info"), "worker_log": str(tmp / "worker.log")}
  if args.summary: args.summary.parent.mkdir(parents=True, exist_ok=True); args.summary.write_text(json.dumps(out, indent=1, default=str))
  print(json.dumps(out, default=str))
  return 0 if proc.returncode == 0 and summary is not None else 1

if __name__ == "__main__":
  sys.exit(main())
