"""ncu enricher smoke test (Worker 3A).
Run: nix develop . --command src/.venv/bin/python -m pytest -s src/tests/test_ncu_enricher.py
Copies phase0_traces.lance -> /tmp/ncu_smoke.lance, profiles 6 stratified samples with ncu (enricher holds the GpuGuard),
verifies counters via DuckDB and that the existing data files were not rewritten (zero-copy merge), then cleans up.
Worker 3D: the smoke run uses the default batched mode (compile-batch outside ncu + ONE ncu replay-batch session) and asserts
every row came from the batch (no replay-one fallback); unit tests cover multi-row CSV parsing, --max-exec-ms sampling filter
and the replay-batch guard check."""
import json, math, os, shutil, subprocess, sys
from pathlib import Path
import pytest

JEPA_LAB = Path(__file__).resolve().parents[1]; REPO = JEPA_LAB.parent
ENV = JEPA_LAB / "envs/tinygrad_rsi"
SRC, DST = JEPA_LAB / "data/phase0_traces.lance", Path("/tmp/ncu_smoke.lance")
STALLS = {"barrier", "branch_resolving", "dispatch_stall", "drain", "lg_throttle", "long_scoreboard", "math_pipe_throttle", "membar",
          "mio_throttle", "misc", "no_instruction", "not_selected", "short_scoreboard", "sleeping", "tex_throttle", "wait"}

def _files(d): return {f.name: (f.stat().st_size, f.stat().st_mtime_ns) for f in (d / "data").iterdir()}

@pytest.mark.skipif(
  os.environ.get("CUDA_VISIBLE_DEVICES", "") == ""
  or shutil.which("ncu") is None
  or not SRC.exists()
  or not (REPO / "tinygrad-target/.venv/bin/python").exists(),
  reason="live ncu smoke requires GPU, ncu, phase0_traces.lance, and tinygrad-target/.venv",
)
def test_ncu_enricher_smoke():
  import duckdb, lance
  shutil.rmtree(DST, ignore_errors=True); Path(str(DST) + ".ncu_ckpt.json").unlink(missing_ok=True)
  shutil.copytree(SRC, DST)
  try:
    before = _files(DST); n_rows = lance.dataset(str(DST)).count_rows()
    r = subprocess.run([sys.executable, str(ENV / "ncu_enricher.py"), "--lance", str(DST), "--corpus", str(JEPA_LAB / "data/phase0_corpus"),
                        "--max-samples", "6", "--seed", "42", "--sample-frac", "0.05"], capture_output=True, text=True, cwd=REPO, timeout=1800)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    s = json.loads(r.stdout.strip().splitlines()[-1])
    assert s["profiled_ok"] == 6 and not s["failures"], s
    assert s["batch_size"] == 48 and s["n_fallback"] == 0 and s["ncu_opts"]["clock_control"] == "none", s
    ck = json.loads(Path(str(DST) + ".ncu_ckpt.json").read_text())
    assert len(ck) == 6 and all(v["mode"] == "batch" and v["ok"] for v in ck.values()), ck
    after = _files(DST)
    assert all(after.get(f) == v for f, v in before.items()), "existing data files rewritten"
    assert s["zero_copy"]["zero_copy"] and s["zero_copy"]["existing_fragment_data_files_still_referenced"]
    tbl = lance.dataset(str(DST)).to_table()
    assert tbl.num_rows == n_rows
    con = duckdb.connect(); con.register("t", tbl)
    prof = con.execute("""select ncu_dram_pct, ncu_l2_hit_pct, ncu_sm_occupancy, ncu_sm_throughput_pct, ncu_top_stall_reason,
                          model_family from t where ncu_profiled""").fetchall()
    assert len(prof) == 6
    for d, l2, occ, smt, stall, fam in prof:
      for v in (d, l2, occ, smt): assert v is not None and math.isfinite(v) and v > 0, prof
      assert stall in STALLS, stall
    un = con.execute("""select count(*), count(ncu_dram_pct), count(ncu_top_stall_reason) from t where not ncu_profiled""").fetchone()
    assert un[0] == n_rows - 6 and un[1] == 0 and un[2] == 0
    assert len({p[5] for p in prof}) == 3                       # stratified across all model families
    Path("/tmp/ncu_smoke_results.json").write_text(json.dumps({"summary": s, "profiled": prof, "files_before": len(before),
                                                               "files_after": len(after)}, indent=1, default=str))
  finally:
    shutil.rmtree(DST, ignore_errors=True); Path(str(DST) + ".ncu_ckpt.json").unlink(missing_ok=True)


def _enricher():
  sys.path.insert(0, str(ENV)); import ncu_enricher; return ncu_enricher

def test_parse_ncu_csv_multi_row():
  ne = _enricher()
  names = ["Kernel Name", *ne.BASE_METRICS.values(), *ne.STALL_METRICS.values()]
  rows = [names, ["", *(["%"] * (len(names) - 1))]]
  for i in range(3):
    vals = [f"hzprof_{i:04d}", "10", "50", "30", "20", *["1"] * 16]; vals[1 + 4 + ne.STALL_REASONS.index("wait")] = str(5 + i)
    rows.append(vals)
  text = "==PROF== noise\n" + "\n".join(",".join(f'"{v}"' for v in r) for r in rows)
  out = ne.parse_ncu_csv_all(text)
  assert [o["kernel_name"] for o in out] == ["hzprof_0000", "hzprof_0001", "hzprof_0002"]
  assert all(o["ncu_top_stall_reason"] == "wait" and o["ncu_dram_pct"] == 10.0 for o in out)
  assert ne.parse_ncu_csv(text)["kernel_name"] == "hzprof_0000"

def test_max_exec_ms_filter():
  ne = _enricher()
  rows = [{"transition_id": f"t{i}", "model_family": f"f{i % 2}", "valid": True, "log_speedup": i / 10, "exec_us_median": 1e3 * i}
          for i in range(60)]
  sam = ne.stratified_sample(rows, 0.05, 0, max_exec_ms=25.0)
  assert sam and all(r["exec_us_median"] <= 25e3 for r in sam)
  assert {r["model_family"] for r in sam} == {"f0", "f1"} and {r["stratum"] for r in sam} == {"fastest", "slowest", "random"}
  assert any(r["exec_us_median"] > 25e3 for r in ne.stratified_sample(rows, 0.05, 0, max_exec_ms=0))

@pytest.mark.skipif(
  not (REPO / "tinygrad-target/.venv/bin/python").exists(),
  reason="tinygrad-target/.venv missing",
)
def test_replay_batch_requires_guard():
  env = {k: v for k, v in os.environ.items() if k != "TINYRSI_GUARD_HELD"}
  r = subprocess.run([str(REPO / "tinygrad-target/.venv/bin/python"), str(ENV / "tg_worker.py"), "--mode", "replay-batch",
                      "--batch-file", "/nonexistent.pkl"], capture_output=True, text=True, env=env, timeout=120)
  assert r.returncode == 4 and "TINYRSI_GUARD_HELD" in r.stdout
