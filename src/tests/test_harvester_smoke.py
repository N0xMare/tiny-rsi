"""End-to-end harvester smoke test (Worker 2B).
Run: nix develop . --command src/.venv/bin/python -m pytest -s src/tests/test_harvester_smoke.py
"""
import json, math, os, shutil, subprocess, sys, tempfile
from pathlib import Path
import pytest

JEPA_LAB = Path(__file__).resolve().parents[1]; REPO = JEPA_LAB.parent
ENV = JEPA_LAB / "envs/tinygrad_rsi"
LANCE = "/tmp/wave2b_smoke.lance"
RESULTS = {}

pytestmark = pytest.mark.skipif(
  os.environ.get("CUDA_VISIBLE_DEVICES", "") == ""
  or shutil.which("nix") is None
  or not (REPO / "tinygrad-target/.venv/bin/python").exists(),
  reason="live CUDA harvester smoke requires GPU, nix, and tinygrad-target/.venv",
)

@pytest.fixture(scope="module")
def corpus():
  d = Path(tempfile.mkdtemp(prefix="w2b_fixture_"))
  subprocess.run(["nix", "develop", str(REPO), "--command", str(REPO / "tinygrad-target/.venv/bin/python"), str(ENV / "tg_worker.py"),
                  "--mode", "make-fixture", "--out", str(d)], check=True, cwd=REPO, timeout=600)
  assert len(json.loads((d / "index.json").read_text())["kernels"]) == 4
  shutil.rmtree(LANCE, ignore_errors=True)
  yield d
  shutil.rmtree(d, ignore_errors=True); shutil.rmtree(LANCE, ignore_errors=True)

def _harvest(corpus, backend):
  r = subprocess.run([sys.executable, str(ENV / "harvester.py"), "--corpus", str(corpus), "--out", LANCE, "--backend", backend,
                      "--beam-width", "2", "--max-steps", "2", "--max-cands-per-step", "12", "--workers", "6", "--checkpoint-every", "2",
                      "--lock-timeout", "900"], capture_output=True, text=True, cwd=REPO, timeout=1800)
  assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
  return json.loads(r.stdout.strip().splitlines()[-1])

@pytest.mark.parametrize("backend", ["cuda", "ptx"])
def test_harvest_backend(corpus, backend):
  s = _harvest(corpus, backend); RESULTS[backend] = s
  assert s["kernels_done"] == 4 and not s["kernel_errors"]
  assert s["deadlock_count"] == 0 and s["gate_timeouts"] == 0
  assert s["l2_scrub_bytes"] == 96 * 1024 * 1024 and s["l2_scrubs"] > 0
  assert s["rows_written"] > 0 and s["guard"] is not None
  # resume: a second run skips everything already in Lance for this backend
  s2 = _harvest(corpus, backend)
  assert s2["kernels_skipped_resume"] == 4 and s2["kernels_done"] == 0

def test_lance_readback(corpus):
  import duckdb, lance
  tbl = lance.dataset(LANCE).to_table()
  con = duckdb.connect(); con.register("t", tbl)
  q = con.execute("""select backend_mode, count(*), sum(valid::int), sum(isnan(heuristic_us)::int),
                     sum((valid and not isfinite(num_err_max))::int), sum((valid and not isfinite(exec_us_median))::int),
                     count(distinct kernel_hash), min(gpu_clock_mhz), max(gpu_temp_c), median(exec_us_cv) filter (where valid),
                     median(compile_ms) from t group by 1 order by 1""").fetchall()
  modes = {r[0]: r for r in q}
  assert set(modes) == {"cuda_nvrtc", "cuda_ptx"}
  for m, r in modes.items():
    assert r[1] > 0 and r[2] > 0, r          # rows and valid rows
    assert r[3] == 0 and r[4] == 0 and r[5] == 0, r
    assert r[6] == 4 and r[7] > 0 and r[8] > 0, r   # guard telemetry recorded
  fam = con.execute("""select backend_mode, model_family, count(*), sum(valid::int),
                       sum((invalid_reason = 'numerical_mismatch')::int) from t group by 1, 2 order by 1, 2""").fetchall()
  for bm, f, n, v, nm in fam:
    assert v > 0, (bm, f, n, v, nm)                      # every family (incl. reduce_sum) has numerically verified candidates
    assert nm == 0, (bm, f, n, v, nm)                    # fixture kernels: zero numerical mismatches expected
  RESULTS["per_family"] = [list(r) for r in fam]
  # Wave 3: tc_used column present; PADTO actions harvested by default (BEAM_PADTO=1)
  assert "tc_used" in tbl.schema.names
  ops = dict(con.execute("select opt_action.op_name, count(*) from t group by 1").fetchall())
  assert ops.get("PADTO", 0) > 0, ops
  RESULTS["op_counts"] = ops
  a = json.loads(con.execute("select applied_opts_json from t where valid limit 1").fetchone()[0])
  assert a and "replay" in a[-1]
  RESULTS["readback"] = {m: dict(zip(["backend_mode", "rows", "valid", "nan_heur", "nonfinite_err", "nonfinite_exec", "kernels",
                                      "min_clock", "max_temp", "median_cv", "median_compile_ms"], r)) for m, r in modes.items()}
  Path("/tmp/wave2b_smoke_results.json").write_text(json.dumps(RESULTS, indent=1, default=str))

def test_padto_irregular():
  """Irregular matmul M=333, K=113, N=77: PADTO transitions must appear (op_name == 'PADTO') and verify numerically vs noopt."""
  import duckdb, lance, os, tempfile as tf
  d = Path(tf.mkdtemp(prefix="w3a_irr_")); out = "/tmp/w3a_padto_irregular.lance"; shutil.rmtree(out, ignore_errors=True)
  try:
    subprocess.run(["nix", "develop", str(REPO), "--command", str(REPO / "tinygrad-target/.venv/bin/python"), str(ENV / "tg_worker.py"),
                    "--mode", "make-fixture", "--out", str(d)], check=True, cwd=REPO, timeout=600, env=dict(os.environ, TINYRSI_FIXTURE="irregular"))
    r = subprocess.run([sys.executable, str(ENV / "harvester.py"), "--corpus", str(d), "--out", out, "--beam-width", "2", "--max-steps", "2",
                        "--max-cands-per-step", "48", "--lock-timeout", "900"], capture_output=True, text=True, cwd=REPO, timeout=1800)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    con = duckdb.connect(); con.register("t", lance.dataset(out).to_table())
    n_padto, n_padto_valid, n_mm = con.execute("""select count(*) filter (where opt_action.op_name = 'PADTO'),
        count(*) filter (where opt_action.op_name = 'PADTO' and valid), count(*) filter (where invalid_reason like 'numerical_mismatch%')
        from t""").fetchone()
    assert n_padto > 0 and n_padto_valid > 0 and n_mm == 0, (n_padto, n_padto_valid, n_mm)
    RESULTS["padto_irregular"] = {"padto_rows": n_padto, "padto_valid": n_padto_valid, "numerical_mismatch": n_mm}
    Path("/tmp/wave3a_padto_results.json").write_text(json.dumps(RESULTS["padto_irregular"]))
  finally:
    shutil.rmtree(d, ignore_errors=True); shutil.rmtree(out, ignore_errors=True)
