"""CPU-only tests for scripts/metal_transfer_runner.py (Worker V2-C-Metal). No GPU, no ssh, no tinygrad import.
  CUDA_VISIBLE_DEVICES="" src/.venv/bin/python -m pytest src/tests/test_metal_transfer_cpu.py -q"""
import json, math, os, subprocess, sys, textwrap
from pathlib import Path
import pytest

JL = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(JL / "scripts"))
import metal_transfer_runner as M  # noqa: E402

def test_module_import_is_stdlib_only():
  code = "import sys; sys.path.insert(0, %r); import metal_transfer_runner; print(sorted(m for m in ('torch','tinygrad','numpy','lance') if m in sys.modules))" % str(JL / "scripts")
  out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env={**os.environ, "CUDA_VISIBLE_DEVICES": ""}, check=True).stdout.strip()
  assert out == "[]"

def test_constants_honest():
  assert M.GPU_ID == "apple-m1-max-24c" and M.BACKEND_MODE == "metal"
  assert M.GPU_SPEC == [24.0, 24.0, 400.0, 10.4, 5.2, 32.0, 32.0, 7.0]
  assert M.L2_SCRUB_BYTES == 96 * 1024 * 1024
  assert {r[0] for r in M.RUNS} == {"jepa_ab2_encoder_k4_cal", "jepa_ab2_encoder_k4_nocal", "jepa_ab2_latent_k4_cal", "supervised_ab2_encoder_k4_cal"}
  assert M.SEARCH_KW == {"top_k": 4, "horizon": 6, "beam_width": 4, "cal_mode": "similarity", "sequential_anchor": True}
  a = M.build_parser().parse_args([])
  assert (a.repeats, a.warmup, a.beam_timeout_s, a.cand_timeout_s, a.scrub_mode) == (11, 2, 120.0, 15.0, "ordered")

def test_stats_median_iqr_cv():
  s = M.stats([1, 2, 3, 4, 5])
  assert s["median"] == 3 and s["q1"] == 2 and s["q3"] == 4 and s["iqr"] == 2
  assert math.isclose(s["cv_pct"], 100 * 1.5811388300841898 / 3)
  assert M.stats([])["n"] == 0 and M.stats([None, float("nan"), 2.0])["n"] == 1

@pytest.mark.skipif(not M.OOD60.is_file(), reason="src/runs/phase3/ood_transfer_60.json not present")
def test_select_kernels_deterministic_strata():
  ood = json.loads(M.OOD60.read_text())
  a60 = M.select_kernels(ood, "all60"); s30 = M.select_kernels(ood, "strat30"); e3 = M.select_kernels(ood, "estimate3")
  assert len(a60) == 60 and len(s30) == 30 and len(e3) == 3
  for fam in M.FAMILIES:
    fk = [k for k in ood["kernels"] if k["model_family"] == fam]
    assert [k["kernel_hash"] for k in s30 if k["model_family"] == fam] == [k["kernel_hash"] for k in fk[:10]]
  assert M.select_kernels(ood, "strat30") == s30
  with pytest.raises(ValueError): M.select_kernels(ood, "cherry")

@pytest.mark.skipif(not M.OOD60.is_file(), reason="src/runs/phase3/ood_transfer_60.json not present")
def test_transfer_kernels_are_test_ood_only():
  sp = json.loads(M.SPLITS.read_text()); test_ood = set(sp["splits"]["test_ood"])
  ood = json.loads(M.OOD60.read_text())
  assert all(k["kernel_hash"] in test_ood for k in ood["kernels"])
  assert all(sp["kernel_to_family"][k["kernel_hash"]] == k["model_family"] for k in ood["kernels"])

def test_paired_bootstrap_and_wilcoxon():
  d = [0.2, 0.3, 0.1, 0.25, 0.15, 0.22, 0.18, 0.3, 0.05, 0.12]
  b = M.paired_bootstrap(d, n_boot=2000, seed=42)
  assert math.isclose(b["ratio"], math.exp(sum(d) / len(d)))
  assert b["ci95"][0] <= b["ratio"] <= b["ci95"][1] and b["ci95"][0] > 1.0 and b["p_boot"] < 0.01
  assert M.paired_bootstrap(d, n_boot=2000, seed=42) == b
  sym = [0.1, -0.1, 0.2, -0.2, 0.05, -0.05]
  assert M.paired_bootstrap(sym, n_boot=2000)["p_boot"] > 0.5
  assert M.wilcoxon_p(d) < 0.01 and M.wilcoxon_p([0.0, 0.0]) is None

def _rec(kh, heur, best, slots, b4=None, wall=1.0, fam="llama"):
  return {"kernel_hash": kh, "model_family": fam, "heuristic_us": heur, "method_best_us": best, "speedup_vs_heuristic": heur / best,
          "beam4_best_us": b4 or heur, "beam4_valid": b4 is not None, "beam4_wall_s": 10.0, "method_wall_s": wall, "wall_time_fraction": wall / 10.0,
          "fallback_heuristic": best == heur, "valid": True,
          "timed": [{"valid": us is not None, "us": us, "reason": "" if us else "numerical_mismatch"} for us in slots]}

def test_compare_and_method_summary():
  J = {"a": _rec("a", 100, 50, [50, 120]), "b": _rec("b", 100, 80, [None, 80], b4=40), "c": _rec("c", 100, 100, [150, 200])}
  B = {"a": _rec("a", 100, 100, [110]), "b": _rec("b", 100, 40, [40], b4=40), "c": _rec("c", 100, 100, [101])}
  c = M.compare_paired(J, B, ["a", "b", "c"], lambda r: r["speedup_vs_heuristic"])
  assert (c["wins"], c["losses"], c["ties"]) == (1, 1, 1) and c["n"] == 3
  m = M.method_summary(J, ["a", "b", "c"])
  assert m["n_timed"] == 6 and math.isclose(m["bad_candidate_rate"], 4 / 6)      # 120, None, 150, 200 are bad
  assert m["slot0_n_valid"] == 2 and math.isclose(m["slot0_bad_rate"], 2 / 3)
  assert m["n_beam4_valid"] == 1 and math.isclose(m["pct_of_beam4"], 50.0)
  assert M.slot_speedup(J["a"], 0) == 2.0 and M.slot_speedup(J["b"], 0) is None and M.slot_speedup(J["a"], 5) is None

FAKE_HELPER = textwrap.dedent('''
  import json, sys, time
  print(json.dumps({"ready": True}), flush=True)
  for line in sys.stdin:
    r = json.loads(line); c = r.pop("cmd")
    if c == "quit": break
    if c == "set_tag": print(json.dumps({"ok": True, "tag": r["tag"]}), flush=True); continue
    if c == "load" and r["kh"] == "hang": time.sleep(60)
    if c == "load" and r["kh"] == "boom": print(json.dumps({"ok": False, "error": "RuntimeError: boom"}), flush=True); continue
    print(json.dumps({"ok": True, "kernel_hash": r.get("kh"), "heuristic_us": 1.0}), flush=True)
''')

def test_backend_timeout_kills_and_restarts(tmp_path):
  f = tmp_path / "fake_helper.py"; f.write_text(FAKE_HELPER)
  be = M.MetalBackend([sys.executable, str(f)], tag="t", stderr_path=str(tmp_path / "err.log"), timeouts={"load": 1.0, "ready": 10.0})
  assert be.load("k1")["heuristic_us"] == 1.0
  with pytest.raises(RuntimeError, match="boom"): be.load("boom")
  with pytest.raises(TimeoutError): be.load("hang")
  assert be.p is None and len(be.timeouts) == 1
  assert be.load("k2")["kernel_hash"] == "k2" and be.restarts == 1    # transparent restart
  be.close()

def _trace_row(**kw):
  r = {"transition_id": "t1", "kernel_hash": "k" * 64, "model_family": "llama", "backend_mode": "metal", "gpu_id": M.GPU_ID, "gpu_spec": M.GPU_SPEC,
       "step": 0, "uop_graph_t": "", "uop_graph_t1": "", "opt_action": {"op_enum": 1, "op_name": "SPLIT", "axis_idx": 0, "axis_type": 0, "is_reduce": False,
       "split_target_axis_type": 2, "split_top": False, "log_arg": 1.0, "raw_arg": "2"}, "applied_opts_json": "[]", "valid": True, "invalid_reason": "",
       "compile_ms": 1.0, "exec_us_median": 10.0, "exec_us_iqr": 1.0, "exec_us_cv": 0.05, "heuristic_us": 12.0, "log_speedup": math.log(1.2),
       "num_err_max": 0.0, "gpu_clock_mhz": None, "gpu_temp_c": None, "tc_used": False, "source": "search", "run_tag": "x", "wall_us_times": [20.0, 22.0],
       "ref_drift_pct": 1.0}
  r.update(kw); return r

def test_lance_isolated_metal_dataset(tmp_path, monkeypatch):
  pytest.importorskip("lance")
  p = tmp_path / "t.jsonl"; p.write_text("\n".join(json.dumps(_trace_row(transition_id=f"t{i}")) for i in range(3)) + "\n")
  rows = M.trace_rows_for_lance([p]); assert len(rows) == 3
  with pytest.raises(RuntimeError): M.write_metal_lance(rows, tmp_path / "x.lance")       # outside runs/v2/metal_transfer without override
  monkeypatch.setenv("METAL_LANCE_ANY_DIR", "1")
  s = M.write_metal_lance(rows, tmp_path / "x.lance")
  assert s["rows"] == 3 and s["backend_mode"] == "metal" and "exec_us_cv" in s["schema"] and "ref_drift_pct" in s["schema"]
  import lance
  t = lance.dataset(str(tmp_path / "x.lance")).to_table().to_pylist()
  assert {r["gpu_id"] for r in t} == {M.GPU_ID} and {r["backend_mode"] for r in t} == {"metal"}
  assert [round(x, 3) for x in t[0]["gpu_spec"]] == M.GPU_SPEC and math.isclose(t[0]["wall_us_median"], 21.0)
  sys.path.insert(0, str(JL / "envs" / "tinygrad_rsi"))
  from lance_schema import rows_to_table
  with pytest.raises(ValueError, match="backend_mode"): rows_to_table([_trace_row()])   # can never enter the CUDA traces.lance path
  bad = tmp_path / "bad.jsonl"; bad.write_text(json.dumps(_trace_row(gpu_id="GPU-xyz")) + "\n")
  with pytest.raises(ValueError): M.trace_rows_for_lance([bad])

def test_remote_sandbox_and_plan():
  R = M.remote_base_cls()("user@nowhere", Path("/tmp/none"), dry=True)
  pre = R.preamble()
  for k in ("XDG_CACHE_HOME=$B/cache", "TMPDIR=$B/tmp", "UV_CACHE_DIR=$B/uv-cache", "CUDA_VISIBLE_DEVICES="): assert k in pre
  assert "Library" not in pre and R.base.endswith("/tiny-rsi-metal")
  b = M.step_bodies(M.build_parser().parse_args(["--subset", "all60"]))
  assert set(b) >= {"provision", "estimate", "beam4", "search_jepa_ab2_encoder_k4_cal"}
  assert "venv-tg/bin/python" in b["beam4"] and "jepa-venv/bin/python" in b["search_supervised_ab2_encoder_k4_cal"]
  assert "--repeats 11 --warmup 2" in b["beam4"] and "kernels_all60.json" in b["beam4"]
  assert "test -z \"$(uv pip freeze --python $B/venv-tg/bin/python" in b["beam4"]       # tinygrad venv must stay zero-ML-deps
