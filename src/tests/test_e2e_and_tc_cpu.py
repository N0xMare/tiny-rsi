"""CPU-only tests for eval/e2e_bench.py and eval/tc_fp64_check.py (Worker 6A). Never touches the GPU: every subprocess runs with
CUDA_VISIBLE_DEVICES="" and the helpers use DEV=NULL / DEV=CPU (+ an offline CUDARenderer for TC rendering)."""
from __future__ import annotations
import json, math, os, shutil, subprocess, sys
from pathlib import Path
import pytest

os.environ["CUDA_VISIBLE_DEVICES"] = ""
JEPA_LAB = Path(__file__).resolve().parents[1]
REPO = JEPA_LAB.parent
sys.path.insert(0, str(JEPA_LAB))
from eval import e2e_bench as EB          # noqa: E402
from eval import tc_fp64_check as TC      # noqa: E402

SEARCH_JSON = JEPA_LAB / "runs" / "phase2" / "search_ab2" / "search_bench_jepa_ab2_encoder_k4_cal.json"
TG_PY = REPO / "tinygrad-target" / ".venv" / "bin" / "python"
HAVE_TG = TG_PY.exists() and (JEPA_LAB / "data" / "phase1_corpus" / "index.json").exists()
USE_NIX = shutil.which("nix") is not None
CPU_ENV = dict(os.environ, CUDA_VISIBLE_DEVICES="")
CPU_ENV.pop("PYTHONPATH", None)
ATOL_EXCEEDING = {"b1f60e5498ad", "937c22ed200c", "93d5abd3e30a", "9947e010b9a1"}

def _run(args, timeout=900):
  cmd = [sys.executable, *map(str, args)] + ([] if USE_NIX else ["--no-nix"])
  return subprocess.run(cmd, cwd=str(REPO), env=CPU_ENV, capture_output=True, text=True, timeout=timeout)

# ---------------------------------------------------------------------------------------------- e2e: --summarize-verify
def _verify(tmp: Path, name: str, rows: list[dict], cmds=None) -> Path:
  p = tmp / name
  p.write_text(json.dumps({"branch": name, "patch_accepted": False, "gates": {"ood_perf": {"per_kernel": rows}}, "commands": cmds or []}))
  return p

def test_summarize_verify_time_weighted(tmp_path):
  rows = [{"kernel_hash": "a", "model_family": "llama", "base_us": 1000.0, "patch_us": 500.0, "valid": True},   # 2x on a long kernel
          {"kernel_hash": "b", "model_family": "llama", "base_us": 10.0, "patch_us": 20.0, "valid": True},     # 0.5x on a short one
          {"kernel_hash": "c", "model_family": "whisper", "base_us": 90.0, "patch_us": 100.0, "valid": True},
          {"kernel_hash": "d", "model_family": "moe_synth", "base_us": 50.0, "patch_us": 1.0, "valid": False},  # invalid -> excluded
          {"kernel_hash": "e", "model_family": "moe_synth", "base_us": None, "patch_us": 3.0}]                   # missing -> excluded
  cmds = [{"tag": "replay_base", "wall_s": 100.0}, {"tag": "replay_patch", "wall_s": 110.0}, {"tag": "perf_patch", "wall_s": 5.0}]
  p = _verify(tmp_path, "verify_p1.json", rows, cmds)
  s = EB.summarize_verify([p]); f = s["files"][0]
  assert f["n_valid"] == 3 and f["sum_base_us"] == 1100.0 and f["sum_patch_us"] == 620.0
  assert f["time_weighted_speedup"] == pytest.approx(1100.0 / 620.0)
  assert f["geomean_speedup"] == pytest.approx((2.0 * 0.5 * 0.9) ** (1 / 3))
  assert f["per_family"]["llama"]["time_weighted_speedup"] == pytest.approx(1010.0 / 520.0)
  assert f["compile"]["compile_s_base"] == 100.0 and f["compile"]["compile_overhead_pct"] == pytest.approx(10.0)
  assert "proxy" in f["compile"]["source"]

def test_summarize_verify_per_kernel_compile_and_pooled(tmp_path):
  r1 = [{"kernel_hash": "a", "base_us": 4.0, "patch_us": 2.0, "base_compile_s": 1.0, "patch_compile_s": 0.5}]
  r2 = [{"kernel_hash": "b", "base_us": 6.0, "patch_us": 8.0, "base_compile_s": 2.0, "patch_compile_s": 3.0}]
  s = EB.summarize_verify([_verify(tmp_path, "v1.json", r1), _verify(tmp_path, "v2.json", r2)])
  assert s["files"][0]["compile"]["source"] == "per_kernel_compile_s" and s["files"][0]["compile"]["compile_overhead_pct"] == pytest.approx(-50.0)
  assert s["files"][1]["time_weighted_speedup"] == pytest.approx(0.75)
  assert s["pooled"]["time_weighted_speedup"] == pytest.approx(10.0 / 10.0)

def test_summarize_verify_cli(tmp_path):
  p = _verify(tmp_path, "verify_cli.json", [{"kernel_hash": "a", "base_us": 3.0, "patch_us": 2.0}, {"kernel_hash": "b", "base_us": 1.0, "patch_us": 2.0}])
  out = tmp_path / "sum.json"
  r = subprocess.run([sys.executable, str(JEPA_LAB / "eval" / "e2e_bench.py"), "--summarize-verify", str(p), "--out-json", str(out)],
                     env=CPU_ENV, capture_output=True, text=True, timeout=60)
  assert r.returncode == 0, r.stderr
  assert json.loads(out.read_text())["files"][0]["time_weighted_speedup"] == pytest.approx(1.0)
  assert "time-weighted" in r.stdout and out.with_suffix(".md").exists()

# ---------------------------------------------------------------------------------------------- e2e: registry / numerics compare
def test_list_workloads_cli():
  r = subprocess.run([sys.executable, str(JEPA_LAB / "eval" / "e2e_bench.py"), "--list-workloads"], env=CPU_ENV, capture_output=True, text=True, timeout=60)
  assert r.returncode == 0, r.stderr
  d = json.loads(r.stdout)
  assert set(d["workloads"]) == {"llama_block_fwd", "llama_block_fwd_bwd", "whisper_block_fwd", "resnet_block_fwd", "moe_block_fwd"}
  assert {w["family"] for w in d["workloads"].values() if w["ood"]} == {"llama", "whisper", "moe_synth"}
  assert {"fp16", "bf16", "fp32"} <= set(d["dtypes"])

def test_parse_items_rejects_unknown():
  assert EB.parse_items(["moe_block_fwd"], ["fp16", "fp32"]) == [("moe_block_fwd", "fp16"), ("moe_block_fwd", "fp32")]
  with pytest.raises(SystemExit): EB.parse_items(["gpt5_block"], ["fp32"])
  with pytest.raises(SystemExit): EB.parse_items(["moe_block_fwd"], ["fp8"])

def test_compare_outputs_numpy(tmp_path):
  np = pytest.importorskip("numpy")
  def w(name, arr, dt):
    p = tmp_path / name; arr.tofile(p); return {"path": str(p), "dtype": dt, "shape": list(arr.shape)}
  b = np.linspace(-2, 2, 64, dtype=np.float32)
  base = {"0": [w("b0.bin", b, "f32")]}
  assert EB.compare_outputs(base, {"0": [w("p0.bin", b + 1e-5, "f32")]})["allclose"] is True
  bad = EB.compare_outputs(base, {"0": [w("p1.bin", b + 0.1, "f32")]})
  assert bad["allclose"] is False and bad["max_output_err"] == pytest.approx(0.1, rel=1e-4)
  nan = b.copy(); nan[3] = np.nan
  assert EB.compare_outputs(base, {"0": [w("p2.bin", nan, "f32")]})["allclose"] is False
  dt = EB.compare_outputs(base, {"0": [w("p3.bin", b.astype(np.float16), "f16")]})
  assert dt["dtype_match"] is False and dt["allclose"] is False
  bf = (b.view(np.uint32) >> 16).astype(np.uint16)          # bf16 bit pattern decode
  r = EB.compare_outputs({"0": [w("b4.bin", bf, "bf16")]}, {"0": [w("p4.bin", bf, "bf16")]})
  assert r["allclose"] is True and r["max_output_err"] == 0.0

def test_bench_row_validity():
  b = {"step_ms_median": 2.0, "step_ms_iqr": 0.1, "compile_s": 10.0, "out_dtypes": ["bf16"], "jit_replay_bitexact_vs_eager": True}
  p = dict(b, step_ms_median=1.6, compile_s=11.0)
  row = EB.bench_row("llama_block_fwd", "bf16", b, p, {"allclose": True, "dtype_match": True, "max_output_err": 0.01})
  assert row["valid"] and row["speedup_x"] == pytest.approx(1.25) and row["compile_overhead_pct"] == pytest.approx(10.0)
  assert not EB.bench_row("llama_block_fwd", "bf16", b, dict(p, drift_rejected=True), {"allclose": True, "dtype_match": True})["valid"]
  assert not EB.bench_row("llama_block_fwd", "bf16", b, dict(p, out_dtypes=["f32"]), {"allclose": True, "dtype_match": True})["valid"]
  assert "speedup_x" in EB.bench_markdown([row])

@pytest.mark.skipif(not HAVE_TG, reason="tinygrad-target venv / corpus not available")
def test_e2e_dry_run_builds_all_graphs(tmp_path):
  out = tmp_path / "dry.json"
  r = _run([JEPA_LAB / "eval" / "e2e_bench.py", "--dry-run", "--dtypes", "fp16", "fp32", "--work-dir", tmp_path / "w", "--out-json", out])
  assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
  d = json.loads(out.read_text()); items = d["trees"]["base"]["items"]
  assert d["ok"] and len(items) == 10 and "CUDA_VISIBLE_DEVICES=" in d["commands"][0]["cmd"] and "DEV=NULL" in d["commands"][0]["cmd"]
  for k, it in items.items():
    assert it["ok"] and it["n_kernels"] > 0 and it["out_dtypes"][0] == ("f16" if k.endswith("fp16") else "f32"), (k, it)
  fb = items["llama_block_fwd_bwd:fp16"]
  assert fb["n_outputs"] == fb["n_leaves"] + 1          # output + one gradient per leaf
  assert d["trees"]["base"]["tinygrad_file"].startswith(str(REPO / "tinygrad-target"))

# ---------------------------------------------------------------------------------------------- tc_fp64_check
@pytest.mark.skipif(not SEARCH_JSON.is_file(), reason="src/runs/phase2/search_ab2 artifact not present")
def test_tc_selection_real_search_json():
  d = json.loads(SEARCH_JSON.read_text())
  sel = TC.select_from_search(d)
  hs = {c["kernel_hash"][:12] for c in sel}
  tc_all = [k for k in d["kernels"] if k.get("tc_used")]
  assert hs == {k["kernel_hash"][:12] for k in tc_all if k["num_err_max"] > 0.05 or k["num_err_max"] > k["num_tol_atol"]}
  assert {c["kernel_hash"][:12] for c in sel if c["exceeds_atol"]} == ATOL_EXCEEDING      # the 4 rtol-only passes
  assert all(TC._has_tc(c["replay"]) for c in sel) and len(sel) == 8
  assert [c["num_err_max"] for c in sel] == sorted((c["num_err_max"] for c in sel), reverse=True)
  for c in sel:   # audited schedule = the timed TC candidate that set num_err_max
    k = next(k for k in d["kernels"] if k["kernel_hash"] == c["kernel_hash"])
    assert c["candidate_num_err"] == pytest.approx(k["num_err_max"])
  top = TC.select_from_search(d, top_n=2)
  assert [c["kernel_hash"][:12] for c in top] == ["b1f60e5498ad", "937c22ed200c"]
  assert all(c["kernel_hash"][:12] not in hs for c in TC.select_from_search(d, top_n=100)[8:])

def test_tc_selection_verify_json():
  d = {"gates": {"ood_perf": {"per_kernel": [
    {"kernel_hash": "aa", "model_family": "llama", "patch_us": 5.0, "patch_opts": [["TC", 0, {"t": [-1, 0, 1]}]]},
    {"kernel_hash": "bb", "model_family": "llama", "patch_us": 9.0, "patch_opts": [["SPLIT", 0, {"t": [4, {"ax": "UPCAST"}]}]]},
    {"kernel_hash": "cc", "model_family": "whisper", "patch_us": 7.0, "patch_opts": [["TC", 1, {"t": [-1, 2, 1]}], ["PADTO", 1, 32]]}]}}}
  assert [c["kernel_hash"] for c in TC.select_from_verify(d)] == ["cc", "aa"]
  assert [c["kernel_hash"] for c in TC.select_from_verify(d, top_n=1)] == ["cc"]

@pytest.mark.skipif(not SEARCH_JSON.is_file(), reason="src/runs/phase2/search_ab2 artifact not present")
def test_tc_list_cli():
  r = subprocess.run([sys.executable, str(JEPA_LAB / "eval" / "tc_fp64_check.py"), "--search-json", str(SEARCH_JSON), "--list"],
                     env=CPU_ENV, capture_output=True, text=True, timeout=60)
  assert r.returncode == 0, r.stderr
  assert {c["kernel_hash"][:12] for c in json.loads(r.stdout) if c["exceeds_atol"]} == ATOL_EXCEEDING

def test_err_stats_ulp_verdict():
  assert TC.ulp(1.0, "bf16") == 2.0 ** -7 and TC.ulp(1.0, "f16") == 2.0 ** -10 and TC.ulp(3.0, "f32") == 2.0 ** -22
  s = TC.err_stats([1.0, 2.0 + 2 ** -6, float("nan")], [1.0, 2.0, float("nan")], "bf16")
  assert s["max_abs"] == 2 ** -6 and s["max_ulp"] == pytest.approx(1.0) and s["nonfinite_mismatch"] == 0 and s["ref_max_abs"] == 2.0
  z = TC.err_stats([1e-30, 4.0], [0.0, 4.0], "bf16")            # exact-zero ref: ULP floor prevents a denormal blowup
  assert z["max_ulp"] < 1e-20
  assert TC.err_stats([float("inf")], [1.0], "f32")["nonfinite_mismatch"] == 1
  c = TC.closer_frac([1.0, 2.0, 3.0], [1.1, 2.0, 2.0], [1.0, 2.0, 3.1])
  assert c["frac_tc_closer"] == pytest.approx(2 / 3) and c["frac_tie"] == pytest.approx(1 / 3)
  good = {"nonfinite_mismatch": 0, "max_ulp": 3.0, "mean_abs": 0.01}; ref = {"nonfinite_mismatch": 0, "max_ulp": 8.0, "mean_abs": 0.02}
  v = TC.verdict(good, ref); assert v["verdict"] == "benign_rounding" and v["tc_closer_to_fp64"]
  assert TC.verdict({"nonfinite_mismatch": 0, "max_ulp": 40.0, "mean_abs": 1.0}, ref)["verdict"] == "suspect_bug"
  assert TC.verdict({"nonfinite_mismatch": 3, "max_ulp": 1.0, "mean_abs": 0.0}, ref)["verdict"] == "suspect_bug"

@pytest.mark.skipif(not HAVE_TG, reason="tinygrad-target venv / corpus not available")
def test_tc_dry_run_upcast_cpu(tmp_path):
  out = tmp_path / "tc_dry.json"
  r = _run([JEPA_LAB / "eval" / "tc_fp64_check.py", "--search-json", SEARCH_JSON, "--dry-run", "--kernels", "937c22ed200c", "--seeds", "0",
            "--work-dir", tmp_path / "w", "--out-json", out])
  assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
  d = json.loads(out.read_text())
  assert "CUDA_VISIBLE_DEVICES=" in d["command"]["cmd"] and d["ref_device"] == "CPU" and d["dry_run"]
  st = d["selftest"]
  assert st["ok"] and st["fp64_float_dtypes"] == ["f64"] and "bf16" in st["fp64acc_float_dtypes"]
  assert st["fp64_vs_exact"]["rel_max"] <= 1e-12 and st["noopt_bf16_vs_exact"]["max_abs"] > 0     # narrow kernel rounds, fp64 is exact
  (k,) = d["results"]
  assert k["ok"] and k["tc_used"] and k["tc_src_bytes"] > 0 and k["fp64_ast_float_dtypes"] == ["f64"] and k["ref_dtype"] == "f64"
  assert k["out_dtypes"] == ["bf16"] and 0 < k["err_noopt_vs_fp64"] < 0.05 * k["ref_max_abs"]
  # bf16 product rounding in the AST (MUL in bf16 before the f32 reduce) dominates the noopt error, not accumulation:
  assert k["agg"]["noopt_vs_fp64acc"]["max_abs"] <= k["agg"]["noopt_vs_fp64"]["max_abs"]
