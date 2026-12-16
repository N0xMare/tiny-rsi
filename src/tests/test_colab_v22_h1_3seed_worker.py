"""CPU-only tests for scripts/colab_v22_h1_3seed_worker.py (no GPU, no network, no HF token needed)."""
import hashlib, importlib.util, json, math, os, statistics, subprocess, sys
from pathlib import Path

import pytest

JL = Path(__file__).resolve().parents[1]
SCRIPT = JL / "scripts" / "colab_v22_h1_3seed_worker.py"
spec = importlib.util.spec_from_file_location("colab_v22_h1_3seed_worker", SCRIPT)
W = importlib.util.module_from_spec(spec); spec.loader.exec_module(W)

CELL_ORDER = ["b2_scratch", "b2_sigreg", "jepa_noinvdyn", "jepa_nosigreg", "jepa_scratch"]
EXPECTED = [f"{c}_s{s}_enc_k4_cal" for s in (42, 43, 44) for c in CELL_ORDER]
CKPT_MODEL = {"b2_scratch": "B2_AB2_scratch", "b2_sigreg": "B2_AB2_SIGReg", "jepa_noinvdyn": "JEPA_noInvDyn",
              "jepa_nosigreg": "JEPA_noSIGReg", "jepa_scratch": "JEPA_scratch"}
BUCKET = "hf://buckets/test-org/tiny-rsi-traces"


def run_cli(*args, env_extra=None, check=True):
  env = {k: v for k, v in os.environ.items() if k not in ("HF_TOKEN", "TINY_RSI_HF_BUCKET")}
  env.update(env_extra or {}); env["CUDA_VISIBLE_DEVICES"] = ""
  r = subprocess.run([sys.executable, str(SCRIPT), *args], capture_output=True, text=True, env=env, timeout=60)
  if check: assert r.returncode == 0, r.stderr
  return r


def plan(*args, **kw):
  return json.loads(run_cli("--plan-only", *args, **kw).stdout)


def _arg(cmd, flag):
  return cmd[cmd.index(flag) + 1]


# ---------------------------------------------------------------------------------------------------- plan-only
@pytest.mark.parametrize("tag", ["l4", "a100"])
def test_plan_only_15_interleaved(tag):
  root = "/tmp/tiny-rsi-test"
  p = plan("--gpu-tag", tag, "--bucket", BUCKET, "--root", root)
  names = [r["name"] for r in p["runs"]]
  assert p["plan_only"] and p["gpu_tag"] == tag and p["n_runs"] == 15 and len(names) == 15
  assert names == EXPECTED                                       # exact interleaved seed ordering
  assert len(set(names)) == 15                                   # zero duplicates
  assert [r["seed"] for r in p["runs"]] == [42] * 5 + [43] * 5 + [44] * 5
  assert p["upload_to"] == f"{BUCKET}/v22/h1_3seed_live/{tag}/"
  assert p["beam4_cache_source"] == f"{BUCKET}/phase3/{tag}/beam4_cache_{tag}.json"
  assert p["beam4_cache"] == f"{root}/out/{tag}/beam4_cache_{tag}.json"
  assert p["bundle"] == f"{BUCKET}/v21/live_transfer_bundle/live_transfer_bundle.tar.gz"
  assert p["checkpoints_manifest"] == f"{BUCKET}/v22/h1_3seed_ckpts/ckpts_manifest.json"
  assert p["expected_sm_count"] == {"l4": 58, "a100": 108}[tag]
  assert p["token_present"] is False
  for r in p["runs"]:
    cmd = r["cmd"]
    ck = f"best_{CKPT_MODEL[r['cell']]}_f1_s{r['seed']}.pt"
    assert r["name"] == f"{r['cell']}_s{r['seed']}_enc_k4_cal"
    assert _arg(cmd, "--beam4-cache") == f"{root}/out/{tag}/beam4_cache_{tag}.json"
    assert _arg(cmd, "--checkpoint") == f"{root}/src/runs/v22/h1_3seed_ckpts/{ck}"
    assert r["checkpoint_source"] == f"{BUCKET}/v22/h1_3seed_ckpts/{ck}"
    assert _arg(cmd, "--mode") == "encoder_score" and _arg(cmd, "--top-k") == "4"
    assert _arg(cmd, "--horizon") == "6" and _arg(cmd, "--beam-width") == "4" and _arg(cmd, "--cal-mode") == "similarity"
    assert {"--calibrate", "--sequential-anchor", "--no-nix"} <= set(cmd)
    assert _arg(cmd, "--kernels") == f"{root}/work/transfer_kernels_60.json"
    assert _arg(cmd, "--method") == r["name"] and _arg(cmd, "--out-file") == f"search_bench_{r['name']}.json"
    assert _arg(cmd, "--out-dir") == f"{root}/out/{tag}"
    assert "--selective-mode" not in cmd and "--val-lance" not in cmd
  assert len({r["checkpoint"] for r in p["runs"]}) == 15
  assert f"colab_summary_v22_h1_3seed_{tag}.json" in p["outputs"]
  assert p["budget_min"] == {"total": 270.0, "upload_reserve": 10.0, "min_run_s": 300.0}


def test_plan_bucket_default_from_env():
  assert plan("--gpu-tag", "l4")["bucket"] == "hf://buckets/your-org/tiny-rsi-traces"
  p = plan("--gpu-tag", "l4", env_extra={"TINY_RSI_HF_BUCKET": "hf://buckets/env-org/b"})
  assert p["bucket"] == "hf://buckets/env-org/b" and p["upload_to"] == "hf://buckets/env-org/b/v22/h1_3seed_live/l4/"
  p = plan("--gpu-tag", "l4", "--bucket", BUCKET, env_extra={"TINY_RSI_HF_BUCKET": "hf://buckets/env-org/b"})
  assert p["bucket"] == BUCKET                                   # --bucket overrides the env default


def test_gpu_tag_required_and_restricted():
  assert run_cli("--plan-only", check=False).returncode != 0
  assert run_cli("--plan-only", "--gpu-tag", "t4", check=False).returncode != 0
  assert run_cli("--plan-only", "--gpu-tag", "h100", check=False).returncode != 0


def test_token_redacted_in_plan():
  tok = "hf_" + "Z" * 34
  r = run_cli("--plan-only", "--gpu-tag", "a100", "--bucket", BUCKET, env_extra={"HF_TOKEN": tok})
  assert tok not in r.stdout and tok not in r.stderr and json.loads(r.stdout)["token_present"] is True


def test_scrub_and_redact():
  dummy = "hf_" + "secretsecret" + "secretsecret1234"  # concatenated synthetic dummy: no literal token in source
  W.add_secret(dummy)
  assert "secretsecret" not in W.scrub(f"x {dummy} y")
  assert W.scrub("tok=hf_" + "a" * 30) == "tok=***"
  assert W.redact({"a": [dummy, 3, None]}) == {"a": ["***", 3, None]}


# ---------------------------------------------------------------------------------------------------- --only
def test_only_filter_keeps_plan_order():
  sel = ["jepa_scratch_s44_enc_k4_cal", "b2_scratch_s42_enc_k4_cal", "jepa_noinvdyn_s43_enc_k4_cal"]
  p = plan("--gpu-tag", "l4", "--bucket", BUCKET, "--only", ",".join(sel))
  assert [r["name"] for r in p["runs"]] == ["b2_scratch_s42_enc_k4_cal", "jepa_noinvdyn_s43_enc_k4_cal", "jepa_scratch_s44_enc_k4_cal"]
  assert p["n_runs"] == 3
  p = plan("--gpu-tag", "a100", "--only", " b2_sigreg_s43_enc_k4_cal , ")
  assert [r["name"] for r in p["runs"]] == ["b2_sigreg_s43_enc_k4_cal"]


def test_only_unknown_rejected():
  r = run_cli("--plan-only", "--gpu-tag", "l4", "--only", "b2_scratch_s45_enc_k4_cal", check=False)
  assert r.returncode != 0 and "unknown run" in (r.stderr + r.stdout)


def test_build_runs_in_process():
  a = W.build_parser().parse_args(["--gpu-tag", "l4", "--bucket", BUCKET])
  runs = W.build_runs(a, Path("/r"), "l4")
  assert [x["name"] for x in runs] == EXPECTED
  assert [W.parse_run(n) for n in EXPECTED] == [(c, s) for s in (42, 43, 44) for c in CELL_ORDER]
  assert W.parse_run("v2b_ms_s42_latent_k4_cal") is None and W.parse_run("foo_s42_enc_k4_cal") is None


# ---------------------------------------------------------------------------------------------------- aggregation
def _kernel(kh, heur, method, beam4, mwall, bwall, cand_us, reasons=None, valid=True):
  reasons = reasons or [""] * len(cand_us)
  return {"kernel_hash": kh, "heuristic_us": heur, "method_best_us": method, "beam4_best_us": beam4, "beam4_valid": beam4 is not None,
          "method_wall_s": mwall, "beam4_wall_s": bwall, "speedup_vs_heuristic": heur / method, "valid": valid,
          "fallback_heuristic": method == heur, "tc_used": False,
          "timed": [{"us": u, "reason": r, "valid": not r} for u, r in zip(cand_us, reasons)]}


def _doc(name, kernels):
  return {"method": name, "mode": "encoder_score", "top_k": 4, "calibrated": True, "checkpoint_sha256": "ab" * 32, "kernels": kernels}


def _synthetic(n_kernels=60):
  """Cell-specific, seed-dependent fixtures with exactly known bad counts / speedups."""
  docs, truth = {}, {}
  for ci, cell in enumerate(CELL_ORDER):
    for seed in (42, 43, 44):
      nb = ci + (seed - 42)                       # number of bad kernels in this run (1 bad candidate each)
      ks = []
      for j in range(n_kernels):
        sp = 1.0 + 0.1 * ci + 0.01 * (seed - 42) + 0.001 * j
        heur = 10.0; method = heur / sp
        cands = [method, (method + heur) / 2, heur * 1.5 if j < nb else heur * 0.99, None]
        reasons = ["", "", "", "compile error"]
        ks.append(_kernel(f"{j:064x}", heur, method, heur / 2.0, 1.0 + ci, 10.0, cands, reasons))
      name = f"{cell}_s{seed}_enc_k4_cal"
      docs[name] = _doc(name, ks)
      truth[name] = {"bad": nb, "numok": 3 * n_kernels,
                     "gm": math.exp(statistics.fmean(math.log(1.0 + 0.1 * ci + 0.01 * (seed - 42) + 0.001 * j) for j in range(n_kernels)))}
  return docs, truth


def test_kernel_bad_gate3_definition():
  k = _kernel("0" * 64, 10.0, 8.0, 5.0, 1, 2, [8.0, 12.0, 15.0, 11.0, None], ["", "", "numerical mismatch", "clock_drift:4%", ""])
  assert W.kernel_bad(k) == (2, 3, 5)               # 12 (bad), clock-drift 11 (bad, finite), numerical excluded, None not timed-ok


def test_run_metrics_synthetic():
  docs, truth = _synthetic()
  name = "jepa_nosigreg_s43_enc_k4_cal"
  m = W.run_metrics(docs[name], {"median_clock_mhz": 1500.0, "max_temp_c": 71.0, "n_samples": 9}, 812.5)
  assert m["valid_n"] == 60 and m["n_kernels"] == 60 and m["errors"] == 0
  assert m["bad_cand_count"] == truth[name]["bad"] == 4 and m["bad_cand_denominator"] == 180
  assert m["bad_cand_rate"] == pytest.approx(4 / 180)
  assert m["geomean_speedup_vs_heuristic"] == pytest.approx(truth[name]["gm"])
  # pct_of_beam4 = 100 * gmean(beam4/method) = 100 * gmean(sp / 2)
  assert m["pct_of_beam4"] == pytest.approx(100 * truth[name]["gm"] / 2)
  assert m["total_search_s"] == pytest.approx(60 * 4.0) and m["wall_ratio_vs_beam4"] == pytest.approx(240 / 600)
  assert m["median_clock_mhz"] == 1500.0 and m["max_temp_c"] == 71.0 and m["run_wall_s"] == 812.5


def test_cell_mean_std_and_pooled_180():
  docs, truth = _synthetic()
  tel = {n: {"median_clock_mhz": 1400.0 + i, "max_temp_c": 60.0 + i, "n_samples": 3} for i, n in enumerate(EXPECTED)}
  agg = W.aggregate(docs, tel)
  assert agg["n_runs"] == 15 and list(agg["runs"]) == EXPECTED
  for ci, cell in enumerate(CELL_ORDER):
    c = agg["cells"][cell]
    assert c["complete"] and c["seeds"] == [42, 43, 44]
    rates = [truth[f"{cell}_s{s}_enc_k4_cal"]["bad"] / 180 for s in (42, 43, 44)]
    assert c["bad_cand_rate"]["mean"] == pytest.approx(statistics.fmean(rates))
    assert c["bad_cand_rate"]["std"] == pytest.approx(statistics.stdev(rates))       # sample std (ddof=1)
    assert c["bad_cand_rate"]["std"] == pytest.approx(1 / 180)                        # bad counts ci, ci+1, ci+2
    assert c["bad_cand_count"]["mean"] == pytest.approx(ci + 1) and c["bad_cand_count"]["n"] == 3
    gms = [truth[f"{cell}_s{s}_enc_k4_cal"]["gm"] for s in (42, 43, 44)]
    assert c["geomean_speedup_vs_heuristic"]["mean"] == pytest.approx(statistics.fmean(gms))
    assert c["geomean_speedup_vs_heuristic"]["std"] == pytest.approx(statistics.stdev(gms))
    assert c["valid_n"] == {"mean": 60.0, "std": 0.0, "n": 3, "values": {"42": 60, "43": 60, "44": 60}}
    assert c["median_clock_mhz"]["values"]["43"] == 1400.0 + EXPECTED.index(f"{cell}_s43_enc_k4_cal")
    p = agg["pooled"][cell]
    assert p["n_pairs"] == 180 and p["pairs_expected"] == 180 and p["complete"] and p["seeds"] == [42, 43, 44]
    bad = sum(truth[f"{cell}_s{s}_enc_k4_cal"]["bad"] for s in (42, 43, 44))
    assert p["bad_cand_count"] == bad == 3 * ci + 3 and p["bad_cand_denominator"] == 540
    assert p["bad_cand_rate"] == pytest.approx(bad / 540)                             # pooled, not mean of rates
    assert p["geomean_speedup_vs_heuristic"] == pytest.approx(math.exp(statistics.fmean(math.log(g) for g in gms)), rel=1e-3)
    assert p["wall_ratio_vs_beam4"] == pytest.approx((1.0 + ci) / 10.0)
  comps = agg["comparisons"]
  assert len(comps) == 10 and sum(v["primary"] for v in comps.values()) == 4
  assert {"jepa_scratch__vs__b2_scratch", "jepa_noinvdyn__vs__jepa_scratch", "jepa_nosigreg__vs__jepa_scratch",
          "b2_sigreg__vs__b2_scratch"} <= {k for k, v in comps.items() if v["primary"]}
  c = comps["jepa_scratch__vs__b2_scratch"]
  assert c["n_pairs"] == 180 and c["wins_a"] == 180 and c["losses_a"] == 0
  assert c["geomean_ratio_a_over_b"] > 1
  assert c["fisher_bad_cand"]["table"] == [[15, 525], [3, 537]]
  try:
    import scipy.stats as st
    assert c["fisher_bad_cand"]["p"] == pytest.approx(st.fisher_exact([[15, 525], [3, 537]])[1], rel=1e-9)
    assert c["wilcoxon_log_speedup"]["p"] is not None and c["wilcoxon_log_speedup"]["p"] < 1e-10
  except ImportError:
    pass


def test_partial_cells_and_pooled_incomplete():
  docs, _ = _synthetic()
  part = {k: v for k, v in docs.items() if k.endswith("s42_enc_k4_cal") or k == "b2_scratch_s43_enc_k4_cal"}
  agg = W.aggregate(part)
  assert agg["cells"]["b2_scratch"]["n_seeds"] == 2 and not agg["cells"]["b2_scratch"]["complete"]
  assert agg["cells"]["jepa_scratch"]["bad_cand_rate"]["std"] is None                # one seed -> no std
  assert agg["pooled"]["b2_scratch"]["n_pairs"] == 120 and not agg["pooled"]["b2_scratch"]["complete"]
  assert W.aggregate({})["n_runs"] == 0


@pytest.mark.parametrize("t", [(3, 1, 1, 3), (0, 5, 5, 0), (10, 90, 2, 98), (15, 525, 3, 537), (0, 0, 1, 9)])
def test_fisher_exact_matches_scipy(t):
  st = pytest.importorskip("scipy.stats")
  r = W.fisher_exact_2x2(*t)
  assert r["p"] == pytest.approx(st.fisher_exact([[t[0], t[1]], [t[2], t[3]]])[1], rel=1e-9, abs=1e-12)


# ---------------------------------------------------------------------------------------------------- resume / checkpoints
def test_complete_result(tmp_path):
  docs, _ = _synthetic()
  name = "b2_sigreg_s44_enc_k4_cal"; d = docs[name]
  ks = [k["kernel_hash"] for k in d["kernels"]]
  spec = {"name": name, "mode": "encoder_score", "top_k": 4}
  p = tmp_path / "r.json"; p.write_text(json.dumps(d))
  assert W.complete_result(p, spec, ks, "ab" * 32)
  assert not W.complete_result(p, spec, ks, "cd" * 32)                               # wrong checkpoint
  assert not W.complete_result(p, {**spec, "name": "x"}, ks, "ab" * 32)
  p.write_text(json.dumps({**d, "kernels": d["kernels"][:59]}))
  assert not W.complete_result(p, spec, ks, "ab" * 32)                               # 59 kernels
  p.write_text(json.dumps({**d, "errors": [{"kernel_hash": ks[0]}]}))
  assert not W.complete_result(p, spec, ks, "ab" * 32)
  p.write_text("{not json")
  assert not W.complete_result(p, spec, ks, "ab" * 32)
  assert not W.complete_result(tmp_path / "missing.json", spec, ks, "ab" * 32)


def test_verify_checkpoints(tmp_path):
  names = [f"best_{CKPT_MODEL[c]}_f1_s{s}.pt" for s in (42, 43, 44) for c in CELL_ORDER]
  files = {}
  for n in names:
    (tmp_path / n).write_bytes(n.encode())
    files[n] = {"sha256": hashlib.sha256(n.encode()).hexdigest(), "sm120_only": True}
  man = {"all_sm120_only": True, "files": files}
  v = W.verify_checkpoints(man, tmp_path, names)
  assert v["ok"] and len(v["files"]) == 15
  (tmp_path / names[3]).write_bytes(b"tampered")
  v = W.verify_checkpoints(man, tmp_path, names)
  assert not v["ok"] and any(names[3] in x for x in v["problems"])
  assert not W.verify_checkpoints({**man, "all_sm120_only": False}, tmp_path, names[:1])["ok"]
  assert not W.verify_checkpoints(man, tmp_path, ["best_unknown.pt"])["ok"]


def test_ckpt_names_match_local_manifest():
  """The worker's checkpoint file names are exactly the 15 files staged + synced (when the local staging manifest exists)."""
  m = JL / "runs" / "v22" / "h1_3seed_ckpts_staging" / "ckpts_manifest.json"
  names = sorted(W.ckpt_name(c, s) for _, c, s in W.all_specs())
  assert len(set(names)) == 15
  if m.exists():
    man = json.loads(m.read_text())
    assert sorted(man["files"]) == names and man["all_sm120_only"]


def test_beam4_coverage_digest(tmp_path):
  ks = [f"{i:064x}" for i in range(3)]
  c = tmp_path / "c.json"; c.write_text(json.dumps({k: {"valid": True, "us": 1.0} for k in ks}))
  a = W.beam4_coverage(c, ks)
  c.write_text(json.dumps({k: {"us": 1.0, "valid": True} for k in reversed(ks)}, indent=2))
  b = W.beam4_coverage(c, ks)
  assert a["covered"] == 3 and a["valid"] == 3 and a["entries_digest"] == b["entries_digest"] and a["sha256"] != b["sha256"]


def test_telemetry_stats():
  s = W.telemetry_stats([{"sm_mhz": 1500.0, "temp_c": 60.0}, {"sm_mhz": 1400.0, "temp_c": 70.0}, {"sm_mhz": None, "temp_c": 65.0}])
  assert s["median_clock_mhz"] == 1450.0 and s["max_temp_c"] == 70.0 and s["n_samples"] == 3


# ---------------------------------------------------------------------------------------------------- hygiene
def test_source_hygiene():
  import re
  src = SCRIPT.read_text()
  assert not re.search(r"/(?:home|Users)/[A-Za-z0-9_.-]+/", src)                     # no local user paths
  assert all(org in ("your-org", "<org>", "<owner>") for org in re.findall(r"hf://buckets/([^/]+)/", src))  # placeholder bucket only
  assert 'os.environ.get("TINY_RSI_HF_BUCKET", "hf://buckets/your-org/tiny-rsi-traces")' in src
  assert "import torch" not in src.split("def smoke_checkpoints")[0]                 # controller torch only inside the jepa venv child
  assert '"torch", "numpy", "jax"' in src                                            # tinygrad venv zero-ML-deps guard
  assert 'run_env.pop("HF_TOKEN", None)' in src                                      # GPU children never see the token
  assert "AMD=1" not in src and "NV=1" not in src and "CUDA=1" not in src


def test_live_run_refuses_without_gpu_or_token():
  r = run_cli("--gpu-tag", "l4", "--bucket", BUCKET, check=False)                    # CUDA_VISIBLE_DEVICES="" -> refuse
  assert r.returncode != 0 and "live run disabled" in r.stdout
