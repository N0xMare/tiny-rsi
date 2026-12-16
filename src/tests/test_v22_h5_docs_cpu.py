"""V2.2-5A: consolidated v2.2 summary, byte-identical benchmark card, fig1-fig11 hygiene (incl. rotated <text>), public docs and
zero PII / local paths / hard-coded bucket owners. CPU-only; never touches a GPU."""
from __future__ import annotations

import getpass
import hashlib
import json
import math
import os
import re
import socket
import subprocess
import sys
from pathlib import Path

import pytest

LAB = Path(__file__).resolve().parents[1]
REPO = LAB.parent
sys.path.insert(0, str(LAB / "eval"))
import v22_summary as V  # noqa: E402

CARD = REPO / "docs" / "benchmarks.md"
FIG_DIR = REPO / "docs" / "figures"
ALL_FIGS = ("fig0_overview", "fig1_cross_gpu_transfer", "fig2_track_c_sample_efficiency", "fig3_selective_jepa_pareto", "fig4_multistep_and_logo",
            "fig5_tier2_rsi_compounding", "fig6_causal_ablation_2gpu", "fig7_uncertainty_ensemble_horizon",
            "fig8_real_model_e2e_and_rsi_closure", "fig9_v22_h1_3seed_and_cheap_uncertainty", "fig10_v22_roofline_and_crossover",
            "fig11_arch_comparison", "fig12_v3_asymptotic_pareto", "fig13_v3_axis_ablation_and_triton",
            "fig14_v3_p2_cross_gpu_and_coldstart", "fig15_v3_p2_triton_jepa_transfer", "fig16_v31_baselines_and_ssl")
HAVE_V22 = (LAB / V.CU_FILE).is_file() and (LAB / "runs/v22/h1_3seed_live/l4").is_dir()
ENV = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}


@pytest.fixture(scope="module")
def summary():
  if not HAVE_V22: pytest.skip("v2.2 artifacts not on disk")
  return V.build_summary(LAB)


# ---------------------------------------------------------------- v22_summary.py
def test_summary_complete_and_deterministic(summary):
  st = summary["status"]
  assert st["complete"] and st["missing_required"] == [] and summary["missing_optional"] == []
  assert summary["schema"] == V.SCHEMA and st["h1_gpus"] == ["a100", "l4"] and st["crossover_items"] == 3
  a, b = V.dumps(summary), V.dumps(V.build_summary(LAB))
  assert a == b
  assert "NaN" not in a and "Infinity" not in a and str(REPO) not in a and ("/" + "home/") not in a
  assert all(len(i["sha256"]) == 64 and not i["path"].startswith("/") for i in summary["inputs"])
  assert [i["path"] for i in summary["inputs"]] == sorted(i["path"] for i in summary["inputs"])


def test_summary_on_disk_matches_rebuild(summary):
  p = LAB / "runs/v22/v22_consolidated_summary.json"
  if not p.is_file(): pytest.skip("summary not written yet")
  assert p.read_text() == V.dumps(summary), "runs/v22/v22_consolidated_summary.json is stale: re-run eval/v22_summary.py"


def test_drift_stripped_observed_and_imputed(summary):
  expected = {
    "l4": [(155, 22, .089261, .022361, .012906), (155, 19, .112373, .082079, .082155), (152, 22, .516375, .134939, .039432)],
    "a100": [(178, 1, .021744, .026883, .030821), (179, 0, .028660, .051511, .045746), (179, 0, .002408, .002408, .004938)],
  }
  for gpu, rows in expected.items():
    contrasts = summary["v22_1_h1_3seed"]["gpus"][gpu]["drift_slice"]["contrasts_vs_b2"]
    for key, (n, empty, observed, imputed, fisher) in zip(("full_jepa_vs_b2", "noinvdyn_vs_b2", "nosigreg_vs_b2"), rows, strict=True):
      x = contrasts[key]
      z = x["zero_imputed_sensitivity"]
      assert x["empty_row_rule"] == "complete_pairs" and x["n_complete_pairs"] == n
      assert z["empty_row_rule"] == "zero_imputed" and z["n_pairs"] == x["n_pairs"] == 180
      assert x["empty_row_counts"] == z["empty_row_counts"] == {x["a"]: empty, "b2_scratch": 21 if gpu == "l4" else 1, "either": 180 - n}
      assert x["p_wilcoxon_pair_bad_frac_drift_stripped"] == pytest.approx(observed, abs=5e-7)
      assert z["p_wilcoxon"] == pytest.approx(imputed, abs=5e-7)
      assert x["p_fisher_bad_drift_stripped"] == pytest.approx(fisher, abs=5e-7)


def test_h1_numbers_match_raw_json(summary):
  for g in ("l4", "a100"):
    raw = json.loads((LAB / f"runs/v22/h1_3seed_live/{g}/colab_summary_v22_h1_3seed_{g}.json").read_text())
    G = summary["v22_1_h1_3seed"]["gpus"][g]
    assert G["n_runs"] == G["n_runs_complete"] == 15 and G["ok"] is True
    assert G["raw_recheck_max_abs_diff"]["geomean_abs_diff"] < 1e-12 and G["raw_recheck_max_abs_diff"]["bad_rate_abs_diff"] < 1e-12
    for k, c in G["cells"].items():
      assert c["pooled"]["n_pairs"] == 180
      assert c["geomean_speedup"]["mean"] == raw["aggregate"]["cells"][k]["geomean_speedup_vs_heuristic"]["mean"]
    pr = raw["aggregate"]["comparisons"]["jepa_scratch__vs__b2_scratch"]
    x = G["contrasts"]["full_jepa_vs_b2"]
    assert x["speedup_ratio_a_over_b"] == pr["geomean_ratio_a_over_b"] and x["p_wilcoxon_log_speedup"] == pr["wilcoxon_log_speedup"]["p"]
    assert abs(x["recomputed_from_raw"]["wilcoxon_log_speedup"]["p"] - pr["wilcoxon_log_speedup"]["p"]) < 1e-9
    # raw per-run geomean recomputed by hand
    d = json.loads((LAB / f"runs/v22/h1_3seed_live/{g}/search_bench_jepa_scratch_s42_enc_k4_cal.json").read_text())
    gm = math.exp(sum(math.log(k["speedup_vs_heuristic"]) for k in d["kernels"]) / len(d["kernels"]))
    assert abs(gm - G["cells"]["jepa_scratch"]["per_seed"]["42"]["gmean_speedup"]) < 1e-12
  v = summary["v22_1_h1_3seed"]["verdict"]
  assert v["revises_v21_sigreg_attribution"] is True and v["sigreg_within_jepa_significant"] == {"l4": False, "a100": False}
  assert v["sigreg_without_wm_significant"] == {"l4": False, "a100": False}


def test_uncertainty_and_roofline_numbers(summary):
  u = summary["v22_2_uncertainty"]
  raw = json.loads((LAB / V.CU_FILE).read_text())
  for sp in V.CU_SPLITS:
    assert u["offline"]["splits"][sp]["jepa_aurc"] == raw["splits"][sp]["signals"]["jepa_div[jepa_ab2]"]["aurc"]
  assert u["offline"]["virgin_ledger"]["one_shot_compliant"] is True
  dom = u["live"]["jepa_strictly_pareto_dominates"]
  assert dom == {"hetero_nll": False, "mahalanobis": True}  # honest: the cheaper HeteroNLL run is NOT dominated
  xo = u["deep_horizon"]["crossover"]["v2b"]
  assert xo["crossover"] is True and xo["b16_encoder_wall_exceeds_beam4"] is True and u["deep_horizon"]["n_kernels"] == 20
  r = summary["v22_3_roofline"]
  assert r["pytorch"]["n_rows"] == 40 and r["whole_model"]["n_items"] == 3
  assert r["whole_model"]["items"]["mnist_convnet_train:fp32"]["ok"] is True
  assert r["whole_model"]["items"]["mnist_convnet_train:bf16"]["rows"]["tinygrad_jepa_beam"]["valid"] is False
  h = summary["v22_4_hardening"]
  assert h["fp64"]["invalid_881"]["n_fp64_benign"] == h["fp64"]["invalid_881"]["n_invalid"] == 15
  assert h["fp64"]["total_benign"] == h["fp64"]["total_audits"] == 70 and h["fp64"]["total_suspect_bug"] == 0
  assert h["pr1_upstream"]["clean_apply"] is True and h["pr1_upstream"]["conflicts"] == 0 and h["scrub"]["after_hits_tracked"] == 0
  assert h["t4"]["configs_pr1_eq_v21_schedule_and_replay"] == h["t4"]["n_configs"] == 6 and h["t4"]["guard_applied"] is False
  for key, counts in h["t4"]["trace_counts"].items():
    assert (counts["prefill"], counts["schedule_records"]) == ((32, 47) if "fp32" in key else (39, 54))
    assert (counts["replay_program_keys"], counts["replay_invocations"]) == (15, 89)


def test_summary_graceful_on_empty_root(tmp_path):
  s = V.build_summary(tmp_path)
  assert s["status"]["complete"] is False and len(s["status"]["missing_required"]) == s["status"]["n_required"]
  assert s["v22_1_h1_3seed"]["gpus"] == {} and s["v22_2_uncertainty"]["offline"] is None
  V.dumps(s)
  import build_benchmarks as B
  assert B.render_v22(s) == [] and B.validate_v22(s) == [] and B._v22_exec_rows(s) == []


# ---------------------------------------------------------------- benchmark card
def _build_card(out: Path) -> str:
  subprocess.run([sys.executable, str(LAB / "eval/build_benchmarks.py"), "--out", str(out), "--strict"], check=True, env=ENV,
                 cwd=str(REPO), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
  return hashlib.sha256(out.read_bytes()).hexdigest()


def _changed_inputs(card_txt: str) -> list[str]:
  out = []
  for path, sha12 in re.findall(r"^\| `([A-Za-z0-9_./{},+-]+)` \| `([0-9a-f]{12})` \|$", card_txt, re.M):
    f = LAB / path
    if not f.is_file() or hashlib.sha256(f.read_bytes()).hexdigest()[:12] != sha12: out.append(path)
  return out


def test_card_byte_identical_two_builds(tmp_path):
  if not HAVE_V22: pytest.skip("v2.2 artifacts not on disk")
  h1 = _build_card(tmp_path / "a.md")
  h2 = _build_card(tmp_path / "b.md")
  assert h1 == h2, "two consecutive builds over identical inputs differ"
  changed = _changed_inputs(CARD.read_text())
  if changed: pytest.skip(f"{len(changed)} input(s) changed since the card was built (e.g. {changed[0]})")
  assert h1 == hashlib.sha256(CARD.read_bytes()).hexdigest(), "docs/benchmarks.md is stale: re-run build_benchmarks.py"


def test_card_has_v22_sections_and_no_placeholders():
  if not HAVE_V22: pytest.skip("v2.2 artifacts not on disk")
  txt = CARD.read_text()
  for s in ("# tiny-rsi v2.2 Publication-Grade Hardening", "## V2.2-0", "## V2.2-1", "## V2.2-2", "## V2.2-3", "## V2.2-4",
            "### V2.2 honest limitations and nulls", "| **v2.2-1** |", "| **v2.2-4** |", "# tiny-rsi v2.1 Results", "**Revision.**"):
    assert s in txt, s
  import build_benchmarks as B
  assert B.STRICT_BAD_TOKEN_RE.search(txt) is None
  assert not re.search(r"\b(TODO|TBD|FIXME|XXX)\b|placeholder", txt, re.I)
  assert "from 0 through 31,533" in txt and "from 31,534 through 72,669" in txt and "from 72,670 onward" in txt
  assert "Complete pairs n / p" in txt and "Zero-imputed n / p" in txt and "Pooled Fisher p" in txt
  assert "Loaded **" in txt and "**0** optional path(s) absent" in txt


# ---------------------------------------------------------------- figures
def test_all_figures_in_manifest():
  man = json.loads((FIG_DIR / "figures_manifest.json").read_text())
  figs = {f["figure"]: f for f in man["figures"]}
  assert [f["figure"] for f in man["figures"]] == [n + ".svg" for n in ALL_FIGS]
  for n in ALL_FIGS:
    f = figs[n + ".svg"]
    assert f["status"] == "generated" and f["text_overlaps"] == 0 and f["nonfinite"] is False, n
    svg, png = FIG_DIR / f"{n}.svg", FIG_DIR / f"{n}.png"
    assert svg.is_file() and png.is_file(), n
    assert hashlib.sha256(svg.read_bytes()).hexdigest() == f["svg_sha256"], n
    assert f["png"]["status"] == "generated" and png.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert hashlib.sha256(png.read_bytes()).hexdigest() == f["png"]["sha256"], n


@pytest.mark.parametrize("name", ALL_FIGS)
def test_zero_text_overlaps_recomputed_incl_rotated(name):
  import make_figures as MF
  txt = (FIG_DIR / f"{name}.svg").read_text()
  assert MF.svg_text_overlaps(txt) == [] and not MF.svg_nonfinite(txt)
  if name.startswith(("fig9", "fig10")):
    rot = [b for b in MF.svg_text_boxes(txt) if b[2] - b[0] < b[3] - b[1]]  # rotated (-90 deg) labels have tall boxes
    assert len(rot) >= 10, "rotated labels must be part of the overlap check"


def test_svg_text_boxes_handles_rotation():
  import make_figures as MF
  s = MF.SVG(200, 200, "t")
  s.text(100, 100, "rotated label", size=10, rotate=-90)
  s.text(100, 60, "horizontal", size=10, anchor="middle")
  boxes = MF.svg_text_boxes(s.render())
  (x0, y0, x1, y1, _), (a0, b0, a1, b1, _) = boxes
  assert (y1 - y0) > (x1 - x0) and (a1 - a0) > (b1 - b0)
  assert MF.svg_text_overlaps(s.render())  # the rotated label runs up through the horizontal one


# ---------------------------------------------------------------- public docs
def test_readme_research_reproducibility_related_work_content():
  rd = (REPO / "README.md").read_text()
  for s in ("docs/figures/fig0_overview.png",
            "[`docs/research.md`](docs/research.md)", "[`docs/benchmarks.md`](docs/benchmarks.md)",
            "[`docs/related-work.md`](docs/related-work.md)", "[`docs/reproducibility.md`](docs/reproducibility.md)",
            "70/70", "15/15", "a220bd365d99"):
    assert s in rd, s
  res = (REPO / "docs/research.md").read_text()
  for s in ("figures/fig9_v22_h1_3seed_and_cheap_uncertainty.png", "figures/fig10_v22_roofline_and_crossover.png",
            "figures/fig12_v3_asymptotic_pareto.png", "figures/fig16_v31_baselines_and_ssl.png",
            "70/70", "15/15", "a220bd365d99", "not significant"):
    assert s in res, s
  rb = (REPO / "docs/reproducibility.md").read_text()
  for s in ("src/eval/v22_summary.py --strict", "src/eval/build_benchmarks.py --strict --out docs/benchmarks.md",
            "$TINY_RSI_HF_BUCKET", "53b74012fae2164a447ab30d9ace27ebaa3ba393799bcdd8a89b297062bfa9d9",
            "d9597fdd7bdf485cd24957164503076a3d83be30"):
    assert s in rb, s
  rw = (REPO / "docs/related-work.md").read_text()
  refs = rw[rw.index("## References"):]
  nums = [int(m) for m in re.findall(r"^(\d+)\. \*\*", refs, re.M)]
  assert nums == list(range(1, 93)), "all 92 primary citations must stay intact and in order"
  for s in ("v2.2-1 same-session 3-seed replication", "`P_φ`", "HeteroNLL", "Mahalanobis", "MC-Dropout", "valid_entropy",
            "beam=16, H=8", "torch.compile", "15/15", "70/70"):
    assert s in rw, s


_GENERIC_IDS = {
  "root", "user", "runner", "ubuntu", "debian", "linux", "host", "localhost", "node", "worker",
  "build", "test", "admin", "guest", "docker", "codespace", "vscode", "default", "data", "eval",
  "cuda", "tiny", "jepa", "main", "docs", "github", "actions", "nixos", "macbook",
}


# ---------------------------------------------------------------- zero PII / local paths / bucket owners
def _patterns() -> list[re.Pattern]:
  pats = [r"/(?:home|Users)/[A-Za-z0-9_.-]+", r"\bhf_[A-Za-z0-9]{20,}", r"\bgh[pousr]_[A-Za-z0-9]{20,}",
          r"\bsk-[A-Za-z0-9]{20,}", r"[A-Za-z0-9._%+-]+@(?!users\.noreply)[A-Za-z0-9.-]+\.(?:com|org|net|io|edu|dev)\b",
          r"hf://buckets/(?!your-org/|<|env-org/|cli-org/|legacy/)[A-Za-z0-9_-]+/"]
  user, host = getpass.getuser(), socket.gethostname().split(".")[0]
  for name in {user, host}:
    if not name or name.lower() in _GENERIC_IDS: continue
    if len(name) >= 5: pats.append(rf"\b{re.escape(name)}\b")
    elif len(name) >= 2: pats += [rf"/{re.escape(name)}/", rf"\b{re.escape(name)}@"]
  return [re.compile(p) for p in pats]


PUBLIC = ([REPO / "README.md", REPO / "docs/research.md", REPO / "docs/reproducibility.md", REPO / "docs/related-work.md",
           REPO / "docs/upstream-pr1-coalesced-group-reduce.md", CARD, FIG_DIR / "figures_manifest.json",
           LAB / "eval/v22_summary.py", LAB / "eval/build_benchmarks.py", LAB / "eval/make_figures.py",
           LAB / "eval/make_overview_figure.py", Path(__file__)]
          + [FIG_DIR / f"{n}.svg" for n in ALL_FIGS])


@pytest.mark.parametrize("path", PUBLIC, ids=lambda p: p.name)
def test_public_files_have_zero_pii(path):
  txt = path.read_text(errors="replace")
  hits = [(p.pattern, m.group(0)) for p in _patterns() for m in p.finditer(txt)]
  assert not hits, hits[:5]


def test_all_tracked_files_zero_local_paths_or_owner():
  r = subprocess.run(["git", "ls-files", "-z"], cwd=REPO, capture_output=True)
  if r.returncode != 0: pytest.skip("not a git checkout")
  pats = [re.compile(rb"/(?:home|Users)/[A-Za-z0-9_.-]+/"), re.compile(rb"hf://buckets/(?!your-org/|<|env-org/|cli-org/|test-org/|legacy/)[A-Za-z0-9_-]+/")]
  hits = []
  for f in r.stdout.decode().split("\0"):
    if not f or f.endswith("data/splits.json"): continue  # splits.json is immutable by policy
    p = REPO / f
    if not p.is_file(): continue
    b = p.read_bytes()
    hits += [(f, m.group(0)[:40]) for q in pats for m in q.finditer(b)]
  assert not hits, hits[:10]
