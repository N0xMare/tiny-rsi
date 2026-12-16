"""CPU-only tests for src/eval/make_figures.py (pure-stdlib/numpy SVG figure generator)."""
from __future__ import annotations

import importlib.util
import json
import math
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location("make_figures", HERE.parent / "eval" / "make_figures.py")
MF = importlib.util.module_from_spec(SPEC); SPEC.loader.exec_module(MF)
NS = "{http://www.w3.org/2000/svg}"
NUM_ATTRS = ("x", "y", "x1", "y1", "x2", "y2", "width", "height", "cx", "cy", "r", "rx", "font-size", "stroke-width")
FIGS = ["fig1_cross_gpu_transfer.svg", "fig2_track_c_sample_efficiency.svg", "fig3_selective_jepa_pareto.svg",
        "fig4_multistep_and_logo.svg", "fig5_tier2_rsi_compounding.svg",
        "fig6_causal_ablation_2gpu.svg", "fig7_uncertainty_ensemble_horizon.svg", "fig8_real_model_e2e_and_rsi_closure.svg",
        "fig9_v22_h1_3seed_and_cheap_uncertainty.svg", "fig10_v22_roofline_and_crossover.svg"]


def check_svg(path: Path) -> ET.Element:
  txt = path.read_text()
  root = ET.fromstring(txt)  # valid XML
  assert root.tag == NS + "svg"
  assert float(root.get("width")) > 0 and float(root.get("height")) > 0
  assert not re.search(r"\b(nan|NaN|inf|Infinity)\b", txt), "NaN/Inf leaked into SVG"
  texts = [t.text for t in root.iter(NS + "text") if t.text and t.text.strip()]
  assert len(texts) >= 10, "figure should have titles, labels, values"
  shapes = list(root.iter(NS + "rect")) + list(root.iter(NS + "path")) + list(root.iter(NS + "line")) + list(root.iter(NS + "circle"))
  assert len(shapes) >= 10
  for el in root.iter():
    for a in NUM_ATTRS:
      v = el.get(a)
      if v is not None and el.tag != NS + "pattern":
        assert math.isfinite(float(v)), (el.tag, a, v)
    d = el.get("d")
    if d:
      assert d.startswith("M")
      for n in re.findall(r"-?\d+(?:\.\d+)?", d): assert math.isfinite(float(n))
  return root


@pytest.fixture(scope="module")
def built(tmp_path_factory):
  out = tmp_path_factory.mktemp("figs")
  empty = tmp_path_factory.mktemp("empty")
  man = MF.build_all(out, multistep_dir=empty / "ms", logo_dir=empty / "logo")
  return out, man


def test_manifest_schema(built):
  out, man = built
  disk = json.loads((out / "figures_manifest.json").read_text())
  assert disk["schema"] == "tiny_rsi_figures_manifest_v1" and len(disk["generator_sha256"]) == 64
  assert [f["figure"] for f in disk["figures"]] == FIGS
  for f in disk["figures"]:
    assert f["status"] in ("generated", "pending_data"), f
    for i in f["inputs"]:
      assert len(i["sha256"]) == 64 and (MF.REPO / i["path"]).exists()
    if f["status"] == "generated":
      assert f["inputs"] and "key_numbers" in f and len(f["svg_sha256"]) == 64
      import hashlib
      assert hashlib.sha256((out / f["figure"]).read_bytes()).hexdigest() == f["svg_sha256"]
    else:
      assert not (out / f["figure"]).exists(), "pending figure must not be written"


def test_fig4_pending_without_data(built):
  out, man = built
  rec = {f["figure"]: f for f in man["figures"]}["fig4_multistep_and_logo.svg"]
  assert rec["status"] == "pending_data"


@pytest.mark.parametrize("name", [f for f in FIGS if f != "fig4_multistep_and_logo.svg"])
def test_generated_svgs_valid(built, name):
  out, man = built
  rec = {f["figure"]: f for f in man["figures"]}[name]
  if rec["status"] == "pending_data": pytest.skip("input data not on disk")
  check_svg(out / name)


def test_numbers_match_source_json(built):
  """the plotted numbers are recomputed from disk: fig1 RTX 5060 Ti JEPA geomean equals a direct recomputation"""
  _, man = built
  rec = {f["figure"]: f for f in man["figures"]}["fig1_cross_gpu_transfer.svg"]
  if rec["status"] != "generated": pytest.skip("no data")
  for key, kn in rec["key_numbers"].items():
    t = next(t for t in MF.HW_TARGETS if t[0] == key)
    ks = json.loads((t[1] / f"search_bench_{MF.J_TAG}.json").read_text())["kernels"]
    g = math.exp(sum(math.log(k["speedup_vs_heuristic"]) for k in ks) / len(ks))
    assert abs(g - kn["jepa_gmean"]) < 1e-9
    xc = kn.get("audit_cross_check") or {}
    if xc.get("abs_diff_vs_recomputed") is not None: assert xc["abs_diff_vs_recomputed"] < 1e-9


def test_deterministic(built, tmp_path):
  out, _ = built
  man2 = MF.build_all(tmp_path, multistep_dir=tmp_path / "none", logo_dir=tmp_path / "none2")
  for f in man2["figures"]:
    if f["status"] == "generated": assert (tmp_path / f["figure"]).read_bytes() == (out / f["figure"]).read_bytes()


def _synthetic_v2(tmp: Path):
  ms = tmp / "multistep"
  for name, base in (("jepa_v2_multistep_uniform", 0.10), ("jepa_v2_multistep_late", 0.09)):
    d = ms / name; d.mkdir(parents=True)
    reg = lambda b: {"H1": b, "H2": b * 1.3, "H3": b * 1.6, "H4": b * 1.8, "mean_H1_4": b * 1.425, "n_kernels": 881}
    (d / "summary.json").write_text(json.dumps({"arch": "jepa_multistep_v1", "name": name, "best_epoch": 3, "init": {"init": "ssl"},
      "modes": {"latent_rollout": {"val": {"regret": reg(base * 0.8), "spearman": 0.7, "valid_auroc": 0.9, "n_rows": 10},
                                   "test_ood": {"regret": reg(base), "spearman": 0.6, "valid_auroc": 0.85, "n_rows": 20}}}}))
  lg = tmp / "logo"
  for arch in ("sm_89", "sm_80"):
    for method in ("JEPA_SSL", "JEPA_scratch", "B2_AB2"):
      for seed in (42, 43):
        d = lg / f"{arch}_{method}_s{seed}"; d.mkdir(parents=True)
        r = 0.1 + 0.01 * seed % 3 + (0.05 if method == "B2_AB2" else 0)
        (d / "report.json").write_text(json.dumps({"train_archs": ["sm_120"], "eval_arch": arch, "seed": seed, "method": method, "best_epoch": 1,
          "scores": {"val": {"regret_h4": r, "kernels": 50}, "train_val_kernels": {"regret_h4": r, "kernels": 120, "rows": 1000},
                     "double_ood": {"regret_h4": r * 1.4, "kernels": 300, "rows": 3000}}}))
  return ms, lg


def test_fig4_renders_with_synthetic_v2b_v2c(tmp_path):
  ms, lg = _synthetic_v2(tmp_path / "data")
  out = tmp_path / "out"
  man = MF.build_all(out, multistep_dir=ms, logo_dir=lg)
  rec = {f["figure"]: f for f in man["figures"]}["fig4_multistep_and_logo.svg"]
  assert rec["status"] == "generated", rec
  root = check_svg(out / "fig4_multistep_and_logo.svg")
  txt = " ".join(t.text for t in root.iter(NS + "text") if t.text)
  assert "pending_data" not in txt and "sm_89" in txt and ("uniform" in txt or "V2-B" in txt)
  kn = rec["key_numbers"]
  assert len(kn["multistep"]) == 2 and kn["logo_reports"] == 12
  row = next(r for r in kn["logo"] if r["eval_arch"] == "sm_89" and r["method"] == "B2_AB2" and r["cohort"] == "double_ood")
  assert row["n_seeds"] == 2 and row["n_kernels"] == 300
  # only one source present -> still renders, other panel marked pending (no numbers fabricated)
  man2 = MF.build_all(tmp_path / "out2", multistep_dir=ms, logo_dir=tmp_path / "nope")
  r2 = {f["figure"]: f for f in man2["figures"]}["fig4_multistep_and_logo.svg"]
  assert r2["status"] == "generated" and r2["key_numbers"]["logo"] == []
  check_svg(tmp_path / "out2" / "fig4_multistep_and_logo.svg")


def test_helpers():
  assert MF.gmean([2.0, 8.0]) == pytest.approx(4.0)
  assert MF.gmean([float("nan"), -1, None]) is None
  t = MF.nice_ticks(0.07, 0.152); assert t[0] <= 0.07 and t[-1] >= 0.152
  f = MF.tick_fmt(t); assert len({f(x) for x in t}) == len(t)
  with pytest.raises(ValueError): MF._n(float("nan"))
  assert 1.0 in MF.log_ticks(0.3, 2.6)


# ---------------------------------------------------------------- v2 card-upgrade tests (all landed v2 artifacts)
HAVE_V2_FIG_RUNS = (
  (MF.RUNS / "v2/selective_l4/search_bench_v2b_ms_s42_latent_k4_cal.json").is_file()
  and (MF.RUNS / "v22/v22_consolidated_summary.json").is_file()
)
requires_fig_runs = pytest.mark.skipif(not HAVE_V2_FIG_RUNS, reason="measured src/runs/ artifacts not present (unpack optional release bundle)")


def _mf():
  import sys as _s
  from pathlib import Path as _P
  _s.path.insert(0, str(_P(__file__).resolve().parents[1] / "eval"))
  import make_figures
  return make_figures


@requires_fig_runs
def test_v2_all_five_figures_clean(tmp_path):
  import xml.etree.ElementTree as ET
  mf = _mf()
  man = mf.build_all(tmp_path)
  st = {f["figure"]: f["status"] for f in man["figures"]}
  assert len(st) == len(FIGS) == 10 and all(v == "generated" for v in st.values()), st
  for f in man["figures"]:
    txt = (tmp_path / f["figure"]).read_text()
    ET.fromstring(txt)
    assert not mf.svg_nonfinite(txt), f["figure"]
    assert mf.svg_text_overlaps(txt) == [], (f["figure"], mf.svg_text_overlaps(txt)[:5])
    assert f["text_overlaps"] == 0 and f["nonfinite"] is False


@requires_fig_runs
def test_v2_fig1_has_metal_fig3_multi_gpu_fig5_four_arch(tmp_path):
  mf = _mf()
  man = mf.build_all(tmp_path)
  kn = {f["figure"]: f["key_numbers"] for f in man["figures"]}
  assert "apple_m1_max_metal" in kn["fig1_cross_gpu_transfer.svg"]
  tg = kn["fig3_selective_jepa_pareto.svg"]["pareto"]["targets"]
  assert {"rtx5060ti", "l4"} <= set(tg)
  a4 = kn["fig5_tier2_rsi_compounding.svg"]["arch4"]
  assert {"rtx5060ti", "l4", "a100", "apple_m1_max_metal"} <= set(a4)
  g = kn["fig5_tier2_rsi_compounding.svg"]["metal_guard"]
  assert g["p1-tc-multi-reduce"]["n_slower"] > 0 and g["v2-r3-metal-safe"]["n_slower"] == 0
  f4 = kn["fig4_multistep_and_logo.svg"]
  assert f4["offline"] and f4["live"] and f4["logo_reports"] >= 9 and f4["logo_folds_complete"] >= 1


@requires_fig_runs
def test_v2_fig3_points_match_raw_json(tmp_path):
  import json, math
  mf = _mf()
  man = mf.build_all(tmp_path)
  tg = next(f for f in man["figures"] if f["figure"].startswith("fig3"))["key_numbers"]["pareto"]["targets"]["l4"]
  p = next(p for p in tg["points"] if p["tag"] == "v2b_ms_s42_latent_k4_cal")
  ks = json.loads((mf.RUNS / "v2/selective_l4/search_bench_v2b_ms_s42_latent_k4_cal.json").read_text())["kernels"]
  g = math.exp(sum(math.log(k["speedup_vs_heuristic"]) for k in ks) / len(ks))
  assert abs(p["speedup"] - g) < 1e-12


def test_v2_overlap_checker_detects_collisions():
  mf = _mf()
  s = mf.SVG(200, 100, "t")
  s.text(10, 20, "hello world", size=12); s.text(12, 22, "overlap", size=12)
  assert mf.svg_text_overlaps(s.render())
