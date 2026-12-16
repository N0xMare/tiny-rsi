"""CPU tests for the v2 sections of eval/build_benchmarks.py (real landed artifacts + synthetic fixtures)."""
import inspect
import json
import math
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "eval"))
import build_benchmarks as B  # noqa: E402


HAVE_V2_RUNS = (ROOT / "runs/v2/selective_5060ti").is_dir() and (ROOT / "runs/v2/merge_summary_3gpu.json").is_file()


@pytest.fixture(scope="module")
def rep():
  if not HAVE_V2_RUNS: pytest.skip("measured v2 src/runs/ artifacts not present (unpack optional release bundle)")
  return B.build_report(ROOT)


def test_v2_sections_rendered_and_strict_clean(rep):
  md = B.render_benchmark_card(rep, allow_partial=False)
  for h in ("## V2-A", "## V2-B", "## V2-C", "## V2-D", "Phase 2", "Track C"):
    assert h in md
  assert B.validate_strict(rep, md) == []
  assert rep["v2"]["status"] == "Complete"


def test_v2a_numbers_recomputed_from_raw(rep):
  for t in rep["v2"]["selective"]:
    if not t["present"]:
      continue
    for tag, r in t["runs"].items():
      if r["partial"] or not tag.startswith(("jepa_ab2_enc_k4_sel", "v2b_")):
        continue
      ks = json.loads((ROOT / r["file"]).read_text())["kernels"]
      g = math.exp(sum(math.log(k["speedup_vs_heuristic"]) for k in ks) / len(ks))
      w = 100 * sum(k["method_wall_s"] for k in ks) / sum(k["beam4_wall_s"] for k in ks)
      assert abs(g - r["gmean"]) < 1e-12 and abs(w - r["wall_pct"]) < 1e-9


def test_v2_highlights_consistent(rep):
  sel = {t["key"]: t for t in rep["v2"]["selective"]}
  for key in ("rtx5060ti", "l4"):
    db = sel[key]["highlights"]["dominates_b2_k8"]
    assert db["gmean"] > db["b2_gmean"] and db["wall_pct"] < db["b2_wall_pct"]
  v = sel["l4"]["highlights"]["v2b_live"]
  assert v["latent_beats_b2_k8"] and v["latent_gmean"] > v["encoder_gmean"]
  ms = rep["v2"]["multistep"]
  vals = ms["groups"]["main"]["cells"]["latent_rollout@test_ood:spearman"]["values"]
  assert abs(ms["groups"]["main"]["cells"]["latent_rollout@test_ood:spearman"]["mean"] - sum(vals) / len(vals)) < 1e-12
  assert rep["v2"]["merge"]["splits_unchanged"] is True
  assert rep["v2"]["tier2"]["tc_fp64"]["summary"]["n_suspect_bug"] == 0


def test_v2_renderers_have_no_hardcoded_numbers():
  for fn in (B.render_v2, B.render_v2_selective, B.render_v2_multistep, B.render_v2_foundation, B.render_v2_tier2):
    src = inspect.getsource(fn)
    assert not re.search(r"(?<![\w.{:])\d+\.\d{2,}(?![\w}])", src), fn.__name__


def _kern(h, sp, wall, b4wall=10.0):
  return {"kernel_hash": h, "heuristic_us": 10.0, "speedup_vs_heuristic": sp, "beam4_valid": True, "beam4_best_us": 5.0,
          "method_best_us": 10.0 / sp, "method_wall_s": wall, "beam4_wall_s": b4wall}


def test_v2_selective_partial_and_absent_targets(tmp_path):
  d = tmp_path / "runs/v2/selective_5060ti"; d.mkdir(parents=True)
  full = {"method": "jepa_ab2_enc_k4_sel_expk8_q90", "mode": "encoder_score", "top_k": 4, "selective": {"mode": "expand_k"},
          "kernels": [_kern(h, 2.0, 1.0) for h in "abc"]}
  b2 = {"method": "supervised_ab2_enc_k8_cal", "mode": "encoder_score", "top_k": 8, "kernels": [_kern(h, 1.5, 2.0) for h in "abc"]}
  part = {"method": "jepa_ab2_enc_k8_cal", "mode": "encoder_score", "top_k": 8, "kernels": [_kern("a", 9.0, 0.1)]}
  for n, doc in (("jepa_ab2_enc_k4_sel_expk8_q90", full), ("supervised_ab2_enc_k8_cal", b2), ("jepa_ab2_enc_k8_cal", part)):
    (d / f"search_bench_{n}.json").write_text(json.dumps(doc))
  out = {t["key"]: t for t in B._collect_v2_selective(tmp_path, B.ArtifactTracker(tmp_path))}
  t = out["rtx5060ti"]
  assert t["present"] and t["n_ref_kernels"] == 3 and t["runs"]["jepa_ab2_enc_k8_cal"]["partial"]
  assert all("jepa_ab2_enc_k8_cal" not in (p["dominator"], p["dominated"]) for p in t["dominance"])
  assert t["highlights"]["dominates_b2_k8"]["tag"] == "jepa_ab2_enc_k4_sel_expk8_q90"
  assert not out["l4"]["present"] and not out["a100"]["present"]
  md = "\n".join(B.render_v2_selective(list(out.values())))
  assert B.STRICT_BAD_TOKEN_RE.search(md) is None


def test_v2_logo_folds_fill_in(tmp_path):
  res = tmp_path / "runs/v2/logo/results"
  def rep_(src, m, s, x):
    sc = {c: {"regret_h4": x, "kernels": 3, "per_kernel": {k: x + i * 0.01 for i, k in enumerate("abc")}} for c in ("train_val_kernels", "double_ood", "all")}
    p = res / f"{'+'.join(src)}_to_sm_89_{m}_s{s}"; p.mkdir(parents=True)
    (p / "report.json").write_text(json.dumps({"train_archs": list(src), "eval_arch": "sm_89", "seed": s, "method": m, "scores": sc}))
  for m, x in (("JEPA_SSL", 0.04), ("JEPA_scratch", 0.05), ("B2_AB2", 0.06)):
    for s in B.LOGO_SEEDS:
      rep_(("sm_120", "sm_80"), m, s, x + s * 1e-4)
  rep_(("sm_120",), "JEPA_SSL", 42, 0.03)
  (res / "sm_120_to_sm_89_B2_AB2_s42").mkdir(); (res / "sm_120_to_sm_89_B2_AB2_s42" / "train.log").write_text("")
  lg = B._collect_v2_logo(tmp_path, B.ArtifactTracker(tmp_path))
  f = {x["label"]: x for x in lg["folds"]}
  assert lg["n_reports"] == 10 and lg["n_folds_complete"] == 1 and lg["running"] == ["sm_120_to_sm_89_B2_AB2_s42"]
  assert f["sm_120+sm_80 → sm_89"]["complete"] and not f["sm_120 → sm_89"]["complete"]
  c = f["sm_120+sm_80 → sm_89"]["contrasts"]["JEPA_SSL__vs__B2_AB2:double_ood"]
  assert c["mean_delta"] < 0 and c["n_kernels"] == 3
  md = "\n".join(B.render_v2_foundation(None, None, lg))
  assert "10/36" in md and B.STRICT_BAD_TOKEN_RE.search(md) is None
