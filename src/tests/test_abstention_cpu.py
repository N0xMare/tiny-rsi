"""Fast CPU-only unit tests for src/eval/eval_abstention_curve.py."""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
import pytest
import torch

JEPA_LAB = Path(__file__).resolve().parents[1]
if str(JEPA_LAB) not in sys.path:
  sys.path.insert(0, str(JEPA_LAB))

import eval.eval_abstention_curve as AC  # noqa: E402
from models.jepa_world_model import JepaConfig, JepaWorldModel  # noqa: E402
from models.dataset import FeatureScaler, TraceStore, GSUM_DIM  # noqa: E402


def _make_cand(kh: str, tid: str, fam: str, H: int, true_y: float | None, true_valid: bool,
               pred_y: float, pred_p: float, div: float) -> dict:
  return {
      "transition_id": tid,
      "kernel_hash": kh,
      "model_family": fam,
      "step": H - 1,
      "H": H,
      "true_valid": true_valid,
      "true_y": true_y,
      "pred_y_latent": pred_y,
      "pred_p_latent": pred_p,
      "pred_y_encoder": pred_y,
      "pred_p_encoder": pred_p,
      "div": div,
      "reldiv": div / 10.0,
  }


def test_virgin_guard_rejects_virgin_path(tmp_path):
  with pytest.raises(RuntimeError, match="VIRGIN GUARD"):
    AC.load_val_ood_stores(tmp_path / "virgin_ood_traces.lance", JEPA_LAB / "data/splits.json")


def test_aurc_and_abstention_perfect_vs_inverse():
  # 60 synthetic kernels where higher div strictly tracks higher regret and bad <1.0x picks
  n = 60
  val_sel = []
  ood_sel = []
  for i in range(n):
    d = float(i + 1)
    reg = float(i) / 20.0
    bad = i >= 45
    row = {
        "kernel_hash": f"k{i:03d}",
        "model_family": AC.OOD_FAMILIES[i % 3],
        "selected_transition_id": f"t{i:03d}",
        "selected_H": 1 + (i % 4),
        "oracle_best": reg + 0.5,
        "achieved_clamped": 0.5,
        "regret": reg,
        "true_valid": not bad,
        "true_y": -0.3 if bad else 0.5,
        "pred_y": 1.0,
        "pred_p": 0.9,
        "div": d,
        "reldiv": d / 10.0,
        "abs_err": reg,
        "bad_lt1x_or_inv": bad,
        "bad_valid_lt1x": False,
        "bad_invalid": bad,
    }
    val_sel.append(row)
    ood_sel.append(dict(row))

  res = AC.evaluate_abstention(val_sel, ood_sel, coverages=(1.0, 0.8, 0.5), n_boot=400, seed=7)
  # Perfect monotone order -> E-AURC == 0 and strong positive gain vs random
  assert res["aurc_regret"]["e_aurc"] == pytest.approx(0.0, abs=1e-12)
  assert res["aurc_regret"]["gain_vs_random"] > 0.3
  assert res["aurc_regret"]["p_boot_two_sided"] < 0.01
  assert res["correlations"]["spearman_div_regret"]["rho"] == pytest.approx(1.0, abs=1e-12)
  assert res["correlations"]["auroc_div_bad_lt1x_or_inv"] == pytest.approx(1.0, abs=1e-12)

  # At q=0.5, covered kernels have much lower regret than abstained, and selective-BEAM strongly beats random
  pt50 = [c for c in res["val_calibrated_curve"] if c["val_quantile_q"] == 0.5][0]
  assert pt50["n_covered"] == 30 and pt50["n_abstained"] == 30
  assert pt50["covered_mean_regret"] < pt50["abstained_mean_regret"]
  assert pt50["covered_lt1x_rate"] == 0.0 and pt50["abstained_lt1x_rate"] == 0.5
  assert pt50["selective_beam_hybrid"]["delta_regret_vs_random"] < -0.2
  assert pt50["selective_beam_hybrid"]["p_boot_vs_random"] < 0.01

  # Anti-correlated uncertainties must yield negative gain_vs_random
  inv_aurc = AC.compute_aurc(np.array([r["regret"] for r in ood_sel]), -np.array([r["div"] for r in ood_sel]))
  assert inv_aurc["gain_vs_random"] < 0.0


def test_reranking_val_only_selection_and_trap_avoidance():
  # On VAL: beta=0.2 avoids the high-div trap (pred=1.1, div=10, true=-0.5), while beta=0.5 over-penalizes a good H=2 candidate.
  # On OOD: trap needs beta=0.5 to avoid, verifying beta* is strictly chosen on VAL (no OOD leakage!).
  val_recs = []
  for i in range(10):
    kh = f"vk{i:02d}"
    # cand A: trap (pred=1.1, div=10 -> z > 0), true=-0.5 (<1.0x)
    # cand B: safe (pred=1.0, div=2 -> z < 0), true=1.0
    # cand C: mediocre low-div (pred=0.8, div=0), true=0.2
    val_recs.append(_make_cand(kh, f"{kh}_A", "gpt2", 2, -0.5, True, 1.10, 0.9, 10.0))
    val_recs.append(_make_cand(kh, f"{kh}_B", "gpt2", 2, 1.00, True, 1.00, 0.9, 2.0))
    val_recs.append(_make_cand(kh, f"{kh}_C", "gpt2", 1, 0.20, True, 0.80, 0.9, 0.0))

  ood_recs = []
  for i in range(12):
    kh = f"ok{i:02d}"
    fam = AC.OOD_FAMILIES[i % 3]
    # Trap with slightly bigger gap so beta=0.05/0.1 picks safe B on OOD too, while beta=0.5 would pick C
    ood_recs.append(_make_cand(kh, f"{kh}_A", fam, 2, -0.4, True, 1.08, 0.9, 10.0))
    ood_recs.append(_make_cand(kh, f"{kh}_B", fam, 2, 1.20, True, 1.00, 0.9, 2.0))
    ood_recs.append(_make_cand(kh, f"{kh}_C", fam, 1, 0.10, True, 0.70, 0.9, 0.0))

  rr = AC.evaluate_reranking(val_recs, ood_recs, score_mode="latent", betas=(0.0, 0.05, 0.1, 0.2, 0.5),
                             horizon_norm=False, n_boot=300, seed=42)
  # VAL selects smallest beta achieving 0.0 regret (beta=0.05 flips 1.10 vs 1.00 since z_A - z_B ~= 1.85 -> 0.05*1.85=0.0925;
  # wait: 0.05*1.85 < 0.10 so beta=0.1 flips it!)
  assert rr["selected_beta_star"] in (0.05, 0.1)
  ev = rr["ood_eval_at_beta_star"]
  assert ev["ood_regret_beta0"] == pytest.approx(1.20, abs=1e-9)
  assert ev["ood_regret_betastar"] == pytest.approx(0.0, abs=1e-9)
  assert ev["delta_regret"] == pytest.approx(-1.20, abs=1e-9)
  assert ev["ood_lt1x_beta0"] == pytest.approx(1.0, abs=1e-9)
  assert ev["ood_lt1x_betastar"] == pytest.approx(0.0, abs=1e-9)
  assert ev["wilcoxon_regret"]["p"] < 0.01

  # Verify validity threshold fallback when no candidate passes >= 0.5
  low_p = {"k0": [_make_cand("k0", "t0", "llama", 1, 0.5, True, 0.9, 0.2, 1.0),
                  _make_cand("k0", "t1", "llama", 1, 0.1, True, 0.4, 0.1, 0.5)]}
  sel = AC.select_top1_per_kernel(low_p, score_mode="latent", valid_threshold=0.5)
  assert sel[0]["selected_transition_id"] == "t0" and sel[0]["regret"] == 0.0


def test_cached_encoder_matches_ssl_pretrain_exact():
  """Verify encode_and_rollout_store matches ssl_pretrain.latent_uncertainty to float32 tolerance on a tiny JEPA."""
  import json, zlib
  from models.ssl_pretrain import latent_uncertainty

  torch.manual_seed(0)
  cfg = JepaConfig(d_model=32, z_dim=32, layers=1, heads=4, ffn_mult=2, d_action=16, pred_hidden=32, pred_blocks=1, head_hidden=32)
  model = JepaWorldModel(cfg).eval()
  scaler = FeatureScaler(torch.zeros(GSUM_DIM), torch.ones(GSUM_DIM), "train")

  def gblob(n_nodes: int) -> bytes:
    nodes = [{"op": "LOAD" if i == 0 else ("ADD" if i < n_nodes - 1 else "STORE"), "op_id": (i % 5) + 1,
              "dtype": "f32", "axis_type": 0, "is_reduce": i == 1, "itemsize": 4, "log2_axis_len": 4.0 + i,
              "access_kind": 1 if i == 0 else 0, "stride_contiguous": True, "stride_pow2": True, "stride_coalesced": True}
             for i in range(n_nodes)]
    edges = {"src": list(range(n_nodes - 1)), "dst": list(range(1, n_nodes)), "slot": [0] * (n_nodes - 1)}
    g = {"nodes": nodes, "edges": edges, "axes": [{"size": 64, "axis_type": 0, "is_reduce": False}]}
    return zlib.compress(json.dumps(g, sort_keys=True, separators=(",", ":")).encode("utf-8"))

  g0, g1, g2 = gblob(3), gblob(5), gblob(4)
  act1 = {"op_enum": 2, "axis_idx": 0, "axis_type": 0, "is_reduce": False, "split_target_axis_type": 1, "split_top": False, "log_arg": 2.0}
  act2 = {"op_enum": 3, "axis_idx": 1, "axis_type": 1, "is_reduce": True, "split_target_axis_type": 0, "split_top": True, "log_arg": 5.0}
  rows = [
      {"transition_id": "t0", "kernel_hash": "kh1", "model_family": "llama", "step": 0, "gpu_spec": [36.0] * 8,
       "uop_graph_t": g0, "uop_graph_t1": g1, "opt_action": act1,
       "applied_opts_json": '[{"replay": ["SPLIT", 0, 4]}]', "valid": True, "log_speedup": 0.4},
      {"transition_id": "t1", "kernel_hash": "kh1", "model_family": "llama", "step": 1, "gpu_spec": [36.0] * 8,
       "uop_graph_t": g1, "uop_graph_t1": g2, "opt_action": act2,
       "applied_opts_json": '[{"replay": ["SPLIT", 0, 4]}, {"replay": ["PADTO", 1, 32]}]', "valid": True, "log_speedup": 0.9},
      {"transition_id": "t2", "kernel_hash": "kh2", "model_family": "whisper", "step": 0, "gpu_spec": [36.0] * 8,
       "uop_graph_t": g1, "uop_graph_t1": g0, "opt_action": act1,
       "applied_opts_json": '[{"replay": ["SPLIT", 0, 8]}]', "valid": True, "log_speedup": -0.2},
      {"transition_id": "t3", "kernel_hash": "kh2", "model_family": "whisper", "step": 0, "gpu_spec": [36.0] * 8,
       "uop_graph_t": g1, "uop_graph_t1": g2, "opt_action": act2,
       "applied_opts_json": '[{"replay": ["PADTO", 1, 32]}]', "valid": True, "log_speedup": 0.1},
  ]
  store = TraceStore(rows, "test_ood")
  lat = AC.encode_and_rollout_store(model, store, scaler, bs=2, max_h=4)
  recs = AC.score_store_with_critic(model, store, lat)
  ref = latent_uncertainty(model, store, scaler, torch.device("cpu"), bs=2)

  divs = np.array([r["div"] for r in recs], np.float64)
  errs = np.array([abs(r["pred_y_latent"] - r["true_y"]) for r in recs], np.float64)
  assert len(divs) == ref["n"] == 4
  assert float(np.median(divs)) == pytest.approx(ref["div_median"], rel=1e-5, abs=1e-5)
  assert float(np.median(errs)) == pytest.approx(ref["err_median"], rel=1e-5, abs=1e-5)

  # Backbone fingerprint should stay identical if only critic weights change!
  fp1 = AC._backbone_fingerprint(model, scaler)
  with torch.no_grad():
    for p in model.critic.parameters():
      p.add_(0.5)
  fp2 = AC._backbone_fingerprint(model, scaler)
  assert fp1 == fp2
