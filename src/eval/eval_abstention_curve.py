#!/usr/bin/env python3
"""Yann LeCun Operational Uncertainty Audit: Risk-Coverage / Selective Abstention & Reranking (CPU-only).

Evaluates whether Graph-JEPA's label-free latent prediction divergence
    d(k, s) = ||P_phi(...(E_theta(G_0), a_0)..., a_{H-1}) - E_theta(G_H)||_2
is operationally useful for schedule search on held-out OOD kernels (`test_ood`: llama, whisper, moe_synth):

  1. Per-kernel selective abstention (risk-coverage curve):
     - For each kernel k, pick top-1 schedule s* = argmax_{s in valid_pool} score(k, s) and compute div(k, s*).
     - Fit abstention thresholds tau_q strictly on VAL quantiles q in {1.0, 0.9, 0.8, 0.7, 0.5} (zero test leakage).
     - On test_ood, abstain when div(k, s*) > tau_q (falling back to heuristic.py [0ms] or deferring to BEAM oracle).
     - Reports covered vs abstained regret and <1.0x catastrophic-pick rate, selective-BEAM hybrid regret vs exact
       same-coverage random abstention (5,000-resample paired bootstrap 95% CI), empirical AURC / E-AURC vs random,
       and Spearman / AUROC / Mann-Whitney diagnostics.
  2. Per-candidate uncertainty-penalized reranking:
     - score_beta(k, s) = score(k, s) - beta * z_norm_div(k, s), with (mu, std) and beta* in
       {0.0, 0.02, 0.05, 0.1, 0.2, 0.5} strictly fit/selected on VAL, then evaluated once on test_ood.
     - Also reports per-horizon VAL z-normalization as a secondary diagnostic (controls for horizon-length growth of d).

Leakage & safety guards:
  - CPU-only (forces CUDA_VISIBLE_DEVICES="" before torch import; never touches GPU).
  - Never reads virgin_ood_traces.lance, virgin_eval_ledger.json, or writes splits.json.
  - Aborts if any non-dev-OOD/virgin families or train kernels leak into val/test_ood evaluation.
"""
from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse
import hashlib
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
from scipy.stats import mannwhitneyu, spearmanr, wilcoxon

JEPA_LAB = Path(__file__).resolve().parents[1]
REPO = JEPA_LAB.parent
if str(JEPA_LAB) not in sys.path:
  sys.path.insert(0, str(JEPA_LAB))

from models.baselines import auroc  # noqa: E402
from models.dataset import (FeatureScaler, TraceStore, collate_actions, collate_graphs, load_splits)  # noqa: E402
from models.jepa_world_model import JepaWorldModel  # noqa: E402
from models.ssl_pretrain import load_ckpt_model  # noqa: E402

DEFAULT_GPU_ID = "GPU-09046acc-1f65-978a-ea60-bcc39589ef07"
DEFAULT_COVERAGES = (1.0, 0.9, 0.8, 0.7, 0.5)
DEFAULT_BETAS = (0.0, 0.02, 0.05, 0.1, 0.2, 0.5)
OOD_FAMILIES = ("llama", "whisper", "moe_synth")
FORBIDDEN_FAMILIES = ("vit", "mamba_ssm")
TRACE_COLS = ["transition_id", "kernel_hash", "model_family", "step", "gpu_id", "gpu_spec", "uop_graph_t", "uop_graph_t1",
              "opt_action", "applied_opts_json", "valid", "log_speedup", "heuristic_us", "exec_us_median", "backend_mode"]


def _sha_file(p: Path) -> str:
  h = hashlib.sha256()
  with open(p, "rb") as f:
    for ch in iter(lambda: f.read(1 << 20), b""):
      h.update(ch)
  return h.hexdigest()


def _clean(x):
  if isinstance(x, dict):
    return {k: _clean(v) for k, v in x.items()}
  if isinstance(x, (list, tuple)):
    return [_clean(v) for v in x]
  if isinstance(x, (np.floating, np.integer)):
    x = x.item()
  if isinstance(x, float) and not math.isfinite(x):
    return None
  return x


def _spearman_with_p(a: np.ndarray, b: np.ndarray) -> dict:
  a = np.asarray(a, np.float64)
  b = np.asarray(b, np.float64)
  m = np.isfinite(a) & np.isfinite(b)
  a, b = a[m], b[m]
  if len(a) < 3 or np.std(a) == 0 or np.std(b) == 0:
    return {"n": int(len(a)), "rho": None, "p": None}
  r = spearmanr(a, b)
  return {"n": int(len(a)), "rho": float(r.statistic), "p": float(r.pvalue)}


def _p_boot_two_sided(samples: np.ndarray) -> float:
  s = np.asarray(samples, np.float64)
  n = len(s)
  if n == 0:
    return 1.0
  return float(min(1.0, 2.0 * min(((s <= 0).sum() + 1) / (n + 1), ((s >= 0).sum() + 1) / (n + 1))))


def _ci95(samples: np.ndarray) -> list[float]:
  lo, hi = np.percentile(np.asarray(samples, np.float64), [2.5, 97.5])
  return [float(lo), float(hi)]


def _wilcoxon(d: np.ndarray) -> dict:
  d = np.asarray(d, np.float64)
  nz = d[np.abs(d) > 1e-12]
  if len(nz) == 0:
    return {"statistic": None, "p": 1.0, "n_nonzero": 0}
  w = wilcoxon(d, zero_method="wilcox", alternative="two-sided")
  return {"statistic": float(w.statistic), "p": float(w.pvalue), "n_nonzero": int(len(nz))}


def _mannwhitney(a: np.ndarray, b: np.ndarray) -> dict:
  a = np.asarray(a, np.float64)
  b = np.asarray(b, np.float64)
  if len(a) == 0 or len(b) == 0:
    return {"statistic": None, "p": None}
  u = mannwhitneyu(a, b, alternative="two-sided")
  return {"statistic": float(u.statistic), "p": float(u.pvalue)}


# ============================================================================================================ data loading
def load_val_ood_stores(lance_uri: str | Path, splits_path: str | Path, backend_mode: str = "cuda_nvrtc",
                        gpu_id: str | None = DEFAULT_GPU_ID, limit: int | None = None) -> tuple[dict[str, TraceStore], dict]:
  """Read-only load of val + test_ood TraceStores, strictly filtering GPU and guarding against virgin OOD."""
  if "virgin" in str(lance_uri).lower():
    raise RuntimeError(f"VIRGIN GUARD: refusing to read virgin dataset {lance_uri}")
  import lance

  sp = load_splits(splits_path)
  k2f = sp.get("kernel_to_family", {})
  val_set = sp["_sets"]["val"]
  ood_set = sp["_sets"]["test_ood"]

  ds = lance.dataset(str(lance_uri))
  cols = [c for c in TRACE_COLS if c in ds.schema.names]
  clauses = []
  if backend_mode and "backend_mode" in ds.schema.names:
    clauses.append(f"backend_mode = '{backend_mode}'")
  if gpu_id and "gpu_id" in ds.schema.names:
    clauses.append(f"gpu_id = '{gpu_id}'")
  filt = " AND ".join(clauses) if clauses else None
  rows = ds.to_table(columns=cols, filter=filt, limit=limit).to_pylist()

  fams = {r.get("model_family") for r in rows}
  bad_fams = fams & set(FORBIDDEN_FAMILIES)
  if bad_fams:
    raise RuntimeError(f"VIRGIN GUARD: dataset contains forbidden virgin families {sorted(bad_fams)}")

  gpu_ids_seen = sorted({r.get("gpu_id") for r in rows if r.get("gpu_id") is not None})
  if len(gpu_ids_seen) > 1:
    raise RuntimeError(f"Multi-GPU trace leakage: found {gpu_ids_seen}; pass --gpu-id to isolate a single GPU")

  val_rows = [r for r in rows if r["kernel_hash"] in val_set]
  ood_rows = [r for r in rows if r["kernel_hash"] in ood_set]
  stores = {
      "val": TraceStore(val_rows, "val", k2f),
      "test_ood": TraceStore(ood_rows, "test_ood", k2f),
  }
  meta = {
      "lance_uri": str(lance_uri),
      "backend_mode": backend_mode,
      "gpu_id_filter": gpu_id,
      "gpu_ids_seen": gpu_ids_seen,
      "splits_path": str(splits_path),
      "splits_sha256_integrity": sp.get("sha256_integrity"),
      "val_rows": len(val_rows),
      "val_kernels": len({r["kernel_hash"] for r in val_rows}),
      "test_ood_rows": len(ood_rows),
      "test_ood_kernels": len({r["kernel_hash"] for r in ood_rows}),
  }
  return stores, meta


# ====================================================================================================== exact CPU scoring
def _backbone_fingerprint(model: JepaWorldModel, scaler: FeatureScaler) -> str:
  """Content digest of (encoder, action_enc, predictor, scaler) so frozen SSL probe seeds share cached latents."""
  h = hashlib.sha256()
  for mod in (model.encoder, model.action_enc, model.predictor):
    for k, v in sorted(mod.state_dict().items()):
      h.update(k.encode())
      h.update(v.detach().cpu().contiguous().numpy().tobytes())
  h.update(json.dumps(scaler.state_dict(), sort_keys=True).encode())
  return h.hexdigest()


@torch.no_grad()
def encode_and_rollout_store(model: JepaWorldModel, store: TraceStore, scaler: FeatureScaler,
                             bs: int = 256, max_h: int = 4) -> dict:
  """Exact, fast CPU inference matching ssl_pretrain.latent_uncertainty & train.evaluate(root_only=True).
  Deduplicates unique graphs and sorts by node count to eliminate attention padding waste."""
  model.eval()
  chains = store.build_chains(max_h=max_h, root_only=True)
  need: dict[tuple, tuple] = {}
  for c in chains:
    r0 = store.rows[c["rows"][0]]
    rt = store.rows[c["rows"][-1]]
    k0 = (r0["g_t"], tuple(r0["gpu_raw"]))
    if k0 not in need:
      need[k0] = (store.graphs[r0["g_t"]], r0["gpu"])
    if rt["g_t1"] is not None:
      kt = (rt["g_t1"], tuple(rt["gpu_raw"]))
      if kt not in need:
        need[kt] = (store.graphs[rt["g_t1"]], rt["gpu"])

  # Sort unique graphs by node count so collate_graphs batches similarly-sized graphs (exact same outputs, ~2x faster CPU)
  keys = sorted(need.keys(), key=lambda k: int(need[k][0]["num_nodes"]))
  enc_map: dict[tuple, torch.Tensor] = {}
  for i in range(0, len(keys), bs):
    sub = keys[i:i + bs]
    gb = collate_graphs([need[k][0] for k in sub], [need[k][1] for k in sub], scaler)
    zs = model.encoder(gb).cpu()
    for k, z in zip(sub, zs):
      enc_map[k] = z

  n = len(chains)
  z_dim = int(next(iter(enc_map.values())).shape[-1]) if enc_map else model.cfg.z_dim
  z0_all = torch.zeros((n, z_dim), dtype=torch.float32)
  zh_all = torch.zeros((n, z_dim), dtype=torch.float32)
  zt_all = torch.zeros((n, z_dim), dtype=torch.float32)
  has_gt1 = np.zeros(n, dtype=bool)
  horizons = np.zeros(n, dtype=np.int32)

  by_h: dict[int, list[tuple[int, dict]]] = defaultdict(list)
  for idx, c in enumerate(chains):
    by_h[c["H"]].append((idx, c))

  for H, items in by_h.items():
    for i in range(0, len(items), bs):
      chunk = items[i:i + bs]
      B = len(chunk)
      z0 = torch.stack([enc_map[(store.rows[c["rows"][0]]["g_t"], tuple(store.rows[c["rows"][0]]["gpu_raw"]))]
                        for _, c in chunk])
      acts = [store.rows[c["rows"][h]]["action"] for _, c in chunk for h in range(H)]
      a = {k: v.view(B, H) for k, v in collate_actions(acts).items()}
      zh_term = model.predictor.rollout(z0, model.action_enc(a))[-1].float().cpu()
      for j, (orig_i, c) in enumerate(chunk):
        rt = store.rows[c["rows"][-1]]
        z0_all[orig_i] = z0[j].float()
        zh_all[orig_i] = zh_term[j]
        horizons[orig_i] = H
        if rt["g_t1"] is not None:
          zt_all[orig_i] = enc_map[(rt["g_t1"], tuple(rt["gpu_raw"]))].float()
          has_gt1[orig_i] = True
        else:
          zt_all[orig_i] = zh_term[j]

  div = (zh_all - zt_all).norm(dim=-1).numpy().astype(np.float64)
  reldiv = div / zt_all.norm(dim=-1).clamp_min(1e-6).numpy().astype(np.float64)
  div[~has_gt1] = np.nan
  reldiv[~has_gt1] = np.nan

  return {
      "z0": z0_all,
      "zh": zh_all,
      "zt": zt_all,
      "has_gt1": has_gt1,
      "div": div,
      "reldiv": reldiv,
      "H": horizons,
      "n_unique_graphs": len(keys),
  }


@torch.no_grad()
def score_store_with_critic(model: JepaWorldModel, store: TraceStore, latents: dict, bs: int = 1024) -> list[dict]:
  """Evaluate critic on rolled-out z_hat (latent mode) and encoded z_true (encoder mode) -> per-candidate records."""
  model.eval()
  z0, zh, zt = latents["z0"], latents["zh"], latents["zt"]
  n = len(store.rows)
  y_lat = np.zeros(n, np.float64)
  p_lat = np.zeros(n, np.float64)
  y_enc = np.zeros(n, np.float64)
  p_enc = np.zeros(n, np.float64)
  for i in range(0, n, bs):
    sl = slice(i, i + bs)
    yl, vl = model.critic(zh[sl], z0[sl])
    ye, ve = model.critic(zt[sl], z0[sl])
    y_lat[sl] = yl.float().cpu().numpy()
    p_lat[sl] = torch.sigmoid(vl).float().cpu().numpy()
    y_enc[sl] = ye.float().cpu().numpy()
    p_enc[sl] = torch.sigmoid(ve).float().cpu().numpy()

  div, reldiv, H, has_gt1 = latents["div"], latents["reldiv"], latents["H"], latents["has_gt1"]
  recs = []
  for i, r in enumerate(store.rows):
    recs.append({
        "transition_id": r["transition_id"],
        "kernel_hash": r["kernel_hash"],
        "model_family": r["model_family"],
        "step": int(r["step"]),
        "H": int(H[i]),
        "true_valid": bool(r["valid"]),
        "true_y": float(r["y"]) if r["y_ok"] else None,
        "pred_y_latent": float(y_lat[i]),
        "pred_p_latent": float(p_lat[i]),
        "pred_y_encoder": float(y_enc[i]),
        "pred_p_encoder": float(p_enc[i]),
        "div": float(div[i]) if has_gt1[i] and math.isfinite(div[i]) else None,
        "reldiv": float(reldiv[i]) if has_gt1[i] and math.isfinite(reldiv[i]) else None,
    })
  return recs


# =================================================================================================== pure evaluation core
def group_by_kernel(records: list[dict]) -> dict[str, list[dict]]:
  by_k: dict[str, list[dict]] = defaultdict(list)
  for r in records:
    by_k[r["kernel_hash"]].append(r)
  # Deterministic order within kernel
  for kh in by_k:
    by_k[kh].sort(key=lambda r: str(r["transition_id"]))
  return dict(sorted(by_k.items()))


def select_top1_per_kernel(by_kernel: dict[str, list[dict]], *, score_mode: str = "latent",
                           valid_threshold: float = 0.5, beta: float = 0.0,
                           div_norm_stats: dict | None = None, horizon_norm: bool = False) -> list[dict]:
  """Select top-1 candidate per kernel using exact rollout_entries validity filter + optional -beta * z_norm_div penalty."""
  yk = f"pred_y_{score_mode}"
  pk = f"pred_p_{score_mode}"
  out = []
  for kh, cands in by_kernel.items():
    tv = [c["true_y"] for c in cands if c["true_valid"] and c["true_y"] is not None]
    oracle_best = max([0.0] + tv)
    pool = [c for c in cands if (c[pk] or 0.0) >= valid_threshold] or cands

    def cand_score(c: dict) -> tuple[float, str]:
      s = float(c[yk])
      if beta != 0.0 and div_norm_stats is not None and c["div"] is not None:
        if horizon_norm:
          mu, sd = div_norm_stats["per_h"].get(int(c["H"]), (div_norm_stats["mean"], div_norm_stats["std"]))
        else:
          mu, sd = div_norm_stats["mean"], div_norm_stats["std"]
        s -= beta * ((float(c["div"]) - mu) / sd)
      # deterministic tie-break (reverse transition_id so earliest lexicographic wins on exact tie)
      return (s, "")

    best_s = -float("inf")
    sel = pool[0]
    for c in pool:
      sc = cand_score(c)[0]
      if sc > best_s:
        best_s = sc
        sel = c

    sel_valid = bool(sel["true_valid"]) and sel["true_y"] is not None
    sel_true_y = float(sel["true_y"]) if sel_valid else None
    achieved_clamped = max(0.0, sel_true_y) if sel_valid else 0.0
    regret = float(oracle_best - achieved_clamped)
    bad_lt1x_or_inv = (not sel_valid) or (sel_true_y < 0.0)
    bad_valid_lt1x = sel_valid and (sel_true_y < 0.0)
    bad_invalid = not sel_valid
    abs_err = abs(float(sel[yk]) - sel_true_y) if sel_valid else None

    out.append({
        "kernel_hash": kh,
        "model_family": cands[0]["model_family"],
        "selected_transition_id": sel["transition_id"],
        "selected_H": int(sel["H"]),
        "oracle_best": float(oracle_best),
        "achieved_clamped": float(achieved_clamped),
        "regret": regret,
        "true_valid": sel_valid,
        "true_y": sel_true_y,
        "pred_y": float(sel[yk]),
        "pred_p": float(sel[pk]),
        "div": sel["div"],
        "reldiv": sel["reldiv"],
        "abs_err": abs_err,
        "bad_lt1x_or_inv": bool(bad_lt1x_or_inv),
        "bad_valid_lt1x": bool(bad_valid_lt1x),
        "bad_invalid": bool(bad_invalid),
    })
  return out


def compute_aurc(risks: np.ndarray, uncertainties: np.ndarray) -> dict:
  """Empirical Area Under Risk-Coverage curve (Geifman & El-Yaniv 2017):
  sort samples by ascending uncertainty; AURC = mean_{m=1..N} mean(risks[:m]).
  Compare against random ordering (AURC_random = mean(risks)) and oracle ordering (ascending risk)."""
  r = np.asarray(risks, np.float64)
  u = np.asarray(uncertainties, np.float64)
  n = len(r)
  if n == 0:
    return {"aurc": None, "aurc_random": None, "aurc_oracle": None, "e_aurc": None, "gain_vs_random": None}
  order = np.argsort(u, kind="mergesort")
  r_sorted = r[order]
  cum = np.cumsum(r_sorted) / np.arange(1, n + 1, dtype=np.float64)
  aurc = float(cum.mean())

  r_oracle = np.sort(r)
  cum_o = np.cumsum(r_oracle) / np.arange(1, n + 1, dtype=np.float64)
  aurc_oracle = float(cum_o.mean())
  aurc_rand = float(r.mean())
  return {
      "aurc": aurc,
      "aurc_random": aurc_rand,
      "aurc_oracle": aurc_oracle,
      "e_aurc": float(aurc - aurc_oracle),
      "gain_vs_random": float(aurc_rand - aurc),
      "rel_gain_vs_random": float((aurc_rand - aurc) / aurc_rand) if aurc_rand > 0 else 0.0,
  }


def bootstrap_aurc_gain(risks: np.ndarray, uncertainties: np.ndarray, n_boot: int = 5000, seed: int = 42) -> dict:
  """Bootstrap 95% CI & two-sided p-value for AURC_random - AURC_div (positive = div beats random)."""
  r = np.asarray(risks, np.float64)
  u = np.asarray(uncertainties, np.float64)
  n = len(r)
  base = compute_aurc(r, u)
  if n < 3:
    return {**base, "gain_ci95": None, "p_boot_two_sided": None}
  rng = np.random.default_rng(seed)
  idx = rng.integers(0, n, size=(n_boot, n))
  gains = np.empty(n_boot, np.float64)
  denom = np.arange(1, n + 1, dtype=np.float64)
  for b in range(n_boot):
    rb = r[idx[b]]
    ub = u[idx[b]]
    ord_b = np.argsort(ub, kind="mergesort")
    aurc_b = float((np.cumsum(rb[ord_b]) / denom).mean())
    gains[b] = float(rb.mean()) - aurc_b
  return {
      **base,
      "gain_ci95": _ci95(gains),
      "p_boot_two_sided": _p_boot_two_sided(gains),
  }


def evaluate_abstention(val_sel: list[dict], ood_sel: list[dict], coverages: Iterable[float] = DEFAULT_COVERAGES,
                        n_boot: int = 5000, seed: int = 42, div_key: str = "div") -> dict:
  """Fit tau_q strictly on VAL quantiles; evaluate risk-coverage, heuristic fallback, and selective-BEAM on test_ood."""
  v_divs = np.array([r[div_key] for r in val_sel if r[div_key] is not None], np.float64)
  o_rows = [r for r in ood_sel if r[div_key] is not None]
  n_ood = len(o_rows)
  o_div = np.array([r[div_key] for r in o_rows], np.float64)
  o_reg = np.array([r["regret"] for r in o_rows], np.float64)
  o_ora = np.array([r["oracle_best"] for r in o_rows], np.float64)
  o_bad = np.array([float(r["bad_lt1x_or_inv"]) for r in o_rows], np.float64)
  o_vlt1 = np.array([float(r["bad_valid_lt1x"]) for r in o_rows], np.float64)
  o_inv = np.array([float(r["bad_invalid"]) for r in o_rows], np.float64)
  o_err_mask = np.array([r["abs_err"] is not None for r in o_rows], dtype=bool)
  o_err = np.array([r["abs_err"] for r in o_rows if r["abs_err"] is not None], np.float64)

  # Same paired resample matrix across all coverage points
  rng = np.random.default_rng(seed)
  bidx = rng.integers(0, n_ood, size=(n_boot, n_ood))

  # Global correlations & AURC
  reg_med = float(np.median(o_reg))
  reg_q75 = float(np.quantile(o_reg, 0.75))
  corr = {
      "n_val_kernels": len(v_divs),
      "n_ood_kernels": n_ood,
      "val_div_median": float(np.median(v_divs)) if len(v_divs) else None,
      "ood_div_median": float(np.median(o_div)) if n_ood else None,
      "spearman_div_regret": _spearman_with_p(o_div, o_reg),
      "spearman_div_top1_abs_err": _spearman_with_p(o_div[o_err_mask], o_err),
      "spearman_div_oracle_best": _spearman_with_p(o_div, o_ora),
      "auroc_div_bad_lt1x_or_inv": auroc(o_bad.astype(int), o_div),
      "auroc_div_regret_gt_0": auroc((o_reg > 1e-12).astype(int), o_div),
      "auroc_div_regret_gt_median": auroc((o_reg > reg_med).astype(int), o_div),
      "auroc_div_regret_top_quartile": auroc((o_reg > reg_q75).astype(int), o_div),
      "per_family_spearman_div_regret": {},
  }
  for fam in OOD_FAMILIES:
    fm = np.array([r["model_family"] == fam for r in o_rows], dtype=bool)
    if fm.any():
      corr["per_family_spearman_div_regret"][fam] = {
          **_spearman_with_p(o_div[fm], o_reg[fm]),
          "mean_regret": float(o_reg[fm].mean()),
          "lt1x_rate": float(o_bad[fm].mean()),
          "div_median": float(np.median(o_div[fm])),
          "auroc_bad_lt1x": auroc(o_bad[fm].astype(int), o_div[fm]),
      }

  aurc_regret = bootstrap_aurc_gain(o_reg, o_div, n_boot=n_boot, seed=seed)
  aurc_lt1x = bootstrap_aurc_gain(o_bad, o_div, n_boot=n_boot, seed=seed)

  # Curves at VAL-calibrated thresholds tau_q
  val_calibrated_curve = []
  for q in coverages:
    q = float(q)
    tau = float("inf") if q >= 1.0 else float(np.quantile(v_divs, q))
    cov_m = o_div <= tau
    abs_m = ~cov_m
    n_cov = int(cov_m.sum())
    n_abs = int(abs_m.sum())
    cov_ood = float(n_cov / n_ood) if n_ood else 0.0

    # Covered-only & abstained-only risk
    cov_reg = float(o_reg[cov_m].mean()) if n_cov else None
    abs_reg = float(o_reg[abs_m].mean()) if n_abs else None
    cov_bad = float(o_bad[cov_m].mean()) if n_cov else None
    abs_bad = float(o_bad[abs_m].mean()) if n_abs else None

    # Heuristic-fallback hybrid: abstained kernels get heuristic (y=0.0 -> regret = oracle_best, lt1x = 0)
    heur_hyb_reg = float((o_reg[cov_m].sum() + o_ora[abs_m].sum()) / n_ood)
    heur_hyb_bad = float(o_bad[cov_m].sum() / n_ood)
    rand_heur_bad = float(cov_ood * o_bad.mean())

    # Selective-BEAM hybrid: abstained kernels get BEAM oracle (regret = 0.0, lt1x = 0)
    beam_hyb_reg = float(o_reg[cov_m].sum() / n_ood)
    rand_beam_reg = float(cov_ood * o_reg.mean())
    beam_delta = beam_hyb_reg - rand_beam_reg  # NEGATIVE = div-guided deferral beats random!

    # Paired bootstrap comparing div-guided selective-BEAM vs exact same-coverage random abstention in every resample
    bm = cov_m[bidx]            # [n_boot, n_ood]
    br = o_reg[bidx]            # [n_boot, n_ood]
    bb = o_bad[bidx]            # [n_boot, n_ood]
    bcov = bm.mean(1)
    b_beam_div = (br * bm).mean(1)
    b_beam_rand = bcov * br.mean(1)
    b_beam_delta = b_beam_div - b_beam_rand

    b_bad_div = (bb * bm).mean(1)
    b_bad_rand = bcov * bb.mean(1)
    b_bad_delta = b_bad_div - b_bad_rand

    val_calibrated_curve.append({
        "val_quantile_q": q,
        "tau_val": None if math.isinf(tau) else tau,
        "ood_coverage": cov_ood,
        "n_covered": n_cov,
        "n_abstained": n_abs,
        "covered_mean_regret": cov_reg,
        "abstained_mean_regret": abs_reg,
        "regret_covered_minus_abstained": (cov_reg - abs_reg) if (cov_reg is not None and abs_reg is not None) else None,
        "regret_covered_vs_abstained_mwu": _mannwhitney(o_reg[cov_m], o_reg[abs_m]) if (n_cov and n_abs) else None,
        "covered_lt1x_rate": cov_bad,
        "abstained_lt1x_rate": abs_bad,
        "covered_valid_lt1x_rate": float(o_vlt1[cov_m].mean()) if n_cov else None,
        "covered_invalid_rate": float(o_inv[cov_m].mean()) if n_cov else None,
        "heur_fallback_hybrid": {
            "mean_regret": heur_hyb_reg,
            "lt1x_rate": heur_hyb_bad,
            "random_same_cov_lt1x_rate": rand_heur_bad,
            "delta_lt1x_vs_random": float(heur_hyb_bad - rand_heur_bad),
            "delta_lt1x_vs_random_ci95": _ci95(b_bad_delta) if n_abs else [0.0, 0.0],
            "p_boot_lt1x_vs_random": _p_boot_two_sided(b_bad_delta) if n_abs else 1.0,
        },
        "selective_beam_hybrid": {
            "mean_regret": beam_hyb_reg,
            "random_same_cov_regret": rand_beam_reg,
            "delta_regret_vs_random": float(beam_delta),
            "delta_regret_vs_random_ci95": _ci95(b_beam_delta) if n_abs else [0.0, 0.0],
            "p_boot_vs_random": _p_boot_two_sided(b_beam_delta) if n_abs else 1.0,
            "pct_regret_reduction_vs_full": float(100.0 * (1.0 - beam_hyb_reg / o_reg.mean())) if o_reg.mean() > 0 else 0.0,
            "pct_regret_reduction_random": float(100.0 * (1.0 - cov_ood)),
        },
    })

  # Also report exact OOD-coverage points (q in coverages directly by rank on OOD div) for clean apples-to-apples
  # comparison across checkpoints whose VAL->OOD divergence shift differs (strictly labeled as rank-matched diagnostic)
  order = np.argsort(o_div, kind="mergesort")
  rank_matched_curve = []
  for q in coverages:
    m = max(1, int(round(q * n_ood)))
    cov_idx = order[:m]
    abs_idx = order[m:]
    cov_mask = np.zeros(n_ood, dtype=bool)
    cov_mask[cov_idx] = True
    cov_actual = float(m / n_ood)
    bm = cov_mask[bidx]
    br = o_reg[bidx]
    b_delta = (br * bm).mean(1) - bm.mean(1) * br.mean(1)
    beam_reg = float(o_reg[cov_idx].sum() / n_ood)
    rand_reg = float(cov_actual * o_reg.mean())
    rank_matched_curve.append({
        "target_ood_coverage": float(q),
        "actual_ood_coverage": cov_actual,
        "n_covered": int(m),
        "covered_mean_regret": float(o_reg[cov_idx].mean()),
        "abstained_mean_regret": float(o_reg[abs_idx].mean()) if len(abs_idx) else None,
        "covered_lt1x_rate": float(o_bad[cov_idx].mean()),
        "abstained_lt1x_rate": float(o_bad[abs_idx].mean()) if len(abs_idx) else None,
        "selective_beam_regret": beam_reg,
        "random_beam_regret": rand_reg,
        "delta_beam_regret_vs_random": float(beam_reg - rand_reg),
        "delta_beam_regret_ci95": _ci95(b_delta) if len(abs_idx) else [0.0, 0.0],
        "p_boot_vs_random": _p_boot_two_sided(b_delta) if len(abs_idx) else 1.0,
    })

  return {
      "div_key": div_key,
      "baseline_full_ood": {
          "mean_regret": float(o_reg.mean()),
          "median_regret": reg_med,
          "lt1x_or_invalid_rate": float(o_bad.mean()),
          "valid_lt1x_rate": float(o_vlt1.mean()),
          "invalid_rate": float(o_inv.mean()),
          "mean_oracle_best": float(o_ora.mean()),
      },
      "correlations": corr,
      "aurc_regret": aurc_regret,
      "aurc_lt1x": aurc_lt1x,
      "val_calibrated_curve": val_calibrated_curve,
      "rank_matched_ood_curve": rank_matched_curve,
  }


def fit_val_div_stats(val_records: list[dict]) -> dict:
  """Fit global and per-horizon mean/std of finite candidate divergence strictly on VAL."""
  vals = np.array([r["div"] for r in val_records if r["div"] is not None], np.float64)
  mu = float(vals.mean()) if len(vals) else 0.0
  sd = float(max(vals.std(ddof=0), 1e-8)) if len(vals) else 1.0
  per_h = {}
  for h in sorted({int(r["H"]) for r in val_records}):
    hv = np.array([r["div"] for r in val_records if int(r["H"]) == h and r["div"] is not None], np.float64)
    per_h[h] = (float(hv.mean()) if len(hv) else mu, float(max(hv.std(ddof=0), 1e-8)) if len(hv) else sd)
  return {"mean": mu, "std": sd, "n_val_rows": int(len(vals)), "per_h": per_h}


def evaluate_reranking(val_records: list[dict], ood_records: list[dict], *, score_mode: str = "latent",
                       betas: Iterable[float] = DEFAULT_BETAS, horizon_norm: bool = False,
                       n_boot: int = 5000, seed: int = 42) -> dict:
  """Tune beta strictly on VAL using VAL-only divergence normalization, then evaluate beta* once on test_ood."""
  div_stats = fit_val_div_stats(val_records)
  val_by_k = group_by_kernel(val_records)
  ood_by_k = group_by_kernel(ood_records)

  betas = [float(b) for b in betas]
  val_grid = []
  best_beta = betas[0]
  best_val_reg = float("inf")
  for b in betas:
    vsel = select_top1_per_kernel(val_by_k, score_mode=score_mode, beta=b, div_norm_stats=div_stats, horizon_norm=horizon_norm)
    vreg = float(np.mean([r["regret"] for r in vsel]))
    vbad = float(np.mean([r["bad_lt1x_or_inv"] for r in vsel]))
    vmean_h = float(np.mean([r["selected_H"] for r in vsel]))
    val_grid.append({"beta": b, "val_mean_regret": vreg, "val_lt1x_rate": vbad, "val_mean_selected_H": vmean_h})
    if vreg < best_val_reg - 1e-12:
      best_val_reg = vreg
      best_beta = b

  # Evaluate baseline (beta=0.0) and VAL-selected beta* ONCE on test_ood
  ood_b0 = select_top1_per_kernel(ood_by_k, score_mode=score_mode, beta=0.0, div_norm_stats=div_stats, horizon_norm=horizon_norm)
  ood_bs = select_top1_per_kernel(ood_by_k, score_mode=score_mode, beta=best_beta, div_norm_stats=div_stats, horizon_norm=horizon_norm)
  assert [r["kernel_hash"] for r in ood_b0] == [r["kernel_hash"] for r in ood_bs]

  n = len(ood_b0)
  r0 = np.array([r["regret"] for r in ood_b0], np.float64)
  rs = np.array([r["regret"] for r in ood_bs], np.float64)
  b0 = np.array([float(r["bad_lt1x_or_inv"]) for r in ood_b0], np.float64)
  bs = np.array([float(r["bad_lt1x_or_inv"]) for r in ood_bs], np.float64)
  dr = rs - r0  # NEGATIVE favours reranking (lower regret)
  db = bs - b0  # NEGATIVE favours reranking (fewer <1.0x picks)
  changed = np.array([a["selected_transition_id"] != b["selected_transition_id"] for a, b in zip(ood_b0, ood_bs)])

  rng = np.random.default_rng(seed)
  bidx = rng.integers(0, n, size=(n_boot, n))
  b_dr = dr[bidx].mean(1)
  b_db = db[bidx].mean(1)

  per_fam = {}
  for fam in OOD_FAMILIES:
    fm = np.array([r["model_family"] == fam for r in ood_b0], dtype=bool)
    if fm.any():
      per_fam[fam] = {
          "n": int(fm.sum()),
          "ood_regret_beta0": float(r0[fm].mean()),
          "ood_regret_betastar": float(rs[fm].mean()),
          "delta_regret": float(dr[fm].mean()),
          "wilcoxon_regret": _wilcoxon(dr[fm]),
          "ood_lt1x_beta0": float(b0[fm].mean()),
          "ood_lt1x_betastar": float(bs[fm].mean()),
          "delta_lt1x": float(db[fm].mean()),
          "n_changed": int(changed[fm].sum()),
      }

  return {
      "score_mode": score_mode,
      "horizon_norm": bool(horizon_norm),
      "val_div_stats": {"mean": div_stats["mean"], "std": div_stats["std"], "n_val_rows": div_stats["n_val_rows"],
                        "per_h": {str(k): list(v) for k, v in div_stats["per_h"].items()}},
      "val_grid": val_grid,
      "selected_beta_star": best_beta,
      "ood_eval_at_beta_star": {
          "n_kernels": n,
          "n_changed_selections": int(changed.sum()),
          "ood_regret_beta0": float(r0.mean()),
          "ood_regret_betastar": float(rs.mean()),
          "delta_regret": float(dr.mean()),
          "delta_regret_ci95": _ci95(b_dr),
          "p_boot_regret": _p_boot_two_sided(b_dr),
          "wilcoxon_regret": _wilcoxon(dr),
          "n_regret_improved": int((dr < -1e-12).sum()),
          "n_regret_worsened": int((dr > 1e-12).sum()),
          "n_regret_tied": int((np.abs(dr) <= 1e-12).sum()),
          "ood_lt1x_beta0": float(b0.mean()),
          "ood_lt1x_betastar": float(bs.mean()),
          "delta_lt1x": float(db.mean()),
          "delta_lt1x_ci95": _ci95(b_db),
          "p_boot_lt1x": _p_boot_two_sided(b_db),
          "wilcoxon_lt1x": _wilcoxon(db),
          "mean_selected_H_beta0": float(np.mean([r["selected_H"] for r in ood_b0])),
          "mean_selected_H_betastar": float(np.mean([r["selected_H"] for r in ood_bs])),
          "per_family": per_fam,
      },
  }


# ================================================================================================ CLI & checkpoint suite
def default_checkpoints() -> list[tuple[str, Path]]:
  cands = [
      ("best_jepa_ab2", JEPA_LAB / "runs/phase2/jepa_ab2/best_jepa_ab2.pt"),
      ("JEPA_SSL_finetune_f0.25_s42", JEPA_LAB / "runs/track_c/local_f025/sweep/JEPA_SSL_finetune_f0.25_s42/best_JEPA_SSL_finetune_f0.25_s42.pt"),
      ("JEPA_SSL_finetune_f0.25_s43", JEPA_LAB / "runs/track_c/local_f025/sweep/JEPA_SSL_finetune_f0.25_s43/best_JEPA_SSL_finetune_f0.25_s43.pt"),
      ("JEPA_SSL_finetune_f0.25_s44", JEPA_LAB / "runs/track_c/local_f025/sweep/JEPA_SSL_finetune_f0.25_s44/best_JEPA_SSL_finetune_f0.25_s44.pt"),
      ("JEPA_scratch_f0.25_s42", JEPA_LAB / "runs/track_c/local_f025/sweep/JEPA_scratch_f0.25_s42/best_JEPA_scratch_f0.25_s42.pt"),
      ("JEPA_scratch_f0.25_s43", JEPA_LAB / "runs/track_c/local_f025/sweep/JEPA_scratch_f0.25_s43/best_JEPA_scratch_f0.25_s43.pt"),
      ("JEPA_scratch_f0.25_s44", JEPA_LAB / "runs/track_c/local_f025/sweep/JEPA_scratch_f0.25_s44/best_JEPA_scratch_f0.25_s44.pt"),
      ("JEPA_SSL_probe_f0.25_s42", JEPA_LAB / "runs/track_c/local_f025/sweep/JEPA_SSL_probe_f0.25_s42/best_JEPA_SSL_probe_f0.25_s42.pt"),
      ("JEPA_SSL_probe_f0.25_s43", JEPA_LAB / "runs/track_c/local_f025/sweep/JEPA_SSL_probe_f0.25_s43/best_JEPA_SSL_probe_f0.25_s43.pt"),
      ("JEPA_SSL_probe_f0.25_s44", JEPA_LAB / "runs/track_c/local_f025/sweep/JEPA_SSL_probe_f0.25_s44/best_JEPA_SSL_probe_f0.25_s44.pt"),
      ("JEPA_SSL_finetune_f0.1_s42", JEPA_LAB / "runs/track_c/l4_v1/sweep/JEPA_SSL_finetune_f0.1_s42/best_JEPA_SSL_finetune_f0.1_s42.pt"),
      ("JEPA_scratch_f0.1_s42", JEPA_LAB / "runs/track_c/l4_v1/sweep/JEPA_scratch_f0.1_s42/best_JEPA_scratch_f0.1_s42.pt"),
      ("JEPA_SSL_probe_f0.1_s42", JEPA_LAB / "runs/track_c/l4_v1/sweep/JEPA_SSL_probe_f0.1_s42/best_JEPA_SSL_probe_f0.1_s42.pt"),
      ("JEPA_SSL_finetune_f1_s42", JEPA_LAB / "runs/track_c/g4_f100/sweep/JEPA_SSL_finetune_f1_s42/best_JEPA_SSL_finetune_f1_s42.pt"),
      ("JEPA_scratch_f1_s42", JEPA_LAB / "runs/track_c/g4_f100/sweep/JEPA_scratch_f1_s42/best_JEPA_scratch_f1_s42.pt"),
      ("JEPA_SSL_probe_f1_s42", JEPA_LAB / "runs/track_c/g4_f100/sweep/JEPA_SSL_probe_f1_s42/best_JEPA_SSL_probe_f1_s42.pt"),
  ]
  return [(name, p) for name, p in cands if p.exists()]


def run_suite(checkpoints: list[tuple[str, Path]], lance_uri: Path, splits_path: Path, *,
              gpu_id: str | None = DEFAULT_GPU_ID, backend_mode: str = "cuda_nvrtc",
              coverages: tuple[float, ...] = DEFAULT_COVERAGES, betas: tuple[float, ...] = DEFAULT_BETAS,
              n_boot: int = 5000, seed: int = 42, batch_size: int = 256,
              include_encoder_mode: bool = True, limit: int | None = None) -> dict:
  t_start = time.time()
  stores, data_meta = load_val_ood_stores(lance_uri, splits_path, backend_mode=backend_mode, gpu_id=gpu_id, limit=limit)
  print(f"[load] {time.time() - t_start:.1f}s | val={data_meta['val_rows']} ({data_meta['val_kernels']}k), "
        f"test_ood={data_meta['test_ood_rows']} ({data_meta['test_ood_kernels']}k)", flush=True)

  latent_cache: dict[str, dict[str, dict]] = {}
  results: dict[str, dict] = {}

  for label, ck_path in checkpoints:
    t0 = time.time()
    model, scaler, cfg = load_ckpt_model(ck_path, torch.device("cpu"))
    if not isinstance(model, JepaWorldModel):
      raise ValueError(f"{label} ({ck_path}) is not a JepaWorldModel ({type(model).__name__})")
    fp = _backbone_fingerprint(model, scaler)
    cache_hit = fp in latent_cache
    if not cache_hit:
      latent_cache[fp] = {
          "val": encode_and_rollout_store(model, stores["val"], scaler, bs=batch_size, max_h=4),
          "test_ood": encode_and_rollout_store(model, stores["test_ood"], scaler, bs=batch_size, max_h=4),
      }
    val_recs = score_store_with_critic(model, stores["val"], latent_cache[fp]["val"])
    ood_recs = score_store_with_critic(model, stores["test_ood"], latent_cache[fp]["test_ood"])

    # Candidate-level divergence vs critic error check (matches ssl_pretrain.py --mode uncertainty)
    cand_check = {}
    for sname, recs in (("val", val_recs), ("test_ood", ood_recs)):
      ok = [r for r in recs if r["true_valid"] and r["true_y"] is not None and r["div"] is not None]
      dv = np.array([r["div"] for r in ok], np.float64)
      er = np.array([abs(r["pred_y_latent"] - r["true_y"]) for r in ok], np.float64)
      cand_check[sname] = {**_spearman_with_p(dv, er), "div_median": float(np.median(dv)), "err_median": float(np.median(er))}

    val_by_k = group_by_kernel(val_recs)
    ood_by_k = group_by_kernel(ood_recs)

    modes = ("latent", "encoder") if include_encoder_mode else ("latent",)
    mode_res = {}
    for sm in modes:
      val_sel0 = select_top1_per_kernel(val_by_k, score_mode=sm, beta=0.0)
      ood_sel0 = select_top1_per_kernel(ood_by_k, score_mode=sm, beta=0.0)
      mode_res[sm] = {
          "abstention": evaluate_abstention(val_sel0, ood_sel0, coverages=coverages, n_boot=n_boot, seed=seed, div_key="div"),
          "abstention_reldiv": evaluate_abstention(val_sel0, ood_sel0, coverages=coverages, n_boot=n_boot, seed=seed, div_key="reldiv"),
          "reranking_global_znorm": evaluate_reranking(val_recs, ood_recs, score_mode=sm, betas=betas, horizon_norm=False, n_boot=n_boot, seed=seed),
          "reranking_horizon_znorm": evaluate_reranking(val_recs, ood_recs, score_mode=sm, betas=betas, horizon_norm=True, n_boot=n_boot, seed=seed),
      }

    dt = time.time() - t0
    ab = mode_res["latent"]["abstention"]
    rr = mode_res["latent"]["reranking_global_znorm"]
    print(f"[{label:28s}] {dt:5.1f}s (cache={cache_hit}) | reg={ab['baseline_full_ood']['mean_regret']:.4f} "
          f"lt1x={ab['baseline_full_ood']['lt1x_or_invalid_rate']:.3f} | "
          f"rho(div,reg)={ab['correlations']['spearman_div_regret']['rho']:+.3f} "
          f"aurc_gain={ab['aurc_regret']['gain_vs_random']:+.4f} (p={ab['aurc_regret']['p_boot_two_sided']:.4g}) | "
          f"beta*={rr['selected_beta_star']} d_reg={rr['ood_eval_at_beta_star']['delta_regret']:+.4f} "
          f"(p_wil={rr['ood_eval_at_beta_star']['wilcoxon_regret']['p']:.4g})", flush=True)

    results[label] = {
        "checkpoint": str(ck_path),
        "checkpoint_sha256": _sha_file(ck_path),
        "backbone_cache_hit": cache_hit,
        "elapsed_s": round(dt, 2),
        "candidate_uncertainty_check": cand_check,
        "modes": mode_res,
    }

  # Aggregate multi-seed f=0.25 summary if all 3 seeds exist
  seed_agg = {}
  for fam_prefix in ("JEPA_SSL_finetune_f0.25", "JEPA_scratch_f0.25", "JEPA_SSL_probe_f0.25"):
    keys = [f"{fam_prefix}_s{s}" for s in (42, 43, 44) if f"{fam_prefix}_s{s}" in results]
    if len(keys) == 3:
      def vals(fn):
        xs = [fn(results[k]) for k in keys]
        return {"mean": float(np.mean(xs)), "std": float(np.std(xs, ddof=1)), "per_seed": {k: float(v) for k, v in zip(keys, xs)}}
      seed_agg[fam_prefix] = {
          "n_seeds": 3,
          "ood_regret": vals(lambda r: r["modes"]["latent"]["abstention"]["baseline_full_ood"]["mean_regret"]),
          "ood_lt1x_rate": vals(lambda r: r["modes"]["latent"]["abstention"]["baseline_full_ood"]["lt1x_or_invalid_rate"]),
          "spearman_div_regret": vals(lambda r: r["modes"]["latent"]["abstention"]["correlations"]["spearman_div_regret"]["rho"]),
          "auroc_div_bad_lt1x": vals(lambda r: r["modes"]["latent"]["abstention"]["correlations"]["auroc_div_bad_lt1x_or_inv"]),
          "aurc_regret_gain_vs_random": vals(lambda r: r["modes"]["latent"]["abstention"]["aurc_regret"]["gain_vs_random"]),
          "aurc_lt1x_gain_vs_random": vals(lambda r: r["modes"]["latent"]["abstention"]["aurc_lt1x"]["gain_vs_random"]),
          "rerank_global_delta_regret": vals(lambda r: r["modes"]["latent"]["reranking_global_znorm"]["ood_eval_at_beta_star"]["delta_regret"]),
          "rerank_global_delta_lt1x": vals(lambda r: r["modes"]["latent"]["reranking_global_znorm"]["ood_eval_at_beta_star"]["delta_lt1x"]),
          "rerank_horizon_delta_regret": vals(lambda r: r["modes"]["latent"]["reranking_horizon_znorm"]["ood_eval_at_beta_star"]["delta_regret"]),
      }

  return _clean({
      "tool": "src/eval/eval_abstention_curve.py",
      "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
      "cpu_only": True,
      "n_boot": n_boot,
      "seed": seed,
      "coverages": list(coverages),
      "betas": list(betas),
      "data": data_meta,
      "total_wall_s": round(time.time() - t_start, 2),
      "checkpoints": results,
      "f025_3seed_summary": seed_agg,
  })


def main(argv=None) -> dict:
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument("--lance", type=Path, default=JEPA_LAB / "data/traces.lance")
  ap.add_argument("--splits", type=Path, default=JEPA_LAB / "data/splits.json")
  ap.add_argument("--gpu-id", default=DEFAULT_GPU_ID, help="Isolate a single GPU from traces.lance ('' to disable)")
  ap.add_argument("--backend-mode", default="cuda_nvrtc")
  ap.add_argument("--ckpt", action="append", default=[], help="Optional label=path (default: full Track C + AB2 suite)")
  ap.add_argument("--n-boot", type=int, default=5000)
  ap.add_argument("--seed", type=int, default=42)
  ap.add_argument("--batch-size", type=int, default=256)
  ap.add_argument("--threads", type=int, default=min(12, os.cpu_count() or 4))
  ap.add_argument("--limit", type=int, default=None)
  ap.add_argument("--out", type=Path, default=JEPA_LAB / "runs/track_c/abstention_analysis.json")
  a = ap.parse_args(argv)

  torch.set_num_threads(max(1, int(a.threads)))
  if a.ckpt:
    ckpts = []
    for item in a.ckpt:
      if "=" in item:
        lab, p = item.split("=", 1)
      else:
        p = item
        lab = Path(p).stem
      ckpts.append((lab, Path(p)))
  else:
    ckpts = default_checkpoints()

  res = run_suite(ckpts, a.lance, a.splits, gpu_id=(a.gpu_id or None), backend_mode=a.backend_mode,
                  n_boot=a.n_boot, seed=a.seed, batch_size=a.batch_size, limit=a.limit)
  a.out.parent.mkdir(parents=True, exist_ok=True)
  a.out.write_text(json.dumps(res, indent=2, allow_nan=False) + "\n")
  print(f"Wrote {a.out} ({a.out.stat().st_size} bytes) in {res['total_wall_s']}s", flush=True)
  return res


if __name__ == "__main__":
  main()
