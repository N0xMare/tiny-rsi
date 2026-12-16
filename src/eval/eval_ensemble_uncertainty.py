#!/usr/bin/env python3
"""v2.1 H2: offline Deep-Ensemble epistemic uncertainty vs single-model JEPA latent-rollout divergence (CPU-only).

Per kernel (val, test_ood [sm_120 n=881], optional one-shot virgin_ood [n=240]):
  * B2_AB2 Deep Ensemble (M seeds, Mx cost): per candidate s, y_m(s) = Critic_m(E_m(G_s), E_m(G_0)) (exactly the AB2
    root_g0_for_h1 view live jepa_search encoder_score uses); ensemble pick s*_ens = argmax mean_m y_m over the valid pool
    (mean_m p_m >= 0.5, else all candidates); epistemic uncertainty ens_std = std_m(y_m(s*_ens)) (population std, ddof=0),
    ens_var = ens_std^2, plus the kernel-mean std over ALL candidates (ens_kernel_mean_std; both logged).
  * JEPA single model (1x cost): pick s*_jepa = argmax Critic(P_phi^H(E(G_0), a_1..H), E(G_0)) and rollout divergence
    div = ||P_phi^H(E(G_0), a_1..H) - E(G_H)||_2 (definitions IDENTICAL to eval/eval_abstention_curve.py: same
    encode_and_rollout_store -> score_store_with_critic -> select_top1_per_kernel pipeline, root-anchored chains H <= 4).
  * JEPA ensemble (Jx cost, if >= 2 --jepa-ckpts): pick by mean latent critic; signals jepa_ens_div (mean div across members)
    and jepa_ens_std (std of member latent predictions).
Metrics (risk = regret = oracle_best - max(0, true_y(s*)), exactly eval_abstention_curve): rank-matched risk-coverage curves at
coverages 0.50..1.00, VAL-calibrated curves (tau_q = VAL quantile; zero test leakage), AURC / E-AURC / relative AURC gain vs random,
fraction of regret eliminated at 80 % coverage (selective-BEAM: abstained kernels deferred to the BEAM oracle), 10k paired kernel
bootstrap 95 % CIs + Wilcoxon p comparing 1x JEPA rollout divergence vs Mx B2_AB2 ensemble std (both on the SAME ensemble picks and
as complete own-pick systems), Spearman orthogonality rho(div, ens_std) and the combined signal z(div) + z(ens_std) with (mu, sd)
fit on VAL only.

Leakage & safety: CPU-only (CUDA_VISIBLE_DEVICES="" before torch); every calibration quantity (tau_q, z-normalisation) is a
function of VAL kernels only (fit_val_calibration asserts it); virgin OOD is read only with a verified lock digest AND a separate
one-shot v2.1 ledger (the frozen Track C ledger runs/track_c/**/virgin_eval_ledger.json is refused, never written).

  CUDA_VISIBLE_DEVICES="" src/.venv/bin/python src/eval/eval_ensemble_uncertainty.py \
    --ensemble-ckpts runs/track_c/g4_f100/sweep/B2_AB2_scratch_f1_s4{2,3,4}/best_*.pt runs/v21/ensemble_b2/sweep/B2_AB2_scratch_f1_s4{5,6}/best_*.pt \
    --jepa-ckpts runs/phase2/jepa_ab2/best_jepa_ab2.pt runs/track_c/g4_f100/sweep/JEPA_SSL_finetune_f1_s42/best_JEPA_SSL_finetune_f1_s42.pt \
    --lance runs/phase3/traces_backup_5060ti/traces.lance.bak-20261212T204623-8440 --splits data/splits.json --out-dir runs/v21/h2_ensemble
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

import numpy as np
import torch
from scipy.stats import spearmanr, wilcoxon

JEPA_LAB = Path(__file__).resolve().parents[1]
if str(JEPA_LAB) not in sys.path:
  sys.path.insert(0, str(JEPA_LAB))

import eval.eval_abstention_curve as AC  # noqa: E402
from models.dataset import TraceStore, collate_graphs, load_splits, read_lance_rows  # noqa: E402

DEFAULT_COVERAGES = tuple(round(0.50 + 0.05 * i, 2) for i in range(11))     # 0.50, 0.55, ..., 1.00
VAL_QUANTILES = (1.0, 0.9, 0.8, 0.7, 0.5)
VIRGIN_FAMILIES = ("vit", "mamba_ssm")
DEFAULT_LANCE = JEPA_LAB / "runs/phase3/traces_backup_5060ti/traces.lance.bak-20261212T204623-8440"
FROZEN_LEDGER_MARKERS = ("runs/track_c/",)        # Track C's frozen ledgers are never touched by v2.1


def _clean(x):
  return AC._clean(x)


def _sha_file(p: Path) -> str:
  return AC._sha_file(Path(p))


# ======================================================================================================== virgin & ledger
def load_virgin_rows_locked(virgin_lance, lock_path, splits_path=None) -> tuple[list[dict], dict]:
  """Read virgin OOD rows ONLY for the locked kernel set after verifying the lock digest (sha256 of sorted hashes, same rule as
  models/ssl_pretrain.load_virgin_store); fails closed on digest mismatch, non-virgin families or overlap with splits.json."""
  lock = json.loads(Path(lock_path).read_text())
  allowed = set(lock["kernel_hashes"])
  dig = hashlib.sha256("\n".join(sorted(allowed)).encode()).hexdigest()
  if not lock.get("locked", False) or dig != lock["kernel_hash_sha256"]:
    raise RuntimeError(f"VIRGIN LOCK: digest mismatch or unlocked lock file ({dig[:12]} != {str(lock.get('kernel_hash_sha256'))[:12]})")
  if splits_path is not None:
    sets = load_splits(splits_path)["_sets"]
    ov = allowed & set().union(*sets.values())
    if ov:
      raise RuntimeError(f"VIRGIN LOCK: {len(ov)} locked virgin kernels also appear in splits.json")
  rows = [r for r in read_lance_rows(virgin_lance) if r["kernel_hash"] in allowed]
  fams = {r.get("model_family") for r in rows}
  if not fams <= set(VIRGIN_FAMILIES):
    raise RuntimeError(f"VIRGIN LOCK: non-virgin families {sorted(fams - set(VIRGIN_FAMILIES))}")
  return rows, {"virgin_lance": str(virgin_lance), "virgin_lock": str(lock_path), "lock_digest": dig, "lock_count": len(allowed),
                "virgin_rows": len(rows), "virgin_kernels": len({r["kernel_hash"] for r in rows})}


def check_ledger_path(ledger) -> Path:
  p = Path(ledger).resolve()
  s = str(p).replace(os.sep, "/")
  if any(m in s for m in FROZEN_LEDGER_MARKERS) or p.name == "virgin_eval_ledger.json":
    raise RuntimeError(f"LEDGER GUARD: refusing frozen Track C ledger {p}; pass a separate v2.1 ledger path")
  return p


def ledger_key(ckpt_shas: list[str]) -> str:
  return hashlib.sha256(("ensemble_uncertainty:" + "\n".join(sorted(ckpt_shas))).encode()).hexdigest()


def ledger_check(ledger: Path, key: str, force: bool) -> dict:
  led = json.loads(ledger.read_text()) if ledger.exists() else {"policy": "v2.1 H2 one-shot virgin OOD ledger", "entries": []}
  if any(e.get("key") == key for e in led["entries"]) and not force:
    raise RuntimeError(f"virgin OOD already evaluated for checkpoint set {key[:12]} (one-shot policy; --force-reeval is logged)")
  return led


def ledger_add(ledger: Path, led: dict, entry: dict):
  led["entries"].append(entry)
  ledger.parent.mkdir(parents=True, exist_ok=True)
  tmp = ledger.with_name(f".{ledger.name}.{os.getpid()}.tmp")
  tmp.write_text(json.dumps(led, indent=1))
  os.replace(tmp, ledger)


# ===================================================================================================== per-model inference
def is_world_model(model) -> bool:
  return hasattr(model, "predictor") and hasattr(model, "action_enc")


def store_horizons(store: TraceStore, max_h: int = 4) -> np.ndarray:
  return np.array([c["H"] for c in store.build_chains(max_h=max_h, root_only=True)], np.int32)


@torch.no_grad()
def b2_row_predictions(model, store: TraceStore, scaler, bs: int = 256) -> dict:
  """Per store row i: (y, p) = Critic(E(G_{t+1}^i), E(G_0^root(i))) -- the AB2 root_g0_for_h1 view (SupervisedGraphBaseline._z:
  rows without a compiled G_{t+1} fall back to z1 = z0). Unique graphs encoded once, sorted by node count (exact outputs)."""
  model.eval()
  n = len(store.rows)
  rk = [store.root_graph_key(i) for i in range(n)]
  need: dict[tuple, tuple] = {}
  for i, r in enumerate(store.rows):
    for g in (rk[i], r["g_t1"]):
      if g is not None and (g, tuple(r["gpu_raw"])) not in need:
        need[(g, tuple(r["gpu_raw"]))] = (store.graphs[g], r["gpu"])
  keys = sorted(need, key=lambda k: int(need[k][0]["num_nodes"]))
  enc = {}
  for i in range(0, len(keys), bs):
    sub = keys[i:i + bs]
    zs = model.encoder(collate_graphs([need[k][0] for k in sub], [need[k][1] for k in sub], scaler)).float().cpu()
    enc.update(zip(sub, zs))
  z0 = torch.stack([enc[(rk[i], tuple(r["gpu_raw"]))] for i, r in enumerate(store.rows)]) if n else torch.zeros(0)
  z1 = torch.stack([enc[(r["g_t1"], tuple(r["gpu_raw"]))] if r["g_t1"] is not None else z0[i] for i, r in enumerate(store.rows)]) if n else z0
  y = np.zeros(n, np.float64)
  p = np.zeros(n, np.float64)
  for i in range(0, n, 1024):
    yy, vv = model.critic(z1[i:i + 1024], z0[i:i + 1024])
    y[i:i + 1024] = yy.float().numpy()
    p[i:i + 1024] = torch.sigmoid(vv).float().numpy()
  return {"y": y, "p": p, "n_unique_graphs": len(keys)}


def member_row_predictions(model, store: TraceStore, scaler, view: str = "auto", bs: int = 256) -> dict:
  """Unified per-row prediction of one checkpoint. view: 'auto' (B2 -> 'encoder_root', JEPA -> 'latent'), 'encoder_root' (B2 /
  JEPA encoder+critic with root G_0 context), 'latent' / 'encoder' (JEPA, eval_abstention_curve definitions). JEPA views also
  return div / reldiv (NaN where G_H was not observed)."""
  t = time.perf_counter()
  if view == "auto":
    view = "latent" if is_world_model(model) else "encoder_root"
  if view == "encoder_root":
    out = b2_row_predictions(model, store, scaler, bs=bs)
    out.update(view=view, div=None, reldiv=None)
  else:
    if not is_world_model(model):
      raise ValueError(f"view={view} needs a JEPA world model; {type(model).__name__} supports encoder_root only")
    lat = AC.encode_and_rollout_store(model, store, scaler, bs=bs, max_h=4)
    recs = AC.score_store_with_critic(model, store, lat)
    out = {"y": np.array([r[f"pred_y_{view}"] for r in recs], np.float64), "p": np.array([r[f"pred_p_{view}"] for r in recs], np.float64),
           "div": np.array([np.nan if r["div"] is None else r["div"] for r in recs], np.float64),
           "reldiv": np.array([np.nan if r["reldiv"] is None else r["reldiv"] for r in recs], np.float64),
           "view": view, "n_unique_graphs": lat["n_unique_graphs"]}
  out["wall_s"] = time.perf_counter() - t
  return out


def base_records(store: TraceStore) -> list[dict]:
  H = store_horizons(store)
  return [{"transition_id": r["transition_id"], "kernel_hash": r["kernel_hash"], "model_family": r["model_family"],
           "step": int(r["step"]), "H": int(H[i]), "true_valid": bool(r["valid"]), "true_y": float(r["y"]) if r["y_ok"] else None,
           "_i": i} for i, r in enumerate(store.rows)]


# ======================================================================================================== selection & signals
def ensemble_stats(Y: np.ndarray, P: np.ndarray) -> dict:
  """Y, P: [M, n] member predictions -> mean / std (ddof=0) / var per candidate."""
  Y = np.asarray(Y, np.float64)
  P = np.asarray(P, np.float64)
  return {"mean_y": Y.mean(0), "mean_p": P.mean(0), "std_y": Y.std(0, ddof=0), "var_y": Y.var(0, ddof=0)}


def select_with(records: list[dict], y: np.ndarray, p: np.ndarray, key: str = "x") -> list[dict]:
  """Top-1 per kernel with the EXACT eval_abstention_curve.select_top1_per_kernel rule (valid pool p >= 0.5, argmax y, same
  regret / <1.0x definitions) on arbitrary per-row scores; adds the selected row index `_i`."""
  recs = []
  for r in records:
    i = r["_i"]
    recs.append({**r, f"pred_y_{key}": float(y[i]), f"pred_p_{key}": float(p[i]), "div": None, "reldiv": None})
  sel = AC.select_top1_per_kernel(AC.group_by_kernel(recs), score_mode=key)
  tid2i = {r["transition_id"]: r["_i"] for r in records}
  for s in sel:
    s["_i"] = tid2i[s["selected_transition_id"]]
  return sel


def kernel_mean(records: list[dict], v: np.ndarray) -> dict[str, float]:
  acc = defaultdict(list)
  for r in records:
    x = v[r["_i"]]
    if np.isfinite(x):
      acc[r["kernel_hash"]].append(float(x))
  return {k: float(np.mean(x)) for k, x in acc.items()}


# ============================================================================================================= metrics core
def fit_val_calibration(val_signals: dict[str, np.ndarray], val_kernels: list[str], split_sets: dict | None = None,
                        quantiles=VAL_QUANTILES) -> dict:
  """(mu, sd) + tau_q per signal from VAL kernels ONLY. Fails closed if any kernel is not a splits.json val kernel."""
  if split_sets is not None:
    bad = [k for k in val_kernels if k not in split_sets["val"] or any(k in v for s, v in split_sets.items() if s != "val")]
    if bad:
      raise RuntimeError(f"CALIBRATION LEAK: {len(bad)} non-val kernels passed to fit_val_calibration")
  out = {"n_val_kernels": len(val_kernels), "val_kernel_hashes_sha256": hashlib.sha256("\n".join(sorted(val_kernels)).encode()).hexdigest(),
         "signals": {}}
  for name, v in val_signals.items():
    v = np.asarray(v, np.float64)
    v = v[np.isfinite(v)]
    if not len(v):
      out["signals"][name] = {"mu": 0.0, "sd": 1.0, "n": 0, "tau": {}}
      continue
    out["signals"][name] = {"mu": float(v.mean()), "sd": float(max(v.std(ddof=0), 1e-8)), "n": int(len(v)),
                            "tau": {str(float(q)): (None if q >= 1.0 else float(np.quantile(v, q))) for q in quantiles}}
  return out


def zscore(v: np.ndarray, cal: dict, name: str) -> np.ndarray:
  s = cal["signals"][name]
  return (np.asarray(v, np.float64) - s["mu"]) / s["sd"]


def aurc_from_order(r: np.ndarray, u: np.ndarray) -> float:
  n = len(r)
  o = np.argsort(u, kind="mergesort")
  return float((np.cumsum(r[o]) / np.arange(1, n + 1)).mean())


def _boot_aurc(r: np.ndarray, u: np.ndarray, bidx: np.ndarray) -> np.ndarray:
  """AURC on every bootstrap resample (vectorised: stable argsort per row)."""
  rb = r[bidx]
  ub = u[bidx]
  o = np.argsort(ub, axis=1, kind="stable")
  rs = np.take_along_axis(rb, o, axis=1)
  return (np.cumsum(rs, axis=1) / np.arange(1, r.shape[0] + 1)).mean(1)


def rank_cov_mask(u: np.ndarray, q: float) -> np.ndarray:
  n = len(u)
  m = max(1, int(round(q * n)))
  mask = np.zeros(n, bool)
  mask[np.argsort(u, kind="mergesort")[:m]] = True
  return mask


def risk_coverage(reg: np.ndarray, bad: np.ndarray, u: np.ndarray, coverages=DEFAULT_COVERAGES) -> list[dict]:
  """Rank-matched curve: cover the round(q n) least-uncertain kernels (exact same coverage for every signal)."""
  tot = float(reg.sum())
  out = []
  for q in coverages:
    m = rank_cov_mask(u, q)
    out.append({"coverage": float(q), "actual_coverage": float(m.mean()), "n_covered": int(m.sum()),
                "covered_mean_regret": float(reg[m].mean()), "abstained_mean_regret": float(reg[~m].mean()) if (~m).any() else None,
                "covered_lt1x_rate": float(bad[m].mean()), "abstained_lt1x_rate": float(bad[~m].mean()) if (~m).any() else None,
                "selective_beam_regret": float(reg[m].sum() / len(reg)), "random_beam_regret": float(m.mean() * reg.mean()),
                "regret_eliminated_frac": float(reg[~m].sum() / tot) if tot > 0 else 0.0})
  return out


def val_calibrated_curve(reg: np.ndarray, bad: np.ndarray, u: np.ndarray, taus: dict) -> list[dict]:
  out = []
  tot = float(reg.sum())
  for q, tau in taus.items():
    m = np.ones(len(u), bool) if tau is None else (u <= tau)
    out.append({"val_quantile_q": float(q), "tau_val": tau, "coverage": float(m.mean()), "n_covered": int(m.sum()),
                "covered_mean_regret": float(reg[m].mean()) if m.any() else None,
                "covered_lt1x_rate": float(bad[m].mean()) if m.any() else None,
                "selective_beam_regret": float(reg[m].sum() / len(reg)),
                "random_beam_regret": float(m.mean() * reg.mean()),
                "regret_eliminated_frac": float(reg[~m].sum() / tot) if tot > 0 else 0.0})
  return out


def _wilcoxon(d: np.ndarray) -> dict:
  return AC._wilcoxon(d)


def signal_report(reg: np.ndarray, bad: np.ndarray, u: np.ndarray, bidx: np.ndarray, taus: dict | None = None,
                  coverages=DEFAULT_COVERAGES, cov_star: float = 0.8) -> dict:
  """AURC (regret + <1.0x) with paired-bootstrap gain CI vs random, rank-matched + VAL-calibrated curves, regret eliminated @80%."""
  reg = np.asarray(reg, np.float64)
  bad = np.asarray(bad, np.float64)
  u = np.asarray(u, np.float64)
  base = AC.compute_aurc(reg, u)
  b_aurc = _boot_aurc(reg, u, bidx)
  b_gain = reg[bidx].mean(1) - b_aurc
  m80 = rank_cov_mask(u, cov_star)
  tot = float(reg.sum())
  b_elim = (reg[bidx] * ~m80[bidx]).sum(1) / np.maximum(reg[bidx].sum(1), 1e-12)
  return {**base, "gain_ci95": AC._ci95(b_gain), "p_boot_gain": AC._p_boot_two_sided(b_gain),
          "aurc_lt1x": AC.compute_aurc(bad, u),
          f"regret_eliminated_at_{int(round(cov_star * 100))}": float(reg[~m80].sum() / tot) if tot > 0 else 0.0,
          f"regret_eliminated_at_{int(round(cov_star * 100))}_ci95": AC._ci95(b_elim),
          f"regret_eliminated_at_{int(round(cov_star * 100))}_random": float(1.0 - m80.mean()),
          "spearman_signal_regret": AC._spearman_with_p(u, reg),
          "auroc_signal_bad_lt1x": AC.auroc(bad.astype(int), u),
          "rank_matched_curve": risk_coverage(reg, bad, u, coverages),
          "val_calibrated_curve": val_calibrated_curve(reg, bad, u, taus) if taus else None}


def paired_signal_comparison(reg: np.ndarray, uA: np.ndarray, uB: np.ndarray, bidx: np.ndarray, cov_star: float = 0.8) -> dict:
  """Same picks (same risks), two uncertainty signals. delta = A - B; AURC: NEGATIVE favours A; regret eliminated: POSITIVE favours A."""
  reg = np.asarray(reg, np.float64)
  dA = AC.compute_aurc(reg, uA)["aurc"] - AC.compute_aurc(reg, uB)["aurc"]
  b = _boot_aurc(reg, uA, bidx) - _boot_aurc(reg, uB, bidx)
  mA, mB = rank_cov_mask(uA, cov_star), rank_cov_mask(uB, cov_star)
  tot = max(float(reg.sum()), 1e-12)
  elim = float((reg * (~mA)).sum() / tot - (reg * (~mB)).sum() / tot)
  rb = reg[bidx]
  b_el = ((rb * ~mA[bidx]).sum(1) - (rb * ~mB[bidx]).sum(1)) / np.maximum(rb.sum(1), 1e-12)
  d_k = reg * (mA.astype(float) - mB.astype(float))       # per-kernel covered-regret difference at matched 80 % coverage
  return {"delta_aurc": float(dA), "delta_aurc_ci95": AC._ci95(b), "p_boot_delta_aurc": AC._p_boot_two_sided(b),
          "delta_regret_eliminated_at_80": elim, "delta_regret_eliminated_at_80_ci95": AC._ci95(b_el),
          "p_boot_delta_regret_eliminated": AC._p_boot_two_sided(b_el),
          "wilcoxon_covered_regret_at_80": _wilcoxon(d_k), "spearman_A_B": AC._spearman_with_p(uA, uB)}


def paired_system_comparison(regA: np.ndarray, uA: np.ndarray, regB: np.ndarray, uB: np.ndarray, bidx: np.ndarray,
                             cov_star: float = 0.8) -> dict:
  """Two complete systems (own picks + own signal) on the same kernels. delta = A - B (NEGATIVE AURC / regret favours A)."""
  regA, regB = np.asarray(regA, np.float64), np.asarray(regB, np.float64)
  aA, aB = AC.compute_aurc(regA, uA)["aurc"], AC.compute_aurc(regB, uB)["aurc"]
  b = _boot_aurc(regA, uA, bidx) - _boot_aurc(regB, uB, bidx)
  mA, mB = rank_cov_mask(uA, cov_star), rank_cov_mask(uB, cov_star)
  sA, sB = regA * mA, regB * mB                                     # selective-BEAM per-kernel regret at 80 % coverage
  b_s = sA[bidx].mean(1) - sB[bidx].mean(1)
  b_f = regA[bidx].mean(1) - regB[bidx].mean(1)
  return {"aurc_A": aA, "aurc_B": aB, "delta_aurc": float(aA - aB), "delta_aurc_ci95": AC._ci95(b), "p_boot_delta_aurc": AC._p_boot_two_sided(b),
          "full_coverage_regret_A": float(regA.mean()), "full_coverage_regret_B": float(regB.mean()),
          "delta_full_regret": float(regA.mean() - regB.mean()), "delta_full_regret_ci95": AC._ci95(b_f),
          "wilcoxon_full_regret": _wilcoxon(regA - regB),
          "selective_beam_regret_at_80_A": float(sA.mean()), "selective_beam_regret_at_80_B": float(sB.mean()),
          "delta_selective_beam_regret_at_80": float(sA.mean() - sB.mean()), "delta_selective_beam_regret_at_80_ci95": AC._ci95(b_s),
          "p_boot_delta_selective_beam_regret_at_80": AC._p_boot_two_sided(b_s), "wilcoxon_selective_beam_regret_at_80": _wilcoxon(sA - sB)}


# ========================================================================================================== split evaluation
def split_kernel_table(records: list[dict], ens: dict, jepas: dict[str, dict], jepa_ens: dict | None) -> dict:
  """All systems' picks + signals per kernel on one split. Returns {system: {kernel_hash: {...}}}."""
  out = {}
  sel = select_with(records, ens["mean_y"], ens["mean_p"], "ens")
  k_std = kernel_mean(records, ens["std_y"])
  out["b2_ensemble"] = {}
  for s in sel:
    i = s["_i"]
    d = {"regret": s["regret"], "bad": float(s["bad_lt1x_or_inv"]), "model_family": s["model_family"], "selected_H": s["selected_H"],
         "ens_std": float(ens["std_y"][i]), "ens_var": float(ens["var_y"][i]), "ens_kernel_mean_std": k_std.get(s["kernel_hash"]),
         "ens_mean_y": float(ens["mean_y"][i])}
    for lab, j in jepas.items():
      d[f"div[{lab}]"] = float(j["div"][i])
    if jepa_ens is not None:
      d["jepa_ens_div"] = float(jepa_ens["div_mean"][i])
      d["jepa_ens_std"] = float(jepa_ens["std_y"][i])
    out["b2_ensemble"][s["kernel_hash"]] = d
  for lab, j in jepas.items():
    out[f"jepa[{lab}]"] = {}
    for s in select_with(records, j["y"], j["p"], "jepa"):
      i = s["_i"]
      out[f"jepa[{lab}]"][s["kernel_hash"]] = {"regret": s["regret"], "bad": float(s["bad_lt1x_or_inv"]), "selected_H": s["selected_H"],
                                               "model_family": s["model_family"], "div": float(j["div"][i]),
                                               "ens_std": float(ens["std_y"][i])}
  if jepa_ens is not None:
    out["jepa_ensemble"] = {}
    for s in select_with(records, jepa_ens["mean_y"], jepa_ens["mean_p"], "jens"):
      i = s["_i"]
      out["jepa_ensemble"][s["kernel_hash"]] = {"regret": s["regret"], "bad": float(s["bad_lt1x_or_inv"]), "selected_H": s["selected_H"],
                                                "model_family": s["model_family"], "jepa_ens_div": float(jepa_ens["div_mean"][i]),
                                                "jepa_ens_std": float(jepa_ens["std_y"][i]), "ens_std": float(ens["std_y"][i])}
  return out


def _signal_specs(jepa_labels: list[str], has_jepa_ens: bool) -> list[tuple[str, str, str]]:
  """(signal_name, system, field) evaluated for abstention. Combined signals are derived later."""
  specs = [("ens_std@ens", "b2_ensemble", "ens_std"), ("ens_kernel_mean_std@ens", "b2_ensemble", "ens_kernel_mean_std")]
  for lab in jepa_labels:
    specs += [(f"div[{lab}]@ens", "b2_ensemble", f"div[{lab}]"), (f"div[{lab}]@own", f"jepa[{lab}]", "div"),
              (f"ens_std@jepa[{lab}]", f"jepa[{lab}]", "ens_std")]
  if has_jepa_ens:
    specs += [("jepa_ens_div@ens", "b2_ensemble", "jepa_ens_div"), ("jepa_ens_div@own", "jepa_ensemble", "jepa_ens_div"),
              ("jepa_ens_std@own", "jepa_ensemble", "jepa_ens_std")]
  return specs


def evaluate_split(table: dict, cal: dict, specs: list, jepa_labels: list[str], has_jepa_ens: bool, n_boot: int, seed: int,
                   coverages=DEFAULT_COVERAGES) -> dict:
  """Metrics on one evaluation split given VAL calibration `cal` (fit beforehand on VAL only)."""
  systems = list(table)
  common = sorted(set.intersection(*[set(table[s]) for s in systems]))
  keep = []
  for k in common:
    vals = [table[sys_][k][f] for _, sys_, f in specs]
    if all(v is not None and np.isfinite(v) for v in vals):
      keep.append(k)
  n = len(keep)
  res = {"n_kernels_common": len(common), "n_kernels_eval": n, "n_dropped_nonfinite_signal": len(common) - n,
         "eval_kernel_hashes_sha256": hashlib.sha256("\n".join(keep).encode()).hexdigest()}
  if n < 3:
    res["error"] = "fewer than 3 kernels with finite signals"
    return res
  rng = np.random.default_rng(seed)
  bidx = rng.integers(0, n, size=(n_boot, n))
  col = lambda sys_, f: np.array([table[sys_][k][f] for k in keep], np.float64)
  sig = {name: col(sys_, f) for name, sys_, f in specs}
  sys_reg = {s: col(s, "regret") for s in systems}
  sys_bad = {s: col(s, "bad") for s in systems}
  sig_sys = {name: sys_ for name, sys_, _ in specs}
  # combined signals z(div) + z(ens_std) with VAL-only (mu, sd)
  for lab in jepa_labels:
    for where, sys_, dn, en in ((f"@ens", "b2_ensemble", f"div[{lab}]@ens", "ens_std@ens"),
                                (f"@own", f"jepa[{lab}]", f"div[{lab}]@own", f"ens_std@jepa[{lab}]")):
      name = f"z(div[{lab}])+z(ens_std){where}"
      sig[name] = zscore(sig[dn], cal, dn) + zscore(sig[en], cal, en)
      sig_sys[name] = sys_
  rng2 = np.random.default_rng(seed + 1)
  sig["random@ens"] = rng2.random(n)
  sig_sys["random@ens"] = "b2_ensemble"
  res["systems"] = {s: {"mean_regret": float(sys_reg[s].mean()), "median_regret": float(np.median(sys_reg[s])),
                        "lt1x_or_invalid_rate": float(sys_bad[s].mean())} for s in systems}
  res["signals"] = {}
  for name, u in sig.items():
    s = sig_sys[name]
    taus = cal["signals"].get(name, {}).get("tau") if name in cal["signals"] else None
    res["signals"][name] = {"system": s, "cost_multiplier": _cost(name), **signal_report(sys_reg[s], sys_bad[s], u, bidx, taus, coverages)}
  # orthogonality
  orth = {}
  for lab in jepa_labels:
    orth[f"div[{lab}]_vs_ens_std@ens"] = AC._spearman_with_p(sig[f"div[{lab}]@ens"], sig["ens_std@ens"])
    orth[f"div[{lab}]_vs_ens_std@jepa_pick"] = AC._spearman_with_p(sig[f"div[{lab}]@own"], sig[f"ens_std@jepa[{lab}]"])
  if has_jepa_ens:
    orth["jepa_ens_div_vs_ens_std@ens"] = AC._spearman_with_p(sig["jepa_ens_div@ens"], sig["ens_std@ens"])
  res["orthogonality_spearman"] = orth
  # headline paired comparisons: 1x JEPA rollout divergence vs Mx B2_AB2 ensemble std
  comp = {}
  for lab in jepa_labels:
    comp[f"same_picks(ens): div[{lab}] vs ens_std"] = paired_signal_comparison(sys_reg["b2_ensemble"], sig[f"div[{lab}]@ens"], sig["ens_std@ens"], bidx)
    comp[f"same_picks(ens): z(div[{lab}])+z(ens_std) vs ens_std"] = paired_signal_comparison(
        sys_reg["b2_ensemble"], sig[f"z(div[{lab}])+z(ens_std)@ens"], sig["ens_std@ens"], bidx)
    comp[f"same_picks(jepa[{lab}]): div vs ens_std"] = paired_signal_comparison(sys_reg[f"jepa[{lab}]"], sig[f"div[{lab}]@own"],
                                                                                 sig[f"ens_std@jepa[{lab}]"], bidx)
    comp[f"systems: jepa[{lab}]+div (1x) vs b2_ensemble+ens_std (Mx)"] = paired_system_comparison(
        sys_reg[f"jepa[{lab}]"], sig[f"div[{lab}]@own"], sys_reg["b2_ensemble"], sig["ens_std@ens"], bidx)
  if has_jepa_ens:
    comp["systems: jepa_ensemble+jepa_ens_div (Jx) vs b2_ensemble+ens_std (Mx)"] = paired_system_comparison(
        sys_reg["jepa_ensemble"], sig["jepa_ens_div@own"], sys_reg["b2_ensemble"], sig["ens_std@ens"], bidx)
    comp["same_picks(ens): jepa_ens_div vs ens_std"] = paired_signal_comparison(sys_reg["b2_ensemble"], sig["jepa_ens_div@ens"], sig["ens_std@ens"], bidx)
  res["paired_comparisons"] = comp
  # per-family regret of the systems
  fams = sorted({table["b2_ensemble"][k]["model_family"] for k in keep})
  res["per_family"] = {f: {s: {"n": int(sum(1 for k in keep if table[s][k]["model_family"] == f)),
                               "mean_regret": float(np.mean([table[s][k]["regret"] for k in keep if table[s][k]["model_family"] == f]))}
                           for s in systems} for f in fams}
  res["_keep"] = keep
  return res


_COSTS = {}


def _cost(name: str):
  for pre, c in _COSTS.items():
    if name.startswith(pre):
      return c
  return None


def calibrate_on_val(table_val: dict, specs: list, jepa_labels: list[str], split_sets: dict | None) -> dict:
  """VAL-only: per-signal (mu, sd, tau_q) on VAL kernels with finite signals; combined-signal taus from VAL z-scores."""
  systems = list(table_val)
  common = sorted(set.intersection(*[set(table_val[s]) for s in systems]))
  keep = [k for k in common if all(table_val[s][k][f] is not None and np.isfinite(table_val[s][k][f]) for _, s, f in specs)]
  sig = {name: np.array([table_val[s][k][f] for k in keep], np.float64) for name, s, f in specs}
  cal = fit_val_calibration(sig, keep, split_sets)
  comb = {}
  for lab in jepa_labels:
    for where, dn, en in (("@ens", f"div[{lab}]@ens", "ens_std@ens"), ("@own", f"div[{lab}]@own", f"ens_std@jepa[{lab}]")):
      comb[f"z(div[{lab}])+z(ens_std){where}"] = zscore(sig[dn], cal, dn) + zscore(sig[en], cal, en)
  cal2 = fit_val_calibration(comb, keep, split_sets)
  cal["signals"].update(cal2["signals"])
  return cal


# ================================================================================================================== driver
def _load(path: Path):
  from models.ssl_pretrain import load_ckpt_model
  return load_ckpt_model(Path(path), torch.device("cpu"))


def _label(p: Path) -> str:
  s = Path(p).stem
  return s[5:] if s.startswith("best_") else s


def infer_split(models: list[tuple[str, object, object]], jmodels: list[tuple[str, object, object]], store: TraceStore,
                ens_view: str, bs: int) -> tuple[dict, dict, dict | None, dict]:
  timing = {}
  Y, P = [], []
  for lab, m, sc in models:
    o = member_row_predictions(m, store, sc, view=ens_view, bs=bs)
    Y.append(o["y"]); P.append(o["p"]); timing[f"ens:{lab}"] = round(o["wall_s"], 3)
  ens = ensemble_stats(np.stack(Y), np.stack(P))
  jepas = {}
  for lab, m, sc in jmodels:
    o = member_row_predictions(m, store, sc, view="latent", bs=bs)
    jepas[lab] = o; timing[f"jepa:{lab}"] = round(o["wall_s"], 3)
  jens = None
  if len(jepas) >= 2:
    jens = ensemble_stats(np.stack([j["y"] for j in jepas.values()]), np.stack([j["p"] for j in jepas.values()]))
    with np.errstate(all="ignore"):
      D = np.stack([j["div"] for j in jepas.values()])
      jens["div_mean"] = np.where(np.isfinite(D).all(0), D.mean(0), np.nan)
  return ens, jepas, jens, timing


def run(ensemble_ckpts: list[Path], jepa_ckpts: list[Path], lance_uri: Path, splits_path: Path, *, gpu_id: str | None = AC.DEFAULT_GPU_ID,
        backend_mode: str = "cuda_nvrtc", virgin_lance: Path | None = None, virgin_lock: Path | None = None, ledger: Path | None = None,
        force_reeval: bool = False, n_boot: int = 10000, seed: int = 42, batch_size: int = 256, limit: int | None = None,
        coverages=DEFAULT_COVERAGES, ens_view: str = "auto", jepa_ens_labels: list[str] | None = None) -> dict:
  t_all = time.time()
  if len(ensemble_ckpts) < 2:
    raise ValueError("--ensemble-ckpts needs >= 2 checkpoints for an epistemic ensemble")
  if not jepa_ckpts:
    raise ValueError("--jepa-ckpts needs >= 1 JEPA checkpoint")
  if virgin_lance is not None:
    if ledger is None or virgin_lock is None:
      raise RuntimeError("virgin OOD evaluation requires --virgin-lock and a separate v2.1 --ledger (one-shot policy)")
    ledger = check_ledger_path(ledger)
  sp = load_splits(splits_path)
  stores, data_meta = AC.load_val_ood_stores(lance_uri, splits_path, backend_mode=backend_mode, gpu_id=gpu_id, limit=limit)
  models, jmodels, ck_meta = [], [], {}
  for p in ensemble_ckpts:
    m, sc, cfg = _load(p)
    models.append((_label(p), m, sc))
    ck_meta[f"ens:{_label(p)}"] = {"path": str(p), "sha256": _sha_file(p), "kind": cfg["model"].get("kind"), "class": type(m).__name__}
  for p in jepa_ckpts:
    m, sc, cfg = _load(p)
    if not is_world_model(m):
      raise ValueError(f"{p} is not a JEPA world model")
    jmodels.append((_label(p), m, sc))
    ck_meta[f"jepa:{_label(p)}"] = {"path": str(p), "sha256": _sha_file(p), "kind": cfg["model"].get("kind"), "class": type(m).__name__}
  jl = [lab for lab, _, _ in jmodels]
  if len(set(jl)) != len(jl) or len({lab for lab, _, _ in models}) != len(models):
    raise ValueError("checkpoint labels (file stems) must be unique")
  M, J = len(models), len(jmodels)
  _COSTS.clear()
  _COSTS.update({"ens_": M, "z(": M + 1, "div[": 1, "jepa_ens": J, "random": 0})
  has_jens = J >= 2
  specs = _signal_specs(jl, has_jens)
  split_out, timing, tables = {}, {}, {}
  # ---- VAL first: calibration uses ONLY val kernels
  ens, jepas, jens, timing["val"] = infer_split(models, jmodels, stores["val"], ens_view, batch_size)
  tables["val"] = split_kernel_table(base_records(stores["val"]), ens, jepas, jens)
  cal = calibrate_on_val(tables["val"], specs, jl, sp["_sets"])
  eval_splits = {"val": stores["val"], "test_ood": stores["test_ood"]}
  virgin_meta = None
  led = key = None
  if virgin_lance is not None:
    shas = [v["sha256"] for v in ck_meta.values()]
    key = ledger_key(shas)
    led = ledger_check(ledger, key, force_reeval)
    vrows, virgin_meta = load_virgin_rows_locked(virgin_lance, virgin_lock, splits_path)
    eval_splits["virgin_ood"] = TraceStore(vrows, "virgin_ood")
  for sname, st in eval_splits.items():
    if sname != "val":
      ens, jepas, jens, timing[sname] = infer_split(models, jmodels, st, ens_view, batch_size)
      tables[sname] = split_kernel_table(base_records(st), ens, jepas, jens)
    r = evaluate_split(tables[sname], cal, specs, jl, has_jens, n_boot, seed, coverages)
    r["orthogonality_candidate_level"] = {lab: AC._spearman_with_p(j["div"], ens["std_y"]) for lab, j in jepas.items()}
    keep = r.pop("_keep", [])
    r["per_kernel"] = {k: {s: tables[sname][s][k] for s in tables[sname]} for k in keep}
    split_out[sname] = r
    print(f"[{sname}] n={r.get('n_kernels_eval')} " + " ".join(
        f"{nm}:aurc={v['aurc']:.4f}" for nm, v in r.get("signals", {}).items() if nm.startswith(("ens_std@ens", "div[")) and nm.endswith("@ens")), flush=True)
  if virgin_lance is not None:
    ledger_add(ledger, led, {"key": key, "what": "ensemble_uncertainty", "checkpoints": ck_meta, "forced": bool(force_reeval),
                             "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "tool": "eval/eval_ensemble_uncertainty.py"})
  val_set = sp["_sets"]["val"]
  leak = {"calibration_kernels_all_val": all(k in val_set for k in tables["val"]["b2_ensemble"]),
          "test_ood_kernels_in_calibration": len(set(tables["val"]["b2_ensemble"]) & sp["_sets"]["test_ood"]),
          "val_kernel_hashes_sha256": cal["val_kernel_hashes_sha256"]}
  return _clean({"tool": "src/eval/eval_ensemble_uncertainty.py", "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                 "cpu_only": True, "n_boot": n_boot, "seed": seed, "coverages": list(coverages), "ensemble_size": M, "n_jepa": J,
                 "ensemble_view": ens_view, "std_definition": "population std (ddof=0) of member predicted log-speedups at the pick",
                 "data": data_meta, "virgin": virgin_meta, "ledger": str(ledger) if ledger else None, "checkpoints": ck_meta,
                 "val_calibration": cal, "leakage_audit": leak, "inference_wall_s": timing, "splits": split_out,
                 "total_wall_s": round(time.time() - t_all, 2)})


def markdown_summary(res: dict) -> str:
  L = [f"# v2.1 H2 — Deep Ensemble (M={res['ensemble_size']}) vs JEPA rollout divergence", "",
       f"generated {res['generated_at']} | n_boot={res['n_boot']} | CPU-only | calibration: VAL only "
       f"(test_ood kernels in calibration: {res['leakage_audit']['test_ood_kernels_in_calibration']})", ""]
  for sname, r in res["splits"].items():
    if "signals" not in r:
      continue
    L += [f"## {sname} (n={r['n_kernels_eval']} kernels, dropped {r['n_dropped_nonfinite_signal']})", "",
          "| system | mean regret | <1.0x/invalid |", "|---|---|---|"]
    for s, v in r["systems"].items():
      L.append(f"| {s} | {v['mean_regret']:.4f} | {v['lt1x_or_invalid_rate']:.3f} |")
    L += ["", "| signal | cost | AURC | rel gain vs random [95% CI of abs gain] | regret elim @80% | rho(signal, regret) |", "|---|---|---|---|---|---|"]
    for nm, v in r["signals"].items():
      ci = v.get("gain_ci95") or [float("nan")] * 2
      rho = v["spearman_signal_regret"]["rho"]
      L.append(f"| {nm} | {v['cost_multiplier']}x | {v['aurc']:.4f} | {v['rel_gain_vs_random']:+.3f} [{ci[0]:+.4f}, {ci[1]:+.4f}] | "
               f"{v['regret_eliminated_at_80']:.3f} | {'n/a' if rho is None else f'{rho:+.3f}'} |")
    L += ["", "| paired comparison (A vs B) | dAURC [95% CI] | p_boot | d regret-elim@80 / d selBEAM@80 [95% CI] | Wilcoxon p |", "|---|---|---|---|---|"]
    for nm, c in r["paired_comparisons"].items():
      if "delta_regret_eliminated_at_80" in c:
        d2, ci2, w = c["delta_regret_eliminated_at_80"], c["delta_regret_eliminated_at_80_ci95"], c["wilcoxon_covered_regret_at_80"]["p"]
      else:
        d2, ci2, w = c["delta_selective_beam_regret_at_80"], c["delta_selective_beam_regret_at_80_ci95"], c["wilcoxon_selective_beam_regret_at_80"]["p"]
      L.append(f"| {nm} | {c['delta_aurc']:+.4f} [{c['delta_aurc_ci95'][0]:+.4f}, {c['delta_aurc_ci95'][1]:+.4f}] | {c['p_boot_delta_aurc']:.4g} | "
               f"{d2:+.4f} [{ci2[0]:+.4f}, {ci2[1]:+.4f}] | {w if w is None else f'{w:.4g}'} |")
    L += ["", "Orthogonality (Spearman):", ""]
    for nm, o in r["orthogonality_spearman"].items():
      L.append(f"- {nm}: rho={o['rho']} (p={o['p']}, n={o['n']})")
    L.append("")
  return "\n".join(L) + "\n"


def main(argv=None) -> dict:
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument("--ensemble-ckpts", nargs="+", type=Path, required=True)
  ap.add_argument("--jepa-ckpts", nargs="+", type=Path, required=True)
  ap.add_argument("--lance", type=Path, default=DEFAULT_LANCE)
  ap.add_argument("--splits", type=Path, default=JEPA_LAB / "data/splits.json")
  ap.add_argument("--gpu-id", default=AC.DEFAULT_GPU_ID, help="'' disables the gpu_id filter")
  ap.add_argument("--backend-mode", default="cuda_nvrtc")
  ap.add_argument("--virgin-lance", type=Path, default=None)
  ap.add_argument("--virgin-lock", type=Path, default=JEPA_LAB / "data/track_c_virgin_corpus/virgin_ood_lock.json")
  ap.add_argument("--ledger", type=Path, default=None, help="SEPARATE v2.1 one-shot ledger (Track C ledgers are refused)")
  ap.add_argument("--force-reeval", action="store_true")
  ap.add_argument("--ensemble-view", default="auto", choices=("auto", "encoder_root", "latent", "encoder"))
  ap.add_argument("--n-boot", type=int, default=10000)
  ap.add_argument("--seed", type=int, default=42)
  ap.add_argument("--batch-size", type=int, default=256)
  ap.add_argument("--threads", type=int, default=min(12, os.cpu_count() or 4))
  ap.add_argument("--limit", type=int, default=None)
  ap.add_argument("--out-dir", type=Path, default=JEPA_LAB / "runs/v21/h2_ensemble")
  ap.add_argument("--out-name", default="ensemble_uncertainty")
  a = ap.parse_args(argv)
  torch.set_num_threads(max(1, a.threads))
  res = run(a.ensemble_ckpts, a.jepa_ckpts, a.lance, a.splits, gpu_id=a.gpu_id or None, backend_mode=a.backend_mode,
            virgin_lance=a.virgin_lance, virgin_lock=a.virgin_lock if a.virgin_lance else None, ledger=a.ledger,
            force_reeval=a.force_reeval, n_boot=a.n_boot, seed=a.seed, batch_size=a.batch_size, limit=a.limit, ens_view=a.ensemble_view)
  a.out_dir.mkdir(parents=True, exist_ok=True)
  (a.out_dir / f"{a.out_name}.json").write_text(json.dumps(res, indent=1, allow_nan=False) + "\n")
  (a.out_dir / f"{a.out_name}.md").write_text(markdown_summary(res))
  print(f"Wrote {a.out_dir / (a.out_name + '.json')} and .md in {res['total_wall_s']}s", flush=True)
  return res


if __name__ == "__main__":
  main()
