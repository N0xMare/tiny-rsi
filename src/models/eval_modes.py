#!/usr/bin/env python3
"""Post-training dual-mode evaluator (Worker 4C, Phase 2). Emits every eval variant of a saved checkpoint in Worker 4B's
eval_preds_<model>.json contract (checked with baselines.validate_eval_preds before writing).

  CUDA_VISIBLE_DEVICES="" src/.venv/bin/python -m models.eval_modes --checkpoint runs/phase2/jepa/best_jepa.pt \
      --lance data/traces.lance --splits data/splits.json --out-dir runs/phase2/eval --device cpu [--limit N]

kind == "jepa" (JepaWorldModel), role C; val diagnostics computed ONCE (max_h=4 chains):
  eval_preds_jepa_encoder.json       mode=encoder_score   Critic(E(G_{t+1}), E(G_t))  (apples-to-apples with B1/B2; rows with
                                                          no compiled G_{t+1} fall back to P_phi(E(G_t), a_t), as in predict_chain)
  eval_preds_jepa_latent_root.json   mode=latent_rollout  per row: longest applied-prefix ancestor chain (H = 1..4 rows, every
                                                          row exactly once), encode ONLY G_0 = chain[0].g_t, roll P_phi for H
                                                          steps along [a_0..a_{H-1}], Critic(z_hat_H, z_0). G_1..G_H never encoded.
  eval_preds_jepa_latent_1step.json  mode=latent_1step    Critic(P_phi(E(G_t), a_t), E(G_t))
  eval_preds_jepa_hybrid.json        mode=hybrid          (Ablation 2) 0.5 * (jepa_encoder + jepa_latent_root): y, p and z averaged
                                                          per row from the single checkpoint (world-model dual consistency)
  eval_preds_jepa_{encoder,latent_root,hybrid}_cal.json + counterfactual_offline_jepa_{encoder,latent_root,hybrid}.json
kind == "supervised" (SupervisedGraphBaseline, B2): eval_preds_<name>.json (encoder_score), eval_preds_<name>_cal.json,
  counterfactual_offline_<name>.json. train.root_g0_for_h1 = true (Ablation 2 B2): Critic(E(G_{t+1}), E(G_0)), G_0 = step-0 root;
  otherwise (Round 0) Critic(E(G_{t+1}), E(G_t)).

Offline counterfactual calibration (models/counterfactual.py, CounterfactualCalibrator(mode="similarity")), per kernel:
  anchor A = the model's highest-predicted row among the kernel's LOWEST-step rows (step 0 when present; restricted to rows the
  model predicts valid, prob >= 0.5, falling back to all of them). Timing A is one real measurement: y_obs = true log-speedup of
  A (no anchor if A is invalid -> no residual information), y_hat = pred of A, feat = latent z of A.
  (a) counterfactual_offline_<name>.json, top-K regret, K in {2,3,4}, "charged" protocol (the primary numbers):
        uncalibrated: the K top-predicted rows are timed; final = max(0, best valid true among them).
        calibrated:   slot 1 = A (charged to the budget AND credited to the final value), the remaining K-1 slots are chosen
                      from the other rows by counterfactual.select_topk(sequential=True): calibrated top-1 is timed and becomes
                      anchor 2, re-calibrate (similarity kernel over z), take K-2 more. final = max(0, true over all K timed).
        regret = max(0, best valid true of the kernel) - final. Both arms time exactly K schedules.
      Also reported for reference: counterfactual.evaluate_topk_regret(...) with anchor A supplied as a FREE prior anchor
      ("library_reference_anchor_not_charged": K slots + 1 uncharged measurement; not budget-matched).
      "sequential_top1_charged" (Ablation 1): slot 1 = the model's top-1 OVERALL predicted-valid candidate (any step, not forced
      to step 0), timed -> anchor 1 (feat = z); slots 2..K via select_topk(sequential=True) on the rest: calibrated top-1 is timed
      and becomes anchor 2, then the similarity-calibrated top-(K-2). Both arms time exactly K schedules.
  root_only checkpoints (train.root_only = true): jepa_encoder uses Critic(E(G_{t+1}), E(G_0)) with G_0 = root of the row's
      longest ancestor chain (the context the critic was trained with); Round 0 checkpoints keep E(G_t).
  (b) eval_preds_<name>_cal.json (same "model"/"mode" as its partner, config.calibrated = true): step-0 rows are left
      UNCHANGED (the anchor came from them -> zero leakage at H=1); every step >= 1 row gets pred + r(z), r = similarity-weighted
      residual of anchor A (with one anchor the kernel weights normalize -> constant shift, clipped to +-3). The anchor
      measurement is information only: rollout_entries never credits A's true value to the selection.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

JEPA_LAB = Path(__file__).resolve().parents[1]
if str(JEPA_LAB) not in sys.path: sys.path.insert(0, str(JEPA_LAB))

from models.dataset import (FeatureScaler, TraceStore, _replay_key, batch_to, collate_actions, collate_graphs, load_splits,  # noqa: E402
                            make_loader, read_lance_rows, MAX_H)
from models.jepa_world_model import JepaWorldModel, effective_rank  # noqa: E402
from models.baselines import (SupervisedGraphBaseline, auroc, build_eval_preds, make_row, validate_eval_preds)  # noqa: E402
from models.counterfactual import CounterfactualCalibrator, evaluate_topk_regret, select_topk, topk_indices  # noqa: E402

SPLITS = ("val", "test_ood")
ACCOUNTING = (__doc__ or "").split("Offline counterfactual calibration")[-1].strip()
KS = (2, 3, 4)
VALID_THRESHOLD = 0.5
OOD_FAMILIES = ("llama", "whisper", "moe_synth")

def pick_device(req: str) -> torch.device:
  if req == "cpu": return torch.device("cpu")
  if req == "cuda":
    if not torch.cuda.is_available(): raise RuntimeError("--device cuda requested but CUDA is unavailable")
    return torch.device("cuda")
  return torch.device("cuda" if torch.cuda.is_available() else "cpu")

def _autocast(device):
  return torch.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else torch.autocast("cpu", enabled=False)

def load_checkpoint(path, device) -> tuple[torch.nn.Module, FeatureScaler, dict, dict]:
  from models.train import build_model
  ck = torch.load(path, map_location="cpu", weights_only=False)
  m = build_model(ck["cfg"]); m.load_state_dict(ck["model"]); m.to(device).eval()
  return m, FeatureScaler.from_state(ck["scaler"]), ck["cfg"], ck

def load_eval_stores(lance, splits_path, backend_mode=None, limit=None) -> tuple[dict, dict]:
  """val/test_ood TraceStores only (the scaler comes from the checkpoint: fit on train at training time)."""
  sp = load_splits(splits_path)
  rows = read_lance_rows(lance, limit=limit, backend_mode=backend_mode)
  k2f = sp.get("kernel_to_family", {})
  return {s: TraceStore([r for r in rows if r["kernel_hash"] in sp["_sets"].get(s, set())], s, k2f) for s in SPLITS}, sp

def _meta(r: dict) -> dict:
  return {k: r[k] for k in ("transition_id", "kernel_hash", "model_family", "step")}

def _row(store_row: dict, y: float, p: float) -> dict:
  r = store_row
  return make_row(_meta(r), r["y"] if r["y_ok"] else None, y, r["valid"], p)

# ---------------------------------------------------------------------------------------------------------------- diagnostics
@torch.no_grad()
def jepa_diagnostics(model, store: TraceStore, scaler, device, batch_size: int, max_h: int = MAX_H, root_only: bool = False,
                     kernel_group_size: int = 1) -> dict:
  """Val-only: mean multi-step loss, effective_rank of encoded latents, InvDyn accuracies (chains H <= max_h).
  Deterministic fixed-seed shuffle (seed=0), as in train.evaluate, so batch-level SIGReg and Z[:4096] effective_rank span
  all val kernels uniformly instead of contiguous single-kernel slices. root_only mirrors the training chain construction."""
  out = {"val_loss": None, "effective_rank": None, "invdyn_op_acc": None, "invdyn_axis_acc": None}
  if not store.rows: return out
  losses, Z, accs, axs = [], [], [], []
  for b in make_loader(store, scaler, batch_size, True, max_h=max_h, seed=0, root_only=root_only, kernel_group_size=kernel_group_size):
    b = batch_to(b, device)
    with _autocast(device):
      loss, logs = model.forward_losses(b)
    losses.append(float(loss)); Z.append(logs["_z"].float().cpu())
    if "invdyn_op_acc" in logs: accs.append(logs["invdyn_op_acc"])
    if "invdyn_axis_acc" in logs and np.isfinite(logs["invdyn_axis_acc"]): axs.append(logs["invdyn_axis_acc"])
  out.update(val_loss=float(np.mean(losses)), effective_rank=effective_rank(torch.cat(Z)[:4096]),
             invdyn_op_acc=float(np.mean(accs)) if accs else None, invdyn_axis_acc=float(np.mean(axs)) if axs else None)
  return out

compute_jepa_diagnostics = jepa_diagnostics

# ---------------------------------------------------------------------------------------------------------------- H=1 modes
@torch.no_grad()
def predict_h1(model, store: TraceStore, scaler, device, batch_size: int, mode: str, root_only: bool = False,
               max_h: int = MAX_H, root_g0_for_h1: bool = False) -> tuple[list[dict], np.ndarray]:
  """One row per transition. mode "encoder": Critic(E(G_{t+1}), E(G_t)); "latent": Critic(P_phi(E(G_t), a_t), E(G_t)).
  root_only=True and mode "encoder" (Ablation 1 checkpoints): Critic(E(G_{t+1}), E(G_0)) with G_0 = root graph of the row's
  longest ancestor chain (dataset.ChainDataset(root_only=True), exactly the z0 the critic was trained with).
  root_g0_for_h1=True (Ablation 2 B2 checkpoints, train.root_g0_for_h1): H=1 batches with g0 = the kernel's step-0 root G_0
  (dataset.collate_chains) -> Critic(E(G_{t+1}), E(G_0)), the training / live-search context.
  -> (eval rows, latent z [n, D] used as the candidate feature)."""
  if root_only and mode == "encoder": return _predict_encoder_root(model, store, scaler, device, batch_size, max_h)
  rows, Z = [], []
  for b in make_loader(store, scaler, batch_size, False, max_h=1, horizons=[1], root_g0_for_h1=root_g0_for_h1):
    meta = b["meta"]; b = batch_to(b, device)
    with _autocast(device):
      p = model.predict_chain(b, mode=mode)
    y, pv = p["y"][:, 0].float().cpu().numpy(), p["valid_prob"][:, 0].float().cpu().numpy()
    Z.append(p["zh"][:, 0].float().cpu().numpy())
    for i, m in enumerate(meta):
      rows.append(make_row(m, float(b["y"][i, 0]) if bool(b["y_mask"][i, 0]) else None, y[i], bool(b["valid"][i, 0] > 0.5), pv[i]))
  return rows, (np.concatenate(Z) if Z else np.zeros((0, 1), np.float32))

@torch.no_grad()
def _predict_encoder_root(model, store: TraceStore, scaler, device, batch_size: int, max_h: int) -> tuple[list[dict], np.ndarray]:
  """encoder_score with root context: one root-anchored chain per row (store order), terminal step h = H_b - 1."""
  rows, Z = [], []
  for b in make_loader(store, scaler, batch_size, False, max_h=max_h, root_only=True):
    meta = b["meta"]; b = batch_to(b, device)
    with _autocast(device):
      p = model.predict_chain(b, mode="encoder")
    ar = torch.arange(len(meta), device=b["y"].device); hh = (b["H"].long() - 1).clamp_min(0).to(ar.device)
    y, pv = p["y"][ar, hh].float().cpu().numpy(), p["valid_prob"][ar, hh].float().cpu().numpy()
    Z.append(p["zh"][ar, hh].float().cpu().numpy())
    yt, ym, vt = b["y"][ar, hh].cpu(), b["y_mask"][ar, hh].cpu(), b["valid"][ar, hh].cpu()
    for i, m in enumerate(meta):
      rows.append(make_row(m, float(yt[i]) if bool(ym[i]) else None, y[i], bool(vt[i] > 0.5), pv[i]))
  return rows, (np.concatenate(Z) if Z else np.zeros((0, 1), np.float32))

# ---------------------------------------------------------------------------------------------------------------- hybrid
def hybrid_rows(enc: tuple[list[dict], np.ndarray], root: tuple[list[dict], np.ndarray]) -> tuple[list[dict], np.ndarray]:
  """jepa_hybrid (Ablation 2, JEPA dual consistency, ONE checkpoint): per row the mean of the encoder_score critic
  Critic(E(G_{t+1}), z0) and the latent_root critic Critic(P_phi^H(E(G_0), a_0..a_{H-1}), E(G_0)):
  y = 0.5 (y_enc + y_root), p = 0.5 (p_enc + p_root), z = 0.5 (z_enc + z_root). Both inputs are in store order (asserted)."""
  (re_, ze), (rr, zr) = enc, root
  if [r["transition_id"] for r in re_] != [r["transition_id"] for r in rr]: raise AssertionError("hybrid: encoder/latent_root row order differs")
  rows = [{**a, "pred_log_speedup": 0.5 * (float(a["pred_log_speedup"]) + float(b["pred_log_speedup"])),
           "pred_valid_prob": 0.5 * (float(a["pred_valid_prob"]) + float(b["pred_valid_prob"]))} for a, b in zip(re_, rr)]
  Z = 0.5 * (ze.astype(np.float32) + zr.astype(np.float32)) if len(rows) else np.zeros((0, 1), np.float32)
  return rows, Z

# ---------------------------------------------------------------------------------------------------------------- root rollout
def root_chains(store: TraceStore, max_h: int = MAX_H) -> list[list[int]]:
  """For EVERY row i (exactly once): its longest ancestor chain [r_0, ..., r_{H-1} = i], linked by applied-opts replay prefixes
  (parent of applied A = the row whose applied == A[:-1], same kernel), H <= max_h. Unlike build_chains no G_{t+1} is required
  for the links: only G_0 = rows[chain[0]].g_t is ever encoded. Chains of rows with step < max_h start at step 0 whenever the
  whole ancestry exists in the split."""
  idx: dict[str, dict[tuple, int]] = defaultdict(dict)
  for i, r in enumerate(store.rows):
    if r["applied"]: idx[r["kernel_hash"]].setdefault(_replay_key(r["applied"]), i)
  out = []
  for i, r in enumerate(store.rows):
    path, key = [i], (_replay_key(r["applied"]) if r["applied"] else None)
    while key is not None and len(key) > 1 and len(path) < max_h:
      p = idx[r["kernel_hash"]].get(key[:-1])
      if p is None: break
      path.append(p); key = key[:-1]
    out.append(path[::-1])
  return out

@torch.no_grad()
def predict_latent_root(model: JepaWorldModel, store: TraceStore, scaler, device, batch_size: int, max_h: int = MAX_H):
  """True multi-step latent rollout from G_0. Chains are grouped by exact length H (no padding). Returns rows in store order,
  final latents z_hat_H [n, D], and stats (H histogram, root-step histogram, #graphs encoded == #rows)."""
  chains = root_chains(store, max_h)
  n = len(store.rows)
  ys, ps, Z = np.zeros(n), np.zeros(n), None
  n_enc = 0
  by_h: dict[int, list[int]] = defaultdict(list)
  for i, c in enumerate(chains): by_h[len(c)].append(i)
  for H in sorted(by_h):
    ids = by_h[H]
    for s in range(0, len(ids), batch_size):
      bi = ids[s:s + batch_size]; ch = [chains[i] for i in bi]
      g0 = collate_graphs([store.graphs[store.rows[c[0]]["g_t"]] for c in ch], [store.rows[c[0]]["gpu"] for c in ch], scaler).to(device)
      acts = collate_actions([store.rows[j]["action"] for c in ch for j in c])
      acts = {k: v.view(len(ch), H).to(device) for k, v in acts.items()}
      with _autocast(device):
        z0 = model.encoder(g0); n_enc += g0.num_graphs                # the ONLY encoder call: G_0
        zh = torch.stack(model.predictor.rollout(z0, model.action_enc(acts)), 1)   # [B, H, D]
        y, v = model.critic(zh[:, H - 1], z0)
      zf = zh[:, H - 1].float().cpu().numpy()
      if Z is None: Z = np.zeros((n, zf.shape[1]), np.float32)
      Z[bi] = zf; ys[bi] = y.float().cpu().numpy(); ps[bi] = torch.sigmoid(v).float().cpu().numpy()
  rows = [_row(r, ys[i], ps[i]) for i, r in enumerate(store.rows)]
  stats = {"H_hist": {str(h): len(v) for h, v in sorted(by_h.items())},
           "root_step_hist": dict(sorted({str(k): v for k, v in _count(store.rows[c[0]]["step"] for c in chains).items()}.items())),
           "n_rows": n, "n_graphs_encoded": n_enc}
  return rows, (Z if Z is not None else np.zeros((0, 1), np.float32)), stats

def _count(it):
  d = defaultdict(int)
  for x in it: d[x] += 1
  return d

# ---------------------------------------------------------------------------------------------------------------- calibration
def _anchor_index(rows: list[dict], ids: list[int]) -> int | None:
  """Model's top-predicted row among the kernel's lowest-step rows (predicted-valid first, else all of them)."""
  if not ids: return None
  s0 = min(rows[i]["step"] for i in ids)
  low = [i for i in ids if rows[i]["step"] == s0]
  pool = [i for i in low if rows[i]["pred_valid_prob"] >= VALID_THRESHOLD] or low
  return max(pool, key=lambda i: rows[i]["pred_log_speedup"])

def _true(r):  # nan = invalid / not measurable
  return float(r["true_log_speedup"]) if r["true_valid"] and r["true_log_speedup"] is not None else float("nan")

def _final(true, idx):
  return max([0.0] + [true[i] for i in idx if np.isfinite(true[i])])

def offline_counterfactual(rows: list[dict], Z: np.ndarray, ks=KS) -> dict:
  """Charged-anchor top-K regret (see module docstring) + library reference, per kernel / family."""
  by_k = defaultdict(list)
  for i, r in enumerate(rows): by_k[r["kernel_hash"]].append(i)
  per_kernel, lib_kernels = [], []
  for kh, ids in by_k.items():
    true = np.array([_true(rows[i]) for i in ids]); pred = np.array([rows[i]["pred_log_speedup"] for i in ids], np.float64)
    feats = Z[ids].astype(np.float64)
    best = max([0.0] + [t for t in true if np.isfinite(t)])
    a_glob = _anchor_index(rows, ids); a = ids.index(a_glob)
    a_obs = bool(np.isfinite(true[a]))
    rec = {"kernel_hash": kh, "model_family": rows[ids[0]]["model_family"], "n_candidates": len(ids), "anchor_step": rows[a_glob]["step"],
           "anchor_observed": a_obs, "anchor_true": true[a] if a_obs else None, "anchor_pred": float(pred[a]), "best": best, "K": {}}
    rest = [j for j in range(len(ids)) if j != a]
    # sequential_top1_charged: slot 1 = top-1 OVERALL predicted-valid candidate (any step), timed -> anchor 1
    pv_ok = [j for j in range(len(ids)) if rows[ids[j]]["pred_valid_prob"] >= VALID_THRESHOLD] or list(range(len(ids)))
    t1 = max(pv_ok, key=lambda j: pred[j]); t1_obs = bool(np.isfinite(true[t1]))
    rest1 = [j for j in range(len(ids)) if j != t1]
    rec["seq_top1"] = {"step": rows[ids[t1]]["step"], "observed": t1_obs, "K": {}}
    for k in ks:
      cal1 = CounterfactualCalibrator(mode="similarity")
      if t1_obs: cal1.add_anchor(float(true[t1]), float(pred[t1]), feat=feats[t1])
      sel1 = [rest1[j] for j in select_topk(pred[rest1], k - 1, cal1, feats[rest1], true[rest1], sequential=True)] if rest1 and k > 1 else []
      is1 = [t1] + sel1
      rec["seq_top1"]["K"][k] = {"uncalibrated": best - _final(true, topk_indices(pred, k)), "calibrated": best - _final(true, is1),
                                 "n_timed_cal": len(is1)}
    for k in ks:
      iu = topk_indices(pred, k)
      cal = CounterfactualCalibrator(mode="similarity")
      if a_obs: cal.add_anchor(float(true[a]), float(pred[a]), feat=feats[a])
      sel = [rest[j] for j in select_topk(pred[rest], k - 1, cal, feats[rest], true[rest], sequential=True)] if rest and k > 1 else []
      ic = [a] + sel
      rec["K"][k] = {"uncalibrated": best - _final(true, iu), "calibrated": best - _final(true, ic), "n_timed_uncal": len(iu),
                     "n_timed_cal": len(ic)}
    per_kernel.append(rec)
    lib_kernels.append({"true": true, "pred": pred, "feats": feats, "family": rec["model_family"],
                        "anchors": [{"y_obs": float(true[a]), "y_hat": float(pred[a]), "feat": feats[a]}] if a_obs else []})
  def agg_seq(recs):
    return {str(k): {"n_kernels": len(recs), "uncalibrated": _mean([r["seq_top1"]["K"][k]["uncalibrated"] for r in recs]),
                     "calibrated": _mean([r["seq_top1"]["K"][k]["calibrated"] for r in recs])} for k in ks}
  def agg(recs):
    return {str(k): {"n_kernels": len(recs), "uncalibrated": _mean([r["K"][k]["uncalibrated"] for r in recs]),
                     "calibrated": _mean([r["K"][k]["calibrated"] for r in recs])} for k in ks}
  fams = sorted({r["model_family"] for r in per_kernel})
  lib = evaluate_topk_regret(lib_kernels, ks=ks, mode="similarity", sequential=True) if lib_kernels else {}
  lib_fam = {}
  for f in fams:
    sub = [x for x in lib_kernels if x["family"] == f]
    lib_fam[f] = {str(k): {kk: v[kk] for kk in ("uncalibrated", "calibrated")} for k, v in evaluate_topk_regret(sub, ks=ks, mode="similarity", sequential=True).items()}
  return {"n_kernels": len(per_kernel), "n_anchor_observed": sum(r["anchor_observed"] for r in per_kernel),
          "charged": {"overall": agg(per_kernel), "per_family": {f: agg([r for r in per_kernel if r["model_family"] == f]) for f in fams}},
          "sequential_top1_charged": {"overall": agg_seq(per_kernel),
                                      "per_family": {f: agg_seq([r for r in per_kernel if r["model_family"] == f]) for f in fams},
                                      "n_anchor_observed": sum(r["seq_top1"]["observed"] for r in per_kernel)},
          "library_reference_anchor_not_charged": {"overall": {str(k): {kk: v[kk] for kk in ("uncalibrated", "calibrated")} for k, v in lib.items()},
                                                   "per_family": lib_fam},
          "per_kernel": [{**r, "K": {str(k): v for k, v in r["K"].items()},
                          "seq_top1": {**r["seq_top1"], "K": {str(k): v for k, v in r["seq_top1"]["K"].items()}}} for r in per_kernel]}

def calibrate_rows(rows: list[dict], Z: np.ndarray) -> tuple[list[dict], dict]:
  """Step-0 rows unchanged; step>=1 rows shifted by the similarity residual of the kernel's anchor A (see docstring)."""
  out = [dict(r) for r in rows]
  by_k = defaultdict(list)
  for i, r in enumerate(rows): by_k[r["kernel_hash"]].append(i)
  n_cal = n_rows_shift = 0; shifts = []
  for kh, ids in by_k.items():
    a = _anchor_index(rows, ids)
    if rows[a]["step"] != 0 or not np.isfinite(_true(rows[a])): continue   # anchor must be an observed step-0 measurement
    tgt = [i for i in ids if rows[i]["step"] >= 1]
    if not tgt: continue
    cal = CounterfactualCalibrator(mode="similarity").add_anchor(_true(rows[a]), rows[a]["pred_log_speedup"], feat=Z[a])
    r = cal.residual(Z[tgt].astype(np.float64), n=len(tgt))
    for i, ri in zip(tgt, r): out[i]["pred_log_speedup"] = float(rows[i]["pred_log_speedup"] + ri)
    n_cal += 1; n_rows_shift += len(tgt); shifts.append(float(np.mean(r)))
  return out, {"n_kernels_calibrated": n_cal, "n_kernels": len(by_k), "n_rows_shifted": n_rows_shift,
               "mean_shift": _mean(shifts), "anchor": "top-predicted step-0 row (predicted-valid first); step-0 rows unchanged"}

def _mean(xs):
  xs = [x for x in xs if x is not None and np.isfinite(x)]
  return float(np.mean(xs)) if xs else None

# ---------------------------------------------------------------------------------------------------------------- emit
def emit(out_dir: Path, name: str, cfg: dict, mode: str, role: str, calibrated: bool, diag: dict, split_rows: dict, extra_cfg=None) -> Path:
  config = {**cfg, "mode": mode, "calibrated": calibrated, "role": role, **(extra_cfg or {})}
  d = build_eval_preds(name, config, diag, split_rows)
  validate_eval_preds(d)
  p = out_dir / f"eval_preds_{name}{'_cal' if calibrated else ''}.json"
  tmp = p.with_suffix(".json.tmp"); tmp.write_text(json.dumps(d, allow_nan=False)); os.replace(tmp, p)
  return p

def _row_auroc(rows): return auroc([r["true_valid"] for r in rows], [r["pred_valid_prob"] for r in rows])

def run_eval(model, scaler, cfg: dict, ck: dict, stores: dict, out_dir: Path, device, batch_size: int = 64, checkpoint: str = "",
             log=print) -> dict:
  out_dir.mkdir(parents=True, exist_ok=True)
  kind = cfg["model"]["kind"]
  base_cfg = {**cfg, "checkpoint": str(checkpoint), "evaluator": "models/eval_modes.py"}
  files, variants = [], {}         # variants[name] = (mode, role, {split: (rows, Z)}, extra)
  if kind == "jepa":
    t0 = time.time()
    tcfg = cfg.get("train", {}) or {}
    root_only = bool(tcfg.get("root_only", False)); mh = int(tcfg.get("max_h", MAX_H))
    dg = jepa_diagnostics(model, stores["val"], scaler, device, batch_size, max_h=mh, root_only=root_only,
                          kernel_group_size=int(tcfg.get("kernel_group_size", 1)))
    log({"event": "diagnostics", **dg, "s": time.time() - t0})
    root_stats = {}
    enc, l1, root = {}, {}, {}
    for s in SPLITS:
      enc[s] = predict_h1(model, stores[s], scaler, device, batch_size, "encoder", root_only=root_only, max_h=mh)
      l1[s] = predict_h1(model, stores[s], scaler, device, batch_size, "latent")
      rr, zr, st = predict_latent_root(model, stores[s], scaler, device, batch_size)
      root[s] = (rr, zr); root_stats[s] = st
    hyb = {s: hybrid_rows(enc[s], root[s]) for s in SPLITS}
    enc_ctx = "E(G_0) root of longest chain" if root_only else "E(G_t)"
    variants = {"jepa_encoder": ("encoder_score", "C", enc, {"encoder_context": enc_ctx}), "jepa_latent_root": ("latent_rollout", "C", root, {"root_rollout": root_stats}),
                "jepa_latent_1step": ("latent_1step", "C", l1, {}),
                "jepa_hybrid": ("hybrid", "C", hyb, {"hybrid": {"of": ["jepa_encoder", "jepa_latent_root"], "weights": [0.5, 0.5],
                                                                "encoder_context": enc_ctx, "root_rollout": root_stats,
                                                                "combine": "y, p, z = 0.5 * (encoder + latent_root)"}})}
    cal_names = ["jepa_latent_root", "jepa_encoder", "jepa_hybrid"]
    diag = {**dg, "valid_auroc": _row_auroc(enc["val"][0]), "param_counts": model.param_counts(), "best_epoch": ck.get("epoch"),
            "valid_auroc_source": "jepa_encoder val rows (H=1)"}
  elif kind == "supervised":
    name = cfg["model"].get("name", "supervised")
    rg0 = bool((cfg.get("train", {}) or {}).get("root_g0_for_h1", False))
    sup = {s: predict_h1(model, stores[s], scaler, device, batch_size, "encoder", root_g0_for_h1=rg0) for s in SPLITS}
    variants = {name: ("encoder_score", "B2", sup, {"encoder_context": "E(G_0) step-0 root" if rg0 else "E(G_t)"})}
    cal_names = [name]
    diag = {"effective_rank": effective_rank(torch.as_tensor(sup["val"][1][:4096])) if len(sup["val"][1]) > 1 else None,
            "invdyn_op_acc": None, "invdyn_axis_acc": None, "valid_auroc": _row_auroc(sup["val"][0]),
            "param_counts": model.param_counts(), "best_epoch": ck.get("epoch")}
  else: raise ValueError(f"eval_modes supports kind jepa|supervised, got {kind!r}")
  summary = {"kind": kind, "files": [], "counterfactual": {}}
  for name, (mode, role, sr, extra) in variants.items():
    d = {**diag, "eval_mode": mode, "valid_auroc_variant": _row_auroc(sr["val"][0]), **extra}
    p = emit(out_dir, name, base_cfg, mode, role, False, d, {s: sr[s][0] for s in SPLITS}); files.append(p)
    if name in cal_names:
      cf = {"model": name, "mode": mode, "role": role, "calibrator": "CounterfactualCalibrator(mode='similarity')", "ks": list(KS),
            "accounting": ACCOUNTING, "splits": {}}
      cal_rows, cal_info = {}, {}
      for s in SPLITS:
        rows, Z = sr[s]
        cf["splits"][s] = offline_counterfactual(rows, Z)
        cal_rows[s], cal_info[s] = calibrate_rows(rows, Z)
      pc = out_dir / f"counterfactual_offline_{name}.json"
      pc.write_text(json.dumps(_clean(cf), allow_nan=False)); files.append(pc)
      p2 = emit(out_dir, name, base_cfg, mode, role, True, {**d, "calibration": cal_info}, cal_rows,
                {"calibration": {"mode": "similarity", "anchor": "step-0 top-1 (observed)", "step0_rows_uncalibrated": True}})
      files.append(p2)
      summary["counterfactual"][name] = {s: cf["splits"][s]["charged"]["overall"] for s in SPLITS}
  summary["files"] = [str(f) for f in files]
  (out_dir / "eval_modes_summary.json").write_text(json.dumps(_clean(summary), indent=1, allow_nan=False))
  return summary

def _clean(x):
  if isinstance(x, dict): return {str(k): _clean(v) for k, v in x.items()}
  if isinstance(x, (list, tuple)): return [_clean(v) for v in x]
  if isinstance(x, np.ndarray): return _clean(x.tolist())
  if isinstance(x, (np.floating, np.integer, np.bool_)): x = x.item()
  if isinstance(x, float) and not np.isfinite(x): return None
  return x

def main(argv=None) -> dict:
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument("--checkpoint", required=True); ap.add_argument("--lance", required=True); ap.add_argument("--splits", required=True)
  ap.add_argument("--out-dir", required=True); ap.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
  ap.add_argument("--limit", type=int, default=None, help="debug: read only the first N Lance rows")
  ap.add_argument("--batch-size", type=int, default=64)
  args = ap.parse_args(argv)
  torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "2")))
  device = pick_device(args.device)
  guard = None
  if device.type == "cuda":           # AGENTS.md: exclusive GPU lock for any CUDA work
    from scripts.gpu_guard import GpuGuard
    guard = GpuGuard(timeout_s=60); guard.__enter__()
  try:
    model, scaler, cfg, ck = load_checkpoint(args.checkpoint, device)
    stores, sp = load_eval_stores(args.lance, args.splits, cfg.get("data", {}).get("backend_mode"), args.limit or cfg.get("data", {}).get("limit"))
    log = lambda rec: print(json.dumps(rec, default=lambda x: None), flush=True)
    log({"event": "start", "checkpoint": args.checkpoint, "kind": cfg["model"]["kind"], "rows": {s: len(st.rows) for s, st in stores.items()},
         "splits_version": sp.get("version"), "scaler_fit_split": scaler.fit_split})
    res = run_eval(model, scaler, cfg, ck, stores, Path(args.out_dir), device, args.batch_size, args.checkpoint, log)
    log({"event": "done", "files": res["files"]})
    return res
  finally:
    if guard is not None:
      try: guard.__exit__(None, None, None)
      except Exception as e: print(f"gpu_guard exit warning: {e}", file=sys.stderr)

if __name__ == "__main__":
  main()
