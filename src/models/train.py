#!/usr/bin/env python3
"""TOML-driven trainer for the Phase 2 world model + baselines (Worker 4A).

  src/.venv/bin/python -m models.train --config configs/phase2_jepa.toml --lance data/traces.lance \
      --splits <splits.json> --out-dir runs/phase2/jepa --device auto|cpu|cuda

kinds: jepa (JepaWorldModel), supervised (SupervisedGraphBaseline, B2), lgbm (LightGBMBaseline, B1).
v2.2: supervised + params.hetero_nll = true -> SupervisedHeteroNLLBaseline (B2_AB2_HeteroNLL; checkpoints carry
model_type = "B2_AB2_HeteroNLL" at top level and in cfg.model, eval_preds rows carry pred_std = exp(0.5 log_var)).
  --variant B2_AB2_HeteroNLL [--config defaults to configs/phase2_supervised_ab2.toml] --seed S --require-gpu-id GPU --expected-rows N
  trains the exact B2_AB2 recipe (same backbone / features / optimizer / schedule / epochs / batch / selection) with the hetero head,
  into <out-dir>/B2_AB2_HeteroNLL_f1_s<S>/ (best_*.pt, eval_preds_*.json, metrics_*.jsonl, summary.json).
Torch: AdamW + linear warmup / cosine decay, bf16 autocast on CUDA, grad clipping, per-epoch JSONL metrics
(train/val loss, effective_rank, invdyn_op_acc, valid_auroc, val Spearman, OOD rollout regret [monitor only]),
best-val-loss checkpointing (selection uses VAL only; test_ood is never used for selection), eval_preds_<model>.json.
Leakage: graph-summary scaler and LightGBM are fit on the train split only.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import tomllib
from pathlib import Path

import numpy as np
import torch

JEPA_LAB = Path(__file__).resolve().parents[1]
if str(JEPA_LAB) not in sys.path: sys.path.insert(0, str(JEPA_LAB))

from models.dataset import (FeatureScaler, TraceStore, batch_to, load_split_stores, make_loader, tabular_matrix)  # noqa: E402
from models.jepa_world_model import (JepaConfig, JepaWorldModel, critic_loss, effective_rank, make_sigreg,  # noqa: E402
                                     pairwise_rank_loss)
from models.baselines import (LightGBMBaseline, SupervisedGraphBaseline, auroc, make_row, rollout_entries,  # noqa: E402
                              write_eval_preds, _spearman, SupervisedHeteroNLLBaseline, HETERO_MODEL_TYPE, is_hetero)

SM120_GPU_ID = "GPU-09046acc-1f65-978a-ea60-bcc39589ef07"    # RTX 5060 Ti (sm_120) that produced the 89,986-row AB2 table
SM120_ROWS = 89986
AB2_SUPERVISED_CONFIG = JEPA_LAB / "configs" / "phase2_supervised_ab2.toml"
VARIANTS = {HETERO_MODEL_TYPE: {"config": AB2_SUPERVISED_CONFIG, "kind": "supervised", "params": {"hetero_nll": True}}}

def load_config(path) -> dict:
  with open(path, "rb") as f: return tomllib.load(f)

def pick_device(req: str) -> torch.device:
  if req == "cpu": return torch.device("cpu")
  if req == "cuda":
    if not torch.cuda.is_available(): raise RuntimeError("--device cuda requested but CUDA is unavailable")
    return torch.device("cuda")
  return torch.device("cuda" if torch.cuda.is_available() else "cpu")

class SupervisedSigRegBaseline(SupervisedGraphBaseline):
  """v2.1 causal ablation B2_AB2_SIGReg: the B2_AB2 supervised encoder + critic (NO predictor, NO action encoder, NO InvDyn) plus the
  LeJEPA SIGReg term (EppsPulley + SlicingUnivariateTest, identical to JepaWorldModel.sigreg) on the encoder latents
  Z = [E(G_0) deduplicated per kernel, E(G_{t+1})] -- the same Z construction JepaWorldModel feeds SIGReg.
  loss = B2_AB2 loss (critic + lambda_rank * l_rank) + lambda_sig * SIGReg(Z). Selection stays val_critic_rank (supervised: l_y +
  l_valid + l_rank; SIGReg excluded exactly like for JEPA). `_z` = Z so evaluate()'s effective_rank is the same statistic as JEPA's."""
  def __init__(self, *args, lambda_sig: float = 0.015, sig_num_slices: int = 1024, sig_n_points: int = 17, **kw):
    super().__init__(*args, **kw)
    self.lambda_sig = float(lambda_sig)
    self.sigreg = make_sigreg(int(sig_num_slices), int(sig_n_points))

  def forward_losses(self, batch):
    z0 = self.encoder(batch["g0"])
    B, Hm = batch["step_mask"].shape
    assert Hm == 1, "SupervisedSigRegBaseline expects H=1 batches"
    z1, zt = z0.clone(), None
    if batch["gnext"] is not None and batch["next_pos"].numel():
      zt = self.encoder(batch["gnext"])
      z1 = z1.index_copy(0, batch["next_pos"], zt.to(z1.dtype))
    yp, vl = self.critic(z1, z0)
    y, ym = batch["y"][:, 0], batch["y_mask"][:, 0]
    loss, l_y, l_v = critic_loss(yp, vl, y, batch["valid"][:, 0], ym, self.huber_delta, self.valid_neg_weight)
    extra = {}
    if self.lambda_rank > 0:
      l_rank = pairwise_rank_loss(yp, y, ym, batch.get("kernel_ids"), self.huber_delta)
      loss = loss + self.lambda_rank * l_rank
      extra["l_rank"] = float(l_rank.detach())
    z0s = JepaWorldModel._z0_sig(z0, batch)
    Zsig = torch.cat([z0s, zt.to(z0s.dtype)], 0) if zt is not None else z0s
    l_sig = self.sigreg(Zsig.float())
    loss = loss + self.lambda_sig * l_sig
    return loss, {"loss": float(loss.detach()), "l_y": float(l_y.detach()), "l_valid": float(l_v.detach()), "l_sig": float(l_sig.detach()),
                  **extra, "_z": Zsig.detach(), "_pred": {"y": yp.detach(), "v": vl.detach(), "sm": batch["step_mask"].view(-1)}}

  def param_counts(self) -> dict:
    return {**super().param_counts(), "sigreg": 0}

def apply_causal_ablation(model: torch.nn.Module) -> torch.nn.Module:
  """v2.1 causal ablations JEPA_noInvDyn (lambda_inv == 0) / JEPA_noSIGReg (lambda_sig == 0) keep the exact JepaWorldModel module tree
  (state_dict identical to best_jepa_ab2.pt -> loads in jepa_search unchanged) but cut the ablated term out of the graph: the InvDyn
  head sees detached latents and the SIGReg output is detached (nan-safe), so a zero-weighted term contributes exactly 0 to the loss
  and no gradient to E_theta/P_phi even if the raw statistic were non-finite. The raw l_inv / l_sig are still logged as diagnostics
  (l_sig on the unregularized latents + effective_rank diagnose collapse). Forward hooks are not part of the state_dict."""
  if not isinstance(model, JepaWorldModel): return model
  if float(model.cfg.lambda_inv) == 0.0:
    model.invdyn.register_forward_pre_hook(lambda m, args: tuple(a.detach() for a in args))
  if float(model.cfg.lambda_sig) == 0.0:
    model.sigreg.register_forward_hook(lambda m, args, out: torch.nan_to_num(out.detach(), nan=0.0, posinf=0.0, neginf=0.0))
  return model

def build_model(cfg: dict) -> torch.nn.Module:
  kind, p = cfg["model"]["kind"], cfg["model"].get("params", {})
  if kind == "jepa": return apply_causal_ablation(JepaWorldModel(JepaConfig.from_dict(p)))
  if kind == "supervised":
    keys = ("d_model", "z_dim", "layers", "heads", "ffn_mult", "dropout", "head_hidden", "huber_delta", "valid_neg_weight", "lambda_rank")
    kw = {k: p[k] for k in keys if k in p}
    if bool(p.get("hetero_nll", False)) or cfg["model"].get("model_type") == HETERO_MODEL_TYPE:   # v2.2 B2_AB2_HeteroNLL
      if float(p.get("lambda_sig", 0.0) or 0.0) > 0: raise ValueError("hetero_nll and lambda_sig > 0 are mutually exclusive")
      return SupervisedHeteroNLLBaseline(**kw, **{k: p[k] for k in ("log_var_min", "log_var_max") if k in p})
    if float(p.get("lambda_sig", 0.0) or 0.0) > 0:      # v2.1 B2_AB2_SIGReg (absent / 0 -> plain B2, bit-identical)
      return SupervisedSigRegBaseline(**kw, **{k: p[k] for k in ("lambda_sig", "sig_num_slices", "sig_n_points") if k in p})
    return SupervisedGraphBaseline(**kw)
  raise ValueError(kind)

def lr_lambda(step: int, total: int, warmup: int, min_ratio: float = 0.05):
  if step < warmup: return (step + 1) / max(1, warmup)
  t = (step - warmup) / max(1, total - warmup)
  return min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * min(1.0, t)))

def _autocast(device):
  return torch.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else torch.autocast("cpu", enabled=False)

@torch.no_grad()
def evaluate(model, store: TraceStore, scaler, device, batch_size: int, max_h: int, eval_mode: str, root_only: bool = False,
             kernel_group_size: int = 1, root_g0_for_h1: bool = False) -> dict:
  """Val-style evaluation: mean loss over chains (H<=max_h), diagnostics, and per-row predictions.
  root_only=False: per-row predictions from H=1 windows (Round 0). root_only=True (Ablation 1): each row is scored as the
  terminal step h = H_b - 1 of its single root-anchored chain (true multi-step rollout from z0 = E(G_root)).
  kernel_group_size > 1 (Ablation 2): the loss loop uses the same KernelGroupBatchSampler as training (shuffle=True, seed=0 ->
  deterministic) so val l_rank sees same-kernel pairs. root_g0_for_h1 (Ablation 2 B2): H=1 batches carry z0 = E(G_0) in both the
  loss loop and the per-row predictions (identical to training and to live search)."""
  model.eval()
  out = {"loss": float("nan"), "effective_rank": None, "invdyn_op_acc": None, "invdyn_axis_acc": None}
  if not store.rows: return {**out, "rows": []}
  losses, Z, accs, axs = [], [], [], []
  comps: dict[str, list[float]] = {k: [] for k in ("l_pred", "l_sig", "l_inv", "l_y", "l_valid", "l_delta", "l_rank")}
  if is_hetero(model): comps.update({k: [] for k in ("l_nll", "l_huber", "mean_log_var")})      # v2.2 diagnostics only
  # Deterministic fixed-seed shuffle (seed=0) so batch-level SIGReg and Z[:4096] effective_rank span all kernels uniformly
  # rather than evaluating single-kernel contiguous slices (which inflate SIGReg on identical z_0 copies).
  for b in make_loader(store, scaler, batch_size, True, max_h=max_h, seed=0, root_only=root_only, kernel_group_size=kernel_group_size,
                       root_g0_for_h1=root_g0_for_h1):
    b = batch_to(b, device)
    with _autocast(device):
      loss, logs = model.forward_losses(b)
    losses.append(float(loss)); Z.append(logs["_z"].float().cpu())
    for k in comps:
      if k in logs and np.isfinite(logs[k]): comps[k].append(float(logs[k]))
    if "invdyn_op_acc" in logs: accs.append(logs["invdyn_op_acc"])
    if "invdyn_axis_acc" in logs and np.isfinite(logs["invdyn_axis_acc"]): axs.append(logs["invdyn_axis_acc"])
  Zc = torch.cat(Z)[:4096]
  out.update(loss=float(np.mean(losses)), effective_rank=effective_rank(Zc), invdyn_op_acc=float(np.mean(accs)) if accs else None,
             invdyn_axis_acc=float(np.mean(axs)) if axs else None,
             **{k: (float(np.mean(v)) if v else None) for k, v in comps.items()})
  rows = []
  root_rows = bool(root_only) and eval_mode == "latent"
  row_loader = (make_loader(store, scaler, batch_size, False, max_h=max_h, root_only=True) if root_rows
                else make_loader(store, scaler, batch_size, False, max_h=1, horizons=[1], root_g0_for_h1=root_g0_for_h1))
  for b in row_loader:
    meta = b["meta"]; b = batch_to(b, device)
    with _autocast(device):
      p = model.predict_chain(b, mode=eval_mode)
    hh = (b["H"].long() - 1).clamp_min(0) if root_rows else torch.zeros(len(meta), dtype=torch.long, device=b["y"].device)
    ar = torch.arange(len(meta), device=b["y"].device)
    y, pv = p["y"][ar, hh].float().cpu().numpy(), p["valid_prob"][ar, hh].float().cpu().numpy()
    yt, ymk, vt = b["y"][ar, hh].cpu(), b["y_mask"][ar, hh].cpu(), b["valid"][ar, hh].cpu()
    lv = p["log_var"][ar, hh].float().cpu().numpy() if "log_var" in p else None      # v2.2 B2_AB2_HeteroNLL
    for i, m in enumerate(meta):
      if lv is None: rows.append(make_row(m, float(yt[i]) if bool(ymk[i]) else None, y[i], bool(vt[i] > 0.5), pv[i]))
      else: rows.append(make_row(m, float(yt[i]) if bool(ymk[i]) else None, y[i], bool(vt[i] > 0.5), pv[i],
                                 pred_std=float(np.exp(0.5 * lv[i])), pred_log_var=float(lv[i])))
  out["rows"] = rows
  out.update(row_metrics(rows))
  return out

def critic_pred_select(va: dict, fallback: float) -> float:
  """val_critic_pred = l_y + l_valid + l_pred (+ 0.5 * l_delta if present & finite); falls back to val loss."""
  def fin(x): return x is not None and np.isfinite(x)
  if not all(fin(va.get(k)) for k in ("l_y", "l_valid", "l_pred")): return fallback
  s = float(va["l_y"] + va["l_valid"] + va["l_pred"])
  if fin(va.get("l_delta")): s += 0.5 * float(va["l_delta"])
  return s

def critic_rank_select(va: dict, fallback: float, kind: str = "jepa") -> float:
  """val_critic_rank (Ablation 2, VAL only): jepa = l_y + l_valid + l_pred + 0.5 * l_delta + l_rank; supervised = l_y + l_valid +
  l_rank (l_delta / l_rank added when present & finite). Falls back to val loss when a required component is missing."""
  def fin(x): return x is not None and np.isfinite(x)
  req = ("l_y", "l_valid", "l_pred") if kind == "jepa" else ("l_y", "l_valid")
  if not all(fin(va.get(k)) for k in req): return fallback
  s = float(sum(va[k] for k in req))
  if kind == "jepa" and fin(va.get("l_delta")): s += 0.5 * float(va["l_delta"])
  if fin(va.get("l_rank")): s += float(va["l_rank"])
  return s

def row_metrics(rows: list[dict]) -> dict:
  tv = [r for r in rows if r["true_valid"] and r["true_log_speedup"] is not None]
  ro = rollout_entries(rows)
  hmax = {}
  for e in ro: hmax[e["kernel_hash"]] = e if e["horizon"] >= hmax.get(e["kernel_hash"], {"horizon": 0})["horizon"] else hmax[e["kernel_hash"]]
  out = {"valid_auroc": auroc([r["true_valid"] for r in rows], [r["pred_valid_prob"] for r in rows]),
         "spearman": _spearman([r["true_log_speedup"] for r in tv], [r["pred_log_speedup"] for r in tv]),
         "rollout_regret": float(np.mean([e["regret"] for e in hmax.values()])) if hmax else None,
         "mae": float(np.mean([abs(r["true_log_speedup"] - r["pred_log_speedup"]) for r in tv])) if tv else None}
  tvs = [r for r in tv if r.get("pred_std") is not None]
  if tvs:                     # v2.2 B2_AB2_HeteroNLL: calibration of the predicted sigma (keys absent for every other model)
    e = np.array([r["true_log_speedup"] - r["pred_log_speedup"] for r in tvs]); sd = np.array([r["pred_std"] for r in tvs])
    out.update(hetero_nll=float(np.mean(0.5 * ((e / sd) ** 2 + 2 * np.log(sd)))), hetero_mean_std=float(np.mean(sd)),
               hetero_spearman_std_abs_err=_spearman(sd.tolist(), np.abs(e).tolist()),
               hetero_coverage_1sigma=float(np.mean(np.abs(e) <= sd)), hetero_coverage_2sigma=float(np.mean(np.abs(e) <= 2 * sd)))
  return out

def train_torch(cfg: dict, stores: dict, scaler: FeatureScaler, out_dir: Path, device: torch.device, log) -> dict:
  tc = cfg.get("train", {})
  seed = int(tc.get("seed", 42)); torch.manual_seed(seed); np.random.seed(seed)
  model = build_model(cfg).to(device)
  name = cfg["model"].get("name", cfg["model"]["kind"])
  max_h = int(tc.get("max_h", 4)) if cfg["model"]["kind"] == "jepa" else 1
  horizons = None if cfg["model"]["kind"] == "jepa" else [1]
  eval_mode = cfg["model"].get("eval_mode", "latent" if cfg["model"]["kind"] == "jepa" else "encoder")
  bs, epochs = int(tc.get("batch_size", 64)), int(tc.get("epochs", 30))
  root_only = bool(tc.get("root_only", False))
  select_metric = tc.get("select_metric", "val_loss")
  if select_metric not in ("val_loss", "val_critic_pred", "val_critic_rank"):
    raise ValueError(f"train.select_metric must be val_loss|val_critic_pred|val_critic_rank, got {select_metric!r}")
  kernel_group_size = int(tc.get("kernel_group_size", 1))
  root_g0_for_h1 = bool(tc.get("root_g0_for_h1", False))
  if root_g0_for_h1 and max_h != 1: raise ValueError("train.root_g0_for_h1 requires H=1 chains (supervised kind / max_h=1)")
  ev = dict(kernel_group_size=kernel_group_size, root_g0_for_h1=root_g0_for_h1)
  train_loader = make_loader(stores["train"], scaler, bs, True, max_h=max_h, horizons=horizons, seed=seed, root_only=root_only, **ev)
  decay, no_decay = [], []
  for n, p in model.named_parameters():
    (no_decay if p.ndim < 2 or "emb" in n or "norm" in n or ".ln" in n else decay).append(p)
  opt = torch.optim.AdamW([{"params": decay, "weight_decay": float(tc.get("weight_decay", 0.05))},
                           {"params": no_decay, "weight_decay": 0.0}], lr=float(tc.get("lr", 3e-4)), betas=(0.9, 0.95))
  total = max(1, epochs * len(train_loader)); warm = int(float(tc.get("warmup_frac", 0.05)) * total)
  sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: lr_lambda(s, total, warm))
  clip = float(tc.get("grad_clip", 1.0))
  best, best_ep, step = float("inf"), -1, 0
  ck = out_dir / f"best_{name}.pt"
  max_steps = int(tc.get("max_steps_per_epoch", 0)) or None
  for ep in range(epochs):
    model.train(); t0 = time.time(); tl = []
    for i, b in enumerate(train_loader):
      if max_steps and i >= max_steps: break
      b = batch_to(b, device)
      with _autocast(device):
        loss, logs = model.forward_losses(b)
      opt.zero_grad(set_to_none=True); loss.backward()
      gn = torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
      if torch.isfinite(gn): opt.step()
      sched.step(); step += 1; tl.append(float(loss.detach()))
    va = evaluate(model, stores["val"], scaler, device, bs, max_h, eval_mode, root_only, **ev)
    ood = evaluate(model, stores["test_ood"], scaler, device, bs, max_h, eval_mode, root_only, **ev) if tc.get("monitor_ood", True) else {}
    rec = {"epoch": ep, "step": step, "lr": sched.get_last_lr()[0], "train_loss": float(np.mean(tl)) if tl else None,
           "val_loss": va["loss"], "val_l_pred": va.get("l_pred"), "val_l_sig": va.get("l_sig"),
           "val_l_inv": va.get("l_inv"), "val_l_y": va.get("l_y"), "val_l_valid": va.get("l_valid"), "val_l_delta": va.get("l_delta"),
           "val_l_rank": va.get("l_rank"),
           "effective_rank": va["effective_rank"], "invdyn_op_acc": va["invdyn_op_acc"],
           "invdyn_axis_acc": va["invdyn_axis_acc"], "valid_auroc": va.get("valid_auroc"), "val_spearman": va.get("spearman"),
           "val_rollout_regret": va.get("rollout_regret"), "ood_rollout_regret": ood.get("rollout_regret"),
           "ood_spearman": ood.get("spearman"), "epoch_s": time.time() - t0}
    if is_hetero(model): rec.update(val_l_nll=va.get("l_nll"), val_l_huber=va.get("l_huber"), val_mean_log_var=va.get("mean_log_var"))
    # checkpoint selection: VAL ONLY (test_ood is monitor-only and never used for selection)
    sel = va["loss"] if np.isfinite(va["loss"]) else (rec["train_loss"] or float("inf"))
    if select_metric == "val_critic_pred":
      sel = critic_pred_select(va, sel)
    elif select_metric == "val_critic_rank":
      sel = critic_rank_select(va, sel, cfg["model"]["kind"])
    rec["select_metric"] = select_metric; rec["select_value"] = sel
    log(rec)
    if sel < best:
      best, best_ep = sel, ep
      ckd = {"model": model.state_dict(), "cfg": cfg, "scaler": scaler.state_dict(), "epoch": ep}
      if is_hetero(model): ckd.update(model_type=HETERO_MODEL_TYPE, hetero_nll=True)     # v2.2 auto-detect keys (eval / jepa_search)
      torch.save(ckd, ck)
  if ck.exists(): model.load_state_dict(torch.load(ck, map_location=device, weights_only=False)["model"])
  va = evaluate(model, stores["val"], scaler, device, bs, max_h, eval_mode, root_only, **ev)
  te = evaluate(model, stores["test_ood"], scaler, device, bs, max_h, eval_mode, root_only, **ev)
  diag = {"effective_rank": va["effective_rank"], "invdyn_op_acc": va["invdyn_op_acc"], "invdyn_axis_acc": va["invdyn_axis_acc"],
          "valid_auroc": va.get("valid_auroc"), "best_epoch": best_ep, "best_val_loss": best, "eval_mode": eval_mode,
          "select_metric": select_metric, "best_select_value": best, "root_only": root_only,
          "kernel_group_size": kernel_group_size, "root_g0_for_h1": root_g0_for_h1, "monitor_ood": bool(tc.get("monitor_ood", True)),
          "param_counts": model.param_counts()}
  if is_hetero(model): diag.update(model_type=HETERO_MODEL_TYPE, hetero_nll=True, pred_std_definition="exp(0.5 * log_var)",
                                   log_var_clamp=[model.critic.log_var_min, model.critic.log_var_max])
  path = out_dir / f"eval_preds_{name}.json"
  write_eval_preds(path, name, cfg, diag, {"val": va["rows"], "test_ood": te["rows"]})
  return {"eval_preds": str(path), "checkpoint": str(ck), "diagnostics": diag}

def train_lgbm(cfg: dict, stores: dict, out_dir: Path, log) -> dict:
  name = cfg["model"].get("name", "lgbm")
  X, y, v, m = tabular_matrix(stores["train"])
  model = LightGBMBaseline(cfg["model"].get("params", {})).fit(X, y, v, m, split="train")
  model.save(out_dir / "lgbm")
  split_rows, mets = {}, {}
  for s in ("val", "test_ood"):
    st = stores[s]
    if not st.rows: split_rows[s] = []; continue
    Xs, ys, vs, ms = tabular_matrix(st)
    yp, pp = model.predict(Xs)
    split_rows[s] = [make_row(r, r["y"] if r["y_ok"] else None, yp[i], r["valid"], pp[i]) for i, r in enumerate(st.rows)]
    mets[s] = row_metrics(split_rows[s])
  log({"epoch": 0, "val": mets.get("val"), "test_ood_monitor": mets.get("test_ood")})
  diag = {"effective_rank": None, "invdyn_op_acc": None, "invdyn_axis_acc": None, "valid_auroc": (mets.get("val") or {}).get("valid_auroc"),
          "n_features": int(X.shape[1]), "n_train_rows": int(len(X))}
  path = out_dir / f"eval_preds_{name}.json"
  write_eval_preds(path, name, cfg, diag, split_rows)
  return {"eval_preds": str(path), "diagnostics": diag}

def assert_single_gpu_table(uri, gpu_id: str = SM120_GPU_ID, expected_rows: int | None = SM120_ROWS) -> dict:
  """sm_120-only provenance guard (same rule as models/ssl_pretrain.assert_single_gpu_table, which v2.1 B2_AB2 / causal runs used):
  the labeled table holds rows of exactly one gpu_id (== gpu_id) and, if given, exactly expected_rows rows (89,986 for the backup)."""
  import lance, pyarrow.compute as pc
  ds = lance.dataset(str(uri)); n = ds.count_rows()
  if "gpu_id" not in ds.schema.names: raise RuntimeError(f"{uri}: no gpu_id column; cannot prove single-GPU provenance")
  ids = sorted(str(x) for x in pc.unique(ds.to_table(columns=["gpu_id"])["gpu_id"]).to_pylist())
  if ids != [gpu_id]: raise RuntimeError(f"cross-GPU leakage guard: {uri} gpu_ids={ids}, required exactly [{gpu_id}]")
  if expected_rows is not None and n != int(expected_rows):
    raise RuntimeError(f"cross-GPU leakage guard: {uri} has {n} rows != {expected_rows}")
  return {"lance": str(uri), "rows": n, "gpu_ids": ids}

def variant_config(variant: str, config_path=None, seed: int = 42, label_frac: float = 1.0) -> dict:
  """v2.2 variant cfg: the matched AB2 config of its kind + exactly the variant param overrides; tagged like ssl_pretrain scratch
  runs (<variant>_f1_s<seed>) and with monitor_ood = False (selection on VAL only)."""
  import copy
  v = VARIANTS[variant]
  cfg = copy.deepcopy(load_config(config_path or v["config"]))
  if cfg["model"]["kind"] != v["kind"]: raise ValueError(f"{variant} needs a {v['kind']} config, got kind={cfg['model']['kind']!r}")
  cfg["model"]["params"] = {**cfg["model"].get("params", {}), **v["params"]}
  cfg["model"].update(name=f"{variant}_f{label_frac:g}_s{seed}", model_type=variant, variant=variant)
  cfg.setdefault("train", {}).update(seed=int(seed), monitor_ood=False)
  return cfg

def main(argv=None) -> dict:
  ap = argparse.ArgumentParser()
  ap.add_argument("--config", default=None, help="TOML config (required unless --variant; default for --variant: its AB2 config)")
  ap.add_argument("--lance", required=True); ap.add_argument("--splits", required=True)
  ap.add_argument("--out-dir", required=True); ap.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
  ap.add_argument("--limit", type=int, default=None, help="debug: read only the first N Lance rows")
  ap.add_argument("--epochs", type=int, default=None)
  # ---- v2.2 (opt-in; without these flags the CLI behaves exactly as before) ----
  ap.add_argument("--variant", choices=sorted(VARIANTS), default=None, help="v2.2 B2_AB2_HeteroNLL (AB2 recipe + hetero head)")
  ap.add_argument("--seed", type=int, default=None, help="override train.seed (variant runs: run tag suffix _s<seed>)")
  ap.add_argument("--require-gpu-id", default=None, help=f"abort unless --lance holds only this gpu_id (sm_120: {SM120_GPU_ID})")
  ap.add_argument("--expected-rows", "--expect-rows", dest="expected_rows", type=int, default=None,
                  help=f"with --require-gpu-id: exact Lance row count (sm_120 AB2 backup: {SM120_ROWS})")
  ap.add_argument("--allow-unguarded", action="store_true", help="--variant without --require-gpu-id (CPU smoke tests only)")
  ap.add_argument("--max-steps-per-epoch", type=int, default=None, help="debug: cap optimizer steps per epoch")
  ap.add_argument("--gpu-guard", action=argparse.BooleanOptionalAction, default=None, help="override train.gpu_guard")
  args = ap.parse_args(argv)
  if args.config is None and args.variant is None: ap.error("--config is required (or --variant)")
  provenance = None
  if args.require_gpu_id: provenance = assert_single_gpu_table(args.lance, args.require_gpu_id, args.expected_rows)
  elif args.expected_rows is not None: ap.error("--expected-rows needs --require-gpu-id")
  elif args.variant and not args.allow_unguarded:
    ap.error(f"--variant needs the sm_120 guard: --require-gpu-id {SM120_GPU_ID} --expected-rows {SM120_ROWS} (or --allow-unguarded)")
  if args.variant:
    cfg = variant_config(args.variant, args.config, seed=42 if args.seed is None else args.seed)
  else:
    cfg = load_config(args.config)
    if args.seed is not None: cfg.setdefault("train", {})["seed"] = args.seed
  if args.epochs is not None: cfg.setdefault("train", {})["epochs"] = args.epochs
  if args.max_steps_per_epoch: cfg.setdefault("train", {})["max_steps_per_epoch"] = args.max_steps_per_epoch
  if args.gpu_guard is not None: cfg.setdefault("train", {})["gpu_guard"] = bool(args.gpu_guard)
  if provenance is not None: cfg.setdefault("data", {})["provenance"] = provenance
  out = Path(args.out_dir) / cfg["model"]["name"] if args.variant else Path(args.out_dir)
  out.mkdir(parents=True, exist_ok=True)
  torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "2")))
  dcfg = cfg.get("data", {})
  stores, scaler, sp = load_split_stores(args.lance, args.splits, backend_mode=dcfg.get("backend_mode"), limit=args.limit or dcfg.get("limit"))
  name = cfg["model"].get("name", cfg["model"]["kind"])
  mf = open(out / f"metrics_{name}.jsonl", "a")
  def log(rec):
    mf.write(json.dumps(rec, default=lambda x: None) + "\n"); mf.flush(); print(json.dumps(rec, default=lambda x: None), flush=True)
  log({"event": "start", "config": args.config, "lance": args.lance, "splits": args.splits, "splits_version": sp.get("version"),
       "rows": {s: len(st.rows) for s, st in stores.items()}, "scaler_fit_split": scaler.fit_split,
       **({"variant": args.variant, "provenance": provenance, "params": cfg["model"].get("params")} if args.variant else {})})
  try:
    if cfg["model"]["kind"] == "lgbm": res = train_lgbm(cfg, stores, out, log)
    else:
      device = pick_device(args.device)
      guard = None
      if device.type == "cuda" and cfg.get("train", {}).get("gpu_guard", True):
        from scripts.gpu_guard import GpuGuard
        guard = GpuGuard(timeout_s=float(cfg.get("train", {}).get("gpu_guard_timeout_s", 60))); guard.__enter__()
      try: res = train_torch(cfg, stores, scaler, out, device, log)
      finally:
        if guard is not None:
          try: guard.__exit__(None, None, None)
          except Exception as e: log({"event": "gpu_guard_exit_warning", "error": str(e)})
    log({"event": "done", **{k: v for k, v in res.items() if k != "diagnostics"}})
    if args.variant: res["summary"] = str(write_variant_summary(out, cfg, res, provenance))
    return res
  finally: mf.close()

def write_variant_summary(out: Path, cfg: dict, res: dict, provenance: dict | None) -> Path:
  """summary.json in the ssl_pretrain scratch layout (per-split row_metrics + per_family) for v2.2 variant runs."""
  ep = json.loads(Path(res["eval_preds"]).read_text())
  summ = {"method": cfg["model"]["variant"], "model_type": cfg["model"].get("model_type"), "tag": cfg["model"]["name"],
          "seed": cfg["train"].get("seed"), "label_frac": 1.0, "checkpoint": res["checkpoint"], "eval_preds": res["eval_preds"],
          "provenance": provenance, "params": cfg["model"].get("params"), "diagnostics": res["diagnostics"]}
  for s in ("val", "test_ood"):
    rows = ep["splits"].get(s, {}).get("rows", [])
    summ[s] = {**row_metrics(rows), "n_rows": len(rows), "n_kernels": len({r["kernel_hash"] for r in rows}),
               "per_family": {f: row_metrics([r for r in rows if r["model_family"] == f]) for f in sorted({r["model_family"] for r in rows})}}
  p = out / "summary.json"; p.write_text(json.dumps(summ, indent=1, default=str))
  return p

if __name__ == "__main__":
  main()
