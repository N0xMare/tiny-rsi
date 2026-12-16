#!/usr/bin/env python3
"""GraphJEPA-V2-MultiStep (Worker V2-B): multi-step OPEN-LOOP latent-rollout training of the JEPA world model.

  CUDA_VISIBLE_DEVICES="" src/.venv/bin/python -m models.multistep_jepa --lance data/traces.lance --splits data/splits.json \
      --out-dir runs/v2/multistep/dev --device cpu --epochs 2 [--init-ssl runs/track_c/l4_v1/ssl/ssl_backbone.pt | --init-from best.pt]

Question addressed: v1 `encoder_score` (Critic(E(G_{t+1}), z0)) beat open-loop `latent_rollout` (Critic(P_phi^H(E(G_0), a_1..a_H), z0)).
Hypothesis: the predictor drifts over H = 2..4 open-loop steps and the critic was never made robust to the drifted z_hat_h.
This trainer makes the rolled-out latent the first-class object:

  z_0 = E(G_0),  z_h = E(G_h)  (h = 1..L, L in 1..4; G_h observed where compiled)
  z_hat_0 = z_0,  z_hat_h = P_phi(z_hat_{h-1}, a_h)   (pure open loop; optional scheduled sampling p: 0.2 -> 0 over 25 % epochs)
  L_rollout = sum_h w_h MSE(z_hat_h, z_h) / sum_h w_h  (+ lambda_cos (1 - cos))
  L_sig     = SIGReg(concat(z_0 [dedup per kernel], z_1..L, z_hat_1..L))   lejepa EppsPulley(n_points=17) + SlicingUnivariateTest(1024)
  L_inv     = CE(InvDyn(z_{h-1}, z_h), a_h) + 0.5 CE(InvDyn(z_hat_{h-1}, z_hat_h), a_h)
  L_critic  = [Huber + BCE(valid, neg-weighted) + lambda_rank * within-kernel pairwise rank](Critic(z_hat_h, z_0))
              + enc_critic_weight * [same](Critic(z_h, z_0))           (keeps the SAME checkpoint sharp in encoder_score mode)
  No EMA, no stop-gradient (LeJEPA: SIGReg prevents collapse).

Data: rows of ONE GPU (default RTX 5060 Ti, gpu_id GPU-09046acc-...) of --lance, assigned to train/val/test_ood ONLY by kernel_hash
membership in the frozen --splits splits.json. Chains = for every row its longest applied-opts replay-prefix ancestor chain
(H <= max_h, exactly eval_modes.root_chains / ssl_pretrain root_only chains) -> every row is a chain terminal exactly once.
Scaler: --init-ssl / --init-from reuse the checkpoint's scaler (fit on train-side data only); scratch fits on train only.
Selection: STRICTLY val open-loop latent_rollout regret (mean over horizons H=1..4 of eval_modes.predict_latent_root rows);
test_ood is never touched before the final evaluation. Checkpoint = models.train/jepa_search format {"model","cfg","scaler",
"epoch"} + aliases {"model_state","config","kind":"jepa"} -> jepa_search.load_checkpoint / eval_modes.load_checkpoint load it as-is.
Final: eval_modes.run_eval on val + test_ood (encoder_score, latent_rollout, latent_1step, hybrid + calibrated/counterfactual) ->
summary.json + eval_preds.json (the latent_rollout eval_preds contract) in --out-dir.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
import time
import tomllib
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

JEPA_LAB = Path(__file__).resolve().parents[1]
if str(JEPA_LAB) not in sys.path: sys.path.insert(0, str(JEPA_LAB))

from models.dataset import (MAX_H, FeatureScaler, KernelGroupBatchSampler, TraceStore, TRACE_COLUMNS, _replay_key,  # noqa: E402
                            batch_to, collate_actions, collate_graphs, load_splits)
from models.jepa_world_model import (JepaConfig, JepaWorldModel, critic_loss, effective_rank, invdyn_loss,  # noqa: E402
                                     pairwise_rank_loss)
from models.baselines import rollout_entries  # noqa: E402
import models.train as T  # noqa: E402
import models.eval_modes as EM  # noqa: E402

MODEL_ARCH = "GraphJEPA-V2-MultiStep"
GPU_5060TI = "GPU-09046acc-1f65-978a-ea60-bcc39589ef07"
SPLITS_ALL = ("train", "val", "test_ood")
BASE_CONFIG = JEPA_LAB / "configs" / "phase2_jepa_ablation2.toml"
ARCH_KEYS = ("d_model", "z_dim", "layers", "heads", "ffn_mult", "dropout", "d_action", "pred_hidden", "pred_blocks", "head_hidden",
             "sig_num_slices", "sig_n_points")
SSL_INIT_PREFIXES = ("encoder.", "predictor.", "action_enc.", "invdyn.")
HW_PRESETS = {"uniform": [1.0, 1.0, 1.0, 1.0], "upweight": [1.0, 1.25, 1.5, 1.5], "late": [1.0, 1.5, 2.0, 2.0]}

# ================================================================================================================ data
def read_gpu_rows(uri, gpu_id: str | None = GPU_5060TI, backend_mode: str | None = "cuda_nvrtc", limit: int | None = None) -> list[dict]:
  """Read-only Lance scan restricted to one gpu_id (+ backend_mode) -> rows in dataset.read_lance_rows format (+ gpu_id)."""
  import lance
  ds = lance.dataset(str(uri))
  cols = [c for c in TRACE_COLUMNS if c in ds.schema.names] + (["gpu_id"] if "gpu_id" in ds.schema.names else [])
  conds = []
  if gpu_id:
    if "gpu_id" not in ds.schema.names: raise ValueError(f"{uri}: no gpu_id column, cannot filter to {gpu_id}")
    conds.append(f"gpu_id = '{gpu_id}'")
  if backend_mode: conds.append(f"backend_mode = '{backend_mode}'")
  rows = ds.to_table(columns=cols, filter=" AND ".join(conds) or None, limit=limit).to_pylist()
  if gpu_id and any(r.get("gpu_id") != gpu_id for r in rows): raise AssertionError("gpu_id filter violated")
  return rows

def load_gpu_split_stores(lance_uri, splits_path, gpu_id=GPU_5060TI, backend_mode="cuda_nvrtc", limit=None,
                          splits_wanted=SPLITS_ALL) -> tuple[dict, dict, dict]:
  """-> ({split: TraceStore}, splits dict, stats). Rows are assigned ONLY by kernel_hash membership in splits.json (disjointness is
  asserted by load_splits); rows of kernels outside every split are dropped and counted."""
  sp = load_splits(splits_path)
  rows = read_gpu_rows(lance_uri, gpu_id, backend_mode, limit)
  k2f = sp.get("kernel_to_family", {})
  stores = {s: TraceStore([r for r in rows if r["kernel_hash"] in sp["_sets"].get(s, set())], s, k2f) for s in splits_wanted}
  known = set().union(*sp["_sets"].values())
  stats = {"gpu_id": gpu_id, "backend_mode": backend_mode, "rows_read": len(rows),
           "rows_unassigned": sum(1 for r in rows if r["kernel_hash"] not in known),
           "rows": {s: len(st.rows) for s, st in stores.items()},
           "kernels": {s: len({r["kernel_hash"] for r in st.rows}) for s, st in stores.items()}}
  return stores, sp, stats

def trajectory_chains(store: TraceStore, max_h: int = MAX_H, mode: str = "root") -> list[dict]:
  """Multi-step optimization chains linked by exact (kernel_hash, applied_opts replay-prefix) chaining.

  For every row i: path = [r_1, ..., r_L = i], parent(row) = the same-kernel row whose applied opts == row.applied[:-1]
  (eval_modes.root_chains canonical logic; no G_{t+1} needed to link), L <= max_h. Chain dict:
    rows   [r_1..r_L]  (a_h = rows[r_h].action, y_h / valid_h = rows[r_h] labels)
    g      [G_0, G_1, ..., G_L] graph keys: G_0 = rows[r_1].g_t; G_h = rows[r_h].g_t1, falling back to rows[r_{h+1}].g_t
           (the child's pre-state is the parent's post-state) -> None when never compiled (masked in the losses)
    H = L, kernel_hash, split.
  mode="root": one chain per row (each row is a terminal exactly once, 1:1 critic weight; matches latent_rollout eval).
  mode="all":  additionally every suffix window path[-h:] for h < L (denser dynamics supervision, overlapping critic rows)."""
  if mode not in ("root", "all"): raise ValueError(f"chain mode must be root|all, got {mode!r}")
  idx: dict[str, dict[tuple, int]] = {}
  for i, r in enumerate(store.rows):
    if r["applied"]: idx.setdefault(r["kernel_hash"], {}).setdefault(_replay_key(r["applied"]), i)
  out = []
  for i, r in enumerate(store.rows):
    kh = r["kernel_hash"]
    path, key = [i], (_replay_key(r["applied"]) if r["applied"] else None)
    while key is not None and len(key) > 1 and len(path) < max_h:
      p = idx[kh].get(key[:-1])
      if p is None: break
      path.append(p); key = key[:-1]
    path.reverse()
    windows = [path] if mode == "root" else [path[-h:] for h in range(len(path), 0, -1)]
    for w in windows:
      assert all(store.rows[j]["kernel_hash"] == kh for j in w)
      g = [store.rows[w[0]]["g_t"]]
      for h, j in enumerate(w):
        gk = store.rows[j]["g_t1"]
        if gk is None and h + 1 < len(w): gk = store.rows[w[h + 1]]["g_t"]
        g.append(gk)
      out.append({"rows": w, "H": len(w), "g": g, "kernel_hash": kh, "split": store.split})
  return out

class TrajectoryChainDataset(torch.utils.data.Dataset):
  """(G_0, [a_1..a_L], [G_1..G_L], [y_1..y_L], [valid_1..valid_L]) chains of ONE split store (L in 1..max_h)."""
  def __init__(self, store: TraceStore, max_h: int = MAX_H, mode: str = "root", allowed_kernels: set[str] | None = None):
    self.store, self.max_h, self.mode = store, int(max_h), mode
    self.chains = trajectory_chains(store, max_h, mode)
    if allowed_kernels is not None:
      bad = {c["kernel_hash"] for c in self.chains} - set(allowed_kernels)
      if bad: raise AssertionError(f"leakage guard: {len(bad)} chain kernels of split {store.split!r} are not in that split")
  def __len__(self): return len(self.chains)
  def __getitem__(self, i): return self.chains[i]
  def kernel_hashes(self) -> set[str]: return {c["kernel_hash"] for c in self.chains}
  def horizon_hist(self) -> dict:
    h: dict[str, int] = {}
    for c in self.chains: h[str(c["H"])] = h.get(str(c["H"]), 0) + 1
    return dict(sorted(h.items()))
  def example(self, i: int) -> dict:
    c = self.chains[i]; R = self.store.rows
    return {"G": c["g"], "actions": [R[j]["action"] for j in c["rows"]], "y": [R[j]["y"] if R[j]["y_ok"] else None for j in c["rows"]],
            "valid": [R[j]["valid"] for j in c["rows"]], "H": c["H"], "kernel_hash": c["kernel_hash"]}

def collate_trajectories(store: TraceStore, chains: list[dict], scaler: FeatureScaler | None, kernel_group_size: int = 1) -> dict:
  """Padded [B, Hm] batch in models.dataset.collate_chains layout (g0, gnext/next_pos, actions, y, valid, step/next/y masks,
  term_pos, kernel_ids, root_g0_first_idx, meta of the terminal rows) so JepaWorldModel.forward_losses also accepts it."""
  B = len(chains); Hm = max(c["H"] for c in chains)
  R = store.rows
  g0 = [store.graphs[c["g"][0]] for c in chains]; gpu0 = [R[c["rows"][0]]["gpu"] for c in chains]
  acts = []
  y = torch.zeros(B, Hm); valid = torch.zeros(B, Hm)
  step_mask = torch.zeros(B, Hm, dtype=torch.bool); next_mask = torch.zeros(B, Hm, dtype=torch.bool); y_mask = torch.zeros(B, Hm, dtype=torch.bool)
  gn, gpun, pos = [], [], []
  for b, c in enumerate(chains):
    for h in range(Hm):
      if h < c["H"]:
        r = R[c["rows"][h]]
        acts.append(r["action"]); step_mask[b, h] = True
        y[b, h] = r["y"]; valid[b, h] = float(r["valid"]); y_mask[b, h] = r["y_ok"]
        gk = c["g"][h + 1]
        if gk is not None:
          next_mask[b, h] = True; gn.append(store.graphs[gk]); gpun.append(r["gpu"]); pos.append(b * Hm + h)
      else: acts.append(None)
  a = {k: v.view(B, Hm) for k, v in collate_actions(acts).items()}
  kid: dict[str, int] = {}; first: list[int] = []
  for b, c in enumerate(chains):
    if c["kernel_hash"] not in kid: kid[c["kernel_hash"]] = len(kid); first.append(b)
  last = [R[c["rows"][-1]] for c in chains]
  return {"kernel_ids": torch.tensor([kid[c["kernel_hash"]] for c in chains], dtype=torch.long),
          "root_g0_first_idx": torch.tensor(first, dtype=torch.long), "kernel_group_size": int(kernel_group_size),
          "g0": collate_graphs(g0, gpu0, scaler), "gnext": collate_graphs(gn, gpun, scaler) if gn else None,
          "next_pos": torch.tensor(pos, dtype=torch.long), "actions": a, "y": y, "valid": valid, "step_mask": step_mask,
          "next_mask": next_mask, "y_mask": y_mask, "H": torch.tensor([c["H"] for c in chains]),
          "term_pos": torch.tensor([b * Hm + (c["H"] - 1) for b, c in enumerate(chains)], dtype=torch.long),
          "prev_pos": torch.tensor([b * Hm + (c["H"] - 2) for b, c in enumerate(chains) if c["H"] >= 2], dtype=torch.long),
          "prev_term_pos": torch.tensor([b * Hm + (c["H"] - 1) for b, c in enumerate(chains) if c["H"] >= 2], dtype=torch.long),
          "split": store.split,
          "meta": [{"transition_id": r["transition_id"], "kernel_hash": r["kernel_hash"], "model_family": r["model_family"],
                    "step": r["step"]} for r in last]}

def make_chain_loader(ds: TrajectoryChainDataset, scaler, batch_size: int, shuffle: bool, seed: int = 0,
                      kernel_group_size: int = 1) -> torch.utils.data.DataLoader:
  kgs = int(kernel_group_size)
  collate = lambda ch: collate_trajectories(ds.store, ch, scaler, kgs)
  if kgs > 1:
    bs = KernelGroupBatchSampler(ds.chains, ds.store, batch_size, kgs, shuffle=shuffle, seed=seed)
    return torch.utils.data.DataLoader(ds, batch_sampler=bs, num_workers=0, collate_fn=collate)
  g = torch.Generator(); g.manual_seed(seed)
  return torch.utils.data.DataLoader(ds, batch_size=batch_size, shuffle=shuffle, generator=g, num_workers=0, collate_fn=collate)

# ================================================================================================================ objective
@dataclass
class MultiStepHParams:
  horizon_weights: list = field(default_factory=lambda: [1.0, 1.0, 1.0, 1.0])
  lambda_cos: float = 0.0              # optional smooth (1 - cosine) rollout term
  enc_critic_weight: float = 0.3       # critic(z_h = E(G_h), z_0) auxiliary (encoder_score sharpness)
  inv_rollout_weight: float = 0.5      # InvDyn on rolled-out (z_hat_{h-1}, z_hat_h)
  critic_steps: str = "terminal"       # terminal: Critic(z_hat_H) once per chain (= once per row in root mode) | all: every step h
  sig_include_pred: bool = True        # SIGReg over z_hat_1..L too
  scheduled_sampling_p: float = 0.0    # initial teacher-forcing prob, linearly -> 0 over the first ss_frac of epochs
  ss_frac: float = 0.25
  @classmethod
  def from_dict(cls, d: dict) -> "MultiStepHParams":
    return cls(**{k: v for k, v in (d or {}).items() if k in cls.__dataclass_fields__})

def parse_horizon_weights(s: str | list | None, max_h: int = MAX_H) -> list[float]:
  if s is None: w = HW_PRESETS["uniform"]
  elif isinstance(s, (list, tuple)): w = [float(x) for x in s]
  elif s in HW_PRESETS: w = HW_PRESETS[s]
  else: w = [float(x) for x in str(s).split(",") if x.strip()]
  if not w or any(x < 0 or not math.isfinite(x) for x in w): raise ValueError(f"bad horizon weights {s!r}")
  w = (list(w) + [w[-1]] * max_h)[:max_h]
  return w

def ss_prob(hp: MultiStepHParams, epoch: int, epochs: int) -> float:
  """Scheduled sampling: p0 at epoch 0, linear decay to 0 at ss_frac * epochs (default p0 = 0 -> pure open loop)."""
  p0 = float(hp.scheduled_sampling_p)
  if p0 <= 0: return 0.0
  end = max(1.0, hp.ss_frac * epochs)
  return max(0.0, p0 * (1.0 - epoch / end))

def open_loop_rollout(model: JepaWorldModel, z0: torch.Tensor, a_emb: torch.Tensor, z_true: torch.Tensor | None = None,
                      obs: torch.Tensor | None = None, ss_p: float = 0.0, generator: torch.Generator | None = None) -> torch.Tensor:
  """z_hat_h = P_phi(z_hat_{h-1}, a_h), z_hat_0 = z_0 -> [B, H, D]. With ss_p > 0, the INPUT state of step h >= 2 is replaced
  per chain by the encoded z_{h-1} with probability ss_p where observed (scheduled sampling); ss_p = 0 is pure open loop."""
  B, Hm = a_emb.shape[:2]
  zs, z = [], z0
  for h in range(Hm):
    zin = z
    if ss_p > 0 and h > 0 and z_true is not None:
      u = torch.rand(B, generator=generator).to(z.device)
      tf = (u < ss_p) & obs[:, h - 1]
      zin = torch.where(tf[:, None], z_true[:, h - 1].to(z.dtype), z)
    z = model.predictor(zin, a_emb[:, h]); zs.append(z)
  return torch.stack(zs, 1)

def multistep_losses(model: JepaWorldModel, batch: dict, hp: MultiStepHParams, ss_p: float = 0.0,
                     generator: torch.Generator | None = None) -> tuple[torch.Tensor, dict]:
  cfg = model.cfg
  a = batch["actions"]; B, Hm = a["op"].shape
  step, nm, pos = batch["step_mask"], batch["next_mask"], batch["next_pos"]
  z0 = model.encoder(batch["g0"])                                            # [B, D]
  D = z0.shape[-1]
  a_emb = model.action_enc(a)                                                # [B, Hm, d_a]
  zt = model.encoder(batch["gnext"]) if batch["gnext"] is not None and pos.numel() else None
  z_true = None
  if zt is not None:
    z_true = torch.zeros(B * Hm, D, dtype=zt.dtype, device=zt.device).index_copy(0, pos, zt).view(B, Hm, D)
  zh = open_loop_rollout(model, z0, a_emb, z_true, nm, ss_p, generator)     # [B, Hm, D]
  f = lambda t: float(t.detach())
  logs: dict = {"ss_p": ss_p}
  zero = zh.sum() * 0
  w = torch.tensor(hp.horizon_weights[:Hm], dtype=torch.float32, device=zh.device)[None, :].expand(B, Hm)
  # ---- multi-step rollout loss
  if z_true is not None:
    m = step & nm
    mse = ((zh.float() - z_true.float()) ** 2).mean(-1)                      # [B, Hm]
    l_roll = (mse * w)[m].sum() / w[m].sum().clamp_min(1e-12)
    cosd = 1 - F.cosine_similarity(zh.float(), z_true.float(), dim=-1)
    l_cos = (cosd * w)[m].sum() / w[m].sum().clamp_min(1e-12)
    for h in range(Hm):
      mh = m[:, h]
      if bool(mh.any()): logs[f"mse_h{h + 1}"] = f(mse[:, h][mh].mean()); logs[f"cos_h{h + 1}"] = f(1 - cosd[:, h][mh].mean())
  else: l_roll = l_cos = zero
  # ---- SIGReg over (z_0 [dedup per kernel], z_1..L, z_hat_1..L)
  parts = [model._z0_sig(z0, batch)]
  if zt is not None: parts.append(zt)
  if hp.sig_include_pred: parts.append(zh[step])
  Zsig = torch.cat([p.float() for p in parts], 0)
  l_sig = model.sigreg(Zsig)
  # ---- inverse dynamics on encoded and on rolled-out consecutive pairs
  flat_a = {k: v.reshape(-1) for k, v in a.items()}
  l_inv_true = zero; l_inv_roll = zero
  if z_true is not None:
    prev = torch.cat([z0[:, None, :].to(z_true.dtype), z_true[:, :-1]], 1)
    prev_ok = torch.cat([torch.ones(B, 1, dtype=torch.bool, device=nm.device), nm[:, :-1]], 1)
    sel = (step & nm & prev_ok).reshape(-1)
    if bool(sel.any()):
      l_inv_true, il = invdyn_loss(model.invdyn(prev.reshape(B * Hm, D)[sel], z_true.reshape(B * Hm, D)[sel]),
                                   {k: v[sel] for k, v in flat_a.items()}, cfg.invdyn_label_smoothing)
      logs.update(il)
  prev_hat = torch.cat([z0[:, None, :].to(zh.dtype), zh[:, :-1]], 1)
  sel2 = step.reshape(-1)
  l_inv_roll, il2 = invdyn_loss(model.invdyn(prev_hat.reshape(B * Hm, D)[sel2], zh.reshape(B * Hm, D)[sel2]),
                                {k: v[sel2] for k, v in flat_a.items()}, cfg.invdyn_label_smoothing)
  logs["invdyn_roll_op_acc"] = il2["invdyn_op_acc"]
  l_inv = l_inv_true + hp.inv_rollout_weight * l_inv_roll
  # ---- critic directly on rolled-out z_hat_h (+ enc_critic_weight on encoded z_h)
  yf, vf, ymf = batch["y"].reshape(-1), batch["valid"].reshape(-1), batch["y_mask"].reshape(-1)
  kid = batch["kernel_ids"].to(zh.device)[:, None].expand(B, Hm).reshape(-1)
  z0_rep = z0[:, None, :].expand(B, Hm, D).reshape(B * Hm, D)
  cp = batch["term_pos"] if hp.critic_steps == "terminal" else step.reshape(-1).nonzero().squeeze(-1)
  cp = cp.to(zh.device)
  yp, vl = model.critic(zh.reshape(B * Hm, D)[cp], z0_rep[cp])
  l_crit, l_y, l_v = critic_loss(yp, vl, yf[cp], vf[cp], ymf[cp], cfg.huber_delta, cfg.valid_neg_weight)
  l_rank = pairwise_rank_loss(yp, yf[cp], ymf[cp], kid[cp], cfg.huber_delta) if cfg.lambda_rank > 0 else zero
  l_crit_enc = l_rank_enc = zero
  if z_true is not None and hp.enc_critic_weight > 0:
    co = cp[nm.reshape(-1)[cp]]
    if co.numel():
      ype, vle = model.critic(z_true.reshape(B * Hm, D)[co], z0_rep[co])
      l_crit_enc, _, _ = critic_loss(ype, vle, yf[co], vf[co], ymf[co], cfg.huber_delta, cfg.valid_neg_weight)
      if cfg.lambda_rank > 0: l_rank_enc = pairwise_rank_loss(ype, yf[co], ymf[co], kid[co], cfg.huber_delta)
  ew = hp.enc_critic_weight
  loss = (cfg.lambda_pred * l_roll + hp.lambda_cos * l_cos + cfg.lambda_sig * l_sig + cfg.lambda_inv * l_inv
          + cfg.lambda_val * (l_crit + ew * l_crit_enc) + cfg.lambda_rank * (l_rank + ew * l_rank_enc))
  logs.update(loss=f(loss), l_rollout=f(l_roll), l_cos=f(l_cos), l_sig=f(l_sig), l_inv=f(l_inv), l_inv_true=f(l_inv_true),
              l_inv_roll=f(l_inv_roll), l_crit=f(l_crit), l_y=f(l_y), l_valid=f(l_v), l_rank=f(l_rank), l_crit_enc=f(l_crit_enc),
              l_rank_enc=f(l_rank_enc))
  logs["_z"] = Zsig.detach()
  return loss, logs

# ================================================================================================================ init / ckpt
def build_cfg(args, init_cfg: dict | None) -> dict:
  base = T.load_config(args.base_config)
  params = dict(base["model"].get("params", {}))
  params.update(json.loads(args.model_overrides) if args.model_overrides else {})
  if init_cfg:                                                     # architecture must equal the init checkpoint's
    for k in ARCH_KEYS:
      if k in init_cfg: params[k] = init_cfg[k]
  params = asdict(JepaConfig.from_dict(params))
  hp = MultiStepHParams(horizon_weights=parse_horizon_weights(args.horizon_weights, args.max_h), lambda_cos=args.lambda_cos,
                        enc_critic_weight=args.enc_critic_weight, inv_rollout_weight=args.inv_rollout_weight,
                        critic_steps=args.critic_steps, sig_include_pred=not args.no_sig_pred, scheduled_sampling_p=args.scheduled_sampling_p)
  return {"model": {"kind": "jepa", "name": args.name, "arch": MODEL_ARCH, "eval_mode": "latent", "params": params},
          "data": {"backend_mode": args.backend_mode, "gpu_id": args.gpu_id, "lance": str(args.lance), "splits": str(args.splits)},
          "train": {"seed": args.seed, "epochs": args.epochs, "batch_size": args.batch_size, "kernel_group_size": args.kernel_group_size,
                    "lr": args.lr, "weight_decay": args.weight_decay, "warmup_frac": args.warmup_frac, "grad_clip": args.grad_clip,
                    "max_h": args.max_h, "root_only": True, "chain_mode": args.chain_mode,
                    "select_metric": "val_latent_rollout_regret_h1_4", "monitor_ood": False, "init": args.init_kind},
          "multistep": asdict(hp)}

def load_init(args) -> tuple[dict | None, dict | None, str]:
  """-> (init checkpoint dict, its JepaConfig dict, kind in {ssl, from, scratch})."""
  if args.init_ssl and args.init_from: raise SystemExit("--init-ssl and --init-from are mutually exclusive")
  if args.init_ssl:
    ck = torch.load(args.init_ssl, map_location="cpu", weights_only=False)
    return ck, ck.get("jepa_cfg") or ck["cfg"]["model"]["params"], "ssl"
  if args.init_from:
    ck = torch.load(args.init_from, map_location="cpu", weights_only=False)
    if "cfg" not in ck or ck["cfg"]["model"]["kind"] != "jepa": raise SystemExit("--init-from needs a kind=jepa checkpoint")
    return ck, ck["cfg"]["model"]["params"], "from"
  return None, None, "scratch"

def apply_init(model: JepaWorldModel, ck: dict | None, kind: str) -> dict:
  if ck is None: return {"init": "scratch"}
  sd = ck["model"]
  if kind == "ssl": sd = {k: v for k, v in sd.items() if k.startswith(SSL_INIT_PREFIXES)}
  missing, unexpected = model.load_state_dict(sd, strict=False)
  return {"init": kind, "loaded_keys": len(sd), "missing": list(missing), "unexpected": list(unexpected), "init_epoch": ck.get("epoch")}

def save_checkpoint(path: Path, model, cfg: dict, scaler: FeatureScaler, epoch: int, extra: dict | None = None):
  sd = model.state_dict()
  ck = {"model": sd, "cfg": cfg, "scaler": scaler.state_dict(), "epoch": epoch,
        "model_state": sd, "config": cfg, "kind": "jepa", "arch": MODEL_ARCH, **(extra or {})}
  tmp = Path(str(path) + ".tmp"); torch.save(ck, tmp); os.replace(tmp, path)

# ================================================================================================================ eval
def horizon_regret(rows: list[dict], horizons=(1, 2, 3, 4)) -> dict:
  ent = rollout_entries(rows, horizons)
  per = {}
  for h in horizons:
    v = [e["regret"] for e in ent if e["horizon"] == h]
    per[f"H{h}"] = float(np.mean(v)) if v else None
  ok = [v for v in per.values() if v is not None]
  return {**per, "mean_H1_4": float(np.mean(ok)) if ok else None, "n_kernels": len({e["kernel_hash"] for e in ent})}

@torch.no_grad()
def val_epoch(model, ds_val: TrajectoryChainDataset, scaler, device, hp: MultiStepHParams, bs: int, kgs: int) -> dict:
  """VAL ONLY: multistep loss components + per-horizon latent drift, effective rank, and open-loop latent_rollout regret H1..4."""
  model.eval()
  out: dict = {}
  if not ds_val.chains: return {"select": float("inf")}
  acc: dict[str, list] = {}; Z = []
  for b in make_chain_loader(ds_val, scaler, bs, True, seed=0, kernel_group_size=kgs):
    b = batch_to(b, device)
    with T._autocast(device): _, logs = multistep_losses(model, b, hp, 0.0)
    Z.append(logs.pop("_z").float().cpu())
    for k, v in logs.items():
      if isinstance(v, float) and math.isfinite(v): acc.setdefault(k, []).append(v)
  out.update({f"val_{k}": float(np.mean(v)) for k, v in acc.items()})
  out["val_effective_rank"] = effective_rank(torch.cat(Z)[:4096])
  rows, _, _ = EM.predict_latent_root(model, ds_val.store, scaler, device, bs)
  hr = horizon_regret(rows)
  m = T.row_metrics(rows)
  out.update({f"val_lr_regret_{k}": v for k, v in hr.items()}, val_lr_spearman=m["spearman"], val_lr_valid_auroc=m["valid_auroc"])
  out["select"] = hr["mean_H1_4"] if hr["mean_H1_4"] is not None else float("inf")
  return out

def mode_metrics(eval_dir: Path) -> dict:
  """Per eval_modes variant x split: H1..4 regret, Spearman, valid AUROC, MAE (+ per family) from the eval_preds files."""
  names = {"latent_rollout": "jepa_latent_root", "encoder_score": "jepa_encoder", "hybrid": "jepa_hybrid", "latent_1step": "jepa_latent_1step"}
  res = {}
  for mode, n in names.items():
    p = eval_dir / f"eval_preds_{n}.json"
    if not p.exists(): continue
    d = json.loads(p.read_text())
    res[mode] = {"file": str(p), "diagnostics": {k: d["diagnostics"].get(k) for k in ("effective_rank", "invdyn_op_acc", "invdyn_axis_acc", "valid_auroc", "val_loss")}}
    for s in ("val", "test_ood"):
      rows = d["splits"][s]["rows"]
      res[mode][s] = {"regret": horizon_regret(rows), **T.row_metrics(rows), "n_rows": len(rows),
                      "per_family": {fam: {"regret": horizon_regret([r for r in rows if r["model_family"] == fam]),
                                           "spearman": T.row_metrics([r for r in rows if r["model_family"] == fam])["spearman"]}
                                     for fam in sorted({r["model_family"] for r in rows})}}
  return res

# ================================================================================================================ train
def train(args) -> dict:
  out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
  torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "2")))
  init_ck, init_cfg, args.init_kind = load_init(args)
  cfg = build_cfg(args, init_cfg)
  hp = MultiStepHParams.from_dict(cfg["multistep"])
  logf = open(out / f"metrics_{args.name}.jsonl", "a")
  def log(rec):
    s = json.dumps(rec, default=lambda x: None); logf.write(s + "\n"); logf.flush(); print(s, flush=True)
  stores, sp, dstats = load_gpu_split_stores(args.lance, args.splits, args.gpu_id or None, args.backend_mode or None, args.limit)
  # leakage guards: every split store holds ONLY its own splits.json kernels; train never sees val/test_ood kernels
  for s in SPLITS_ALL:
    ks = {r["kernel_hash"] for r in stores[s].rows}
    if not ks <= sp["_sets"].get(s, set()): raise AssertionError(f"leakage: store {s} holds foreign kernels")
  if args.init_kind in ("ssl", "from") and not args.refit_scaler: scaler = FeatureScaler.from_state(init_ck["scaler"])
  else: scaler = FeatureScaler.fit(stores["train"].train_gsums(), "train")
  if scaler.fit_split != "train": raise AssertionError(f"scaler fit_split={scaler.fit_split!r} (must be train)")
  ds_tr = TrajectoryChainDataset(stores["train"], args.max_h, args.chain_mode, sp["_sets"]["train"])
  ds_va = TrajectoryChainDataset(stores["val"], args.max_h, "root", sp["_sets"]["val"])
  overlap = ds_tr.kernel_hashes() & (sp["_sets"].get("val", set()) | sp["_sets"].get("test_ood", set()))
  if overlap: raise AssertionError(f"leakage: {len(overlap)} train chain kernels in val/test_ood")
  device = T.pick_device(args.device)
  torch.manual_seed(args.seed); np.random.seed(args.seed)
  model = JepaWorldModel(JepaConfig.from_dict(cfg["model"]["params"]))
  init_info = apply_init(model, init_ck, args.init_kind)
  model.to(device)
  log({"event": "start", "arch": MODEL_ARCH, "name": args.name, "device": str(device), **dstats, "init": init_info,
       "chains": {"train": len(ds_tr), "val": len(ds_va)}, "H_hist": {"train": ds_tr.horizon_hist(), "val": ds_va.horizon_hist()},
       "scaler_fit_split": scaler.fit_split, "multistep": asdict(hp), "params": cfg["model"]["params"],
       "param_counts": model.param_counts(), "splits_version": sp.get("version")})
  guard = None
  if device.type == "cuda" and args.gpu_guard:
    from scripts.gpu_guard import GpuGuard
    guard = GpuGuard(timeout_s=60); guard.__enter__()
  try:
    loader = make_chain_loader(ds_tr, scaler, args.batch_size, True, seed=args.seed, kernel_group_size=args.kernel_group_size)
    decay, no_decay = [], []
    for n, p in model.named_parameters():
      (no_decay if p.ndim < 2 or "emb" in n or "norm" in n or ".ln" in n else decay).append(p)
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": args.weight_decay}, {"params": no_decay, "weight_decay": 0.0}],
                            lr=args.lr, betas=(0.9, 0.95))
    spe = min(len(loader), args.max_steps_per_epoch) if args.max_steps_per_epoch else len(loader)
    total = max(1, args.epochs * spe); warm = int(args.warmup_frac * total)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: T.lr_lambda(s, total, warm))
    gen = torch.Generator(); gen.manual_seed(args.seed + 1)
    ck = out / f"best_{args.name}.pt"
    best, best_loss, best_ep, step = float("inf"), float("inf"), -1, 0
    for ep in range(args.epochs):
      model.train(); t0 = time.time(); tl = []; p_ss = ss_prob(hp, ep, args.epochs)
      for i, b in enumerate(loader):
        if args.max_steps_per_epoch and i >= args.max_steps_per_epoch: break
        b = batch_to(b, device)
        with T._autocast(device): loss, logs = multistep_losses(model, b, hp, p_ss, gen)
        opt.zero_grad(set_to_none=True); loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        if torch.isfinite(gn): opt.step()
        sched.step(); step += 1; tl.append(float(loss.detach()))
      va = val_epoch(model, ds_va, scaler, device, hp, args.batch_size, args.kernel_group_size)
      sel, vloss = va.pop("select"), va.get("val_loss", float("inf"))
      rec = {"epoch": ep, "step": step, "lr": sched.get_last_lr()[0], "ss_p": p_ss, "train_loss": float(np.mean(tl)) if tl else None,
             **va, "select_metric": "val_latent_rollout_regret_mean_H1_4", "select_value": sel, "epoch_s": round(time.time() - t0, 2)}
      improved = sel < best - 1e-9 or (abs(sel - best) <= 1e-9 and vloss < best_loss)
      rec["best"] = bool(improved); log(rec)
      if improved:
        best, best_loss, best_ep = sel, vloss, ep
        save_checkpoint(ck, model, cfg, scaler, ep, {"select": {"metric": rec["select_metric"], "value": sel}, "multistep": asdict(hp)})
    res = {"arch": MODEL_ARCH, "name": args.name, "checkpoint": str(ck), "best_epoch": best_ep, "best_val_select": best,
           "init": init_info, "data": dstats, "multistep": asdict(hp), "cfg": cfg}
    if not args.no_final_eval and ck.exists():
      res.update(final_eval(ck, stores, out, device, args.batch_size, log))
  finally:
    if guard is not None:
      try: guard.__exit__(None, None, None)
      except Exception as e: log({"event": "gpu_guard_exit_warning", "error": str(e)})
    logf.close()
  (out / "summary.json").write_text(json.dumps(EM._clean(res), indent=1, default=str))
  return res

def final_eval(ck_path: Path, stores: dict, out: Path, device, bs: int, log=print) -> dict:
  """Reload the best checkpoint through the SAME loader eval_modes / jepa_search use, then eval_modes.run_eval on val + test_ood."""
  model, scaler, cfg, ck = EM.load_checkpoint(ck_path, device)
  ev = out / "eval"
  t0 = time.time()
  run = EM.run_eval(model, scaler, cfg, ck, {s: stores[s] for s in EM.SPLITS}, ev, device, bs, str(ck_path), log)
  mm = mode_metrics(ev)
  primary = ev / "eval_preds_jepa_latent_root.json"
  if primary.exists(): (out / "eval_preds.json").write_text(primary.read_text())
  # per-horizon latent drift of the final model (val + test_ood; diagnostic only)
  hp = MultiStepHParams.from_dict(cfg.get("multistep"))
  drift = {}
  for s in EM.SPLITS:
    if not stores[s].rows: continue
    v = val_epoch(model, TrajectoryChainDataset(stores[s], int(cfg["train"]["max_h"]), "root"), scaler, device, hp, bs,
                  int(cfg["train"].get("kernel_group_size", 1)))
    drift[s] = {k[4:]: v[k] for k in v if k.startswith("val_mse_h") or k.startswith("val_cos_h")}
  head = {m: {s: {"regret_H1_4": mm[m][s]["regret"]["mean_H1_4"], "spearman": mm[m][s]["spearman"],
                  "valid_auroc": mm[m][s]["valid_auroc"]} for s in EM.SPLITS} for m in mm}
  log({"event": "final_eval", "s": round(time.time() - t0, 1), "headline": head})
  return {"eval_dir": str(ev), "eval_preds": str(out / "eval_preds.json"), "modes": mm, "headline": head, "latent_drift": drift,
          "counterfactual": run.get("counterfactual"), "eval_files": run.get("files")}

def build_argparser() -> argparse.ArgumentParser:
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument("--lance", required=True); ap.add_argument("--splits", required=True); ap.add_argument("--out-dir", required=True)
  ap.add_argument("--name", default="jepa_v2_multistep")
  ap.add_argument("--gpu-id", default=GPU_5060TI, help="rows of this gpu_id only ('' = all GPUs)")
  ap.add_argument("--backend-mode", default="cuda_nvrtc")
  ap.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
  ap.add_argument("--limit", type=int, default=None, help="debug: first N matching Lance rows")
  ap.add_argument("--base-config", default=str(BASE_CONFIG), help="JepaConfig loss weights (AB2 recipe)")
  ap.add_argument("--model-overrides", default=None, help="JSON JepaConfig overrides (arch keys are forced to the init checkpoint's)")
  g = ap.add_mutually_exclusive_group()
  g.add_argument("--init-ssl", default=None, help="ssl_pretrain.py ssl_backbone.pt: loads encoder/predictor/action_enc/invdyn")
  g.add_argument("--init-from", default=None, help="full kind=jepa checkpoint (e.g. best_jepa_ab2.pt): loads every module")
  ap.add_argument("--refit-scaler", action="store_true", help="fit the graph-summary scaler on train even when initializing")
  ap.add_argument("--seed", type=int, default=42); ap.add_argument("--epochs", type=int, default=40)
  ap.add_argument("--batch-size", type=int, default=64); ap.add_argument("--kernel-group-size", type=int, default=4)
  ap.add_argument("--lr", type=float, default=3e-4); ap.add_argument("--weight-decay", type=float, default=0.05)
  ap.add_argument("--warmup-frac", type=float, default=0.05); ap.add_argument("--grad-clip", type=float, default=1.0)
  ap.add_argument("--max-h", type=int, default=MAX_H); ap.add_argument("--chain-mode", choices=["root", "all"], default="root")
  ap.add_argument("--max-steps-per-epoch", type=int, default=0)
  ap.add_argument("--horizon-weights", default="uniform", help="uniform | upweight | late | comma list w_1..w_4")
  ap.add_argument("--lambda-cos", type=float, default=0.0)
  ap.add_argument("--enc-critic-weight", type=float, default=0.3)
  ap.add_argument("--inv-rollout-weight", type=float, default=0.5)
  ap.add_argument("--critic-steps", choices=["terminal", "all"], default="terminal")
  ap.add_argument("--no-sig-pred", action="store_true", help="exclude z_hat_1..L from SIGReg")
  ap.add_argument("--scheduled-sampling-p", type=float, default=0.0, help="initial teacher-forcing p (e.g. 0.2), -> 0 over 25%% epochs")
  ap.add_argument("--no-final-eval", action="store_true")
  ap.add_argument("--gpu-guard", action=argparse.BooleanOptionalAction, default=True, help="hold gpu_guard lock when --device cuda")
  return ap

def main(argv=None) -> dict:
  args = build_argparser().parse_args(argv)
  args.lance, args.splits = str(Path(args.lance).resolve()), str(Path(args.splits).resolve())
  return train(args)

if __name__ == "__main__":
  main()
