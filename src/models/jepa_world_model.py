"""JEPA world model over tinygrad schedules (Worker 4A, Phase 2).

  z_t = E_theta(G_t)                         GraphEncoder (graph_encoder.py)
  z_hat_{t+1} = P_phi(z_t, a_t)              LatentPredictor (gated residual MLP), multi-step `rollout`
  a_t ~ InvDyn(z_t, z_{t+1})                 op_enum CE / axis_idx CE / split_target_axis_type CE / split_top BCE / log_arg SmoothL1
  (log_speedup, valid_logit) = Critic(z, z_0)
Loss = L_pred(MSE rollout vs E(G_{h+1}), H=1..4) + lam_sig * SIGReg(lejepa EppsPulley + SlicingUnivariateTest)
       + lam_inv * L_invdyn + lam_val * L_critic.   No EMA target, no stop-gradient (SIGReg prevents collapse, LeJEPA-style).
"""
from __future__ import annotations

from dataclasses import dataclass, asdict, field

import torch
import torch.nn as nn
import torch.nn.functional as F

from .dataset import N_OPS, MAX_AXIS, N_ACT_AXIS_TYPE, GraphBatch
from .graph_encoder import GraphEncoder, count_params

# ---------------------------------------------------------------------------------------------------------------- diagnostics
@torch.no_grad()
def effective_rank(Z: torch.Tensor, eps: float = 1e-12) -> float:
  """RankMe-style effective rank: exp(entropy(s / sum s)) of the singular values of Z [N, D]."""
  Z = Z.detach().float()
  if Z.ndim != 2 or Z.shape[0] < 2: return 0.0
  s = torch.linalg.svdvals(Z)
  p = s / s.sum().clamp_min(eps)
  ent = -(p * (p + eps).log()).sum()
  return float(ent.exp())

def make_sigreg(num_slices: int = 1024, n_points: int = 17):
  from lejepa.univariate import EppsPulley
  from lejepa.multivariate import SlicingUnivariateTest
  return SlicingUnivariateTest(univariate_test=EppsPulley(n_points=n_points), num_slices=num_slices)

# ---------------------------------------------------------------------------------------------------------------- modules
class ActionEncoder(nn.Module):
  """Typed 4-op OptOps action {TC=1, SPLIT=2, PADTO=3, SWAP=4} (0 = padding) -> R^d_a."""
  def __init__(self, d_a: int = 128):
    super().__init__()
    self.op = nn.Embedding(N_OPS + 1, d_a)
    self.axis = nn.Embedding(MAX_AXIS + 1, d_a)          # index 0 = N/A (-1), axis k -> k+1
    self.axis_type = nn.Embedding(N_ACT_AXIS_TYPE, d_a)
    self.split_tgt = nn.Embedding(N_ACT_AXIS_TYPE, d_a)
    self.cont = nn.Linear(3, d_a)
    self.mlp = nn.Sequential(nn.LayerNorm(d_a), nn.Linear(d_a, 2 * d_a), nn.GELU(), nn.Linear(2 * d_a, d_a))
  def forward(self, a: dict) -> torch.Tensor:
    cont = torch.stack([a["is_reduce"], a["split_top"], a["log_arg"] / 4.0], -1)
    x = (self.op(a["op"]) + self.axis(a["axis"] + 1) + self.axis_type(a["axis_type"]) + self.split_tgt(a["split_tgt"])
         + self.cont(cont.to(self.cont.weight.dtype)))
    return x + self.mlp(x)

class GatedResBlock(nn.Module):
  def __init__(self, d: int, d_a: int, hidden: int):
    super().__init__()
    self.ln = nn.LayerNorm(d)
    self.fc1 = nn.Linear(d + d_a, hidden); self.fc2 = nn.Linear(hidden, 2 * d)
  def forward(self, h, a):
    u, g = self.fc2(F.gelu(self.fc1(torch.cat([self.ln(h), a], -1)))).chunk(2, -1)
    return h + torch.sigmoid(g) * u

class LatentPredictor(nn.Module):
  """P_phi(z_t, a_t) -> z_hat_{t+1}: 2 gated residual blocks conditioned on the action embedding."""
  def __init__(self, z_dim: int = 256, d_a: int = 128, hidden: int = 1024, blocks: int = 2):
    super().__init__()
    self.blocks = nn.ModuleList([GatedResBlock(z_dim, d_a, hidden) for _ in range(blocks)])
    self.out_ln = nn.LayerNorm(z_dim)
    self.out = nn.Linear(z_dim, z_dim)
  def forward(self, z: torch.Tensor, a_emb: torch.Tensor) -> torch.Tensor:
    h = z
    for b in self.blocks: h = b(h, a_emb)
    return z + self.out(self.out_ln(h))
  def rollout(self, z0: torch.Tensor, a_embs: list[torch.Tensor] | torch.Tensor) -> list[torch.Tensor]:
    """z0 [B, D], a_embs [B, H, d_a] or list of [B, d_a] -> [z_hat_1, ..., z_hat_H]."""
    if isinstance(a_embs, torch.Tensor): a_embs = list(a_embs.unbind(1))
    zs, z = [], z0
    for a in a_embs: z = self(z, a); zs.append(z)
    return zs

class InvDynHead(nn.Module):
  def __init__(self, z_dim: int = 256, hidden: int = 512):
    super().__init__()
    self.trunk = nn.Sequential(nn.Linear(3 * z_dim, hidden), nn.GELU(), nn.LayerNorm(hidden), nn.Linear(hidden, hidden), nn.GELU())
    self.op = nn.Linear(hidden, N_OPS); self.axis = nn.Linear(hidden, MAX_AXIS)
    self.split_tgt = nn.Linear(hidden, N_ACT_AXIS_TYPE); self.split_top = nn.Linear(hidden, 1); self.log_arg = nn.Linear(hidden, 1)
  def forward(self, z_t, z_t1) -> dict:
    h = self.trunk(torch.cat([z_t, z_t1, z_t1 - z_t], -1))
    return {"op": self.op(h), "axis": self.axis(h), "split_tgt": self.split_tgt(h), "split_top": self.split_top(h).squeeze(-1),
            "log_arg": self.log_arg(h).squeeze(-1)}

def invdyn_loss(pred: dict, a: dict, label_smoothing: float = 0.0) -> tuple[torch.Tensor, dict]:
  """a: flat action fields [M]. op target = op_enum - 1; SPLIT-only heads masked to SPLIT rows; axis -1 ignored.
  `label_smoothing` is applied to the 3 categorical heads (op, axis, split_tgt); 0.0 reproduces Round 0 exactly."""
  ls = float(label_smoothing)
  op_t = a["op"] - 1
  l_op = F.cross_entropy(pred["op"].float(), op_t, label_smoothing=ls)
  ax_ok = a["axis"] >= 0
  l_ax = F.cross_entropy(pred["axis"].float()[ax_ok], a["axis"][ax_ok], label_smoothing=ls) if ax_ok.any() else pred["axis"].sum() * 0
  sp = a["op"] == 2
  if sp.any():
    l_st = F.cross_entropy(pred["split_tgt"].float()[sp], a["split_tgt"][sp], label_smoothing=ls)
    l_top = F.binary_cross_entropy_with_logits(pred["split_top"].float()[sp], a["split_top"][sp])
  else: l_st = l_top = pred["split_tgt"].sum() * 0
  l_arg = F.smooth_l1_loss(pred["log_arg"].float(), a["log_arg"])
  with torch.no_grad():
    acc_op = (pred["op"].argmax(-1) == op_t).float().mean()
    acc_ax = (pred["axis"][ax_ok].argmax(-1) == a["axis"][ax_ok]).float().mean() if ax_ok.any() else torch.tensor(float("nan"))
  return l_op + l_ax + 0.5 * l_st + 0.5 * l_top + 0.5 * l_arg, {"invdyn_op_acc": float(acc_op), "invdyn_axis_acc": float(acc_ax)}

class CriticHead(nn.Module):
  """(z, z_0 context) -> (log_speedup, valid_logit). z may be predicted (z_hat_{t+1}) or encoded (E(G_{t+1}))."""
  def __init__(self, z_dim: int = 256, hidden: int = 512):
    super().__init__()
    self.net = nn.Sequential(nn.Linear(3 * z_dim, hidden), nn.GELU(), nn.LayerNorm(hidden), nn.Linear(hidden, hidden // 2), nn.GELU(),
                             nn.Linear(hidden // 2, 2))
  def forward(self, z, z0=None):
    if z0 is None: z0 = torch.zeros_like(z)
    o = self.net(torch.cat([z, z0, z - z0], -1)).float()
    return o[..., 0], o[..., 1]

def critic_loss(y_pred, v_logit, y, valid, y_mask, delta: float = 1.0, valid_neg_weight: float = 1.0):
  """Huber on log_speedup (valid rows) + BCE on valid. valid_neg_weight != 1 up-weights the invalid (valid=0) rows per element:
  l_v = mean(BCE_i * w_i), w_i = 1 (valid) | valid_neg_weight (invalid). valid_neg_weight == 1.0 takes the original code path
  (bit-identical to Round 0 / Ablation 1)."""
  l_y = F.huber_loss(y_pred[y_mask], y[y_mask], delta=delta) if y_mask.any() else y_pred.sum() * 0
  if float(valid_neg_weight) == 1.0:
    l_v = F.binary_cross_entropy_with_logits(v_logit, valid)
  else:
    w = torch.where(valid > 0.5, torch.ones_like(valid), torch.full_like(valid, float(valid_neg_weight)))
    l_v = (F.binary_cross_entropy_with_logits(v_logit, valid, reduction="none") * w).mean()
  return l_y + l_v, l_y, l_v

def pairwise_rank_loss(y_pred, y, y_mask, kernel_ids, delta: float = 1.0):
  """Within-kernel pairwise delta loss: Huber((yp_i - yp_j), (y_i - y_j)) over all pairs i < j with kernel_ids[i] == kernel_ids[j]
  and both y_mask. Differences of log_speedup = log(exec_j / exec_i) are independent of the kernel's heuristic_us baseline, so
  the per-kernel constant critic bias cancels exactly. No same-kernel pair -> y_pred.sum() * 0 (graph-connected zero)."""
  n = y_pred.shape[0]
  if n < 2 or kernel_ids is None: return y_pred.sum() * 0
  kid = kernel_ids.to(y_pred.device); m = y_mask.to(y_pred.device).bool()
  i, j = torch.triu_indices(n, n, offset=1, device=y_pred.device)
  ok = (kid[i] == kid[j]) & m[i] & m[j]
  if not bool(ok.any()): return y_pred.sum() * 0
  i, j = i[ok], j[ok]
  return F.huber_loss((y_pred[i] - y_pred[j]).float(), (y[i] - y[j]).float(), delta=delta)

# ---------------------------------------------------------------------------------------------------------------- full model
@dataclass
class JepaConfig:
  d_model: int = 256; z_dim: int = 256; layers: int = 4; heads: int = 8; ffn_mult: int = 3; dropout: float = 0.0
  d_action: int = 128; pred_hidden: int = 1024; pred_blocks: int = 2; head_hidden: int = 512
  lambda_sig: float = 0.05; lambda_inv: float = 0.5; lambda_val: float = 1.0; lambda_pred: float = 1.0
  lambda_critic_true: float = 0.5        # critic on encoded z_{t+1} (aux), primary critic is on predicted z_hat_{t+1}
  sig_num_slices: int = 1024; sig_n_points: int = 17; huber_delta: float = 1.0
  # Ablation Round 1 (defaults reproduce Round 0 exactly; old checkpoints' cfg dicts simply lack these keys)
  terminal_critic_only: bool = False     # critic losses only on batch["term_pos"] (use with root_only=True chains: 1:1 row weight)
  lambda_step_delta: float = 0.0         # Huber on (y_h - y_{h-1}) trajectory deltas (cancels per-kernel heuristic_us bias)
  invdyn_label_smoothing: float = 0.0
  # Ablation Round 2 (defaults reproduce Round 0 / Ablation 1 bit-identically)
  valid_neg_weight: float = 1.0          # BCE weight of invalid (valid=0) rows in every critic validity loss
  lambda_rank: float = 0.0               # within-kernel pairwise delta loss on terminal critic predictions (needs kernel grouping)
  @classmethod
  def from_dict(cls, d: dict) -> "JepaConfig":
    return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})

class JepaWorldModel(nn.Module):
  def __init__(self, cfg: JepaConfig | None = None):
    super().__init__()
    self.cfg = cfg = cfg or JepaConfig()
    self.encoder = GraphEncoder(cfg.d_model, cfg.z_dim, cfg.layers, cfg.heads, cfg.ffn_mult, cfg.dropout)
    self.action_enc = ActionEncoder(cfg.d_action)
    self.predictor = LatentPredictor(cfg.z_dim, cfg.d_action, cfg.pred_hidden, cfg.pred_blocks)
    self.invdyn = InvDynHead(cfg.z_dim, cfg.head_hidden)
    self.critic = CriticHead(cfg.z_dim, cfg.head_hidden)
    self.sigreg = make_sigreg(cfg.sig_num_slices, cfg.sig_n_points)

  def encode(self, g: GraphBatch) -> torch.Tensor: return self.encoder(g)

  @staticmethod
  def _z0_sig(z0: torch.Tensor, batch: dict) -> torch.Tensor:
    """z_0 rows fed to SIGReg. Kernel-grouped batches (kernel_group_size > 1) carry ~group_size identical-kernel chains whose z_0
    would be duplicated -> keep one z_0 per kernel (root_g0_first_idx). Ungrouped loaders (default) are untouched (bit-identical)."""
    rf = batch.get("root_g0_first_idx")
    if int(batch.get("kernel_group_size", 1) or 1) > 1 and rf is not None and 0 < rf.numel() < z0.shape[0]:
      return z0[rf.to(z0.device)]
    return z0

  def forward_losses(self, batch: dict) -> tuple[torch.Tensor, dict]:
    cfg = self.cfg
    a = batch["actions"]; B, Hm = a["op"].shape
    z0 = self.encoder(batch["g0"])
    a_emb = self.action_enc(a)                                               # [B, H, d_a]
    zh = torch.stack(self.predictor.rollout(z0, a_emb), 1)                   # [B, H, D]
    step = batch["step_mask"]; nm = batch["next_mask"].view(-1); pos = batch["next_pos"]
    zh_flat = zh.reshape(B * Hm, -1)
    z0_rep = z0[:, None, :].expand(B, Hm, -1).reshape(B * Hm, -1)
    logs: dict = {}
    # dynamics loss on observed G_{h+1}
    zs_true = None
    if batch["gnext"] is not None and pos.numel():
      zt = self.encoder(batch["gnext"])                                      # [M, D]
      zs_true = torch.zeros_like(zh_flat).index_copy(0, pos, zt.to(zh_flat.dtype))
      l_pred = F.mse_loss(zh_flat[pos].float(), zt.float())
      # inverse dynamics on consecutive encoded states (z_h, z_{h+1}); z_h for h=0 is z0
      prev = torch.cat([z0[:, None, :], zs_true.view(B, Hm, -1)[:, :-1]], 1).reshape(B * Hm, -1)
      prev_ok = torch.cat([torch.ones(B, 1, dtype=torch.bool, device=nm.device), batch["next_mask"][:, :-1]], 1).reshape(-1)
      sel = nm & prev_ok & step.view(-1)
      fa = {k: v.reshape(-1)[sel] for k, v in a.items()}
      l_inv, inv_logs = invdyn_loss(self.invdyn(prev[sel], zs_true[sel]), fa, cfg.invdyn_label_smoothing) if sel.any() else (zh.sum() * 0, {})
      logs.update(inv_logs)
      Zsig = torch.cat([self._z0_sig(z0, batch), zt], 0)
    else:
      l_pred = l_inv = zh.sum() * 0; Zsig = self._z0_sig(z0, batch)
    l_sig = self.sigreg(Zsig.float())
    y_flat, v_flat, ym_flat = batch["y"].view(-1), batch["valid"].view(-1), batch["y_mask"].view(-1)
    if cfg.terminal_critic_only:
      # Ablation 1: critic only on each chain's terminal step. With root_only=True chains every row is a terminal exactly once
      # -> uniform 1:1 critic weight per row (no overlapping-suffix skew towards beam-winner prefixes).
      tp = batch["term_pos"]
      sm = torch.zeros(B * Hm, dtype=torch.bool, device=step.device); sm[tp] = True
      yp, vl = self.critic(zh_flat[tp], z0_rep[tp])
      l_crit, l_y, l_v = critic_loss(yp, vl, y_flat[tp], v_flat[tp], ym_flat[tp], cfg.huber_delta, cfg.valid_neg_weight)
      if zs_true is not None and bool(nm[tp].any()):
        tp_obs = tp[nm[tp]]
        yp2, vl2 = self.critic(zs_true[tp_obs], z0_rep[tp_obs])
        l_crit2, _, _ = critic_loss(yp2, vl2, y_flat[tp_obs], v_flat[tp_obs], ym_flat[tp_obs], cfg.huber_delta, cfg.valid_neg_weight)
      else: l_crit2 = l_crit * 0
    else:
      # critic on predicted latents (all existing steps) and on encoded latents (observed steps)  [Round 0 behavior]
      sm = step.view(-1)
      yp, vl = self.critic(zh_flat[sm], z0_rep[sm])
      y, v, ym = y_flat[sm], v_flat[sm], ym_flat[sm]
      l_crit, l_y, l_v = critic_loss(yp, vl, y, v, ym, cfg.huber_delta, cfg.valid_neg_weight)
      if zs_true is not None:
        yp2, vl2 = self.critic(zs_true[pos], z0_rep[pos])
        l_crit2, _, _ = critic_loss(yp2, vl2, y_flat[pos], v_flat[pos], ym_flat[pos], cfg.huber_delta, cfg.valid_neg_weight)
      else: l_crit2 = l_crit * 0
    loss = cfg.lambda_pred * l_pred + cfg.lambda_sig * l_sig + cfg.lambda_inv * l_inv + cfg.lambda_val * (l_crit + cfg.lambda_critic_true * l_crit2)
    f = lambda t: float(t.detach())
    if cfg.lambda_rank > 0:
      # Ablation 2: within-kernel pairwise deltas on each chain's terminal prediction (predicted z_hat) + lambda_critic_true x the
      # same on the observed encoded terminal E(G_{t+1}). term_pos[b] is chain b's terminal -> kernel_ids index it directly.
      kid = batch.get("kernel_ids")
      tp = batch["term_pos"]
      if cfg.terminal_critic_only: ypt = yp
      else: ypt, _ = self.critic(zh_flat[tp], z0_rep[tp])
      l_rank = pairwise_rank_loss(ypt, y_flat[tp], ym_flat[tp], kid, cfg.huber_delta)
      if zs_true is not None and kid is not None and bool(nm[tp].any()):
        obs = nm[tp]; tp_obs = tp[obs]
        if cfg.terminal_critic_only: ypo = yp2       # same condition as above -> critic on E(G_term) already computed
        else: ypo, _ = self.critic(zs_true[tp_obs], z0_rep[tp_obs])
        l_rank = l_rank + cfg.lambda_critic_true * pairwise_rank_loss(ypo, y_flat[tp_obs], ym_flat[tp_obs], kid.to(obs.device)[obs], cfg.huber_delta)
      loss = loss + cfg.lambda_rank * l_rank
      logs["l_rank"] = f(l_rank)
    if cfg.lambda_step_delta > 0:
      # trajectory step-delta: (y_h - y_{h-1}) = log(exec_{h-1}/exec_h) cancels the per-kernel heuristic_us bias identically
      l_delta = l_crit * 0
      pp, pt = batch.get("prev_pos"), batch.get("prev_term_pos")
      if pp is not None and pp.numel():
        ok = ym_flat[pp] & ym_flat[pt]
        pp, pt = pp[ok], pt[ok]
        if pp.numel():
          dy = y_flat[pt] - y_flat[pp]
          ya, _ = self.critic(zh_flat[pt], z0_rep[pt]); yb, _ = self.critic(zh_flat[pp], z0_rep[pp])
          l_delta = F.huber_loss(ya - yb, dy, delta=cfg.huber_delta)
          if zs_true is not None:
            obs = nm[pp] & nm[pt]
            if bool(obs.any()):
              qa, qb = pt[obs], pp[obs]
              ta, _ = self.critic(zs_true[qa], z0_rep[qa]); tb, _ = self.critic(zs_true[qb], z0_rep[qb])
              l_delta = l_delta + cfg.lambda_critic_true * F.huber_loss(ta - tb, dy[obs], delta=cfg.huber_delta)
      loss = loss + cfg.lambda_step_delta * l_delta
      logs["l_delta"] = f(l_delta)
    logs.update(loss=f(loss), l_pred=f(l_pred), l_sig=f(l_sig), l_inv=f(l_inv), l_y=f(l_y), l_valid=f(l_v), l_crit_true=f(l_crit2))
    logs["_z"] = Zsig.detach()
    logs["_pred"] = {"y": yp.detach(), "v": vl.detach(), "sm": sm}
    return loss, logs

  @torch.no_grad()
  def predict_chain(self, batch: dict, mode: str = "latent") -> dict:
    """Critic predictions for every (b, h) of a chain batch -> tensors [B, H].
    mode="latent": critic on rolled-out z_hat (latent_rollout search); mode="encoder": critic on E(G_{h+1}) where observed
    (encoder_score search), falling back to z_hat where G_{h+1} is missing."""
    a = batch["actions"]; B, Hm = a["op"].shape
    z0 = self.encoder(batch["g0"])
    zh = torch.stack(self.predictor.rollout(z0, self.action_enc(a)), 1)
    if mode == "encoder" and batch.get("gnext") is not None and batch["next_pos"].numel():
      zt = self.encoder(batch["gnext"])
      zh = zh.reshape(B * Hm, -1).index_copy(0, batch["next_pos"], zt.to(zh.dtype)).view(B, Hm, -1)
    y, v = self.critic(zh, z0[:, None, :].expand_as(zh))
    return {"y": y, "valid_prob": torch.sigmoid(v), "z0": z0, "zh": zh}

  def param_counts(self) -> dict:
    return {"encoder": count_params(self.encoder), "action_enc": count_params(self.action_enc), "predictor": count_params(self.predictor),
            "invdyn": count_params(self.invdyn), "critic": count_params(self.critic), "total": count_params(self)}
