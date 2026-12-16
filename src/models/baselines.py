"""Baselines (Worker 4A, Phase 2) + shared eval_preds writer (contract with Worker 4B's benchmark_card.py).

B1 LightGBMBaseline: tabular features (dataset.extract_tabular_features) -> LGBM regressor on log_speedup (valid rows) +
   LGBM binary classifier on valid (all rows). Fit on the TRAIN split only.
B2 SupervisedGraphBaseline: the SAME GraphEncoder backbone + CriticHead trained purely supervised on G_{t+1}
   (Huber on log_speedup for valid rows + BCE on valid for all rows). No predictor, no SIGReg, no InvDyn.
B2_AB2_HeteroNLL SupervisedHeteroNLLBaseline (v2.2): the B2_AB2 backbone/critic trunk with a heteroscedastic Gaussian speed head
   (mu, log_var) + the unchanged validity logit; Gaussian NLL on valid rows replaces the Huber speed loss. pred_std = exp(0.5 log_var)
   is written into eval_preds rows (optional row keys pred_std / pred_log_var).
"""
from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from .dataset import GraphBatch
from .graph_encoder import GraphEncoder, count_params
from .jepa_world_model import CriticHead, critic_loss, pairwise_rank_loss

# ---------------------------------------------------------------------------------------------------------------- eval json
def _clean(x):
  if isinstance(x, dict): return {k: _clean(v) for k, v in x.items()}
  if isinstance(x, (list, tuple)): return [_clean(v) for v in x]
  if isinstance(x, (np.floating, np.integer)): x = x.item()
  if isinstance(x, float) and not math.isfinite(x): return None
  return x

def _spearman(a, b):
  if len(a) < 3: return None
  from scipy.stats import spearmanr
  if np.std(a) == 0 or np.std(b) == 0: return None
  r = spearmanr(a, b).statistic
  return float(r) if np.isfinite(r) else None

def rollout_entries(rows: list[dict], horizons=(1, 2, 3, 4), valid_threshold: float = 0.5) -> list[dict]:
  """Per kernel x horizon h (ALWAYS all of `horizons`; a beam that terminated early keeps its full candidate set for larger h,
  exactly what a budget-h search would have seen): candidates = rows with step < h. Model selects argmax pred_log_speedup among candidates predicted
  valid (prob >= threshold; falls back to all). final = max(0, true of selection if valid) (heuristic always available);
  true_best = max(0, best valid true); regret = true_best - final; spearman over valid candidates."""
  by_k = defaultdict(list)
  for r in rows: by_k[r["kernel_hash"]].append(r)
  out = []
  for kh, rs in by_k.items():
    for h in horizons:
      c = [r for r in rs if r["step"] < h]
      if not c: continue
      tv = [r for r in c if r["true_valid"] and r["true_log_speedup"] is not None]
      best = max([0.0] + [r["true_log_speedup"] for r in tv])
      pool = [r for r in c if (r["pred_valid_prob"] or 0) >= valid_threshold] or c
      sel = max(pool, key=lambda r: r["pred_log_speedup"])
      final = max(0.0, sel["true_log_speedup"]) if sel["true_valid"] and sel["true_log_speedup"] is not None else 0.0
      out.append({"kernel_hash": kh, "model_family": rs[0]["model_family"], "horizon": h, "true_best_log_speedup": best,
                  "pred_selected_log_speedup": final, "regret": best - final,
                  "spearman": _spearman([r["true_log_speedup"] for r in tv], [r["pred_log_speedup"] for r in tv])})
  return out

ROW_KEYS = frozenset({"transition_id", "kernel_hash", "model_family", "step", "true_log_speedup", "pred_log_speedup", "true_valid",
                      "pred_valid_prob"})
OPTIONAL_ROW_KEYS = frozenset({"pred_std", "pred_log_var"})     # v2.2 B2_AB2_HeteroNLL only (absent for every other model)

def make_row(meta: dict, true_y: float | None, pred_y: float, true_valid: bool, pred_p: float, pred_std: float | None = None,
             pred_log_var: float | None = None) -> dict:
  r = {"transition_id": meta["transition_id"], "kernel_hash": meta["kernel_hash"], "model_family": meta["model_family"],
       "step": int(meta["step"]), "true_log_speedup": (float(true_y) if true_valid and true_y is not None else None),
       "pred_log_speedup": float(pred_y), "true_valid": bool(true_valid), "pred_valid_prob": float(pred_p)}
  if pred_std is not None: r["pred_std"] = float(pred_std)
  if pred_log_var is not None: r["pred_log_var"] = float(pred_log_var)
  return r

def build_eval_preds(model: str, config: dict, diagnostics: dict, split_rows: dict[str, list[dict]]) -> dict:
  diag = {k: diagnostics.get(k) for k in ("effective_rank", "invdyn_op_acc", "invdyn_axis_acc", "valid_auroc")}
  diag.update({k: v for k, v in diagnostics.items() if k not in diag})
  return _clean({"model": model, "config": config, "diagnostics": diag,
                 "splits": {s: {"rows": rows, "rollout": rollout_entries(rows)} for s, rows in split_rows.items()}})

def write_eval_preds(path, model: str, config: dict, diagnostics: dict, split_rows: dict[str, list[dict]]) -> dict:
  d = build_eval_preds(model, config, diagnostics, split_rows)
  Path(path).parent.mkdir(parents=True, exist_ok=True)
  Path(path).write_text(json.dumps(d, allow_nan=False))
  return d

def validate_eval_preds(d: dict) -> None:
  """Schema check for the 4A<->4B eval_preds contract (raises AssertionError)."""
  assert isinstance(d["model"], str) and isinstance(d["config"], dict)
  assert set(d["diagnostics"]) >= {"effective_rank", "invdyn_op_acc", "invdyn_axis_acc", "valid_auroc"}
  for s in ("val", "test_ood"):
    sp = d["splits"][s]
    for r in sp["rows"]:
      assert ROW_KEYS <= set(r) and set(r) - ROW_KEYS <= OPTIONAL_ROW_KEYS, r.keys()
    for r in sp["rollout"]:
      assert set(r) == {"kernel_hash", "model_family", "horizon", "true_best_log_speedup", "pred_selected_log_speedup", "regret", "spearman"}
  json.dumps(d, allow_nan=False)

def auroc(y_true, score) -> float | None:
  y = np.asarray(y_true); s = np.asarray(score)
  if len(np.unique(y)) < 2: return None
  from sklearn.metrics import roc_auc_score
  return float(roc_auc_score(y, s))

# ---------------------------------------------------------------------------------------------------------------- B1 LightGBM
class LightGBMBaseline:
  DEFAULT = {"n_estimators": 600, "learning_rate": 0.03, "num_leaves": 63, "min_child_samples": 20, "subsample": 0.8,
             "subsample_freq": 1, "colsample_bytree": 0.8, "reg_lambda": 1.0, "n_jobs": 2, "verbose": -1, "random_state": 42}
  def __init__(self, params: dict | None = None):
    self.params = {**self.DEFAULT, **(params or {})}
    self.reg = self.clf = None; self.const_valid = None

  def fit(self, X, y, valid, y_mask, split: str = "train"):
    if split != "train": raise ValueError("leakage guard: LightGBMBaseline.fit only on the train split")
    import lightgbm as lgb
    self.reg = lgb.LGBMRegressor(objective="huber", alpha=1.0, **self.params).fit(X[y_mask], y[y_mask])
    if len(np.unique(valid)) < 2: self.const_valid = float(valid[0]) if len(valid) else 1.0
    else: self.clf = lgb.LGBMClassifier(objective="binary", **self.params).fit(X, valid.astype(int))
    return self

  def predict(self, X) -> tuple[np.ndarray, np.ndarray]:
    y = self.reg.predict(X)
    p = np.full(len(X), self.const_valid) if self.clf is None else self.clf.predict_proba(X)[:, 1]
    return y, p

  def save(self, d):
    d = Path(d); d.mkdir(parents=True, exist_ok=True)
    self.reg.booster_.save_model(str(d / "lgbm_reg.txt"))
    if self.clf is not None: self.clf.booster_.save_model(str(d / "lgbm_clf.txt"))
    (d / "lgbm_meta.json").write_text(json.dumps({"params": self.params, "const_valid": self.const_valid}))

  @classmethod
  def load(cls, d) -> "LightGBMBaseline":
    import lightgbm as lgb
    d = Path(d); meta = json.loads((d / "lgbm_meta.json").read_text())
    m = cls(meta["params"]); m.const_valid = meta["const_valid"]
    m.reg = _BoosterWrap(lgb.Booster(model_file=str(d / "lgbm_reg.txt")), proba=False)
    if (d / "lgbm_clf.txt").exists(): m.clf = _BoosterWrap(lgb.Booster(model_file=str(d / "lgbm_clf.txt")), proba=True)
    return m

class _BoosterWrap:
  def __init__(self, b, proba): self.b, self.proba = b, proba
  def predict(self, X): return self.b.predict(X)
  def predict_proba(self, X):
    p = self.b.predict(X); return np.stack([1 - p, p], 1)

# ---------------------------------------------------------------------------------------------------------------- B2 supervised
class SupervisedGraphBaseline(nn.Module):
  """Same GraphEncoder backbone + CriticHead; supervised on G_{t+1} only (G_t used only as the critic's context, exactly as
  the JEPA critic uses z_0). Rows without a compiled G_{t+1} fall back to z = E(g0) for the validity head.
  Ablation 2 (train.root_g0_for_h1 = true): the loader's g0 is the kernel's step-0 root G_0 (dataset.collate_chains), i.e. the
  critic sees (E(G_{t+1}), E(G_0)) exactly like live jepa_search encoder_score (z0 = E(base graph)); `_z` is unchanged."""
  def __init__(self, d_model=256, z_dim=256, layers=4, heads=8, ffn_mult=3, dropout=0.0, head_hidden=512, huber_delta=1.0,
               valid_neg_weight: float = 1.0, lambda_rank: float = 0.0):
    super().__init__()
    self.encoder = GraphEncoder(d_model, z_dim, layers, heads, ffn_mult, dropout)
    self.critic = CriticHead(z_dim, head_hidden)
    self.huber_delta = huber_delta
    # Ablation 2 (defaults reproduce Round 0 B2 bit-identically): invalid-row BCE weight + within-kernel pairwise delta loss
    self.valid_neg_weight, self.lambda_rank = float(valid_neg_weight), float(lambda_rank)

  def _z(self, batch):
    z0 = self.encoder(batch["g0"])
    B, Hm = batch["step_mask"].shape
    assert Hm == 1, "SupervisedGraphBaseline expects H=1 batches"
    z1 = z0.clone()
    if batch["gnext"] is not None and batch["next_pos"].numel():
      z1 = z1.index_copy(0, batch["next_pos"], self.encoder(batch["gnext"]).to(z1.dtype))
    return z0, z1

  def forward_losses(self, batch):
    z0, z1 = self._z(batch)
    yp, vl = self.critic(z1, z0)
    y, ym = batch["y"][:, 0], batch["y_mask"][:, 0]
    loss, l_y, l_v = critic_loss(yp, vl, y, batch["valid"][:, 0], ym, self.huber_delta, self.valid_neg_weight)
    extra = {}
    if self.lambda_rank > 0:
      l_rank = pairwise_rank_loss(yp, y, ym, batch.get("kernel_ids"), self.huber_delta)
      loss = loss + self.lambda_rank * l_rank
      extra["l_rank"] = float(l_rank.detach())
    return loss, {"loss": float(loss.detach()), "l_y": float(l_y.detach()), "l_valid": float(l_v.detach()), **extra, "_z": z1.detach(),
                  "_pred": {"y": yp.detach(), "v": vl.detach(), "sm": batch["step_mask"].view(-1)}}

  @torch.no_grad()
  def predict_chain(self, batch, mode: str = "encoder"):
    z0, z1 = self._z(batch)
    y, v = self.critic(z1, z0)
    return {"y": y[:, None], "valid_prob": torch.sigmoid(v)[:, None], "z0": z0, "zh": z1[:, None]}

  def param_counts(self) -> dict:
    return {"encoder": count_params(self.encoder), "critic": count_params(self.critic), "total": count_params(self)}

# ---------------------------------------------------------------------------------------------------- v2.2 B2_AB2_HeteroNLL
HETERO_MODEL_TYPE = "B2_AB2_HeteroNLL"
LOG_VAR_MIN, LOG_VAR_MAX = -6.0, 4.0

def hetero_gaussian_nll(mu: torch.Tensor, log_var: torch.Tensor, y: torch.Tensor, y_mask: torch.Tensor) -> torch.Tensor:
  """Heteroscedastic Gaussian NLL (constant 0.5 log 2 pi dropped): mean over y_mask rows of 0.5 * (exp(-log_var) (y - mu)^2 + log_var).
  log_var is expected to be clamped already (HeteroCriticHead). No valid row -> graph-connected zero."""
  if not bool(y_mask.any()): return (mu.sum() + log_var.sum()) * 0
  m, lv, t = mu[y_mask].float(), log_var[y_mask].float(), y[y_mask].float()
  return (0.5 * (torch.exp(-lv) * (t - m) ** 2 + lv)).mean()

def binary_entropy(p, eps: float = 1e-12):
  """H(p) = -p ln p - (1 - p) ln(1 - p) in nats (ln 2 at p = 0.5, -> 0 at p -> 0 / 1). numpy or torch input."""
  if isinstance(p, torch.Tensor):
    q = p.float().clamp(eps, 1 - eps); return -(q * q.log() + (1 - q) * (1 - q).log())
  q = np.clip(np.asarray(p, np.float64), eps, 1 - eps)
  return -(q * np.log(q) + (1 - q) * np.log1p(-q))

class HeteroCriticHead(CriticHead):
  """CriticHead with a 3-wide output layer (mu, valid_logit, log_var). forward(z, z0) keeps the CriticHead contract (mu, valid_logit)
  so every existing consumer (train.evaluate, eval_ensemble_uncertainty, jepa_search) works unchanged; forward_full also returns the
  clamped log_var in [log_var_min, log_var_max]."""
  def __init__(self, z_dim: int = 256, hidden: int = 512, log_var_min: float = LOG_VAR_MIN, log_var_max: float = LOG_VAR_MAX):
    super().__init__(z_dim, hidden)
    self.net[-1] = nn.Linear(hidden // 2, 3)
    nn.init.zeros_(self.net[-1].weight[2:]); nn.init.zeros_(self.net[-1].bias[2:])      # log_var starts at 0 (sigma = 1)
    self.log_var_min, self.log_var_max = float(log_var_min), float(log_var_max)
  def forward_full(self, z, z0=None):
    if z0 is None: z0 = torch.zeros_like(z)
    o = self.net(torch.cat([z, z0, z - z0], -1)).float()
    return o[..., 0], o[..., 1], o[..., 2].clamp(self.log_var_min, self.log_var_max)
  def forward(self, z, z0=None):
    mu, v, _ = self.forward_full(z, z0)
    return mu, v

def is_hetero(model) -> bool:
  return bool(getattr(model, "hetero_nll", False)) and hasattr(getattr(model, "critic", None), "forward_full")

class SupervisedHeteroNLLBaseline(SupervisedGraphBaseline):
  """v2.2 B2_AB2_HeteroNLL: identical GraphEncoder backbone, critic context (E(G_{t+1}), E(G_0)), invalid-row BCE weight and
  within-kernel pairwise rank loss (on mu) as B2_AB2; the speed head predicts (mu, log_var) and the Huber speed loss is replaced by
  the heteroscedastic Gaussian NLL on valid rows: loss = NLL + BCE_valid (+ lambda_rank * l_rank(mu)). l_y logs the NLL (used by
  val_critic_rank selection); the Huber of mu is logged as l_huber for comparability with B2_AB2."""
  hetero_nll = True
  model_type = HETERO_MODEL_TYPE
  def __init__(self, *args, log_var_min: float = LOG_VAR_MIN, log_var_max: float = LOG_VAR_MAX, **kw):
    super().__init__(*args, **kw)
    z_dim, hidden = self.critic.net[0].in_features // 3, self.critic.net[0].out_features
    self.critic = HeteroCriticHead(z_dim, hidden, log_var_min, log_var_max)

  def forward_losses(self, batch):
    z0, z1 = self._z(batch)
    mu, vl, lv = self.critic.forward_full(z1, z0)
    y, ym = batch["y"][:, 0], batch["y_mask"][:, 0]
    _, l_huber, l_v = critic_loss(mu, vl, y, batch["valid"][:, 0], ym, self.huber_delta, self.valid_neg_weight)
    l_nll = hetero_gaussian_nll(mu, lv, y, ym)
    loss = l_nll + l_v
    extra = {}
    if self.lambda_rank > 0:
      l_rank = pairwise_rank_loss(mu, y, ym, batch.get("kernel_ids"), self.huber_delta)
      loss = loss + self.lambda_rank * l_rank
      extra["l_rank"] = float(l_rank.detach())
    lv_valid = lv[ym] if bool(ym.any()) else lv
    return loss, {"loss": float(loss.detach()), "l_y": float(l_nll.detach()), "l_nll": float(l_nll.detach()),
                  "l_huber": float(l_huber.detach()), "l_valid": float(l_v.detach()), **extra,
                  "mean_log_var": float(lv_valid.detach().float().mean()), "_z": z1.detach(),
                  "_pred": {"y": mu.detach(), "v": vl.detach(), "log_var": lv.detach(), "sm": batch["step_mask"].view(-1)}}

  @torch.no_grad()
  def predict_chain(self, batch, mode: str = "encoder"):
    z0, z1 = self._z(batch)
    mu, v, lv = self.critic.forward_full(z1, z0)
    return {"y": mu[:, None], "valid_prob": torch.sigmoid(v)[:, None], "log_var": lv[:, None],
            "pred_std": torch.exp(0.5 * lv)[:, None], "z0": z0, "zh": z1[:, None]}
