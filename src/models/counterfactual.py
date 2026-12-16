"""Counterfactual residual calibration for per-kernel top-K selection (Worker 4A, Phase 2).

For a new kernel k the model's predictions carry a kernel-specific bias. We observe cheap anchors (y_obs measured, y_hat
predicted): anchor 1 = the hand-coded heuristic schedule (y_obs = log(heur/heur) = 0 by definition), anchor 2 (optional) = the
first timed step-1 candidate. Residuals r_j = y_obs_j - y_hat_j are aggregated as
  * "median"     : r_k = median_j r_j                                (rank-preserving constant shift)
  * "precision"  : r_k = sum_j w_j r_j / sum_j w_j, w_j = precision    (rank-preserving constant shift)
  * "similarity" : r_k(a_i) = kernel-weighted (feature/latent-distance) mix of anchor residuals -> per-candidate shift
and candidate predictions become y~(a_i) = y_hat(a_i) + r_k(a_i) before top-K selection. An optional latent shift
dz = z_obs - z_hat (observed encoding minus predicted latent of an anchor) can be added to rolled-out latents before re-scoring
(z~ = z_hat + alpha * mean(dz)).

`evaluate_topk_regret` is the offline evaluator comparing calibrated vs. uncalibrated top-K (K in {2, 3, 4}). Selection
semantics mirror the live search: the heuristic is always available (log_speedup 0), the K selected candidates are "timed",
final = max(0, best valid true among them); regret = max(0, best valid true overall) - final.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Iterable, Sequence

import numpy as np

MODES = ("median", "precision", "similarity")

@dataclass
class Anchor:
  y_obs: float
  y_hat: float
  weight: float = 1.0                      # precision (1/var); e.g. 1/(exec_us_cv^2 + model_var)
  feat: np.ndarray | None = None           # feature / latent vector for similarity weighting
  dz: np.ndarray | None = None             # latent residual z_obs - z_hat (optional)
  @property
  def r(self) -> float: return float(self.y_obs - self.y_hat)

class CounterfactualCalibrator:
  def __init__(self, mode: str = "similarity", bandwidth: float | None = None, latent_alpha: float = 0.5, clip: float | None = 3.0):
    if mode not in MODES: raise ValueError(f"mode must be one of {MODES}")
    self.mode, self.bandwidth, self.latent_alpha, self.clip = mode, bandwidth, latent_alpha, clip
    self.anchors: list[Anchor] = []

  def reset(self): self.anchors = []; return self
  def add_anchor(self, y_obs: float, y_hat: float, weight: float = 1.0, feat=None, dz=None):
    if not (math.isfinite(y_obs) and math.isfinite(y_hat)): return self
    self.anchors.append(Anchor(float(y_obs), float(y_hat), float(max(weight, 1e-9)),
                               None if feat is None else np.asarray(feat, np.float64).ravel(),
                               None if dz is None else np.asarray(dz, np.float64)))
    return self

  def _clip(self, r):
    return np.clip(r, -self.clip, self.clip) if self.clip is not None else r

  def global_residual(self) -> float:
    if not self.anchors: return 0.0
    r = np.array([a.r for a in self.anchors]); w = np.array([a.weight for a in self.anchors])
    if self.mode == "median": return float(self._clip(np.median(r)))
    return float(self._clip((w * r).sum() / w.sum()))

  def residual(self, feats: np.ndarray | None = None, n: int | None = None) -> np.ndarray:
    """Per-candidate residual r_k(a_i), shape [n]."""
    n = n if n is not None else (len(feats) if feats is not None else 1)
    g = self.global_residual()
    use_sim = (self.mode == "similarity" and feats is not None and len(self.anchors) >= 2
               and all(a.feat is not None for a in self.anchors))
    if not use_sim: return np.full(n, g)
    F_ = np.asarray(feats, np.float64).reshape(n, -1)
    A = np.stack([a.feat for a in self.anchors])
    d2 = ((F_[:, None, :] - A[None, :, :]) ** 2).sum(-1)                  # [n, J]
    bw = self.bandwidth
    if bw is None:   # adaptive: median nearest-anchor distance, floored at 1/4 of the median anchor-anchor distance
      near = float(np.median(np.sqrt(d2.min(1))))
      ad = np.sqrt(((A[:, None, :] - A[None, :, :]) ** 2).sum(-1))[np.triu_indices(len(A), 1)]
      bw = max(near, 0.25 * float(np.median(ad)) if ad.size else 0.0)
      bw = bw if bw > 1e-9 else 1.0
    w = np.exp(-d2 / (2 * bw * bw)) * np.array([a.weight for a in self.anchors])[None, :]
    r = np.array([a.r for a in self.anchors])[None, :]
    den = w.sum(1)
    out = np.where(den > 1e-12, (w * r).sum(1) / np.maximum(den, 1e-12), g)
    return self._clip(out)

  def calibrate(self, y_hat: Sequence[float], feats=None) -> np.ndarray:
    y = np.asarray(y_hat, np.float64)
    return y + self.residual(feats, n=len(y))

  def latent_delta(self) -> np.ndarray | None:
    dz = [a.dz for a in self.anchors if a.dz is not None]
    return None if not dz else self.latent_alpha * np.mean(np.stack(dz), 0)

  def shift_latent(self, z_hat):
    """z~ = z_hat + alpha * mean(dz) (torch or numpy). Returns z_hat unchanged when no latent anchors exist."""
    d = self.latent_delta()
    if d is None: return z_hat
    try:
      import torch
      if isinstance(z_hat, torch.Tensor): return z_hat + torch.as_tensor(d, dtype=z_hat.dtype, device=z_hat.device)
    except ImportError: pass
    return np.asarray(z_hat) + d

def topk_indices(scores: Sequence[float], k: int, exclude: Iterable[int] = ()) -> list[int]:
  ex = set(exclude)
  order = [int(i) for i in np.argsort(-np.asarray(scores, np.float64), kind="stable") if int(i) not in ex]
  return order[:k]

def _final_value(true: np.ndarray, idx: list[int]) -> float:
  vals = [true[i] for i in idx if np.isfinite(true[i])]
  return max([0.0] + vals)

def select_topk(pred: np.ndarray, k: int, calibrator: CounterfactualCalibrator | None = None, feats=None,
                true: np.ndarray | None = None, sequential: bool = False) -> list[int]:
  """Top-K selection. `sequential` (2-anchor protocol): time the calibrated top-1 first, add it as an anchor (needs `true`
  = the measurement oracle), recalibrate, then pick the remaining K-1."""
  if calibrator is None: return topk_indices(pred, k)
  s = calibrator.calibrate(pred, feats)
  if not sequential or true is None or k < 2: return topk_indices(s, k)
  first = topk_indices(s, 1)
  i = first[0]
  if np.isfinite(true[i]):
    calibrator.add_anchor(float(true[i]), float(pred[i]), feat=None if feats is None else feats[i])
  s2 = calibrator.calibrate(pred, feats)
  return first + topk_indices(s2, k - 1, exclude=first)

def evaluate_topk_regret(kernels: list[dict], ks: Iterable[int] = (2, 3, 4), mode: str = "similarity",
                         sequential: bool = True, bandwidth: float | None = None) -> dict:
  """kernels: [{"true": [n] (nan = invalid), "pred": [n], "feats": [n, d] | None,
               "anchors": [{"y_obs", "y_hat", "feat"?, "weight"?}]}]  (anchor 1 = heuristic: y_obs 0, y_hat = model on heuristic)
  -> {K: {"uncalibrated": mean regret, "calibrated": mean regret, "per_kernel": [...]}}"""
  out = {}
  for k in ks:
    ru, rc = [], []
    for kern in kernels:
      true = np.asarray(kern["true"], np.float64); pred = np.asarray(kern["pred"], np.float64)
      feats = None if kern.get("feats") is None else np.asarray(kern["feats"], np.float64)
      best = max([0.0] + [t for t in true if np.isfinite(t)])
      cal = CounterfactualCalibrator(mode=mode, bandwidth=bandwidth)
      for a in kern.get("anchors", []):
        cal.add_anchor(a["y_obs"], a["y_hat"], a.get("weight", 1.0), a.get("feat"))
      iu = topk_indices(pred, k)
      ic = select_topk(pred, k, cal, feats, true, sequential)
      ru.append(best - _final_value(true, iu)); rc.append(best - _final_value(true, ic))
    out[k] = {"uncalibrated": float(np.mean(ru)) if ru else float("nan"), "calibrated": float(np.mean(rc)) if rc else float("nan"),
              "per_kernel_uncalibrated": ru, "per_kernel_calibrated": rc}
  return out
