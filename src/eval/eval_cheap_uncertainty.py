#!/usr/bin/env python3
"""v2.2-2: cheap (1x) supervised uncertainty baselines vs 1x JEPA rollout divergence vs 10x MC-Dropout vs 5x Deep Ensemble (CPU-only).

Signals (each evaluated on its OWN system's top-1 picks, exact eval_abstention_curve.select_top1_per_kernel rule; risk = regret =
oracle_best - max(0, true_y(s*))):
  (a) jepa_div[L]            1x  ||P_phi^H(E(G_0), a_1..H) - E(G_H)||_2 at the JEPA latent pick (EU.member_row_predictions(view=
                                 "latent") -> AC.encode_and_rollout_store: the exact v2.1 eval_ensemble_uncertainty divergence)
  (b) hetero_sigma[L]        1x  B2_AB2_HeteroNLL sigma = exp(0.5 log_var) at the hetero model's own pick (3 seeds -> mean +- std)
  (c) valid_entropy[L]       1x  H(p_valid) = -p ln p - (1-p) ln(1-p) of the B2_AB2 validity head at the B2 pick (0 extra passes)
  (d) mahalanobis[L]         1x  sqrt((z - mu)^T Sigma^-1 (z - mu)), z = E(G_{t+1}) of the B2 encoder (the latent the critic scores);
                                 (mu, Sigma) = Ledoit-Wolf (or ridge) fit on TRAIN-split rows ONLY (asserted disjoint from
                                 val / test_ood / virgin kernel hashes); --save-mahalanobis-stats exports it for jepa_search
  (e) mc_dropout_std[L]      Tx  std over T (=10) stochastic passes with ONLY nn.Dropout modules in train mode (torch seed s + t per
                                 pass, deterministic), at the deterministic B2 pick; ...@mc_mean = own pick by the MC mean
  (f) b2_ensemble_std        Mx  population std (ddof=0) of the M (=5, s42..s46) B2_AB2 members at the ensemble-mean pick (reference)
Per signal (test_ood n=881, val, optional one-shot virgin_ood n=240): AURC / E-AURC / gain vs random (kernel regret and <1.0x/invalid)
+ risk at coverage {1.0, 0.9, 0.8, 0.7, 0.5} (rank-matched and VAL-calibrated tau_q), AUROC / AUPRC for flagging regret > 0.15 /
> 0.25 / invalid / <1.0x picks, Spearman(signal, regret) and (signal, |err|), transition-level AURC on squared / absolute error and
AUROC / AUPRC for invalid transitions, multi-seed mean +- std, CPU batched latency (ms per 100 candidate graphs, median + IQR over
--latency-repeats) with forward-pass multiplier, and paired-bootstrap 95 % CIs of dAURC vs 1x JEPA divergence (and vs the 5x ensemble).

Leakage: CPU-only (CUDA_VISIBLE_DEVICES=""); tau_q / z-stats from VAL kernels only (EU.fit_val_calibration asserts it); Mahalanobis
from TRAIN rows only; virgin OOD read only with a verified lock digest AND the dedicated v2.2 ledger (runs/v22/v22_virgin_ledger.json)
that refuses any (method, checkpoint_sha256) pair already evaluated; Track C's virgin_eval_ledger.json is refused, never written.

  CUDA_VISIBLE_DEVICES="" src/.venv/bin/python src/eval/eval_cheap_uncertainty.py \
    --jepa-ckpts runs/phase2/jepa_ab2/best_jepa_ab2.pt \
    --hetero-ckpts runs/v22/hetero/B2_AB2_HeteroNLL_f1_s4{2,3,4}/best_*.pt \
    --b2-ckpts runs/track_c/g4_f100/sweep/B2_AB2_scratch_f1_s4{2,3,4}/best_*.pt runs/v21/ensemble_b2/sweep/B2_AB2_scratch_f1_s4{5,6}/best_*.pt \
    --expected-rows 89986 --save-mahalanobis-stats runs/v22/mahalanobis_B2_AB2_s42.json --out-dir runs/v22/cheap_uncertainty
"""
from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse
import contextlib
import hashlib
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

JEPA_LAB = Path(__file__).resolve().parents[1]
if str(JEPA_LAB) not in sys.path:
  sys.path.insert(0, str(JEPA_LAB))

import eval.eval_abstention_curve as AC  # noqa: E402
import eval.eval_ensemble_uncertainty as EU  # noqa: E402
from models.baselines import binary_entropy, is_hetero  # noqa: E402
from models.dataset import TraceStore, collate_graphs, load_splits  # noqa: E402

COVERAGES = (1.0, 0.9, 0.8, 0.7, 0.5)
REGRET_THRESHOLDS = (0.15, 0.25)
DEFAULT_LANCE = EU.DEFAULT_LANCE
DEFAULT_LEDGER = JEPA_LAB / "runs/v22/v22_virgin_ledger.json"
SM120_ROWS = 89986
SIGNAL_FAMILIES = ("jepa_div", "hetero_sigma", "valid_entropy", "mahalanobis", "mc_dropout_std", "b2_ensemble_std")


def _sha_file(p) -> str:
  return AC._sha_file(Path(p))


def _label(p) -> str:
  return EU._label(Path(p))


def _sha_list(xs) -> str:
  return hashlib.sha256("\n".join(sorted(xs)).encode()).hexdigest()


# ============================================================================================================= data loading
def load_stores(lance_uri, splits_path, *, gpu_id: str | None = AC.DEFAULT_GPU_ID, backend_mode: str | None = "cuda_nvrtc",
                limit: int | None = None, expected_rows: int | None = None, with_train: bool = True) -> tuple[dict, dict]:
  """train / val / test_ood TraceStores from ONE sm_120 table (same filters + virgin / multi-GPU guards as
  AC.load_val_ood_stores). expected_rows: models/train.assert_single_gpu_table provenance check (89,986-row backup)."""
  if "virgin" in str(lance_uri).lower():
    raise RuntimeError(f"VIRGIN GUARD: refusing to read virgin dataset {lance_uri}")
  import lance
  prov = None
  if expected_rows is not None:
    from models.train import assert_single_gpu_table
    prov = assert_single_gpu_table(lance_uri, gpu_id or AC.DEFAULT_GPU_ID, expected_rows)
  sp = load_splits(splits_path)
  sets, k2f = sp["_sets"], sp.get("kernel_to_family", {})
  ds = lance.dataset(str(lance_uri))
  names = ds.schema.names
  cols = [c for c in AC.TRACE_COLS if c in names]
  clauses = []
  if backend_mode and "backend_mode" in names:
    clauses.append(f"backend_mode = '{backend_mode}'")
  if gpu_id and "gpu_id" in names:
    clauses.append(f"gpu_id = '{gpu_id}'")
  rows = ds.to_table(columns=cols, filter=" AND ".join(clauses) or None, limit=limit).to_pylist()
  fams = {r.get("model_family") for r in rows} & set(AC.FORBIDDEN_FAMILIES)
  if fams:
    raise RuntimeError(f"VIRGIN GUARD: dataset contains forbidden virgin families {sorted(fams)}")
  gids = sorted({r.get("gpu_id") for r in rows if r.get("gpu_id") is not None})
  if len(gids) > 1:
    raise RuntimeError(f"Multi-GPU trace leakage: found {gids}; pass --gpu-id")
  wanted = ("train", "val", "test_ood") if with_train else ("val", "test_ood")
  stores = {s: TraceStore([r for r in rows if r["kernel_hash"] in sets[s]], s, k2f) for s in wanted}
  meta = {"lance_uri": str(lance_uri), "backend_mode": backend_mode, "gpu_id_filter": gpu_id, "gpu_ids_seen": gids,
          "provenance": prov, "splits_path": str(splits_path), "splits_sha256_integrity": sp.get("sha256_integrity"),
          **{f"{s}_rows": len(st.rows) for s, st in stores.items()},
          **{f"{s}_kernels": len({r["kernel_hash"] for r in st.rows}) for s, st in stores.items()}}
  return stores, meta


# ===================================================================================================== per-model inference
def _unique_graph_keys(store: TraceStore):
  rk = [store.root_graph_key(i) for i in range(len(store.rows))]
  need: dict[tuple, tuple] = {}
  for i, r in enumerate(store.rows):
    for g in (rk[i], r["g_t1"]):
      if g is not None and (g, tuple(r["gpu_raw"])) not in need:
        need[(g, tuple(r["gpu_raw"]))] = (store.graphs[g], r["gpu"])
  keys = sorted(need, key=lambda k: int(need[k][0]["num_nodes"]))
  return rk, need, keys


def _rows_from_encodings(model, store: TraceStore, rk, enc) -> dict:
  n = len(store.rows)
  if n == 0:
    return {"y": np.zeros(0), "p": np.zeros(0), "log_var": np.zeros(0) if is_hetero(model) else None, "z0": torch.zeros(0, 0),
            "z1": torch.zeros(0, 0)}
  z0 = torch.stack([enc[(rk[i], tuple(r["gpu_raw"]))] for i, r in enumerate(store.rows)])
  z1 = torch.stack([enc[(r["g_t1"], tuple(r["gpu_raw"]))] if r["g_t1"] is not None else z0[i] for i, r in enumerate(store.rows)])
  y, p = np.zeros(n), np.zeros(n)
  lv = np.zeros(n) if is_hetero(model) else None
  for i in range(0, n, 1024):
    if lv is not None:
      yy, vv, ll = model.critic.forward_full(z1[i:i + 1024], z0[i:i + 1024])
      lv[i:i + 1024] = ll.float().numpy()
    else:
      yy, vv = model.critic(z1[i:i + 1024], z0[i:i + 1024])
    y[i:i + 1024] = yy.float().numpy()
    p[i:i + 1024] = torch.sigmoid(vv).float().numpy()
  return {"y": y, "p": p, "log_var": lv, "z0": z0, "z1": z1}


@torch.no_grad()
def b2_outputs(model, store: TraceStore, scaler, bs: int = 256) -> dict:
  """Per row i: (y, p[, log_var]) = Critic(E(G_{t+1}^i), E(G_0^root(i))) -- the AB2 root_g0_for_h1 view, numerically identical to
  EU.b2_row_predictions -- plus z1 = E(G_{t+1}) (Mahalanobis space) and, for B2_AB2_HeteroNLL, sigma = exp(0.5 log_var)."""
  t = time.perf_counter()
  model.eval()
  if not store.rows:
    lv = np.zeros(0) if is_hetero(model) else None
    return {"y": np.zeros(0), "p": np.zeros(0), "log_var": lv, "sigma": lv, "z1": torch.zeros(0, 0), "wall_s": 0.0, "z1_keys": [],
            "n_unique_graphs": 0}
  rk, need, keys = _unique_graph_keys(store)
  enc = {}
  for i in range(0, len(keys), bs):
    sub = keys[i:i + bs]
    zs = model.encoder(collate_graphs([need[k][0] for k in sub], [need[k][1] for k in sub], scaler)).float().cpu()
    enc.update(zip(sub, zs))
  out = _rows_from_encodings(model, store, rk, enc)
  out["sigma"] = np.exp(0.5 * out["log_var"]) if out["log_var"] is not None else None
  out["z1_keys"] = [(r["g_t1"] if r["g_t1"] is not None else rk[i], tuple(r["gpu_raw"])) for i, r in enumerate(store.rows)]
  out["n_unique_graphs"] = len(keys)
  out["wall_s"] = time.perf_counter() - t
  return out


@contextlib.contextmanager
def mc_dropout_mode(model):
  """eval() everywhere, then ONLY nn.Dropout modules (p > 0) switched to train mode; restores model.eval() on exit."""
  model.eval()
  drops = [m for m in model.modules() if isinstance(m, nn.Dropout) and float(m.p) > 0]
  for m in drops:
    m.train()
  try:
    yield drops
  finally:
    model.eval()


def dropout_info(model) -> dict:
  ds = [m for m in model.modules() if isinstance(m, nn.Dropout)]
  return {"n_dropout_modules": len(ds), "n_active": sum(1 for m in ds if float(m.p) > 0), "max_p": max((float(m.p) for m in ds), default=0.0)}


@torch.no_grad()
def mc_dropout_outputs(model, store: TraceStore, scaler, T: int = 10, seed: int = 0, bs: int = 256) -> dict:
  """T stochastic passes (only nn.Dropout active; torch.manual_seed(seed + t) before pass t; graphs encoded once per pass in the fixed
  node-count order, shared by all rows) -> Y, P [T, n]; mc mean / population std (ddof=0) per row. Deterministic for a fixed seed."""
  t0 = time.perf_counter()
  rk, need, keys = _unique_graph_keys(store)
  Y, P = [], []
  with mc_dropout_mode(model) as drops:
    if not drops:
      raise ValueError("MC-Dropout needs at least one nn.Dropout with p > 0 (model has none)")
    for t in range(int(T)):
      torch.manual_seed(int(seed) + t)
      enc = {}
      for i in range(0, len(keys), bs):
        sub = keys[i:i + bs]
        zs = model.encoder(collate_graphs([need[k][0] for k in sub], [need[k][1] for k in sub], scaler)).float().cpu()
        enc.update(zip(sub, zs))
      o = _rows_from_encodings(model, store, rk, enc)
      Y.append(o["y"]); P.append(o["p"])
  Y, P = np.stack(Y), np.stack(P)
  return {"Y": Y, "P": P, "mean_y": Y.mean(0), "mean_p": P.mean(0), "std_y": Y.std(0, ddof=0), "T": int(T), "seed": int(seed),
          "n_forward_passes": int(T), "wall_s": time.perf_counter() - t0}


# =========================================================================================================== Mahalanobis
def assert_train_only(fit_hashes, split_sets: dict, virgin_hashes=()) -> dict:
  """Fail closed unless every kernel hash entering the covariance fit is a splits.json TRAIN kernel and the train kernels are
  disjoint from val | test_ood | virgin."""
  fit = set(fit_hashes)
  train = set(split_sets["train"])
  others = set().union(*(set(v) for k, v in split_sets.items() if k != "train")) | set(virgin_hashes)
  if not fit:
    raise RuntimeError("MAHALANOBIS LEAK GUARD: empty fit set")
  if not fit <= train:
    raise RuntimeError(f"MAHALANOBIS LEAK GUARD: {len(fit - train)} non-train kernels in the covariance fit")
  assert train.isdisjoint(others), "MAHALANOBIS LEAK GUARD: train kernels overlap val/test/virgin"
  assert fit.isdisjoint(others), "MAHALANOBIS LEAK GUARD: fit kernels overlap val/test/virgin"
  return {"n_fit_kernels": len(fit), "fit_kernel_hashes_sha256": _sha_list(fit), "train_disjoint_from_eval": True}


def fit_mahalanobis(Z, method: str = "ledoit_wolf", ridge: float = 1e-3) -> dict:
  """mu = mean(Z); Sigma = Ledoit-Wolf shrinkage covariance (sklearn) or empirical + ridge * tr(S)/d * I; precision = pinvh(Sigma)."""
  from scipy.linalg import pinvh
  Z = np.asarray(Z, np.float64)
  if Z.ndim != 2 or len(Z) < 2:
    raise ValueError("fit_mahalanobis needs >= 2 latent vectors")
  mu = Z.mean(0)
  if method == "ledoit_wolf":
    from sklearn.covariance import LedoitWolf
    lw = LedoitWolf().fit(Z)
    cov, shrink = lw.covariance_, float(lw.shrinkage_)
  elif method == "ridge":
    cov = np.cov(Z, rowvar=False, bias=True)
    shrink = float(ridge)
    cov = cov + ridge * (np.trace(cov) / cov.shape[0]) * np.eye(cov.shape[0])
  else:
    raise ValueError(f"unknown covariance method {method!r}")
  return {"mu": mu, "precision": pinvh(cov), "dim": int(Z.shape[1]), "n_fit": int(len(Z)), "estimator": method, "shrinkage": shrink,
          "cov_trace": float(np.trace(cov))}


def mahalanobis_distance(Z, stats: dict) -> np.ndarray:
  Z = np.asarray(Z.numpy() if isinstance(Z, torch.Tensor) else Z, np.float64)
  if Z.size == 0:
    return np.zeros(len(Z))
  d = Z - np.asarray(stats["mu"], np.float64)
  return np.sqrt(np.maximum(np.einsum("nd,de,ne->n", d, np.asarray(stats["precision"], np.float64), d), 0.0))


def fit_mahalanobis_train(model, train_store: TraceStore, scaler, split_sets: dict, virgin_hashes=(), method: str = "ledoit_wolf",
                          ridge: float = 1e-3, bs: int = 256) -> dict:
  """(mu, Sigma) of z1 = E(G_{t+1}) over the UNIQUE candidate graphs of train-split rows only (asserted)."""
  if train_store.split != "train":
    raise RuntimeError(f"MAHALANOBIS LEAK GUARD: fit store split is {train_store.split!r}, not 'train'")
  guard = assert_train_only({r["kernel_hash"] for r in train_store.rows}, split_sets, virgin_hashes)
  o = b2_outputs(model, train_store, scaler, bs=bs)
  first = {}
  for i, k in enumerate(o["z1_keys"]):
    first.setdefault(k, i)
  idx = sorted(first.values())
  st = fit_mahalanobis(o["z1"][idx].numpy(), method, ridge)
  st.update(guard, n_train_rows=len(train_store.rows), z_space="z1 = E(G_{t+1}) (encoder latent of the scored candidate)",
            fit_split="train", fit_wall_s=round(o["wall_s"], 3))
  return st


def save_mahalanobis_stats(path, stats: dict, checkpoint=None, extra: dict | None = None) -> Path:
  path = Path(path)
  doc = {"tool": "src/eval/eval_cheap_uncertainty.py", "kind": "mahalanobis_stats", "version": 1,
         "checkpoint": str(checkpoint) if checkpoint else None, "checkpoint_sha256": _sha_file(checkpoint) if checkpoint else None,
         **{k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in stats.items()}, **(extra or {})}
  path.parent.mkdir(parents=True, exist_ok=True)
  tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
  tmp.write_text(json.dumps(AC._clean(doc)))
  os.replace(tmp, path)
  return path


def load_mahalanobis_stats(path) -> dict:
  d = json.loads(Path(path).read_text())
  if d.get("kind") != "mahalanobis_stats" or d.get("fit_split") != "train":
    raise ValueError(f"{path}: not a train-split mahalanobis_stats JSON")
  d["mu"], d["precision"] = np.asarray(d["mu"], np.float64), np.asarray(d["precision"], np.float64)
  return d


# ============================================================================================================== virgin ledger
def check_v22_ledger_path(ledger) -> Path:
  p = EU.check_ledger_path(ledger)                     # refuses runs/track_c/** and any virgin_eval_ledger.json
  if "v22" not in p.name:
    raise RuntimeError(f"LEDGER GUARD: v2.2 virgin evaluation needs the dedicated v22 ledger (e.g. {DEFAULT_LEDGER.name}), got {p.name}")
  return p


def v22_ledger_check(ledger: Path, pairs: list[tuple[str, str]], force: bool) -> dict:
  """One-shot lock: refuse if ANY (method, checkpoint_sha256) pair was already evaluated on virgin OOD (unless forced; logged)."""
  led = json.loads(ledger.read_text()) if ledger.exists() else {"policy": "v2.2 one-shot virgin OOD ledger: (method, checkpoint_sha256)",
                                                                 "entries": []}
  done = {(e.get("method"), e.get("checkpoint_sha256")) for e in led["entries"]}
  dup = sorted(set(pairs) & done)
  if dup and not force:
    raise RuntimeError(f"virgin OOD already evaluated for {len(dup)} (method, checkpoint) pairs, e.g. {dup[0][0]}@{dup[0][1][:12]} "
                       "(one-shot policy; --force-reeval is logged)")
  return led


def v22_ledger_add(ledger: Path, led: dict, pairs: list[tuple[str, str]], meta: dict):
  t = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
  for m, sha in pairs:
    led["entries"].append({"method": m, "checkpoint_sha256": sha, "time": t, **meta})
  ledger.parent.mkdir(parents=True, exist_ok=True)
  tmp = ledger.with_name(f".{ledger.name}.{os.getpid()}.tmp")
  tmp.write_text(json.dumps(led, indent=1))
  os.replace(tmp, ledger)                             # atomic: never half-written


# ================================================================================================================= metrics
def _auprc(y, s):
  y, s = np.asarray(y, int), np.asarray(s, np.float64)
  if len(np.unique(y)) < 2:
    return None
  from sklearn.metrics import average_precision_score
  return float(average_precision_score(y, s))


def _flag(y, s) -> dict:
  y = np.asarray(y, int)
  return {"auroc": AC.auroc(y, s) if len(np.unique(y)) > 1 else None, "auprc": _auprc(y, s), "prevalence": float(y.mean()) if len(y) else None}


def transition_report(err, u, invalid, coverages=COVERAGES) -> dict:
  """Rows: err = y_hat - true_y (NaN for invalid / unlabeled), u = signal, invalid = not true_valid."""
  err, u, inv = np.asarray(err, np.float64), np.asarray(u, np.float64), np.asarray(invalid, bool)
  fu = np.isfinite(u)
  m = fu & np.isfinite(err)
  out = {"n_rows": int(fu.sum()), "n_valid_rows": int(m.sum())}
  if m.sum() >= 3:
    se, ae, um = err[m] ** 2, np.abs(err[m]), u[m]
    out["aurc_mse"] = AC.compute_aurc(se, um)
    out["aurc_mae"] = AC.compute_aurc(ae, um)
    out["risk_at_coverage"] = {str(q): {"mse": float(se[EU.rank_cov_mask(um, q)].mean()), "mae": float(ae[EU.rank_cov_mask(um, q)].mean())}
                               for q in coverages}
    out["spearman_signal_abs_err"] = AC._spearman_with_p(um, ae)
  out["flag_invalid_transition"] = _flag(inv[fu], u[fu])
  return out


def kernel_flags(reg, bad, inv, u, thresholds=REGRET_THRESHOLDS) -> dict:
  out = {f"regret_gt_{t:g}": _flag(reg > t, u) for t in thresholds}
  out["selected_invalid"] = _flag(inv, u)
  out["selected_lt1x_or_invalid"] = _flag(bad, u)
  return out


def seed_aggregate(reports: dict[str, dict]) -> dict:
  """multi-seed mean +- std (sample std, ddof=1) of the headline scalars across members of one signal family."""
  def get(r, path):
    for k in path.split("."):
      r = r.get(k) if isinstance(r, dict) else None
    return r
  keys = ("aurc", "e_aurc", "rel_gain_vs_random", "aurc_lt1x.aurc", "regret_eliminated_at_80", "spearman_signal_regret.rho",
          "flags.regret_gt_0.15.auroc", "flags.regret_gt_0.15.auprc", "flags.regret_gt_0.25.auroc", "flags.regret_gt_0.25.auprc",
          "flags.selected_invalid.auroc", "system_mean_regret", "transition.aurc_mse.aurc", "transition.aurc_mae.aurc",
          "transition.spearman_signal_abs_err.rho", "transition.flag_invalid_transition.auroc",
          "transition.flag_invalid_transition.auprc")
  out = {"members": sorted(reports), "n": len(reports)}
  for k in keys:
    v = [get(r, k) for r in reports.values()]
    v = [float(x) for x in v if x is not None and np.isfinite(x)]
    if v:
      out[k] = {"mean": float(np.mean(v)), "std": float(np.std(v, ddof=1)) if len(v) > 1 else 0.0, "n": len(v), "values": v}
  return out


# ======================================================================================================= signal computation
def compute_split_signals(store: TraceStore, jepas, heteros, b2s, *, maha: dict, ens_labels, mc_T: int, mc_seed: int, mc_labels,
                          seed_labels=None, bs: int = 256) -> dict:
  """-> {"rows": {sys: (y, p)}, "signals": {name: spec}, "wall_s": {...}}. spec = (system, u_row, cost, family, label)."""
  systems, sigs, wall = {}, {}, {}
  for lab, m, sc in jepas:
    o = EU.member_row_predictions(m, store, sc, view="latent", bs=bs)
    systems[f"jepa[{lab}]"] = (o["y"], o["p"])
    sigs[f"jepa_div[{lab}]"] = (f"jepa[{lab}]", o["div"], 1, "jepa_div", lab)
    wall[f"jepa_div[{lab}]"] = o["wall_s"]
  for lab, m, sc in heteros:
    o = b2_outputs(m, store, sc, bs=bs)
    if o["sigma"] is None:
      raise ValueError(f"hetero checkpoint {lab} has no log_var head (not B2_AB2_HeteroNLL)")
    systems[f"hetero[{lab}]"] = (o["y"], o["p"])
    sigs[f"hetero_sigma[{lab}]"] = (f"hetero[{lab}]", o["sigma"], 1, "hetero_sigma", lab)
    wall[f"hetero[{lab}]"] = o["wall_s"]
  outs = {}
  for lab, m, sc in b2s:
    o = b2_outputs(m, store, sc, bs=bs)
    outs[lab] = o
    wall[f"b2[{lab}]"] = o["wall_s"]
    if lab in (seed_labels if seed_labels is not None else (set(mc_labels) | set(maha))):
      systems[f"b2[{lab}]"] = (o["y"], o["p"])
      sigs[f"valid_entropy[{lab}]"] = (f"b2[{lab}]", binary_entropy(o["p"]), 1, "valid_entropy", lab)
    if lab in maha:
      sigs[f"mahalanobis[{lab}]"] = (f"b2[{lab}]", mahalanobis_distance(o["z1"], maha[lab]), 1, "mahalanobis", lab)
    if lab in mc_labels:
      mc = mc_dropout_outputs(m, store, sc, T=mc_T, seed=mc_seed, bs=bs)
      wall[f"mc_dropout[{lab}]"] = mc["wall_s"]
      sigs[f"mc_dropout_std[{lab}]"] = (f"b2[{lab}]", mc["std_y"], mc_T, "mc_dropout_std", lab)
      systems[f"mc[{lab}]"] = (mc["mean_y"], mc["mean_p"])
      sigs[f"mc_dropout_std[{lab}]@mc_mean"] = (f"mc[{lab}]", mc["std_y"], mc_T, "mc_dropout_std@mc_mean", lab)
  if len(ens_labels) >= 2:
    st = EU.ensemble_stats(np.stack([outs[lab]["y"] for lab in ens_labels]), np.stack([outs[lab]["p"] for lab in ens_labels]))
    systems["b2_ensemble"] = (st["mean_y"], st["mean_p"])
    sigs["b2_ensemble_std"] = ("b2_ensemble", st["std_y"], len(ens_labels), "b2_ensemble_std", "ens")
  return {"systems": systems, "signals": sigs, "wall_s": {k: round(v, 3) for k, v in wall.items()}}


def kernel_tables(store: TraceStore, comp: dict) -> dict:
  """Per system: own top-1 picks; per signal: u at its system's pick. -> {"picks": {sys: {kh: pick}}, "u": {sig: {kh: u}}}."""
  records = EU.base_records(store)
  picks = {}
  for name, (y, p) in comp["systems"].items():
    picks[name] = {s["kernel_hash"]: s for s in EU.select_with(records, y, p, "x")}
  u = {}
  for name, (sys_, ur, *_) in comp["signals"].items():
    u[name] = {kh: float(ur[s["_i"]]) for kh, s in picks[sys_].items()}
  return {"picks": picks, "u": u, "records": records}


def _common_keep(kt: dict) -> list[str]:
  ks = set.intersection(*[set(v) for v in kt["picks"].values()])
  return sorted(k for k in ks if all(np.isfinite(kt["u"][s].get(k, np.nan)) for s in kt["u"]))


def calibrate_val(kt_val: dict, split_sets: dict) -> dict:
  keep = _common_keep(kt_val)
  return EU.fit_val_calibration({s: np.array([kt_val["u"][s][k] for k in keep]) for s in kt_val["u"]}, keep, split_sets,
                                quantiles=COVERAGES)


def evaluate_split(store: TraceStore, comp: dict, kt: dict, cal: dict, *, n_boot: int, seed: int, jepa_ref: str | None) -> dict:
  keep = _common_keep(kt)
  n = len(keep)
  common = set.intersection(*[set(v) for v in kt["picks"].values()]) if kt["picks"] else set()
  res = {"n_kernels_common": len(common), "n_kernels_eval": n, "n_dropped_nonfinite_signal": len(common) - n,
         "eval_kernel_hashes_sha256": hashlib.sha256("\n".join(keep).encode()).hexdigest()}
  if n < 3:
    res["error"] = "fewer than 3 kernels with finite signals"
    return res
  bidx = np.random.default_rng(seed).integers(0, n, size=(n_boot, n))
  col = lambda sys_, f: np.array([float(kt["picks"][sys_][k][f]) for k in keep], np.float64)
  res["systems"] = {}
  for s in kt["picks"]:
    r = col(s, "regret")
    res["systems"][s] = {"mean_regret": float(r.mean()), "median_regret": float(np.median(r)), "lt1x_or_invalid_rate": float(col(s, "bad_lt1x_or_inv").mean()),
                         "invalid_rate": float(col(s, "bad_invalid").mean())}
  rows_true = np.array([np.nan if not r["y_ok"] else r["y"] for r in store.rows], np.float64)
  rows_invalid = np.array([not r["valid"] for r in store.rows], bool)
  sig_u = {name: np.array([kt["u"][name][k] for k in keep], np.float64) for name in kt["u"]}
  sig_u["random"] = np.random.default_rng(seed + 1).random(n)
  specs = dict(comp["signals"])
  first_b2 = next((s for s in kt["picks"] if s.startswith("b2[")), next(iter(kt["picks"])))
  specs["random"] = (first_b2, None, 0, "random", "random")
  res["signals"] = {}
  for name, (sys_, ur, cost, fam, lab) in specs.items():
    reg, bad, inv = col(sys_, "regret"), col(sys_, "bad_lt1x_or_inv"), col(sys_, "bad_invalid")
    u = sig_u[name]
    taus = cal["signals"].get(name, {}).get("tau") if name in cal["signals"] else None
    rep = {"system": sys_, "family": fam, "member": lab, "cost_multiplier": cost, "system_mean_regret": float(reg.mean()),
           **EU.signal_report(reg, bad, u, bidx, taus, COVERAGES),
           "flags": kernel_flags(reg, bad.astype(bool), inv.astype(bool), u)}
    rep["risk_at_coverage"] = {str(c["coverage"]): c["covered_mean_regret"] for c in rep["rank_matched_curve"]}
    ae = np.array([np.nan if kt["picks"][sys_][k]["abs_err"] is None else kt["picks"][sys_][k]["abs_err"] for k in keep], np.float64)
    rep["spearman_signal_abs_err_at_pick"] = AC._spearman_with_p(u, ae)
    if ur is not None:
      y = comp["systems"][sys_][0]
      rep["transition"] = transition_report(y - rows_true, ur, rows_invalid)
    res["signals"][name] = rep
  # paired bootstrap: complete systems (own picks + own signal) vs the 1x JEPA divergence reference and vs the Mx ensemble
  comp_out = {}
  for ref in [r for r in (f"jepa_div[{jepa_ref}]" if jepa_ref else None, "b2_ensemble_std") if r and r in specs]:
    rsys = specs[ref][0]
    for name, (sys_, *_r) in specs.items():
      if name == ref:
        continue
      c = EU.paired_system_comparison(col(sys_, "regret"), sig_u[name], col(rsys, "regret"), sig_u[ref], bidx)
      comp_out[f"{name} vs {ref}"] = c
  res["paired_vs_reference"] = comp_out
  fams = defaultdict(dict)
  for name, rep in res["signals"].items():
    fams[rep["family"]][rep["member"]] = rep
  res["multi_seed"] = {f: seed_aggregate(m) for f, m in fams.items()}
  res["_keep"] = keep
  return res


# ================================================================================================================ latency
def latency_subset(store: TraceStore, n_rows: int = 200) -> TraceStore:
  """Complete kernels (sorted hash order) of `store` until >= n_rows candidate rows (chains stay intact for the JEPA rollout)."""
  by = defaultdict(list)
  for i, r in enumerate(store.rows):
    by[r["kernel_hash"]].append(i)
  idx = []
  for kh in sorted(by):
    idx += by[kh]
    if len(idx) >= n_rows:
      break
  sub = TraceStore([], store.split)
  sub.graphs, sub.raw_graphs = store.graphs, store.raw_graphs
  sub.rows = [store.rows[i] for i in idx]
  return sub


def measure_latency(fn, n_graphs: int, repeats: int = 5, warmup: int = 1) -> dict:
  for _ in range(warmup):
    fn()
  ts = []
  for _ in range(repeats):
    t = time.perf_counter(); fn(); ts.append(time.perf_counter() - t)
  ms = np.array(ts) * 1e3 / max(n_graphs, 1) * 100.0
  q1, med, q3 = np.percentile(ms, [25, 50, 75])
  return {"ms_per_100_graphs_median": float(med), "ms_per_100_graphs_iqr": [float(q1), float(q3)], "repeats": repeats,
          "n_graphs": int(n_graphs), "device": "cpu", "threads": torch.get_num_threads()}


def latency_report(sub: TraceStore, jepas, heteros, b2s, maha, ens_labels, mc_T, mc_seed, repeats, bs) -> dict:
  n = len(sub.rows)
  out = {}
  if jepas:
    lab, m, sc = jepas[0]
    out[f"jepa_div[{lab}]"] = {"forward_multiplier": 1, **measure_latency(lambda: EU.member_row_predictions(m, sub, sc, "latent", bs), n, repeats)}
  if heteros:
    lab, m, sc = heteros[0]
    out[f"hetero_sigma[{lab}]"] = {"forward_multiplier": 1, **measure_latency(lambda: b2_outputs(m, sub, sc, bs)["sigma"], n, repeats)}
  if b2s:
    lab, m, sc = b2s[0]
    out[f"valid_entropy[{lab}]"] = {"forward_multiplier": 1, "extra_forward_passes": 0,
                                    **measure_latency(lambda: binary_entropy(b2_outputs(m, sub, sc, bs)["p"]), n, repeats)}
    if lab in maha:
      out[f"mahalanobis[{lab}]"] = {"forward_multiplier": 1,
                                    **measure_latency(lambda: mahalanobis_distance(b2_outputs(m, sub, sc, bs)["z1"], maha[lab]), n, repeats)}
    if mc_T and dropout_info(m)["n_active"]:
      out[f"mc_dropout_std[{lab}]"] = {"forward_multiplier": int(mc_T),
                                       **measure_latency(lambda: mc_dropout_outputs(m, sub, sc, mc_T, mc_seed, bs), n, repeats)}
  members = [(lab, m, sc) for lab, m, sc in b2s if lab in ens_labels]
  if len(members) >= 2:
    def ens():
      return np.stack([b2_outputs(m, sub, sc, bs)["y"] for _, m, sc in members]).std(0)
    out["b2_ensemble_std"] = {"forward_multiplier": len(members), **measure_latency(ens, n, repeats)}
  base = next((v["ms_per_100_graphs_median"] for k, v in out.items() if k.startswith("jepa_div")), None)
  for v in out.values():
    v["latency_ratio_vs_jepa_div"] = (v["ms_per_100_graphs_median"] / base) if base else None
  return out


# ================================================================================================================== driver
def _load(path):
  from models.ssl_pretrain import load_ckpt_model
  return load_ckpt_model(Path(path), torch.device("cpu"))


def run(*, jepa_ckpts, hetero_ckpts, b2_ckpts, lance_uri, splits_path, gpu_id=AC.DEFAULT_GPU_ID, backend_mode="cuda_nvrtc",
        expected_rows=None, limit=None, multi_seed_max: int = 3, mc_samples: int = 10, mc_seed: int = 0, maha_method="ledoit_wolf",
        maha_ridge=1e-3, save_maha_stats=None, virgin_lance=None, virgin_lock=None, virgin_ledger=None, force_reeval=False,
        n_boot: int = 10000, seed: int = 42, batch_size: int = 256, latency_repeats: int = 5, latency_rows: int = 200) -> dict:
  t_all = time.time()
  if not (jepa_ckpts or hetero_ckpts or b2_ckpts):
    raise ValueError("need at least one of --jepa-ckpts / --hetero-ckpts / --b2-ckpts")
  if virgin_lance is not None:
    if virgin_lock is None or virgin_ledger is None:
      raise RuntimeError("virgin OOD evaluation requires --virgin-lock and the dedicated --virgin-ledger (one-shot policy)")
    virgin_ledger = check_v22_ledger_path(virgin_ledger)
  sp = load_splits(splits_path)
  sets = sp["_sets"]
  stores, data_meta = load_stores(lance_uri, splits_path, gpu_id=gpu_id, backend_mode=backend_mode, limit=limit,
                                  expected_rows=expected_rows, with_train=bool(b2_ckpts))
  ck_meta, jepas, heteros, b2s = {}, [], [], []
  for kind, paths, dst in (("jepa", jepa_ckpts, jepas), ("hetero", hetero_ckpts, heteros), ("b2", b2_ckpts, b2s)):
    for p in paths or []:
      m, sc, cfg = _load(p)
      if kind == "jepa" and not EU.is_world_model(m):
        raise ValueError(f"{p} is not a JEPA world model")
      if kind == "hetero" and not is_hetero(m):
        raise ValueError(f"{p} is not a B2_AB2_HeteroNLL checkpoint (no hetero log_var head)")
      if kind == "b2" and (EU.is_world_model(m) or is_hetero(m)):
        raise ValueError(f"{p} is not a plain B2_AB2 checkpoint")
      dst.append((_label(p), m, sc))
      ck_meta[f"{kind}:{_label(p)}"] = {"path": str(p), "sha256": _sha_file(p), "kind": cfg["model"].get("kind"),
                                        "model_type": cfg["model"].get("model_type"), "class": type(m).__name__,
                                        **({"dropout": dropout_info(m)} if kind == "b2" else {})}
  for grp in (jepas, heteros, b2s):
    if len({lab for lab, _, _ in grp}) != len(grp):
      raise ValueError("checkpoint labels (file stems) must be unique")
  seed_b2 = b2s[:max(1, int(multi_seed_max))] if b2s else []
  mc_labels = {lab for lab, m, _ in seed_b2 if mc_samples and dropout_info(m)["n_active"]}
  ens_labels = [lab for lab, _, _ in b2s] if len(b2s) >= 2 else []
  # ---- virgin: verify lock + one-shot ledger BEFORE anything reads virgin rows
  virgin_store, virgin_meta, led, pairs = None, None, None, []
  if virgin_lance is not None:
    meth = {"jepa": ["jepa_div"], "hetero": ["hetero_nll"], "b2": []}
    for k, v in ck_meta.items():
      kind, lab = k.split(":", 1)
      ms = list(meth[kind])
      if kind == "b2":
        if any(lab == x for x, _, _ in seed_b2):
          ms += ["valid_entropy", "mahalanobis"] + (["mc_dropout"] if lab in mc_labels else [])
        if lab in ens_labels:
          ms.append("b2_ensemble_std")
      pairs += [(m_, v["sha256"]) for m_ in ms]
    led = v22_ledger_check(virgin_ledger, pairs, force_reeval)
    vrows, virgin_meta = EU.load_virgin_rows_locked(virgin_lance, virgin_lock, splits_path)
    virgin_store = TraceStore(vrows, "virgin_ood")
  virgin_hashes = {r["kernel_hash"] for r in virgin_store.rows} if virgin_store is not None else set()
  # ---- Mahalanobis: TRAIN rows only
  maha, maha_meta = {}, {}
  for lab, m, sc in seed_b2:
    st = fit_mahalanobis_train(m, stores["train"], sc, sets, virgin_hashes, maha_method, maha_ridge, batch_size)
    maha[lab] = st
    maha_meta[lab] = {k: v for k, v in st.items() if k not in ("mu", "precision")}
  if save_maha_stats and seed_b2:
    lab0 = seed_b2[0][0]
    save_mahalanobis_stats(save_maha_stats, maha[lab0], ck_meta[f"b2:{lab0}"]["path"], {"label": lab0})
  kw = dict(maha=maha, ens_labels=ens_labels, mc_T=mc_samples, mc_seed=mc_seed, mc_labels=mc_labels,
            seed_labels={lab for lab, _, _ in seed_b2}, bs=batch_size)
  jref = jepas[0][0] if jepas else None
  # ---- VAL first: every calibration quantity is a function of VAL kernels only
  comps = {"val": compute_split_signals(stores["val"], jepas, heteros, b2s, **kw)}
  kts = {"val": kernel_tables(stores["val"], comps["val"])}
  cal = calibrate_val(kts["val"], sets)
  eval_stores = {"val": stores["val"], "test_ood": stores["test_ood"]}
  if virgin_store is not None:
    eval_stores["virgin_ood"] = virgin_store
  split_out = {}
  for sname, st in eval_stores.items():
    if sname not in comps:
      comps[sname] = compute_split_signals(st, jepas, heteros, b2s, **kw)
      kts[sname] = kernel_tables(st, comps[sname])
    r = evaluate_split(st, comps[sname], kts[sname], cal, n_boot=n_boot, seed=seed, jepa_ref=jref)
    keep = r.pop("_keep", [])
    r["per_kernel"] = {k: {"regret": {s: kts[sname]["picks"][s][k]["regret"] for s in kts[sname]["picks"]},
                           "model_family": kts[sname]["picks"][next(iter(kts[sname]["picks"]))][k]["model_family"],
                           "u": {s: kts[sname]["u"][s][k] for s in kts[sname]["u"]}} for k in keep}
    r["inference_wall_s"] = comps[sname]["wall_s"]
    split_out[sname] = r
    print(f"[{sname}] n={r.get('n_kernels_eval')} " + " ".join(f"{nm}:aurc={v['aurc']:.4f}" for nm, v in r.get("signals", {}).items()),
          flush=True)
  if virgin_store is not None:
    v22_ledger_add(virgin_ledger, led, pairs, {"tool": "eval/eval_cheap_uncertainty.py", "forced": bool(force_reeval),
                                               "virgin_lock_digest": virgin_meta["lock_digest"]})
  lat = latency_report(latency_subset(stores["test_ood"], latency_rows), jepas, heteros, b2s, maha, ens_labels, mc_samples, mc_seed,
                       latency_repeats, batch_size) if latency_repeats > 0 and stores["test_ood"].rows else {}
  leak = {"calibration_kernels_all_val": True, "val_kernel_hashes_sha256": cal["val_kernel_hashes_sha256"],
          "mahalanobis_fit_split": "train", "mahalanobis_train_disjoint": all(v.get("train_disjoint_from_eval") for v in maha_meta.values()),
          "test_ood_kernels_in_calibration": len(set(_common_keep(kts["val"])) & sets["test_ood"]),
          "virgin_kernels_in_train": len(virgin_hashes & sets["train"])}
  return AC._clean({
      "tool": "src/eval/eval_cheap_uncertainty.py", "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
      "cpu_only": True, "n_boot": n_boot, "seed": seed, "coverages": list(COVERAGES), "regret_thresholds": list(REGRET_THRESHOLDS),
      "mc_dropout": {"T": mc_samples, "seed": mc_seed, "members": sorted(mc_labels), "only_nn_dropout_active": True,
                     "relative_compute": f"{mc_samples}x"},
      "ensemble": {"members": ens_labels, "M": len(ens_labels), "std": "population (ddof=0)"},
      "multi_seed_b2": [lab for lab, _, _ in seed_b2], "mahalanobis": {"method": maha_method, "ridge": maha_ridge, "fits": maha_meta,
                                                                       "saved_stats": str(save_maha_stats) if save_maha_stats else None},
      "data": data_meta, "virgin": virgin_meta, "virgin_ledger": str(virgin_ledger) if virgin_ledger else None,
      "checkpoints": ck_meta, "val_calibration": cal, "leakage_audit": leak, "latency": lat, "splits": split_out,
      "total_wall_s": round(time.time() - t_all, 2)})


def markdown_summary(res: dict) -> str:
  L = ["# v2.2-2 cheap uncertainty baselines vs 1x JEPA divergence", "",
       f"generated {res['generated_at']} | n_boot={res['n_boot']} | CPU-only | VAL-only calibration | Mahalanobis fit on TRAIN only", ""]
  if res.get("latency"):
    L += ["| signal | fwd x | ms / 100 graphs (median [IQR]) |", "|---|---|---|"]
    for k, v in res["latency"].items():
      L.append(f"| {k} | {v['forward_multiplier']}x | {v['ms_per_100_graphs_median']:.1f} [{v['ms_per_100_graphs_iqr'][0]:.1f}, {v['ms_per_100_graphs_iqr'][1]:.1f}] |")
    L.append("")
  for sname, r in res["splits"].items():
    if "signals" not in r:
      continue
    L += [f"## {sname} (n={r['n_kernels_eval']} kernels)", "",
          "| signal | cost | sys regret | AURC | rel gain | AUROC reg>0.15 | AUPRC reg>0.15 | AUROC invalid | rho(u, regret) | tr AURC MAE |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    f = lambda x: "n/a" if x is None else f"{x:.3f}"
    for nm, v in r["signals"].items():
      fl = v["flags"]
      tr = (v.get("transition") or {}).get("aurc_mae") or {}
      L.append(f"| {nm} | {v['cost_multiplier']}x | {v['system_mean_regret']:.4f} | {v['aurc']:.4f} | {v['rel_gain_vs_random']:+.3f} | "
               f"{f(fl['regret_gt_0.15']['auroc'])} | {f(fl['regret_gt_0.15']['auprc'])} | {f(fl['selected_invalid']['auroc'])} | "
               f"{f(v['spearman_signal_regret']['rho'])} | {f(tr.get('aurc'))} |")
    L += ["", "| paired system comparison (A vs B) | dAURC [95% CI] | p_boot |", "|---|---|---|"]
    for nm, c in r["paired_vs_reference"].items():
      L.append(f"| {nm} | {c['delta_aurc']:+.4f} [{c['delta_aurc_ci95'][0]:+.4f}, {c['delta_aurc_ci95'][1]:+.4f}] | {c['p_boot_delta_aurc']:.4g} |")
    L += ["", "Multi-seed (mean +- std):", ""]
    for fam, a in r["multi_seed"].items():
      if "aurc" in a:
        L.append(f"- {fam} (n={a['n']}): AURC {a['aurc']['mean']:.4f} +- {a['aurc']['std']:.4f}")
    L.append("")
  return "\n".join(L) + "\n"


def main(argv=None) -> dict:
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument("--jepa-ckpts", nargs="*", type=Path, default=[])
  ap.add_argument("--hetero-ckpts", nargs="*", type=Path, default=[], help="B2_AB2_HeteroNLL seeds (s42..s44)")
  ap.add_argument("--b2-ckpts", nargs="*", type=Path, default=[], help="B2_AB2 seeds s42..s46: first --multi-seed-max -> entropy / "
                  "Mahalanobis / MC-Dropout members (first = primary), all (>= 2) -> Deep Ensemble")
  ap.add_argument("--multi-seed-max", type=int, default=3)
  ap.add_argument("--lance", type=Path, default=DEFAULT_LANCE)
  ap.add_argument("--splits", type=Path, default=JEPA_LAB / "data/splits.json")
  ap.add_argument("--gpu-id", default=AC.DEFAULT_GPU_ID, help="'' disables the gpu_id filter")
  ap.add_argument("--backend-mode", default="cuda_nvrtc")
  ap.add_argument("--expected-rows", type=int, default=None, help=f"sm_120 provenance guard on --lance (backup: {SM120_ROWS} rows)")
  ap.add_argument("--mc-samples", type=int, default=10)
  ap.add_argument("--mc-seed", type=int, default=0)
  ap.add_argument("--mahalanobis-method", choices=("ledoit_wolf", "ridge"), default="ledoit_wolf")
  ap.add_argument("--mahalanobis-ridge", type=float, default=1e-3)
  ap.add_argument("--save-mahalanobis-stats", type=Path, default=None, help="train-only (mu, precision) JSON of the primary B2 for jepa_search")
  ap.add_argument("--fit-mahalanobis-only", type=Path, default=None, metavar="CKPT",
                  help="only fit train-split Mahalanobis stats of CKPT (any encoder+critic checkpoint) -> --save-mahalanobis-stats")
  ap.add_argument("--virgin-lance", type=Path, default=None)
  ap.add_argument("--virgin-lock", type=Path, default=JEPA_LAB / "data/track_c_virgin_corpus/virgin_ood_lock.json")
  ap.add_argument("--virgin-ledger", type=Path, default=DEFAULT_LEDGER, help="dedicated v2.2 one-shot ledger (Track C's is refused)")
  ap.add_argument("--force-reeval", action="store_true")
  ap.add_argument("--n-boot", type=int, default=10000)
  ap.add_argument("--seed", type=int, default=42)
  ap.add_argument("--batch-size", type=int, default=256)
  ap.add_argument("--latency-repeats", type=int, default=5)
  ap.add_argument("--latency-rows", type=int, default=200)
  ap.add_argument("--threads", type=int, default=min(12, os.cpu_count() or 4))
  ap.add_argument("--limit", type=int, default=None)
  ap.add_argument("--out-dir", type=Path, default=JEPA_LAB / "runs/v22/cheap_uncertainty")
  ap.add_argument("--out-name", default="cheap_uncertainty")
  a = ap.parse_args(argv)
  torch.set_num_threads(max(1, a.threads))
  if a.fit_mahalanobis_only is not None:
    if a.save_mahalanobis_stats is None:
      ap.error("--fit-mahalanobis-only needs --save-mahalanobis-stats")
    stores, meta = load_stores(a.lance, a.splits, gpu_id=a.gpu_id or None, backend_mode=a.backend_mode, limit=a.limit,
                               expected_rows=a.expected_rows)
    m, sc, _ = _load(a.fit_mahalanobis_only)
    st = fit_mahalanobis_train(m, stores["train"], sc, load_splits(a.splits)["_sets"], (), a.mahalanobis_method, a.mahalanobis_ridge,
                               a.batch_size)
    p = save_mahalanobis_stats(a.save_mahalanobis_stats, st, a.fit_mahalanobis_only, {"label": _label(a.fit_mahalanobis_only), "data": meta})
    print(json.dumps({"mahalanobis_stats": str(p), "n_fit": st["n_fit"], "dim": st["dim"]}))
    return {"mahalanobis_stats": str(p)}
  res = run(jepa_ckpts=a.jepa_ckpts, hetero_ckpts=a.hetero_ckpts, b2_ckpts=a.b2_ckpts, lance_uri=a.lance, splits_path=a.splits,
            gpu_id=a.gpu_id or None, backend_mode=a.backend_mode, expected_rows=a.expected_rows, limit=a.limit,
            multi_seed_max=a.multi_seed_max, mc_samples=a.mc_samples, mc_seed=a.mc_seed, maha_method=a.mahalanobis_method,
            maha_ridge=a.mahalanobis_ridge, save_maha_stats=a.save_mahalanobis_stats, virgin_lance=a.virgin_lance,
            virgin_lock=a.virgin_lock if a.virgin_lance else None, virgin_ledger=a.virgin_ledger if a.virgin_lance else None,
            force_reeval=a.force_reeval, n_boot=a.n_boot, seed=a.seed, batch_size=a.batch_size, latency_repeats=a.latency_repeats,
            latency_rows=a.latency_rows)
  a.out_dir.mkdir(parents=True, exist_ok=True)
  (a.out_dir / f"{a.out_name}.json").write_text(json.dumps(res, indent=1, allow_nan=False) + "\n")
  (a.out_dir / f"{a.out_name}.md").write_text(markdown_summary(res))
  print(f"Wrote {a.out_dir / (a.out_name + '.json')} and .md in {res['total_wall_s']}s", flush=True)
  return res


if __name__ == "__main__":
  main()
