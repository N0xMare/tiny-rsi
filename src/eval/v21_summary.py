#!/usr/bin/env python3
"""tiny-rsi v2.1 consolidated aggregator (CPU-only; numpy + scipy; never imports torch/tinygrad; never touches a GPU).

Reads every raw v2.1 JSON artifact *dynamically* from disk and emits one deterministic, byte-stable summary:

  CUDA_VISIBLE_DEVICES="" src/.venv/bin/python src/eval/v21_summary.py \
      [--root src] [--out src/runs/v21/v21_consolidated_summary.json]

Sections
  H1  LeCun causal isolation: offline test_ood (n=881) + one-shot virgin_ood (n=240) for B2_AB2_scratch / JEPA_scratch
      (runs/track_c/g4_f100) vs B2_AB2_SIGReg / JEPA_noInvDyn / JEPA_noSIGReg (runs/v21/causal/results), hyper-parameter parity,
      per-kernel paired tests vs the full JEPA; live cross-GPU 2x2 causal transfer on Colab L4 / A100 (runs/phase3/<gpu> +
      runs/v21/live_transfer/<gpu>) with paired Wilcoxon / bootstrap tests of full JEPA_AB2 vs every ablation; T4 / H100 notes.
  H2  5-seed deep-ensemble uncertainty vs 1x JEPA divergence (runs/v21/h2_ensemble/ensemble_uncertainty.json) and the live
      RTX 5060 Ti ensemble / matched-horizon escalation sweep (runs/v21/h2_live vs runs/v2/selective_5060ti).
  H3  live LightGBM B1 (runs/v21/b1_live) and 2nd-order RSI closure atop v21-r3-cap-guarded (runs/v21/h3_rsi_closure vs the
      stock runs/phase2/search/beam4_cache_60.json).
  H4  atomic PR manifest, real-model E2E (RTX 5060 Ti, Tesla T4 pre/post fix, Apple M1 Max Metal), upstream tests and the
      881-kernel OOD verification (runs/v21/verify_final/verify_*_full881.json when present; otherwise an explicit fallback to
      runs/v2/round3 + the short-circuited v21 attempts).

Optional in-flight artifacts (e.g. causal seed 44 of JEPA_noSIGReg, verify_final/*_full881.json) are picked up with zero
code changes on the next run; when absent the summary records n_seeds / missing seeds / fallback notes instead.
No timestamps and no absolute paths are written (byte-identical output for identical inputs).
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import math
import os
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np

try:  # scipy is part of the src venv; degrade gracefully (p=None) if absent
  from scipy.stats import wilcoxon as _scipy_wilcoxon
except Exception:  # pragma: no cover
  _scipy_wilcoxon = None

LAB_DEFAULT = Path(__file__).resolve().parents[1]
SCHEMA = "tiny_rsi_v21_consolidated_summary_v1"
N_BOOT = 10000
BOOT_SEED = 0
EXPECTED_SEEDS = (42, 43, 44)

# ----------------------------------------------------------------------------------------------- structural config only
H1_CELLS = (  # (cell, role, base dir, offline reference?)  -- no numbers here
    ("B2_AB2_scratch", "B2 (no SIGReg, no world model)", "runs/track_c/g4_f100", True),
    ("JEPA_scratch", "Full JEPA (SIGReg + predictor + InvDyn)", "runs/track_c/g4_f100", True),
    ("B2_AB2_SIGReg", "B2 + SIGReg", "runs/v21/causal/results", False),
    ("JEPA_noInvDyn", "JEPA - InvDyn", "runs/v21/causal/results", False),
    ("JEPA_noSIGReg", "JEPA - SIGReg", "runs/v21/causal/results", False),
)
H1_FULL = "JEPA_scratch"
LIVE_GPUS = (("l4", "Colab L4", "sm_89"), ("a100", "Colab A100", "sm_80"))
LIVE_CELLS = (  # (key, label, path template, SIGReg?, world model?)
    ("JEPA_AB2", "Full JEPA_AB2", "runs/phase3/{g}/search_bench_jepa_ab2_encoder_k4_cal.json", True, True),
    ("B2_scratch", "B2_scratch", "runs/phase3/{g}/search_bench_supervised_ab2_encoder_k4_cal.json", False, False),
    ("B2_SIGReg", "B2+SIGReg", "runs/v21/live_transfer/{g}/search_bench_b2_sigreg_s42_enc_k4_cal.json", True, False),
    ("JEPA_noInvDyn", "JEPA-InvDyn", "runs/v21/live_transfer/{g}/search_bench_jepa_noinvdyn_s42_enc_k4_cal.json", True, True),
    ("JEPA_noSIGReg", "JEPA-SIGReg", "runs/v21/live_transfer/{g}/search_bench_jepa_nosigreg_s42_enc_k4_cal.json", False, True),
)
H2_V2_REFS = (  # v2 Selective-JEPA_BEAM references on the same 60 kernels (RTX 5060 Ti)
    ("runs/phase2/search_ab2/search_bench_jepa_ab2_encoder_k4_cal.json", "JEPA_AB2 K=4 (v1)"),
    ("runs/phase2/search_ab2/search_bench_supervised_ab2_encoder_k4_cal.json", "B2_AB2 K=4 (v1)"),
    ("runs/v2/selective_5060ti/search_bench_jepa_ab2_enc_k8_cal.json", "JEPA_AB2 K=8 (v2)"),
    ("runs/v2/selective_5060ti/search_bench_supervised_ab2_enc_k8_cal.json", "B2_AB2 K=8 (v2)"),
    ("runs/v2/selective_5060ti/search_bench_jepa_ab2_enc_k4_sel_expk8_q90.json", "Selective-JEPA expand_k q0.90 (v2)"),
    ("runs/v2/selective_5060ti/search_bench_jepa_ab2_enc_k4_sel_expk8_q95.json", "Selective-JEPA expand_k q0.95 (v2)"),
    ("runs/v2/selective_5060ti/search_bench_jepa_ab2_enc_k4_sel_beam_q90.json", "Selective-JEPA escalate_beam4 q0.90 raw div (v2)"),
    ("runs/v2/selective_5060ti/search_bench_jepa_ab2_enc_k4_sel_beam_q95.json", "Selective-JEPA escalate_beam4 q0.95 raw div (v2)"),
)
H2_KEY_SIGNALS = ("div[jepa_ab2]@own", "div[jepa_ab2]@ens", "ens_std@ens", "ens_kernel_mean_std@ens", "z(div[jepa_ab2])+z(ens_std)@own",
                  "z(div[jepa_ab2])+z(ens_std)@ens", "jepa_ens_div@ens", "random@ens")
H3_STOCK_CACHE = "runs/phase2/search/beam4_cache_60.json"
H3_R3_CACHE = "runs/v21/h3_rsi_closure/beam4_cache_r3_60.json"
H3_STOCK_REFS = (("runs/phase2/search_ab2/search_bench_jepa_ab2_encoder_k4_cal.json", "JEPA_AB2 K=4 on stock heuristic"),
                 ("runs/phase2/search_ab2/search_bench_supervised_ab2_encoder_k4_cal.json", "B2_AB2 K=4 on stock heuristic"))
PATCH_ORDER = ("pr1-coalesced-group-reduce", "pr2-tc-multi-reduce", "pr3-tc-padded-fallback", "v21-r3-cap-guarded")
COMBINED = "v21-r3-cap-guarded"
WORKLOADS = ("llama_decode", "llama_prefill", "resnet18_train", "mnist_convnet_train")
VERIFY_FALLBACK = "runs/v2/round3/verify_full_ood_v2-r3-metal-safe.json"
TC_FP64_GLOBS = ("runs/v2/round3/tc_fp64_*.json", "runs/tier2/tc_fp64_*.json")


# ----------------------------------------------------------------------------------------------- io / provenance
def sha256_file(p: Path) -> str:
  h = hashlib.sha256()
  with open(p, "rb") as f:
    for b in iter(lambda: f.read(1 << 20), b""):
      h.update(b)
  return h.hexdigest()


class Reader:
  """Records every input (relative path + SHA-256).  An external tracker exposing read_json(path) may be chained in."""

  def __init__(self, root: Path, tracker: Any = None):
    self.root, self.tracker = Path(os.path.abspath(root)), tracker
    self.files: dict[str, str] = {}
    self.missing: set[str] = set()

  def rel(self, p: Path) -> str:
    p = Path(os.path.abspath(p))  # no symlink resolution: provenance paths stay relative to the scanned root
    try:
      return str(p.relative_to(self.root))
    except ValueError:
      return p.name

  def json(self, p: Path | str) -> Any:
    p = self.root / p if not Path(p).is_absolute() else Path(p)
    key = self.rel(p)
    if not p.is_file():
      self.missing.add(key)
      return None
    if self.tracker is not None and hasattr(self.tracker, "read_json"):
      d = self.tracker.read_json(p)
    else:
      d = json.loads(p.read_text(encoding="utf-8"))
    if key not in self.files:
      self.files[key] = sha256_file(p)
    return d

  def text(self, p: Path | str) -> str | None:
    p = self.root / p if not Path(p).is_absolute() else Path(p)
    key = self.rel(p)
    if not p.is_file():
      self.missing.add(key)
      return None
    if key not in self.files:
      self.files[key] = sha256_file(p)
    return p.read_text(encoding="utf-8", errors="replace")

  def glob(self, pattern: str) -> list[Path]:
    return [Path(x) for x in sorted(glob.glob(str(self.root / pattern)))]


# ----------------------------------------------------------------------------------------------- statistics
def fin(x: Any) -> bool:
  return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(float(x))


def gmean(xs) -> float | None:
  v = [float(x) for x in xs if fin(x) and float(x) > 0]
  return math.exp(sum(map(math.log, v)) / len(v)) if v else None


def qstat(xs) -> dict | None:
  """median + IQR (linear-interpolated quartiles) + values; robust for n=1/2."""
  v = [float(x) for x in xs if fin(x)]
  if not v:
    return None
  a = np.asarray(v, np.float64)
  q1, med, q3 = (float(np.percentile(a, q)) for q in (25, 50, 75))
  return {"n": len(v), "median": med, "q1": q1, "q3": q3, "iqr": q3 - q1, "min": float(a.min()), "max": float(a.max()), "values": v}


def gstat(xs) -> dict | None:
  """geomean + median + IQR of a positive ratio sample."""
  v = [float(x) for x in xs if fin(x) and float(x) > 0]
  if not v:
    return None
  q = qstat(v)
  return {"n": len(v), "geomean": gmean(v), "median": q["median"], "q1": q["q1"], "q3": q["q3"], "iqr": q["iqr"]}


def _wilcoxon(d: np.ndarray) -> dict:
  nz = d[np.abs(d) > 1e-12]
  if _scipy_wilcoxon is None:
    return {"statistic": None, "p": None, "note": "scipy unavailable"}
  if len(nz) == 0:
    return {"statistic": None, "p": 1.0, "note": "all differences zero"}
  try:
    w = _scipy_wilcoxon(d, zero_method="wilcox", alternative="two-sided")
    return {"statistic": float(w.statistic), "p": float(w.pvalue)}
  except ValueError as e:
    return {"statistic": None, "p": None, "note": str(e)}


def paired(diffs, n_boot: int = N_BOOT, seed: int = BOOT_SEED, log_ratio: bool = False) -> dict | None:
  """Paired bootstrap of the mean difference (95 % CI, two-sided p) + Wilcoxon signed-rank.  log_ratio=True also reports
  exp(mean) as a geomean ratio with exponentiated CI."""
  d = np.asarray([float(x) for x in diffs if fin(x)], np.float64)
  n = len(d)
  if n == 0:
    return None
  rng = np.random.default_rng(seed)
  means = d[rng.integers(0, n, size=(n_boot, n))].mean(1)
  lo, hi = (float(x) for x in np.percentile(means, [2.5, 97.5]))
  p = min(1.0, 2 * min(((means <= 0).sum() + 1) / (n_boot + 1), ((means >= 0).sum() + 1) / (n_boot + 1)))
  out = {"n": n, "mean_diff": float(d.mean()), "median_diff": float(np.median(d)), "ci95": [lo, hi], "p_bootstrap": float(p),
         "n_pos": int((d > 1e-12).sum()), "n_neg": int((d < -1e-12).sum()), "n_tie": int((np.abs(d) <= 1e-12).sum()),
         "wilcoxon": _wilcoxon(d), "n_boot": n_boot, "boot_seed": seed}
  if log_ratio:
    out.update(ratio=math.exp(out["mean_diff"]), ratio_ci95=[math.exp(lo), math.exp(hi)])
  return out


# ----------------------------------------------------------------------------------------------- search_bench helpers
def _kernels(doc: Any) -> dict:
  return {k["kernel_hash"]: k for k in (doc or {}).get("kernels") or []
          if isinstance(k, dict) and k.get("kernel_hash") and fin(k.get("heuristic_us")) and k["heuristic_us"] > 0}


def search_stats(doc: Any, keys: list[str] | None = None) -> dict | None:
  """Same definitions as the v2 card (_sb_stats) + bad-candidate rate exactly as the Gate-3 audit:
  bad = timed candidate with a finite time whose reason is not a numerical/compile failure ("num-ok") and us > heuristic_us."""
  K = _kernels(doc)
  if not K:
    return None
  ks = sorted(K) if keys is None else [k for k in keys if k in K]
  recs = [K[k] for k in ks]
  b4 = [r for r in recs if r.get("beam4_valid") and fin(r.get("beam4_best_us")) and r["beam4_best_us"] > 0]
  pv = gmean([r["beam4_best_us"] / r["method_best_us"] for r in b4 if fin(r.get("method_best_us")) and r["method_best_us"] > 0])
  mw = sum(float(r.get("method_wall_s") or 0.0) for r in recs)
  bw = sum(float(r.get("beam4_wall_s") or 0.0) for r in recs)
  n_timed = n_numok = n_bad = n_drift = n_numfail = 0
  for r in recs:
    for t in r.get("timed") or []:
      n_timed += 1
      reason = str(t.get("reason") or "")
      if "clock_drift" in reason:
        n_drift += 1
      if "numerical" in reason or "compile" in reason or "error" in reason:
        n_numfail += 1
        continue
      if fin(t.get("us")):
        n_numok += 1
        if t["us"] > r["heuristic_us"]:
          n_bad += 1
  sel = doc.get("selective") or {}
  cal = doc.get("selective_calibration") or {}
  sums = {f: sum(float(r.get(f) or 0.0) for r in recs if fin(r.get(f))) for f in ("ens_score_s", "lookahead_s")}
  return {
      "method": doc.get("method"), "mode": doc.get("mode"), "top_k": doc.get("top_k"), "calibrated": doc.get("calibrated"),
      "horizon": doc.get("horizon"), "checkpoint_name": doc.get("checkpoint_name"), "checkpoint_sha256": doc.get("checkpoint_sha256"),
      "n": len(recs), "n_valid": sum(bool(r.get("valid")) for r in recs),
      "gmean_speedup": gmean([r.get("speedup_vs_heuristic") for r in recs]),
      "speedup_stats": gstat([r.get("speedup_vs_heuristic") for r in recs]),
      "n_beam4_valid": len(b4), "beam4_gmean": gmean([r["heuristic_us"] / r["beam4_best_us"] for r in b4]),
      "pct_of_beam4": 100.0 * pv if pv else None,
      "wall_s": mw, "beam4_wall_s": bw, "wall_pct": 100.0 * mw / bw if bw > 0 else None,
      "n_escalated": sum(bool(r.get("escalated")) for r in recs), "n_fallback": sum(bool(r.get("fallback_heuristic")) for r in recs),
      "n_timed": n_timed, "n_numok": n_numok, "n_bad": n_bad, "bad_rate": (n_bad / n_numok) if n_numok else None,
      "n_timed_clock_drift": n_drift, "n_timed_num_fail": n_numfail,
      "ens_score_s": sums["ens_score_s"] if any(fin(r.get("ens_score_s")) for r in recs) else None,
      "lookahead_s": sums["lookahead_s"] if any(fin(r.get("lookahead_s")) for r in recs) else None,
      "selective": {"mode": sel.get("mode"), "signal": sel.get("signal"), "norm": sel.get("norm"), "h_ref": sel.get("h_ref"),
                    "h_scaling": sel.get("h_scaling"), "tau_val": sel.get("tau_val"), "expand_k": sel.get("expand_k"),
                    "ensemble_m": sel.get("ensemble_m"), "q_val": doc.get("selective_q_val"), "val_abstain_rate": cal.get("val_abstain_rate")},
  }


def paired_search(doc_a: Any, doc_b: Any) -> dict | None:
  """Per-kernel paired test of log(speedup_a) - log(speedup_b) on the common kernels; plus wall-time paired ratio."""
  A, B = _kernels(doc_a), _kernels(doc_b)
  ks = sorted(set(A) & set(B))
  d = [math.log(A[k]["speedup_vs_heuristic"]) - math.log(B[k]["speedup_vs_heuristic"]) for k in ks
       if fin(A[k].get("speedup_vs_heuristic")) and fin(B[k].get("speedup_vs_heuristic")) and A[k]["speedup_vs_heuristic"] > 0 and B[k]["speedup_vs_heuristic"] > 0]
  w = [math.log(A[k]["method_wall_s"]) - math.log(B[k]["method_wall_s"]) for k in ks
       if fin(A[k].get("method_wall_s")) and fin(B[k].get("method_wall_s")) and A[k]["method_wall_s"] > 0 and B[k]["method_wall_s"] > 0]
  if not d:
    return None
  return {"n_common": len(ks), "speedup": paired(d, log_ratio=True), "wall": paired(w, log_ratio=True)}


# ----------------------------------------------------------------------------------------------- H1 offline
def _per_kernel_h4(doc: Any, split: str) -> dict:
  sp = ((doc or {}).get("splits") or {}).get(split) or {}
  reg: dict[str, dict[int, float]] = {}
  for e in sp.get("rollout") or []:
    if fin(e.get("regret")):
      reg.setdefault(e["kernel_hash"], {})[int(e["horizon"])] = float(e["regret"])
  hmax = max((h for v in reg.values() for h in v), default=None)
  return {k: v[hmax] for k, v in reg.items() if hmax in v}


def _metric_block(m: Any) -> dict | None:
  if not isinstance(m, dict):
    return None
  return {k: m.get(k) for k in ("spearman", "rollout_regret", "valid_auroc", "mae", "n_kernels", "n_rows") if k in m}


def collect_h1_offline(R: Reader) -> dict:
  cells: dict[str, dict] = {}
  per_kernel: dict[str, dict[int, dict[str, dict]]] = {}
  ledger = R.json("runs/v21/causal/results/virgin_eval_ledger_v21_h1.json") or {}
  ledger_tc = R.json("runs/track_c/g4_f100/virgin_eval_ledger.json") or {}
  ledgered = {e.get("checkpoint_sha256") for L in (ledger, ledger_tc) for e in (L.get("entries") or []) if isinstance(e, dict)}
  for cell, role, base, is_ref in H1_CELLS:
    runs = []
    pat = f"{base}/sweep/{cell}_f1_s*" if is_ref else f"{base}/{cell}_f1_s*"
    for d in R.glob(pat):
      m = re.search(r"_s(\d+)$", d.name)
      if not m or not (d / "summary.json").is_file():
        continue
      seed = int(m.group(1))
      summ = R.json(d / "summary.json") or {}
      preds = R.json(d / f"eval_preds_{d.name}.json") or {}
      if is_ref:
        vdir = R.root / base / "final_eval" / d.name
        vev = R.json(vdir / f"virgin_eval_{d.name}.json")
        vpreds = R.json(vdir / f"eval_preds_virgin_{d.name}.json")
      else:
        vev = R.json(d / "virgin_eval.json") or R.json(d / f"virgin_eval_{d.name}.json")
        vpreds = R.json(d / f"eval_preds_virgin_{d.name}.json")
      cfg = (preds.get("config") or {})
      tr, mp = cfg.get("train") or {}, ((cfg.get("model") or {}).get("params") or {})
      diag = summ.get("diagnostics") or preds.get("diagnostics") or {}
      ck_sha = (vev or {}).get("checkpoint_sha256")
      prov = summ.get("provenance") or {}
      runs.append({
          "run": d.name, "seed": seed, "kind": (cfg.get("model") or {}).get("kind") or summ.get("kind"),
          "test_ood": _metric_block(summ.get("test_ood")), "virgin_ood": _metric_block((vev or {}).get("virgin_ood")),
          "val": _metric_block(summ.get("val")),
          "effective_rank": diag.get("effective_rank"), "invdyn_op_acc": diag.get("invdyn_op_acc"), "best_epoch": diag.get("best_epoch"),
          "hyper": {"seed": tr.get("seed"), "epochs": tr.get("epochs"), "lambda_sig": mp.get("lambda_sig"), "lambda_inv": mp.get("lambda_inv"),
                    "batch_size": tr.get("batch_size"), "lr": tr.get("lr"), "max_h": tr.get("max_h"), "select_metric": tr.get("select_metric"),
                    "backend_mode": (cfg.get("data") or {}).get("backend_mode"), "trainable_params": summ.get("trainable_params"),
                    "train_kernels": summ.get("train_kernels"), "rows": prov.get("rows"), "gpu_ids": prov.get("gpu_ids"),
                    "lance": prov.get("lance")},
          "checkpoint_sha256": ck_sha, "virgin_ledgered": (ck_sha in ledgered) if ck_sha else None,
      })
      pk = {"test_ood": _per_kernel_h4(preds, "test_ood"), "virgin_ood": _per_kernel_h4(vpreds, "virgin_ood")}
      per_kernel.setdefault(cell, {})[seed] = pk
      runs[-1]["n_kernels"] = {k: len(v) for k, v in pk.items()}
    runs.sort(key=lambda r: r["seed"])
    seeds = [r["seed"] for r in runs]
    agg: dict[str, Any] = {"effective_rank": qstat([r["effective_rank"] for r in runs]), "invdyn_op_acc": qstat([r["invdyn_op_acc"] for r in runs])}
    for split in ("test_ood", "virgin_ood", "val"):
      agg[split] = {m: qstat([(r[split] or {}).get(m) for r in runs]) for m in ("spearman", "rollout_regret", "valid_auroc")}
    cells[cell] = {"role": role, "source": base, "n_seeds": len(runs), "seeds": seeds,
                   "missing_seeds": [s for s in EXPECTED_SEEDS if s not in seeds], "runs": runs, "aggregate": agg}
  # hyper-parameter parity across all runs
  allruns = [(c, r) for c, v in cells.items() for r in v["runs"]]
  par = {
      "epochs": sorted({r["hyper"]["epochs"] for _, r in allruns if r["hyper"]["epochs"] is not None}),
      "lambda_sig_jepa_with_sigreg": sorted({r["hyper"]["lambda_sig"] for c, r in allruns if c in ("JEPA_scratch", "JEPA_noInvDyn") and r["hyper"]["lambda_sig"] is not None}),
      "lambda_sig_B2_SIGReg": sorted({r["hyper"]["lambda_sig"] for c, r in allruns if c == "B2_AB2_SIGReg" and r["hyper"]["lambda_sig"] is not None}),
      "lambda_sig_noSIGReg": sorted({r["hyper"]["lambda_sig"] for c, r in allruns if c == "JEPA_noSIGReg" and r["hyper"]["lambda_sig"] is not None}),
      "lambda_inv_jepa_with_invdyn": sorted({r["hyper"]["lambda_inv"] for c, r in allruns if c in ("JEPA_scratch", "JEPA_noSIGReg") and r["hyper"]["lambda_inv"] is not None}),
      "lambda_inv_noInvDyn": sorted({r["hyper"]["lambda_inv"] for c, r in allruns if c == "JEPA_noInvDyn" and r["hyper"]["lambda_inv"] is not None}),
      "backend_modes": sorted({r["hyper"]["backend_mode"] for _, r in allruns if r["hyper"]["backend_mode"]}),
      "rows_reported": sorted({r["hyper"]["rows"] for _, r in allruns if r["hyper"]["rows"] is not None}),
      "gpu_ids_reported": sorted({g for _, r in allruns for g in (r["hyper"]["gpu_ids"] or [])}),
      "train_kernels": sorted({r["hyper"]["train_kernels"] for _, r in allruns if r["hyper"]["train_kernels"] is not None}),
      "lr": sorted({r["hyper"]["lr"] for _, r in allruns if r["hyper"]["lr"] is not None}),
      "batch_size": sorted({r["hyper"]["batch_size"] for _, r in allruns if r["hyper"]["batch_size"] is not None}),
      "select_metric": sorted({r["hyper"]["select_metric"] for _, r in allruns if r["hyper"]["select_metric"]}),
  }
  par["ok"] = (len(par["epochs"]) == 1 and len(par["lambda_sig_jepa_with_sigreg"]) <= 1 and par["lambda_sig_jepa_with_sigreg"] == par["lambda_sig_B2_SIGReg"]
               and par["lambda_sig_noSIGReg"] in ([], [0.0]) and par["lambda_inv_noInvDyn"] in ([], [0.0]) and len(par["lambda_inv_jepa_with_invdyn"]) <= 1
               and len(par["rows_reported"]) <= 1 and len(par["gpu_ids_reported"]) <= 1 and len(par["backend_modes"]) <= 1 and len(par["lr"]) <= 1)
  # paired per-kernel regret@H_max: ablation - full on common seeds (positive => full JEPA has lower regret)
  pairs: dict[str, dict] = {}
  full = per_kernel.get(H1_FULL, {})
  for cell, _, _, _ in H1_CELLS:
    if cell == H1_FULL or cell not in per_kernel:
      continue
    common = sorted(set(per_kernel[cell]) & set(full))
    res = {"common_seeds": common}
    for split in ("test_ood", "virgin_ood"):
      a = [per_kernel[cell][s][split] for s in common]
      b = [full[s][split] for s in common]
      ks = sorted(set.intersection(*[set(x) for x in a + b])) if a and all(a) and all(b) else []
      diffs = [float(np.mean([x[k] for x in a])) - float(np.mean([x[k] for x in b])) for k in ks]
      res[split] = paired(diffs)
    pairs[cell] = res
  return {"cells": cells, "parity": par, "paired_vs_full": pairs, "full_cell": H1_FULL,
          "definitions": {"rollout_regret": "mean over kernels of regret at the largest scored horizon (H=4) from eval_preds splits.<split>.rollout",
                          "paired_vs_full": "per-kernel regret@H4 (seed-mean over seeds common to both cells): ablation - full; positive => full JEPA better",
                          "aggregate": "median + IQR (linear quartiles) over seeds"}}


# ----------------------------------------------------------------------------------------------- H1 live
def collect_h1_live(R: Reader, offline: dict) -> dict:
  sha_by_run = {r["run"]: r["checkpoint_sha256"] for c in offline["cells"].values() for r in c["runs"]}
  gpus = {}
  for g, name, sm in LIVE_GPUS:
    docs, cells = {}, {}
    for key, label, tmpl, sig, wm in LIVE_CELLS:
      doc = R.json(tmpl.format(g=g))
      if doc is None:
        cells[key] = {"label": label, "present": False, "file": tmpl.format(g=g)}
        continue
      docs[key] = doc
      st = search_stats(doc)
      ck = doc.get("checkpoint_name")
      cells[key] = {"label": label, "present": True, "file": tmpl.format(g=g), "sigreg": sig, "world_model": wm, **st,
                    "checkpoint_matches_offline_seed": (sha_by_run.get(ck) == doc.get("checkpoint_sha256")) if ck in sha_by_run else None}
    full = docs.get("JEPA_AB2")
    pairs = {k: paired_search(full, docs[k]) for k in docs if k != "JEPA_AB2"} if full else {}
    fac = None
    need = ("JEPA_AB2", "JEPA_noSIGReg", "B2_SIGReg", "B2_scratch")
    if all(k in docs for k in need):
      L = {k: math.log(cells[k]["gmean_speedup"]) for k in need}
      fac = {"cells_log_gmean": L,
             "sigreg_effect_within_jepa": math.exp(L["JEPA_AB2"] - L["JEPA_noSIGReg"]),
             "sigreg_effect_within_b2": math.exp(L["B2_SIGReg"] - L["B2_scratch"]),
             "world_model_effect_with_sigreg": math.exp(L["JEPA_AB2"] - L["B2_SIGReg"]),
             "world_model_effect_without_sigreg": math.exp(L["JEPA_noSIGReg"] - L["B2_scratch"]),
             "interaction_log": (L["JEPA_AB2"] - L["JEPA_noSIGReg"]) - (L["B2_SIGReg"] - L["B2_scratch"])}
    gpu_name = None
    cs = R.json(f"runs/v21/live_transfer/{g}/colab_summary_v21_live_{g}.json")
    if isinstance(cs, dict):
      gpu_name = (cs.get("gpu") or {}).get("name")
      persistence = (cs.get("gpu") or {}).get("persistence_mode")
    else:
      persistence = None
    gpus[g] = {"name": name, "sm": sm, "gpu_name": gpu_name, "persistence_mode": persistence, "cells": cells,
               "paired_full_vs": pairs, "factorial_2x2": fac, "n_present": sum(c["present"] for c in cells.values())}
  # T4 note
  t4c = R.json("runs/v21/live_transfer/t4/beam4_cache_t4.json")
  t4 = None
  if isinstance(t4c, dict):
    vals = [v for v in t4c.values() if isinstance(v, dict)]
    drift = [v for v in vals if "clock_drift" in str(v.get("reason"))]
    dpcts = [float(m.group(1)) for v in drift for m in [re.search(r"clock_drift:([0-9.]+)%", str(v.get("reason")))] if m]
    t4 = {"beam4_reference_entries": len(vals), "expected": cells_len(gpus), "n_valid": sum(bool(v.get("valid")) for v in vals),
          "n_clock_drift_gt3pct": len(drift), "max_drift_pct": max(dpcts) if dpcts else None, "min_drift_pct": min(dpcts) if dpcts else None,
          "search_bench_files": [R.rel(p) for p in R.glob("runs/v21/live_transfer/t4/search_bench_*.json")],
          "note": "Colab T4 (sm_75, persistence_mode=Disabled): the BEAM=4 reference phase stopped after the entries below; the passive-clock "
                  "drift gate (>3 %) rejected nearly all of them, so no T4 live-transfer speedup is claimed."}
  h100_logs = R.glob("runs/v21/tier2_e2e/h100/*.log")
  n503 = 0
  for p in h100_logs:
    t = R.text(p) or ""
    n503 += 1 if re.search(r"HTTP 503", t) else 0
  h100 = {"n_attempt_logs": len(h100_logs), "n_http_503": n503,
          "note": "Colab H100 (sm_90) allocation returned HTTP 503 on every attempt; no H100 numbers exist."}
  return {"gpus": gpus, "t4": t4, "h100": h100,
          "definitions": {"gmean_speedup": "geomean over the 60 OOD kernels of speedup_vs_heuristic (fallbacks count as their measured speedup)",
                          "pct_of_beam4": "100 * geomean(beam4_best_us / method_best_us) over BEAM=4-valid kernels",
                          "wall_pct": "100 * sum(method_wall_s) / sum(beam4_wall_s)",
                          "bad_rate": "timed candidates with a finite time and no numerical failure that are slower than heuristic / all such num-ok timed candidates (Gate-3 audit definition)",
                          "paired": "per-kernel log(speedup_full) - log(speedup_ablation); bootstrap 10k (seed 0) + Wilcoxon signed-rank"}}


def cells_len(gpus: dict) -> int | None:
  ns = [c.get("n") for g in gpus.values() for c in g["cells"].values() if c.get("present")]
  return max(ns) if ns else None


# ----------------------------------------------------------------------------------------------- H2
def collect_h2(R: Reader) -> dict:
  E = R.json("runs/v21/h2_ensemble/ensemble_uncertainty.json")
  offline = None
  if isinstance(E, dict):
    offline = {"ensemble_size": E.get("ensemble_size"), "n_boot": E.get("n_boot"), "leakage_audit": E.get("leakage_audit"),
               "checkpoints": {k: (v or {}).get("sha256") for k, v in (E.get("checkpoints") or {}).items()},
               "inference_wall_s": E.get("inference_wall_s"), "splits": {}}
    for split in ("test_ood", "virgin_ood", "val"):
      S = (E.get("splits") or {}).get(split)
      if not S:
        continue
      sig = {}
      for name, v in (S.get("signals") or {}).items():
        sig[name] = {k: v.get(k) for k in ("system", "cost_multiplier", "aurc", "aurc_random", "aurc_oracle", "rel_gain_vs_random", "gain_ci95",
                                           "p_boot_gain", "regret_eliminated_at_80", "regret_eliminated_at_80_ci95", "regret_eliminated_at_80_random")}
        sp = v.get("spearman_signal_regret")
        sig[name]["spearman_signal_regret"] = sp.get("rho") if isinstance(sp, dict) else sp
      orth = {k: ({"rho": v.get("rho"), "p": v.get("p"), "n": v.get("n")} if isinstance(v, dict) else v) for k, v in (S.get("orthogonality_spearman") or {}).items()}
      rhos = [o["rho"] for o in orth.values() if isinstance(o, dict) and fin(o.get("rho"))]
      pc = {}
      for name, v in (S.get("paired_comparisons") or {}).items():
        pc[name] = {k: v.get(k) for k in v if not isinstance(v.get(k), (list, dict)) or k.endswith("ci95") or k in ("wilcoxon",)}
      offline["splits"][split] = {"n_kernels": S.get("n_kernels_eval"), "systems": {k: {kk: vv for kk, vv in v.items() if not isinstance(vv, (list, dict))}
                                                                                     for k, v in (S.get("systems") or {}).items()},
                                  "signals": sig, "key_signals": [s for s in H2_KEY_SIGNALS if s in sig],
                                  "orthogonality": orth, "orthogonality_rho_range": [min(rhos), max(rhos)] if rhos else None,
                                  "paired_comparisons": pc}
  # live
  runs = []
  docs = {}
  for rel_path, label in H2_V2_REFS:
    d = R.json(rel_path)
    if d is not None:
      docs[label] = d
      runs.append({"label": label, "file": rel_path, "group": "v1/v2 reference", **search_stats(d)})
  for p in R.glob("runs/v21/h2_live/search_bench_*.json"):
    d = R.json(p)
    st = search_stats(d)
    if st is None:
      continue
    s = st["selective"]
    if s["ensemble_m"]:
      lab = f"B2 deep ensemble x{s['ensemble_m']} K=4" + (f" expand_k q{s['q_val']:.2f}" if s["mode"] == "expand_k" and fin(s["q_val"]) else "")
    elif s["mode"] == "escalate_beam4":
      lab = {"per_step": "escalate_beam4 per-step div/H", "matched_h": f"escalate_beam4 matched-horizon {s['h_scaling']}"}.get(s["norm"], f"escalate_beam4 {s['norm']}")
      lab += f" q{s['q_val']:.2f}" if fin(s["q_val"]) else ""
    else:
      lab = st["method"]
    docs[lab] = d
    runs.append({"label": lab, "file": R.rel(p), "group": "v2.1 H2 live", **st})
  # escalation sweep (escalate_beam4, q0.90): raw div (v2) -> matched-horizon sqrt -> linear -> per-step
  esc = []
  for r in runs:
    s = r["selective"]
    if s["mode"] == "escalate_beam4" and fin(s["q_val"]) and abs(s["q_val"] - 0.9) < 1e-9 and r["selective"]["ensemble_m"] is None and r["mode"] == "encoder_score":
      order = {"none": 0, "matched_h": 1, "per_step": 3}.get(s["norm"] or "none", 2) + (0.5 if s["h_scaling"] == "linear" else 0)
      esc.append((order, {"label": r["label"], "norm": s["norm"] or "none", "h_scaling": s["h_scaling"] or "none", "tau_val": s["tau_val"],
                          "val_abstain_rate": s["val_abstain_rate"], "n": r["n"], "n_escalated": r["n_escalated"],
                          "escalation_rate": r["n_escalated"] / r["n"] if r["n"] else None, "wall_pct": r["wall_pct"], "gmean_speedup": r["gmean_speedup"],
                          "pct_of_beam4": r["pct_of_beam4"]}))
  esc = [e for _, e in sorted(esc, key=lambda t: t[0])]
  pairs = {}
  def pp(a, b):
    if a in docs and b in docs:
      pairs[f"{a} vs {b}"] = paired_search(docs[a], docs[b])
  per = next((r["label"] for r in runs if r["selective"]["norm"] == "per_step"), None)
  ens_exp = next((r["label"] for r in runs if r["selective"]["ensemble_m"] and r["selective"]["mode"] == "expand_k" and fin(r["selective"]["q_val"]) and abs(r["selective"]["q_val"] - 0.9) < 1e-9), None)
  ens_k4 = next((r["label"] for r in runs if r["selective"]["ensemble_m"] and r["selective"]["mode"] in (None, "none")), None)
  for a, b in ((per, "Selective-JEPA expand_k q0.90 (v2)"), (per, "JEPA_AB2 K=4 (v1)"), (per, "Selective-JEPA escalate_beam4 q0.90 raw div (v2)"),
               ("Selective-JEPA expand_k q0.90 (v2)", ens_exp), ("JEPA_AB2 K=4 (v1)", ens_k4), (ens_k4, "B2_AB2 K=4 (v1)")):
    if a and b:
      pp(a, b)
  return {"offline": offline, "live": {"runs": runs, "escalation_sweep": esc, "paired": pairs,
                                       "definitions": {"ens_score_s": "sum over kernels of wall seconds spent scoring candidates with the 5 ensemble members",
                                                       "escalation_rate": "n_escalated / n (kernels routed to BEAM=4 or expand_k)"}}}


# ----------------------------------------------------------------------------------------------- H3
def collect_h3(R: Reader) -> dict:
  b1 = []
  ref = R.json("runs/phase2/search_ab2/search_bench_jepa_ab2_encoder_k4_cal.json")
  refb2 = R.json("runs/phase2/search_ab2/search_bench_supervised_ab2_encoder_k4_cal.json")
  for p in R.glob("runs/v21/b1_live/search_bench_*.json"):
    d = R.json(p)
    st = search_stats(d)
    if st:
      b1.append({"label": st["method"], "file": R.rel(p), **st, "paired_vs_jepa_k4": paired_search(ref, d) if ref else None,
                 "paired_vs_b2_k4": paired_search(refb2, d) if refb2 else None})
  s, r = R.json(H3_STOCK_CACHE), R.json(H3_R3_CACHE)
  closure = None
  if isinstance(s, dict) and isinstance(r, dict):
    ks = sorted(k for k in set(s) & set(r) if isinstance(s[k], dict) and isinstance(r[k], dict) and fin(s[k].get("heuristic_us")) and fin(r[k].get("heuristic_us")))
    heur = [s[k]["heuristic_us"] / r[k]["heuristic_us"] for k in ks]
    r3h = gmean(heur)
    def b4(c, valid_only):
      return [c[k]["heuristic_us"] / c[k]["us"] for k in ks if fin(c[k].get("us")) and c[k]["us"] > 0 and (c[k].get("valid") or not valid_only)]
    sb_v, sb_a = gmean(b4(s, True)), gmean(b4(s, False))
    rb_v, rb_a = gmean(b4(r, True)), gmean(b4(r, False))
    inval = lambda c: [{"kernel": k[:12], "reason": c[k].get("reason"), "ratio": c[k]["heuristic_us"] / c[k]["us"] if fin(c[k].get("us")) and c[k]["us"] > 0 else None}
                       for k in ks if not c[k].get("valid")]
    runs = []
    for p in R.glob("runs/v21/h3_rsi_closure/search_bench_*.json"):
      d = R.json(p)
      st = search_stats(d)
      if not st:
        continue
      K = _kernels(d)
      direct = gmean([s[k]["heuristic_us"] / K[k]["method_best_us"] for k in ks if k in K and fin(K[k].get("method_best_us")) and K[k]["method_best_us"] > 0])
      runs.append({"label": st["method"], "file": R.rel(p), **st, "compounded_vs_stock_product": r3h * st["gmean_speedup"] if r3h and st["gmean_speedup"] else None,
                   "compounded_vs_stock_direct": direct})
    stock_refs = []
    for rel_path, label in H3_STOCK_REFS:
      d = R.json(rel_path)
      if d is not None:
        stock_refs.append({"label": label, "file": rel_path, **search_stats(d)})
    closure = {"n": len(ks), "r3_heuristic_gmean_vs_stock": r3h, "r3_heuristic_stats": gstat(heur),
               "n_r3_faster": sum(x > 1.0 for x in heur), "n_r3_slower": sum(x < 1.0 for x in heur),
               "stock_beam4": {"valid_only": {"gmean": sb_v, "n": len(b4(s, True))}, "all_rows": {"gmean": sb_a, "n": len(b4(s, False))}, "invalid": inval(s)},
               "r3_beam4_headroom": {"valid_only": {"gmean": rb_v, "n": len(b4(r, True))}, "all_rows": {"gmean": rb_a, "n": len(b4(r, False))}, "invalid": inval(r)},
               "absorbed_log_fraction": {"valid_only": math.log(r3h) / math.log(sb_v) if r3h and sb_v and sb_v > 1 else None,
                                         "all_rows": math.log(r3h) / math.log(sb_a) if r3h and sb_a and sb_a > 1 else None},
               "search_runs": runs, "stock_references": stock_refs,
               "definitions": {"absorbed_log_fraction": "log(geomean stock_heur/r3_heur) / log(geomean stock_heur/stock_BEAM4)",
                               "valid_only": "BEAM=4 rows that passed the numerics gate (primary, anti-cheat compliant)",
                               "all_rows": "includes BEAM=4 rows whose schedule failed the numerics gate (reported for comparability only)",
                               "compounded_vs_stock_product": "r3 heuristic geomean x search geomean vs r3 heuristic",
                               "compounded_vs_stock_direct": "geomean(stock heuristic_us from the stock BEAM cache / method_best_us), different heuristic timing sessions"}}
  return {"b1_live": b1, "rsi_closure": closure}


# ----------------------------------------------------------------------------------------------- H4
def _rows(doc: Any) -> list[dict]:
  return [r for r in (doc or {}).get("rows") or [] if isinstance(r, dict) and r.get("workload")]


def _e2e_rows(doc: Any) -> dict:
  out = {}
  raw = (doc or {}).get("raw") or {}
  for r in _rows(doc):
    key = f"{r['workload']}:{r['dtype']}"
    num = (raw.get(key) or {}).get("numerics") or {}
    outs = []
    for seed, lst in sorted((num.get("per_seed") or {}).items()):
      for i, o in enumerate(lst or []):
        outs.append({"seed": seed, "index": i, "dtype": o.get("dtype"), "shape": o.get("shape"), "max_abs_err": o.get("max_abs_err"),
                     "rel_err": o.get("rel_err"), "ok": o.get("ok"), "atol": o.get("atol"), "rtol": o.get("rtol")})
    f32_bad = [o["rel_err"] for o in outs if o["dtype"] == "f32" and o["ok"] is False and fin(o["rel_err"])]
    half_ok = [o for o in outs if o["dtype"] in ("bf16", "f16")]
    out[key] = {"workload": r["workload"], "dtype": r["dtype"], "speedup": r.get("speedup_x"), "valid": bool(r.get("valid")),
                "allclose": r.get("allclose"), "dtype_match": r.get("dtype_match"), "jit_bitexact": r.get("jit_bitexact"),
                "drift_rejected": r.get("drift_rejected"), "step_ms_base": r.get("step_ms_base"), "step_ms_patch": r.get("step_ms_patch"),
                "step_iqr_base": r.get("step_iqr_base"), "step_iqr_patch": r.get("step_iqr_patch"), "max_output_err": r.get("max_output_err"),
                "status": r.get("status"), "skip_reason": r.get("skip_reason"),
                "numerics_note": None if r.get("allclose") is not False else {
                    "f32_outputs_failing_rel_err_range": [min(f32_bad), max(f32_bad)] if f32_bad else None,
                    "f32_tolerance": (((doc or {}).get("tolerances") or {}).get("f32")),
                    "half_outputs_all_ok": all(o["ok"] for o in half_ok) if half_ok else None,
                    "half_outputs_max_rel_err": max((o["rel_err"] for o in half_ok if fin(o["rel_err"])), default=None),
                    "outputs": outs}}
  return out


def _e2e_summary(rows: dict) -> dict:
  v = [x["speedup"] for x in rows.values() if x["valid"] and fin(x["speedup"])]
  return {"n_rows": len(rows), "n_valid": len(v), "gmean_valid": gmean(v), "gmean_all_measured": gmean([x["speedup"] for x in rows.values() if fin(x["speedup"])])}


def _upstream(doc: Any) -> dict | None:
  suites = (doc or {}).get("suites")
  if suites is None:
    return None
  fids = sorted({f if isinstance(f, str) else (f or {}).get("id") for s in suites for f in (s.get("failed_ids") or [])} - {None})
  return {"passed": sum(int(s.get("passed") or 0) for s in suites), "tests": sum(int(s.get("tests") or 0) for s in suites),
          "skipped": sum(int(s.get("skipped") or 0) for s in suites), "failures": sum(int(s.get("failures") or 0) + int(s.get("errors") or 0) for s in suites),
          "n_suites": len(suites), "failed_ids": fids}


def _new_failures(patch: dict | None, master: dict | None) -> list[str] | None:
  if not patch or not master:
    return None
  return sorted(set(patch["failed_ids"]) - set(master["failed_ids"]))


def _fp64_verdicts(R: Reader) -> dict:
  out = {}
  for pat in TC_FP64_GLOBS:
    for p in R.glob(pat):
      d = R.json(p)
      for r in (d or {}).get("results") or []:
        if isinstance(r, dict) and r.get("kernel_hash"):
          out.setdefault(r["kernel_hash"], []).append({"verdict": r.get("verdict"), "tc_closer_to_fp64": r.get("tc_closer_to_fp64"), "file": R.rel(p)})
  return out


def summarize_verify(doc: Any, fname: str, fp64: dict, baseline_cache: dict | None) -> dict | None:
  if not isinstance(doc, dict):
    return None
  g = doc.get("gates") or {}
  ns, op = g.get("numerical_5seed") or {}, g.get("ood_perf") or {}
  fails = [f.get("kernel_hash") for f in ns.get("failures") or [] if isinstance(f, dict)]
  inv = list(op.get("invalid_kernels") or [])
  base_inv = {}
  for h in inv:
    e = (baseline_cache or {}).get(h)
    if isinstance(e, dict) and not e.get("valid"):
      base_inv[h] = e.get("reason")
  inv_stock = [h for h in inv if h in base_inv]  # master's own schedule fails numerics: invalid whatever the patch does
  inv_patch = [h for h in inv if h not in base_inv and h in fails]
  inv_other = [h for h in inv if h not in base_inv and h not in fails]
  audited = lambda hs: [h for h in hs if any(v["verdict"] == "benign_rounding" for v in fp64.get(h, []))]
  pk = [p for p in op.get("per_kernel") or [] if isinstance(p, dict) and p.get("valid") and fin(p.get("speedup"))]
  changed = [p for p in pk if p.get("base_opts") != p.get("patch_opts")]
  unchanged = [p for p in pk if p.get("base_opts") == p.get("patch_opts")]
  worst = lambda L: sorted(({"kernel": p["kernel_hash"][:12], "family": p.get("model_family"), "speedup": p["speedup"]} for p in L), key=lambda x: x["speedup"])[:5]
  fam_fail = sorted({f.get("kernel_hash")[:12] for f in ns.get("failures") or [] if isinstance(f, dict) and f.get("kernel_hash")})
  return {
      "file": fname, "branch": doc.get("branch"), "patch_git_sha": doc.get("patch_git_sha"), "stage": doc.get("stage"),
      "patch_accepted": doc.get("patch_accepted"), "short_circuited": any("short-circuit" in str(x) for x in doc.get("fail_reasons") or []),
      "fail_reasons": doc.get("fail_reasons"), "n_stage_kernels": doc.get("n_stage_kernels"), "n_changed_schedules": doc.get("n_changed_schedules"),
      "leakage_check": doc.get("leakage_check"), "splits_sha256_integrity": doc.get("splits_sha256_integrity"),
      "gates_passed": {k: (v or {}).get("passed") for k, v in g.items()},
      "numerics": {"n_checked": ns.get("n_kernels"), "n_expected": ns.get("n_expected"), "n_failures": len(fails), "failures": fam_fail,
                   "n_failures_in_stock_baseline_invalid": sum(h in base_inv for h in fails),
                   "n_failures_not_fp64_audited": sum(1 for h in fails if h not in fp64),
                   "max_err": ns.get("max_err_overall"), "n_tc_used": ns.get("n_tc_used"),
                   "failures_fp64_benign": len(audited(fails)), "failures_fp64_benign_hashes": [h[:12] for h in audited(fails)]},
      "ood_perf": None if not op.get("per_kernel") else {
          "n_valid": op.get("n_kernels"), "n_expected": op.get("n_expected"), "geomean": op.get("geomean_speedup"), "ci95": op.get("ci95"),
          "wilcoxon_p": (op.get("wilcoxon") or {}).get("p"), "frac_improved": op.get("frac_improved"), "frac_regressed": op.get("frac_regressed"),
          "per_family": op.get("per_family"),
          "invalid": {"n": len(inv), "patch_tc_numerics": len(inv_patch), "stock_baseline_numerics": len(inv_stock), "other": len(inv_other),
                      "patch_tc_numerics_fp64_benign": len(audited(inv_patch)), "stock_baseline_numerics_fp64_benign": len(audited(inv_stock)),
                      "stock_baseline_hashes": [h[:12] for h in inv_stock], "stock_baseline_fp64_audited": [h[:12] for h in audited(inv_stock)],
                      "stock_baseline_reasons": sorted({str(base_inv[h]) for h in inv_stock})},
          "n_valid_changed": len(changed), "n_valid_unchanged": len(unchanged),
          "worst_changed": worst(changed), "worst_unchanged": worst(unchanged),
          "gmean_changed": gmean([p["speedup"] for p in changed]),
          "n_changed_regressed_lt1": sum(p["speedup"] < 1.0 for p in changed)},
  }


def collect_h4(R: Reader) -> dict:
  pm = R.json("runs/v21/tier2_patches/patches_manifest.json") or {}
  fix = R.json("runs/v21/h4_pr1_fix_manifest.json") or {}
  code = R.json("runs/v21/h4_code_manifest.json") or {}
  patches = {}
  for name in PATCH_ORDER:
    p = (pm.get("patches") or {}).get(name) or {}
    b = ((code.get("branches") or {}).get(name)) or {}
    m = re.search(r"(\d+) insertions?\(\+\)", str(p.get("diffstat") or "")), re.search(r"(\d+) deletions?\(-\)", str(p.get("diffstat") or ""))
    patches[name] = {"branch": p.get("branch"), "head_sha": p.get("head_sha"), "files": p.get("files"), "insertions": int(m[0].group(1)) if m[0] else None,
                     "deletions": int(m[1].group(1)) if m[1] else None, "patch_sha256": p.get("patch_sha256"), "diff_sha256": p.get("diff_sha256"),
                     "checks": p.get("checks") or b.get("checks"), "predicate_src": p.get("predicate_src") or b.get("predicate_src"),
                     "ext_tc": p.get("ext_tc") or b.get("ext_tc"), "apply_check_ok": ((p.get("apply_check") or {}).get("ok"))}
  t1 = fix.get("task1_pr1_gemm_hijack") or {}
  pr1fix = {"old_sha": (((fix.get("branches") or {}).get("rsi/pr1-coalesced-group-reduce")) or {}).get("old_sha"),
            "new_sha": (((fix.get("branches") or {}).get("rsi/pr1-coalesced-group-reduce")) or {}).get("new_sha"),
            "combined_old_sha": (((fix.get("branches") or {}).get("rsi/v21-r3-cap-guarded")) or {}).get("old_sha"),
            "combined_new_sha": (((fix.get("branches") or {}).get("rsi/v21-r3-cap-guarded")) or {}).get("new_sha"),
            "guard_code": ((t1.get("fix") or {}).get("code") or "").split("  #")[0].strip() or None,
            "guard_meaning": (t1.get("fix") or {}).get("meaning"), "root_cause": t1.get("root_cause"),
            "bf16_hcq_note": ((fix.get("task2_real_model_bench") or {}).get("resnet18_train_bf16_hang") or {}).get("fix"),
            "caveats": fix.get("failures_or_caveats")}
  # 5060 Ti real-model E2E
  e2e = {}
  for name in PATCH_ORDER:
    d = R.json(f"runs/v21/real_model_e2e/real_e2e_{name}_cuda.json")
    if d is None:
      continue
    rows = _e2e_rows(d)
    e2e[name] = {"rows": rows, **_e2e_summary(rows), "hygiene": {k: (d.get("hygiene") or {}).get(k) for k in ("repeats", "warmup", "l2_scrub_bytes", "drift_reject_pct", "train_steps")},
                 "tolerances": d.get("tolerances")}
  syn = {}
  for item in sorted({k for v in e2e.values() for k in v["rows"]}):
    at = [e2e[n]["rows"].get(item, {}).get("speedup") for n in PATCH_ORDER[:3] if n in e2e]
    comb = (e2e.get(COMBINED) or {}).get("rows", {}).get(item, {}).get("speedup")
    if len(at) == 3 and all(fin(x) for x in at) and fin(comb):
      prod = at[0] * at[1] * at[2]
      syn[item] = {"pr1": at[0], "pr2": at[1], "pr3": at[2], "atomic_product": prod, "combined": comb, "combined_over_product": comb / prod}
  # T4
  t4 = {}
  for tag in ("t4", "t4_final"):
    base = f"runs/v21/tier2_e2e/{tag}"
    br = {}
    for p in R.glob(f"{base}/e2e_real_*_{tag}.json"):
      m = re.match(rf"e2e_real_(.+)_(fp16|fp32|bf16)_{tag}\.json$", p.name)
      if not m:
        continue
      rows = _e2e_rows(R.json(p))
      br.setdefault(m.group(1), {})[m.group(2)] = {"rows": rows, **_e2e_summary(rows)}
    ups = {}
    for p in R.glob(f"{base}/upstream_tests_*_{tag}.json"):
      m = re.match(rf"upstream_tests_(.+)_{tag}\.json$", p.name)
      if m:
        ups[m.group(1)] = _upstream(R.json(p))
    t4[tag] = {"real_model": br, "upstream": ups, "new_failures_vs_master": _new_failures(ups.get(COMBINED), ups.get("master"))}
  pre = (((t4.get("t4") or {}).get("real_model") or {}).get(COMBINED) or {}).get("fp32", {}).get("rows", {})
  post = (((t4.get("t4_final") or {}).get("real_model") or {}).get(COMBINED) or {}).get("fp32", {}).get("rows", {})
  t4_fix = {k: {"pre_fix": pre[k]["speedup"], "pre_valid": pre[k]["valid"], "post_fix": post[k]["speedup"], "post_valid": post[k]["valid"]}
            for k in sorted(set(pre) & set(post))}
  # Metal
  me = R.json("runs/v21/metal/metal_e2e_v21_cap_guarded_final.json")
  mu = R.json("runs/v21/metal/metal_upstream_tests_v21_cap_guarded_final.json")
  metal = None
  if isinstance(me, dict):
    pp = {k: {kk: v.get(kk) for kk in ("rows", "valid", "geomean_speedup_valid", "total_step_speedup_valid", "bitexact_vs_base", "allclose_fail", "jit_bitexact_fail")}
          | {"n_faster": len(v.get("faster") or []), "n_slower": len(v.get("slower") or [])} for k, v in (me.get("per_patch") or {}).items()}
    ups = {}
    if isinstance(mu, dict):
      for tree, suites in (mu.get("results") or {}).items():
        ups[tree] = _upstream({"suites": suites})
    metal = {"device": me.get("device"), "tinygrad_sha": me.get("tinygrad_sha"), "workloads": me.get("workloads"), "dtypes": me.get("dtypes"),
             "repeats": (me.get("hygiene") or {}).get("repeats"), "seeds": (me.get("hygiene") or {}).get("seeds"), "per_patch": pp, "upstream": ups,
             "new_failures_vs_master": _new_failures(ups.get(COMBINED), ups.get("master"))}
  # 881-kernel OOD verification (dynamic: full881 -> fallback)
  fp64 = _fp64_verdicts(R)
  bc_doc = R.json("runs/tier2/baseline_heur_cache_full881.json") or {}
  bc = {}
  for cfg in (bc_doc.get("configs") or {}).values():
    bc.update((cfg or {}).get("entries") or {})
  final = {}
  for name in (COMBINED, "pr1-coalesced-group-reduce"):
    p = R.root / f"runs/v21/verify_final/verify_{name}_full881.json"
    d = R.json(p) if p.is_file() else None
    if d is not None:
      final[name] = summarize_verify(d, R.rel(p), fp64, bc)
  attempts = {}
  for p in R.glob("runs/v21/verify_final/verify_*_full_ood.json"):
    m = re.match(r"verify_(.+)_full_ood\.json$", p.name)
    attempts[m.group(1)] = summarize_verify(R.json(p), R.rel(p), fp64, bc)
  fb_doc = R.json(VERIFY_FALLBACK)
  fb = summarize_verify(fb_doc, VERIFY_FALLBACK, fp64, bc)
  primary = final.get(COMBINED)
  # are the patched schedules identical to the v2 Round-3 ones (so its exact-fp64 audits, keyed by kernel hash, apply verbatim)?
  fbk = {p["kernel_hash"]: p.get("patch_opts") for p in (((fb_doc or {}).get("gates") or {}).get("ood_perf") or {}).get("per_kernel") or [] if isinstance(p, dict)}
  for name, x in final.items():
    d = R.json(R.root / f"runs/v21/verify_final/verify_{name}_full881.json")
    pk = {p["kernel_hash"]: p.get("patch_opts") for p in (((d or {}).get("gates") or {}).get("ood_perf") or {}).get("per_kernel") or [] if isinstance(p, dict)}
    common = sorted(set(pk) & set(fbk))
    x["schedule_identity_vs_fallback"] = {"n_common": len(common), "n_identical": sum(pk[k] == fbk[k] for k in common)}
  verify = {"full881": final, "full881_present": sorted(final), "full881_missing": [n for n in (COMBINED, "pr1-coalesced-group-reduce") if n not in final],
            "short_circuited_attempts": attempts, "fallback_v2_r3": fb,
            "source_used": "full881" if primary else "fallback_v2_r3",
            "note": ("v2.1 full 881-kernel verification (--no-short-circuit) is on disk and used directly." if primary else
                     "verify_final/verify_*_full881.json not yet on disk: the 881-kernel breakdown below is the v2 Round-3 predecessor "
                     "(rsi/v2-r3-metal-safe, same TC/grouping rules minus the PR1 outer-product guard and the capability predicate); "
                     "the v2.1 full_ood attempts on disk short-circuited at the 5-seed numerics gate. Re-running this script ingests the "
                     "full881 files automatically.")}
  return {"patches": patches, "base_sha": pm.get("base_sha"), "pr1_fix": pr1fix, "real_model_5060ti": e2e, "synergy": syn, "t4": t4, "t4_prefix_vs_postfix_fp32": t4_fix,
          "metal": metal, "verify_881": verify}


# ----------------------------------------------------------------------------------------------- driver
def build_summary(root: Path = LAB_DEFAULT, tracker: Any = None) -> dict:
  R = Reader(root, tracker)
  off = collect_h1_offline(R)
  live = collect_h1_live(R, off)
  h2 = collect_h2(R)
  h3 = collect_h3(R)
  h4 = collect_h4(R)
  status = {
      "h1_offline_seeds": {c: v["n_seeds"] for c, v in off["cells"].items()},
      "h1_offline_missing_seeds": {c: v["missing_seeds"] for c, v in off["cells"].items() if v["missing_seeds"]},
      "h1_live_cells_present": {g: v["n_present"] for g, v in live["gpus"].items()},
      "h2_offline": h2["offline"] is not None, "h2_live_runs": len(h2["live"]["runs"]),
      "h3_b1_runs": len(h3["b1_live"]), "h3_closure": h3["rsi_closure"] is not None,
      "h4_verify_source": h4["verify_881"]["source_used"], "h4_full881_missing": h4["verify_881"]["full881_missing"],
  }
  return {"schema": SCHEMA, "generator": "src/eval/v21_summary.py", "status": status,
          "h1": {"offline": off, "live": live}, "h2": h2, "h3": h3, "h4": h4,
          "inputs": [{"path": k, "sha256": v} for k, v in sorted(R.files.items())], "missing_optional": sorted(R.missing)}


def _clean(o: Any) -> Any:
  if isinstance(o, float):
    return o if math.isfinite(o) else None
  if isinstance(o, dict):
    return {str(k): _clean(v) for k, v in o.items()}
  if isinstance(o, (list, tuple)):
    return [_clean(v) for v in o]
  return o


def dumps(summary: dict) -> str:
  return json.dumps(_clean(summary), indent=1, allow_nan=False) + "\n"


def main(argv: list[str] | None = None) -> int:
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument("--root", type=Path, default=LAB_DEFAULT)
  ap.add_argument("--out", type=Path, default=None, help="default: <root>/runs/v21/v21_consolidated_summary.json")
  a = ap.parse_args(argv)
  out = a.out or (a.root / "runs/v21/v21_consolidated_summary.json")
  s = build_summary(a.root)
  txt = dumps(s)
  out.parent.mkdir(parents=True, exist_ok=True)
  tmp = out.with_suffix(out.suffix + ".tmp")
  tmp.write_text(txt, encoding="utf-8")
  tmp.replace(out)
  print(json.dumps({"out": str(out), "bytes": len(txt.encode()), "sha256": hashlib.sha256(txt.encode()).hexdigest(), "n_inputs": len(s["inputs"]),
                    "status": s["status"]}, indent=1))
  return 0


if __name__ == "__main__":
  sys.exit(main())
