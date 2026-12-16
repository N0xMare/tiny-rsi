#!/usr/bin/env python3
"""OOD significance tests for Gate 2 (Worker 4V, independent auditor). CPU-only: stdlib + numpy + scipy; never imports torch/tinygrad.

  CUDA_VISIBLE_DEVICES="" src/.venv/bin/python src/eval/stat_tests.py --splits src/data/splits.json \
      --preds B1=runs/phase2/lgbm/eval_preds_lgbm.json --preds B2=.../eval_preds_supervised.json \
      --preds C_encoder=.../eval_preds_jepa_encoder.json --preds C_latent_root=.../eval_preds_jepa_latent_root.json \
      --cf B2=.../counterfactual_offline_supervised.json --cf C_encoder=... --cf C_latent_root=... \
      [--search B2=search_bench_supervised_*.json --search C_encoder=...] --out stats.json

Every label starting with "C" is compared against every label starting with "B" (or use --pair C_x:B1). Only test_ood kernels
(verified against splits.json; any non-test_ood kernel aborts) are used; nothing is fit or tuned.
Sign convention: regret differences are C - B (NEGATIVE favours C); search differences are log(speedup_C) - log(speedup_B)
(POSITIVE favours C). Paired bootstrap: 10,000 resamples (seed 42) of kernel_hash clusters (each kernel = one cluster
carrying all of its rows/horizons), 95% percentile CI, two-sided p = min(1, 2 * min(P*(d<=0), P*(d>=0))) with +1 smoothing.
Wilcoxon signed-rank (scipy, zero_method="wilcox", two-sided) on the same per-kernel paired differences.
Top-K: sequential_top1_charged (and charged) per-kernel regrets from counterfactual_offline_*.json; models without a
counterfactual file (B1/LightGBM) get the budget-matched UNCALIBRATED top-K regret recomputed from their eval_preds rows
(identical definition to eval_modes.offline_counterfactual: K top-predicted rows timed, final = max(0, best valid true)).
"""
from __future__ import annotations
import argparse, json, math, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import wilcoxon

FAMILIES = ("llama", "whisper", "moe_synth")
HORIZONS = (1, 2, 3, 4)
KS = (2, 3, 4)

def kv(items):
  out = {}
  for s in items or []:
    k, v = s.split("=", 1); out[k] = Path(v)
  return out

def load_test_ood(splits_path):
  d = json.loads(Path(splits_path).read_text())
  return set(d["splits"]["test_ood"]), d["kernel_to_family"], {s: set(v) for s, v in d["splits"].items()}

def check_ood(khs, ood, label):
  bad = [k for k in khs if k not in ood]
  if bad: raise SystemExit(f"LEAKAGE GUARD: {label} contains {len(bad)} non-test_ood kernels (e.g. {bad[0]})")

def boot(d: np.ndarray, n_boot: int, seed: int) -> dict:
  d = np.asarray(d, np.float64); n = len(d)
  if n == 0: return {"n": 0}
  rng = np.random.default_rng(seed)
  means = d[rng.integers(0, n, size=(n_boot, n))].mean(1)
  lo, hi = np.percentile(means, [2.5, 97.5])
  p = min(1.0, 2 * min(((means <= 0).sum() + 1) / (n_boot + 1), ((means >= 0).sum() + 1) / (n_boot + 1)))
  try:
    nz = d[np.abs(d) > 1e-12]
    w = wilcoxon(d, zero_method="wilcox", alternative="two-sided") if len(nz) >= 1 else None
    wil = {"statistic": float(w.statistic), "p": float(w.pvalue)} if w is not None else {"statistic": None, "p": 1.0, "note": "all differences zero"}
  except ValueError as e: wil = {"statistic": None, "p": None, "note": str(e)}
  return {"n_kernels": n, "mean_diff": float(d.mean()), "median_diff": float(np.median(d)), "ci95": [float(lo), float(hi)],
          "p_bootstrap_two_sided": float(p), "n_neg": int((d < -1e-12).sum()), "n_pos": int((d > 1e-12).sum()),
          "n_tie": int((np.abs(d) <= 1e-12).sum()), "wilcoxon": wil}

def preds_regret(path, ood, k2f):
  """-> {kernel: {h: regret}}, {kernel: rows}, family map (test_ood only)."""
  d = json.loads(Path(path).read_text()); sp = d["splits"]["test_ood"]
  reg = defaultdict(dict)
  for e in sp["rollout"]: reg[e["kernel_hash"]][int(e["horizon"])] = float(e["regret"])
  rows = defaultdict(list)
  for r in sp["rows"]: rows[r["kernel_hash"]].append(r)
  check_ood(set(reg) | set(rows), ood, str(path))
  return dict(reg), dict(rows), {"model": d.get("model"), "mode": d.get("config", {}).get("mode"), "n_rows": len(sp["rows"]),
                                 "n_kernels": len(rows)}

def uncal_topk(rows, k):
  true = [r["true_log_speedup"] if r["true_valid"] and r["true_log_speedup"] is not None else float("nan") for r in rows]
  pred = np.array([r["pred_log_speedup"] for r in rows], np.float64)
  best = max([0.0] + [t for t in true if np.isfinite(t)])
  idx = [int(i) for i in np.argsort(-pred, kind="stable")][:k]
  return best - max([0.0] + [true[i] for i in idx if np.isfinite(true[i])])

def cf_regret(path, ood):
  d = json.loads(Path(path).read_text()); pk = d["splits"]["test_ood"]["per_kernel"]
  check_ood({r["kernel_hash"] for r in pk}, ood, str(path))
  out = {}
  for r in pk:
    out[r["kernel_hash"]] = {f"seq_top1_{arm}_K{k}": r["seq_top1"]["K"][str(k)][arm] for k in KS for arm in ("calibrated", "uncalibrated")}
    out[r["kernel_hash"]].update({f"charged_{arm}_K{k}": r["K"][str(k)][arm] for k in KS for arm in ("calibrated", "uncalibrated")})
  return out

def paired(a: dict, b: dict, fam: dict, n_boot, seed, families=True) -> dict:
  ks = sorted(set(a) & set(b))
  res = {"overall": boot(np.array([a[k] - b[k] for k in ks]), n_boot, seed), "n_only_a": len(set(a) - set(b)), "n_only_b": len(set(b) - set(a))}
  if families:
    res["per_family"] = {f: boot(np.array([a[k] - b[k] for k in ks if fam.get(k) == f]), n_boot, seed) for f in FAMILIES}
  return res

def main(argv=None):
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument("--splits", required=True); ap.add_argument("--preds", action="append", default=[])
  ap.add_argument("--cf", action="append", default=[]); ap.add_argument("--search", action="append", default=[])
  ap.add_argument("--pair", action="append", default=[], help="C_label:B_label (default: every C* x every B*)")
  ap.add_argument("--n-boot", type=int, default=10000); ap.add_argument("--seed", type=int, default=42)
  ap.add_argument("--out", default=None)
  a = ap.parse_args(argv)
  ood, k2f, sets = load_test_ood(a.splits)
  P, CF, S = kv(a.preds), kv(a.cf), kv(a.search)
  labels = sorted(set(P) | set(CF) | set(S))
  pairs = [tuple(p.split(":")) for p in a.pair] or [(c, b) for c in labels if c.startswith("C") for b in labels if b.startswith("B")]
  out = {"tool": "src/eval/stat_tests.py", "n_boot": a.n_boot, "seed": a.seed, "cluster": "kernel_hash",
         "sign": {"regret": "C - B (negative favours C)", "search": "log(speedup_C) - log(speedup_B) (positive favours C)"},
         "inputs": {"preds": {k: str(v) for k, v in P.items()}, "cf": {k: str(v) for k, v in CF.items()}, "search": {k: str(v) for k, v in S.items()}},
         "means": {}, "rollout_regret": {}, "topk": {}, "search": {}}
  R, ROWS = {}, {}
  for lab, p in P.items():
    reg, rows, info = preds_regret(p, ood, k2f); R[lab], ROWS[lab] = reg, rows
    out["means"][lab] = {**info, "mean_regret_H1_4": float(np.mean([np.mean([v[h] for h in HORIZONS if h in v]) for v in reg.values()])),
                         **{f"mean_regret_H{h}": float(np.mean([v[h] for v in reg.values() if h in v])) for h in HORIZONS},
                         "per_family_mean_regret_H1_4": {f: float(np.mean([np.mean(list(v.values())) for k, v in reg.items() if k2f.get(k) == f])) for f in FAMILIES}}
  TK = {lab: cf_regret(p, ood) for lab, p in CF.items()}
  for lab in P:            # recompute budget-matched uncalibrated top-K for models without a counterfactual file
    if lab not in TK: TK[lab] = {kh: {f"uncal_from_rows_K{k}": uncal_topk(rs, k) for k in KS} for kh, rs in ROWS[lab].items()}
  for lab, v in TK.items():
    for lab2 in [lab]:
      if lab in ROWS:
        for kh in v: v[kh].update({f"uncal_from_rows_K{k}": uncal_topk(ROWS[lab][kh], k) for k in KS if kh in ROWS[lab]})
    out["means"].setdefault(lab, {})["topk_mean"] = {m: float(np.mean([x[m] for x in v.values() if m in x])) for m in sorted(next(iter(v.values())))}
  for c, b in pairs:
    key = f"{c}-{b}"
    if c in R and b in R:
      tc, tb = {k: {r["transition_id"] for r in rs} for k, rs in ROWS[c].items()}, {k: {r["transition_id"] for r in rs} for k, rs in ROWS[b].items()}
      same = sum(tc[k] == tb.get(k) for k in tc)
      r = {"candidate_sets_identical_kernels": same, "n_kernels_c": len(tc), "n_kernels_b": len(tb)}
      mc = {k: np.mean([v[h] for h in HORIZONS if h in v]) for k, v in R[c].items()}
      mb = {k: np.mean([v[h] for h in HORIZONS if h in v]) for k, v in R[b].items()}
      r["H1_4"] = paired(mc, mb, k2f, a.n_boot, a.seed)
      for h in HORIZONS:
        r[f"H{h}"] = paired({k: v[h] for k, v in R[c].items() if h in v}, {k: v[h] for k, v in R[b].items() if h in v}, k2f, a.n_boot, a.seed)
      out["rollout_regret"][key] = r
    if c in TK and b in TK:
      r = {}
      for k in KS:
        cmp = [(f"seq_top1_calibrated_K{k}", f"seq_top1_calibrated_K{k}"), (f"seq_top1_uncalibrated_K{k}", f"seq_top1_uncalibrated_K{k}"),
               (f"charged_calibrated_K{k}", f"charged_calibrated_K{k}"), (f"uncal_from_rows_K{k}", f"uncal_from_rows_K{k}"),
               (f"seq_top1_calibrated_K{k}", f"uncal_from_rows_K{k}")]
        for mc_, mb_ in cmp:
          A = {kh: x[mc_] for kh, x in TK[c].items() if x.get(mc_) is not None}
          B = {kh: x[mb_] for kh, x in TK[b].items() if x.get(mb_) is not None}
          if A and B: r[f"{mc_}__vs__{mb_}"] = paired(A, B, k2f, a.n_boot, a.seed)
      out["topk"][key] = r
    if c in S and b in S:
      sc = {e["kernel_hash"]: e for e in json.loads(S[c].read_text())["kernels"]}
      sb = {e["kernel_hash"]: e for e in json.loads(S[b].read_text())["kernels"]}
      check_ood(set(sc) | set(sb), ood, key)
      A = {k: math.log(e["speedup_vs_heuristic"]) for k, e in sc.items()}; B = {k: math.log(e["speedup_vs_heuristic"]) for k, e in sb.items()}
      out["search"][key] = paired(A, B, k2f, a.n_boot, a.seed)
      out["search"][key]["geomean_speedup"] = {c: float(np.exp(np.mean(list(A.values())))), b: float(np.exp(np.mean(list(B.values()))))}
  for lab, p in S.items():   # every search run vs its own (cached, PARALLEL=20) BEAM=4 reference, same session heuristic
    ent = json.loads(p.read_text())["kernels"]
    A = {e["kernel_hash"]: math.log(e["speedup_vs_heuristic"]) for e in ent}
    B = {e["kernel_hash"]: math.log(e["heuristic_us"] / e["beam4_best_us"]) for e in ent if e.get("beam4_best_us")}
    out["search"][f"{lab}-BEAM4"] = paired(A, B, k2f, a.n_boot, a.seed)
  js = json.dumps(out, indent=1, allow_nan=False, default=float)
  if a.out: Path(a.out).parent.mkdir(parents=True, exist_ok=True); Path(a.out).write_text(js)
  return out

if __name__ == "__main__":
  o = main()
  for key, r in o["rollout_regret"].items():
    x = r["H1_4"]["overall"]; print(f"regret {key:28s} H1-4 d={x['mean_diff']:+.4f} CI[{x['ci95'][0]:+.4f},{x['ci95'][1]:+.4f}] p_boot={x['p_bootstrap_two_sided']:.4f} p_wil={x['wilcoxon']['p']}")
  for key, r in o["topk"].items():
    for m, v in r.items():
      if m.startswith("seq_top1_calibrated") or m.startswith("uncal"):
        x = v["overall"]; print(f"topk {key:22s} {m:58s} d={x['mean_diff']:+.4f} CI[{x['ci95'][0]:+.4f},{x['ci95'][1]:+.4f}] p_boot={x['p_bootstrap_two_sided']:.4f} p_wil={x['wilcoxon']['p']}")
  for key, r in o["search"].items():
    x = r["overall"]; print(f"search {key:40s} dlog={x['mean_diff']:+.4f} CI[{x['ci95'][0]:+.4f},{x['ci95'][1]:+.4f}] p_boot={x['p_bootstrap_two_sided']:.4f} p_wil={x['wilcoxon']['p']}")
