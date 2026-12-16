#!/usr/bin/env python3
"""Worker 7R -- Phase 2 live-search n=60 vs n=58 sensitivity audit. CPU only (numpy + scipy), never imports torch/tinygrad.

  cd src && CUDA_VISIBLE_DEVICES="" .venv/bin/python scripts/phase2_n58_sensitivity.py \
      --out runs/phase2/audit/phase2_n58_sensitivity.json

Definitions are identical to eval/benchmark_card.py (Gate-2 card) and eval/stat_tests.py (10k paired kernel-cluster bootstrap,
seed 42, percentile 95% CI, Wilcoxon signed-rank zero_method="wilcox"):
  s_m = heuristic_us / method_best_us (1.0 if the method result is not valid / num_err not finite; fallback = heuristic)
  s_b = heuristic_us / beam4_best_us  (BEAM=4 numerical failures were stored with beam4_best_us = heuristic_us -> 1.0x)
  geomean_speedup_vs_heur = exp(mean log s_m); pct_of_beam4 = 100 * geomean(s_m)/geomean(s_b)  (= speedup capture)
  wall_time_fraction = sum(method_wall_s)/sum(beam4_wall_s) (per-kernel median also reported)
  fast_p = #{valid and s_m >= p}/n, p in {1.0, 1.25, 1.5}
Bootstrap: the SAME resample index matrix (default_rng(42).integers(0, n, (10000, n))) is used for every statistic of a given n,
so every CI is a paired kernel-cluster bootstrap. Wilcoxon p-values test the per-kernel paired log differences against 0.
The 2 excluded kernels are identified from the data (beam4_valid == False in every search file), not hard-coded.
"""
from __future__ import annotations
import argparse, hashlib, json, math, sys, time
from pathlib import Path
import numpy as np
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]
SEARCH = {"C_AB2_enc": "runs/phase2/search_ab2/search_bench_jepa_ab2_encoder_k4_cal.json",
          "C_AB2_hyb": "runs/phase2/search_ab2/search_bench_jepa_ab2_hybrid_k4_cal.json",
          "C_AB2_lat": "runs/phase2/search_ab2/search_bench_jepa_ab2_latent_k4_cal.json",
          "B2_AB2": "runs/phase2/search_ab2/search_bench_supervised_ab2_encoder_k4_cal.json"}
PAIRS = [("C_AB2_enc", "B2_AB2"), ("C_AB2_hyb", "B2_AB2"), ("C_AB2_lat", "B2_AB2")]
PS = (1.0, 1.25, 1.5)
N_BOOT, SEED = 10000, 42


def sha(p: Path) -> str: return hashlib.sha256(p.read_bytes()).hexdigest()


def wil(d):
  d = np.asarray(d, np.float64)
  if not (np.abs(d) > 1e-12).any(): return {"statistic": None, "p": 1.0, "note": "all differences zero"}
  w = wilcoxon(d, zero_method="wilcox", alternative="two-sided")
  return {"statistic": float(w.statistic), "p": float(w.pvalue)}


def ci(x):
  lo, hi = np.percentile(np.asarray(x, np.float64), [2.5, 97.5]); return [float(lo), float(hi)]


def p_boot(means):  # identical to stat_tests.boot (two-sided, +1 smoothing)
  n = len(means)
  return float(min(1.0, 2 * min(((means <= 0).sum() + 1) / (n + 1), ((means >= 0).sum() + 1) / (n + 1))))


def recs_of(path: Path):
  out = {}
  for e in json.loads(path.read_text())["kernels"]:
    ok = bool(e.get("valid")) and e.get("num_err_max") is not None and math.isfinite(e["num_err_max"])
    sm = e["heuristic_us"] / e["method_best_us"] if ok else 1.0
    sb = e["heuristic_us"] / e["beam4_best_us"]
    out[e["kernel_hash"]] = {"fam": e["model_family"], "ok": ok, "sm": sm, "sb": sb, "wm": e["method_wall_s"], "wb": e["beam4_wall_s"],
                             "beam4_valid": bool(e.get("beam4_valid")), "beam4_reason": e.get("beam4_reason", ""),
                             "fallback": bool(e.get("fallback_heuristic"))}
  return out


def metrics(R: dict, ks: list, idx: np.ndarray) -> dict:
  lm = np.log([R[k]["sm"] for k in ks]); lb = np.log([R[k]["sb"] for k in ks])
  wm = np.array([R[k]["wm"] for k in ks]); wb = np.array([R[k]["wb"] for k in ks])
  ok = np.array([R[k]["ok"] for k in ks]); sm = np.exp(lm); d = lm - lb
  bm, bd = lm[idx].mean(1), d[idx].mean(1)
  bw = wm[idx].sum(1) / wb[idx].sum(1)
  out = {"n": len(ks), "n_valid": int(ok.sum()), "n_fallback_heuristic": int(sum(R[k]["fallback"] for k in ks)),
         "geomean_speedup_vs_heur": float(np.exp(lm.mean())), "geomean_speedup_vs_heur_ci95": [math.exp(v) for v in ci(bm)],
         "geomean_speedup_vs_heur_wilcoxon_vs_1x": wil(lm),
         "beam4_geomean_speedup_vs_heur": float(np.exp(lb.mean())),
         "pct_of_beam4": float(100 * np.exp(d.mean())), "pct_of_beam4_ci95": [100 * math.exp(v) for v in ci(bd)],
         "pct_of_beam4_p_bootstrap_vs_100pct": p_boot(bd), "pct_of_beam4_wilcoxon_vs_beam4": wil(d),
         "pct_of_beam4_per_kernel_median": float(100 * np.exp(np.median(d))),
         "wall_time_fraction": float(wm.sum() / wb.sum()), "wall_time_fraction_ci95": ci(bw),
         "wall_time_fraction_per_kernel_median": float(np.median(wm / wb)),
         "wall_time_wilcoxon_log_method_vs_beam4": wil(np.log(wm) - np.log(wb))}
  for p in PS:
    f = (ok & (sm >= p)).astype(np.float64)
    out[f"fast_{p}"] = float(f.mean()); out[f"fast_{p}_ci95"] = ci(f[idx].mean(1))
  out["per_family"] = {}
  for fam in ("llama", "whisper", "moe_synth"):
    fk = [k for k in ks if R[k]["fam"] == fam]
    fl, fd = np.log([R[k]["sm"] for k in fk]), np.log([R[k]["sm"] / R[k]["sb"] for k in fk])
    out["per_family"][fam] = {"n": len(fk), "geomean_speedup_vs_heur": float(np.exp(fl.mean())), "pct_of_beam4": float(100 * np.exp(fd.mean())),
                              **{f"fast_{p}": float(np.mean([R[k]["ok"] and R[k]["sm"] >= p for k in fk])) for p in PS}}
  return out


def paired_vs(RA, RB, ks, idx):
  d = np.array([math.log(RA[k]["sm"]) - math.log(RB[k]["sm"]) for k in ks]); bd = d[idx].mean(1)
  dw = np.array([math.log(RA[k]["wm"]) - math.log(RB[k]["wm"]) for k in ks]); bdw = dw[idx].mean(1)
  return {"n": len(ks), "sign": "log(s_A) - log(s_B), positive favours A; wall: log(wall_A) - log(wall_B), negative = A faster",
          "geomean_ratio_A_over_B": float(np.exp(d.mean())), "mean_dlog": float(d.mean()), "ci95_dlog": ci(bd),
          "geomean_ratio_ci95": [math.exp(v) for v in ci(bd)], "p_bootstrap_two_sided": p_boot(bd), "wilcoxon": wil(d),
          "n_pos": int((d > 1e-12).sum()), "n_neg": int((d < -1e-12).sum()), "n_tie": int((np.abs(d) <= 1e-12).sum()),
          "wall_mean_dlog": float(dw.mean()), "wall_ci95_dlog": ci(bdw), "wall_p_bootstrap": p_boot(bdw), "wall_wilcoxon": wil(dw)}


def main(argv=None):
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument("--out", default=str(ROOT / "runs/phase2/audit/phase2_n58_sensitivity.json"))
  ap.add_argument("--gate2-stats", default=str(ROOT / "runs/phase2/audit/final_gate2_stats.json"))
  ap.add_argument("--splits", default=str(ROOT / "data/splits.json"))
  a = ap.parse_args(argv)
  splits = json.loads(Path(a.splits).read_text()); ood = set(splits["splits"]["test_ood"])
  R = {lab: recs_of(ROOT / p) for lab, p in SEARCH.items()}
  ks60 = sorted(set.intersection(*[set(r) for r in R.values()]))
  assert len(ks60) == 60 and all(len(r) == 60 for r in R.values()), "expected identical 60-kernel sets"
  assert set(ks60) <= ood, "LEAKAGE GUARD: non-test_ood kernel in search files"
  bad = {lab: sorted(k for k in ks60 if not r[k]["beam4_valid"]) for lab, r in R.items()}
  excl = sorted(set.union(*[set(v) for v in bad.values()]))
  assert all(set(v) == set(excl) for v in bad.values()), f"BEAM=4-invalid sets differ across files: {bad}"
  ks58 = [k for k in ks60 if k not in excl]
  out = {"worker": "7R", "generated": time.strftime("%Y-%m-%dT%H:%M:%S"), "gpu_used": False,
         "tool": "src/scripts/phase2_n58_sensitivity.py",
         "definitions": __doc__.split("\n\n", 2)[1].strip() if "\n\n" in __doc__ else "",
         "n_boot": N_BOOT, "seed": SEED, "inputs": {lab: {"path": p, "sha256": sha(ROOT / p)} for lab, p in SEARCH.items()},
         "splits_sha256_file": sha(Path(a.splits)), "splits_sha256_integrity_field": splits.get("sha256_integrity"),
         "excluded_beam4_invalid_kernels": [], "variants": {}}
  b4cache = ROOT / "runs/phase2/search/beam4_cache_60.json"
  cache = json.loads(b4cache.read_text()) if b4cache.exists() else {}
  for k in excl:
    any_r = R["C_AB2_enc"][k]; c = cache.get(k, {})
    out["excluded_beam4_invalid_kernels"].append({
      "kernel_hash": k, "family": any_r["fam"], "beam4_reason": any_r["beam4_reason"],
      "beam4_cache_entry": {f: c.get(f) for f in ("us", "valid", "num_err", "reason", "replay", "heuristic_us", "wall_s", "parallel")},
      "scored_as": "BEAM=4 speedup 1.0x (beam4_best_us == heuristic_us in every search file)",
      "method_speedups_vs_heur": {lab: R[lab][k]["sm"] for lab in R}, "method_valid": {lab: R[lab][k]["ok"] for lab in R}})
  for name, ks in (("n60_all", ks60), ("n58_excl_beam4_invalid", ks58)):
    idx = np.random.default_rng(SEED).integers(0, len(ks), size=(N_BOOT, len(ks)))
    v = {"n": len(ks), "methods": {lab: metrics(R[lab], ks, idx) for lab in R}, "pairs": {}}
    for A, B in PAIRS: v["pairs"][f"{A}-{B}"] = paired_vs(R[A], R[B], ks, idx)
    for lab in R:
      v["methods"][lab]["meets_gate2_efficiency(capture>=95%,wall<=20%)"] = bool(v["methods"][lab]["pct_of_beam4"] >= 95 and v["methods"][lab]["wall_time_fraction"] <= 0.20)
    out["variants"][name] = v
  # cross-check against Worker 4V2's final_gate2_stats.json supplement (same definitions)
  xc = {}
  try:
    g = json.loads(Path(a.gate2_stats).read_text()); cs = g["supplement"]["capture_sensitivity"]
    for lab in R:
      for mine, theirs in (("n60_all", "all_60"), ("n58_excl_beam4_invalid", "excluding_2_beam4_failed")):
        m, t = out["variants"][mine]["methods"][lab], cs[lab][theirs]
        xc[f"{lab}/{mine}"] = {"geomean_mine": m["geomean_speedup_vs_heur"], "geomean_4v2": t["geomean_method"],
                               "capture_mine": m["pct_of_beam4"] / 100, "capture_4v2": t["capture"],
                               "wall_mine": m["wall_time_fraction"], "wall_4v2": t["wall_frac_sum"],
                               "match_rel_1e-9": all(abs(x - y) <= 1e-9 * max(1, abs(y)) for x, y in ((m["geomean_speedup_vs_heur"], t["geomean_method"]),
                                                     (m["pct_of_beam4"] / 100, t["capture"]), (m["wall_time_fraction"], t["wall_frac_sum"])))}
    s58 = g["supplement"].get("search_vs_beam4_excluding_beam4_failed", {})
    for lab in R:
      if f"{lab}-BEAM4" in s58:
        o = s58[f"{lab}-BEAM4"]["overall"]; m = out["variants"]["n58_excl_beam4_invalid"]["methods"][lab]
        xc[f"{lab}/n58_wilcoxon"] = {"mine": m["pct_of_beam4_wilcoxon_vs_beam4"]["p"], "4v2": o["wilcoxon"]["p"],
                                     "ci_mine_dlog": [math.log(x / 100) for x in m["pct_of_beam4_ci95"]], "ci_4v2_dlog": o["ci95"]}
  except Exception as e: xc["error"] = repr(e)
  out["cross_check_vs_final_gate2_stats"] = xc
  n60, n58 = out["variants"]["n60_all"]["methods"], out["variants"]["n58_excl_beam4_invalid"]["methods"]
  out["summary"] = {lab: {"pct_of_beam4_n60": n60[lab]["pct_of_beam4"], "pct_of_beam4_n58": n58[lab]["pct_of_beam4"],
                          "pct_of_beam4_ci95_n58": n58[lab]["pct_of_beam4_ci95"], "wall_time_fraction_n58": n58[lab]["wall_time_fraction"],
                          "geomean_n60": n60[lab]["geomean_speedup_vs_heur"], "geomean_n58": n58[lab]["geomean_speedup_vs_heur"],
                          "meets_gate2_efficiency_n60": n60[lab]["meets_gate2_efficiency(capture>=95%,wall<=20%)"],
                          "meets_gate2_efficiency_n58": n58[lab]["meets_gate2_efficiency(capture>=95%,wall<=20%)"]} for lab in R}
  Path(a.out).parent.mkdir(parents=True, exist_ok=True)
  Path(a.out).write_text(json.dumps(out, indent=1, allow_nan=False))
  return out


if __name__ == "__main__":
  o = main()
  print("excluded:", [(e["kernel_hash"][:12], e["family"], e["beam4_cache_entry"]["num_err"]) for e in o["excluded_beam4_invalid_kernels"]])
  for lab, s in o["summary"].items():
    print(f"{lab:10s} geo60={s['geomean_n60']:.3f} geo58={s['geomean_n58']:.3f} pct60={s['pct_of_beam4_n60']:.1f}% pct58={s['pct_of_beam4_n58']:.1f}% "
          f"CI58=[{s['pct_of_beam4_ci95_n58'][0]:.1f},{s['pct_of_beam4_ci95_n58'][1]:.1f}] wall58={s['wall_time_fraction_n58']:.3f} gate60={s['meets_gate2_efficiency_n60']} gate58={s['meets_gate2_efficiency_n58']}")
  print(json.dumps({k: v.get("match_rel_1e-9", v) for k, v in o["cross_check_vs_final_gate2_stats"].items()}, indent=0)[:2500])
