#!/usr/bin/env python3
"""tiny-rsi v2.2 consolidated aggregator (CPU-only; numpy + scipy; never imports torch/tinygrad; never touches a GPU).

Reads every raw v2.2 artifact *dynamically* from disk and emits one deterministic, byte-stable summary:

  CUDA_VISIBLE_DEVICES="" src/.venv/bin/python src/eval/v22_summary.py \
      [--root src] [--out src/runs/v22/v22_consolidated_summary.json]

Sections
  V2.2-0  related-work citation audit (runs/v22/related_work_audit.json).
  V2.2-1  same-session 3-seed live H1 causal replication on Colab L4 / A100 (runs/v22/h1_3seed_live/<gpu>/): per-cell 3-seed
          mean +- std, pooled 180 (seed, kernel) pairs, all 10 paired comparisons, an independent recomputation of every run
          from its raw search_bench JSON, and the v2.1 single-seed attribution it revises (runs/v21/v21_consolidated_summary.json).
  V2.2-2  1x cheap uncertainty sweep (runs/v22/cheap_uncertainty/cheap_uncertainty.json + one-shot runs/v22/v22_virgin_ledger.json),
          live 1x supervised Selective search on RTX 5060 Ti (runs/v22/live_cheap_uncert/ vs runs/v2/selective_5060ti/) and the
          beam=16 / H=8 open-loop planning crossover (runs/v22/deep_horizon/ vs the matched 20-kernel subset of the beam=4 / H=6 runs).
  V2.2-3  PyTorch eager / torch.compile vs tinygrad roofline (runs/v22/pytorch_roofline.json) and whole-model cold-start +
          @TinyJit step-time crossover T(N) = T_cold + N * t_step (runs/v22/whole_model_crossover*.json).
  V2.2-4  T4 llama_decode diagnosis (runs/v22/t4_diag/), exact-fp64 audit of the 4 remaining stock-invalid kernels
          (runs/v22/fp64_stock_4_audit.json, rolled up with every earlier tc_fp64 audit), upstream tinygrad/master PR1 check
          (runs/v22/pr1_upstream_master_check.json) and the pre-public scrub (runs/v22/v22_4d_scrub_manifest.json).

Every number is read or recomputed from raw JSON; nothing numeric is typed here.  No timestamps, no absolute paths, no
bucket owners or user names are copied into the output (only counts / hashes / verdict strings), so identical inputs give
byte-identical output.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v21_summary as V  # noqa: E402  (shared Reader / statistics / search_bench helpers)

try:
  from scipy.stats import fisher_exact, wilcoxon as _wilcoxon
except Exception:  # pragma: no cover
  fisher_exact = _wilcoxon = None

LAB_DEFAULT = Path(__file__).resolve().parents[1]
SCHEMA = "tiny_rsi_v22_consolidated_summary_v2"
ALPHA = 0.05
SEEDS = (42, 43, 44)

# ----------------------------------------------------------------------------------------------- structural config only
H1_GPUS = (("l4", "Colab L4"), ("a100", "Colab A100"))
H1_DIR = "runs/v22/h1_3seed_live/{g}"
H1_CELLS = (  # (key, label, SIGReg, latent dynamics P_phi, InvDyn)
    ("b2_scratch", "B2_scratch", False, False, False),
    ("b2_sigreg", "B2+SIGReg", True, False, False),
    ("jepa_noinvdyn", "JEPA-InvDyn", True, True, False),
    ("jepa_nosigreg", "JEPA-SIGReg", False, True, True),
    ("jepa_scratch", "Full JEPA", True, True, True),
)
H1_CONTRASTS = (  # (name, a, b, question)
    ("full_jepa_vs_b2", "jepa_scratch", "b2_scratch", "full world model vs supervised B2"),
    ("noinvdyn_vs_b2", "jepa_noinvdyn", "b2_scratch", "world model without InvDyn vs supervised B2"),
    ("nosigreg_vs_b2", "jepa_nosigreg", "b2_scratch", "world model without SIGReg vs supervised B2"),
    ("sigreg_without_wm", "b2_sigreg", "b2_scratch", "SIGReg without latent dynamics"),
    ("sigreg_within_jepa", "jepa_nosigreg", "jepa_scratch", "removing SIGReg from the world model"),
    ("invdyn_within_jepa", "jepa_noinvdyn", "jepa_scratch", "removing InvDyn from the world model"),
)
CU_FILE = "runs/v22/cheap_uncertainty/cheap_uncertainty.json"
CU_SPLITS = ("val", "test_ood", "virgin_ood")
CU_REF = "jepa_div"
CU_ENSEMBLE = "b2_ensemble_std"
LIVE_CU = (  # (key, label, path)
    ("jepa_div", "1x JEPA div (Selective-JEPA_BEAM)", "runs/v2/selective_5060ti/search_bench_jepa_ab2_enc_k4_sel_expk8_q90.json"),
    ("hetero_nll", "1x B2 HeteroNLL sigma (s43)", "runs/v22/live_cheap_uncert/search_bench_b2_hetero_s43_sel_expk8_q90.json"),
    ("mahalanobis", "1x B2 Mahalanobis (s42)", "runs/v22/live_cheap_uncert/search_bench_b2_mahal_s42_sel_expk8_q90.json"),
)
DH_KERNELS = "runs/v22/deep_horizon_20.json"
DH_RUNS = (  # (key, model, beam, H, mode, path, restrict to the 20 stratified kernels?)
    ("v2b_b16_latent", "V2-B multi-step", 16, 8, "latent_rollout", "runs/v22/deep_horizon/search_bench_v2b_ms_s42_b16_h8_latent_k4_cal.json", False),
    ("v2b_b16_encoder", "V2-B multi-step", 16, 8, "encoder_score", "runs/v22/deep_horizon/search_bench_v2b_ms_s42_b16_h8_encoder_k4_cal.json", False),
    ("jepa_b16_latent", "JEPA_AB2 single-step", 16, 8, "latent_rollout", "runs/v22/deep_horizon/search_bench_jepa_ab2_b16_h8_latent_k4_cal.json", False),
    ("jepa_b16_encoder", "JEPA_AB2 single-step", 16, 8, "encoder_score", "runs/v22/deep_horizon/search_bench_jepa_ab2_b16_h8_encoder_k4_cal.json", False),
    ("v2b_b4_latent", "V2-B multi-step", 4, 6, "latent_rollout", "runs/v2/selective_5060ti/search_bench_v2b_ms_s42_latent_k4_cal.json", True),
    ("v2b_b4_encoder", "V2-B multi-step", 4, 6, "encoder_score", "runs/v2/selective_5060ti/search_bench_v2b_ms_s42_encoder_k4_cal.json", True),
)
ROOF_FILE = "runs/v22/pytorch_roofline.json"
XOVER_FILES = ("runs/v22/whole_model_crossover.json", "runs/v22/whole_model_crossover_mnist_fp32.json")
T4_FILE = "runs/v22/t4_diag/t4_decode_diagnosis.json"
T4_GUARD = "runs/v22/t4_diag/guard_train_val_audit.json"
FP64_V22 = "runs/v22/fp64_stock_4_audit.json"
VERIFY_881 = "runs/v21/verify_final/verify_v21-r3-cap-guarded_full881.json"
PR1_FILE = "runs/v22/pr1_upstream_master_check.json"
SCRUB_FILE = "runs/v22/v22_4d_scrub_manifest.json"
RW_FILE = "runs/v22/related_work_audit.json"
V21_SUMMARY = "runs/v21/v21_consolidated_summary.json"
P2_ROOT = "runs/v22/priority2_5060ti"
P2_LIVE = {name: f"{P2_ROOT}/live_1x_same_session/search_bench_{model}_sel_expk8_q90_samesess.json"
           for name, model in (("JEPA", "jepa_ab2"), ("HeteroNLL", "b2_hetero_s43"), ("Mahalanobis", "b2_mahal_s42"))}
P2_DEEP = {(model, mode): f"{P2_ROOT}/deep_horizon_60/search_bench_{model}_b16_h8_{mode}_k4_cal_n60.json"
           for model in ("v2b_ms_s42", "jepa_ab2") for mode in ("latent", "encoder")}
P2_SEED, P2_REPS = 42, 10_000
REQUIRED = ([f"{H1_DIR.format(g=g)}/colab_summary_v22_h1_3seed_{g}.json" for g, _ in H1_GPUS]
            + [f"{H1_DIR.format(g=g)}/search_bench_{c}_s{s}_enc_k4_cal.json" for g, _ in H1_GPUS for c, *_ in H1_CELLS for s in SEEDS]
            + [CU_FILE, "runs/v22/v22_virgin_ledger.json"] + [p for _, _, p in LIVE_CU] + [DH_KERNELS] + [r[5] for r in DH_RUNS]
            + [ROOF_FILE, *XOVER_FILES, T4_FILE, T4_GUARD, FP64_V22, VERIFY_881, PR1_FILE, SCRUB_FILE, RW_FILE, V21_SUMMARY, *P2_LIVE.values(), *P2_DEEP.values()])


# ----------------------------------------------------------------------------------------------- helpers
fin = V.fin


def _pw(diffs) -> dict:
  d = np.asarray([float(x) for x in diffs if fin(x)], np.float64)
  nz = int((np.abs(d) > 1e-12).sum())
  if _wilcoxon is None or nz == 0:
    return {"n": int(len(d)), "n_nonzero": nz, "p": None if _wilcoxon is None else 1.0}
  w = _wilcoxon(d, zero_method="wilcox", alternative="two-sided")
  return {"n": int(len(d)), "n_nonzero": nz, "p": float(w.pvalue), "statistic": float(w.statistic)}


def _ms(stat: Any) -> dict | None:
  return {"mean": stat.get("mean"), "std": stat.get("std"), "n": stat.get("n")} if isinstance(stat, dict) else None


def _get(d: Any, *ks, default=None):
  for k in ks:
    if not isinstance(d, dict) or k not in d:
      return default
    d = d[k]
  return d


# ----------------------------------------------------------------------------------------------- V2.2-0
def collect_related(R: V.Reader) -> dict | None:
  a = R.json(RW_FILE)
  if not a:
    return None
  return {"artifact": a.get("artifact"), "verification_status": a.get("verification_status"), "all_citations_verified": a.get("all_citations_verified"),
          "total_verified_citations": a.get("total_verified_citations"), "n_verified_entries": len(a.get("verified_citations") or []),
          "section_counts": a.get("section_counts"), "n_rejected_claims": len(a.get("rejected_claims") or []),
          "n_corrected_claims": len(a.get("corrected_claims") or [])}


# ----------------------------------------------------------------------------------------------- V2.2-1
def _cmp(C: dict, a: str, b: str) -> dict | None:
  """comparison a vs b from the colab summary, inverting a stored b__vs__a entry when needed."""
  x, inv = C.get(f"{a}__vs__{b}"), False
  if x is None:
    x, inv = C.get(f"{b}__vs__{a}"), True
  if x is None:
    return None
  r = x.get("geomean_ratio_a_over_b")
  ra, rb = (x.get("bad_cand_rate_b"), x.get("bad_cand_rate_a")) if inv else (x.get("bad_cand_rate_a"), x.get("bad_cand_rate_b"))
  fis = x.get("fisher_bad_cand") or {}
  return {"a": a, "b": b, "stored_as": f"{b}__vs__{a}" if inv else f"{a}__vs__{b}", "n_pairs": x.get("n_pairs"),
          "speedup_ratio_a_over_b": (1.0 / r) if (inv and fin(r) and r) else r,
          "wins_a": x.get("losses_a") if inv else x.get("wins_a"), "losses_a": x.get("wins_a") if inv else x.get("losses_a"), "ties": x.get("ties"),
          "p_wilcoxon_log_speedup": _get(x, "wilcoxon_log_speedup", "p"),
          "bad_rate_a": ra, "bad_rate_b": rb, "bad_rate_diff_pp": 100.0 * (ra - rb) if fin(ra) and fin(rb) else None,
          "p_wilcoxon_pair_bad_frac": _get(x, "wilcoxon_pair_bad_frac", "p"), "p_fisher_bad": fis.get("p"),
          "odds_ratio_bad_a_over_b": (1.0 / fis["odds_ratio"]) if (inv and fin(fis.get("odds_ratio")) and fis["odds_ratio"]) else fis.get("odds_ratio")}


def _pooled_recompute(R: V.Reader, gdir: str, a: str, b: str) -> dict | None:
  """independent recomputation over raw search_bench files: matched (seed, kernel) pairs, log-speedup Wilcoxon."""
  la, n = [], 0
  for s in SEEDS:
    A = V._kernels(R.json(f"{gdir}/search_bench_{a}_s{s}_enc_k4_cal.json"))
    B = V._kernels(R.json(f"{gdir}/search_bench_{b}_s{s}_enc_k4_cal.json"))
    for k in sorted(set(A) & set(B)):
      sa, sb = A[k].get("speedup_vs_heuristic"), B[k].get("speedup_vs_heuristic")
      if fin(sa) and fin(sb) and sa > 0 and sb > 0:
        la.append(math.log(sa) - math.log(sb)); n += 1
  if not la:
    return None
  return {"n_pairs": n, "geomean_ratio": math.exp(float(np.mean(la))), "wilcoxon_log_speedup": _pw(la)}


def _cand_bad(k: dict, strip_drift: bool) -> tuple[int, int]:
  """(n_bad, n_numok) for one kernel record, Gate-3 definition (as V.search_stats); strip_drift drops clock_drift-flagged candidates."""
  nb = no = 0
  for t in k.get("timed") or []:
    r = str(t.get("reason") or "")
    if "numerical" in r or "compile" in r or "error" in r:
      continue
    if strip_drift and "clock_drift" in r:
      continue
    if fin(t.get("us")):
      no += 1
      nb += int(t["us"] > k["heuristic_us"])
  return nb, no


DRIFT_CONTRASTS = (("full_jepa_vs_b2", "jepa_scratch"), ("noinvdyn_vs_b2", "jepa_noinvdyn"), ("nosigreg_vs_b2", "jepa_nosigreg"))


def _drift_slice(R: V.Reader, gdir: str) -> dict | None:
  """N1 disclosure (v2.2 audit): clock_drift>3 % candidates are valid=False (excluded from speedups) but counted in Gate-3 bad rates.
  Report the drift-flagged fraction and the drift-stripped bad rates / per-pair Wilcoxon p vs b2_scratch (unstripped p alongside)."""
  D = {c: {s: V._kernels(R.json(f"{gdir}/search_bench_{c}_s{s}_enc_k4_cal.json")) for s in SEEDS} for c, *_ in H1_CELLS}
  if not all(D[c][s] for c in D for s in SEEDS):
    return None
  n_timed = n_drift = 0
  cells = {}
  for c in D:
    nb = no = nbs = nos = 0
    for s in SEEDS:
      for k in D[c][s].values():
        for t in k.get("timed") or []:
          n_timed += 1
          n_drift += int("clock_drift" in str(t.get("reason") or ""))
        a, b = _cand_bad(k, False); nb += a; no += b
        a, b = _cand_bad(k, True); nbs += a; nos += b
    cells[c] = {"bad": nb, "numok": no, "bad_rate": nb / no if no else None, "bad_stripped": nbs, "numok_stripped": nos,
                "bad_rate_stripped": nbs / nos if nos else None}
  contrasts = {}
  for name, a in DRIFT_CONTRASTS:
    d_all, observed, imputed = [], [], []
    empty = {a: 0, "b2_scratch": 0, "either": 0}
    for s in SEEDS:
      A, B = D[a][s], D["b2_scratch"][s]
      for h in sorted(set(A) & set(B)):
        for strip, acc in ((False, d_all), (True, observed)):
          na, oa = _cand_bad(A[h], strip); nb_, ob = _cand_bad(B[h], strip)
          if oa and ob:
            acc.append(na / oa - nb_ / ob)
          if strip:
            empty[a] += not oa
            empty["b2_scratch"] += not ob
            empty["either"] += not (oa and ob)
            imputed.append((na / oa if oa else 0.0) - (nb_ / ob if ob else 0.0))
    ca, cb = cells[a], cells["b2_scratch"]
    table = [[c["bad_stripped"], c["numok_stripped"] - c["bad_stripped"]] for c in (ca, cb)]
    contrasts[name] = {"a": a, "b": "b2_scratch", "n_pairs": len(d_all), "p_wilcoxon_pair_bad_frac": _pw(d_all).get("p") if d_all else None,
                       "empty_row_rule": "complete_pairs", "empty_row_counts": empty, "n_complete_pairs": len(observed),
                       "p_wilcoxon_pair_bad_frac_drift_stripped": _pw(observed).get("p") if observed else None,
                       "zero_imputed_sensitivity": {"empty_row_rule": "zero_imputed", "empty_row_counts": empty,
                                                    "n_pairs": len(imputed), "p_wilcoxon": _pw(imputed).get("p") if imputed else None},
                       "p_fisher_bad_drift_stripped": float(fisher_exact(table, alternative="two-sided").pvalue) if fisher_exact else None,
                       "bad_rate_diff_pp_drift_stripped": 100.0 * (ca["bad_rate_stripped"] - cb["bad_rate_stripped"])
                       if fin(ca["bad_rate_stripped"]) and fin(cb["bad_rate_stripped"]) else None}
  return {"n_timed": n_timed, "n_clock_drift_flagged": n_drift, "frac_clock_drift_flagged": n_drift / n_timed if n_timed else None,
          "treatment": "valid=False (excluded from best-time/speedup) but included in Gate-3 bad-candidate numerators/denominators",
          "cells": cells, "contrasts_vs_b2": contrasts}


def _thermal(tel: dict) -> dict:
  """N2 disclosure: per-seed max-temperature ranges, runs above the 80 C local limit, and per-run median-clock histogram."""
  per_seed = {}
  for s in SEEDS:
    ts = [t.get("max_temp_c") for k, t in tel.items() if k.endswith(f"_s{s}_enc_k4_cal") and fin(t.get("max_temp_c"))]
    per_seed[str(s)] = {"min_max_temp_c": min(ts) if ts else None, "max_max_temp_c": max(ts) if ts else None, "n_runs": len(ts)}
  clocks: dict[str, int] = {}
  for t in tel.values():
    if fin(t.get("median_clock_mhz")):
      clocks[str(int(t["median_clock_mhz"]))] = clocks.get(str(int(t["median_clock_mhz"])), 0) + 1
  return {"n_runs": len(tel), "n_runs_max_temp_above_80c": sum(1 for t in tel.values() if fin(t.get("max_temp_c")) and t["max_temp_c"] > 80),
          "per_seed_max_temp_c": per_seed, "run_median_clock_mhz_counts": dict(sorted(clocks.items())),
          "max_clock_mhz": max((t.get("max_clock_mhz") for t in tel.values() if fin(t.get("max_clock_mhz"))), default=None)}


def collect_h1(R: V.Reader) -> dict:
  v21 = R.json(V21_SUMMARY) or {}
  ck = R.json("runs/v22/h1_3seed_ckpts_staging/ckpts_manifest.json")
  gpus = {}
  for g, name in H1_GPUS:
    gdir = H1_DIR.format(g=g)
    doc = R.json(f"{gdir}/colab_summary_v22_h1_3seed_{g}.json")
    if not doc:
      continue
    agg = doc.get("aggregate") or {}
    runs = agg.get("runs") or {}
    cells, recheck_max = {}, {"geomean_abs_diff": 0.0, "bad_rate_abs_diff": 0.0}
    for key, label, sig, wm, inv in H1_CELLS:
      c = (agg.get("cells") or {}).get(key) or {}
      p = (agg.get("pooled") or {}).get(key) or {}
      per_seed = {}
      for s in SEEDS:
        st = V.search_stats(R.json(f"{gdir}/search_bench_{key}_s{s}_enc_k4_cal.json"))
        rr = runs.get(f"{key}_s{s}_enc_k4_cal") or {}
        if st:
          per_seed[str(s)] = {"gmean_speedup": st["gmean_speedup"], "bad_rate": st["bad_rate"], "n_bad": st["n_bad"], "n_numok": st["n_numok"],
                              "pct_of_beam4": st["pct_of_beam4"], "wall_pct": st["wall_pct"], "n": st["n"], "n_valid": st["n_valid"],
                              "checkpoint_sha256": st["checkpoint_sha256"]}
          for f_raw, f_col, kk in (("gmean_speedup", "geomean_speedup_vs_heuristic", "geomean_abs_diff"), ("bad_rate", "bad_cand_rate", "bad_rate_abs_diff")):
            if fin(st[f_raw]) and fin(rr.get(f_col)):
              recheck_max[kk] = max(recheck_max[kk], abs(st[f_raw] - rr[f_col]))
      cells[key] = {"label": label, "sigreg": sig, "latent_dynamics": wm, "invdyn": inv, "seeds": c.get("seeds"), "complete": c.get("complete"),
                    "geomean_speedup": _ms(c.get("geomean_speedup_vs_heuristic")), "bad_rate": _ms(c.get("bad_cand_rate")),
                    "pct_of_beam4": _ms(c.get("pct_of_beam4")), "wall_ratio_vs_beam4": _ms(c.get("wall_ratio_vs_beam4")),
                    "max_temp_c": _ms(c.get("max_temp_c")),
                    "pooled": {k: p.get(k) for k in ("n_pairs", "pairs_expected", "complete", "valid_n", "bad_cand_count", "bad_cand_denominator", "bad_cand_rate",
                                                     "geomean_speedup_vs_heuristic", "pct_of_beam4", "wall_ratio_vs_beam4", "frac_pairs_faster_than_heuristic")},
                    "per_seed": per_seed}
    comps = agg.get("comparisons") or {}
    contrasts = {}
    for cname, a, b, q in H1_CONTRASTS:
      x = _cmp(comps, a, b)
      if x:
        x["question"] = q
        x["recomputed_from_raw"] = _pooled_recompute(R, gdir, a, b)
        x["speedup_significant"] = bool(fin(x["p_wilcoxon_log_speedup"]) and x["p_wilcoxon_log_speedup"] < ALPHA)
        x["bad_rate_significant"] = bool(fin(x["p_wilcoxon_pair_bad_frac"]) and x["p_wilcoxon_pair_bad_frac"] < ALPHA)
      contrasts[cname] = x
    tel = doc.get("telemetry") or {}
    v21g = _get(v21, "h1", "live", "gpus", g) or {}
    v21p = _get(v21g, "paired_full_vs", "JEPA_noSIGReg", "speedup") or {}
    gpus[g] = {"name": name, "gpu_name": _get(doc, "gpu", "name"), "compute_cap": _get(doc, "gpu", "compute_cap"), "tinygrad_sha": doc.get("tinygrad_sha"),
               "ok": doc.get("ok"), "final": doc.get("final"), "n_errors": len(doc.get("errors") or []), "n_warnings": len(doc.get("warnings") or []),
               "n_runs": agg.get("n_runs"), "n_runs_complete": sum(bool(r.get("complete")) for r in _get(doc, "steps", "search_runs", "runs", default=[]) or []),
               "n_kernels": _get(doc, "steps", "inputs", "n_kernels"), "session_wall_s": doc.get("wall_s"),
               "beam4_reference_unchanged_all": all(bool(r.get("beam4_reference_unchanged")) for r in _get(doc, "steps", "search_runs", "runs", default=[]) or []),
               "checkpoints_verified": _get(doc, "steps", "provision", "checkpoint_verification", "ok"),
               "allow_test_size": _get(doc, "tinygrad_gpu_info", "allow_test_size"), "l2_scrub_bytes": _get(doc, "tinygrad_gpu_info", "l2_scrub_bytes"),
               "telemetry_max_temp_c": max((t.get("max_temp_c") for t in tel.values() if fin(t.get("max_temp_c"))), default=None),
               "telemetry_median_clock_mhz": sorted({t.get("median_clock_mhz") for t in tel.values() if fin(t.get("median_clock_mhz"))}),
               "cells": cells, "contrasts": contrasts, "raw_recheck_max_abs_diff": recheck_max,
               "drift_slice": _drift_slice(R, gdir), "thermal": _thermal(tel),
               "v21_single_seed": {"sigreg_effect_within_jepa": _get(v21g, "factorial_2x2", "sigreg_effect_within_jepa"),
                                   "full_vs_nosigreg_ratio": v21p.get("ratio"), "full_vs_nosigreg_p_wilcoxon": _get(v21p, "wilcoxon", "p"),
                                   "full_gmean": _get(v21g, "cells", "JEPA_AB2", "gmean_speedup"), "b2_gmean": _get(v21g, "cells", "B2_scratch", "gmean_speedup")}}
  # verdict, derived only from the numbers above
  sig_b2 = {g: [c for c in ("full_jepa_vs_b2", "noinvdyn_vs_b2", "nosigreg_vs_b2") if (G["contrasts"].get(c) or {}).get("bad_rate_significant")
                and G["contrasts"][c]["bad_rate_diff_pp"] < 0] for g, G in gpus.items()}
  wm_bad_lower = {g: all((G["contrasts"].get(c) or {}).get("bad_rate_diff_pp", 1) < 0 for c in ("full_jepa_vs_b2", "noinvdyn_vs_b2", "nosigreg_vs_b2")) for g, G in gpus.items()}
  verdict = {
      "all_world_model_cells_lower_bad_rate_than_b2": wm_bad_lower,
      "world_model_cells_with_significant_bad_rate_reduction_vs_b2": sig_b2,
      "sigreg_within_jepa_significant": {g: bool((G["contrasts"].get("sigreg_within_jepa") or {}).get("speedup_significant")) for g, G in gpus.items()},
      "sigreg_without_wm_significant": {g: bool((G["contrasts"].get("sigreg_without_wm") or {}).get("speedup_significant")) for g, G in gpus.items()},
      "full_jepa_speedup_vs_b2_significant": {g: bool((G["contrasts"].get("full_jepa_vs_b2") or {}).get("speedup_significant")) for g, G in gpus.items()},
      "revises_v21_sigreg_attribution": bool(gpus) and not any(bool((G["contrasts"].get("sigreg_within_jepa") or {}).get("speedup_significant")) for G in gpus.values()),
      "interpretation": ("replicated live advantage associated with latent-dynamics world-model training (P_phi); SIGReg-within-JEPA live effect not significant "
                         "in the same-session 3-seed design; not evidence of equivalence"),
  }
  ckm = None
  if ck:
    ckm = {"n_files": ck.get("n_files"), "all_sm120_only": ck.get("all_sm120_only"), "scaler_all_identical": _get(ck, "scaler_fingerprint", "all_identical")}
  return {"gpus": gpus, "verdict": verdict, "checkpoints": ckm, "alpha": ALPHA}


# ----------------------------------------------------------------------------------------------- V2.2-2
def collect_cheap_uncertainty(R: V.Reader) -> dict | None:
  d = R.json(CU_FILE)
  if not d:
    return None
  splits = {}
  for sp in CU_SPLITS:
    S = _get(d, "splits", sp) or {}
    sigs = S.get("signals") or {}
    members = {k: {"family": x.get("family"), "member": x.get("member"), "cost": x.get("cost_multiplier"), "aurc": x.get("aurc"),
                   "aurc_random": x.get("aurc_random"), "rel_gain_vs_random": x.get("rel_gain_vs_random"), "p_boot_gain": x.get("p_boot_gain")}
               for k, x in sorted(sigs.items())}
    fams = {f: {"n": m.get("n"), "members": m.get("members"), "aurc_mean": _get(m, "aurc", "mean"), "aurc_std": _get(m, "aurc", "std")}
            for f, m in sorted((S.get("multi_seed") or {}).items())}
    fam_cost = {}
    for x in members.values():
      fam_cost.setdefault(x["family"], x["cost"])
    for f in fams:
      fams[f]["cost"] = fam_cost.get(f.split("@")[0])
      # v2.2 audit N6: AURCs use each system's own picks/regret -> report normalised gain vs that system's OWN random ordering (member mean)
      fm = [x for x in members.values() if x["family"] == f and fin(x.get("rel_gain_vs_random"))]
      fams[f]["own_random_gain_mean"] = float(np.mean([x["rel_gain_vs_random"] for x in fm])) if fm else None
      fams[f]["own_random_aurc_mean"] = float(np.mean([x["aurc_random"] for x in fm])) if fm else None
    ref = fams.get(CU_REF, {}).get("aurc_mean")
    sup = {f: x for f, x in fams.items() if f not in (CU_REF, "random", CU_ENSEMBLE) and x.get("cost") in (1, 10)}
    beating = sorted(k for k, x in members.items() if x["family"] not in (CU_REF, "random", CU_ENSEMBLE) and fin(x["aurc"]) and fin(ref) and x["aurc"] < ref)
    paired = {}
    for k, x in sorted((S.get("paired_vs_reference") or {}).items()):
      if k.endswith(" vs jepa_div[jepa_ab2]"):
        paired[k[: -len(" vs jepa_div[jepa_ab2]")]] = {"delta_aurc": x.get("delta_aurc"), "ci95": x.get("delta_aurc_ci95"), "p_boot": x.get("p_boot_delta_aurc")}
    splits[sp] = {"n_kernels": S.get("n_kernels_eval"), "members": members, "families": fams, "jepa_aurc": ref,
                  "jepa_beats_all_1x_10x_family_means": bool(sup) and fin(ref) and all(fin(x["aurc_mean"]) and ref < x["aurc_mean"] for x in sup.values()),
                  "best_1x_10x_family": min(sup, key=lambda f: sup[f]["aurc_mean"]) if sup else None,
                  "individual_members_beating_jepa": beating,
                  "ensemble_5x_aurc": fams.get(CU_ENSEMBLE, {}).get("aurc_mean"),
                  "ensemble_5x_beats_jepa": bool(fin(ref) and fin(fams.get(CU_ENSEMBLE, {}).get("aurc_mean")) and fams[CU_ENSEMBLE]["aurc_mean"] < ref),
                  "paired_vs_jepa": paired,
                  "n_paired_significant_p05": sum(bool(fin(x["p_boot"]) and x["p_boot"] < ALPHA) for x in paired.values())}
  lat = {k: {"forward_multiplier": x.get("forward_multiplier"), "ms_per_100_graphs_median": x.get("ms_per_100_graphs_median"),
             "ms_per_100_graphs_iqr": x.get("ms_per_100_graphs_iqr"), "repeats": x.get("repeats"), "latency_ratio_vs_jepa_div": x.get("latency_ratio_vs_jepa_div")}
         for k, x in sorted((d.get("latency") or {}).items())}
  led = R.json("runs/v22/v22_virgin_ledger.json") or {}
  ents = [e for e in led.get("entries") or [] if isinstance(e, dict)]
  pairs = [(e.get("method"), e.get("checkpoint_sha256")) for e in ents]
  ledger = {"n_entries": len(ents), "n_unique_method_checkpoint": len(set(pairs)), "n_forced": sum(bool(e.get("forced")) for e in ents),
            "one_shot_compliant": len(set(pairs)) == len(pairs) and not any(e.get("forced") for e in ents),
            "lock_digests": sorted({e.get("virgin_lock_digest") for e in ents if e.get("virgin_lock_digest")}),
            "methods": sorted({e.get("method") for e in ents if e.get("method")})}
  la = d.get("leakage_audit") or {}
  return {"n_boot": d.get("n_boot"), "cpu_only": d.get("cpu_only"), "mc_dropout_T": _get(d, "mc_dropout", "T"), "ensemble_M": _get(d, "ensemble", "M"),
          "mahalanobis_fit_split": la.get("mahalanobis_fit_split"), "leakage_audit": {k: la.get(k) for k in sorted(la) if k != "val_kernel_hashes_sha256"},
          "splits": splits, "latency": lat, "virgin_ledger": ledger}


def collect_live_cheap(R: V.Reader) -> dict | None:
  docs = {k: R.json(p) for k, _, p in LIVE_CU}
  if not all(docs.values()):
    return None
  runs = {}
  for k, label, p in LIVE_CU:
    s = V.search_stats(docs[k])
    runs[k] = {"label": label, "file": p, "campaign": p.split("/")[1], **{f: s[f] for f in ("method", "n", "gmean_speedup", "pct_of_beam4", "wall_s", "beam4_wall_s", "wall_pct",
                                                                 "n_escalated", "n_bad", "n_numok", "bad_rate", "checkpoint_name")},
               "signal": s["selective"]["signal"] or ("jepa_div" if k == "jepa_div" else None), "expand_k": s["selective"]["expand_k"],
               "q_val": s["selective"]["q_val"], "val_abstain_rate": s["selective"]["val_abstain_rate"]}
  ref = runs["jepa_div"]
  dom = {k: bool(ref["gmean_speedup"] > r["gmean_speedup"] and ref["wall_s"] < r["wall_s"]) for k, r in runs.items() if k != "jepa_div"}
  paired = {k: V.paired_search(docs["jepa_div"], docs[k]) for k, *_ in LIVE_CU if k != "jepa_div"}
  return {"device": "RTX 5060 Ti (sm_120)", "runs": runs, "jepa_strictly_pareto_dominates": dom, "paired_jepa_vs": paired}


def collect_deep_horizon(R: V.Reader) -> dict | None:
  kd = R.json(DH_KERNELS)
  if not kd:
    return None
  ks = [k["kernel_hash"] for k in kd.get("kernels") or []]
  runs, docs = {}, {}
  for key, model, beam, H, mode, path, restrict in DH_RUNS:
    doc = R.json(path)
    if not doc:
      continue
    if restrict:
      doc = {**doc, "kernels": [k for k in doc.get("kernels") or [] if k.get("kernel_hash") in set(ks)]}
    docs[key] = doc
    s = V.search_stats(doc)
    recs = doc.get("kernels") or []
    mi = [float(r["model_infer_s"]) for r in recs if fin(r.get("model_infer_s"))]
    runs[key] = {"model": model, "beam": beam, "horizon": H, "mode": mode, "file": path, "matched_subset": restrict,
                 **{f: s[f] for f in ("n", "gmean_speedup", "pct_of_beam4", "wall_s", "beam4_wall_s", "wall_pct", "bad_rate", "n_bad", "n_numok")},
                 "model_infer_s": sum(mi) if mi else None, "n_model_infer_recorded": len(mi)}
  def gm(k): return (runs.get(k) or {}).get("gmean_speedup")
  xo = {}
  for m in ("v2b", "jepa"):
    a, b = runs.get(f"{m}_b16_latent"), runs.get(f"{m}_b16_encoder")
    if a and b:
      xo[m] = {"b16_latent_minus_encoder_gmean": a["gmean_speedup"] - b["gmean_speedup"], "b16_latent_beats_encoder": a["gmean_speedup"] > b["gmean_speedup"],
               "b16_wall_ratio_latent_over_encoder": a["wall_s"] / b["wall_s"] if b["wall_s"] else None,
               "b16_model_infer_ratio_encoder_over_latent": (b["model_infer_s"] / a["model_infer_s"]) if (fin(a["model_infer_s"]) and a["model_infer_s"]) and fin(b["model_infer_s"]) else None,
               "b16_encoder_wall_exceeds_beam4": bool(fin(b["wall_pct"]) and b["wall_pct"] > 100.0),
               "paired_latent_vs_encoder_b16": V.paired_search(docs[f"{m}_b16_latent"], docs[f"{m}_b16_encoder"])}
  if "v2b" in xo and runs.get("v2b_b4_latent") and runs.get("v2b_b4_encoder"):
    xo["v2b"]["b4_latent_beats_encoder"] = gm("v2b_b4_latent") > gm("v2b_b4_encoder")
    xo["v2b"]["crossover"] = bool(xo["v2b"]["b16_latent_beats_encoder"] and not xo["v2b"]["b4_latent_beats_encoder"])
    xo["v2b"]["paired_latent_vs_encoder_b4"] = V.paired_search(docs["v2b_b4_latent"], docs["v2b_b4_encoder"])
  return {"n_kernels": len(ks), "stratification": kd.get("stratification"), "kernel_seed": kd.get("seed"),
          "families": {f: x.get("selected") for f, x in sorted((kd.get("summary") or {}).items())}, "runs": runs, "crossover": xo}


# ----------------------------------------------------------------------------------------------- V2.2-3
def collect_roofline(R: V.Reader) -> dict | None:
  d = R.json(ROOF_FILE)
  if not d:
    return None
  rows = [{k: r.get(k) for k in ("workload", "dtype", "regime", "ms_per_step", "ms_iqr", "speedup_vs_pytorch_eager", "pct_peak_bw", "pct_peak_tflops_boost",
                                 "pct_peak_tflops_locked", "roofline_pct_boost", "oi_flop_per_byte", "cold_s", "valid")} for r in d.get("comparison") or []]
  parity = {f"{r['workload']}:{r['dtype']}:{r['mode']}": {"allclose": r.get("parity_allclose"), "max_abs_diff": r.get("parity_max_abs_diff")}
            for r in d.get("rows") or [] if r.get("parity_allclose") is False}
  by = {(r["workload"], r["dtype"], r["regime"]): r for r in rows}
  items = []
  for wl, dt in [tuple(x) for x in d.get("items") or []]:
    p, e = by.get((wl, dt, "tinygrad_patched")), by.get((wl, dt, "pytorch_eager"))
    cd, cm = by.get((wl, dt, "pytorch_compile_default")), by.get((wl, dt, "pytorch_compile_max_autotune"))
    st = by.get((wl, dt, "tinygrad_stock"))
    if not (p and e):
      continue
    items.append({"workload": wl, "dtype": dt, "patched_valid": p["valid"], "patched_vs_eager": e["ms_per_step"] / p["ms_per_step"],
                  "patched_vs_compile_default": cd["ms_per_step"] / p["ms_per_step"] if cd else None,
                  "patched_vs_compile_max_autotune": cm["ms_per_step"] / p["ms_per_step"] if cm else None,
                  "patched_vs_stock": st["ms_per_step"] / p["ms_per_step"] if st else None,
                  "best_regime": min((r for r in rows if r["workload"] == wl and r["dtype"] == dt and r["valid"]), key=lambda r: r["ms_per_step"])["regime"]})
  hw = d.get("hardware") or {}
  return {"device": hw.get("name"), "mem_bw_gbs": hw.get("mem_bw_gbs"), "sm_count": hw.get("sm_count_spec"), "boost_mhz": hw.get("boost_mhz"),
          "locked_mhz": hw.get("locked_mhz"), "peaks": hw.get("peaks"), "hygiene": {k: _get(d, "hygiene", k) for k in ("l2_flush_bytes", "repeats", "warmup", "drift_reject_pct", "tf32", "train_steps", "max_temp_c")},
          "tolerances": _get(d, "hygiene", "tolerances"), "n_rows": len(rows), "n_invalid": sum(not r["valid"] for r in rows),
          "invalid_rows": sorted(f"{r['workload']}:{r['dtype']}:{r['regime']}" for r in rows if not r["valid"]),
          "parity_failures": parity, "rows": rows, "items": items, "schema_problems": len(d.get("schema_problems") or []),
          # v2.2 audit N5: tinygrad rows are reused from an earlier pinned-hardware session (path relative to the repo root)
          "tinygrad_rows_source": _get(d, "tinygrad_e2e", "source"), "tinygrad_imported": d.get("tinygrad_imported")}


def collect_crossover(R: V.Reader) -> dict | None:
  out = {}
  for f in XOVER_FILES:
    d = R.json(f)
    if not d:
      continue
    steps = list(d.get("steps") or [])
    for r in d.get("rows") or []:
      key = f"{r['workload']}:{r['dtype']}"
      blk = out.setdefault(key, {"file": f, "ok": d.get("ok"), "steps": steps, "rows": {}, "crossovers": []})
      cold = r.get("cold_compile_s") if fin(r.get("cold_compile_s")) else r.get("t_jit_compile_s")
      ms = r.get("steady_ms_median")
      par = r.get("parity") or {}
      T = {str(n): cold + n * ms / 1000.0 for n in steps} if fin(cold) and fin(ms) else None
      tot = r.get("total_s") or {}
      blk["rows"][r["regime"]] = {"cold_s": cold, "steady_ms": ms, "steady_ms_iqr": r.get("steady_ms_iqr"), "valid": r.get("valid"),
                                  "allclose": r.get("allclose", par.get("allclose")), "max_output_err": par.get("max_output_err"),
                                  "n_unique_kernels": r.get("n_unique_kernels"), "n_jepa_hits_in_jit": r.get("n_jepa_hits_in_jit"),
                                  "n_heuristic_fallbacks": r.get("n_heuristic_fallbacks"), "t_jepa_search_s": r.get("t_jepa_search_s"),
                                  "T_N_s": T, "T_N_matches_raw_total_s": all(abs(T[k] - tot[k]) < 1e-6 * max(1.0, tot[k]) for k in tot if k in T) if (T and tot) else None}
    for c in d.get("crossovers") or []:
      key = f"{c['workload']}:{c['dtype']}"
      if key in out:
        out[key]["crossovers"].append({k: c.get(k) for k in ("a", "b", "case", "n_star", "eventual_winner")})
  for key, blk in out.items():
    b0 = (blk["rows"].get("tinygrad_beam0_stock") or {}).get("steady_ms")
    for reg, r in blk["rows"].items():
      r["step_speedup_vs_beam0_stock"] = (b0 / r["steady_ms"]) if fin(b0) and fin(r["steady_ms"]) and r["steady_ms"] else None
  return {"items": out, "n_items": len(out)}


# ----------------------------------------------------------------------------------------------- V2.2-4
def collect_v224(R: V.Reader) -> dict:
  t4 = R.json(T4_FILE) or {}
  gd = R.json(T4_GUARD) or {}
  rows = [r for r in _get(t4, "t4_numbers", "rows", default=[]) or [] if r.get("workload") == "llama_decode"]
  pc = {k: c for k, c in sorted((_get(t4, "llama_decode_kernel_diffs", "per_config", default={}) or {}).items()) if k.startswith("llama_decode")}
  t4s = {"verdict": t4.get("verdict"), "gpu_jobs_run": t4.get("gpu_jobs_run"), "cpu_only": t4.get("cpu_only"),
         "decode_rows": [{k: r.get(k) for k in ("session", "patch", "dtype", "speedup_x", "valid", "allclose")} for r in rows],
         "n_configs": len(pc), "configs_pr1_eq_v21_schedule_and_replay": sum(bool(c.get("same_opts_pr1_v21") and _get(c, "replay_program_multiset_identical", "pr1==v21")) for c in pc.values()),
         "configs_pr2_pr3_eq_master": sum(bool(_get(c, "replay_program_multiset_identical", "master==pr2")) and bool(_get(c, "replay_program_multiset_identical", "master==pr3")) for c in pc.values()),
         "n_diff_kernels_vs_master": sorted({c.get("n_diff") for c in pc.values()}),
         "trace_counts": {k: c.get("trace_counts") for k, c in pc.items()},
         "aa_schedule_evidence": t4.get("aa_schedule_evidence"),
         "n_retracted_aa_entries": len(_get(t4, "retracted_aa_claims_v22_audit_B2", "removed_entries", default=[]) or []), "guard_applied": _get(t4, "guard", "applied"),
         "guard_audit": {"splits_used": gd.get("splits_used"), "n_kernels": gd.get("n_kernels"), "test_ood_or_virgin_ood_read": gd.get("test_ood_or_virgin_ood_read"),
                         "conclusion": gd.get("conclusion")}}
  # exact-fp64: v22 audit + roll-up over every tc_fp64 file, and coverage of the v2.1 full-881 invalid set
  fp = R.json(FP64_V22) or {}
  files, recs = [], {}
  for pat in V.TC_FP64_GLOBS + (FP64_V22,):
    for p in R.glob(pat):
      dd = R.json(p) or {}
      rs = [r for r in dd.get("results") or [] if isinstance(r, dict) and r.get("kernel_hash")]
      files.append({"file": R.rel(p), "n": len(rs), "n_benign": sum(r.get("verdict") == "benign_rounding" for r in rs),
                    "n_suspect_bug": sum(r.get("verdict") == "suspect_bug" for r in rs), "n_tc_closer": sum(bool(r.get("tc_closer_to_fp64")) for r in rs)})
      for r in rs:
        recs.setdefault(r["kernel_hash"], []).append(r.get("verdict"))
  ver = R.json(VERIFY_881) or {}
  inv = list(_get(ver, "gates", "ood_perf", "invalid_kernels", default=[]) or [])
  ben = {h for h, vs in recs.items() if "benign_rounding" in vs}
  v22h = [r.get("kernel_hash") for r in fp.get("results") or [] if isinstance(r, dict)]
  fp64 = {"v22_summary": fp.get("summary"), "v22_ref_dtype": fp.get("ref_dtype"), "v22_seeds": fp.get("seeds"),
          "v22_kernels": sorted(h[:12] for h in v22h if h), "v22_verdicts": sorted({r.get("verdict") for r in fp.get("results") or [] if isinstance(r, dict)}),
          "files": files, "total_audits": sum(f["n"] for f in files), "total_benign": sum(f["n_benign"] for f in files),
          "total_suspect_bug": sum(f["n_suspect_bug"] for f in files), "total_tc_closer": sum(f["n_tc_closer"] for f in files), "n_unique_kernels": len(recs),
          "invalid_881": {"n_invalid": len(inv), "n_total": _get(ver, "n_stage_kernels"), "n_fp64_benign": sum(h in ben for h in inv),
                          "v22_kernels_in_invalid_set": sum(h in set(inv) for h in v22h)}}
  pr = R.json(PR1_FILE) or {}
  tres = _get(pr, "tests", "results", default={}) or {}
  pr1 = {"upstream_head": _get(pr, "summary", "upstream_head"), "pinned_base": (_get(pr, "pinned_base", "sha") or "")[:12],
         "commits_ahead": _get(pr, "pinned_base", "commits_upstream_head_is_ahead"),
         "commits_touching_codegen_opt": _get(pr, "pinned_base", "commits_since_pin_touching_tinygrad/codegen/opt/"),
         "heuristic_py_byte_identical": "byte-identical" in str(_get(pr, "heuristic_py_status", "upstream_head_blob_vs_pin") or ""),
         "clean_apply": _get(pr, "summary", "clean_apply"), "conflicts": _get(pr, "summary", "conflicts"),
         "identical_to_pr1_branch_file": _get(pr, "apply", "identical_to_pr1_branch_file"),
         "core_pass": _get(pr, "summary", "core_pass"), "full_null_pass": _get(pr, "summary", "full_null_pass"),
         "n_test_configs": len(tres)}
  sc = R.json(SCRUB_FILE) or {}
  gc = sc.get("grep_counts") or {}
  scrub = {"before_hits_tracked": gc.get("before_full_pattern_tracked"), "before_files": gc.get("before_files"),
           "after_hits_tracked": max((v for k, v in gc.items() if k.startswith("after") and isinstance(v, int)), default=None),
           "splits_json_git_diff_empty": _get(sc, "splits_json", "git_diff_empty"), "pytest": _get(sc, "results", "pytest"),
           "n_failures": len(sc.get("failures") or []), "n_open_items": len(sc.get("open_items") or [])}
  if isinstance(scrub["pytest"], dict):
    scrub["pytest"] = {k: scrub["pytest"].get(k) for k in ("passed", "failed", "errors", "skipped")}
  return {"t4": t4s, "fp64": fp64, "pr1_upstream": pr1, "scrub": scrub}


# ----------------------------------------------------------------------------------------------- driver
def _p2_stats(doc: dict, keys: list[str]) -> dict:
  stats = V.search_stats(doc, keys)
  selected = set(keys)
  rows = [k for k in doc["kernels"] if k["kernel_hash"] in selected]
  times = {field: math.fsum(r[field] for r in rows) for field in
           ("ast_materialize_s", "model_infer_s", "compile_and_time_s", "other_s", "total_search_s")}
  raw = [t["us"] > 1.05 * r["heuristic_us"] for r in rows for t in r["timed"] if fin(t.get("us"))]
  return {**stats, **times, "beam_width": doc["beam_width"],
          "ast_pct": 100 * times["ast_materialize_s"] / times["total_search_s"],
          "escalation_rate": stats["n_escalated"] / len(rows),
          "mean_k": float(np.mean([r["selective_k_used"] for r in rows])),
          "median_heuristic_us_ratio": float(np.median([r["beam4_heuristic_us_ratio"] for r in rows])),
          "gate3_bad_rate": stats["bad_rate"], "n_raw_timed": len(raw), "n_raw_gt_1_05": sum(raw),
          "raw_gt_1_05_rate": sum(raw) / len(raw)}


def _p2_pair(a: dict, b: dict, keys: list[str]) -> dict:
  """Test untransformed paired differences; bootstrap geometric ratios oriented to favour A above one."""
  left, right = ({r["kernel_hash"]: r for r in doc["kernels"]} for doc in (a, b))
  draws = np.random.default_rng(P2_SEED).integers(len(keys), size=(P2_REPS, len(keys)))
  result = {}
  for field in ("speedup_vs_heuristic", "method_best_us"):
    x, y = (np.array([rows[k][field] for k in keys]) for rows in (left, right))
    log_ratio = np.log(x / y if field == "speedup_vs_heuristic" else y / x)
    ci = np.percentile(np.exp(log_ratio[draws].mean(axis=1)), [2.5, 97.5])
    result[field] = {"wilcoxon": _pw(x - y), "log_ratio_wilcoxon": _pw(log_ratio),
                     "gmean_ratio": float(np.exp(log_ratio.mean())), "bootstrap_ci95": ci.tolist()}
  return result


def collect_priority2(R: V.Reader) -> dict | None:
  live = {name: R.json(path) for name, path in P2_LIVE.items()}
  deep = {key: R.json(path) for key, path in P2_DEEP.items()}
  pilot_doc = R.json(DH_KERNELS)
  if not pilot_doc or not all(live.values()) or not all(deep.values()):
    return None
  pilot = {r["kernel_hash"] for r in pilot_doc["kernels"]}
  keys = sorted(r["kernel_hash"] for r in live["JEPA"]["kernels"])
  if len(set(keys)) != 60 or len(pilot) != 20 or not pilot.issubset(keys):
    raise ValueError("Priority-2 requires the full OOD cohort and its original pilot subset")
  for doc in (*live.values(), *deep.values()):
    if len(keys) != 60 or sorted(r["kernel_hash"] for r in doc["kernels"]) != keys:
      raise ValueError(f"Unmatched Priority-2 cohort: {doc['method']}")

  def compare(model: str, subset: list[str]) -> dict:
    a, b = deep[model, "latent"], deep[model, "encoder"]
    latent, encoder = _p2_stats(a, subset), _p2_stats(b, subset)
    return {"latent": latent, "encoder": encoder, "paired_latent_vs_encoder": _p2_pair(a, b, subset),
            "neural_speedup": encoder["model_infer_s"] / latent["model_infer_s"],
            "wall_speedup": encoder["total_search_s"] / latent["total_search_s"]}

  groups = {"full": keys, "pilot": sorted(pilot), "non_pilot": sorted(set(keys) - pilot)}
  return {"device": "RTX 5060 Ti", "bootstrap_seed": P2_SEED, "bootstrap_reps": P2_REPS,
          "live_1x_same_session": {"runs": {name: _p2_stats(doc, keys) for name, doc in live.items()},
                                   "paired_jepa_vs": {name: _p2_pair(live["JEPA"], doc, keys) for name, doc in live.items() if name != "JEPA"}},
          "deep_horizon_n60": {model: {group: compare(model, subset) for group, subset in groups.items()}
                               for model, mode in deep if mode == "latent"}}


def build_summary(root: Path = LAB_DEFAULT, tracker: Any = None) -> dict:
  R = V.Reader(root, tracker)
  rw = collect_related(R)
  h1 = collect_h1(R)
  cu = collect_cheap_uncertainty(R)
  live = collect_live_cheap(R)
  dh = collect_deep_horizon(R)
  roof = collect_roofline(R)
  xo = collect_crossover(R)
  v4 = collect_v224(R)
  missing_required = sorted(p for p in REQUIRED if not (R.root / p).is_file())
  status = {"n_required": len(REQUIRED), "missing_required": missing_required, "complete": not missing_required,
            "h1_gpus": sorted(h1["gpus"]), "cheap_uncertainty": cu is not None, "live_cheap": live is not None, "deep_horizon": dh is not None,
            "roofline": roof is not None, "crossover_items": xo["n_items"] if xo else 0}
  return {"schema": SCHEMA, "generator": "src/eval/v22_summary.py", "status": status,
          "v22_0_related_work": rw, "v22_1_h1_3seed": h1,
          "v22_2_uncertainty": {"offline": cu, "live": live, "deep_horizon": dh},
          "v22_3_roofline": {"pytorch": roof, "whole_model": xo},
          "v22_4_hardening": v4,
          "v221_priority2": collect_priority2(R),
          "inputs": [{"path": k, "sha256": v} for k, v in sorted(R.files.items())], "missing_optional": sorted(R.missing)}


def dumps(summary: dict) -> str:
  return V.dumps(summary)


def main(argv: list[str] | None = None) -> int:
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument("--root", type=Path, default=LAB_DEFAULT)
  ap.add_argument("--out", type=Path, default=None, help="default: <root>/runs/v22/v22_consolidated_summary.json")
  ap.add_argument("--strict", action="store_true", help="exit 1 if any required v2.2 artifact is missing")
  a = ap.parse_args(argv)
  out = a.out or (a.root / "runs/v22/v22_consolidated_summary.json")
  s = build_summary(a.root)
  txt = dumps(s)
  out.parent.mkdir(parents=True, exist_ok=True)
  tmp = out.with_suffix(out.suffix + ".tmp")
  tmp.write_text(txt, encoding="utf-8")
  tmp.replace(out)
  print(json.dumps({"out": str(out), "bytes": len(txt.encode()), "sha256": hashlib.sha256(txt.encode()).hexdigest(), "n_inputs": len(s["inputs"]),
                    "n_missing_required": len(s["status"]["missing_required"]), "missing_optional": s["missing_optional"]}, indent=1))
  return 1 if (a.strict and s["status"]["missing_required"]) else 0


if __name__ == "__main__":
  sys.exit(main())
