#!/usr/bin/env python3
"""Worker 4B -- Tier-1 benchmark card + automated Gate 2 Go/Pivot verdict. CPU only, stdlib only (offline JSON in, MD + JSON out).

  CUDA_VISIBLE_DEVICES="" src/.venv/bin/python src/eval/benchmark_card.py \
      --preds runs/phase2/eval_preds_*.json --search runs/phase2/search_bench_*.json --splits src/data/splits.json \
      --out-md docs/benchmarks.md --out-json src/runs/phase2/gate2_manifest.json

Inputs follow the shared contracts (eval_preds_<model>.json, search_bench_<method>.json, splits-v1).
Role of an entry: config["role"] / top-level "role" in {"C","B1","B2"} if given, else by model name or config.model.kind:
*jepa* -> C (Candidate C, Graph-JEPA), *lgbm*/*lightgbm* -> B1, *transformer*/*graph_tf*/*supervised*/gt -> B2.
Mode = config["mode"] | config.model.eval_mode | diagnostics.eval_mode ("latent"->latent_rollout, "encoder"->encoder_score);
calibrated = config["calibrated"] | config.<table>.calibrated (search files: top-level "mode" / "calibrated").

Definitions (all recomputed from raw fields; provided derived fields are cross-checked, rel. tol 1e-3):
  speedup s_m = heuristic_us / method_best_us ; s_b = heuristic_us / beam4_best_us
  ok(kernel)  = valid AND num_err_max finite ; effective speedup = s_m if ok else 1.0 (fallback to heuristic schedule)
  fast_p      = #{ood kernels: ok AND s_m >= p} / #ood kernels in the file, p in {1.0, 1.25, 1.5}, overall + per OOD family
  speedup_capture (primary) = geomean(effective s_m) / geomean(s_b)   [also per-kernel ratio s_m/s_b and excess form
                (s_m-1)/(s_b-1) (only where s_b > 1), median & mean]
  wall_time_fraction (primary) = sum(method_wall_s) / sum(beam4_wall_s)  [per-kernel median & mean also reported]
  Gate-2 efficiency criterion: speedup_capture >= 0.95 AND wall_time_fraction <= 0.20 (for some Candidate-C method).
  regret      = true_best_log_speedup - pred_selected_log_speedup per (kernel, horizon); per-entry score = mean over H=1..4 of
                the per-H mean regret (all four horizons required). The representative entry per role (over modes /
                calibration variants) is selected on VAL score only; the gate then compares those entries' test_ood scores.
Gate 2 passes iff every check in `checks` is true: inputs present, all kernels consistent with splits.json (no leakage),
search fields consistent, C beats B1 and B2 on OOD multi-step regret by > tie_tol (relative; a tie => Pivot), C meets the
efficiency criterion, C search speedup not beaten by any baseline search file, JEPA diagnostics non-collapsed.
"""
from __future__ import annotations
import argparse, json, math, statistics, sys, time
from pathlib import Path

PS = (1.0, 1.25, 1.5)
OOD_FAMILIES = ("llama", "whisper", "moe_synth")
HORIZONS = (1, 2, 3, 4)
REL_TOL = 1e-3


def _fin(x) -> bool:
  return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def _mean(xs):   xs = [x for x in xs if _fin(x)]; return sum(xs) / len(xs) if xs else None  # noqa: E702
def _median(xs): xs = [x for x in xs if _fin(x)]; return statistics.median(xs) if xs else None  # noqa: E702
def _geomean(xs):
  xs = [x for x in xs if _fin(x) and x > 0]
  return math.exp(sum(math.log(x) for x in xs) / len(xs)) if xs else None


def _ranks(xs):
  order = sorted(range(len(xs)), key=lambda i: xs[i]); r = [0.0] * len(xs); i = 0
  while i < len(order):
    j = i
    while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]: j += 1
    for k in range(i, j + 1): r[order[k]] = (i + j) / 2 + 1
    i = j + 1
  return r


def spearman(a, b):
  pairs = [(x, y) for x, y in zip(a, b) if _fin(x) and _fin(y)]
  if len(pairs) < 3: return None
  ra, rb = _ranks([p[0] for p in pairs]), _ranks([p[1] for p in pairs])
  ma, mb = _mean(ra), _mean(rb)
  num = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
  den = math.sqrt(sum((x - ma) ** 2 for x in ra) * sum((y - mb) ** 2 for y in rb))
  return num / den if den > 0 else None


def auroc(labels, scores):
  pairs = [(bool(l), s) for l, s in zip(labels, scores) if l is not None and _fin(s)]
  pos = sum(1 for l, _ in pairs if l); neg = len(pairs) - pos
  if not pos or not neg: return None
  r = _ranks([s for _, s in pairs])
  return (sum(ri for ri, (l, _) in zip(r, pairs) if l) - pos * (pos + 1) / 2) / (pos * neg)


MODE_ALIASES = {"latent": "latent_rollout", "latent_rollout": "latent_rollout", "encoder": "encoder_score", "encoder_score": "encoder_score"}


def _cfg_get(cfg: dict, key: str, *alts):
  """Flat contract key first, then Worker-4A nested TOML layout ([model] / [eval] / [calibration] tables)."""
  cfg = cfg or {}
  if cfg.get(key) is not None: return cfg[key]
  for tbl in ("model", "eval", "calibration", "search"):
    t = cfg.get(tbl)
    if isinstance(t, dict):
      for k in (key, *alts):
        if t.get(k) is not None: return t[k]
  return None


def role_of(name: str, cfg: dict | None = None, top: dict | None = None) -> str:
  for d in (cfg or {}, top or {}):
    if d.get("role") in ("C", "B1", "B2"): return d["role"]
  kind = str(_cfg_get(cfg or {}, "kind") or "").lower()
  n = f"{name or ''} {kind}".lower().strip()
  if "jepa" in n: return "C"
  if "lgbm" in n or "lightgbm" in n: return "B1"
  if any(k in n for k in ("transformer", "graph_tf", "supervised")) or (name or "").lower() in ("gt", "b2") or n.startswith("gt_") or n.endswith("_gt"): return "B2"
  return "unknown"


def _fmt(x, nd=3, pct=False):
  if x is None: return "–"
  if isinstance(x, bool): return "✅" if x else "❌"
  if pct: return f"{100 * x:.1f}%"
  return f"{x:.{nd}f}" if isinstance(x, float) else str(x)


# ---------------------------------------------------------------------------------------------------------------- splits
class SplitIndex:
  def __init__(self, splits: dict):
    self.split_of = {h: s for s, hs in (splits.get("splits") or {}).items() for h in hs}
    self.fam = splits.get("kernel_to_family") or {}
    self.ood = set((splits.get("splits") or {}).get("test_ood") or [])

  def violations(self, recs, split: str, src: str) -> list[str]:
    out = []
    for r in recs:
      h = r.get("kernel_hash")
      if self.split_of.get(h) != split: out.append(f"{src}: kernel {str(h)[:12]} in '{split}' but splits.json says {self.split_of.get(h)!r}")
      elif r.get("model_family") != self.fam.get(h): out.append(f"{src}: kernel {str(h)[:12]} family {r.get('model_family')!r} != {self.fam.get(h)!r}")
    return out


# ---------------------------------------------------------------------------------------------------------------- preds
def eval_preds(p: dict, sidx: SplitIndex, src: str) -> dict:
  cfg = p.get("config") or {}
  mode = _cfg_get(cfg, "mode", "eval_mode") or (p.get("diagnostics") or {}).get("eval_mode")
  out = {"source": src, "model": p.get("model"), "role": role_of(p.get("model"), cfg, p), "mode": MODE_ALIASES.get(mode, mode),
         "calibrated": bool(_cfg_get(cfg, "calibrated") or False), "top_k": _cfg_get(cfg, "top_k"), "diagnostics": p.get("diagnostics") or {},
         "violations": [], "regret_mismatches": 0, "splits": {}}
  for split in ("val", "test_ood"):
    d = (p.get("splits") or {}).get(split) or {}
    rows, roll = d.get("rows") or [], d.get("rollout") or []
    out["violations"] += sidx.violations(rows, split, f"{src}:{split}.rows") + sidx.violations(roll, split, f"{src}:{split}.rollout")
    regs = []
    for r in roll:
      reg = r["true_best_log_speedup"] - r["pred_selected_log_speedup"] if _fin(r.get("true_best_log_speedup")) and _fin(r.get("pred_selected_log_speedup")) else None
      if reg is not None and _fin(r.get("regret")) and abs(reg - r["regret"]) > 1e-6 * max(1.0, abs(reg)): out["regret_mismatches"] += 1
      regs.append((r.get("horizon"), r.get("model_family"), reg, r.get("spearman")))
    per_h = {}
    for h in HORIZONS:
      hr = [x for x in regs if x[0] == h]
      per_h[h] = {"n": len(hr), "mean_regret": _mean([x[2] for x in hr]), "median_regret": _median([x[2] for x in hr]),
                  "mean_spearman": _mean([x[3] for x in hr]), "top1_hit": _mean([float(x[2] <= 1e-9) for x in hr if _fin(x[2])])}
    have_all = all(per_h[h]["mean_regret"] is not None for h in HORIZONS)
    fams = sorted({x[1] for x in regs if x[1]})
    per_fam = {f: _mean([_mean([x[2] for x in regs if x[1] == f and x[0] == h]) for h in HORIZONS]) for f in fams}
    t, pr = [r.get("true_log_speedup") for r in rows], [r.get("pred_log_speedup") for r in rows]
    out["splits"][split] = {
      "n_rows": len(rows), "n_rollout": len(roll), "n_kernels": len({r.get("kernel_hash") for r in rows} | {r.get("kernel_hash") for r in roll}),
      "mae_log_speedup": _mean([abs(a - b) for a, b in zip(t, pr) if _fin(a) and _fin(b)]), "spearman_rows": spearman(t, pr),
      "valid_auroc_rows": auroc([r.get("true_valid") for r in rows], [r.get("pred_valid_prob") for r in rows]),
      "per_horizon": per_h, "all_horizons_present": have_all,
      "mean_regret_H1_4": _mean([per_h[h]["mean_regret"] for h in HORIZONS]) if have_all else None,
      "per_family_mean_regret_H1_4": per_fam}
  return out


# ---------------------------------------------------------------------------------------------------------------- search
def eval_search(s: dict, sidx: SplitIndex, src: str, cap_min: float, wall_max: float) -> dict:
  ks = s.get("kernels") or []
  out = {"source": src, "method": s.get("method"), "role": role_of(s.get("method"), s, None), "mode": MODE_ALIASES.get(s.get("mode"), s.get("mode")),
         "top_k": s.get("top_k"), "calibrated": bool(s.get("calibrated", False)), "violations": [], "field_mismatches": [],
         "n_kernels_in_file": len(ks)}
  out["violations"] = sidx.violations(ks, "test_ood", src)
  ood = [k for k in ks if k.get("kernel_hash") in sidx.ood and k.get("model_family") == sidx.fam.get(k.get("kernel_hash"))]
  recs = []
  for k in ood:
    h, m, b = k.get("heuristic_us"), k.get("method_best_us"), k.get("beam4_best_us")
    sm = h / m if _fin(h) and _fin(m) and m > 0 else None
    sb = h / b if _fin(h) and _fin(b) and b > 0 else None
    ok = bool(k.get("valid")) and _fin(k.get("num_err_max")) and sm is not None
    mw, bw = k.get("method_wall_s"), k.get("beam4_wall_s")
    wf = mw / bw if _fin(mw) and _fin(bw) and bw > 0 else None
    for fld, mine in (("speedup_vs_heuristic", sm), ("wall_time_fraction", wf)):
      if _fin(k.get(fld)) and mine is not None and abs(k[fld] - mine) > REL_TOL * max(1.0, abs(mine)):
        out["field_mismatches"].append(f"{k.get('kernel_hash', '')[:12]}.{fld}: file {k[fld]} vs recomputed {mine}")
    if sm is None or sb is None or wf is None: out["field_mismatches"].append(f"{k.get('kernel_hash', '')[:12]}: missing/non-positive timing fields")
    eff = sm if ok else 1.0
    recs.append({"fam": k.get("model_family"), "ok": ok, "sm": sm, "sb": sb, "eff": eff, "wf": wf, "mw": mw, "bw": bw,
                 "ratio": eff / sb if sb else None, "excess": (eff - 1) / (sb - 1) if sb and sb > 1 + 1e-9 else None,
                 "num_compiled": k.get("num_compiled")})

  def fastp(rs):
    return {f"fast_{p}": (sum(1 for r in rs if r["ok"] and r["sm"] >= p - 1e-12) / len(rs) if rs else None) for p in PS}
  cap = (_geomean([r["eff"] for r in recs]) / _geomean([r["sb"] for r in recs])) if recs and _geomean([r["sb"] for r in recs]) else None
  tot_b = sum(r["bw"] for r in recs if _fin(r["bw"]))
  wall = sum(r["mw"] for r in recs if _fin(r["mw"])) / tot_b if tot_b > 0 else None
  out.update({
    "n_ood_kernels": len(recs), "n_valid": sum(r["ok"] for r in recs), "fast_p": {"overall": fastp(recs),
                **{f: fastp([r for r in recs if r["fam"] == f]) for f in OOD_FAMILIES}},
    "per_family_n": {f: sum(1 for r in recs if r["fam"] == f) for f in OOD_FAMILIES},
    "geomean_speedup_method": _geomean([r["eff"] for r in recs]), "geomean_speedup_beam4": _geomean([r["sb"] for r in recs]),
    "speedup_capture": cap, "beam4_speedup_fraction": {"ratio_median": _median([r["ratio"] for r in recs]),
                                                       "ratio_mean": _mean([r["ratio"] for r in recs]),
                                                       "excess_median": _median([r["excess"] for r in recs]),
                                                       "excess_mean": _mean([r["excess"] for r in recs])},
    "wall_time_fraction": wall, "wall_time_fraction_per_kernel": {"median": _median([r["wf"] for r in recs]), "mean": _mean([r["wf"] for r in recs])},
    "mean_num_compiled": _mean([r["num_compiled"] for r in recs])})
  out["meets_gate2_efficiency"] = bool(recs) and cap is not None and wall is not None and cap >= cap_min and wall <= wall_max
  return out


# ---------------------------------------------------------------------------------------------------------------- card
def build_card(pred_docs, search_docs, splits: dict, tie_tol=0.02, cap_min=0.95, wall_max=0.20, min_eff_rank=2.0, min_op_acc=0.25) -> dict:
  sidx = SplitIndex(splits)
  P = [eval_preds(d, sidx, src) for src, d in pred_docs]
  S = [eval_search(d, sidx, src, cap_min, wall_max) for src, d in search_docs]
  score = lambda e: e["splits"]["test_ood"]["mean_regret_H1_4"]
  vscore = lambda e: e["splits"]["val"]["mean_regret_H1_4"]
  best = {}
  for role in ("C", "B1", "B2"):  # anti-leakage: the representative variant per role is SELECTED ON VAL, then scored on test_ood
    cands = [e for e in P if e["role"] == role and score(e) is not None and vscore(e) is not None]
    best[role] = min(cands, key=lambda e: (vscore(e), e["source"])) if cands else None
  # calibrated vs uncalibrated pairs (same model+mode)
  calib = []
  for e in P:
    if e["calibrated"]:
      u = next((x for x in P if not x["calibrated"] and x["model"] == e["model"] and x["mode"] == e["mode"]), None)
      if u and score(u) is not None and score(e) is not None:
        calib.append({"model": e["model"], "mode": e["mode"], "top_k": e["top_k"], "uncalibrated_regret": score(u), "calibrated_regret": score(e),
                      "regret_reduction": (score(u) - score(e)) / score(u) if score(u) > 0 else None})
  for e in S:
    if e["calibrated"]:
      u = next((x for x in S if not x["calibrated"] and x["method"] == e["method"] and x["mode"] == e["mode"]), None)
      if u: calib.append({"search_method": e["method"], "mode": e["mode"], "top_k": e["top_k"], "uncalibrated_fast_1.25": u["fast_p"]["overall"]["fast_1.25"],
                          "calibrated_fast_1.25": e["fast_p"]["overall"]["fast_1.25"], "uncalibrated_capture": u["speedup_capture"],
                          "calibrated_capture": e["speedup_capture"]})
  viol = [v for e in P + S for v in e["violations"]]
  mism = [m for e in S for m in e["field_mismatches"]] + [f"{e['source']}: {e['regret_mismatches']} regret mismatches" for e in P if e["regret_mismatches"]]
  c_search = [e for e in S if e["role"] == "C"]
  b_search = [e for e in S if e["role"] in ("B1", "B2")]
  best_cs = max(c_search, key=lambda e: e["geomean_speedup_method"] or 0) if c_search else None

  def beats(c, b):  # strict improvement by more than tie_tol (relative to |baseline regret|); a tie => False => Pivot
    if c is None or b is None: return False
    return score(c) < score(b) - tie_tol * abs(score(b)) - 1e-12
  diag = (best["C"] or {}).get("diagnostics") or {}
  checks = {
    "inputs_present": all(best[r] is not None for r in ("C", "B1", "B2")) and bool(c_search),
    "no_split_leakage": not viol,
    "inputs_consistent": not mism,
    "c_beats_b1_ood_regret": beats(best["C"], best["B1"]),
    "c_beats_b2_ood_regret": beats(best["C"], best["B2"]),
    "c_search_efficiency_95pct_in_20pct_wall": any(e["meets_gate2_efficiency"] for e in c_search),
    "c_search_not_beaten_by_baselines": best_cs is not None and all((best_cs["geomean_speedup_method"] or 0) > (b["geomean_speedup_method"] or 0) for b in b_search),
    "jepa_diagnostics_non_collapsed": _fin(diag.get("effective_rank")) and diag["effective_rank"] >= min_eff_rank
                                      and _fin(diag.get("invdyn_op_acc")) and diag["invdyn_op_acc"] > min_op_acc,
  }
  passed = all(checks.values())
  return {"gate": "gate2", "verifier": "worker4b/benchmark_card.py", "gate2_passed": passed, "verdict": "GO" if passed else "PIVOT",
          "failed_checks": [k for k, v in checks.items() if not v], "checks": checks,
          "thresholds": {"speedup_capture_min": cap_min, "wall_time_fraction_max": wall_max, "tie_tol_rel": tie_tol,
                         "min_effective_rank": min_eff_rank, "min_invdyn_op_acc": min_op_acc},
          "best_by_role": {r: (None if e is None else {"model": e["model"], "mode": e["mode"], "calibrated": e["calibrated"],
                                                       "val_mean_regret_H1_4": vscore(e), "ood_mean_regret_H1_4": score(e),
                                                       "source": e["source"]}) for r, e in best.items()},
          "best_c_search": None if best_cs is None else best_cs["method"] + (f"[{best_cs['mode']}]" if best_cs["mode"] else ""),
          "preds": P, "search": S, "calibration": calib, "violations": viol[:50], "n_violations": len(viol),
          "mismatches": mism[:50], "n_mismatches": len(mism),
          "splits_meta": {k: splits.get(k) for k in ("version", "seed", "counts", "sha256_integrity")}}


def render_md(card: dict) -> str:
  L = ["# Tier-1 Benchmarks — Graph-JEPA world model vs. baselines", "",
       f"**Gate 2 verdict: {'GO ✅' if card['gate2_passed'] else 'PIVOT ❌'}**  ", f"Generated {time.strftime('%Y-%m-%d %H:%M:%S %Z')} by `src/eval/benchmark_card.py` (Worker 4B, independent).  ",
       f"Splits: `{card['splits_meta'].get('version')}` seed={card['splits_meta'].get('seed')} counts={card['splits_meta'].get('counts')} sha256=`{str(card['splits_meta'].get('sha256_integrity'))[:16]}…`", "",
       "## Gate 2 checks", "", "| check | result |", "|---|---|"]
  L += [f"| `{k}` | {_fmt(v)} |" for k, v in card["checks"].items()]
  t = card["thresholds"]
  L += ["", f"Criterion: ≥ {100 * t['speedup_capture_min']:.0f}% of BEAM=4 speedup (geomean ratio, invalid → 1.0×) in ≤ {100 * t['wall_time_fraction_max']:.0f}% of BEAM=4 wall-clock (Σ method / Σ beam); "
        f"Candidate C must beat each baseline's OOD regret by > {100 * t['tie_tol_rel']:.0f}% (relative; ties → Pivot).", "",
        "## Live search on held-out OOD kernels", "",
        "| method | role | mode | K | calib | n | valid | fast_1.0 | fast_1.25 | fast_1.5 | geomean× | BEAM4 geomean× | capture | capture med (ratio) | wall frac Σ | wall frac med | meets |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
  for e in card["search"]:
    f = e["fast_p"]["overall"]
    L.append(f"| {e['method']} | {e['role']} | {e['mode'] or '–'} | {e['top_k'] or '–'} | {_fmt(e['calibrated'])} | {e['n_ood_kernels']} | {e['n_valid']} | "
             f"{_fmt(f['fast_1.0'], pct=True)} | {_fmt(f['fast_1.25'], pct=True)} | {_fmt(f['fast_1.5'], pct=True)} | {_fmt(e['geomean_speedup_method'])} | "
             f"{_fmt(e['geomean_speedup_beam4'])} | {_fmt(e['speedup_capture'], pct=True)} | {_fmt(e['beam4_speedup_fraction']['ratio_median'], pct=True)} | "
             f"{_fmt(e['wall_time_fraction'], pct=True)} | {_fmt(e['wall_time_fraction_per_kernel']['median'], pct=True)} | {_fmt(e['meets_gate2_efficiency'])} |")
  L += ["", "### fast_p per held-out family", "", "| method | mode | " + " | ".join(f"{fam} f1.0 / f1.25 / f1.5 (n)" for fam in OOD_FAMILIES) + " |",
        "|---|---|" + "---|" * len(OOD_FAMILIES)]
  for e in card["search"]:
    cells = [f"{_fmt(e['fast_p'][fam]['fast_1.0'], pct=True)} / {_fmt(e['fast_p'][fam]['fast_1.25'], pct=True)} / {_fmt(e['fast_p'][fam]['fast_1.5'], pct=True)} ({e['per_family_n'][fam]})" for fam in OOD_FAMILIES]
    L.append(f"| {e['method']}{' (cal)' if e['calibrated'] else ''} | {e['mode'] or '–'} | " + " | ".join(cells) + " |")
  L += ["", "## Offline multi-step regret (test_ood; regret = true best − selected, log-speedup)", "",
        "| model | role | mode | calib | " + " | ".join(f"H={h}" for h in HORIZONS) + " | mean H1–4 | " + " | ".join(OOD_FAMILIES) + " | val mean H1–4 | ρ rows (ood) | MAE (ood) | valid AUROC (ood) |",
        "|---|---|---|---|" + "---|" * (len(HORIZONS) + 1 + len(OOD_FAMILIES) + 4)]
  for e in sorted(card["preds"], key=lambda e: (e["role"], e["model"] or "", str(e["mode"]))):
    o, v = e["splits"]["test_ood"], e["splits"]["val"]
    L.append(f"| {e['model']} | {e['role']} | {e['mode'] or '–'} | {_fmt(e['calibrated'])} | " + " | ".join(_fmt(o["per_horizon"][h]["mean_regret"], 4) for h in HORIZONS)
             + f" | **{_fmt(o['mean_regret_H1_4'], 4)}** | " + " | ".join(_fmt(o["per_family_mean_regret_H1_4"].get(f), 4) for f in OOD_FAMILIES)
             + f" | {_fmt(v['mean_regret_H1_4'], 4)} | {_fmt(o['spearman_rows'])} | {_fmt(o['mae_log_speedup'], 4)} | {_fmt(o['valid_auroc_rows'])} |")
  L += ["", "Representative per role (selected on val, scored on test_ood): " + "; ".join(f"**{r}** = {b['model']} [{b['mode'] or '–'}{', calibrated' if b['calibrated'] else ''}] → val {_fmt(b['val_mean_regret_H1_4'], 4)} / OOD {_fmt(b['ood_mean_regret_H1_4'], 4)}"
                                         if b else f"**{r}** = missing" for r, b in card["best_by_role"].items()), ""]
  if card["calibration"]:
    L += ["## Calibrated vs. uncalibrated top-K", "", "| entry | mode | K | uncalibrated | calibrated | reduction |", "|---|---|---|---|---|---|"]
    for c in card["calibration"]:
      if "model" in c:
        L.append(f"| {c['model']} (regret) | {c['mode'] or '–'} | {c['top_k'] or '–'} | {_fmt(c['uncalibrated_regret'], 4)} | {_fmt(c['calibrated_regret'], 4)} | {_fmt(c['regret_reduction'], pct=True)} |")
      else:
        L.append(f"| {c['search_method']} (fast_1.25 / capture) | {c['mode'] or '–'} | {c['top_k'] or '–'} | {_fmt(c['uncalibrated_fast_1.25'], pct=True)} / {_fmt(c['uncalibrated_capture'], pct=True)} | "
                 f"{_fmt(c['calibrated_fast_1.25'], pct=True)} / {_fmt(c['calibrated_capture'], pct=True)} | – |")
    L.append("")
  L += ["## JEPA diagnostics", "", "| model | mode | effective_rank | invdyn_op_acc | invdyn_axis_acc | valid_auroc |", "|---|---|---|---|---|---|"]
  for e in card["preds"]:
    if e["role"] == "C":
      d = e["diagnostics"]
      L.append(f"| {e['model']}{' (cal)' if e['calibrated'] else ''} | {e['mode'] or '–'} | {_fmt(d.get('effective_rank'), 2)} | {_fmt(d.get('invdyn_op_acc'))} | {_fmt(d.get('invdyn_axis_acc'))} | {_fmt(d.get('valid_auroc'))} |")
  if card["n_violations"] or card["n_mismatches"]:
    L += ["", "## Integrity problems (fail closed)", ""] + [f"- {x}" for x in (card["violations"][:20] + card["mismatches"][:20])]
  L += ["", "## Methodology", "",
        "- fast_p: fraction of held-out OOD kernels (splits.json `test_ood`) where the method's schedule is numerically valid (valid flag and finite `num_err_max`) and achieves ≥ p× over the `heuristic.py` schedule.",
        "- Speedups recomputed from raw `heuristic_us`, `method_best_us`, `beam4_best_us`; invalid method results fall back to 1.0× in the capture aggregate. Timing in the inputs is produced under the AGENTS.md hygiene rules (GPU lock, 96 MiB L2 flush, sync, median of repeats).",
        "- Regret is recomputed from `true_best_log_speedup − pred_selected_log_speedup`; the representative variant per role is selected on the val split only (never on test_ood).",
        "- Any kernel whose split/family disagrees with splits.json, or any inconsistent derived field, fails the gate.", ""]
  return "\n".join(L)


def main(argv=None) -> int:
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument("--preds", nargs="+", default=[]); ap.add_argument("--search", nargs="+", default=[])
  ap.add_argument("--splits", required=True)
  ap.add_argument("--out-md", default=str(Path(__file__).resolve().parents[2] / "docs" / "benchmarks.md"))
  ap.add_argument("--out-json", required=True)
  ap.add_argument("--tie-tol", type=float, default=0.02); ap.add_argument("--capture-min", type=float, default=0.95)
  ap.add_argument("--wall-max", type=float, default=0.20); ap.add_argument("--min-effective-rank", type=float, default=2.0)
  ap.add_argument("--min-invdyn-op-acc", type=float, default=0.25)
  a = ap.parse_args(argv)
  load = lambda ps: [(p, json.loads(Path(p).read_text())) for p in ps]
  card = build_card(load(a.preds), load(a.search), json.loads(Path(a.splits).read_text()), a.tie_tol, a.capture_min, a.wall_max,
                    a.min_effective_rank, a.min_invdyn_op_acc)
  card["argv"] = sys.argv
  for p, txt in ((a.out_md, render_md(card)), (a.out_json, json.dumps(card, indent=1, default=str) + "\n")):
    Path(p).parent.mkdir(parents=True, exist_ok=True); Path(p).write_text(txt)
  print(json.dumps({"gate2_passed": card["gate2_passed"], "verdict": card["verdict"], "failed_checks": card["failed_checks"],
                    "out_md": a.out_md, "out_json": a.out_json}))
  return 0 if card["gate2_passed"] else 1


if __name__ == "__main__":
  sys.exit(main())
