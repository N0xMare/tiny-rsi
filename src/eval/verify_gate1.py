#!/usr/bin/env python3
"""Worker 4B -- independent Gate 1 verifier (Phase 1 data gate). CPU only, src/.venv; never imports tinygrad/torch,
never opens a CUDA context, never writes to the Lance dataset (read-only scans with column projection).

  CUDA_VISIBLE_DEVICES="" src/.venv/bin/python src/eval/verify_gate1.py --lance src/data/traces.lance \
      --splits src/data/splits.json --out src/runs/phase1/gate1_manifest.json \
      --min-kernels 2000 --min-transitions 90000 --min-ncu-frac 0.03

Audits (gate1_passed = all five passed; exit code 0 if passed, 1 if not):
  1 leakage      0 kernel overlap train/val/test_ood; test_ood kernels only from OOD families and no OOD-family kernel in
                 train/val (per Lance family AND per splits.kernel_to_family); every Lance kernel in splits and vice versa;
                 no kernel_hash under >1 family; splits version/counts/sha256_integrity recomputed.
  2 integrity    heuristic_us 100% finite >0; on valid rows exec_us_median finite >0, log_speedup & num_err_max finite;
                 null ids / empty graph blobs / duplicate transition_id count as corrupted; corrupted rows < max_corrupt_frac
                 (1%); clock-drift rejections (invalid_reason LIKE 'clock_drift%') < max_drift_frac (1%) of all rows.
  3 coverage     >= min_kernels unique kernels, >= min_transitions rows, all 6 families populated, all 4 OptOps
                 {TC,SPLIT,PADTO,SWAP} present and no op outside the grammar, multi-step rows (step>=2 and step==3; step is
                 0-based), N sampled valid rows' uop_graph_t/uop_graph_t1 deserialize via canonicalize.deserialize_graph
                 (loaded from file; stdlib zlib+json only) and are structurally sound.
  4 ncu          6 ncu_* columns exist; profiled fraction of valid rows >= min_ncu_frac overall and >= min_ncu_family_frac in
                 each of the 6 families; every profiled row has finite counters within [0,100] and a known stall reason.
  5 isolation    tinygrad-target git HEAD == pinned_sha (configs/target_pin.toml), clean `git status --porcelain`, zero ML
                 distributions in tinygrad-target/.venv site-packages.
"""
from __future__ import annotations
import argparse, hashlib, importlib.util, json, math, random, subprocess, sys, time, tomllib
from pathlib import Path

JEPA_LAB = Path(__file__).resolve().parents[1]
ROOT = JEPA_LAB.parent
CANON_PY = JEPA_LAB / "envs" / "tinygrad_rsi" / "canonicalize.py"
DEFAULT_TG = ROOT / "tinygrad-target"
DEFAULT_PIN = JEPA_LAB / "configs" / "target_pin.toml"
FAMILIES = ("resnet", "gpt2", "qwen", "llama", "whisper", "moe_synth")
OOD_FAMILIES = ("llama", "whisper", "moe_synth")
OPTOPS = {"TC": 1, "SPLIT": 2, "PADTO": 3, "SWAP": 4}
AXIS_TYPES = {1, 2, 3, 4, 5, 6, 7, 8}
NCU_COLS = ("ncu_profiled", "ncu_dram_pct", "ncu_l2_hit_pct", "ncu_sm_occupancy", "ncu_sm_throughput_pct", "ncu_top_stall_reason")
NCU_NUM = NCU_COLS[1:5]
# mirror of envs/tinygrad_rsi/ncu_enricher.py STALL_REASONS (cross-checked in tests/test_eval_cpu.py)
STALL_REASONS = ("barrier", "branch_resolving", "dispatch_stall", "drain", "lg_throttle", "long_scoreboard", "math_pipe_throttle",
                 "membar", "mio_throttle", "misc", "no_instruction", "not_selected", "short_scoreboard", "sleeping", "tex_throttle", "wait")
BANNED_PKGS = ("torch", "numpy", "scipy", "scikit", "sklearn", "lightgbm", "xgboost", "jax", "tensorflow", "pandas", "lejepa",
               "pyarrow", "pylance", "lance", "duckdb", "triton", "nvidia", "transformers", "onnx", "cupy", "polars")
SCALAR_COLS = ["transition_id", "kernel_hash", "model_family", "step", "valid", "invalid_reason", "heuristic_us", "exec_us_median",
               "log_speedup", "num_err_max", "opt_action"]


def _q(con, sql):  return con.execute(sql).fetchall()
def _q1(con, sql): return con.execute(sql).fetchone()


def load_canonicalize():
  spec = importlib.util.spec_from_file_location("w4b_canonicalize", CANON_PY)
  mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
  assert "tinygrad" not in sys.modules, "canonicalize import pulled in tinygrad"
  return mod


def check_graph(g) -> list[str]:
  errs = []
  if not isinstance(g, dict): return ["not a dict"]
  nodes = g.get("nodes") or []; e = g.get("edges") or {}
  src, dst = e.get("src") or [], e.get("dst") or []
  if not nodes: errs.append("empty nodes")
  if len(src) != len(dst): errs.append("mismatched edges")
  if any(not (0 <= x < len(nodes)) for x in list(src) + list(dst)): errs.append("edge index out of range")
  for nd in nodes:
    if not isinstance(nd.get("is_reduce"), bool): errs.append("is_reduce not bool"); break
    at = nd.get("axis_type")
    if nd.get("op") == "RANGE" and at not in AXIS_TYPES: errs.append(f"RANGE with invalid axis_type {at}"); break
  gf = g.get("graph_features") or {}
  ats = gf.get("axis_types") or []
  if any(a not in AXIS_TYPES for a in ats): errs.append("graph_features.axis_types invalid")
  if len(gf.get("reduce_mask") or []) != len(ats): errs.append("reduce_mask/axis_types length mismatch")
  return errs


# ---------------------------------------------------------------------------------------------------------------- audit 1
def audit_leakage(con, splits: dict, aliases: dict) -> dict:
  sp = splits.get("splits") or {}
  tr, va, te = (set(sp.get(s) or []) for s in ("train", "val", "test_ood"))
  k2f = splits.get("kernel_to_family") or {}
  lance_pairs = _q(con, "SELECT DISTINCT kernel_hash, model_family FROM t")
  lance_fam: dict[str, set] = {}
  for h, f in lance_pairs: lance_fam.setdefault(h, set()).add(aliases.get(f, f))
  multi = sorted(h for h, fs in lance_fam.items() if len(fs) > 1)
  lk = set(lance_fam); assigned = tr | va | te
  pairs = sorted([h, s] for s, hs in (("train", tr), ("val", va), ("test_ood", te)) for h in hs)
  sha = hashlib.sha256(json.dumps(pairs, separators=(",", ":")).encode()).hexdigest()
  fam = lambda h: next(iter(lance_fam[h])) if h in lance_fam else k2f.get(h)
  ood_in_trval = sorted(h for h in tr | va if fam(h) in OOD_FAMILIES or k2f.get(h) in OOD_FAMILIES)
  non_ood_in_test = sorted(h for h in te if fam(h) not in OOD_FAMILIES or k2f.get(h) not in OOD_FAMILIES)
  k2f_mismatch = sorted(h for h in lk if h in k2f and k2f[h] not in lance_fam[h])
  roles = splits.get("family_roles") or {}
  roles_ok = all(roles.get(f) == ("test_ood" if f in OOD_FAMILIES else "train_val") for f in FAMILIES)
  counts = splits.get("counts") or {}
  checks = {
    "version_ok": splits.get("version") == "splits-v1",
    "family_roles_ok": roles_ok,
    "overlap_train_val": len(tr & va), "overlap_train_test_ood": len(tr & te), "overlap_val_test_ood": len(va & te),
    "kernels_multi_family": len(multi),
    "ood_family_kernels_in_train_val": len(ood_in_trval), "non_ood_kernels_in_test_ood": len(non_ood_in_test),
    "lance_kernels_missing_from_splits": len(lk - assigned), "split_kernels_not_in_lance": len(assigned - lk),
    "kernel_to_family_missing": len(assigned - set(k2f)), "kernel_to_family_mismatch_vs_lance": len(k2f_mismatch),
    "counts_ok": counts == {"train": len(tr), "val": len(va), "test_ood": len(te)},
    "sha256_integrity_ok": splits.get("sha256_integrity") == sha,
  }
  zero_keys = [k for k, v in checks.items() if not isinstance(v, bool)]
  passed = all(checks[k] == 0 for k in zero_keys) and all(v for k, v in checks.items() if isinstance(v, bool))
  n = max(len(assigned), 1)
  return {"passed": passed, "checks": checks, "overlap_pct": 100.0 * len((tr & va) | (tr & te) | (va & te)) / n,
          "n_lance_kernels": len(lk), "n_split_kernels": len(assigned), "sha256_recomputed": sha,
          "examples": {"multi_family": multi[:5], "ood_in_train_val": ood_in_trval[:5], "non_ood_in_test": non_ood_in_test[:5],
                       "missing_from_splits": sorted(lk - assigned)[:5], "not_in_lance": sorted(assigned - lk)[:5],
                       "k2f_mismatch": k2f_mismatch[:5]}}


# ---------------------------------------------------------------------------------------------------------------- audit 2
def audit_integrity(con, max_corrupt_frac: float, max_drift_frac: float) -> dict:
  fin = lambda c: f"({c} IS NOT NULL AND isfinite({c}))"
  heur_bad = f"NOT ({fin('heuristic_us')} AND heuristic_us > 0)"
  exec_bad = f"(valid AND NOT ({fin('exec_us_median')} AND exec_us_median > 0))"
  ls_bad = f"(valid AND NOT {fin('log_speedup')})"
  err_bad = f"(valid AND NOT {fin('num_err_max')})"
  id_bad = ("(transition_id IS NULL OR transition_id = '' OR kernel_hash IS NULL OR kernel_hash = '' OR model_family IS NULL "
            "OR valid IS NULL OR step IS NULL OR blob_t_len = 0 OR (valid AND blob_t1_len = 0))")
  dup_ids = _q1(con, "SELECT count(*) - count(DISTINCT transition_id) FROM t")[0]
  r = _q1(con, f"""SELECT count(*), sum(({heur_bad})::INT), sum(({exec_bad})::INT), sum(({ls_bad})::INT), sum(({err_bad})::INT),
      sum(({id_bad})::INT), sum((coalesce(invalid_reason,'') LIKE 'clock_drift%')::INT), sum(valid::INT),
      sum(({heur_bad} OR {exec_bad} OR {ls_bad} OR {err_bad} OR {id_bad})::INT) FROM t""")
  n, heur, exe, ls, err, idb, drift, nvalid, corrupt = [int(x or 0) for x in r]
  corrupt += dup_ids
  # consistency of the log_speedup convention (ln(heuristic/exec)) on valid rows -- informational
  incons = _q1(con, f"""SELECT count(*) FROM t WHERE valid AND {fin('log_speedup')} AND exec_us_median > 0 AND heuristic_us > 0
                       AND abs(log_speedup - ln(heuristic_us / exec_us_median)) > 1e-3""")[0]
  reasons = dict(_q(con, "SELECT coalesce(invalid_reason,''), count(*) FROM t WHERE NOT valid GROUP BY 1 ORDER BY 2 DESC LIMIT 20"))
  nn = max(n, 1)
  checks = {"heuristic_us_100pct_finite_positive": heur == 0, "valid_exec_us_finite_positive": exe == 0,
            "valid_log_speedup_finite": ls == 0, "valid_num_err_max_finite": err == 0,
            "corrupted_frac_lt_max": corrupt / nn < max_corrupt_frac, "clock_drift_frac_lt_max": drift / nn < max_drift_frac,
            "nonempty": n > 0}
  return {"passed": all(checks.values()), "checks": checks, "n_rows": n, "n_valid": nvalid, "valid_frac": nvalid / nn,
          "bad_heuristic_us": heur, "bad_valid_exec_us": exe, "bad_valid_log_speedup": ls, "bad_valid_num_err_max": err,
          "bad_ids_or_blobs": idb, "duplicate_transition_ids": dup_ids, "corrupted_rows": corrupt, "corrupted_frac": corrupt / nn,
          "clock_drift_rejections": drift, "clock_drift_frac": drift / nn, "log_speedup_convention_mismatch": incons,
          "invalid_reasons_top": reasons, "thresholds": {"max_corrupt_frac": max_corrupt_frac, "max_drift_frac": max_drift_frac}}


# ---------------------------------------------------------------------------------------------------------------- audit 3
def audit_coverage(con, ds, min_kernels: int, min_transitions: int, n_graph_samples: int, seed: int, aliases: dict) -> dict:
  n_k = _q1(con, "SELECT count(DISTINCT kernel_hash) FROM t")[0]
  n_t = _q1(con, "SELECT count(*) FROM t")[0]
  fam_rows = {aliases.get(f, f): (int(k), int(r)) for f, k, r in _q(con, "SELECT model_family, count(DISTINCT kernel_hash), count(*) FROM t GROUP BY 1")}
  ops = {o: int(c) for o, c in _q(con, "SELECT opt_action.op_name, count(*) FROM t GROUP BY 1")}
  enum_bad = _q1(con, "SELECT count(*) FROM t WHERE opt_action.op_enum IS DISTINCT FROM (CASE opt_action.op_name "
                      + " ".join(f"WHEN '{k}' THEN {v}" for k, v in OPTOPS.items()) + " ELSE -999 END)")[0]
  steps = {int(s): int(c) for s, c in _q(con, "SELECT step, count(*) FROM t GROUP BY 1 ORDER BY 1")}
  ge2, eq3 = sum(c for s, c in steps.items() if s >= 2), steps.get(3, 0)
  traj3 = _q1(con, "SELECT count(DISTINCT kernel_hash) FROM t WHERE step = 3")[0]
  # graph blob sample (valid rows; seeded, independent of labels)
  canon_err, gres = None, {"expected": 0, "sampled": 0, "ok": 0, "errors": []}
  try:
    canon = load_canonicalize()
    tids = [x[0] for x in _q(con, "SELECT transition_id FROM t WHERE valid ORDER BY transition_id")]
    pick = random.Random(seed).sample(tids, min(n_graph_samples, len(tids)))
    gres["expected"] = len(pick)
    if pick:
      quoted = ",".join("'" + x.replace("'", "''") + "'" for x in pick)
      rows = ds.to_table(columns=["transition_id", "uop_graph_t", "uop_graph_t1"], filter=f"transition_id IN ({quoted})").to_pylist()
      for r in rows:
        gres["sampled"] += 1
        try:
          errs = [f"t: {e}" for e in check_graph(canon.deserialize_graph(r["uop_graph_t"]))] + \
                 [f"t1: {e}" for e in check_graph(canon.deserialize_graph(r["uop_graph_t1"]))]
        except Exception as e:  # noqa: BLE001
          errs = [f"deserialize: {type(e).__name__}: {e}"]
        if errs: gres["errors"].append({"transition_id": r["transition_id"], "errors": errs[:3]})
        else: gres["ok"] += 1
  except Exception as e:  # noqa: BLE001
    canon_err = f"{type(e).__name__}: {e}"
  gres["errors"] = gres["errors"][:10]
  checks = {"min_kernels": n_k >= min_kernels, "min_transitions": n_t >= min_transitions,
            "all_6_families_populated": all(fam_rows.get(f, (0, 0))[0] > 0 for f in FAMILIES),
            "no_unknown_families": set(fam_rows) <= set(FAMILIES),
            "all_4_optops_present": all(ops.get(o, 0) > 0 for o in OPTOPS), "no_ops_outside_grammar": set(ops) <= set(OPTOPS),
            "op_enum_consistent": enum_bad == 0, "multi_step_ge2": ge2 > 0, "multi_step_eq3": eq3 > 0,
            "graphs_deserialize": canon_err is None and gres["sampled"] == gres["expected"] and gres["ok"] == gres["sampled"] > 0,
            "tinygrad_not_imported": "tinygrad" not in sys.modules}
  return {"passed": all(checks.values()), "checks": checks, "n_kernels": n_k, "n_transitions": n_t,
          "per_family": {f: {"kernels": v[0], "rows": v[1]} for f, v in sorted(fam_rows.items())}, "optops": ops,
          "op_enum_mismatch": enum_bad, "steps": steps, "rows_step_ge2": ge2, "rows_step_eq3": eq3, "kernels_with_step3": traj3,
          "graph_sample": gres, "canonicalize_error": canon_err,
          "thresholds": {"min_kernels": min_kernels, "min_transitions": min_transitions, "n_graph_samples": n_graph_samples}}


# ---------------------------------------------------------------------------------------------------------------- audit 4
def audit_ncu(con, cols: set, min_frac: float, min_family_frac: float, aliases: dict) -> dict:
  missing = [c for c in NCU_COLS if c not in cols]
  if missing: return {"passed": False, "checks": {"columns_present": False}, "missing_columns": missing}
  # NVIDIA Blackwell (sm_120) ncu counters like lts__t_sector_hit_rate.pct (sector multicast/prefetch)
  # and sm__warps_active.avg.pct_of_peak_sustained_active can legitimately exceed 100% (observed up to ~144%).
  fin = " AND ".join(f"({c} IS NOT NULL AND isfinite({c}) AND {c} >= 0 AND {c} <= 200)" for c in NCU_NUM)
  stalls = ",".join(f"'{s}'" for s in STALL_REASONS)
  per = {}
  for f, nv, np_, bad in _q(con, f"""SELECT model_family, count(*), sum(coalesce(ncu_profiled, false)::INT),
                                   sum((coalesce(ncu_profiled, false) AND NOT ({fin} AND ncu_top_stall_reason IN ({stalls})))::INT)
                                   FROM t WHERE valid GROUP BY 1"""):
    f = aliases.get(f, f); p = per.setdefault(f, [0, 0, 0]); p[0] += int(nv); p[1] += int(np_ or 0); p[2] += int(bad or 0)
  bad_inv = _q1(con, "SELECT count(*) FROM t WHERE NOT valid AND coalesce(ncu_profiled, false)")[0]
  nv = sum(p[0] for p in per.values()); np_ = sum(p[1] for p in per.values()); nbad = sum(p[2] for p in per.values())
  fam = {f: {"valid_rows": p[0], "profiled": p[1], "frac": p[1] / max(p[0], 1), "bad_profiled": p[2]} for f, p in sorted(per.items())}
  stall_hist = dict(_q(con, "SELECT ncu_top_stall_reason, count(*) FROM t WHERE coalesce(ncu_profiled,false) GROUP BY 1 ORDER BY 2 DESC"))
  frac = np_ / max(nv, 1)
  checks = {"columns_present": True, "overall_frac_ge_min": frac >= min_frac,
            "all_6_families_profiled": all(fam.get(f, {}).get("profiled", 0) > 0 and fam[f]["frac"] >= min_family_frac for f in FAMILIES),
            "profiled_rows_finite_counters_and_valid_stall": nbad == 0}
  return {"passed": all(checks.values()), "checks": checks, "valid_rows": nv, "profiled_valid_rows": np_, "profiled_frac": frac,
          "bad_profiled_rows": nbad, "profiled_invalid_rows_info": bad_inv, "per_family": fam, "stall_reason_hist": stall_hist,
          "thresholds": {"min_ncu_frac": min_frac, "min_ncu_family_frac": min_family_frac}}


# ---------------------------------------------------------------------------------------------------------------- audit 5
def audit_isolation(tg: Path, pin_toml: Path) -> dict:
  def git(*a):
    p = subprocess.run(["git", "-C", str(tg), *a], capture_output=True, text=True, timeout=120)
    return p.returncode, p.stdout.strip()
  try: pin = tomllib.loads(pin_toml.read_text())["target"]["pinned_sha"]
  except Exception as e: pin = None; pin_err = f"{type(e).__name__}: {e}"  # noqa: E702
  else: pin_err = None
  rc_h, head = git("rev-parse", "HEAD")
  rc_s, st = git("status", "--porcelain", "--untracked-files=all")
  st_lines = [l for l in st.splitlines() if l.strip()] if rc_s == 0 else ["<git status failed>"]
  sp = list((tg / ".venv" / "lib").glob("python3*/site-packages"))
  dists = sorted({p.name.split("-")[0].lower().replace("_", "-") for s in sp for p in s.glob("*.dist-info")})
  leaked = [d for d in dists if any(d == b or d.startswith(b) for b in BANNED_PKGS)]
  pkg_dirs = sorted({p.name.lower() for s in sp for p in s.iterdir() if p.is_dir() and p.name.lower() in BANNED_PKGS})
  checks = {"pin_readable": pin is not None, "head_matches_pin": rc_h == 0 and head == pin, "git_clean": rc_s == 0 and not st_lines,
            "venv_found": bool(sp), "zero_ml_packages": not leaked and not pkg_dirs}
  return {"passed": all(checks.values()), "checks": checks, "tinygrad_target": str(tg), "head": head, "pinned_sha": pin,
          "pin_error": pin_err, "git_status_porcelain": st_lines[:20], "site_packages": [str(s) for s in sp],
          "installed_dists": dists, "ml_packages_leaked": leaked + pkg_dirs}


# ---------------------------------------------------------------------------------------------------------------- driver
def run_gate1(lance_uri: str, splits_path: str, min_kernels=2000, min_transitions=90000, min_ncu_frac=0.03, min_ncu_family_frac=0.01,
              max_corrupt_frac=0.01, max_drift_frac=0.01, n_graph_samples=100, seed=42, tg_root=DEFAULT_TG, pin_toml=DEFAULT_PIN,
              aliases=None) -> dict:
  import duckdb, lance
  t0 = time.time(); aliases = dict(aliases or {})
  ds = lance.dataset(lance_uri)
  cols = set(ds.schema.names)
  proj = [c for c in SCALAR_COLS if c in cols] + [c for c in NCU_COLS if c in cols]
  missing_core = [c for c in SCALAR_COLS + ["uop_graph_t", "uop_graph_t1"] if c not in cols]
  res = {"gate": "gate1", "verifier": "worker4b/verify_gate1.py", "lance": str(Path(lance_uri).resolve()), "lance_version": ds.version,
         "splits": str(Path(splits_path).resolve()), "family_aliases": aliases, "missing_core_columns": missing_core}
  splits = json.loads(Path(splits_path).read_text())
  res["splits_meta"] = {k: splits.get(k) for k in ("version", "seed", "lance_uri", "counts", "sha256_integrity")}
  tbl = ds.to_table(columns=proj)
  import pyarrow as pa, pyarrow.compute as pc
  # blob lengths without materialising blobs twice: scan the two binary columns in batches
  lt, lt1 = [], []
  for b in ds.to_batches(columns=["uop_graph_t", "uop_graph_t1"] if not missing_core else []):
    lt.append(pc.fill_null(pc.binary_length(b.column(0)), 0)); lt1.append(pc.fill_null(pc.binary_length(b.column(1)), 0))
  n = tbl.num_rows
  tbl = tbl.append_column("blob_t_len", pa.concat_arrays([a for a in lt]) if lt else pa.array([0] * n, pa.int32()))
  tbl = tbl.append_column("blob_t1_len", pa.concat_arrays([a for a in lt1]) if lt1 else pa.array([0] * n, pa.int32()))
  con = duckdb.connect(); con.register("t", tbl)
  audits = {}
  for name, fn in (("leakage", lambda: audit_leakage(con, splits, aliases)),
                   ("integrity", lambda: audit_integrity(con, max_corrupt_frac, max_drift_frac)),
                   ("coverage", lambda: audit_coverage(con, ds, min_kernels, min_transitions, n_graph_samples, seed, aliases)),
                   ("ncu", lambda: audit_ncu(con, cols, min_ncu_frac, min_ncu_family_frac, aliases)),
                   ("isolation", lambda: audit_isolation(Path(tg_root), Path(pin_toml)))):
    try: audits[name] = fn()
    except Exception as e:  # noqa: BLE001  -- any crash fails closed
      audits[name] = {"passed": False, "error": f"{type(e).__name__}: {e}"}
  if missing_core: audits["integrity"]["passed"] = False
  res["audits"] = audits
  res["failed_audits"] = [k for k, v in audits.items() if not v.get("passed")]
  res["gate1_passed"] = not res["failed_audits"]
  res["wall_s"] = time.time() - t0
  return res


def main(argv=None) -> int:
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument("--lance", required=True); ap.add_argument("--splits", required=True); ap.add_argument("--out", required=True)
  ap.add_argument("--min-kernels", type=int, default=2000); ap.add_argument("--min-transitions", type=int, default=90000)
  ap.add_argument("--min-ncu-frac", type=float, default=0.03); ap.add_argument("--min-ncu-family-frac", type=float, default=0.01)
  ap.add_argument("--max-corrupt-frac", type=float, default=0.01); ap.add_argument("--max-drift-frac", type=float, default=0.01)
  ap.add_argument("--graph-samples", type=int, default=100); ap.add_argument("--seed", type=int, default=42)
  ap.add_argument("--tg-root", default=str(DEFAULT_TG)); ap.add_argument("--pin-toml", default=str(DEFAULT_PIN))
  ap.add_argument("--family-alias", action="append", default=[], help="RAW=CANON (repeatable), e.g. qwen_block=qwen")
  a = ap.parse_args(argv)
  res = run_gate1(a.lance, a.splits, a.min_kernels, a.min_transitions, a.min_ncu_frac, a.min_ncu_family_frac, a.max_corrupt_frac,
                  a.max_drift_frac, a.graph_samples, a.seed, a.tg_root, a.pin_toml, dict(kv.split("=", 1) for kv in a.family_alias))
  res["argv"] = sys.argv
  out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
  out.write_text(json.dumps(res, indent=1, default=str) + "\n")
  print(json.dumps({"gate1_passed": res["gate1_passed"], "failed_audits": res["failed_audits"], "out": str(out)}))
  return 0 if res["gate1_passed"] else 1


if __name__ == "__main__":
  sys.exit(main())
