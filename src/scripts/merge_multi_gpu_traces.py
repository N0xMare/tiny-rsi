#!/usr/bin/env python3
"""Worker 7R -- merge per-GPU Lance trace tables (Colab A100/L4/H100/...) into a base traces.lance. CPU only (pyarrow + lance).

  cd src && CUDA_VISIBLE_DEVICES="" .venv/bin/python scripts/merge_multi_gpu_traces.py \
      --base data/traces.lance --new runs/phase3/a100/traces_a100.lance --new runs/phase3/l4/traces_l4.lance \
      --out data/traces_merged.lance --summary runs/phase3/merge_summary.json          # atomic write of a NEW table
  ... --in-place [--backup-dir DIR]     # rewrite --base atomically after a full copy backup (base.lance.bak-<ts>)
  ... --dry-run                         # validate + summary only, writes no table

Guarantees (fail closed, exit 2 with a message on any violation; nothing is written on failure):
  * schema: every input must carry every core TRACES_SCHEMA field with the EXACT Arrow type. Optional columns (ncu_* enrichment,
    tc_used) may be missing in some inputs and are filled with nulls (e.g. ncu_* on newly merged, un-profiled rows); an optional
    column present with a different type, or an unknown extra column, is an error (unless --allow-extra-columns).
  * gpu_id non-empty on every row; gpu_spec = 8 finite floats, not all zero; one gpu_id must map to one gpu_spec across inputs.
  * corrupt timing rows (valid rows with non-finite / <= 0 exec_us_median or non-finite log_speedup; any row with non-finite /
    <= 0 heuristic_us) must be < --max-bad-frac (default 1 %) of each new table; they are dropped (counted), else the merge aborts.
  * dedup by transition_id (base rows win, then first occurrence in --new order); duplicate (gpu_id, kernel_hash, step,
    opt_action) keys with different transition_ids are kept but reported as warnings.
  * splits.json is never written: its file sha256 and sha256_integrity field are checked before and after the merge.
  * idempotent: re-merging an already merged table adds 0 rows.
"""
from __future__ import annotations
import argparse, hashlib, json, math, os, shutil, sys, time, uuid
from pathlib import Path
import pyarrow as pa
import pyarrow.compute as pc

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "envs" / "tinygrad_rsi"))
from lance_schema import TRACES_SCHEMA, NCU_FIELDS  # noqa: E402

OPTIONAL = {f.name: f.type for f in [pa.field(n, t) for n, t in NCU_FIELDS]} | {"tc_used": pa.bool_()}
CORE = [f for f in TRACES_SCHEMA if f.name not in OPTIONAL]


class MergeError(Exception): pass


def sha256_file(p: Path) -> str: return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def splits_state(p: Path | None) -> dict | None:
  if p is None or not Path(p).exists(): return None
  return {"path": str(p), "sha256_file": sha256_file(p), "sha256_integrity": json.loads(Path(p).read_text()).get("sha256_integrity")}


def read_table(uri) -> pa.Table:
  import lance
  return lance.dataset(str(uri)).to_table()


def check_schema(tbl: pa.Table, name: str, allow_extra: bool) -> list[str]:
  errs, sch = [], tbl.schema
  for f in CORE:
    if f.name not in sch.names: errs.append(f"{name}: missing core column {f.name!r}")
    elif not sch.field(f.name).type.equals(f.type): errs.append(f"{name}: column {f.name!r} type {sch.field(f.name).type} != {f.type}")
  for n in sch.names:
    if n in OPTIONAL and not sch.field(n).type.equals(OPTIONAL[n]): errs.append(f"{name}: optional column {n!r} type {sch.field(n).type} != {OPTIONAL[n]}")
    elif n not in OPTIONAL and n not in TRACES_SCHEMA.names and not allow_extra: errs.append(f"{name}: unknown extra column {n!r}")
  return errs


def union_schema(tables: list[pa.Table]) -> pa.Schema:
  fields = list(tables[0].schema)
  for t in tables[1:]:
    for f in t.schema:
      if f.name not in [x.name for x in fields]: fields.append(f)
  return pa.schema(fields)


def conform(tbl: pa.Table, schema: pa.Schema) -> pa.Table:
  cols = [tbl.column(f.name) if f.name in tbl.schema.names else pa.nulls(tbl.num_rows, f.type) for f in schema]
  return pa.Table.from_arrays(cols, schema=schema)


def _fin_pos(v) -> bool: return v is not None and isinstance(v, (int, float)) and math.isfinite(v) and v > 0


def bad_timing_mask(tbl: pa.Table) -> list[bool]:
  valid, ex, hu, ls = (tbl.column(c).to_pylist() for c in ("valid", "exec_us_median", "heuristic_us", "log_speedup"))
  return [(not _fin_pos(h)) or (bool(v) and (not _fin_pos(e) or l is None or not math.isfinite(l))) for v, e, h, l in zip(valid, ex, hu, ls)]


def check_gpu(tbl: pa.Table, name: str, spec_of: dict) -> list[str]:
  errs = []
  for gid, spec in zip(tbl.column("gpu_id").to_pylist(), tbl.column("gpu_spec").to_pylist()):
    if not gid or not str(gid).strip(): errs.append(f"{name}: row with empty gpu_id"); break
    if spec is None or len(spec) != 8 or any(s is None or not math.isfinite(s) for s in spec) or all(s == 0 for s in spec):
      errs.append(f"{name}: gpu_id {gid!r} has missing/zero/non-finite gpu_spec {spec}"); break
    t = tuple(float(s) for s in spec)
    if spec_of.setdefault(gid, t) != t: errs.append(f"{name}: gpu_id {gid!r} maps to two different gpu_spec vectors"); break
  return errs


def _key(r: dict) -> str:
  return json.dumps([r["gpu_id"], r["kernel_hash"], r["step"], r["opt_action"]], sort_keys=True, default=str)


def summarize(tbl: pa.Table, added: dict) -> dict:
  out = {}
  gids, khs, valid, ls = (tbl.column(c).to_pylist() for c in ("gpu_id", "kernel_hash", "valid", "log_speedup"))
  by = {}
  for g, k, v, l in zip(gids, khs, valid, ls): by.setdefault(g, []).append((k, v, l))
  for g, rows in sorted(by.items()):
    vl = sorted(l for _, v, l in rows if v and l is not None and math.isfinite(l))
    med = (vl[len(vl) // 2] if len(vl) % 2 else 0.5 * (vl[len(vl) // 2 - 1] + vl[len(vl) // 2])) if vl else None
    out[g] = {"rows": len(rows), "kernels": len({k for k, _, _ in rows}), "valid_rate": sum(bool(v) for _, v, _ in rows) / len(rows),
              "median_log_speedup_valid": med, "median_speedup_valid": math.exp(med) if med is not None else None,
              "rows_added_this_merge": added.get(g, 0)}
  return out


def merge(base, news: list, out=None, in_place=False, backup_dir=None, splits=None, summary=None, max_bad_frac=0.01,
          allow_extra=False, dry_run=False, overwrite=False) -> dict:
  if not dry_run and bool(out) == bool(in_place): raise MergeError("exactly one of --out / --in-place (or --dry-run) is required")
  s0 = splits_state(splits)
  base_t = read_table(base)
  new_t = [(str(u), read_table(u)) for u in news]
  errs = check_schema(base_t, f"base {base}", allow_extra)
  for u, t in new_t: errs += check_schema(t, f"new {u}", allow_extra)
  if errs: raise MergeError("schema incompatibility:\n  " + "\n  ".join(errs))
  spec_of, warnings, per_input = {}, [], {}
  errs = check_gpu(base_t, f"base {base}", spec_of)
  for u, t in new_t: errs += check_gpu(t, f"new {u}", spec_of)
  if errs: raise MergeError("gpu_id/gpu_spec check failed:\n  " + "\n  ".join(errs))
  schema = union_schema([base_t] + [t for _, t in new_t])
  seen_tid = set(base_t.column("transition_id").to_pylist())
  seen_key = {_key(r): tid for r, tid in zip(base_t.select(["gpu_id", "kernel_hash", "step", "opt_action"]).to_pylist(), base_t.column("transition_id").to_pylist())}
  parts, added = [conform(base_t, schema)], {}
  for u, t in new_t:
    bad = bad_timing_mask(t); nbad = sum(bad); frac = nbad / max(t.num_rows, 1)
    if frac >= max_bad_frac:
      raise MergeError(f"new {u}: {nbad}/{t.num_rows} ({100 * frac:.2f} %) NaN/corrupt timing rows >= {100 * max_bad_frac:.2f} % limit")
    t = t.filter(pa.array([not b for b in bad])) if nbad else t
    keep, ndup, nkeydup = [], 0, 0
    rows = t.select(["transition_id", "gpu_id", "kernel_hash", "step", "opt_action"]).to_pylist()
    for r in rows:
      if r["transition_id"] in seen_tid: keep.append(False); ndup += 1; continue
      seen_tid.add(r["transition_id"]); keep.append(True)
      k = _key(r)
      if k in seen_key: nkeydup += 1
      else: seen_key[k] = r["transition_id"]
      added[r["gpu_id"]] = added.get(r["gpu_id"], 0) + 1
    if nkeydup: warnings.append(f"new {u}: {nkeydup} rows duplicate an existing (gpu_id, kernel_hash, step, opt_action) key with a different transition_id (kept)")
    t = t.filter(pa.array(keep, pa.bool_()))
    per_input[u] = {"rows_in": len(bad), "dropped_corrupt_timing": nbad, "corrupt_frac": frac, "dropped_dup_transition_id": ndup,
                    "dup_key_warnings": nkeydup, "rows_added": t.num_rows, "gpu_ids": sorted(set(t.column("gpu_id").to_pylist()))}
    parts.append(conform(t, schema))
  merged = pa.concat_tables(parts)
  assert len(set(merged.column("transition_id").to_pylist())) == merged.num_rows, "dedup invariant violated"
  written = None
  if not dry_run:
    import lance
    dst = Path(out) if out else Path(base)
    if out and dst.exists() and not overwrite: raise MergeError(f"--out {dst} exists (use --overwrite or --in-place)")
    tmp = dst.parent / f".{dst.name}.tmp-{uuid.uuid4().hex[:8]}"
    lance.write_dataset(merged, str(tmp), schema=schema, mode="create")
    if read_table(tmp).num_rows != merged.num_rows: shutil.rmtree(tmp); raise MergeError("post-write row count mismatch")
    backup = None
    if in_place:
      bdir = Path(backup_dir) if backup_dir else dst.parent
      backup = bdir / f"{dst.name}.bak-{time.strftime('%Y%m%dT%H%M%S')}-{uuid.uuid4().hex[:4]}"
      shutil.copytree(dst, backup)
    old = None
    if dst.exists(): old = dst.parent / f".{dst.name}.old-{uuid.uuid4().hex[:8]}"; os.replace(dst, old)
    os.replace(tmp, dst)          # same-directory rename: atomic swap of the dataset directory
    if old is not None: shutil.rmtree(old)
    written = {"uri": str(dst), "backup": str(backup) if backup else None, "rows": merged.num_rows}
  s1 = splits_state(splits)
  if s0 != s1: raise MergeError(f"splits.json changed during merge: {s0} -> {s1}")
  res = {"tool": "src/scripts/merge_multi_gpu_traces.py", "generated": time.strftime("%Y-%m-%dT%H:%M:%S"), "base": str(base),
         "base_rows": base_t.num_rows, "new_inputs": per_input, "merged_rows": merged.num_rows, "rows_added": merged.num_rows - base_t.num_rows,
         "schema_columns": schema.names, "optional_columns_null_filled": [n for n in schema.names if n in OPTIONAL],
         "gpu_spec": {g: list(s) for g, s in spec_of.items()}, "per_gpu": summarize(merged, added), "warnings": warnings,
         "splits": {"before": s0, "after": s1, "unchanged": s0 == s1}, "dry_run": dry_run, "written": written}
  if summary: Path(summary).parent.mkdir(parents=True, exist_ok=True); Path(summary).write_text(json.dumps(res, indent=1, default=str))
  return res


def main(argv=None) -> int:
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument("--base", required=True); ap.add_argument("--new", action="append", required=True)
  ap.add_argument("--out"); ap.add_argument("--in-place", action="store_true"); ap.add_argument("--backup-dir")
  ap.add_argument("--overwrite", action="store_true"); ap.add_argument("--dry-run", action="store_true")
  ap.add_argument("--splits", default=str(ROOT / "data" / "splits.json")); ap.add_argument("--summary")
  ap.add_argument("--max-bad-frac", type=float, default=0.01); ap.add_argument("--allow-extra-columns", action="store_true")
  a = ap.parse_args(argv)
  try:
    r = merge(a.base, a.new, a.out, a.in_place, a.backup_dir, a.splits, a.summary, a.max_bad_frac, a.allow_extra_columns, a.dry_run, a.overwrite)
  except MergeError as e:
    print(f"MERGE REJECTED: {e}", file=sys.stderr); return 2
  for w in r["warnings"]: print("WARNING:", w, file=sys.stderr)
  print(json.dumps({"merged_rows": r["merged_rows"], "rows_added": r["rows_added"], "per_gpu": r["per_gpu"], "written": r["written"]}, indent=1))
  return 0


if __name__ == "__main__":
  sys.exit(main())
