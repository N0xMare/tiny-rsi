"""Lance schema for tinygrad schedule-transition traces (Worker 2B). Runs in src/.venv (pyarrow + lance)."""
from __future__ import annotations
import base64, math
import pyarrow as pa

OPT_ACTION_TYPE = pa.struct([("op_enum", pa.int32()), ("op_name", pa.string()), ("axis_idx", pa.int32()), ("axis_type", pa.int32()),
                             ("is_reduce", pa.bool_()), ("split_target_axis_type", pa.int32()), ("split_top", pa.bool_()),
                             ("log_arg", pa.float32()), ("raw_arg", pa.string())])
GPU_SPEC_FIELDS = ["sm_count", "l2_mb", "mem_bw_gbs", "fp16_tflops", "fp32_tflops", "shared_mem_kb", "vram_gb", "compute_cap"]
BACKEND_MODES = ("cuda_nvrtc", "cuda_ptx")

TRACES_SCHEMA = pa.schema([
  ("transition_id", pa.string()), ("kernel_hash", pa.string()), ("model_family", pa.string()), ("backend_mode", pa.string()),
  ("gpu_id", pa.string()), ("gpu_spec", pa.list_(pa.float32(), 8)), ("step", pa.int32()),
  ("uop_graph_t", pa.binary()), ("uop_graph_t1", pa.binary()), ("opt_action", OPT_ACTION_TYPE), ("applied_opts_json", pa.string()),
  ("valid", pa.bool_()), ("invalid_reason", pa.string()), ("compile_ms", pa.float32()),
  ("exec_us_median", pa.float32()), ("exec_us_iqr", pa.float32()), ("exec_us_cv", pa.float32()),
  ("heuristic_us", pa.float32()), ("log_speedup", pa.float32()), ("num_err_max", pa.float32()),
  ("gpu_clock_mhz", pa.float32()), ("gpu_temp_c", pa.float32()),
  ("tc_used", pa.bool_()),            # Wave 3: schedule contains OptOps.TC (appended last -> phase0 datasets stay readable)
])
COLUMNS = TRACES_SCHEMA.names
# Offline ncu enrichment columns (added in place by ncu_enricher.py via Lance add_columns / merge; NOT written by the harvester)
NCU_FIELDS = [("ncu_profiled", pa.bool_()), ("ncu_dram_pct", pa.float32()), ("ncu_l2_hit_pct", pa.float32()),
              ("ncu_sm_occupancy", pa.float32()), ("ncu_sm_throughput_pct", pa.float32()), ("ncu_top_stall_reason", pa.string())]
NCU_SCHEMA = pa.schema(NCU_FIELDS)

def _blob(v):
  if v is None: return b""
  return base64.b64decode(v) if isinstance(v, str) else bytes(v)

def _f(v):
  return float("nan") if v is None else float(v)

def normalize_row(r: dict) -> dict:
  out = {c: r.get(c) for c in COLUMNS}
  out["uop_graph_t"], out["uop_graph_t1"] = _blob(r.get("uop_graph_t")), _blob(r.get("uop_graph_t1"))
  for c in ("compile_ms", "exec_us_median", "exec_us_iqr", "exec_us_cv", "heuristic_us", "log_speedup", "num_err_max", "gpu_clock_mhz", "gpu_temp_c"):
    out[c] = _f(r.get(c))
  out["invalid_reason"] = r.get("invalid_reason") or ""
  out["tc_used"] = bool(r.get("tc_used")) if r.get("tc_used") is not None else (out["opt_action"] or {}).get("op_name") == "TC"
  out["gpu_spec"] = [float(x) for x in r["gpu_spec"]]
  return out

def validate_rows(rows: list[dict]) -> None:
  for r in rows:
    if r["backend_mode"] not in BACKEND_MODES: raise ValueError(f"bad backend_mode {r['backend_mode']!r}")
    if r["heuristic_us"] is None or not math.isfinite(r["heuristic_us"]): raise ValueError(f"NaN/inf heuristic_us in {r['transition_id']}")
    if r["valid"] and not (r["exec_us_median"] is not None and math.isfinite(r["exec_us_median"]) and r["exec_us_median"] > 0):
      raise ValueError(f"valid row with non-finite exec_us_median: {r['transition_id']}")
    if len(r["gpu_spec"]) != 8: raise ValueError("gpu_spec must have 8 floats")

def rows_to_table(rows: list[dict]) -> pa.Table:
  norm = [normalize_row(r) for r in rows]
  validate_rows(norm)
  return pa.Table.from_pylist(norm, schema=TRACES_SCHEMA)

def append_to_lance(uri: str, rows: list[dict]) -> int:
  """Create the dataset if missing, else append (a Lance append is an atomic new version). Returns rows written."""
  import lance, os
  if not rows: return 0
  tbl = rows_to_table(rows)
  exists = os.path.exists(uri) and os.path.isdir(os.path.join(uri, "_versions"))
  if not exists:
    lance.write_dataset(tbl, uri, schema=TRACES_SCHEMA, mode="create"); return tbl.num_rows
  ds = lance.dataset(uri)
  tbl = conform_to_dataset(ds, tbl)
  lance.write_dataset(tbl, uri, schema=ds.schema, mode="append")
  return tbl.num_rows

def conform_to_dataset(ds, tbl: pa.Table) -> pa.Table:
  """Schema evolution for appends (backward compatible both ways):
  * dataset lacks a new harvester column (e.g. phase0 data without `tc_used`) -> add it to the dataset as an all-null column
    with Lance add_columns (writes only a new column file per fragment, existing data files untouched);
  * dataset has extra columns the harvester does not produce (e.g. ncu_* enrichment) -> append nulls for them."""
  have = set(ds.schema.names)
  missing = [f for f in tbl.schema if f.name not in have]
  if missing:
    ds.add_columns(pa.schema(missing))   # all-null columns: metadata-only operation in lance >= 0.20
    import lance
    ds = lance.dataset(ds.uri)
  cols = []
  for f in ds.schema:
    cols.append(tbl.column(f.name).cast(f.type) if f.name in tbl.schema.names else pa.nulls(tbl.num_rows, f.type))
  return pa.Table.from_arrays(cols, schema=ds.schema)

def existing_kernel_hashes(uri: str, backend_mode: str) -> set[str]:
  import lance, os
  if not os.path.isdir(uri): return set()
  ds = lance.dataset(uri)
  t = ds.to_table(columns=["kernel_hash"], filter=f"backend_mode = '{backend_mode}'")
  return set(t.column("kernel_hash").to_pylist())
