"""CPU-only tests for scripts/merge_multi_gpu_traces.py (Worker 7R). No GPU, no tinygrad, no torch.

  CUDA_VISIBLE_DEVICES="" src/.venv/bin/pytest -q src/tests/test_merge_multi_gpu_cpu.py
"""
from __future__ import annotations
import json, math, os, sys
from pathlib import Path
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import pytest
import pyarrow as pa

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts")); sys.path.insert(0, str(ROOT / "envs" / "tinygrad_rsi"))
lance = pytest.importorskip("lance")
import merge_multi_gpu_traces as M  # noqa: E402
from lance_schema import rows_to_table, NCU_FIELDS  # noqa: E402

SPEC = {"rtx5060ti": [36.0, 16.0, 448.0, 32.0, 2.6, 12.0, 0.0, 1.0], "a100": [108.0, 40.0, 1555.0, 40.0, 1.4, 8.0, 0.0, 1.0],
        "l4": [58.0, 24.0, 300.0, 48.0, 2.0, 8.9, 0.0, 1.0]}


def row(gid, kh, step, tid=None, valid=True, ex=10.0, heur=20.0, op="SPLIT", axis=0):
  ls = math.log(heur / ex) if valid and ex and ex > 0 and math.isfinite(ex) else float("nan")
  return {"transition_id": tid or f"{gid}-{kh}-{step}-{op}{axis}", "kernel_hash": kh, "model_family": "llama", "backend_mode": "cuda_nvrtc",
          "gpu_id": gid, "gpu_spec": SPEC.get(gid, [1.0] * 8), "step": step, "uop_graph_t": b"g0", "uop_graph_t1": b"g1",
          "opt_action": {"op_enum": 1, "op_name": op, "axis_idx": axis, "axis_type": 0, "is_reduce": False, "split_target_axis_type": 1,
                         "split_top": False, "log_arg": 1.0, "raw_arg": "4"}, "applied_opts_json": "[]", "valid": valid,
          "invalid_reason": "" if valid else "numerical_mismatch", "compile_ms": 1.0, "exec_us_median": ex, "exec_us_iqr": 0.1,
          "exec_us_cv": 0.01, "heuristic_us": heur, "log_speedup": ls, "num_err_max": 0.0, "gpu_clock_mhz": 2600.0, "gpu_temp_c": 50.0, "tc_used": False}


def write(path: Path, rows, ncu=False, tbl=None):
  t = tbl if tbl is not None else rows_to_table(rows)
  if ncu:
    vals = {"ncu_profiled": pa.array([True] * t.num_rows), "ncu_dram_pct": pa.array([50.0] * t.num_rows, pa.float32()),
            "ncu_l2_hit_pct": pa.array([60.0] * t.num_rows, pa.float32()), "ncu_sm_occupancy": pa.array([0.5] * t.num_rows, pa.float32()),
            "ncu_sm_throughput_pct": pa.array([40.0] * t.num_rows, pa.float32()), "ncu_top_stall_reason": pa.array(["long_scoreboard"] * t.num_rows)}
    for n, ty in NCU_FIELDS: t = t.append_column(pa.field(n, ty), vals[n])
  lance.write_dataset(t, str(path), mode="create"); return path


@pytest.fixture
def splits(tmp_path):
  p = tmp_path / "splits.json"; p.write_text(json.dumps({"sha256_integrity": "abc", "splits": {}})); return p


def base_rows(n=200):
  return [row("rtx5060ti", f"k{i % 20}", i // 20) for i in range(n)]


def test_merge_ncu_schema_alignment(tmp_path, splits):
  b = write(tmp_path / "traces.lance", base_rows(), ncu=True)
  n = write(tmp_path / "traces_a100.lance", [row("a100", f"k{i % 20}", i // 20) for i in range(150)])
  out = tmp_path / "merged.lance"
  r = M.merge(b, [n], out=out, splits=splits, summary=tmp_path / "s.json")
  t = lance.dataset(str(out)).to_table()
  assert t.num_rows == 350 and r["rows_added"] == 150
  assert [n for n, _ in NCU_FIELDS] == [c for c in t.schema.names if c.startswith("ncu_")]
  a100 = t.filter(pa.compute.equal(t.column("gpu_id"), "a100"))
  assert a100.column("ncu_dram_pct").null_count == 150 and a100.column("ncu_profiled").null_count == 150
  base = t.filter(pa.compute.equal(t.column("gpu_id"), "rtx5060ti"))
  assert base.column("ncu_dram_pct").null_count == 0
  s = json.loads((tmp_path / "s.json").read_text())
  assert s["per_gpu"]["a100"]["rows"] == 150 and s["per_gpu"]["a100"]["kernels"] == 20
  assert abs(s["per_gpu"]["a100"]["median_speedup_valid"] - 2.0) < 1e-5 and s["per_gpu"]["a100"]["valid_rate"] == 1.0
  assert s["splits"]["unchanged"] and s["splits"]["before"]["sha256_integrity"] == "abc"


def test_ncu_only_in_new_table(tmp_path, splits):
  b = write(tmp_path / "traces.lance", base_rows())
  n = write(tmp_path / "traces_l4.lance", [row("l4", "k1", i) for i in range(10)], ncu=True)
  M.merge(b, [n], out=tmp_path / "m.lance", splits=splits)
  t = lance.dataset(str(tmp_path / "m.lance")).to_table()
  assert t.column("ncu_l2_hit_pct").null_count == 200 and t.num_rows == 210


def test_dedup_by_transition_id_and_key_warning(tmp_path, splits):
  b = write(tmp_path / "traces.lance", base_rows())
  rows = [row("a100", "k1", i) for i in range(10)]
  rows += [row("a100", "k1", 0, tid="a100-k1-0-SPLIT0")]                       # duplicate transition_id inside the new table
  rows += [row("rtx5060ti", "k0", 0, tid="rtx5060ti-k0-0-SPLIT0")]             # duplicate of a base transition_id
  rows += [row("a100", "k1", 1, tid="different-tid-same-key")]                 # same (gpu, kernel, step, action) key, new tid
  n = write(tmp_path / "traces_a100.lance", rows)
  r = M.merge(b, [n], out=tmp_path / "m.lance", splits=splits)
  t = lance.dataset(str(tmp_path / "m.lance")).to_table()
  assert t.num_rows == 211 and len(set(t.column("transition_id").to_pylist())) == 211
  pi = r["new_inputs"][str(n)]
  assert pi["dropped_dup_transition_id"] == 2 and pi["dup_key_warnings"] == 1 and any("duplicate" in w for w in r["warnings"])


def test_nan_rejection_over_1pct(tmp_path, splits):
  b = write(tmp_path / "traces.lance", base_rows())
  rows = [row("a100", "k1", i) for i in range(100)]
  rows[3]["log_speedup"] = float("nan"); rows[7]["heuristic_us"] = 0.0     # 2 % corrupt
  tbl = pa.Table.from_pylist([M_norm(r) for r in rows], schema=M.TRACES_SCHEMA)
  n = write(tmp_path / "traces_a100.lance", None, tbl=tbl)
  with pytest.raises(M.MergeError, match="corrupt timing"):
    M.merge(b, [n], out=tmp_path / "m.lance", splits=splits)
  assert not (tmp_path / "m.lance").exists()
  assert M.main(["--base", str(b), "--new", str(n), "--out", str(tmp_path / "m.lance"), "--splits", str(splits)]) == 2


def M_norm(r):
  from lance_schema import normalize_row
  return normalize_row(r)


def test_small_corrupt_fraction_dropped(tmp_path, splits):
  b = write(tmp_path / "traces.lance", base_rows())
  rows = [row("a100", f"k{i % 7}", i) for i in range(300)]
  rows[5]["exec_us_median"] = float("nan")                                  # valid row with NaN timing: 0.33 % < 1 %
  n = write(tmp_path / "traces_a100.lance", None, tbl=pa.Table.from_pylist([M_norm(r) for r in rows], schema=M.TRACES_SCHEMA))
  r = M.merge(b, [n], out=tmp_path / "m.lance", splits=splits)
  assert r["new_inputs"][str(n)]["dropped_corrupt_timing"] == 1 and r["merged_rows"] == 499


def test_gpu_spec_and_gpu_id_checks(tmp_path, splits):
  b = write(tmp_path / "traces.lance", base_rows())
  z = row("a100", "k1", 0); z["gpu_spec"] = [0.0] * 8
  n = write(tmp_path / "z.lance", [z])
  with pytest.raises(M.MergeError, match="gpu_spec"): M.merge(b, [n], out=tmp_path / "m.lance", splits=splits)
  e = row("", "k1", 0)
  n2 = write(tmp_path / "e.lance", [e])
  with pytest.raises(M.MergeError, match="empty gpu_id"): M.merge(b, [n2], out=tmp_path / "m.lance", splits=splits)
  c = row("rtx5060ti", "k1", 99, tid="x"); c["gpu_spec"] = [9.0] * 8      # same gpu_id, conflicting spec
  n3 = write(tmp_path / "c.lance", [c])
  with pytest.raises(M.MergeError, match="two different gpu_spec"): M.merge(b, [n3], out=tmp_path / "m.lance", splits=splits)


def test_schema_type_mismatch_and_extra_column(tmp_path, splits):
  b = write(tmp_path / "traces.lance", base_rows())
  t = rows_to_table([row("a100", "k1", 0)])
  bad = t.set_column(t.schema.get_field_index("step"), pa.field("step", pa.int64()), t.column("step").cast(pa.int64()))
  n = write(tmp_path / "bad.lance", None, tbl=bad)
  with pytest.raises(M.MergeError, match="schema incompatibility"): M.merge(b, [n], out=tmp_path / "m.lance", splits=splits)
  extra = t.append_column("foo", pa.array([1]))
  n2 = write(tmp_path / "extra.lance", None, tbl=extra)
  with pytest.raises(M.MergeError, match="unknown extra column"): M.merge(b, [n2], out=tmp_path / "m.lance", splits=splits)
  missing_tc = t.drop_columns(["tc_used"])
  n3 = write(tmp_path / "old.lance", None, tbl=missing_tc)                  # optional column missing -> null-filled
  r = M.merge(b, [n3], out=tmp_path / "m.lance", splits=splits)
  assert r["rows_added"] == 1


def test_idempotent_and_in_place_backup(tmp_path, splits):
  b = write(tmp_path / "traces.lance", base_rows(), ncu=True)
  n = write(tmp_path / "traces_a100.lance", [row("a100", f"k{i}", 0) for i in range(30)])
  sha0 = M.sha256_file(splits)
  r1 = M.merge(b, [n], in_place=True, splits=splits)
  assert r1["rows_added"] == 30 and Path(r1["written"]["backup"]).exists()
  assert lance.dataset(r1["written"]["backup"]).count_rows() == 200
  r2 = M.merge(b, [n], in_place=True, splits=splits)                         # idempotent: nothing new
  assert r2["rows_added"] == 0 and lance.dataset(str(b)).count_rows() == 230
  r3 = M.merge(b, [n, n], out=tmp_path / "again.lance", splits=splits)
  assert r3["rows_added"] == 0
  assert M.sha256_file(splits) == sha0
  assert not list(tmp_path.glob(".*.tmp-*")) and not list(tmp_path.glob(".*.old-*"))


def test_out_exists_and_mode_args(tmp_path, splits):
  b = write(tmp_path / "traces.lance", base_rows())
  n = write(tmp_path / "n.lance", [row("a100", "k1", 0)])
  with pytest.raises(M.MergeError, match="exists"): M.merge(b, [n], out=b, splits=splits)
  with pytest.raises(M.MergeError, match="exactly one"): M.merge(b, [n], splits=splits)
  r = M.merge(b, [n], dry_run=True, splits=splits)
  assert r["written"] is None and r["rows_added"] == 1 and lance.dataset(str(b)).count_rows() == 200
