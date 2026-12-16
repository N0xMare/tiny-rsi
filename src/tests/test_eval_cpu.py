"""Worker 4B -- CPU-only tests for eval/make_splits.py, eval/verify_gate1.py, eval/benchmark_card.py.

Run:  CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 src/.venv/bin/python -m pytest -q src/tests/test_eval_cpu.py
All fixtures live in a private tempfile.mkdtemp() dir under /tmp that is removed at module teardown. No GPU, no tinygrad.
"""
from __future__ import annotations
import ast, copy, hashlib, importlib.util, json, math, os, random, shutil, subprocess, sys, tempfile, zlib
from pathlib import Path
import pytest

JEPA_LAB = Path(__file__).resolve().parents[1]
EVAL = JEPA_LAB / "eval"
PY = sys.executable
ENV = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "2"}
FAMILIES = ("resnet", "gpt2", "qwen", "llama", "whisper", "moe_synth")
OOD = ("llama", "whisper", "moe_synth")
OPS = (("SPLIT", 2), ("PADTO", 3), ("SWAP", 4), ("TC", 1))


def _load(name, path):
  spec = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m


MS = _load("w4b_make_splits", EVAL / "make_splits.py")
VG = _load("w4b_verify_gate1", EVAL / "verify_gate1.py")
BC = _load("w4b_benchmark_card", EVAL / "benchmark_card.py")
LS = _load("w4b_lance_schema", JEPA_LAB / "envs" / "tinygrad_rsi" / "lance_schema.py")


@pytest.fixture(scope="module")
def tmp():
  d = Path(tempfile.mkdtemp(prefix="w4b_eval_test_", dir="/tmp"))
  yield d
  shutil.rmtree(d, ignore_errors=True)
  assert not d.exists()


def run(script, *args):
  return subprocess.run([PY, str(EVAL / script), *map(str, args)], capture_output=True, text=True, env=ENV, timeout=300)


# ------------------------------------------------------------------------------------------------ synthetic data
def graph_blob(n_rng=2, red=True):
  nodes = [{"op": "RANGE", "axis_type": 2, "is_reduce": False}] + [{"op": "RANGE", "axis_type": 6 if red else 2, "is_reduce": red}] * (n_rng - 1) \
          + [{"op": "LOAD", "axis_type": 0, "is_reduce": False}, {"op": "REDUCE" if red else "ADD", "axis_type": 0, "is_reduce": red}]
  g = {"nodes": nodes, "edges": {"src": [0, 1, 2], "dst": [2, 3, 3], "slot": [0, 0, 1]},
       "graph_features": {"axis_types": [2] + [6 if red else 2] * (n_rng - 1), "reduce_mask": [False] + [red] * (n_rng - 1), "num_uops": len(nodes)}}
  return zlib.compress(json.dumps(g, sort_keys=True, separators=(",", ":")).encode())


def khash(fam, i): return hashlib.sha256(f"{fam}-{i}".encode()).hexdigest()


def synth_rows(n_per_fam=10, ncu=True, seed=0):
  rng = random.Random(seed); rows = []
  for fam in FAMILIES:
    for i in range(n_per_fam):
      h = khash(fam, i)
      for step in range(4):
        for j in range(2):
          op, en = OPS[(i + step + j) % 4]
          heur = 50.0 + i; ex = heur / math.exp(rng.uniform(-0.3, 0.5))
          r = {"transition_id": f"{h[:16]}-{step}-{j}", "kernel_hash": h, "model_family": fam, "backend_mode": "cuda_nvrtc", "gpu_id": "gpu0",
               "gpu_spec": [36.0, 32.0, 448.0, 0, 0, 0, 16, 12.0], "step": step, "uop_graph_t": graph_blob(), "uop_graph_t1": graph_blob(3),
               "opt_action": {"op_enum": en, "op_name": op, "axis_idx": 0, "axis_type": 2, "is_reduce": False, "split_target_axis_type": 7,
                              "split_top": False, "log_arg": 1.0, "raw_arg": "2"},
               "applied_opts_json": "[]", "valid": True, "invalid_reason": "", "compile_ms": 1.0, "exec_us_median": ex, "exec_us_iqr": 0.1,
               "exec_us_cv": 0.01, "heuristic_us": heur, "log_speedup": math.log(heur / ex), "num_err_max": 0.0, "gpu_clock_mhz": 2500.0,
               "gpu_temp_c": 50.0, "tc_used": op == "TC"}
          if ncu:
            prof = (step == 1 and j == 0)                         # 12.5% of valid rows, every family
            r.update(ncu_profiled=prof, ncu_dram_pct=40.0 if prof else None, ncu_l2_hit_pct=70.0 if prof else None,
                     ncu_sm_occupancy=55.0 if prof else None, ncu_sm_throughput_pct=30.0 if prof else None,
                     ncu_top_stall_reason="long_scoreboard" if prof else None)
          rows.append(r)
  return rows


def write_lance(uri, rows, ncu=True):
  import lance, pyarrow as pa
  schema = pa.schema(list(LS.TRACES_SCHEMA) + (list(LS.NCU_FIELDS) if ncu else []))
  lance.write_dataset(pa.Table.from_pylist(rows, schema=schema), str(uri), mode="create")
  return str(uri)


@pytest.fixture(scope="module")
def fake_tg(tmp):
  """Hermetic stand-in for tinygrad-target/: clean git repo + pin toml + zero-ML .venv."""
  tg = tmp / "tg"; (tg / ".venv/lib/python3.12/site-packages/tinygrad-0.14.0.dist-info").mkdir(parents=True)
  (tg / ".gitignore").write_text(".venv/\n"); (tg / "README").write_text("x\n")
  g = lambda *a: subprocess.run(["git", "-C", str(tg), *a], check=True, capture_output=True, text=True).stdout.strip()
  g("init", "-q"); g("add", "."); g("-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qm", "init")
  pin = tmp / "pin.toml"; pin.write_text(f'[target]\npinned_sha = "{g("rev-parse", "HEAD")}"\n')
  return tg, pin


@pytest.fixture(scope="module")
def clean_ds(tmp):
  uri = write_lance(tmp / "clean.lance", synth_rows())
  sp = tmp / "clean_splits.json"
  r = run("make_splits.py", "--lance", uri, "--out", sp, "--val-frac", "0.15", "--seed", "42", "--ood-families", "llama,whisper,moe_synth")
  assert r.returncode == 0, r.stderr
  return uri, sp


def gate1(uri, sp, out, fake_tg, *extra):
  tg, pin = fake_tg
  return run("verify_gate1.py", "--lance", uri, "--splits", sp, "--out", out, "--min-kernels", 60, "--min-transitions", 480,
             "--min-ncu-frac", 0.03, "--graph-samples", 100, "--tg-root", tg, "--pin-toml", pin, *extra)


# ------------------------------------------------------------------------------------------------ make_splits
def test_make_splits_deterministic_disjoint(clean_ds, tmp):
  uri, sp = clean_ds
  a = json.loads(sp.read_text())
  assert a["version"] == "splits-v1" and a["seed"] == 42
  assert set(a) == {"version", "seed", "lance_uri", "family_roles", "splits", "counts", "kernel_to_family", "sha256_integrity"}
  assert a["family_roles"] == {"resnet": "train_val", "gpt2": "train_val", "qwen": "train_val", "llama": "test_ood", "whisper": "test_ood", "moe_synth": "test_ood"}
  tr, va, te = (set(a["splits"][s]) for s in ("train", "val", "test_ood"))
  assert not (tr & va) and not (tr & te) and not (va & te)
  assert a["counts"] == {"train": 3 * 8, "val": 3 * 2, "test_ood": 30}          # round(0.15*10)=2 val per train family
  assert all(a["kernel_to_family"][h] in OOD for h in te) and not any(a["kernel_to_family"][h] in OOD for h in tr | va)
  for fam in ("resnet", "gpt2", "qwen"):                                          # stratified: every family in both train and val
    assert sum(a["kernel_to_family"][h] == fam for h in va) == 2
  assert a["sha256_integrity"] == MS.integrity_hash(a["splits"])
  sp2 = tmp / "splits_again.json"
  assert run("make_splits.py", "--lance", uri, "--out", sp2).returncode == 0
  b = json.loads(sp2.read_text())
  assert b["splits"] == a["splits"] and b["sha256_integrity"] == a["sha256_integrity"]
  # row order independence + seed sensitivity (pure function)
  pairs = [(khash(f, i), f) for f in FAMILIES for i in range(10)]
  assert MS.build_splits(pairs[::-1])["splits"] == a["splits"]
  assert MS.build_splits(pairs, seed=7)["splits"]["val"] != a["splits"]["val"]


def test_make_splits_refuses_overwrite(clean_ds):
  uri, sp = clean_ds
  before = sp.read_bytes()
  r = run("make_splits.py", "--lance", uri, "--out", sp, "--seed", "7")
  assert r.returncode != 0 and "REFUSING" in r.stderr and sp.read_bytes() == before
  r = run("make_splits.py", "--lance", uri, "--out", sp, "--seed", "7", "--force")
  assert r.returncode == 0 and json.loads(sp.read_text())["seed"] == 7
  r = run("make_splits.py", "--lance", uri, "--out", sp, "--force")            # restore seed 42 for downstream tests
  assert r.returncode == 0 and sp.read_bytes() == before


def test_make_splits_fails_closed_on_cross_family_collision(tmp):
  rows = synth_rows(4)
  rows += [dict(copy.deepcopy(rows[0]), transition_id="collide-0", model_family="llama")]   # resnet kernel also under llama
  uri = write_lance(tmp / "collide.lance", rows)
  out = tmp / "collide_splits.json"
  r = run("make_splits.py", "--lance", uri, "--out", out)
  assert r.returncode == 2 and "FAIL CLOSED" in r.stderr and not out.exists()
  with pytest.raises(MS.SplitError): MS.build_splits([("a", "resnet"), ("a", "gpt2")])
  with pytest.raises(MS.SplitError): MS.build_splits([("a", "resnet"), ("b", "mystery")])
  assert MS.build_splits([("a", "qwen_block"), ("b", "qwen_block")], aliases={"qwen_block": "qwen"})["kernel_to_family"]["a"] == "qwen"


# ------------------------------------------------------------------------------------------------ verify_gate1
def test_gate1_passes_on_clean_dataset(clean_ds, fake_tg, tmp):
  uri, sp = clean_ds
  out = tmp / "g1_clean.json"
  r = gate1(uri, sp, out, fake_tg)
  m = json.loads(out.read_text())
  assert r.returncode == 0 and m["gate1_passed"] is True, json.dumps({k: v.get("checks", v) for k, v in m["audits"].items()}, indent=1)
  assert m["audits"]["leakage"]["overlap_pct"] == 0.0
  assert m["audits"]["coverage"]["graph_sample"]["ok"] == 100
  assert set(m["audits"]["coverage"]["optops"]) == {"TC", "SPLIT", "PADTO", "SWAP"}
  assert m["audits"]["ncu"]["profiled_frac"] == pytest.approx(0.125)


def test_gate1_fails_on_kernel_leak(clean_ds, fake_tg, tmp):
  uri, sp = clean_ds
  s = json.loads(sp.read_text())
  s["splits"]["train"].append(s["splits"]["test_ood"][0])                  # one OOD kernel leaks into train
  s["counts"]["train"] += 1; s["sha256_integrity"] = MS.integrity_hash(s["splits"])
  bad = tmp / "leak_splits.json"; bad.write_text(json.dumps(s))
  out = tmp / "g1_leak.json"
  r = gate1(uri, bad, out, fake_tg)
  m = json.loads(out.read_text())
  assert r.returncode == 1 and m["gate1_passed"] is False and "leakage" in m["failed_audits"]
  c = m["audits"]["leakage"]["checks"]
  assert c["overlap_train_test_ood"] == 1 and c["ood_family_kernels_in_train_val"] == 1
  # tampering without re-hashing is caught by the integrity hash too
  s2 = json.loads(sp.read_text()); s2["splits"]["val"].append(s2["splits"]["test_ood"][1])
  bad2 = tmp / "leak2_splits.json"; bad2.write_text(json.dumps(s2))
  gate1(uri, bad2, out, fake_tg)
  assert json.loads(out.read_text())["audits"]["leakage"]["checks"]["sha256_integrity_ok"] is False


def test_gate1_fails_on_nan_heuristic(clean_ds, fake_tg, tmp):
  _, sp = clean_ds
  rows = synth_rows()
  for r in rows[::40]: r["heuristic_us"] = float("nan")                     # 12/480 = 2.5% > 1%
  uri = write_lance(tmp / "nan.lance", rows)
  out = tmp / "g1_nan.json"
  r = gate1(uri, sp, out, fake_tg)
  m = json.loads(out.read_text())
  assert r.returncode == 1 and m["gate1_passed"] is False and m["failed_audits"] == ["integrity"]
  i = m["audits"]["integrity"]
  assert i["bad_heuristic_us"] == 12 and i["corrupted_frac"] > 0.01 and not i["checks"]["heuristic_us_100pct_finite_positive"]


def test_gate1_fails_without_ncu_columns(clean_ds, fake_tg, tmp):
  _, sp = clean_ds
  uri = write_lance(tmp / "noncu.lance", synth_rows(ncu=False), ncu=False)
  out = tmp / "g1_noncu.json"
  r = gate1(uri, sp, out, fake_tg)
  m = json.loads(out.read_text())
  assert r.returncode == 1 and m["failed_audits"] == ["ncu"]
  assert set(m["audits"]["ncu"]["missing_columns"]) == set(VG.NCU_COLS)


def test_gate1_fails_on_ml_package_in_target_venv(clean_ds, fake_tg, tmp):
  uri, sp = clean_ds
  tg, _ = fake_tg
  leak = tg / ".venv/lib/python3.12/site-packages/torch-2.14.0.dist-info"; leak.mkdir()
  try:
    out = tmp / "g1_iso.json"; gate1(uri, sp, out, fake_tg)
    m = json.loads(out.read_text())
    assert m["failed_audits"] == ["isolation"] and "torch" in m["audits"]["isolation"]["ml_packages_leaked"]
  finally:
    leak.rmdir()


def test_stall_reasons_mirror_ncu_enricher():
  src = (JEPA_LAB / "envs" / "tinygrad_rsi" / "ncu_enricher.py").read_text()
  node = next(n for n in ast.walk(ast.parse(src)) if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "STALL_REASONS")
  assert tuple(ast.literal_eval(node.value)) == VG.STALL_REASONS
  assert tuple(n for n, _ in LS.NCU_FIELDS) == VG.NCU_COLS


# ------------------------------------------------------------------------------------------------ benchmark_card
def bench_splits():
  return MS.build_splits([(khash(f, i), f) for f in FAMILIES for i in range(10)])


def preds_doc(model, mode, regrets_by_h, splits, calibrated=False, diag=None, role=None):
  def part(split):
    hs = splits["splits"][split]; k2f = splits["kernel_to_family"]
    rows = [{"transition_id": f"{h[:8]}-{j}", "kernel_hash": h, "model_family": k2f[h], "step": j, "true_log_speedup": 0.1 * j,
             "pred_log_speedup": 0.1 * j + 0.01, "true_valid": j != 3, "pred_valid_prob": 0.9 if j != 3 else 0.2} for h in hs for j in range(4)]
    roll = [{"kernel_hash": h, "model_family": k2f[h], "horizon": H, "true_best_log_speedup": 1.0,
             "pred_selected_log_speedup": 1.0 - regrets_by_h[H - 1], "regret": regrets_by_h[H - 1], "spearman": 0.5} for h in hs for H in (1, 2, 3, 4)]
    return {"rows": rows, "rollout": roll}
  cfg = {"mode": mode, "calibrated": calibrated, "top_k": 4}
  if role: cfg["role"] = role
  return {"model": model, "config": cfg, "diagnostics": diag or {"effective_rank": 40.0, "invdyn_op_acc": 0.8, "invdyn_axis_acc": 0.6, "valid_auroc": 0.9},
          "splits": {"val": part("val"), "test_ood": part("test_ood")}}


def search_doc(method, mode, splits, kernels_spec, calibrated=False):
  ks = []
  for h, (heur, m, b, valid, mw, bw) in kernels_spec.items():
    ks.append({"kernel_hash": h, "model_family": splits["kernel_to_family"][h], "heuristic_us": heur, "beam4_best_us": b, "beam4_wall_s": bw,
               "method_best_us": m, "method_wall_s": mw, "speedup_vs_heuristic": heur / m, "beam4_speedup_fraction": (heur / m) / (heur / b),
               "wall_time_fraction": mw / bw, "num_compiled": 8, "num_err_max": 0.0 if valid else float("nan"), "valid": valid})
  return {"method": method, "mode": mode, "top_k": 4, "calibrated": calibrated, "kernels": ks}


def ood_kernels(splits):
  k2f = splits["kernel_to_family"]
  return {f: sorted(h for h in splits["splits"]["test_ood"] if k2f[h] == f) for f in OOD}


def test_benchmark_exact_fast_p_and_wall_ratio():
  sp = bench_splits(); o = ood_kernels(sp)
  spec = {o["llama"][0]: (100, 100, 80, True, 1, 10), o["llama"][1]: (100, 80, 80, True, 2, 20),
          o["whisper"][0]: (100, 60, 60, True, 3, 30), o["whisper"][1]: (100, 125, 100, True, 4, 40),
          o["moe_synth"][0]: (100, 50, 50, False, 5, 50), o["moe_synth"][1]: (100, 70, 70, True, 6, 60)}
  e = BC.eval_search(search_doc("jepa_search", "latent_rollout", sp, spec), BC.SplitIndex(sp), "x", 0.95, 0.20)
  f = e["fast_p"]
  assert (f["overall"]["fast_1.0"], f["overall"]["fast_1.25"], f["overall"]["fast_1.5"]) == (4 / 6, 3 / 6, 1 / 6)
  assert (f["llama"]["fast_1.0"], f["llama"]["fast_1.25"], f["llama"]["fast_1.5"]) == (1.0, 0.5, 0.0)
  assert (f["whisper"]["fast_1.0"], f["whisper"]["fast_1.25"], f["whisper"]["fast_1.5"]) == (0.5, 0.5, 0.5)
  assert (f["moe_synth"]["fast_1.0"], f["moe_synth"]["fast_1.25"], f["moe_synth"]["fast_1.5"]) == (0.5, 0.5, 0.0)
  assert e["wall_time_fraction"] == pytest.approx(21 / 210)
  assert e["speedup_capture"] == pytest.approx((0.8 * 1 * 1 * 0.8 * 0.5 * 1) ** (1 / 6))       # invalid kernel -> 1.0x fallback
  assert e["meets_gate2_efficiency"] is False and e["n_valid"] == 5 and not e["field_mismatches"] and not e["violations"]


def gate2_fixture(tmp, b2_regrets):
  sp = bench_splits(); o = ood_kernels(sp)
  spl = tmp / "bc_splits.json"; spl.write_text(json.dumps(sp))
  docs = {"eval_preds_jepa_rollout.json": preds_doc("graph_jepa", "latent_rollout", [0.1, 0.2, 0.3, 0.4], sp),
          "eval_preds_jepa_rollout_cal.json": preds_doc("graph_jepa", "latent_rollout", [0.05, 0.1, 0.15, 0.2], sp, calibrated=True),
          "eval_preds_jepa_enc.json": preds_doc("graph_jepa", "encoder_score", [0.2, 0.3, 0.4, 0.5], sp),
          "eval_preds_lgbm.json": preds_doc("lightgbm", None, [0.5] * 4, sp),
          "eval_preds_gt.json": preds_doc("supervised_graph_transformer", None, b2_regrets, sp)}
  allk = [h for f in OOD for h in o[f]]
  docs["search_bench_jepa.json"] = search_doc("graph_jepa", "latent_rollout", sp, {h: (100, 50, 50, True, 1, 10) for h in allk}, calibrated=True)
  docs["search_bench_jepa_uncal.json"] = search_doc("graph_jepa", "latent_rollout", sp, {h: (100, 55, 50, True, 1, 10) for h in allk})
  docs["search_bench_gt.json"] = search_doc("supervised_graph_transformer", "top_k", sp, {h: (100, 60, 50, True, 1, 10) for h in allk})
  paths = {}
  for n, d in docs.items(): (tmp / n).write_text(json.dumps(d)); paths[n] = tmp / n
  return spl, paths


def card_cli(tmp, spl, paths, tag):
  md, js = tmp / f"card_{tag}.md", tmp / f"gate2_{tag}.json"
  r = run("benchmark_card.py", "--preds", *[p for n, p in paths.items() if n.startswith("eval_preds")],
          "--search", *[p for n, p in paths.items() if n.startswith("search_bench")], "--splits", spl, "--out-md", md, "--out-json", js)
  return r, md, json.loads(js.read_text())


def test_benchmark_gate2_go(tmp):
  spl, paths = gate2_fixture(tmp, [0.4] * 4)
  r, md, m = card_cli(tmp, spl, paths, "go")
  assert r.returncode == 0 and m["gate2_passed"] is True and m["verdict"] == "GO", m["failed_checks"]
  assert m["best_by_role"]["C"]["ood_mean_regret_H1_4"] == pytest.approx(0.125) and m["best_by_role"]["C"]["calibrated"]
  assert m["best_by_role"]["B1"]["ood_mean_regret_H1_4"] == pytest.approx(0.5)
  assert m["best_by_role"]["B2"]["ood_mean_regret_H1_4"] == pytest.approx(0.4)
  roll = next(p for p in m["preds"] if p["model"] == "graph_jepa" and p["mode"] == "latent_rollout" and not p["calibrated"])
  assert [roll["splits"]["test_ood"]["per_horizon"][str(h)]["mean_regret"] for h in (1, 2, 3, 4)] == pytest.approx([0.1, 0.2, 0.3, 0.4])
  assert roll["splits"]["test_ood"]["valid_auroc_rows"] == pytest.approx(1.0)
  cal = next(c for c in m["calibration"] if c.get("model") == "graph_jepa")
  assert cal["regret_reduction"] == pytest.approx(0.5)
  js = next(s for s in m["search"] if s["method"] == "graph_jepa" and s["calibrated"])
  assert js["speedup_capture"] == pytest.approx(1.0) and js["wall_time_fraction"] == pytest.approx(0.1) and js["fast_p"]["overall"]["fast_1.5"] == 1.0
  text = md.read_text()
  assert "GO ✅" in text and "fast_1.25" in text and "H=4" in text and "effective_rank" in text


def test_benchmark_gate2_pivot_when_b2_ties_or_beats(tmp):
  for tag, b2 in (("tie", [0.05, 0.1, 0.15, 0.2]), ("beat", [0.01] * 4)):
    spl, paths = gate2_fixture(tmp, b2)
    r, md, m = card_cli(tmp, spl, paths, tag)
    assert r.returncode == 1 and m["gate2_passed"] is False and m["verdict"] == "PIVOT"
    assert m["failed_checks"] == ["c_beats_b2_ood_regret"]
    assert "PIVOT ❌" in md.read_text()


def test_benchmark_gate2_fails_closed_on_leak_and_missing_baseline(tmp):
  sp = bench_splits()
  train_h = sp["splits"]["train"][0]
  spl, paths = gate2_fixture(tmp, [0.4] * 4)
  d = json.loads(paths["search_bench_jepa.json"].read_text())
  d["kernels"].append(dict(d["kernels"][0], kernel_hash=train_h, model_family=sp["kernel_to_family"][train_h]))
  paths["search_bench_jepa.json"].write_text(json.dumps(d))
  _, _, m = card_cli(tmp, spl, paths, "leak")
  assert m["gate2_passed"] is False and "no_split_leakage" in m["failed_checks"]
  spl, paths = gate2_fixture(tmp, [0.4] * 4)
  del paths["eval_preds_gt.json"]
  _, _, m = card_cli(tmp, spl, paths, "nob2")
  assert m["gate2_passed"] is False and "inputs_present" in m["failed_checks"]


def test_role_detection():
  assert BC.role_of("graph_jepa") == "C" and BC.role_of("lightgbm") == "B1" and BC.role_of("lgbm_ranker") == "B1"
  assert BC.role_of("supervised_graph_transformer") == "B2" and BC.role_of("whatever", {"role": "B2"}) == "B2"


def test_representative_selected_on_val_not_test():
  sp = bench_splits()
  good_test = preds_doc("graph_jepa", "encoder_score", [0.01] * 4, sp)
  for r in good_test["splits"]["val"]["rollout"]: r["pred_selected_log_speedup"] = 0.0; r["regret"] = 1.0   # bad on val
  docs = [("a", preds_doc("graph_jepa", "latent_rollout", [0.2] * 4, sp)), ("b", good_test),
          ("c", preds_doc("lightgbm", None, [0.5] * 4, sp)), ("d", preds_doc("supervised_graph_transformer", None, [0.4] * 4, sp))]
  m = BC.build_card(docs, [], sp)
  assert m["best_by_role"]["C"]["mode"] == "latent_rollout" and m["best_by_role"]["C"]["ood_mean_regret_H1_4"] == pytest.approx(0.2)


def test_worker4a_nested_config_layout():
  """eval_preds written by models/train.py carry the full nested TOML config (model.kind / model.name / model.eval_mode)."""
  sp = bench_splits()
  d = preds_doc("jepa", None, [0.1] * 4, sp); d["config"] = {"model": {"kind": "jepa", "name": "jepa", "eval_mode": "latent"}}
  e = BC.eval_preds(d, BC.SplitIndex(sp), "x")
  assert (e["role"], e["mode"], e["calibrated"]) == ("C", "latent_rollout", False)
  d["config"] = {"model": {"kind": "supervised", "name": "supervised", "eval_mode": "encoder"}}; d["model"] = "supervised"
  assert BC.eval_preds(d, BC.SplitIndex(sp), "x")["role"] == "B2"
  d["config"] = {"model": {"kind": "lgbm", "name": "lgbm"}}; d["model"] = "lgbm"
  assert BC.eval_preds(d, BC.SplitIndex(sp), "x")["role"] == "B1"
