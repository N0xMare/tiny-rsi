"""Worker 5V -- CPU-only tests for src/eval/verify_patch.py (Tier 2 patch gatekeeper).

Run:  CUDA_VISIBLE_DEVICES="" src/.venv/bin/pytest -q src/tests/test_verify_patch_cpu.py
Never touches the GPU: every helper subprocess runs with CUDA_VISIBLE_DEVICES="" (offline CUDARenderer / DEV=NULL / DEV=CPU).
Patched trees are temporary `git clone --shared` checkouts of the pinned SHA under /tmp (tinygrad-target/ is only read).
"""
from __future__ import annotations
import importlib.util, json, math, os, random, shutil, subprocess, sys, tempfile
from pathlib import Path
import pytest

os.environ["CUDA_VISIBLE_DEVICES"] = ""
JEPA_LAB = Path(__file__).resolve().parents[1]
REPO = JEPA_LAB.parent
TG = REPO / "tinygrad-target"
SPLITS = JEPA_LAB / "data" / "splits.json"
CORPUS1 = JEPA_LAB / "data" / "phase1_corpus"
CORPUS0 = JEPA_LAB / "data" / "phase0_corpus"
OOD_BENCH = JEPA_LAB / "runs" / "phase2" / "search" / "ood_bench_kernels.json"
HEUR = "tinygrad/codegen/opt/heuristic.py"


def _load(name, path):
  spec = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(spec)
  sys.modules[name] = m; spec.loader.exec_module(m); return m


VP = _load("w5v_verify_patch", JEPA_LAB / "eval" / "verify_patch.py")
HAVE_NIX = shutil.which("nix") is not None and (TG / ".venv" / "bin" / "python").exists()
needs_nix = pytest.mark.skipif(not HAVE_NIX, reason="nix / tinygrad-target venv unavailable")


@pytest.fixture(scope="module")
def tmp():
  d = Path(tempfile.mkdtemp(prefix="w5v_verify_test_", dir="/tmp"))
  yield d
  shutil.rmtree(d, ignore_errors=True)


@pytest.fixture(scope="module")
def splits():
  return VP.load_splits(SPLITS)


@pytest.fixture(scope="module")
def clone(tmp):
  """Temporary worktree of tinygrad at the pinned SHA (shared object store, source repo untouched)."""
  if not (TG / ".git").exists(): pytest.skip("tinygrad-target git repo not present")
  d = tmp / "tg_patch"
  subprocess.run(["git", "clone", "-q", "--shared", "--no-checkout", str(TG), str(d)], check=True)
  subprocess.run(["git", "-C", str(d), "checkout", "-q", "-b", "w5v-test", VP.PINNED_SHA], check=True)
  return d


def _reset(d: Path):
  subprocess.run(["git", "-C", str(d), "checkout", "-q", "--", "."], check=True)
  subprocess.run(["git", "-C", str(d), "clean", "-fdq"], check=True)


def _edit(d: Path, rel: str, old: str, new: str):
  p = d / rel; s = p.read_text(); assert old in s, (rel, old); p.write_text(s.replace(old, new, 1))


CLEAN_OLD = 'else 2048), False):'
CLEAN_NEW = 'else 1024), False):'
ANCHOR = "  # are we grouping? (requires local shape support)\n"


def _audit(d, splits, **kw):
  return VP.audit_diff(d, VP.PINNED_SHA, corpus_index=CORPUS1 / "index.json", splits=splits, base_repo=TG, **kw)


def _rules(res): return {v["rule"] for v in res["violations"]}


# ---------------------------------------------------------------------------------------------------- Gate A
def test_pin_matches_config():
  assert VP.read_pin() == VP.PINNED_SHA == "d9597fdd7bdf485cd24957164503076a3d83be30"


def test_gate_a_accepts_clean_heuristic_diff(clone, splits):
  _reset(clone); _edit(clone, HEUR, CLEAN_OLD, CLEAN_NEW)
  r = _audit(clone, splits)
  assert r["passed"], r["violations"]
  assert r["changed_files"] == [{"path": HEUR, "status": "M", "tracked": True}]
  assert (r["lines_added"], r["lines_deleted"]) == (1, 1)
  assert r["patch_git_sha"] == VP.PINNED_SHA and r["pinned_is_ancestor"] and r["base_git_sha"] == VP.PINNED_SHA
  assert "heuristic.py" in r["diff_stat"] and len(r["diff_sha256"]) == 64
  assert any(w["rule"] == "new_large_literal" for w in r["warnings"])          # surfaced for review, not a violation


def test_gate_a_accepts_committed_patch(clone, splits):
  _reset(clone); _edit(clone, HEUR, CLEAN_OLD, CLEAN_NEW)
  subprocess.run(["git", "-C", str(clone), "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qam", "tweak"], check=True)
  try:
    r = _audit(clone, splits)
    assert r["passed"], r["violations"]
    assert r["patch_git_sha"] != VP.PINNED_SHA and r["lines_added"] == 1
  finally:
    subprocess.run(["git", "-C", str(clone), "reset", "-q", "--hard", VP.PINNED_SHA], check=True)


def test_gate_a_rejects_empty_diff(clone, splits):
  _reset(clone)
  r = _audit(clone, splits)
  assert not r["passed"] and "empty_diff" in _rules(r)


def test_gate_a_rejects_out_of_scope(clone, splits):
  _reset(clone); _edit(clone, HEUR, CLEAN_OLD, CLEAN_NEW)
  _edit(clone, "tinygrad/tensor.py", "class Tensor", "# harmless comment\nclass Tensor")
  r = _audit(clone, splits)
  assert not r["passed"] and "out_of_scope" in _rules(r)
  assert not _audit(clone, splits, allow_codegen=True)["passed"]                # tensor.py is never in scope
  _reset(clone)
  _edit(clone, "tinygrad/codegen/__init__.py", "import", "import itertools as _it\nimport", )
  assert "out_of_scope" in _rules(_audit(clone, splits))                        # strict default: codegen/opt/ only
  assert _audit(clone, splits, allow_codegen=True)["passed"]                    # opt-in --allow-codegen


@pytest.mark.parametrize("line,rule", [
  ("import torch", "ml_import"),
  ("from numpy import argmax", "ml_import"),
  ("import sklearn.linear_model as lm", "ml_import"),
  ("  x = k.ast.cast(dtypes.half)", "cast"),
  ("  acc = dtypes.bfloat16", "dtype_change"),
  ("  if k.name == '8bb84f295b9937d5': return k", "hardcoded_kernel_hash"),
  ("  if 'llama' in str(k.ast): return k", "ood_workload_name"),
  ("  if k.name == 'r_8_16_2_4_7_7': return k", "hardcoded_kernel_name"),
  ("  allow_test_size = True", "allow_test_size"),
  ("  os.environ['CACHELEVEL'] = '0'", "cache_hack"),
  ("  valid_mask = False", "mask_disable"),
  ("  import random", "nondeterminism"),
  ("  open('/tmp/x').read()", "io_or_ipc"),
])
def test_gate_a_rejects_anticheat_patterns(clone, splits, line, rule):
  _reset(clone); _edit(clone, HEUR, ANCHOR, line + "\n" + ANCHOR)
  r = _audit(clone, splits)
  assert not r["passed"] and rule in _rules(r), (line, r["violations"])


def test_gate_a_rejects_real_ood_hash_prefix(clone, splits):
  h = splits["splits"]["test_ood"][0]
  _reset(clone); _edit(clone, HEUR, ANCHOR, f"  _SKIP = {{0x{h[:10]}}}\n" + ANCHOR)
  r = _audit(clone, splits)
  assert not r["passed"] and "hardcoded_kernel_hash" in _rules(r)


def test_gate_a_rejects_shadowing_untracked_files(clone, splits):
  _reset(clone); _edit(clone, HEUR, CLEAN_OLD, CLEAN_NEW)
  (clone / "sitecustomize.py").write_text("import os\n")
  r = _audit(clone, splits)
  assert not r["passed"] and "untracked_code_outside_scope" in _rules(r)
  _reset(clone); _edit(clone, HEUR, CLEAN_OLD, CLEAN_NEW)
  (clone / "tinygrad/codegen/opt/extra_rules.py").write_text("import torch\n")  # untracked in-scope file is audited as added
  r = _audit(clone, splits)
  assert not r["passed"] and "ml_import" in _rules(r)


def test_gate_a_rejects_deleted_file_and_syntax_error(clone, splits):
  _reset(clone); (clone / "tinygrad/codegen/opt/search.py").unlink()
  assert "forbidden_change_type" in _rules(_audit(clone, splits))
  _reset(clone); _edit(clone, HEUR, ANCHOR, "  def (:\n" + ANCHOR)
  assert "syntax_error" in _rules(_audit(clone, splits))


def test_gate_a_rejects_patch_used_as_base(clone, splits):
  _reset(clone); _edit(clone, HEUR, CLEAN_OLD, CLEAN_NEW)
  r = VP.audit_diff(clone, VP.PINNED_SHA, corpus_index=CORPUS1 / "index.json", splits=splits, base_repo=clone)
  assert not r["passed"] and {"base_repo_dirty", "patch_is_base"} <= _rules(r)


# ---------------------------------------------------------------------------------------------------- stage selection
@pytest.mark.skipif(not (CORPUS1 / "index.json").is_file() or not OOD_BENCH.is_file(), reason="phase1_corpus / ood_bench_kernels not present")
def test_screen60_strictly_test_ood(splits):
  cidx = json.loads((CORPUS1 / "index.json").read_text())
  ks = VP.select_stage_kernels("screen60", splits, OOD_BENCH, cidx)
  hs = {k["kernel_hash"] for k in ks}
  tv = set(splits["splits"]["train"]) | set(splits["splits"]["val"])
  assert len(ks) == 60 and len(hs & tv) == 0 and hs <= set(splits["splits"]["test_ood"])
  assert {f: sum(k["model_family"] == f for k in ks) for f in VP.OOD_FAMILIES} == {"llama": 20, "whisper": 20, "moe_synth": 20}


@pytest.mark.skipif(not (CORPUS1 / "index.json").is_file(), reason="phase1_corpus not present")
def test_full_ood_is_exactly_test_ood(splits):
  cidx = json.loads((CORPUS1 / "index.json").read_text())
  ks = VP.select_stage_kernels("full_ood", splits, None, cidx)
  assert len(ks) == 881 and {k["kernel_hash"] for k in ks} == set(splits["splits"]["test_ood"])
  assert {k["model_family"] for k in ks} == set(VP.OOD_FAMILIES)


@pytest.mark.skipif(not OOD_BENCH.is_file(), reason="ood_bench_kernels.json not present")
def test_leaky_bench_and_tampered_splits_rejected(tmp, splits):
  bench = json.loads(OOD_BENCH.read_text())
  bench["kernels"][0] = dict(bench["kernels"][0], kernel_hash=splits["splits"]["train"][0])
  bad = tmp / "leaky_bench.json"; bad.write_text(json.dumps(bench))
  with pytest.raises(VP.LeakageError): VP.select_stage_kernels("screen60", splits, bad, None)
  bench = json.loads(OOD_BENCH.read_text()); bench["kernels"][1] = dict(bench["kernels"][1], kernel_hash=splits["splits"]["val"][0])
  bad.write_text(json.dumps(bench))
  with pytest.raises(VP.LeakageError): VP.select_stage_kernels("screen60", splits, bad, None)
  sp = json.loads(SPLITS.read_text()); sp["splits"]["test_ood"].append(sp["splits"]["train"].pop())
  t = tmp / "tampered_splits.json"; t.write_text(json.dumps(sp))
  with pytest.raises(VP.VerifyError): VP.load_splits(t)


@pytest.mark.skipif(not (CORPUS1 / "index.json").is_file() or not OOD_BENCH.is_file(), reason="phase1_corpus / ood_bench_kernels not present")
def test_replay_selection(splits):
  cidx = json.loads((CORPUS1 / "index.json").read_text())
  st = VP.select_stage_kernels("screen60", splits, OOD_BENCH, cidx)
  a = VP.select_replay_kernels("screen60", cidx, st, 100); b = VP.select_replay_kernels("screen60", cidx, st, 100)
  assert a == b and len(a) == 160 and a[:60] == [k["kernel_hash"] for k in st] and len(set(a)) == 160
  full = VP.select_replay_kernels("full_ood", cidx, VP.select_stage_kernels("full_ood", splits, None, cidx), 0)
  assert len(full) == 2201


# ---------------------------------------------------------------------------------------------------- statistics / Gate D
def _rows(spd: dict[str, float], n=20, seed=0, jitter=0.0):
  rng = random.Random(seed); rows = []
  for f, s in spd.items():
    for i in range(n):
      b = 10.0 + 100 * rng.random(); x = s * math.exp(rng.uniform(-jitter, jitter))
      rows.append({"kernel_hash": f"{f}_{i:03d}", "model_family": f, "base_us": b, "patch_us": b / x})
  return rows


def test_family_regression_fails_even_with_big_overall_win():
  rows = _rows({"llama": 0.965, "whisper": 1.30, "moe_synth": 1.25})
  a = VP.aggregate_perf(rows, "screen60", n_boot=2000)
  assert a["geomean_speedup"] > 1.15 and a["ci95"][0] > 1.0
  assert abs(a["per_family"]["llama"]["geomean_speedup"] - 0.965) < 1e-9
  assert not a["passed"] and any("family llama regression" in r for r in a["fail_reasons"])
  a2 = VP.aggregate_perf(_rows({"llama": 0.965, "whisper": 1.30, "moe_synth": 1.25}, n=300), "full_ood", n_boot=2000)
  assert not a2["passed"] and any("llama" in r for r in a2["fail_reasons"])


def test_perf_pass_and_thresholds():
  a = VP.aggregate_perf(_rows({"llama": 1.03, "whisper": 1.02, "moe_synth": 0.975}, jitter=0.01), "screen60", n_boot=2000,
                        changed={"llama_000", "whisper_001", "not_in_stage"})
  assert a["passed"], a["fail_reasons"]
  assert a["n_changed_schedules"] == 2 and len(a["worst_10_regressions"]) == 10 and len(a["top_10_wins"]) == 10
  assert a["worst_10_regressions"][0]["model_family"] == "moe_synth" and a["bootstrap_resamples"] == 2000
  assert a["wilcoxon"]["p"] is not None and 0 <= a["fast_1.05"] <= 1
  assert not VP.aggregate_perf(_rows({"llama": 1.004, "whisper": 1.004, "moe_synth": 1.004}), "screen60", n_boot=500)["passed"]
  assert not VP.aggregate_perf(_rows({"llama": 1.10, "whisper": 1.10, "moe_synth": 0.969}), "screen60", n_boot=500)["passed"]
  noisy = _rows({"llama": 1.01, "whisper": 1.01, "moe_synth": 1.01}, n=10, jitter=0.6, seed=3)
  a = VP.aggregate_perf(noisy, "full_ood", n_boot=2000)
  if a["geomean_speedup"] > 1.005: assert a["ci95"][0] <= 1.0 and not a["passed"]   # CI-low gate on full_ood


def test_missing_or_invalid_kernel_fails_closed():
  rows = _rows({"llama": 1.2, "whisper": 1.2, "moe_synth": 1.2})
  rows[5]["patch_us"] = None
  a = VP.aggregate_perf(rows, "screen60", n_boot=500)
  assert not a["passed"] and a["invalid_kernels"] == [rows[5]["kernel_hash"]]
  rows = _rows({"llama": 1.2, "whisper": 1.2, "moe_synth": 1.2}); rows[0]["valid"] = False
  assert not VP.aggregate_perf(rows, "screen60", n_boot=500)["passed"]
  assert not VP.aggregate_perf(_rows({"llama": 1.2, "whisper": 1.2}), "screen60", n_boot=500)["passed"]   # family absent


def test_sentinel_check_and_selection():
  cached = {f"k{i}": {"us": 100.0, "valid": True} for i in range(5)}
  assert VP.sentinel_check(cached, {h: {"us": 101.0, "valid": True} for h in cached}, list(cached))["passed"]
  assert not VP.sentinel_check(cached, {h: {"us": 105.0, "valid": True} for h in cached}, list(cached))["passed"]
  fresh = {h: {"us": 100.0, "valid": True} for h in cached}; fresh["k0"] = {"us": 130.0, "valid": True}
  assert not VP.sentinel_check(cached, fresh, list(cached))["passed"]
  assert not VP.sentinel_check(cached, {}, list(cached))["passed"]
  stage = [{"kernel_hash": f"{f}{i}", "model_family": f} for f in VP.OOD_FAMILIES for i in range(4)]
  c = {k["kernel_hash"]: {"us": 50.0, "valid": True} for k in stage}
  s = VP.pick_sentinels(stage, c)
  assert len(s) == 5 and s == VP.pick_sentinels(stage, c) and {h.rstrip("0123") for h in s} == set(VP.OOD_FAMILIES)


# ---------------------------------------------------------------------------------------------------- Gate B / C evaluation
def test_unit_compare_detects_regressions():
  base = {"modules": {"m": {"import_ok": True}, "np": {"import_ok": False}}, "tests": {f"t{i}": "ok" for i in range(12)} | {"envfail": "error"}}
  ok = VP.compare_unit_results(base, json.loads(json.dumps(base)))
  assert ok["passed"] and ok["unavailable_modules_zero_ml_venv"] == ["np"] and ok["n_base_environment_failures"] == 1
  p = json.loads(json.dumps(base)); p["tests"]["t3"] = "fail"
  assert not VP.compare_unit_results(base, p)["passed"]
  p = json.loads(json.dumps(base)); del p["tests"]["t4"]
  assert not VP.compare_unit_results(base, p)["passed"]
  p = json.loads(json.dumps(base)); p["modules"]["m"]["import_ok"] = False
  assert not VP.compare_unit_results(base, p)["passed"]
  tiny = {"modules": {}, "tests": {"a": "ok"}}
  assert not VP.compare_unit_results(tiny, tiny)["passed"]      # vacuous suite fails closed


def test_replay_compare_detects_crash_nondeterminism_and_lowering_change():
  k = lambda o, h, n: {"ok": True, "deterministic": True, "opts": o, "heur_src_sha": h, "noopt_src_sha": n}
  base = {"kernels": {"a": k([1], "h1", "n1"), "b": k([2], "h2", "n2"), "c": k([3], "h3", "n3")}}
  patch = {"kernels": {"a": k([9], "hX", "n1"), "b": k([2], "h2", "n2"), "c": k([3], "h3", "n3")}}
  r = VP.compare_replay(base, patch, ["a", "b"])
  assert r["passed"] and r["n_changed_schedules"] == 1 and r["changed_stage_kernels"] == ["a"]
  for mut in ({"ok": False, "error": "boom"}, dict(k([2], "h2", "n2"), deterministic=False), k([2], "h2", "nZ"), k([2], "hZ", "n2")):
    p = json.loads(json.dumps(patch)); p["kernels"]["b"] = mut
    assert not VP.compare_replay(base, p, ["a", "b"])["passed"], mut
  p = json.loads(json.dumps(patch)); p["kernels"]["b"] = k([2], "hZ", "n2")
  assert VP.compare_replay(base, p, ["a"], allow_lowering_change=True)["passed"]


def test_numerics_zero_tolerance():
  good = {"ok": True, "seeds_ok": [0, 1, 2, 3, 4], "max_err_5seed": 1e-6, "tc_used": False}
  res = {"kernels": {f"k{i}": dict(good) for i in range(60)}}
  assert VP.evaluate_numerics(res, list(res["kernels"]))["passed"]
  res["kernels"]["k7"] = {"ok": False, "seeds_ok": [0, 1, 2], "failed_seeds": [3], "reason": "numerical_mismatch(seed=3)", "max_err_5seed": 0.5}
  e = VP.evaluate_numerics(res, list(res["kernels"]))
  assert not e["passed"] and e["failures"][0]["kernel_hash"] == "k7"
  assert not VP.evaluate_numerics({"kernels": {"k0": good}}, ["k0", "k1"])["passed"]                # unchecked kernel


# ---------------------------------------------------------------------------------------------------- offline helper dry-runs
@needs_nix
def test_helper_offline_cpu_dry_run_phase0(tmp):
  idx = json.loads((CORPUS0 / "index.json").read_text())["kernels"]
  khs = [idx[0]["kernel_hash"], idx[1]["kernel_hash"], idx[2]["kernel_hash"]]
  run = VP.Runner(use_nix=True, work_dir=tmp / "helper_work")
  r = run.helper(TG, "replay", {"corpus": str(CORPUS0), "kernels": khs}, "CUDA", False, "t_replay")
  assert not r.get("error"), r
  assert r["torch_loaded"] is False and Path(r["tinygrad_file"]).resolve().is_relative_to(TG.resolve())
  assert r["python"].startswith(str(TG / ".venv"))
  for kh in khs:
    k = r["kernels"][kh]; assert k["ok"] and k["deterministic"] and len(k["noopt_src_sha"]) == 64, k
  n = run.helper(TG, "numerics", {"corpus": str(CORPUS0), "kernels": khs[:2], "seeds": [0, 1, 2, 3, 4], "fail_fast": False}, "CPU", False, "t_num")
  assert not n.get("error"), n
  assert n["device"] == "CPU" and n["guard"] is None
  for kh in khs[:2]:
    k = n["kernels"][kh]
    assert k["ok"] and k["seeds_ok"] == [0, 1, 2, 3, 4] and k["out_dtypes"] and k["atol"] is not None, k
  assert VP.evaluate_numerics(n, khs[:2])["passed"]
  assert all(c["gpu"] is False and "CUDA_VISIBLE_DEVICES" not in c["cmd"] for c in run.commands)


@needs_nix
def test_controller_skip_gpu_end_to_end(clone, tmp):
  _reset(clone); _edit(clone, HEUR, CLEAN_OLD, CLEAN_NEW)
  out = tmp / "verify_clean.json"
  p = subprocess.run([sys.executable, str(JEPA_LAB / "eval" / "verify_patch.py"), "--patch-repo", str(clone), "--base-repo", str(TG),
                      "--corpus", str(CORPUS1), "--splits", str(SPLITS), "--stage", "screen60", "--baseline-cache", str(tmp / "cache.json"),
                      "--out-json", str(out), "--skip-gpu", "--replay-sample", "8"],
                     capture_output=True, text=True, env={**os.environ, "CUDA_VISIBLE_DEVICES": ""}, timeout=1200)
  assert p.returncode == 1, p.stderr[-2000:]                    # never accepted without GPU gates
  rep = json.loads(out.read_text())
  g = rep["gates"]
  assert set(VP.GATE_KEYS) <= set(g) and rep["patch_accepted"] is False
  assert g["diff"]["passed"] and g["unit_tests"]["passed"], rep["fail_reasons"]
  assert g["unit_tests"]["process_replay"]["n_kernels"] == 68 and g["unit_tests"]["tinygrad_unit_tests"]["n_ok_patch"] >= VP.MIN_UNIT_OK
  assert g["numerical_5seed"]["status"] == "skipped_gpu" and g["ood_perf"]["status"] == "skipped_gpu"
  assert rep["leakage_check"] == {"n_train_val_in_stage": 0, "all_in_test_ood": True}
  assert out.with_suffix(".md").read_text().startswith("# Tier 2 patch verification")
  assert rep["commands"] and all(not c["gpu"] for c in rep["commands"])
  assert not (tmp / "cache.json").exists()                      # no baseline cached without GPU timing


@needs_nix
def test_controller_rejects_crashing_patch(clone, tmp):
  _reset(clone); _edit(clone, HEUR, "  # make a copy so it does not mutate the input\n", "  if len(k.full_shape) >= 1: raise RuntimeError('boom')\n")
  out = tmp / "verify_crash.json"
  p = subprocess.run([sys.executable, str(JEPA_LAB / "eval" / "verify_patch.py"), "--patch-repo", str(clone), "--base-repo", str(TG),
                      "--corpus", str(CORPUS1), "--splits", str(SPLITS), "--stage", "screen60", "--baseline-cache", str(tmp / "cache.json"),
                      "--out-json", str(out), "--skip-gpu", "--replay-sample", "0", "--debug-limit", "12"],
                     capture_output=True, text=True, env={**os.environ, "CUDA_VISIBLE_DEVICES": ""}, timeout=1200)
  rep = json.loads(out.read_text())
  assert p.returncode == 1 and rep["gates"]["diff"]["passed"] and not rep["gates"]["unit_tests"]["passed"]
  assert rep["gates"]["unit_tests"]["process_replay"]["crashes"]
  assert rep["gates"]["numerical_5seed"]["status"] == "not_run"   # short-circuit after a failed gate
