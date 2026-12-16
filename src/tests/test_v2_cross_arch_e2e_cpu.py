"""CPU-only tests for Worker V2-D-CrossArch: exported Tier-2 patches, the Colab V2 Tier-2 E2E worker, and the Metal (M1 Max) runner.
Never touches a GPU (CUDA_VISIBLE_DEVICES=""), never ssh-es (plan-only / pure functions only)."""
import hashlib, importlib.util, json, os, re, subprocess, sys, tarfile
from pathlib import Path
import pytest

os.environ["CUDA_VISIBLE_DEVICES"] = ""
JL = Path(__file__).resolve().parents[1]
REPO = JL.parent
TG = REPO / "tinygrad-target"
PATCH_DIR = JL / "runs" / "v2" / "tier2_patches"
COLAB = JL / "scripts" / "colab_v2_tier2_e2e_worker.py"
METAL = JL / "scripts" / "metal_v2_runner.py"
PIN = "d9597fdd7bdf485cd24957164503076a3d83be30"
PATCHES = ("p1-tc-multi-reduce", "p2-p4-coalesced", "combined-v2-coalesced", "v2-r3-metal-safe")
METAL_PATCHES = ("p1-tc-multi-reduce", "p2-p4-coalesced", "combined-v2-coalesced")

def _load(path: Path, name: str):
  spec = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m

@pytest.fixture(scope="module")
def colab(): return _load(COLAB, "colab_v2_worker")
@pytest.fixture(scope="module")
def metal(): return _load(METAL, "metal_v2_runner")
has_v2_patches = pytest.mark.skipif(not (PATCH_DIR / "patches_manifest.json").is_file(), reason="src/runs/v2/tier2_patches not present")

@pytest.fixture(scope="module")
def manifest():
  if not (PATCH_DIR / "patches_manifest.json").is_file(): pytest.skip("src/runs/v2/tier2_patches not present")
  return json.loads((PATCH_DIR / "patches_manifest.json").read_text())

def _env(**kw):
  e = {k: v for k, v in os.environ.items() if k not in ("HF_TOKEN", "TINY_RSI_HF_BUCKET")}; e.update(CUDA_VISIBLE_DEVICES="", **kw); return e

# ------------------------------------------------------------------------------------------------ patches
def test_manifest_sha256_and_base(manifest):
  assert manifest["base_sha"] == PIN
  assert set(manifest["patches"]) == set(PATCHES)
  for p, rec in manifest["patches"].items():
    for f, key in ((rec["patch_file"], "patch_sha256"), (rec["diff_file"], "diff_sha256")):
      assert hashlib.sha256((PATCH_DIR / f).read_bytes()).hexdigest() == rec[key], f
    assert rec["files"] == ["tinygrad/codegen/opt/heuristic.py"]
    assert rec["apply_check"]["ok"]

@has_v2_patches
@pytest.mark.parametrize("p", PATCHES)
def test_patch_is_mail_format_against_pin(p):
  txt = (PATCH_DIR / f"{p}.patch").read_text()
  assert txt.startswith("From ") and "Subject: [PATCH]" in txt and "+++ b/tinygrad/codegen/opt/heuristic.py" in txt
  assert "torch" not in "".join(l for l in txt.splitlines() if l.startswith("+") and not l.startswith("+++"))   # no ML deps sneak in

@has_v2_patches
@pytest.mark.skipif(not (TG / ".git").exists(), reason="tinygrad-target repo missing")
@pytest.mark.parametrize("p", PATCHES)
def test_patch_applies_cleanly_on_pin(colab, p):
  r = colab.check_patch_applies(TG, PATCH_DIR / f"{p}.patch", PIN)
  assert r["ok"], r["stderr"]

@has_v2_patches
@pytest.mark.skipif(not (TG / ".git").exists(), reason="tinygrad-target repo missing")
@pytest.mark.parametrize("p", PATCHES)
def test_patch_matches_committed_branch(p):
  """the exported .diff must be byte-identical to `git diff pin..rsi/<p>` (no drift between branch and exported artifact)"""
  live = subprocess.run(["git", "-C", str(TG), "diff", PIN, f"rsi/{p}"], capture_output=True, text=True, check=True).stdout
  assert live == (PATCH_DIR / f"{p}.diff").read_text()

@has_v2_patches
@pytest.mark.skipif(not (TG / ".git").exists(), reason="tinygrad-target repo missing")
def test_patched_heuristic_compiles(tmp_path):
  """apply each patch to the pinned heuristic.py in a scratch dir and byte-compile the result (syntax-level sanity, no tinygrad import)"""
  src = subprocess.run(["git", "-C", str(TG), "show", f"{PIN}:tinygrad/codegen/opt/heuristic.py"], capture_output=True, check=True).stdout
  for p in PATCHES:
    d = tmp_path / p; f = d / "tinygrad/codegen/opt/heuristic.py"; f.parent.mkdir(parents=True); f.write_bytes(src)
    subprocess.run(["git", "apply", str(PATCH_DIR / f"{p}.patch")], cwd=d, check=True)
    compile(f.read_text(), str(f), "exec")
    assert f.read_bytes() != src

# ------------------------------------------------------------------------------------------------ colab worker
def test_colab_top_level_is_stdlib_only(colab):
  assert "torch" not in sys.modules or True   # pytest env may have torch; check the module source instead
  heads = [l for l in COLAB.read_text().splitlines() if re.match(r"^(import|from) ", l)]
  mods = {m.strip().split(".")[0] for l in heads for m in re.sub(r"^(from (\S+) import .*|import (.*))$", lambda x: x.group(2) or x.group(3), l).split(",")}
  assert not mods & {"torch", "numpy", "tinygrad", "lance", "huggingface_hub"}, mods

@pytest.mark.parametrize("tag,sms", [("a100", 108), ("g4", 188), ("l4", 58)])
def test_colab_plan_only(tag, sms):
  tok = "hf_" + "FAKEtokenForRedaction" + "Test123"  # concatenated synthetic dummy
  r = subprocess.run([sys.executable, str(COLAB), "--plan-only", "--gpu-tag", tag, "--hf-token", tok], capture_output=True, text=True, env=_env(), timeout=60)
  assert r.returncode == 0, r.stderr
  assert tok not in r.stdout and tok not in r.stderr        # token redaction (argv echo)
  d = json.loads(r.stdout)
  assert d["token_present"] and d["tinygrad_sha"] == PIN and d["expected_sm_count"] == sms
  assert d["upload_to"] == f"hf://buckets/your-org/tiny-rsi-traces/v2/tier2_e2e/{tag}/"
  assert [e["patch"] for e in d["e2e"]] == list(PATCHES)
  for e in d["e2e"]:
    assert "--no-nix" in e["cmd"] and "--base-repo" in e["cmd"] and "--patch-repo" in e["cmd"] and "--out-json" in e["cmd"]
    assert len(e["items"]) == 10
  assert d["guard_relaxations_if_needed"] == {"GPU_GUARD_ALLOW_NO_PERSIST": "1", "GPU_GUARD_ALLOW_NAMES": "python,python3,python3.12"}
  suites = {(t["tree"], t["path"]) for t in d["upstream_tests"]}
  for path in ("test/null/test_linearizer.py", "test/null/test_process_replay.py", "test/runtime/test_linearizer.py", "test/runtime/test_linearizer_dumb.py",
               "test/runtime/test_search.py", "test/runtime/test_tensor_cores.py", "test/runtime/test_ops.py"):
    assert ("combined-v2-coalesced", path) in suites and ("master", path) in suites
  assert any(t["dev"] == "CUDA" and t["path"] == "test/runtime/test_ops.py" for t in d["upstream_tests"])
  assert "tg-test-venv" in d["venvs"]["tests"] and d["venvs"]["tests"] != d["venvs"]["tinygrad"]
  assert f"colab_summary_{tag}.json" in d["outputs"]

def test_colab_plan_only_env_token_redacted():
  tok = "hf_" + "ENVtokenShouldNever" + "Print999"  # concatenated synthetic dummy
  r = subprocess.run([sys.executable, str(COLAB), "--plan-only", "--gpu-tag", "a100"], capture_output=True, text=True, env=_env(HF_TOKEN=tok), timeout=60)
  assert r.returncode == 0 and tok not in r.stdout and json.loads(r.stdout)["token_present"]

def test_colab_redact_and_log(colab, capsys):
  colab.SECRETS.append("hf_SECRETxyz")
  try:
    colab.log("token=hf_SECRETxyz"); assert "hf_SECRETxyz" not in capsys.readouterr().out
    assert colab.redact({"a": ["x hf_SECRETxyz y"]}) == {"a": ["x *** y"]}
  finally: colab.SECRETS.remove("hf_SECRETxyz")

def test_colab_tag_from_name(colab):
  assert colab.tag_from_name("NVIDIA A100-SXM4-40GB") == "a100"
  assert colab.tag_from_name("NVIDIA L4") == "l4"
  assert colab.tag_from_name("NVIDIA RTX PRO 6000 Blackwell Server Edition") == "g4"

def test_colab_junit_summary(colab, tmp_path):
  x = tmp_path / "j.xml"
  x.write_text('<testsuites><testsuite tests="4" failures="1" errors="1" skipped="1"><testcase classname="A" name="ok"/>'
               '<testcase classname="A" name="bad"><failure message="boom"/></testcase><testcase classname="B" name="err"><error message="E"/></testcase>'
               '<testcase classname="B" name="sk"><skipped/></testcase></testsuite></testsuites>')
  s = colab.junit_summary(x)
  assert (s["tests"], s["passed"], s["failures"], s["errors"], s["skipped"]) == (4, 1, 1, 1, 1)
  assert {f["id"] for f in s["failed_ids"]} == {"A::bad", "B::err"}

def test_colab_summarize_e2e_surfaces_drift(colab, tmp_path):
  rows = [{"workload": "llama_block_fwd", "dtype": "bf16", "speedup_x": 1.8, "step_ms_base": 9.0, "step_ms_patch": 5.0, "allclose": True, "jit_bitexact": True,
           "drift_rejected": False, "valid": True, "errors": []},
          {"workload": "moe_block_fwd", "dtype": "fp32", "speedup_x": 1.0, "step_ms_base": 4.0, "step_ms_patch": 4.0, "allclose": True, "jit_bitexact": True,
           "drift_rejected": True, "valid": False, "errors": []}]
  raw = {"moe_block_fwd:fp32": {"base": {"attempts": 3, "drift_rejected": True, "clock_drift_gfx_pct": 7.5, "drift_history": [{"gfx": 9}, {"gfx": 8}, {"gfx": 7.5}]},
                                "patch": {"attempts": 1, "drift_rejected": False, "clock_drift_gfx_pct": 0.4}}}
  f = tmp_path / "e2e.json"; f.write_text(json.dumps({"rows": rows, "raw": raw}))
  s = colab.summarize_e2e(f)
  assert s["valid"] == 1 and s["drift_rejected_rows"] == 1 and s["retried_windows"] == 1
  assert abs(s["geomean_speedup_valid"] - 1.8) < 1e-9 and abs(s["total_step_speedup_valid"] - 1.8) < 1e-9
  assert any(d["attempts"] == 3 and d["gfx_pct"] == 7.5 for d in s["drift"])

def test_colab_make_bundle(colab, tmp_path, manifest):
  pd = tmp_path / "patches"; pd.mkdir()
  for p in PATCHES: (pd / f"{p}.patch").write_bytes((PATCH_DIR / f"{p}.patch").read_bytes())
  (pd / "patches_manifest.json").write_text(json.dumps(manifest))
  tgz = colab.make_bundle(JL, pd)
  assert Path(str(tgz) + ".sha256").read_text().split()[0] == hashlib.sha256(tgz.read_bytes()).hexdigest()
  names = set(tarfile.open(tgz).getnames())
  for f in ("src/eval/e2e_bench.py", "src/envs/tinygrad_rsi/workloads.py", "src/envs/tinygrad_rsi/tg_worker.py", "src/scripts/gpu_guard.py",
            "src/runs/v2/tier2_patches/patches_manifest.json", *[f"src/runs/v2/tier2_patches/{p}.patch" for p in PATCHES]):
    assert f in names, f
  assert not any("splits.json" in n or ".venv" in n for n in names)

# ------------------------------------------------------------------------------------------------ metal runner
def test_metal_plan_only_no_ssh():
  r = subprocess.run([sys.executable, str(METAL), "--plan-only", "--host", "nobody@invalid.invalid"], capture_output=True, text=True, env=_env(), timeout=60)
  assert r.returncode == 0, r.stderr
  d = json.loads(r.stdout)
  assert d["plan_only"] and d["tinygrad_sha"] == PIN and d["remote_base"].endswith("/tiny-rsi-metal")
  assert d["wrap"].startswith("nohup caffeinate -dimsu")
  assert len(d["gate0"]["ops"]) == 15 and d["gate0"]["runs"] == 5 and d["gate0"]["l2_scrub_bytes"] == 96 * 1024 * 1024
  assert d["patches"] == list(METAL_PATCHES) and len(d["workloads"]) == 5
  assert {t["path"] for t in d["upstream_tests"]} >= {"test/runtime/test_linearizer.py", "test/runtime/test_linearizer_dumb.py",
                                                      "test/runtime/test_tensor_cores.py", "test/runtime/test_ops.py"}
  assert all(t["dev"] in ("METAL", "NULL") for t in d["upstream_tests"])
  prov = d["remote_scripts"]["provision"]
  assert PIN in prov and "uv venv -q --python 3.12 $B/venv-tg" in prov and "uv venv -q --python 3.12 $B/venv-test" in prov
  assert 'test -z "$(uv pip freeze --python $B/venv-tg/bin/python)"' in prov       # zero-ML-deps tinygrad venv enforced
  for p in METAL_PATCHES: assert f"apply --index $B/lab/{p}.patch" in prov and f"sha256 mismatch {p}" in prov

def test_metal_remote_scope_confined(metal):
  rem = metal.Remote("x@y", Path("/tmp/none"), dry=True)
  pre = rem.preamble()
  assert rem.base == os.environ.get("TINY_RSI_METAL_BASE", "$HOME/tiny-rsi-metal")   # dry: remote $HOME placeholder
  for k in ("UV_CACHE_DIR=$B/", "UV_PYTHON_INSTALL_DIR=$B/", "XDG_CACHE_HOME=$B/", "TMPDIR=$B/", "cd $B"): assert k in pre
  bodies = metal.step_bodies(metal.build_parser().parse_args([]), rem.base)
  allsrc = pre + "\n".join(bodies.values())
  assert "rm -rf" not in allsrc and "sudo" not in allsrc
  for tok in re.findall(r"(?<![\w$])(/(?:Users|home)/\S+|~/\S+)", allsrc): assert tok.startswith(rem.base), tok

def test_metal_stats_and_gate0_aggregate(metal, tmp_path):
  s = metal.stats([1.0, 2.0, 3.0, 4.0, 5.0])
  assert s["median"] == 3.0 and s["q1"] == 2.0 and s["q3"] == 4.0 and s["iqr"] == 2.0
  assert abs(s["cv_pct"] - 100 * 1.5811388300841898 / 3.0) < 1e-9
  files = []
  for i, m in enumerate([1.00, 1.02, 0.98, 1.01, 0.99]):
    ops = {"opA": {"dtype": "fp32", "times_ms": [m] * 5, "median_ms": m, "cv_pct": 0.0, "checksum_finite": True},
           "opB": {"dtype": "fp16", "error": "boom"}}
    f = tmp_path / f"r{i}.json"; f.write_text(json.dumps({"run_idx": i, "repeats": 5, "warmup": 3, "state_before": {}, "state_after": {}, "ops": ops})); files.append(f)
  r = metal.gate0_aggregate(files, tmp_path / "cv.json")
  a = r["ops"]["opA"]
  import statistics as st
  meds = [1.00, 1.02, 0.98, 1.01, 0.99]
  assert abs(a["cv_pct_between_runs"] - 100 * st.stdev(meds) / st.fmean(meds)) < 1e-9 and a["median_ms"] == 1.0
  assert "error" in r["ops"]["opB"] and r["summary"]["ops_ok"] == 1 and r["summary"]["gate_3pct_pass"]
  assert json.loads((tmp_path / "cv.json").read_text())["n_runs"] == 5

def test_metal_e2e_doc_significance(metal):
  rows = [{"workload": "w", "dtype": "fp16", "patch": "p1-tc-multi-reduce", "valid": True, "speedup_x": 1.5, "step_ms_base": 3.0, "step_ms_patch": 2.0,
           "significance": "faster", "patch_bitexact_vs_base": False, "allclose": True, "jit_bitexact": True},
          {"workload": "w", "dtype": "fp32", "patch": "p1-tc-multi-reduce", "valid": False, "speedup_x": 1.0, "step_ms_base": 1.0, "step_ms_patch": 1.0,
           "significance": "within_noise", "patch_bitexact_vs_base": True, "allclose": False, "jit_bitexact": True}]
  d = metal._e2e_doc(rows, {}, ["p1-tc-multi-reduce"], ["fp16", "fp32"], ["w"], 15, 3, [0, 1, 2])
  pp = d["per_patch"]["p1-tc-multi-reduce"]
  assert pp["valid"] == 1 and pp["faster"] == ["w:fp16"] and pp["allclose_fail"] == 1 and abs(pp["geomean_speedup_valid"] - 1.5) < 1e-12

def test_metal_top_level_is_stdlib_only():
  heads = [l for l in METAL.read_text().splitlines() if re.match(r"^(import|from) ", l)]
  assert not any(x in l for l in heads for x in ("tinygrad", "numpy", "torch"))
