"""CPU-only tests for Worker H4-PRs (tiny-rsi v2.1): the 4 atomic capability-guarded Tier-2 branches + exported patches, the ext_tc
hardware-capability predicate across real renderer classes, real_model_e2e_bench.py (list / plan / schema / DEV=NULL dry-run / DEV=CPU
smoke) and colab_v21_tier2_worker.py (plan-only, redaction, bundle). Never touches a GPU (CUDA_VISIBLE_DEVICES="")."""
import hashlib, importlib.util, json, os, re, shutil, subprocess, sys, tarfile
from pathlib import Path
import pytest

os.environ["CUDA_VISIBLE_DEVICES"] = ""
JL = Path(__file__).resolve().parents[1]; REPO = JL.parent; TG = REPO / "tinygrad-target"; TG_PY = TG / ".venv" / "bin" / "python"
PIN = "d9597fdd7bdf485cd24957164503076a3d83be30"; FILE = "tinygrad/codegen/opt/heuristic.py"
PATCH_DIR = JL / "runs" / "v21" / "tier2_patches"; WT = JL / "runs" / "v21" / "worktrees"
BENCH = JL / "eval" / "real_model_e2e_bench.py"; COLAB = JL / "scripts" / "colab_v21_tier2_worker.py"; PROBE = PATCH_DIR / "ext_tc_probe.py"
PRS = ("pr1-coalesced-group-reduce", "pr2-tc-multi-reduce", "pr3-tc-padded-fallback", "v21-r3-cap-guarded")
TC_PRS = PRS[1:]
PREDICATE = "any(prod(tc.dims) >= 1024 for tc in k.ren.tensor_cores)"
EXPECT_TRUE = ("CUDARenderer(sm_75)", "CUDARenderer(sm_80)", "CUDARenderer(sm_89)", "CUDARenderer(sm_90)", "CUDARenderer(sm_120)", "AMDRenderer=HIPRenderer(gfx1100)")
EXPECT_FALSE = ("MetalRenderer(Apple7)", "MetalRenderer(Apple9)")
has_tg = pytest.mark.skipif(not (TG / ".git").exists(), reason="tinygrad-target missing")
has_tgpy = pytest.mark.skipif(not TG_PY.exists(), reason="tinygrad-target/.venv missing")
has_nix = pytest.mark.skipif(shutil.which("nix") is None, reason="nix missing (DEV=NULL/CPU helpers need the flake's clang)")
has_v21_patches = pytest.mark.skipif(not (PATCH_DIR / "patches_manifest.json").is_file(), reason="src/runs/v21/tier2_patches not present")

def _load(path, name):
  spec = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m
def git(*a): return subprocess.run(["git", "-C", str(TG), *a], capture_output=True, text=True, check=True).stdout
def _env(**kw):
  e = {k: v for k, v in os.environ.items() if k not in ("HF_TOKEN", "PYTHONPATH", "TINY_RSI_HF_BUCKET")}; e.update(CUDA_VISIBLE_DEVICES="", **kw); return e
@pytest.fixture(scope="module")
def bench(): return _load(BENCH, "real_model_e2e_bench")
@pytest.fixture(scope="module")
def colab(): return _load(COLAB, "colab_v21_tier2_worker")
@pytest.fixture(scope="module")
def manifest():
  if not (PATCH_DIR / "patches_manifest.json").is_file(): pytest.skip("src/runs/v21/tier2_patches not present")
  return json.loads((PATCH_DIR / "patches_manifest.json").read_text())

# ------------------------------------------------------------------------------------------------ branches
@has_tg
def test_master_untouched():
  assert git("rev-parse", "master").strip() == PIN
  assert git("status", "--porcelain").strip() == ""

@has_tg
@pytest.mark.parametrize("p", PRS)
def test_branch_atomic_heuristic_only(p):
  br = f"rsi/{p}"
  assert git("merge-base", PIN, br).strip() == PIN
  assert int(git("rev-list", "--count", f"{PIN}..{br}")) == 1
  assert git("diff", "--name-only", PIN, br).split() == [FILE]
  added = [l[1:] for l in git("diff", PIN, br).splitlines() if l.startswith("+") and not l.startswith("+++")]
  assert added and not any("getenv" in l for l in added)
  assert not any(re.search(r"\b(torch|numpy|jax|tensorflow|lejepa)\b", l) for l in added)
  assert not any("METAL" in l for l in added)

@has_tg
@pytest.mark.parametrize("p", TC_PRS)
def test_tc_branches_use_capability_predicate(p):
  src = git("show", f"rsi/{p}:{FILE}")
  assert '"METAL"' not in src and "'METAL'" not in src
  assert re.findall(r"^\s*ext_tc = (.+)$", src, re.M) == [PREDICATE]

@has_tg
def test_pr1_has_no_tc_change():
  d = git("diff", PIN, "rsi/pr1-coalesced-group-reduce")
  assert "OptOps.TC" not in "".join(l for l in d.splitlines() if l[:1] in "+-") and "ext_tc" not in d

@has_tg
def test_combined_equals_metal_safe_except_predicate_and_comments():
  d = [l for l in git("diff", "rsi/v2-r3-metal-safe", "rsi/v21-r3-cap-guarded").splitlines() if l[:1] in "+-" and l[:3] not in ("+++", "---")]
  for l in d:
    body = l[1:].strip()
    assert body.startswith("#") or body.startswith("0: applies") or body.startswith("ext_tc =") or l in (GUARD_OLD, GUARD_NEW, GUARD_LINE), l
  assert f"+  ext_tc = {PREDICATE}" in d and '-  ext_tc = k.ren.target.device != "METAL"' in d
  assert GUARD_LINE in d   # the PR1 outer-product (2D GEMM) guard is the only code delta besides the predicate

# ------------------------------------------------------------------------------------------------ PR1 outer-product (2D GEMM) guard
GUARD_LINE = "+                                any(all(r in i.ranges for j in idxs for r in j.ranges) for i in idxs)): continue"
GUARD_OLD = "-                                all(any(u is k.rngs[axis] for u in idx.split_uop(Ops.ADD)) for idx in idxs)): continue"
GUARD_NEW = "+                                all(any(u is k.rngs[axis] for u in idx.split_uop(Ops.ADD)) for idx in idxs) and"
GUARD_PROBE = r"""
import json, sys, types
for mod, names in (("tinygrad.runtime.support.compiler_cuda", ("NVRTCCompiler", "NVCCCompiler")),):
  m = __import__(mod, fromlist=["x"])
  for n in names: setattr(m, n, type("Stub", (), {"__init__": lambda self, *a, **kw: None}))
import tinygrad
from tinygrad import Tensor, dtypes
from tinygrad.helpers import Target
from tinygrad.uop.ops import Ops
from tinygrad.renderer.cstyle import CUDARenderer
from tinygrad.codegen.opt.postrange import apply_opts
E = lambda *s: Tensor.empty(*s, dtype=dtypes.float32)
cases = {"gemm_64x512x512_fp32": lambda: E(64, 512) @ E(512, 512).T,                # llama_prefill nn.Linear
         "gemm_64x1536x512_fp32": lambda: E(64, 1536) @ E(512, 1536).T,             # llama_prefill w2
         "sum_4096x512": lambda: E(4096, 512).sum(1),                                # out 4096, red 512
         "expsum_16384x256": lambda: E(16384, 256).exp().sum(1),                    # softmax-denominator style
         "sumsq_16384x256": lambda: (x:=E(16384, 256)).mul(x).sum(1),               # x*x: MUL of two INDEX loads -> master's MATVEC path
         "bcast_mul_sum_8192x1024": lambda: (E(8192, 1024) * E(1, 1024)).sum(1),    # broadcast weight (GEMV-like)
         "sum_32768x1024": lambda: E(32768, 1024).sum(1)}                            # out 32768, red 1024
res = {"tinygrad_file": tinygrad.__file__, "opts": {}}
for arch in ("sm_120", "sm_75"):
  ren = CUDARenderer(Target("CUDA", "", arch))
  for name, f in cases.items():
    asts = [c.src[0] for c in f().contiguous().schedule_linear().src if c.op is Ops.CALL and c.src and c.src[0].op is Ops.SINK]
    assert len(asts) == 1, (name, len(asts))
    res["opts"][f"{arch}:{name}"] = [str(o) for o in apply_opts(asts[0], ren).arg.applied_opts]
print(json.dumps(res))
"""

def _guard_probe(tree):
  r = subprocess.run([str(TG_PY), "-c", GUARD_PROBE], capture_output=True, text=True, timeout=600, env={"PATH": "/usr/bin:/bin", "HOME": str(Path.home()),
                     "PYTHONPATH": str(tree), "DEV": "NULL", "CUDA_VISIBLE_DEVICES": "", "PYTHONDONTWRITEBYTECODE": "1"})
  assert r.returncode == 0, r.stderr[-2000:]
  d = json.loads(r.stdout.strip().splitlines()[-1]); assert Path(d["tinygrad_file"]).resolve().is_relative_to(Path(tree).resolve()); return d["opts"]

@pytest.fixture(scope="module")
def guard_opts():
  return {"master": _guard_probe(TG), **{p: _guard_probe(WT / p) for p in ("pr1-coalesced-group-reduce", "v21-r3-cap-guarded") if (WT / p).exists()}}

is_group = lambda o: "AxisType.LOCAL, True)" in o

@has_tg
@has_tgpy
@pytest.mark.parametrize("p", ("pr1-coalesced-group-reduce", "v21-r3-cap-guarded"))
def test_pr1_does_not_hijack_2d_fp32_gemm(guard_opts, p):
  if p not in guard_opts: pytest.skip("worktree missing")
  for arch in ("sm_120", "sm_75"):
    for g in ("gemm_64x512x512_fp32", "gemm_64x1536x512_fp32"):
      opts = guard_opts[p][f"{arch}:{g}"]
      assert opts == guard_opts["master"][f"{arch}:{g}"], (arch, g, opts)     # master's 2D UPCAST + LOCAL register tiling, kernel-for-kernel
      assert not any(is_group(o) for o in opts) and sum("UPCAST" in o for o in opts) >= 2 and any("LOCAL" in o for o in opts), opts

@has_tg
@has_tgpy
@pytest.mark.parametrize("p", ("pr1-coalesced-group-reduce", "v21-r3-cap-guarded"))
def test_pr1_still_groups_medium_coalesced_reductions(guard_opts, p):
  if p not in guard_opts: pytest.skip("worktree missing")
  exp = {"sum_4096x512": 16, "expsum_16384x256": 16, "bcast_mul_sum_8192x1024": 64, "sum_32768x1024": 64}   # 64 threads iff axis >= 1024
  for arch in ("sm_120", "sm_75"):
    for r, amt in exp.items():
      opts = guard_opts[p][f"{arch}:{r}"]
      assert opts == [f"Opt(op=OptOps.SPLIT, axis=1, arg=({amt}, AxisType.LOCAL, True))"], (arch, r, opts)
      assert not any(is_group(o) for o in guard_opts["master"][f"{arch}:{r}"])   # master never groups outputs > 2048
    assert guard_opts[p][f"{arch}:sumsq_16384x256"] == guard_opts["master"][f"{arch}:sumsq_16384x256"]   # MATVEC runs first, untouched

# ------------------------------------------------------------------------------------------------ dtype_support probe (finite in fp16)
def test_dtype_support_probe_expression_is_finite_in_fp16():
  import numpy as np
  with np.errstate(over="ignore"): assert np.isinf(np.float16(2.0) ** np.float16(32))                          # the old Tensor.ones(32,32) probe: (a@a)=32 -> 2**32 = inf in fp16
  a = np.full((32, 32), 0.05, np.float16); v = np.exp2((a @ a).astype(np.float16)).astype(np.float16).sum(dtype=np.float16)
  assert np.isfinite(v) and 1000 < float(v) < 1200
  src = BENCH.read_text(); assert "Tensor.full((32, 32), 0.05, dtype=d)" in src and "math.isfinite" in src and "Tensor.ones(32, 32" not in src
  assert "Tensor.full((64,64),0.05,dtype=d)" in COLAB.read_text() and "Tensor.ones(64,64" not in COLAB.read_text()

@has_tgpy
@has_nix
@pytest.mark.parametrize("dev", ["NULL", "CPU"])
def test_dtype_support_fp16_ok_on_cpu_and_null(dev):
  code = ("import json,sys; sys.path.insert(0, %r); import real_model_e2e_bench as RB; "
          "print(json.dumps({d: RB.dtype_support(d) for d in ('fp16', 'fp32')}))") % str(BENCH.parent)
  r = subprocess.run(["nix", "develop", str(REPO), "--command", "env", f"PYTHONPATH={TG}", f"DEV={dev}", "CUDA_VISIBLE_DEVICES=", "PYTHONDONTWRITEBYTECODE=1",
                      str(TG_PY), "-c", code], capture_output=True, text=True, timeout=600, cwd=str(REPO), env=_env())
  assert r.returncode == 0, r.stderr[-2000:]
  d = json.loads(r.stdout.strip().splitlines()[-1])
  assert d["fp16"] == [True, "ok"] and d["fp32"] == [True, "ok"], d

def test_bench_train_step_realizes_grads_before_optimizer():
  src = BENCH.read_text()
  assert "Tensor.realize(loss, *[p.grad for p in opt.params if p.grad is not None])" in src and "opt.step()" in src
  assert "loss.realize(*opt.schedule_step())" not in src      # single fused backward+update batch deadlocks bf16 ResNet-18 on CUDA (d9597fdd7)


# ------------------------------------------------------------------------------------------------ exported patches
def test_patch_manifest_sha256(manifest):
  assert manifest["base_sha"] == PIN and set(manifest["patches"]) == set(PRS)
  for p, rec in manifest["patches"].items():
    for f, key in ((rec["patch_file"], "patch_sha256"), (rec["diff_file"], "diff_sha256")):
      assert hashlib.sha256((PATCH_DIR / f).read_bytes()).hexdigest() == rec[key], f
    assert rec["files"] == [FILE] and rec["apply_check"]["ok"]
    txt = (PATCH_DIR / rec["patch_file"]).read_text()
    assert txt.startswith("From ") and "Subject: [PATCH]" in txt

@has_tg
@pytest.mark.parametrize("p", PRS)
def test_patch_applies_and_matches_branch(colab, manifest, p):
  r = colab.check_patch_applies(TG, PATCH_DIR / f"{p}.patch", PIN); assert r["ok"], r["stderr"]
  assert git("diff", PIN, f"rsi/{p}") == (PATCH_DIR / f"{p}.diff").read_text()
  assert manifest["patches"][p]["head_sha"] == git("rev-parse", f"rsi/{p}").strip()

# ------------------------------------------------------------------------------------------------ ext_tc across real renderers
@has_tgpy
@pytest.mark.parametrize("p", TC_PRS)
def test_ext_tc_predicate_per_renderer(p, tmp_path):
  tree = WT / p
  if not tree.exists(): pytest.skip("worktree missing")
  out = tmp_path / "probe.json"
  subprocess.run([str(TG_PY), str(PROBE), "--tree", str(tree), "--out", str(out)], check=True, capture_output=True,
                 env={"PATH": "/usr/bin:/bin", "HOME": str(Path.home()), "PYTHONPATH": str(tree), "DEV": "NULL", "CUDA_VISIBLE_DEVICES": "", "PYTHONDONTWRITEBYTECODE": "1"})
  d = json.loads(out.read_text())
  assert d["predicate_src"] == PREDICATE and d["dev"] == "NULL" and d["cuda_visible_devices"] == ""
  assert Path(d["tinygrad_file"]).resolve().is_relative_to(tree.resolve())
  for r in EXPECT_TRUE: assert d["renderers"][r]["ext_tc"] is True, r
  for r in EXPECT_FALSE: assert d["renderers"][r]["ext_tc"] is False, r
  assert d["renderers"]["MetalRenderer(Apple7)"]["max_tile_fmas"] == 512 and d["renderers"]["CUDARenderer(sm_75)"]["max_tile_fmas"] == 1024
  assert all(v["ext_tc"] == v["expected_ext_tc"] for v in d["renderers"].values())

# ------------------------------------------------------------------------------------------------ real_model_e2e_bench
def _run(args, **kw): return subprocess.run([sys.executable, *map(str, args)], capture_output=True, text=True, env=_env(), cwd=str(REPO), **kw)

def test_bench_list_and_plan():
  r = _run([BENCH, "--list"]); assert r.returncode == 0, r.stderr
  d = json.loads(r.stdout)
  assert set(d["workloads"]) == {"llama_decode", "llama_prefill", "resnet18_train", "mnist_convnet_train"} and d["dtypes"] == ["fp16", "bf16", "fp32"]
  assert d["workloads"]["llama_decode"]["cfg"]["n_layers"] == 6
  r = _run([BENCH, "--plan-only", "--patch-repo", WT / "v21-r3-cap-guarded", "--dtypes", "fp16", "bf16", "fp32"]); assert r.returncode == 0, r.stderr
  p = json.loads(r.stdout); h = p["hygiene"]
  assert (h["repeats"], h["warmup"], h["l2_scrub_bytes"], h["allow_test_size"]) == (15, 3, 96 * 1024 * 1024, False)
  assert len(p["items"]) == 12 and "nix develop" in p["helper_cmd_example"] and "PYTHONPATH=" in p["helper_cmd_example"]

def test_bench_refuses_gpu_without_device_and_bad_args():
  r = _run([BENCH, "--patch-repo", WT / "v21-r3-cap-guarded"]); assert r.returncode != 0 and "CUDA_VISIBLE_DEVICES" in r.stderr
  r = _run([BENCH, "--plan-only", "--dtypes", "fp8"]); assert r.returncode != 0

def test_bench_row_and_schema(bench):
  ok = {"cold_s": 2.0, "step_ms_median": 10.0, "step_ms_iqr": 0.1, "jit_replay_bitexact_vs_eager": True, "drift_rejected": False}
  row = bench.bench_row("llama_decode", "bf16", ok, dict(ok, step_ms_median=8.0), {"allclose": True, "dtype_match": True, "max_output_err": 0.0})
  assert row["valid"] and abs(row["speedup_x"] - 1.25) < 1e-12 and row["status"] == "measured"
  bad = bench.bench_row("llama_decode", "bf16", ok, dict(ok, jit_replay_bitexact_vs_eager=False), {"allclose": True, "dtype_match": True})
  assert not bad["valid"]
  sk = bench.bench_row("resnet18_train", "bf16", {"skipped": "dtype bf16 unsupported"}, {"skipped": "dtype bf16 unsupported"}, {})
  assert sk["status"] == "skipped" and not sk["valid"]
  rep = {"mode": "real_model_e2e_bench", "base_repo": "a", "patch_repo": "b", "hygiene": {"l2_scrub_bytes": 96 * 1024 * 1024, "allow_test_size": False}, "rows": [row, bad, sk]}
  assert bench.validate_report(rep) == []
  assert bench.validate_report(dict(rep, hygiene={"l2_scrub_bytes": 1, "allow_test_size": True}))
  assert bench.validate_report(dict(rep, rows=[dict(row, jit_bitexact=False)]))   # valid row with failed gate

def test_bench_compare_outputs_dtype_mismatch(bench, tmp_path):
  import numpy as np
  a = tmp_path / "a.bin"; b = tmp_path / "b.bin"; np.ones(4, np.float32).tofile(a); np.ones(4, np.float16).tofile(b)
  r = bench.EB.compare_outputs({"0": [{"path": str(a), "dtype": "f32", "shape": [4]}]}, {"0": [{"path": str(b), "dtype": "f16", "shape": [4]}]})
  assert r["dtype_match"] is False and r["allclose"] is False

@has_tgpy
@has_nix
def test_bench_dry_run_null(tmp_path):
  out = tmp_path / "dry.json"
  r = _run([BENCH, "--dry-run", "--tiny", "--workloads", "llama_decode", "mnist_convnet_train", "--dtypes", "fp32", "bf16", "--out-json", out], timeout=1200)
  assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
  d = json.loads(out.read_text()); items = d["trees"]["base"]["items"]
  assert d["ok"] and set(items) == {"llama_decode:fp32", "llama_decode:bf16", "mnist_convnet_train:fp32", "mnist_convnet_train:bf16"}
  assert items["llama_decode:bf16"]["out_dtypes"] == ["bf16", "bf16"] and items["mnist_convnet_train:bf16"]["out_dtypes"] == ["f32", "bf16"]
  assert all(v["jit_captured"] and v["n_kernels"] > 0 for v in items.values())
  assert "CUDA_VISIBLE_DEVICES=" in d["commands"][0]["cmd"] and "DEV=NULL" in d["commands"][0]["cmd"]

@has_tgpy
@has_nix
def test_bench_cpu_smoke_jit_bitexact(tmp_path):
  out = tmp_path / "smoke.json"
  r = _run([BENCH, "--cpu-smoke", "--workloads", "llama_decode", "mnist_convnet_train", "--dtypes", "fp32", "--out-json", out], timeout=1200)
  assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
  items = json.loads(out.read_text())["trees"]["base"]["items"]
  for v in items.values(): assert v["ok"] and v["jit_bitexact"] and v["finite"], v
  assert items["mnist_convnet_train:fp32"]["losses"][-1] < items["mnist_convnet_train:fp32"]["losses"][0]   # AdamW actually trains

# ------------------------------------------------------------------------------------------------ colab_v21_tier2_worker
def test_colab_plan_only_and_redaction():
  tok = "hf_" + "v21SECRETtoken" + "987654321"  # concatenated synthetic dummy
  r = subprocess.run([sys.executable, str(COLAB), "--plan-only", "--gpu-tag", "t4", "--hf-token", tok], capture_output=True, text=True, env=_env(HF_TOKEN=tok))
  assert r.returncode == 0, r.stderr
  assert tok not in r.stdout + r.stderr
  p = json.loads(r.stdout)
  assert p["token_present"] and "***" in p["argv"] and p["patches"] == list(PRS) and p["dtypes"] == ["fp16", "bf16", "fp32"]
  assert p["upload_to"] == "hf://buckets/your-org/tiny-rsi-traces/v21/tier2_e2e/t4/" and p["expected_sm_count"] == 40 and p["expected_compute_cap"] == "7.5"
  assert {u["tree"] for u in p["upstream_tests"]} == {"v21-r3-cap-guarded", "master"}
  suites = " ".join(u["path"] for u in p["upstream_tests"])
  for s in ("test_linearizer", "test_process_replay", "test_search", "test_tensor_cores", "test_ops"): assert s in suites
  assert len(p["e2e"]) == 4 * 2 * 3 and {e["bench"] for e in p["e2e"]} == {"block", "real"}
  assert p["ext_tc_predicate"] == PREDICATE
  r = subprocess.run([sys.executable, str(COLAB), "--plan-only", "--gpu-tag", "h100"], capture_output=True, text=True, env=_env())
  h = json.loads(r.stdout); assert h["expected_sm_count"] == 132 and h["expected_compute_cap"] == "9.0" and not h["token_present"]

def test_colab_helpers(colab, tmp_path):
  colab.SECRETS.append("hf_tokXYZ123456")
  assert colab.redact({"a": "x hf_tokXYZ123456 y", "b": ["hf_tokXYZ123456"]}) == {"a": "x *** y", "b": ["***"]}
  assert colab.tag_from_name("Tesla T4") == "t4" and colab.tag_from_name("NVIDIA H100 80GB HBM3") == "h100"
  # dtype probe never raises: a python without tinygrad -> every dtype ok=False
  res = colab.probe_dtypes(sys.executable, _env(), "CUDA", ["fp16", "bf16"])
  assert set(res) == {"fp16", "bf16"} and not any(v["ok"] for v in res.values())

@has_v21_patches
def test_colab_bundle(colab, tmp_path):
  pd = tmp_path / "patches"; pd.mkdir()
  for f in list(PATCH_DIR.glob("*.patch")) + [PATCH_DIR / "patches_manifest.json"]: shutil.copy(f, pd / f.name)
  tgz = colab.make_bundle(JL, pd)
  names = tarfile.open(tgz).getnames()
  for f in ("src/eval/real_model_e2e_bench.py", "src/eval/e2e_bench.py", "src/scripts/colab_v21_tier2_worker.py", "src/scripts/gpu_guard.py",
            "src/runs/v21/tier2_patches/patches_manifest.json"): assert f in names
  for p in PRS: assert f"src/runs/v21/tier2_patches/{p}.patch" in names
  assert Path(str(tgz) + ".sha256").read_text().split()[0] == hashlib.sha256(tgz.read_bytes()).hexdigest()
