#!/usr/bin/env python3
"""V2.1 Tier-2 cross-GPU verification worker (Worker H4-PRs): whole-block + real-model @TinyJit E2E and upstream tinygrad CUDA test suites
for the 4 capability-guarded heuristic patches (pr1-coalesced-group-reduce, pr2-tc-multi-reduce, pr3-tc-padded-fallback,
v21-r3-cap-guarded; ext_tc = any(prod(tc.dims) >= 1024 for tc in k.ren.tensor_cores)) on Colab T4 (sm_75, 40 SMs) and H100 (sm_90, 132 SMs).

Self-contained (stdlib only at top level): `colab run` uploads ONLY this file; code + patches come from the private bucket as
`v21/tier2_e2e/tier2_v21_bundle.tar.gz` (+ .sha256), built locally by `--make-bundle [--push]`:

  src/.venv/bin/python src/scripts/colab_v21_tier2_worker.py --make-bundle --push          # local, once
  colab run --gpu T4   -s v21-tier2-t4   --timeout 1800 --env HF_TOKEN=<tok> src/scripts/colab_v21_tier2_worker.py --gpu-tag t4
  colab run --gpu H100 -s v21-tier2-h100 --timeout 1800 --env HF_TOKEN=<tok> src/scripts/colab_v21_tier2_worker.py --gpu-tag h100
  src/.venv/bin/python src/scripts/colab_v21_tier2_worker.py --plan-only --gpu-tag t4      # no installs/GPU/network

dtypes: fp16 AND bf16 AND fp32 are attempted on every GPU. Before any timing each dtype is probed in the tinygrad venv
(renderer.supported_dtypes() + a functional matmul/exp2/reduce); unsupported/failed dtypes (e.g. bf16 on T4 sm_75, which has no bf16
tensor cores -- tinygrad's sm_75 TC table is f16 m16n8k8 only) are recorded as `skipped` with the reason. Every (patch, dtype, bench)
runs as its own subprocess, so one dtype failing can never abort the others.

Token: env HF_TOKEN (preferred), else --hf-token-b64 / --hf-token; exported only to child processes, redacted from every streamed log line
and every JSON written (redact()), never written to disk.

VM layout (mirrors the repo so e2e_bench.py / real_model_e2e_bench.py resolve REPO=/tmp/tiny-rsi unchanged):
  /tmp/tiny-rsi/src/{eval,envs,scripts}   <- bundle
  /tmp/tiny-rsi/tinygrad-target                <- tinygrad @ d9597fdd7 (pinned, verified) + .venv (pip install -e ., ZERO ML deps)
  /tmp/tiny-rsi/worktrees/<patch>              <- git worktree --detach <pin> + git apply --index <patch> (sha256-verified)
  /tmp/tiny-rsi/tg-test-venv                   <- SEPARATE venv (numpy, pytest, xdist, hypothesis, CPU torch) for upstream tests + controllers
  /tmp/tiny-rsi/out/                           <- uploaded after every run to $BUCKET/v21/tier2_e2e/<gpu_tag>/
Hygiene: helpers hold scripts/gpu_guard.GpuGuard (96 MiB L2 scrub, Device.synchronize around every step, median+IQR, 15 repeats / 3
  warmup, loaded clock drift > 3 % retried then REJECTED, temp > 80 C). Colab cannot enable persistence mode and reports host PIDs, so
  GPU_GUARD_ALLOW_NO_PERSIST=1 / GPU_GUARD_ALLOW_NAMES=python,python3,python3.12 are set and recorded in colab_summary_<tag>.json.
Upstream tests (test_linearizer, test_process_replay, test_search, test_tensor_cores, test_ops) run AFTER all timing, on
v21-r3-cap-guarded AND pinned master (new failures vs master are errors).
"""
import argparse, base64, hashlib, io, json, os, re, shutil, signal, subprocess, sys, tarfile, threading, time
import xml.etree.ElementTree as ET
from pathlib import Path

TG_REPO = "https://github.com/tinygrad/tinygrad.git"
TG_SHA = "d9597fdd7bdf485cd24957164503076a3d83be30"
PATCHES = ("pr1-coalesced-group-reduce", "pr2-tc-multi-reduce", "pr3-tc-padded-fallback", "v21-r3-cap-guarded")
TEST_TREE = "v21-r3-cap-guarded"
BRANCH = {p: f"rsi/{p}" for p in PATCHES}
SM_COUNT = {"t4": 40, "h100": 132, "a100": 108, "g4": 188, "l4": 58}
COMPUTE_CAP = {"t4": "7.5", "h100": "9.0", "a100": "8.0", "l4": "8.9", "g4": "12.0"}
GPU_NAMES = {"T4": "t4", "H100": "h100", "A100": "a100", "RTX PRO 6000": "g4", "6000": "g4", "L4": "l4", "H100": "h100"}
E2E_WORKLOADS = ("llama_block_fwd", "llama_block_fwd_bwd", "whisper_block_fwd", "resnet_block_fwd", "moe_block_fwd")
E2E_DTYPES = ("fp16", "bf16", "fp32")
REAL_WORKLOADS = ("llama_decode", "llama_prefill", "resnet18_train", "mnist_convnet_train")
# (suite id, test path, DEV). test/null is upstream's NULL-device suite (CI: SPEC=2 DEV=NULL); it is ALSO run with DEV=CUDA as asked.
UPSTREAM_TESTS = [("null_linearizer", "test/null/test_linearizer.py", "NULL"), ("null_process_replay", "test/null/test_process_replay.py", "NULL"),
                  ("null_linearizer_cuda", "test/null/test_linearizer.py", "CUDA"), ("null_process_replay_cuda", "test/null/test_process_replay.py", "CUDA"),
                  ("runtime_linearizer", "test/runtime/test_linearizer.py", "CUDA"), ("runtime_linearizer_dumb", "test/runtime/test_linearizer_dumb.py", "CUDA"),
                  ("runtime_search", "test/runtime/test_search.py", "CUDA"), ("runtime_tensor_cores", "test/runtime/test_tensor_cores.py", "CUDA"),
                  ("runtime_ops", "test/runtime/test_ops.py", "CUDA")]
TEST_DEPS = ["numpy", "pytest", "pytest-xdist", "hypothesis>=6.148.9"]
TORCH_PIN = "torch==2.9.1"   # tinygrad[testing_minimal] pin; test_ops.py compares against torch (CPU wheel is enough)
BUNDLE_FILES = ["eval/e2e_bench.py", "envs/__init__.py", "envs/tinygrad_rsi/__init__.py", "envs/tinygrad_rsi/workloads.py",
                "envs/tinygrad_rsi/tg_worker.py", "envs/tinygrad_rsi/canonicalize.py", "scripts/__init__.py", "scripts/gpu_guard.py",
                "eval/real_model_e2e_bench.py", "scripts/colab_v21_tier2_worker.py"]
HERE = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
JEPA_LAB = HERE.parent
PATCH_DIR = JEPA_LAB / "runs" / "v21" / "tier2_patches"
BUNDLE = "tier2_v21_bundle.tar.gz"
REMOTE = "v21/tier2_e2e"

T0 = time.time()
STATE = {"phase": "init", "progress": ""}
SECRETS: list = []

def log(*a):
  msg = " ".join(str(x) for x in a)
  for s in SECRETS: msg = msg.replace(s, "***")
  print(f"[v21t2 {time.time() - T0:7.0f}s] {msg}", flush=True)

def redact(obj):
  s = json.dumps(obj, default=str)
  for t in SECRETS: s = s.replace(t, "***")
  return json.loads(s)

def sha256_file(p) -> str: return hashlib.sha256(Path(p).read_bytes()).hexdigest()

class StepError(RuntimeError): pass

def sh(cmd, *, env=None, cwd=None, timeout=None, check=True, logfile=None, quiet=False, capture=False):
  """Run cmd (list) in its own process group, stream (redacted) output, kill the whole group on timeout."""
  log("$ " + " ".join(str(c) for c in cmd)[:600])
  p = subprocess.Popen([str(c) for c in cmd], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace",
                       env=env, cwd=cwd, start_new_session=True)
  out, lf = [], open(logfile, "a") if logfile else None
  def pump():
    for line in p.stdout:
      for s in SECRETS: line = line.replace(s, "***")
      if lf: lf.write(line); lf.flush()
      if capture: out.append(line)
      if not quiet: print("    " + line.rstrip()[:400], flush=True)
  th = threading.Thread(target=pump, daemon=True); th.start()
  try: rc = p.wait(timeout=timeout)
  except subprocess.TimeoutExpired:
    log(f"timeout after {timeout:.0f}s -> killing process group {p.pid}")
    for sig in (signal.SIGTERM, signal.SIGKILL):
      try: os.killpg(p.pid, sig)
      except ProcessLookupError: break
      try: p.wait(timeout=30); break
      except subprocess.TimeoutExpired: pass
    rc = -9
  th.join(timeout=10)
  if lf: lf.close()
  if check and rc != 0: raise StepError(f"command failed rc={rc}: {' '.join(str(c) for c in cmd)[:300]}")
  return (rc, "".join(out)) if capture else rc

def heartbeat(stop: threading.Event, every: float):
  while not stop.wait(every): log(f"heartbeat phase={STATE['phase']} {STATE['progress']}")

# ----------------------------------------------------------------------------------------------------------- local: patches + bundle
def export_patches(tg_repo: Path, out_dir: Path, base: str = TG_SHA) -> dict:
  """git format-patch (mail format, keeps the commit message) + plain git diff for each verified branch; manifest with SHA-256s."""
  out_dir.mkdir(parents=True, exist_ok=True)
  g = lambda *a: subprocess.run(["git", "-C", str(tg_repo), *a], capture_output=True, text=True, check=True).stdout
  man = {"base_sha": base, "tinygrad_repo": str(tg_repo), "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "patches": {}}
  for p in PATCHES:
    br = BRANCH[p]; head = g("rev-parse", br).strip()
    fp, df = out_dir / f"{p}.patch", out_dir / f"{p}.diff"
    fp.write_text(g("format-patch", "--stdout", "--no-signature", f"{base}..{br}")); df.write_text(g("diff", base, br))
    man["patches"][p] = {"branch": br, "head_sha": head, "commits": g("log", "--format=%H %s", f"{base}..{br}").strip().splitlines(),
                         "files": g("diff", "--name-only", base, br).split(), "diffstat": g("diff", "--shortstat", base, br).strip(),
                         "patch_file": fp.name, "patch_sha256": sha256_file(fp), "patch_bytes": fp.stat().st_size,
                         "diff_file": df.name, "diff_sha256": sha256_file(df), "apply_with": "git apply --index (or git am) on " + base[:9]}
    man["patches"][p]["apply_check"] = check_patch_applies(tg_repo, fp, base)
  (out_dir / "patches_manifest.json").write_text(json.dumps(man, indent=1))
  return man

def check_patch_applies(tg_repo: Path, patch: Path, base: str = TG_SHA) -> dict:
  """`git apply --check` against the pinned base, in a throwaway dir populated via `git show base:<file>` (never touches tg_repo)."""
  import tempfile
  files = sorted(set(re.findall(r"^\+\+\+ b/(\S+)", Path(patch).read_text(), re.M)))
  with tempfile.TemporaryDirectory(prefix="v21_apply_") as td:
    for f in files:
      (Path(td) / f).parent.mkdir(parents=True, exist_ok=True)
      (Path(td) / f).write_bytes(subprocess.run(["git", "-C", str(tg_repo), "show", f"{base}:{f}"], capture_output=True, check=True).stdout)
    r = subprocess.run(["git", "apply", "--check", "-v", str(Path(patch).resolve())], cwd=td, capture_output=True, text=True)
  return {"ok": r.returncode == 0, "files": files, "stderr": r.stderr[-600:]}

def make_bundle(src_dir: Path, patch_dir: Path) -> Path:
  tgz = patch_dir / BUNDLE
  buf = io.BytesIO()
  with tarfile.open(fileobj=buf, mode="w:gz") as tf:
    for f in BUNDLE_FILES: tf.add(str(src_dir / f), arcname=f"src/{f}")
    for f in sorted(patch_dir.glob("*.patch")) + [patch_dir / "patches_manifest.json"]: tf.add(str(f), arcname=f"src/runs/v21/tier2_patches/{f.name}")
  tgz.write_bytes(buf.getvalue()); Path(str(tgz) + ".sha256").write_text(f"{sha256_file(tgz)}  {tgz.name}\n")
  return tgz

# ----------------------------------------------------------------------------------------------------------- hardware
def detect_gpu() -> dict:
  q = "name,uuid,memory.total,compute_cap,persistence_mode,driver_version,clocks.max.graphics,clocks.max.memory,power.limit,temperature.gpu"
  r = subprocess.run(["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader,nounits"], capture_output=True, text=True)
  if r.returncode != 0 or not r.stdout.strip(): raise StepError(f"nvidia-smi failed: {r.stderr[-300:]}")
  vals = [v.strip() for v in r.stdout.strip().splitlines()[0].split(",")]
  info = dict(zip(q.split(","), vals)); info["n_gpus"] = len(r.stdout.strip().splitlines())
  m = re.search(r"CUDA Version:\s*([\d.]+)", subprocess.run(["nvidia-smi"], capture_output=True, text=True).stdout)
  info["driver_cuda_version"] = m.group(1) if m else None
  r = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name", "--format=csv,noheader"], capture_output=True, text=True)
  info["compute_apps_at_start"] = [l.strip() for l in r.stdout.splitlines() if l.strip()]
  return info

def tag_from_name(name: str) -> str:
  n = name.upper()
  for k, t in GPU_NAMES.items():
    if k in n: return t
  return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")

# ----------------------------------------------------------------------------------------------------------- provisioning
def ensure_base_tools(env) -> dict:
  info = {}
  if not shutil.which("clang"):
    sh(["bash", "-c", "apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq clang >/dev/null"], env=env, quiet=True)
  info["clang"] = subprocess.run(["clang", "--version"], capture_output=True, text=True).stdout.splitlines()[0]
  if not shutil.which("git"): raise StepError("git missing")
  uv = shutil.which("uv")
  if not uv:
    sh([sys.executable, "-m", "pip", "install", "-q", "uv"], env=env, quiet=True)
    uv = shutil.which("uv") or str(Path(sys.executable).parent / "uv")
  info["uv"] = subprocess.run([uv, "--version"], capture_output=True, text=True).stdout.strip(); info["uv_path"] = uv
  return info

def provision_hf(root: Path, uv: str, env) -> str:
  v = root / "hf-venv"
  if not (v / "bin" / "hf").exists():
    sh([uv, "venv", "-q", "--python", sys.executable, str(v)], env=env)
    sh([uv, "pip", "install", "-q", "--python", str(v / "bin" / "python"), "huggingface_hub>=2.7"], env=env)
  return str(v / "bin" / "hf")

def fetch_bundle(hf: str, bucket: str, root: Path, env) -> dict:
  tgz = root / BUNDLE
  for suf in ("", ".sha256"): sh([hf, "buckets", "cp", f"{bucket}/{REMOTE}/{BUNDLE}{suf}", str(tgz) + suf], env=env, quiet=True)
  want, got = Path(str(tgz) + ".sha256").read_text().split()[0], sha256_file(tgz)
  if want != got: raise StepError(f"bundle sha256 mismatch {got} != {want}")
  with tarfile.open(tgz) as tf:
    try: tf.extractall(root, filter="data")
    except TypeError: tf.extractall(root)
  return {"bundle_sha256": got, "bundle_bytes": tgz.stat().st_size}

def provision_tinygrad(root: Path, uv: str, env) -> dict:
  tg = root / "tinygrad-target"
  if not (tg / ".git").exists(): sh(["git", "clone", "-q", "--filter=blob:none", TG_REPO, str(tg)], env=env)
  sh(["git", "-C", str(tg), "checkout", "-q", TG_SHA], env=env)
  head = subprocess.run(["git", "-C", str(tg), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
  if head != TG_SHA: raise StepError(f"tinygrad HEAD {head} != pinned {TG_SHA}")
  py = tg / ".venv" / "bin" / "python"
  if not py.exists(): sh([uv, "venv", "-q", "--python", "3.12", str(tg / ".venv")], env=env)
  sh([uv, "pip", "install", "-q", "--python", str(py), "-e", str(tg)], env=env)
  rc, frz = sh([uv, "pip", "freeze", "--python", str(py)], env=env, capture=True, quiet=True)
  pkgs = [l.split("==")[0].split(" @ ")[0].strip().lower() for l in frz.splitlines() if "==" in l or l.startswith("-e ") or " @ " in l]
  bad = [p for p in pkgs if p in ("torch", "numpy", "jax", "tensorflow", "lejepa", "pytest")]
  if bad: raise StepError(f"tinygrad-target venv must have zero ML deps, found {bad}")
  return {"python": str(py), "head": head, "packages": pkgs}

def provision_test_venv(root: Path, uv: str, env) -> dict:
  """Separate numpy/pytest/torch(CPU) venv for upstream tests + the e2e_bench controller. Never the tinygrad-target venv."""
  v = root / "tg-test-venv"; py = v / "bin" / "python"
  if v.resolve() == (root / "tinygrad-target" / ".venv").resolve(): raise StepError("test venv must differ from tinygrad-target/.venv")
  if not py.exists(): sh([uv, "venv", "-q", "--python", "3.12", str(v)], env=env)
  sh([uv, "pip", "install", "-q", "--python", str(py), *TEST_DEPS], env=env)
  sh([uv, "pip", "install", "-q", "--python", str(py), TORCH_PIN, "--index-url", "https://download.pytorch.org/whl/cpu"], env=env)
  rc, o = sh([str(py), "-c", "import json,sys,numpy,pytest,torch;print(json.dumps({'python':sys.version.split()[0],'numpy':numpy.__version__,"
              "'pytest':pytest.__version__,'torch':torch.__version__}))"], env=env, capture=True, quiet=True)
  if subprocess.run([str(py), "-c", "import tinygrad"], capture_output=True, env={k: v for k, v in env.items() if k != "PYTHONPATH"}).returncode == 0:
    raise StepError("tinygrad must NOT be installed in tg-test-venv (trees are selected via PYTHONPATH)")
  return {"python": str(py), "versions": json.loads(o.strip().splitlines()[-1])}

def make_worktrees(root: Path, jl: Path, env) -> dict:
  tg, wt = root / "tinygrad-target", root / "worktrees"
  man = json.loads((jl / "runs/v21/tier2_patches/patches_manifest.json").read_text()); res = {}
  if man.get("base_sha") != TG_SHA: raise StepError(f"patch manifest base {man.get('base_sha')} != {TG_SHA}")
  for p in PATCHES:
    pf = jl / "runs/v21/tier2_patches" / f"{p}.patch"; d = wt / p
    got = sha256_file(pf)
    if got != man["patches"][p]["patch_sha256"]: raise StepError(f"{p}.patch sha256 {got} != manifest")
    if d.exists(): sh(["git", "-C", str(tg), "worktree", "remove", "--force", str(d)], env=env, check=False)
    sh(["git", "-C", str(tg), "worktree", "add", "-q", "--detach", str(d), TG_SHA], env=env)
    sh(["git", "-C", str(d), "apply", "--index", str(pf)], env=env)
    diff = subprocess.run(["git", "-C", str(d), "diff", "--cached", "--stat"], capture_output=True, text=True).stdout.strip()
    res[p] = {"path": str(d), "patch_sha256": got, "applied_stat": diff}
  return res

# ----------------------------------------------------------------------------------------------------------- results
def junit_summary(xml_path: Path) -> dict:
  if not xml_path.exists(): return {"junit": None}
  r = ET.parse(xml_path).getroot(); suites = [r] if r.tag == "testsuite" else list(r.iter("testsuite"))
  tot = {k: sum(int(s.get(k, 0)) for s in suites) for k in ("tests", "failures", "errors", "skipped")}
  bad = []
  for tc in r.iter("testcase"):
    for kind in ("failure", "error"):
      e = tc.find(kind)
      if e is not None: bad.append({"id": f"{tc.get('classname')}::{tc.get('name')}", "kind": kind, "msg": (e.get("message") or "")[:300]})
  tot["passed"] = tot["tests"] - tot["failures"] - tot["errors"] - tot["skipped"]; tot["failed_ids"] = bad
  return tot

def run_upstream_suite(tpy: str, tree: Path, suite: str, path: str, dev: str, out: Path, tag: str, label: str, env, timeout: float) -> dict:
  xml = out / f"junit_{label}_{suite}_{tag}.xml"; logf = out / f"upstream_tests_{label}_{suite}_{tag}.log"
  for f in (xml, logf):
    if f.exists(): f.unlink()
  tenv = dict(env, PYTHONPATH=str(tree), DEV=dev, PYTHONDONTWRITEBYTECODE="1", CACHELEVEL="0")
  if dev == "NULL": tenv.update(SPEC="2", CUDA_VISIBLE_DEVICES="")
  xdist = [] if suite.startswith("null") or "search" in suite else ["-n", "4"]
  t = time.time()
  rc = sh([tpy, "-m", "pytest", path, "-q", "-rfE", "-p", "no:cacheprovider", *xdist, f"--junitxml={xml}"], env=tenv, cwd=str(tree),
          timeout=timeout, check=False, logfile=str(logf), quiet=True)
  s = junit_summary(xml)
  return {"suite": suite, "path": path, "dev": dev, "tree": str(tree), "returncode": rc, "timed_out": rc == -9, "wall_s": round(time.time() - t, 1), **s}

DTYPE_PROBE = ("import json,sys\nfrom tinygrad import Tensor, Device, dtypes\nd={'fp16':dtypes.half,'bf16':dtypes.bfloat16,'fp32':dtypes.float32}[sys.argv[1]]\n"
               "ren=Device[Device.DEFAULT].renderer\nok=d in ren.supported_dtypes()\n"
               "a=Tensor.full((64,64),0.05,dtype=d).contiguous()\nv=float((a@a).exp2().sum().item()) if ok else None\n"
               "print(json.dumps({'dtype':sys.argv[1],'supported':ok,'value':v,'renderer':type(ren).__name__,'arch':ren.target.arch,"
               "'tc_dtypes':sorted({str(t.dtype_in) for t in ren.tensor_cores}),'max_tc_tile':max([t.dims[0]*t.dims[1]*t.dims[2] for t in ren.tensor_cores],default=0)}))")

def probe_dtypes(gpy: str, env, dev: str, dtypes_: list) -> dict:
  """Never raises: {dtype: {"ok": bool, ...}}. A dtype is usable iff supported_dtypes() has it AND the functional probe returns a finite value."""
  res = {}
  for dt in dtypes_:
    rc, o = sh([gpy, "-c", DTYPE_PROBE, dt], env=dict(env, DEV=dev), capture=True, quiet=True, check=False, timeout=600)
    try:
      j = json.loads(o.strip().splitlines()[-1]); v = j.get("value")
      j["ok"] = bool(rc == 0 and j.get("supported") and isinstance(v, float) and v == v and abs(v) != float("inf"))
    except Exception: j = {"dtype": dt, "ok": False, "rc": rc, "raw": o[-600:]}
    res[dt] = j
  return res

def summarize_e2e(p: Path) -> dict:
  d = json.loads(p.read_text()); rows = d.get("rows", [])
  def gm(xs):
    import math
    xs = [x for x in xs if isinstance(x, (int, float)) and x > 0]
    return math.exp(sum(math.log(x) for x in xs) / len(xs)) if xs else None
  v = [r for r in rows if r.get("valid")]
  drift = []
  for k, rr in d.get("raw", {}).items():
    for side in ("base", "patch"):
      x = rr.get(side, {})
      drift.append({"item": k, "side": side, "attempts": x.get("attempts"), "drift_rejected": x.get("drift_rejected"),
                    "gfx_pct": x.get("clock_drift_gfx_pct"), "mem_pct": x.get("clock_drift_mem_pct"), "max_temp_c": x.get("max_temp_c"),
                    "gpu_clock_mhz": x.get("gpu_clock_mhz"), "history": x.get("drift_history"), "guard_postflight_warning": x.get("guard_postflight_warning")})
  return {"rows": len(rows), "valid": len(v), "drift_rejected_rows": sum(bool(r.get("drift_rejected")) for r in rows),
          "allclose_fail": sum(not r.get("allclose") for r in rows), "jit_bitexact_fail": sum(not r.get("jit_bitexact") for r in rows),
          "geomean_speedup_valid": gm([r.get("speedup_x") for r in v]),
          "total_step_speedup_valid": (sum(r["step_ms_base"] for r in v) / sum(r["step_ms_patch"] for r in v)) if v else None,
          "per_row": [{k: r.get(k) for k in ("workload", "dtype", "speedup_x", "step_ms_base", "step_ms_patch", "step_iqr_base", "step_iqr_patch",
                                             "max_output_err", "allclose", "jit_bitexact", "drift_rejected", "valid", "errors")} for r in rows],
          "retried_windows": sum(1 for x in drift if (x["attempts"] or 1) > 1), "drift": drift}

# ----------------------------------------------------------------------------------------------------------- main
def build_parser():
  ap = argparse.ArgumentParser(description="tiny-rsi V2.1 Tier-2 (capability-guarded patches) cross-GPU E2E + upstream-test Colab worker")
  ap.add_argument("--bucket", default=os.environ.get("TINY_RSI_HF_BUCKET", "hf://buckets/your-org/tiny-rsi-traces"))
  ap.add_argument("--gpu-tag", default=None, help="t4 | h100 (also a100 | l4 | g4; default: derived from nvidia-smi name)")
  ap.add_argument("--hf-token", default=None, help="discouraged (prefer `colab run --env HF_TOKEN=...`)"); ap.add_argument("--hf-token-b64", default=None)
  ap.add_argument("--patches", nargs="+", default=list(PATCHES), choices=list(PATCHES))
  ap.add_argument("--workloads", nargs="+", default=list(E2E_WORKLOADS)); ap.add_argument("--dtypes", nargs="+", default=list(E2E_DTYPES), choices=list(E2E_DTYPES))
  ap.add_argument("--real-workloads", nargs="+", default=list(REAL_WORKLOADS), choices=list(REAL_WORKLOADS))
  ap.add_argument("--skip-block", action="store_true"); ap.add_argument("--skip-real", action="store_true")
  ap.add_argument("--repeats", type=int, default=15); ap.add_argument("--warmup", type=int, default=3)
  ap.add_argument("--dev", default="CUDA", choices=["CUDA", "CUDA:PTX"])
  ap.add_argument("--skip-e2e", action="store_true"); ap.add_argument("--skip-tests", action="store_true")
  ap.add_argument("--no-master-baseline-tests", action="store_true", help="only run upstream tests on v21-r3-cap-guarded")
  ap.add_argument("--test-timeout-s", type=float, default=2400)
  ap.add_argument("--max-wall-min", type=float, default=330); ap.add_argument("--upload-reserve-min", type=float, default=8)
  ap.add_argument("--root", default="/tmp/tiny-rsi"); ap.add_argument("--heartbeat-s", type=float, default=60)
  ap.add_argument("--plan-only", action="store_true", help="print the resolved plan and exit (no installs, no GPU, no network)")
  ap.add_argument("--export-patches", action="store_true", help="LOCAL: export the 4 patches + patches_manifest.json from --tinygrad-repo")
  ap.add_argument("--tinygrad-repo", default=str(JEPA_LAB.parent / "tinygrad-target")); ap.add_argument("--patch-dir", default=str(PATCH_DIR))
  ap.add_argument("--make-bundle", action="store_true", help="LOCAL: build tier2_v21_bundle.tar.gz (+.sha256) in --patch-dir")
  ap.add_argument("--push", action="store_true", help="with --make-bundle: upload the bundle to $BUCKET/v21/tier2_e2e/ via local `hf`")
  return ap

def plan(a, tok) -> dict:
  tag = (a.gpu_tag or "<from nvidia-smi>").lower(); root = Path(a.root)
  benches = ([("block", "eval/e2e_bench.py", list(a.workloads))] if not a.skip_block else []) + ([("real", "eval/real_model_e2e_bench.py", list(a.real_workloads))] if not a.skip_real else [])
  e2e = [{"patch": p, "bench": b, "dtype": d, "cmd": ["tg-test-venv/bin/python", f"src/{s}", "--no-nix", "--dev", a.dev, "--base-repo", str(root / "tinygrad-target"),
          "--patch-repo", str(root / "worktrees" / p), "--workloads", *wl, "--dtypes", d, "--repeats", str(a.repeats), "--warmup", str(a.warmup),
          "--out-json", f"out/e2e_{b}_{p}_{d}_{tag}.json"]} for p in a.patches for b, s, wl in benches for d in a.dtypes] if not a.skip_e2e else []
  test_trees = [TEST_TREE] + ([] if a.no_master_baseline_tests else ["master"])
  return {"plan_only": True, "worker": "colab_v21_tier2_worker", "argv": redact(sys.argv), "token_present": bool(tok), "root": str(root), "tinygrad_sha": TG_SHA,
          "gpu_tag": tag, "expected_sm_count": SM_COUNT.get(tag), "expected_compute_cap": COMPUTE_CAP.get(tag), "supported_gpus": {"T4": "sm_75, 40 SMs", "H100": "sm_90, 132 SMs"},
          "patches": list(a.patches), "ext_tc_predicate": "any(prod(tc.dims) >= 1024 for tc in k.ren.tensor_cores)",
          "bundle": f"{a.bucket}/{REMOTE}/{BUNDLE}", "upload_to": f"{a.bucket}/{REMOTE}/{tag}/",
          "venvs": {"tinygrad": str(root / "tinygrad-target/.venv") + " (zero ML deps, pip install -e)",
                    "tests": str(root / "tg-test-venv") + f" ({', '.join(TEST_DEPS + [TORCH_PIN + ' (CPU)'])}; separate)"},
          "worktrees": {p: str(root / "worktrees" / p) for p in a.patches},
          "dtypes": list(a.dtypes), "dtype_policy": "probe each dtype first (supported_dtypes + functional matmul); unsupported -> skipped with reason, never a crash; one subprocess per (patch, bench, dtype)",
          "e2e": e2e, "guard_relaxations_if_needed": {"GPU_GUARD_ALLOW_NO_PERSIST": "1", "GPU_GUARD_ALLOW_NAMES": "python,python3,python3.12"},
          "upstream_tests": [] if a.skip_tests else [{"tree": t, "suite": s, "path": p, "dev": d, "out": f"upstream_tests_{t}_{tag}.json"} for t in test_trees for s, p, d in UPSTREAM_TESTS],
          "outputs": [x["cmd"][-1].split("/")[-1] for x in e2e] + [f"upstream_tests_{t}_{tag}.json" for t in test_trees] + [f"colab_summary_{tag}.json"],
          "budget_min": {"total": a.max_wall_min, "upload_reserve": a.upload_reserve_min}}

def main(argv=None) -> int:
  a = build_parser().parse_args(argv)
  tok = os.environ.get("HF_TOKEN") or (base64.b64decode(a.hf_token_b64).decode().strip() if a.hf_token_b64 else None) or a.hf_token
  if tok: SECRETS.append(tok)
  if a.export_patches:
    man = export_patches(Path(a.tinygrad_repo), Path(a.patch_dir)); print(json.dumps(man, indent=1))
    return 0 if all(v["apply_check"]["ok"] for v in man["patches"].values()) else 1
  if a.make_bundle:
    tgz = make_bundle(JEPA_LAB, Path(a.patch_dir)); print(json.dumps({"bundle": str(tgz), "sha256": sha256_file(tgz), "bytes": tgz.stat().st_size}))
    if a.push:
      hf = shutil.which("hf") or "hf"
      for f in (tgz, Path(str(tgz) + ".sha256")):
        subprocess.run([hf, "buckets", "cp", str(f), f"{a.bucket}/{REMOTE}/{f.name}"], check=True)
    return 0
  if a.plan_only: print(json.dumps(plan(a, tok), indent=1)); return 0
  if not tok: log("ERROR: no HF token (set HF_TOKEN via `colab run --env`)"); return 2

  root = Path(a.root); jl = root / "src"; out = root / "out"; work = root / "work"
  deadline = T0 + a.max_wall_min * 60; remaining = lambda: deadline - time.time()
  for d in (out, work): d.mkdir(parents=True, exist_ok=True)
  env = dict(os.environ, HF_TOKEN=tok, HF_HUB_DISABLE_PROGRESS_BARS="1", PYTHONUNBUFFERED="1", UV_NO_PROGRESS="1"); env.pop("PYTHONPATH", None)
  summary = {"worker": "colab_v21_tier2_worker", "patches": list(a.patches), "argv": redact(sys.argv), "bucket": a.bucket, "tinygrad_sha": TG_SHA,
             "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "steps": {}, "errors": [], "ok": False}
  stop = threading.Event(); threading.Thread(target=heartbeat, args=(stop, a.heartbeat_s), daemon=True).start()
  tag, hf = a.gpu_tag, None

  def step(name):
    STATE["phase"] = name; STATE["progress"] = ""; summary["steps"][name] = {"t_start": round(time.time() - T0, 1)}; log(f"== {name}")
    return summary["steps"][name]
  def write_summary():
    if tag: (out / f"colab_summary_{tag}.json").write_text(json.dumps(redact(summary), indent=1, default=str))
  def done(rec, **kw): rec.update(kw, t_end=round(time.time() - T0, 1)); write_summary()
  def upload(final=False):
    if not (hf and tag): return None
    write_summary()
    rc = sh([hf, "buckets", "sync", str(out), f"{a.bucket}/{REMOTE}/{tag}"], env=env, check=False, quiet=True, timeout=max(120.0, a.upload_reserve_min * 60))
    log(f"upload -> {a.bucket}/{REMOTE}/{tag}/ rc={rc}{' (final)' if final else ''}"); return rc

  rc_final = 1
  try:
    r = step("detect_gpu")
    gpu = detect_gpu(); summary["gpu"] = gpu
    tag = (tag or tag_from_name(gpu["name"])).lower(); summary["gpu_tag"] = tag
    summary["gpu_tag_matches_name"] = tag_from_name(gpu["name"]) == tag
    summary["host"] = {"cpu_count": os.cpu_count(), "python": sys.version.split()[0]}
    guard_env = {"GPU_GUARD_ALLOW_NAMES": "python,python3,python3.12"}   # Colab containers report host-namespace PIDs for our own contexts
    if gpu["persistence_mode"] != "Enabled": guard_env["GPU_GUARD_ALLOW_NO_PERSIST"] = "1"
    summary["guard_relaxations"] = guard_env
    log(f"GPU: {gpu['name']} cc={gpu['compute_cap']} persist={gpu['persistence_mode']} driver={gpu['driver_version']} tag={tag}")
    done(r)

    r = step("provision")
    tools = ensure_base_tools(env); uv = tools["uv_path"]
    hf = provision_hf(root, uv, env)
    bundle = fetch_bundle(hf, a.bucket, root, env)
    tgv = provision_tinygrad(root, uv, env)
    tv = provision_test_venv(root, uv, env)
    wts = make_worktrees(root, jl, env)
    done(r, tools=tools, bundle=bundle, tinygrad_venv=tgv, test_venv=tv, worktrees=wts)

    cuda_path = next((p for p in ("/usr/local/cuda", "/opt/cuda") if Path(p).exists()), "/usr/local/cuda")
    run_env = dict(env, **guard_env, IN_NIX_SHELL="colab-ubuntu", CUDA_PATH=cuda_path, CC="clang", OMP_NUM_THREADS="4",
                   LD_LIBRARY_PATH=":".join(x for x in ["/usr/lib64-nvidia", f"{cuda_path}/lib64", env.get("LD_LIBRARY_PATH", "")] if x))
    run_env.pop("CUDA_VISIBLE_DEVICES", None)
    tpy, gpy = tv["python"], tgv["python"]

    r = step("guard_and_device_info")
    rc, o = sh([tpy, "scripts/gpu_guard.py", "--check"], env=run_env, cwd=str(jl), capture=True, quiet=True, check=False)
    try: r["guard_check"] = {"rc": rc, **{k: v for k, v in json.loads(o).items() if k in ("ok", "problems", "relaxed", "gpu", "foreign_compute_apps")}}
    except Exception: r["guard_check"] = {"rc": rc, "raw": o[-800:]}
    code = ("import json;from tinygrad import Device;d=Device['CUDA'];import tinygrad.runtime.ops_cuda as oc\n"
            "print(json.dumps({'renderer':type(d.renderer).__name__,'arch':getattr(d,'arch',None),'tensor_cores':len(d.renderer.tensor_cores)}))")
    rc, o = sh([gpy, "-c", code], env=dict(run_env, DEV=a.dev), capture=True, quiet=True, check=False)
    try: summary["tinygrad_device"] = json.loads(o.strip().splitlines()[-1])
    except Exception: summary["tinygrad_device"] = {"rc": rc, "raw": o[-600:]}
    rc, o = sh(["nvidia-smi", "--query-gpu=name,multiprocessor_count", "--format=csv,noheader"], capture=True, quiet=True, check=False)
    summary["gpu"]["sm_count_expected"] = SM_COUNT.get(tag); summary["gpu"]["smi_sm_query"] = o.strip()[:200]
    done(r)

    if not a.skip_e2e:
      r = step("dtype_probe")
      dprobe = probe_dtypes(gpy, run_env, a.dev, list(a.dtypes)); summary["dtype_probe"] = dprobe
      usable = [d for d in a.dtypes if dprobe[d]["ok"]]
      for d in a.dtypes:
        if d not in usable: log(f"dtype {d}: SKIPPED ({dprobe[d]})")
      done(r, usable=usable, skipped={d: dprobe[d] for d in a.dtypes if d not in usable})
      r = step("tier2_e2e"); runs = []
      benches = ([("block", "eval/e2e_bench.py", list(a.workloads))] if not a.skip_block else []) + \
                ([("real", "eval/real_model_e2e_bench.py", list(a.real_workloads))] if not a.skip_real else [])
      for p in a.patches:
        for bname, script, wl in benches:
          for dt in usable:
            left = remaining() - a.upload_reserve_min * 60 - (0 if a.skip_tests else 25 * 60)
            fname = f"e2e_{bname}_{p}_{dt}_{tag}.json"
            if left < 300: runs.append({"patch": p, "bench": bname, "dtype": dt, "skipped": "budget"}); summary["errors"].append(f"{fname}: skipped (budget)"); continue
            STATE["progress"] = fname
            cmd = [tpy, str(jl / script), "--no-nix", "--dev", a.dev, "--base-repo", str(root / "tinygrad-target"), "--patch-repo", wts[p]["path"],
                   "--workloads", *wl, "--dtypes", dt, "--repeats", a.repeats, "--warmup", a.warmup,
                   "--work-dir", str(work / f"e2e_{bname}_{p}_{dt}"), "--out-json", str(out / fname)]
            t = time.time()
            rc = sh(cmd, env=run_env, cwd=str(root), timeout=left, check=False, logfile=str(out / fname.replace(".json", ".log")))
            rec = {"patch": p, "bench": bname, "dtype": dt, "file": fname, "returncode": rc, "wall_s": round(time.time() - t, 1), "timed_out": rc == -9}
            if (out / fname).exists(): rec["summary"] = summarize_e2e(out / fname)
            else: summary["errors"].append(f"{fname}: no output (rc={rc})")
            runs.append(rec); s = rec.get("summary", {})
            log(f"{p}/{bname}/{dt}: valid {s.get('valid')}/{s.get('rows')} drift_rejected={s.get('drift_rejected_rows')} geomean={s.get('geomean_speedup_valid')}")
            r["runs"] = [{k: v for k, v in x.items() if k != "summary"} for x in runs]; write_summary(); upload()
      summary["clock_drift"] = {f"{x['patch']}/{x['bench']}/{x['dtype']}": {"retried_windows": x["summary"].get("retried_windows"),
                                "drift_rejected_rows": x["summary"].get("drift_rejected_rows"), "windows": x["summary"].get("drift")} for x in runs if "summary" in x}
      done(r, runs=[{k: v for k, v in x.items() if k != "summary"} | {"summary": {k: v for k, v in x.get("summary", {}).items() if k != "drift"}} for x in runs])

    if not a.skip_tests:
      r = step("upstream_tests")
      trees = [(TEST_TREE, Path(wts[TEST_TREE]["path"]))] + ([] if a.no_master_baseline_tests else [("master", root / "tinygrad-target")])
      tenv = {k: v for k, v in run_env.items() if not k.startswith("GPU_GUARD")}
      for label, tree in trees:
        res = []
        for suite, path, dev in UPSTREAM_TESTS:
          left = remaining() - a.upload_reserve_min * 60
          if left < 120: res.append({"suite": suite, "skipped": "budget"}); continue
          STATE["progress"] = f"{label}:{suite}"
          res.append(run_upstream_suite(tpy, tree, suite, path, dev, out, tag, label, tenv, min(a.test_timeout_s, left)))
          log(f"{label}:{suite} DEV={dev} -> passed={res[-1].get('passed')} failed={res[-1].get('failures')} errors={res[-1].get('errors')} "
              f"skipped={res[-1].get('skipped')} rc={res[-1].get('returncode')}")
        doc = {"tree_label": label, "tree": str(tree), "gpu_tag": tag, "tinygrad_sha": TG_SHA, "suites": res,
               "test_venv": tv["versions"], "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        (out / f"upstream_tests_{label}_{tag}.json").write_text(json.dumps(redact(doc), indent=1)); r[label] = res; upload()
      if "master" in r:
        for lbl in (TEST_TREE,):
          if lbl not in r: continue
          cmp = {}
          for c, m in zip(r[lbl], r["master"]):
            fc = {x["id"] for x in c.get("failed_ids", [])}; fm = {x["id"] for x in m.get("failed_ids", [])}
            cmp[c["suite"]] = {"new_failures_vs_master": sorted(fc - fm), "fixed_vs_master": sorted(fm - fc), "preexisting": sorted(fc & fm)}
          key = "regressions_vs_master"
          r[key] = cmp
          if any(v["new_failures_vs_master"] for v in cmp.values()): summary["errors"].append(f"upstream tests ({lbl}): new failures vs master")
      done(r)
    summary["ok"] = not summary["errors"]; rc_final = 0 if summary["ok"] else 1
  except Exception as e:
    import traceback
    summary["errors"].append(f"{type(e).__name__}: {e}"); summary["traceback"] = traceback.format_exc()[-3000:]; log(f"FAILED: {type(e).__name__}: {e}")
  finally:
    summary["wall_s"] = round(time.time() - T0, 1); summary["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    try: upload(final=True)
    except Exception as e: log(f"final upload failed: {e}")
    stop.set(); log(f"done ok={summary['ok']} errors={summary['errors']} -> {a.bucket}/{REMOTE}/{tag}/")
  return rc_final

if __name__ == "__main__":
  _rc = main()
  if _rc: raise SystemExit(_rc)
