#!/usr/bin/env python3
"""Standalone Colab v2.1 H1 worker. Build locally with --make-bundle --push;
inspect with --plan-only --gpu-tag t4 --suite full_transfer (no GPU/network).
On Colab supply HF_TOKEN via the environment. causal_only uses the phase3
baseline; full_transfer seeds missing references via the pinned search helper.
--resume restores uploaded references and finished search results. Invalid
per-kernel measurements remain in the artifacts, including on pre-Ampere T4.

  colab run --gpu T4 --env HF_TOKEN=... scripts/colab_v21_live_transfer_worker.py --gpu-tag t4 --suite full_transfer
  colab run --gpu L4 --env HF_TOKEN=... scripts/colab_v21_live_transfer_worker.py --gpu-tag l4 --suite causal_only --resume

New references upload after each kernel. All completed files go to
$BUCKET/v21/live_transfer/<gpu-tag>/; only H100 full_transfer needs traces.lance.
The controller scores on CPU; only the isolated tinygrad helper measures kernels.
"""
import argparse, base64, hashlib, io, json, math, os, re, shutil, signal, statistics, subprocess, sys, tarfile, threading, time
from pathlib import Path

TG_REPO = "https://github.com/tinygrad/tinygrad.git"
TG_SHA = "d9597fdd7bdf485cd24957164503076a3d83be30"
LEJEPA = "lejepa @ git+https://github.com/galilai-group/lejepa.git@c293d291ca87cd4fddee9d3fffe4e914c7272052"
JEPA_DEPS = [("numpy", "numpy"), ("pylance", "lance"), ("pyarrow", "pyarrow"), ("duckdb", "duckdb"), ("lightgbm", "lightgbm"),
             ("scikit-learn", "sklearn"), ("scipy", "scipy"), ("huggingface_hub>=2.7", "huggingface_hub"), ("loguru", "loguru"),
             ("pytest", "pytest")]
DEFAULT_BUCKET = os.environ.get("TINY_RSI_HF_BUCKET", "hf://buckets/your-org/tiny-rsi-traces")
BUNDLE_REL = "v21/live_transfer_bundle"
BUNDLE_NAME = "live_transfer_bundle.tar.gz"
VAL_GPU_ID = "GPU-09046acc-1f65-978a-ea60-bcc39589ef07"     # RTX 5060 Ti (== jepa_search.DEFAULT_5060TI_GPU_ID; tau_val reference GPU)
SM_COUNT = {"a100": 108, "t4": 40, "l4": 58, "h100": 132}
GPU_NAMES = tuple((tag.upper(), tag) for tag in SM_COUNT)
CKPTS = {"jepa_ab2": "runs/phase2/jepa_ab2/best_jepa_ab2.pt",
         "supervised_ab2": "runs/phase2/supervised_ab2/best_supervised_ab2.pt",
         "v2b": "runs/v2/multistep/a100_v2b/ms_ssl_uniform_s42/best_ms_ssl_uniform_s42.pt"}
CAUSAL = {"b2_sigreg": "B2_AB2_SIGReg", "jepa_noinvdyn": "JEPA_noInvDyn", "jepa_nosigreg": "JEPA_noSIGReg"}
CAUSAL_REL = {key: f"v21/causal/h1_s42_43/{model}_f1_s42/best_{model}_f1_s42.pt" for key, model in CAUSAL.items()}
CORPUS_REL = "data/phase1_corpus"
OOD_REL = "runs/phase3/ood_transfer_60.json"
SPLITS_REL = "data/splits.json"
VAL_LANCE_REL = "data/traces.lance"
REF_TAU_REL = "runs/v21/live_transfer_bundle/reference_tau_5060ti.json"
BASE_RUNS = [("jepa_ab2_encoder_k4_cal", "jepa_ab2", "encoder_score", 4, None),
             ("supervised_ab2_encoder_k4_cal", "supervised_ab2", "encoder_score", 4, None),
             ("v2b_ms_s42_latent_k4_cal", "v2b", "latent_rollout", 4, None)]
SELECTIVE = ("jepa_ab2_enc_k4_sel_expk8_q90", "jepa_ab2", "encoder_score", 4, (8, 0.90))
COMMON_FLAGS = ["--horizon", "6", "--beam-width", "4", "--calibrate", "--cal-mode", "similarity", "--sequential-anchor", "--no-nix"]
BUNDLE_FILES = ["envs/__init__.py", "eval/__init__.py", "eval/eval_abstention_curve.py", "scripts/__init__.py", "scripts/gpu_guard.py",
                "scripts/colab_v21_live_transfer_worker.py", "uv.lock", "pyproject.toml", SPLITS_REL, OOD_REL, *CKPTS.values()]

HERE = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()   # IPython exec (colab run): no __file__
JEPA_LAB = HERE.parent
BUNDLE_DIR = JEPA_LAB / "runs" / "v21" / "live_transfer_bundle"

T0 = time.time()
STATE = {"phase": "init", "progress": ""}
SECRETS: list = []

def add_secret(s):
  if s and s not in SECRETS: SECRETS.append(s)

def scrub(s: str) -> str:
  for t in sorted(SECRETS, key=len, reverse=True): s = s.replace(t, "***")
  return s

def log(*a):
  print(f"[v21-live {time.time() - T0:7.0f}s] {scrub(' '.join(str(x) for x in a))}", flush=True)

def redact(obj):
  if isinstance(obj, dict): return {scrub(str(k)): redact(v) for k, v in obj.items()}
  if isinstance(obj, (list, tuple)): return [redact(v) for v in obj]
  if isinstance(obj, (int, float, bool)) or obj is None: return obj
  return scrub(str(obj))

def sha256_file(p) -> str:
  h = hashlib.sha256()
  with open(p, "rb") as f:
    for ch in iter(lambda: f.read(1 << 20), b""): h.update(ch)
  return h.hexdigest()

class StepError(RuntimeError): pass

def sh(cmd, *, env=None, cwd=None, timeout=None, check=True, logfile=None, quiet=False, capture=False):
  """Run cmd (list) in its own process group, stream (redacted) output, kill the whole group on timeout."""
  log("$ " + scrub(" ".join(str(c) for c in cmd))[:700])
  p = subprocess.Popen([str(c) for c in cmd], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace",
                       env=env, cwd=cwd, start_new_session=True)
  out, lf = [], open(logfile, "a") if logfile else None
  def pump():
    for line in p.stdout:
      line = scrub(line)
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
  if check and rc != 0: raise StepError(f"command failed rc={rc}: {scrub(' '.join(str(c) for c in cmd))[:300]}")
  return (rc, "".join(out)) if capture else rc

def heartbeat(stop: threading.Event, every: float):
  while not stop.wait(every): log(f"heartbeat phase={STATE['phase']} {STATE['progress']}")

# ----------------------------------------------------------------------------------------------------------- run plan
def build_runs(a, root: Path, tag: str) -> list:
  """Every jepa_search.py invocation (argv after the python executable), in priority order, after --only filtering."""
  jl, out, work = root / "src", root / "out" / tag, root / "work"
  paths = {**CKPTS, **{key: f"runs/{rel}" for key, rel in CAUSAL_REL.items()}}
  specs = list(BASE_RUNS) if a.suite == "full_transfer" else []
  specs.extend((f"{k}_s42_enc_k4_cal", k, "encoder_score", 4, None) for k in CAUSAL)
  if a.include_latent:
    specs.extend((f"{k}_s42_latent_k4_cal", k, "latent_rollout", 4, None) for k in ("jepa_noinvdyn", "jepa_nosigreg"))
  if tag == "h100" and a.suite == "full_transfer": specs.append(SELECTIVE)
  names = [s[0] for s in specs]
  if len(set(names)) != len(names): raise SystemExit(f"duplicate run names: {names}")
  if a.only:
    want = [x.strip() for x in a.only.split(",") if x.strip()]
    bad = [x for x in want if x not in names]
    if bad: raise SystemExit(f"--only: unknown run(s) {bad}; available: {names}")
    specs = [s for s in specs if s[0] in want]
  runs = []
  for name, key, mode, k, sel in specs:
    ck = str(jl / paths[key])
    fname = f"search_bench_{name}.json"
    args = ["envs/tinygrad_rsi/jepa_search.py", "--checkpoint", ck, "--corpus", str(jl / CORPUS_REL),
            "--kernels", str(work / "transfer_kernels_60.json"), "--mode", mode, "--top-k", str(k), *COMMON_FLAGS,
            "--splits", str(jl / SPLITS_REL), "--method", name, "--out-dir", str(out), "--out-file", fname,
            "--beam4-cache", str(out / f"beam4_cache_{tag}.json")]
    if sel:
      args += ["--selective-mode", "expand_k", "--selective-expand-k", str(sel[0]), "--selective-q-val", f"{sel[1]:.2f}",
               "--val-lance", str(jl / VAL_LANCE_REL), "--selective-val-gpu-id", VAL_GPU_ID]
    runs.append({"name": name, "checkpoint": ck, "mode": mode, "top_k": k, "selective": sel is not None, "out_file": fname, "args": args})
  return runs

def plan(a, tok) -> dict:
  tag = (a.gpu_tag or "<from nvidia-smi>").lower(); root = Path(a.root)
  runs = build_runs(a, root, tag)
  return {"plan_only": True, "argv": redact(sys.argv), "token_present": bool(tok), "root": str(root), "tinygrad_sha": TG_SHA, "gpu_tag": tag,
          "expected_sm_count": SM_COUNT.get(tag), "suite": a.suite, "bundle": f"{a.bucket}/{BUNDLE_REL}/{BUNDLE_NAME}",
          "beam4_cache_source": f"{a.bucket}/phase3/{tag}/beam4_cache_{tag}.json" if tag in ("l4", "a100") or a.suite == "causal_only" else "live",
          "val_lance_source": f"{a.bucket}/traces.lance" if any(r["selective"] for r in runs) else None,
          "causal_checkpoints": {key: f"{a.bucket}/{rel}" for key, rel in CAUSAL_REL.items()},
          "upload_to": f"{a.bucket}/v21/live_transfer/{tag}/",
          "venvs": {"tinygrad": str(root / "tinygrad-target/.venv") + " (zero ML deps, pip install -e)", "controller": str(root / "src/.venv")},
          "guard_relaxations": {"GPU_GUARD_ALLOW_NO_PERSIST": "1", "GPU_GUARD_ALLOW_NAMES": "python,python3,python3.12"},
          "runs": [{**r, "cmd": ["<src/.venv/bin/python>", *r["args"]]} for r in runs],
          "outputs": [r["out_file"] for r in runs] + [f"beam4_cache_{tag}.json", f"colab_summary_v21_live_{tag}.json"],
          "budget_min": {"total": a.max_wall_min, "upload_reserve": a.upload_reserve_min}}

# ----------------------------------------------------------------------------------------------------------- local bundle
def _ref_tau(src_dir: Path) -> dict:
  """tau_val of the local RTX 5060 Ti selective runs (same ckpt + splits + VAL rows) -> remote parity check of the calibration."""
  ref = {}
  for n in [SELECTIVE[0]]:
    p = src_dir / "runs" / "v2" / "selective_5060ti" / f"search_bench_{n}.json"
    if p.exists():
      d = json.loads(p.read_text()); c = d.get("selective_calibration") or {}
      if c.get("tau_val") is not None:
        ref[n] = {"tau_val": c["tau_val"], "n_val_rows": c.get("n_val_rows"), "n_val_kernels": c.get("n_val_kernels"),
                  "val_kernel_hashes_sha256": c.get("val_kernel_hashes_sha256"), "score_mode": c.get("score_mode"), "q": c.get("q")}
  return ref

def bundle_members(src_dir: Path) -> list:
  files = list(BUNDLE_FILES)
  for d in ("models", "envs/tinygrad_rsi", "configs"):
    files += sorted(str(p.relative_to(src_dir)) for p in (src_dir / d).rglob("*") if p.is_file() and "__pycache__" not in p.parts)
  ood = [k["kernel_hash"] for k in json.loads((src_dir / OOD_REL).read_text())["kernels"]]
  if len(ood) != 60 or len(set(ood)) != 60 or not all(re.fullmatch("[a-f0-9]{64}", h) for h in ood):
    raise StepError("expected 60 unique OOD kernel hashes")
  return files + [f"{CORPUS_REL}/{h}.pkl" for h in ood] + [f"{CORPUS_REL}/index.json"]

def make_bundle(src_dir: Path, out_dir: Path) -> dict:
  files = bundle_members(src_dir)
  missing = [f for f in files if not (src_dir / f).is_file()]
  if missing: raise StepError(f"bundle: missing files {missing}")
  ood = [k["kernel_hash"] for k in json.loads((src_dir / OOD_REL).read_text())["kernels"]]
  splits = json.loads((src_dir / SPLITS_REL).read_text())["splits"]
  if not set(ood) <= set(splits["test_ood"]) or set(ood).intersection(splits["train"] + splits["val"]):
    raise StepError("OOD list does not match fixed test_ood split")
  index_rel = f"{CORPUS_REL}/index.json"
  index = json.loads((src_dir / index_rel).read_text()); rows = {k["kernel_hash"]: k for k in index["kernels"]}
  if not all(h in rows and rows[h]["ast_file"] == f"{h}.pkl" for h in ood): raise StepError("missing OOD AST in corpus index")
  if index.get("tinygrad_sha") != TG_SHA: raise StepError("corpus tinygrad pin mismatch")
  index.update(count=len(ood), kernels=[rows[h] for h in ood])
  families = [r["model_family"] for r in index["kernels"]]
  index["families"] = {f: families.count(f) for f in sorted(set(families))}
  out_dir.mkdir(parents=True, exist_ok=True)
  ref = _ref_tau(src_dir); ref_bytes = json.dumps(ref, indent=1, sort_keys=True).encode()
  (out_dir / "reference_tau_5060ti.json").write_bytes(ref_bytes)
  buf = io.BytesIO()
  def add(arc, data):
    ti = tarfile.TarInfo(arc); ti.size = len(data); ti.mtime = 0; ti.mode = 0o644; ti.uname = ti.gname = ""
    tf.addfile(ti, io.BytesIO(data))
  manifest = {}
  with tarfile.open(fileobj=buf, mode="w:gz", compresslevel=6) as tf:      # deterministic: sorted, mtime 0, no owner
    for f in sorted(files):
      data = json.dumps(index).encode() if f == index_rel else (src_dir / f).read_bytes(); manifest[f] = hashlib.sha256(data).hexdigest(); add(f"src/{f}", data)
    add(f"src/{REF_TAU_REL}", ref_bytes); manifest[REF_TAU_REL] = hashlib.sha256(ref_bytes).hexdigest()
    mb = json.dumps({"tinygrad_sha": TG_SHA, "files": manifest}, indent=1, sort_keys=True).encode()
    add("src/runs/v21/live_transfer_bundle/bundle_manifest.json", mb)
  tgz = out_dir / BUNDLE_NAME
  # gzip header carries an mtime: zero it so identical inputs -> identical sha256
  raw = bytearray(buf.getvalue()); raw[4:8] = b"\0\0\0\0"; tgz.write_bytes(bytes(raw))
  digest = sha256_file(tgz); Path(str(tgz) + ".sha256").write_text(f"{digest}  {tgz.name}\n")
  (out_dir / "bundle_manifest.json").write_bytes(mb)
  return {"bundle": str(tgz), "sha256": digest, "bytes": tgz.stat().st_size, "n_files": len(manifest), "reference_tau_5060ti": ref}

def push_bundle(info: dict, bucket: str, token=None) -> dict:
  env = dict(os.environ, HF_TOKEN=token) if token else dict(os.environ)
  hf = shutil.which("hf") or str(Path.home() / ".local" / "bin" / "hf")
  tgz = Path(info["bundle"]); dest = f"{bucket}/{BUNDLE_REL}"
  for f in (tgz, Path(str(tgz) + ".sha256"), tgz.parent / "bundle_manifest.json"):
    sh([hf, "buckets", "cp", str(f), f"{dest}/{f.name}"], env=env, quiet=True)
  import tempfile
  with tempfile.TemporaryDirectory() as td:     # round-trip verification of what is actually in the bucket
    sh([hf, "buckets", "cp", f"{dest}/{tgz.name}", f"{td}/b.tgz"], env=env, quiet=True)
    sh([hf, "buckets", "cp", f"{dest}/{tgz.name}.sha256", f"{td}/b.sha256"], env=env, quiet=True)
    remote = sha256_file(f"{td}/b.tgz"); remote_txt = Path(f"{td}/b.sha256").read_text().split()[0]
  ok = remote == remote_txt == info["sha256"]
  return {"pushed_to": f"{dest}/{tgz.name}", "remote_sha256": remote, "remote_sha256_file": remote_txt, "verified": ok}

# ----------------------------------------------------------------------------------------------------------- hardware
def detect_gpu() -> dict:
  q = "name,uuid,memory.total,compute_cap,persistence_mode,driver_version,clocks.max.graphics,clocks.max.memory,power.limit,temperature.gpu"
  r = subprocess.run(["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=60)
  if r.returncode != 0 or not r.stdout.strip(): raise StepError(f"nvidia-smi failed: {(r.stderr or r.stdout)[-300:]}")
  vals = [v.strip() for v in r.stdout.strip().splitlines()[0].split(",")]
  info = dict(zip(q.split(","), vals)); info["n_gpus"] = len(r.stdout.strip().splitlines())
  m = re.search(r"CUDA Version:\s*([\d.]+)", subprocess.run(["nvidia-smi"], capture_output=True, text=True).stdout)
  info["driver_cuda_version"] = m.group(1) if m else None
  r = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name", "--format=csv,noheader"], capture_output=True, text=True)
  info["compute_apps_at_start"] = [l.strip() for l in r.stdout.splitlines() if l.strip()]
  return info

def tag_from_name(name: str) -> str:
  n = name.upper()
  if "L40" in n: return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")    # never confuse an L40/L40S with an L4
  for k, t in GPU_NAMES:
    if k in n: return t
  return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")

# ----------------------------------------------------------------------------------------------------------- provisioning (== colab_phase3_worker)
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
  tgz = root / BUNDLE_NAME
  sh([hf, "buckets", "cp", f"{bucket}/{BUNDLE_REL}/{BUNDLE_NAME}", str(tgz)], env=env, quiet=True)
  sh([hf, "buckets", "cp", f"{bucket}/{BUNDLE_REL}/{BUNDLE_NAME}.sha256", str(tgz) + ".sha256"], env=env, quiet=True)
  want = Path(str(tgz) + ".sha256").read_text().split()[0]; got = sha256_file(tgz)
  if want != got: raise StepError(f"bundle sha256 mismatch {got} != {want}")
  with tarfile.open(tgz) as tf:
    tf.extractall(root, filter="data")
  man = json.loads((root / "src/runs/v21/live_transfer_bundle/bundle_manifest.json").read_text())
  if man["tinygrad_sha"] != TG_SHA: raise StepError("bundle tinygrad pin mismatch")
  bad = [f for f, h in man["files"].items() if sha256_file(root / "src" / f) != h]
  if bad: raise StepError(f"bundle files corrupted after extract: {bad}")
  return {"bundle_sha256": got, "bundle_bytes": tgz.stat().st_size, "n_files": len(man["files"])}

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
  pkgs = [l.split("==")[0].split(" @ ")[0].strip().lower() for l in frz.splitlines() if l.strip()]
  bad = [p for p in pkgs if p in ("torch", "numpy", "jax", "tensorflow", "lejepa", "scipy", "scikit-learn", "lightgbm", "pylance")]
  if bad: raise StepError(f"tinygrad-target venv must have zero ML deps, found {bad}")
  r = subprocess.run([str(py), "-c", "import sys,tinygrad; assert sys.version_info[:2] == (3,12); print(sys.version.split()[0])"],
                     check=True, capture_output=True, text=True, env=env)
  return {"python": str(py), "head": head, "packages": pkgs, "python_version": r.stdout.strip()}

def _importable(py: str, mod: str, env) -> bool:
  return subprocess.run([py, "-c", f"import {mod}"], capture_output=True, env=env).returncode == 0

def provision_jepa(root: Path, uv: str, env, force_fresh: bool = False) -> dict:
  jv = root / "src" / ".venv"; py = str(jv / "bin" / "python")
  sys_torch = (not force_fresh and sys.version_info[:2] == (3, 12) and _importable(sys.executable, "torch", env))
  if jv.exists(): shutil.rmtree(jv)
  if sys_torch: sh([uv, "venv", "-q", "--system-site-packages", "--python", sys.executable, str(jv)], env=env)
  else:
    sh([uv, "venv", "-q", "--python", "3.12", str(jv)], env=env)
    # the controller is CPU-only (jepa_search hides all GPUs from torch), so the small CPU wheel is sufficient
    sh([uv, "pip", "install", "-q", "--python", py, "torch>=2.14,<2.15", "--index-url", "https://download.pytorch.org/whl/cpu"], env=env)
  missing = [pip for pip, mod in JEPA_DEPS if not _importable(py, mod, env)]
  if missing: sh([uv, "pip", "install", "-q", "--python", py, *missing], env=env)
  sh([uv, "pip", "install", "-q", "--python", py, "--no-deps", LEJEPA], env=env)   # --no-deps: never pull a 2nd torch
  code = ("import json,sys,torch,lance,pyarrow,duckdb,lightgbm,sklearn,scipy,lejepa,numpy,huggingface_hub;"
          "print(json.dumps({'python':sys.version.split()[0],'torch':torch.__version__,'lance':lance.__version__,"
          "'pyarrow':pyarrow.__version__,'numpy':numpy.__version__,'huggingface_hub':huggingface_hub.__version__}))")
  rc, o = sh([py, "-c", code], env=env, capture=True, quiet=True)
  return {"python": py, "system_site_packages": sys_torch, "installed_missing": missing, "versions": json.loads(o.strip().splitlines()[-1])}

def smoke_checkpoints(py: str, jl: Path, env, ckpts: dict) -> dict:
  code = ("import os,sys,json,pathlib;os.environ['CUDA_VISIBLE_DEVICES']='';sys.path.insert(0,'.');sys.path.insert(0,'envs/tinygrad_rsi')\n"
          "from jepa_search import load_checkpoint,checkpoint_meta\nout={}\n"
          f"for k,p in {json.dumps(ckpts)}.items():\n  m,s,c=load_checkpoint(pathlib.Path(p)); out[k]=checkpoint_meta(pathlib.Path(p),m,c)\n"
          "print(json.dumps(out))")
  rc, o = sh([py, "-c", code], env=env, cwd=str(jl), capture=True, quiet=True, check=False)
  if rc != 0: return {"ok": False, "error": o[-1500:]}
  return {"ok": True, "models": json.loads(o.strip().splitlines()[-1])}

# ----------------------------------------------------------------------------------------------------------- results
def fill_cache(backend, cache, kernels, publish):
  """Same live load/beam4 RPCs as search_kernel. Persist each attempt before starting the next kernel."""
  entries = json.loads(cache.read_text()) if cache.exists() else {}
  for kh in kernels:
    if kh in entries: continue
    heur = None
    try:
      heur = backend.load(kh)["heuristic_us"]
      row = backend.beam4(kh)
    except RuntimeError as e:  # per-kernel compile/load failures (e.g. bf16 on sm_75), not a dead RPC worker
      if str(e) == "helper died" or str(e).startswith("GpuGuardError:"): raise
      row = {"valid": False, "wall_s": None, "us": None, "reason": str(e), "replay": [], "num_err": None}
    entries[kh] = {**row, "heuristic_us": heur}
    for k, v in entries[kh].items():
      if isinstance(v, float) and not math.isfinite(v): entries[kh][k] = None
    tmp = cache.with_suffix(".tmp")
    tmp.write_text(json.dumps(entries, allow_nan=False)); os.replace(tmp, cache)
    publish(cache)


def prime_beam4(cache_path, kernels_path, hf, dest):
  """Child in the controller venv. Only HF CLI gets credentials; tinygrad runs in its own guarded helper."""
  sys.path.insert(0, "envs/tinygrad_rsi")
  from jepa_search import SubprocessBackend
  token = os.environ.pop("HF_TOKEN"); add_secret(token); add_secret(base64.b64encode(token.encode()).decode())
  backend = SubprocessBackend(Path(CORPUS_REL).resolve(), use_nix=False)
  try:
    def publish(path):
      sh([hf, "buckets", "cp", str(path), f"{dest}/{path.name}"], env=dict(os.environ, HF_TOKEN=token), quiet=True, timeout=600)
    fill_cache(backend, Path(cache_path), json.loads(Path(kernels_path).read_text()), publish)
  finally: backend.close()


def complete_result(path, spec, kernels, digest):
  try:
    d = json.loads(path.read_text()); rows = d["kernels"] + d.get("errors", [])
    return (d["method"] == spec["name"] and d["checkpoint_sha256"] == digest and d["mode"] == spec["mode"] and
            d["calibrated"] and d["top_k"] == spec["top_k"] and len(rows) == len(kernels) and
            {r["kernel_hash"] for r in rows} == set(kernels) and any(r.get("valid") for r in d["kernels"]))
  except (OSError, ValueError, KeyError, TypeError): return False

def beam4_coverage(cache: Path, kernels: list) -> dict:
  try: c = json.loads(cache.read_text()) if cache.exists() else {}
  except Exception as e: return {"error": str(e)}
  have = [h for h in kernels if h in c]
  return {"entries": len(c), "covered": len(have), "of": len(kernels), "valid": sum(bool(c[h].get("valid")) for h in have),
          "missing": [h[:12] for h in kernels if h not in c], "sha256": sha256_file(cache) if cache.exists() else None}

def summarize_search(p: Path, ref_tau: dict | None = None) -> dict:
  d = json.loads(p.read_text()); ks = d.get("kernels", [])
  def gm(xs):
    xs = [x for x in xs if isinstance(x, (int, float)) and x > 0 and math.isfinite(x)]
    return math.exp(sum(math.log(x) for x in xs) / len(xs)) if xs else None
  valid = [k for k in ks if k.get("valid")]
  vs_b4 = [k["beam4_best_us"] / k["method_best_us"] for k in valid if k.get("beam4_valid") and k.get("beam4_best_us") and k.get("method_best_us")]
  wtf = [k["wall_time_fraction"] for k in valid if isinstance(k.get("wall_time_fraction"), (int, float))]
  sel, cal = d.get("selective") or {}, d.get("selective_calibration") or {}
  s = {"method": d.get("method"), "role": d.get("role"), "mode": d.get("mode"), "top_k": d.get("top_k"), "calibrated": d.get("calibrated"),
       "model_class": d.get("model_class"), "checkpoint_sha256": d.get("checkpoint_sha256"),
       "kernels": len(ks), "errors": len(d.get("errors", [])), "valid": sum(bool(k.get("valid")) for k in ks),
       "geomean_speedup_vs_heuristic": gm([k.get("speedup_vs_heuristic") for k in valid]), "geomean_speedup_vs_beam4": gm(vs_b4),
       "median_wall_time_fraction": statistics.median(wtf) if wtf else None,
       "fallback_heuristic": sum(bool(k.get("fallback_heuristic")) for k in ks), "tc_used": sum(bool(k.get("tc_used")) for k in ks),
       "selective": {k: sel.get(k) for k in ("mode", "tau_val", "expand_k", "n_kernels", "n_escalated", "n_top1_div")} if sel else None}
  if cal:
    s["selective_calibration"] = {k: cal.get(k) for k in ("source", "q", "tau_val", "score_mode", "n_val_rows", "n_val_kernels", "gpu_ids_seen",
                                                          "backend_mode", "test_ood_rows_read", "train_rows_read", "val_kernel_hashes_sha256")}
    r = (ref_tau or {}).get(d.get("method"))
    if r and cal.get("tau_val") is not None:
      rel = abs(cal["tau_val"] - r["tau_val"]) / max(abs(r["tau_val"]), 1e-9)
      s["tau_parity_vs_5060ti"] = {"local_tau_val": r["tau_val"], "remote_tau_val": cal["tau_val"], "rel_diff": rel, "match_1e-4": rel < 1e-4,
                                   "same_val_kernel_set": r.get("val_kernel_hashes_sha256") == cal.get("val_kernel_hashes_sha256")}
  return s

# ----------------------------------------------------------------------------------------------------------- main
def build_parser():
  ap = argparse.ArgumentParser(description="tiny-rsi v2.1 H1 live transfer worker")
  ap.add_argument("--bucket", default=DEFAULT_BUCKET)
  ap.add_argument("--gpu-tag", required=False, choices=sorted(SM_COUNT), help="GPU class (auto-detected for live runs)")
  ap.add_argument("--hf-token", default=None, help="discouraged (prefer `colab run --env HF_TOKEN=...`)"); ap.add_argument("--hf-token-b64", default=None)
  ap.add_argument("--suite", choices=["causal_only", "full_transfer"], default="causal_only")
  ap.add_argument("--include-latent", action="store_true", help="also run latent_rollout for the two causal JEPA models")
  ap.add_argument("--only", default=None, help="comma-separated run names to keep")
  ap.add_argument("--resume", action="store_true", help="pull $BUCKET/v21/live_transfer/<tag>/ first and skip runs whose JSON already exists")
  ap.add_argument("--min-run-s", type=float, default=240, help="skip a run when less budget than this is left")
  ap.add_argument("--max-wall-min", type=float, default=330); ap.add_argument("--upload-reserve-min", type=float, default=8)
  ap.add_argument("--root", default="/tmp/tiny-rsi"); ap.add_argument("--heartbeat-s", type=float, default=60)
  ap.add_argument("--plan-only", action="store_true", help="print the resolved plan and exit (no installs, no GPU, no network)")
  ap.add_argument("--make-bundle", action="store_true", help=f"LOCAL: build {BUNDLE_NAME} (+.sha256) in --bundle-dir")
  ap.add_argument("--bundle-dir", default=str(BUNDLE_DIR))
  ap.add_argument("--push", action="store_true", help=f"with --make-bundle: upload to $BUCKET/{BUNDLE_REL}/ via local `hf` and verify sha256")
  return ap

def get_token(a):
  tok = os.environ.get("HF_TOKEN") or None
  if not tok and a.hf_token_b64:
    add_secret(a.hf_token_b64); tok = base64.b64decode(a.hf_token_b64).decode().strip()
  if not tok and a.hf_token: tok = a.hf_token
  for s in (a.hf_token_b64, a.hf_token, tok): add_secret(s)
  if tok: add_secret(base64.b64encode(tok.encode()).decode())
  return tok

def main(argv=None) -> int:
  a = build_parser().parse_args(argv)
  tok = get_token(a)
  if a.plan_only and (a.make_bundle or a.push): raise SystemExit("--plan-only is incompatible with --make-bundle/--push")
  if a.push and not a.make_bundle: raise SystemExit("--push requires --make-bundle")
  if a.make_bundle:
    info = make_bundle(JEPA_LAB, Path(a.bundle_dir))
    if a.push: info["push"] = push_bundle(info, a.bucket, tok)
    print(json.dumps(redact(info), indent=1))
    return 0 if (not a.push or info["push"]["verified"]) else 1
  if a.plan_only: print(json.dumps(redact(plan(a, tok)), indent=1)); return 0
  if os.environ.get("CUDA_VISIBLE_DEVICES") == "": log("live run disabled: CUDA_VISIBLE_DEVICES is empty"); return 2
  if not tok: log("ERROR: no HF token (set HF_TOKEN via `colab run --env`)"); return 2
  root = Path(a.root).resolve(); jl = root / "src"; out = root / "out"; work = root / "work"
  deadline = T0 + a.max_wall_min * 60; remaining = lambda: deadline - time.time()
  for d in (out, work): d.mkdir(parents=True, exist_ok=True)
  env = dict(os.environ, HF_TOKEN=tok, HF_HUB_DISABLE_PROGRESS_BARS="1", PYTHONUNBUFFERED="1", UV_NO_PROGRESS="1"); env.pop("PYTHONPATH", None)
  summary = {"worker": "colab_v21_live_transfer_worker", "argv": redact(sys.argv), "bucket": a.bucket, "tinygrad_sha": TG_SHA, "suite": a.suite,
             "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "steps": {}, "errors": [], "warnings": [], "ok": False}
  stop = threading.Event(); threading.Thread(target=heartbeat, args=(stop, a.heartbeat_s), daemon=True).start()
  tag, hf = a.gpu_tag, None
  dest = lambda: f"{a.bucket}/v21/live_transfer/{tag}"

  def step(name):
    STATE["phase"] = name; STATE["progress"] = ""; summary["steps"][name] = {"t_start": round(time.time() - T0, 1)}; log(f"== {name}")
    return summary["steps"][name]
  def write_summary():
    if tag and out.exists(): (out / f"colab_summary_v21_live_{tag}.json").write_text(json.dumps(redact(summary), indent=1, default=str))
    return out / f"colab_summary_v21_live_{tag}.json"
  def done(rec, **kw): rec.update(kw, t_end=round(time.time() - T0, 1)); write_summary()
  def push_files(*files):
    """Stream individual files to $BUCKET/v21/live_transfer/<tag>/ immediately (the summary is always re-pushed too)."""
    if not (hf and tag): return None
    rcs = {}
    for f in [*files, write_summary()]:
      if Path(f).exists():
        rcs[Path(f).name] = sh([hf, "buckets", "cp", str(f), f"{dest()}/{Path(f).name}"], env=env, quiet=True, timeout=600)
    log(f"pushed -> {dest()}/ {rcs}"); return rcs
  rc_final = 1
  try:
    r = step("detect_gpu")
    gpu = detect_gpu(); summary["gpu"] = gpu
    tag = (tag or tag_from_name(gpu["name"])).lower(); summary["gpu_tag"] = tag
    summary["gpu_tag_matches_name"] = tag_from_name(gpu["name"]) == tag
    if tag not in SM_COUNT or not summary["gpu_tag_matches_name"]: raise StepError(f"GPU tag mismatch: {tag} vs {gpu['name']}")
    out = root / "out" / tag; out.mkdir(exist_ok=True)
    summary["host"] = {"cpu_count": os.cpu_count(), "python": sys.version.split()[0]}
    guard_env = {"GPU_GUARD_ALLOW_NO_PERSIST": "1", "GPU_GUARD_ALLOW_NAMES": "python,python3,python3.12"}   # Colab: no persistence, host PIDs
    summary["guard_relaxations"] = guard_env
    log(f"GPU: {gpu['name']} cc={gpu['compute_cap']} mem={gpu['memory.total']}MiB persist={gpu['persistence_mode']} driver={gpu['driver_version']} "
        f"tag={tag} expected_SMs={SM_COUNT.get(tag)} cpus={os.cpu_count()}")
    runs = build_runs(a, root, tag)
    summary["planned_runs"] = [x["name"] for x in runs]
    if not runs: raise StepError("no runs selected")
    done(r)

    r = step("provision")
    tools = ensure_base_tools(env); uv = tools["uv_path"]
    hf = provision_hf(root, uv, env)
    bundle = fetch_bundle(hf, a.bucket, root, env)
    tgv = provision_tinygrad(root, uv, env)
    cpu_env = dict(env, CUDA_VISIBLE_DEVICES="")
    jv = provision_jepa(root, uv, cpu_env)
    for rel in CAUSAL_REL.values():
      dst = jl / "runs" / rel
      if str(dst) not in {x["checkpoint"] for x in runs}: continue
      dst.parent.mkdir(parents=True, exist_ok=True)
      sh([hf, "buckets", "cp", f"{a.bucket}/{rel}", str(dst)], env=env, quiet=True)
    ck_used = {x["name"]: x["checkpoint"] for x in runs}
    ck_unique = {Path(p).stem: p for p in dict.fromkeys(ck_used.values())}
    ck = smoke_checkpoints(jv["python"], jl, env, ck_unique)
    if not ck["ok"]:
      log("checkpoint smoke test failed with system torch -> fresh 3.12 venv + CPU torch 2.14"); log(ck["error"][-600:])
      jv = provision_jepa(root, uv, cpu_env, force_fresh=True); ck = smoke_checkpoints(jv["python"], jl, env, ck_unique)
      if not ck["ok"]: raise StepError("checkpoint load failed: " + ck["error"][-600:])
    for name, p in ck_used.items():   # selective / latent modes need a JepaWorldModel (supervised B2 = encoder_score only)
      m = ck["models"][Path(p).stem]; spec = next(x for x in runs if x["name"] == name)
      if (spec["selective"] or spec["mode"] == "latent_rollout") and not m.get("has_predictor"):
        raise StepError(f"{name}: {m.get('model_class')} has no predictor (needed for {spec['mode']} / selective)")
    done(r, tools=tools, bundle=bundle, tinygrad_venv=tgv, jepa_venv=jv, checkpoints=ck)

    cuda_path = next((p for p in ("/usr/local/cuda", "/opt/cuda") if Path(p).exists()), "/usr/local/cuda")
    run_env = dict(env, **guard_env, IN_NIX_SHELL="colab-ubuntu", CUDA_PATH=cuda_path, CC="clang", OMP_NUM_THREADS="4",
                   LD_LIBRARY_PATH=":".join(x for x in ["/usr/lib64-nvidia", f"{cuda_path}/lib64", env.get("LD_LIBRARY_PATH", "")] if x))
    run_env.pop("CUDA_VISIBLE_DEVICES", None); run_env.pop("HF_TOKEN", None)   # GPU children never need the token
    jpy, tpy = jv["python"], tgv["python"]

    r = step("inputs")
    ood = json.loads((jl / OOD_REL).read_text()); ks = [k["kernel_hash"] for k in ood["kernels"]]
    if len(ks) != 60: raise StepError(f"ood_transfer_60.json has {len(ks)} kernels")
    (work / "transfer_kernels_60.json").write_text(json.dumps(ks))
    if a.resume:
      sh([hf, "buckets", "sync", dest(), str(out)], env=env, quiet=True, timeout=600)
      log(f"resume: existing={[p.name for p in sorted(out.glob('*.json'))]}")
    cache = out / f"beam4_cache_{tag}.json"
    phase3 = tag in ("l4", "a100") or a.suite == "causal_only"
    src = f"{a.bucket}/phase3/{tag}/{cache.name}" if phase3 else "live"
    if not (a.resume and cache.exists()):
      if phase3: sh([hf, "buckets", "cp", src, str(cache)], env=env, quiet=True, timeout=600)
      else: cache.write_text("{}")
    cov = beam4_coverage(cache, ks); r["beam4_cache"] = {"source": src, "at_start": cov}
    if "error" in cov or (a.suite == "causal_only" and cov["covered"] != len(ks)):
      raise StepError(f"invalid or incomplete reference: {cov}")
    if any(x["selective"] for x in runs):
      vl = jl / VAL_LANCE_REL
      sh([hf, "buckets", "sync", f"{a.bucket}/traces.lance", str(vl)], env=env, quiet=True, timeout=1800)
      r["val_lance"] = {"source": f"{a.bucket}/traces.lance", "path": str(vl),
                        "bytes": sum(f.stat().st_size for f in vl.rglob("*") if f.is_file())}
    ref_p = jl / REF_TAU_REL; ref_tau = json.loads(ref_p.read_text()) if ref_p.exists() else {}
    done(r)

    r = step("guard_and_gpuinfo")
    rc, o = sh([jpy, "scripts/gpu_guard.py", "--check"], env=run_env, cwd=str(jl), capture=True, quiet=True, check=False)
    try: r["guard_check"] = {"rc": rc, **{k: v for k, v in json.loads(o).items() if k in ("ok", "problems", "relaxed", "gpu", "foreign_compute_apps")}}
    except Exception: r["guard_check"] = {"rc": rc, "raw": o[-800:]}
    if rc: raise StepError(f"gpu_guard check failed: {o[-800:]}")
    gi = work / "gpuinfo.jsonl"
    if gi.exists(): gi.unlink()
    sh([tpy, "envs/tinygrad_rsi/tg_worker.py", "--mode", "gpuinfo", "--out", str(gi), "--backend", "cuda", "--lock-timeout", "120"],
       env=run_env, cwd=str(jl), timeout=600)
    recs = [json.loads(l) for l in gi.read_text().splitlines() if l.strip()]
    ginfo = next((x for x in recs if x.get("type") == "gpu_info"), None)
    if ginfo is None: raise StepError(f"tg_worker gpuinfo produced no gpu_info: {recs}")
    summary["tinygrad_gpu_info"] = {k: ginfo.get(k) for k in ("gpu_spec", "info", "env", "allow_test_size", "l2_scrub_bytes")}
    log(f"tinygrad: renderer={(ginfo.get('info') or {}).get('renderer')} gpu_spec={ginfo.get('gpu_spec')}")
    done(r)

    r = step("beam4_reference")
    if cov["covered"] < len(ks):
      code = "import sys; sys.path.insert(0,'scripts'); from colab_v21_live_transfer_worker import prime_beam4; prime_beam4(*sys.argv[1:])"
      left = remaining() - a.upload_reserve_min * 60
      if left <= 0: raise StepError("no budget for BEAM=4")
      sh([jpy, "-c", code, str(cache), str(work / "transfer_kernels_60.json"), hf, dest()],
         env=dict(run_env, HF_TOKEN=tok), cwd=str(jl), timeout=left)
    cov = beam4_coverage(cache, ks)
    if cov.get("covered") != len(ks) or not cov.get("valid"): raise StepError(f"unusable BEAM=4 reference: {cov}")
    done(r, coverage=cov); push_files(cache)

    r = step("search_runs"); recs_runs = []; r["runs"] = recs_runs
    def tau_check(rec):
      tp = (rec.get("summary") or {}).get("tau_parity_vs_5060ti")
      if tp and not tp["match_1e-4"]: summary["warnings"].append(f"{rec['name']}: tau_val {tp['remote_tau_val']} != local 5060Ti {tp['local_tau_val']}")
    for spec in runs:
      fname = spec["out_file"]; fp = out / fname; lf = out / f"{fname}.log"
      digest = ck["models"][Path(spec["checkpoint"]).stem]["checkpoint_sha256"]
      if a.resume and complete_result(fp, spec, ks, digest):
        rec = {"name": spec["name"], "file": fname, "resumed": True, "summary": summarize_search(fp, ref_tau)}
        recs_runs.append(rec); tau_check(rec); log(f"skip existing {fname}"); continue
      left = remaining() - a.upload_reserve_min * 60
      if left < a.min_run_s:
        recs_runs.append({"name": spec["name"], "file": fname, "skipped": "budget"}); summary["errors"].append(f"{fname}: skipped (budget)"); continue
      STATE["progress"] = f"{spec['name']} ({len(recs_runs) + 1}/{len(runs)})"
      if fp.exists(): fp.unlink()
      t = time.time()
      rc = sh([jpy, *spec["args"]], env=run_env, cwd=str(jl), timeout=left, check=False, logfile=str(lf))
      rec = {"name": spec["name"], "file": fname, "returncode": rc, "wall_s": round(time.time() - t, 1), "timed_out": rc == -9,
             "cmd": ["python", *spec["args"]]}
      if fp.exists():
        if not complete_result(fp, spec, ks, digest): summary["errors"].append(f"{fname}: incomplete or unusable result")
        try: rec["summary"] = summarize_search(fp, ref_tau)
        except Exception as e: summary["errors"].append(f"{fname}: summary failed: {e}")
        if rc != 0: summary["errors"].append(f"{fname}: rc={rc} (partial output kept)")
      else: summary["errors"].append(f"{fname}: no output (rc={rc})")
      rec["beam4_cache_after"] = beam4_coverage(cache, ks)
      recs_runs.append(rec); log(json.dumps(rec.get("summary", {k: v for k, v in rec.items() if k != "cmd"}), default=str)[:600])
      tau_check(rec)
      write_summary(); push_files(fp, lf, cache)
    done(r, n_kernels=len(ks))
    summary["ok"] = not summary["errors"]; rc_final = 0 if summary["ok"] else 1
  except Exception as e:
    import traceback
    summary["errors"].append(f"{type(e).__name__}: {e}"); summary["traceback"] = traceback.format_exc()[-3000:]; log(f"FAILED: {type(e).__name__}: {e}")
  finally:
    summary["wall_s"] = round(time.time() - T0, 1); summary["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    try: write_summary(); push_files()
    except Exception as e:
      summary["ok"] = False; rc_final = 1; summary["errors"].append(f"final upload failed: {e}"); write_summary()
    stop.set(); log(f"done ok={summary['ok']} errors={summary['errors']} warnings={summary['warnings']} -> {a.bucket}/v21/live_transfer/{tag}/")
  return rc_final

if __name__ == "__main__":
  _rc = main()
  if _rc: raise SystemExit(_rc)   # inside the Colab kernel a SystemExit(0) is noise; only raise on failure
