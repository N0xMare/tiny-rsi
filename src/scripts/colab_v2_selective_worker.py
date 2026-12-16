#!/usr/bin/env python3
"""V2-A Colab worker (Worker V2-A-Colab): LIVE Selective-JEPA_BEAM (+ optional GraphJEPA-V2-MultiStep latent_rollout / encoder_score)
on the 60 OOD transfer kernels (runs/phase3/ood_transfer_60.json) on a Colab L4 (58 SMs) / A100 (108 SMs) / G4 (RTX PRO 6000, 188 SMs).

BEAM=4 is NEVER recomputed when a reference exists: $BUCKET/phase3/<gpu_tag>/beam4_cache_<gpu_tag>.json (measured by
colab_phase3_worker.py on the same GPU class, same pinned tinygrad) is fed to every run via jepa_search.py --beam4-cache; only kernels
missing from it are measured live (jepa_search appends them atomically) and coverage is recorded in the summary.

Self-contained (stdlib only at top level): `colab run` uploads ONLY this file and exec()s it inside the remote IPython kernel with
sys.argv set (`__file__` is undefined there -> HERE falls back to cwd). Code + checkpoints come from the private bucket as
v2/selective_bundle/selective_bundle.tar.gz (+ .sha256), built locally by `--make-bundle [--push]`:

  src/.venv/bin/python src/scripts/colab_v2_selective_worker.py --make-bundle --push      # local, once
  colab run --gpu L4 -s v2a-sel-l4 --timeout 1800 --env HF_TOKEN=<tok> src/scripts/colab_v2_selective_worker.py --gpu-tag l4
  ... --gpu-tag a100 --extra-ckpt <bucket_rel_path/best_ms_ssl_uniform_s42.pt> --extra-tag ms_ssl_uniform_s42     # + V2-B runs
  src/.venv/bin/python src/scripts/colab_v2_selective_worker.py --plan-only --gpu-tag l4 # CPU, no installs/GPU/network

Token: env HF_TOKEN (preferred, `colab run --env`), else --hf-token-b64 / --hf-token. Exported only to child processes, redacted (raw
AND b64 form) from every streamed log line and every JSON written (redact()), never written to disk.

Layout on the VM (mirrors the repo so jepa_search.py resolves REPO=/tmp/tiny-rsi and TG_PY=tinygrad-target/.venv/bin/python unchanged):
  /tmp/tiny-rsi/src/               <- bundle: envs/ models/ eval/eval_abstention_curve.py scripts/gpu_guard.py configs/ data/splits.json
                                           runs/phase3/{corpus_360/,ood_transfer_60.json} + 3 checkpoints + reference_tau_5060ti.json
  /tmp/tiny-rsi/src/data/traces.lance <- $BUCKET/traces.lance (ONLY for --selective-q-val: tau_val = quantile over splits.json VAL
                                           rows of the RTX 5060 Ti gpu_id, kernel_hash IN val pushed down into the scan, test_ood rows read = 0)
  /tmp/tiny-rsi/src/.venv          <- controller (CPU torch scoring): Colab python + --system-site-packages if it is 3.12 with torch,
                                           else fresh 3.12 venv + CPU torch 2.14; + pylance pyarrow duckdb lightgbm sklearn scipy lejepa@c293d29
  /tmp/tiny-rsi/tinygrad-target/.venv   <- tinygrad @ d9597fdd7 (pinned + verified), `pip install -e .`, ZERO ML deps (checked)
  /tmp/tiny-rsi/out/                    <- every file streamed to $BUCKET/v2/selective_<gpu_tag>/ right after it is produced
Hygiene: the jepa_search helper holds scripts/gpu_guard.GpuGuard exactly as locally (96 MiB L2 scrub, full grid / allow_test_size=False,
  synchronized CUDA events, median+IQR, clock drift > 3 % => rows invalid, temp > 80 C fail closed, noopt numerical check).
  Colab containers can't enable persistence mode and report host-namespace PIDs, so GPU_GUARD_ALLOW_NO_PERSIST=1 and
  GPU_GUARD_ALLOW_NAMES=python,python3,python3.12 are set (as in colab_phase3_worker.py / colab_v2_tier2_e2e_worker.py), recorded in
  the summary. No nix on Colab: jepa_search.py gets --no-nix.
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
BUNDLE_REL = "v2/selective_bundle"
BUNDLE_NAME = "selective_bundle.tar.gz"
VAL_GPU_ID = "GPU-09046acc-1f65-978a-ea60-bcc39589ef07"     # RTX 5060 Ti (== jepa_search.DEFAULT_5060TI_GPU_ID; tau_val reference GPU)
SM_COUNT = {"a100": 108, "g4": 188, "l4": 58, "h100": 132}
GPU_NAMES = (("H100", "h100"), ("A100", "a100"), ("RTX PRO 6000", "g4"), ("6000", "g4"), ("L4", "l4"), ("T4", "t4"), ("B200", "b200"))
CKPTS = {"jepa_ab2": "runs/phase2/jepa_ab2/best_jepa_ab2.pt",
         "supervised_ab2": "runs/phase2/supervised_ab2/best_supervised_ab2.pt",
         "jepa_ssl_f1_s42": "runs/track_c/g4_f100/sweep/JEPA_SSL_finetune_f1_s42/best_JEPA_SSL_finetune_f1_s42.pt"}
CORPUS_REL = "runs/phase3/corpus_360"            # holds the ASTs of all 60 OOD transfer kernels (same corpus as Phase 3B)
OOD_REL = "runs/phase3/ood_transfer_60.json"
SPLITS_REL = "data/splits.json"
VAL_LANCE_REL = "data/traces.lance"
REF_TAU_REL = "runs/v2/selective_bundle/reference_tau_5060ti.json"
# (run name, checkpoint key, --mode, --top-k, selective (expand_k, q_val) or None). Order = priority.
SUITE_V2A = [("jepa_ab2_enc_k4_sel_expk8_q95", "jepa_ab2", "encoder_score", 4, (8, 0.95)),
             ("jepa_ab2_enc_k4_sel_expk8_q90", "jepa_ab2", "encoder_score", 4, (8, 0.90)),
             ("jepa_ab2_enc_k8_cal", "jepa_ab2", "encoder_score", 8, None),
             ("supervised_ab2_enc_k8_cal", "supervised_ab2", "encoder_score", 8, None),
             ("jepa_ssl_f1_s42_enc_k4_cal", "jepa_ssl_f1_s42", "encoder_score", 4, None),
             ("jepa_ssl_f1_s42_enc_k4_sel_expk8_q90", "jepa_ssl_f1_s42", "encoder_score", 4, (8, 0.90))]
COMMON_FLAGS = ["--horizon", "6", "--beam-width", "4", "--calibrate", "--cal-mode", "similarity", "--sequential-anchor", "--no-nix"]
BUNDLE_FILES = (["envs/__init__.py"] + [f"envs/tinygrad_rsi/{f}" for f in ("__init__.py", "jepa_search.py", "tg_worker.py", "canonicalize.py", "workloads.py")]
                + [f"models/{f}" for f in ("__init__.py", "train.py", "jepa_world_model.py", "graph_encoder.py", "multistep_jepa.py", "dataset.py",
                                           "counterfactual.py", "baselines.py", "ssl_pretrain.py", "eval_modes.py")]
                + ["eval/__init__.py", "eval/eval_abstention_curve.py", "scripts/__init__.py", "scripts/gpu_guard.py",
                   "scripts/colab_v2_selective_worker.py", SPLITS_REL, OOD_REL] + list(CKPTS.values()))
BUNDLE_DIRS = {"configs": "*.toml", CORPUS_REL: "*"}

HERE = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()   # IPython exec (colab run): no __file__
JEPA_LAB = HERE.parent
BUNDLE_DIR = JEPA_LAB / "runs" / "v2" / "selective_bundle"

T0 = time.time()
STATE = {"phase": "init", "progress": ""}
SECRETS: list = []

def add_secret(s):
  if s and len(s) >= 4 and s not in SECRETS: SECRETS.append(s)

def scrub(s: str) -> str:
  for t in sorted(SECRETS, key=len, reverse=True): s = s.replace(t, "***")
  return s

def log(*a):
  print(f"[v2a {time.time() - T0:7.0f}s] {scrub(' '.join(str(x) for x in a))}", flush=True)

def redact(obj):
  return json.loads(scrub(json.dumps(obj, default=str)))

def sha256_file(p) -> str:
  h = hashlib.sha256()
  with open(p, "rb") as f:
    for ch in iter(lambda: f.read(1 << 20), b""): h.update(ch)
  return h.hexdigest()

class StepError(RuntimeError): pass

def sh(cmd, *, env=None, cwd=None, timeout=None, check=True, logfile=None, quiet=False, capture=False):
  """Run cmd (list) in its own process group, stream (redacted) output, kill the whole group on timeout."""
  log("$ " + " ".join(str(c) for c in cmd)[:700])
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
def extra_specs(a) -> list:
  """[(tag, bucket_rel_path)] from repeated --extra-ckpt / --extra-tag (tag defaults to the ckpt stem without 'best_')."""
  cks, tags = a.extra_ckpt or [], a.extra_tag or []
  if len(tags) > len(cks): raise SystemExit("--extra-tag given without a matching --extra-ckpt")
  out = []
  for i, c in enumerate(cks):
    t = tags[i] if i < len(tags) else re.sub(r"^best_", "", Path(c).stem)
    if not re.fullmatch(r"[A-Za-z0-9_.\-]+", t): raise SystemExit(f"bad --extra-tag {t!r}")
    if c.startswith(("hf://", "/")) or ".." in Path(c).parts: raise SystemExit(f"--extra-ckpt must be a bucket-relative path, got {c!r}")
    out.append((t, c.strip("/")))
  return out

def build_runs(a, root: Path, tag: str) -> list:
  """Every jepa_search.py invocation (argv after the python executable), in priority order, after --only filtering."""
  jl, out, work = root / "src", root / "out", root / "work"
  specs = [(n, str(jl / CKPTS[k]), m, kk, sel) for n, k, m, kk, sel in (SUITE_V2A if a.suite == "v2a" else [])]
  for t, rel in extra_specs(a):
    ck = str(jl / "runs" / "v2" / "extra_ckpts" / t / Path(rel).name)
    specs += [(f"{t}_latent_k4_cal", ck, "latent_rollout", 4, None), (f"{t}_encoder_k4_cal", ck, "encoder_score", 4, None)]
  names = [s[0] for s in specs]
  if len(set(names)) != len(names): raise SystemExit(f"duplicate run names: {names}")
  if a.only:
    want = [x.strip() for x in a.only.split(",") if x.strip()]
    bad = [x for x in want if x not in names]
    if bad: raise SystemExit(f"--only: unknown run(s) {bad}; available: {names}")
    specs = [s for s in specs if s[0] in want]
  runs = []
  for name, ck, mode, k, sel in specs:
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
          "beam4_cache_source": f"{a.bucket}/phase3/{tag}/beam4_cache_{tag}.json",
          "val_lance_source": f"{a.bucket}/traces.lance" if any(r["selective"] for r in runs) else None,
          "extra_ckpts": [{"tag": t, "source": f"{a.bucket}/{rel}"} for t, rel in extra_specs(a)],
          "upload_to": f"{a.bucket}/v2/selective_{tag}/",
          "venvs": {"tinygrad": str(root / "tinygrad-target/.venv") + " (zero ML deps, pip install -e)", "controller": str(root / "src/.venv")},
          "guard_relaxations": {"GPU_GUARD_ALLOW_NO_PERSIST": "1", "GPU_GUARD_ALLOW_NAMES": "python,python3,python3.12"},
          "runs": [{**r, "cmd": ["<src/.venv/bin/python>", *r["args"]]} for r in runs],
          "outputs": [r["out_file"] for r in runs] + [f"beam4_cache_{tag}.json", f"colab_summary_selective_{tag}.json"],
          "budget_min": {"total": a.max_wall_min, "upload_reserve": a.upload_reserve_min}}

# ----------------------------------------------------------------------------------------------------------- local bundle
def _ref_tau(src_dir: Path) -> dict:
  """tau_val of the local RTX 5060 Ti selective runs (same ckpt + splits + VAL rows) -> remote parity check of the calibration."""
  ref = {}
  for n, *_ in SUITE_V2A:
    p = src_dir / "runs" / "v2" / "selective_5060ti" / f"search_bench_{n}.json"
    if p.exists():
      d = json.loads(p.read_text()); c = d.get("selective_calibration") or {}
      if c.get("tau_val") is not None:
        ref[n] = {"tau_val": c["tau_val"], "n_val_rows": c.get("n_val_rows"), "n_val_kernels": c.get("n_val_kernels"),
                  "val_kernel_hashes_sha256": c.get("val_kernel_hashes_sha256"), "score_mode": c.get("score_mode"), "q": c.get("q")}
  return ref

def bundle_members(src_dir: Path) -> list:
  files = list(BUNDLE_FILES)
  for d, pat in BUNDLE_DIRS.items(): files += sorted(str(p.relative_to(src_dir)) for p in (src_dir / d).glob(pat) if p.is_file())
  return files

def make_bundle(src_dir: Path, out_dir: Path) -> dict:
  files = bundle_members(src_dir)
  missing = [f for f in files if not (src_dir / f).is_file()]
  if missing: raise StepError(f"bundle: missing files {missing}")
  ood = [k["kernel_hash"] for k in json.loads((src_dir / OOD_REL).read_text())["kernels"]]
  idx = {k["kernel_hash"] for k in json.loads((src_dir / CORPUS_REL / "index.json").read_text())["kernels"]}
  if len(ood) != 60 or any(h not in idx for h in ood): raise StepError("bundle: corpus_360 does not cover all 60 OOD transfer kernels")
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
      data = (src_dir / f).read_bytes(); manifest[f] = hashlib.sha256(data).hexdigest(); add(f"src/{f}", data)
    add(f"src/{REF_TAU_REL}", ref_bytes); manifest[REF_TAU_REL] = hashlib.sha256(ref_bytes).hexdigest()
    mb = json.dumps({"tinygrad_sha": TG_SHA, "files": manifest}, indent=1, sort_keys=True).encode()
    add("src/runs/v2/selective_bundle/bundle_manifest.json", mb)
  tgz = out_dir / BUNDLE_NAME
  # gzip header carries an mtime: zero it so identical inputs -> identical sha256
  raw = bytearray(buf.getvalue()); raw[4:8] = b"\0\0\0\0"; tgz.write_bytes(bytes(raw))
  digest = sha256_file(tgz); Path(str(tgz) + ".sha256").write_text(f"{digest}  {tgz.name}\n")
  (out_dir / "bundle_manifest.json").write_bytes(mb)
  return {"bundle": str(tgz), "sha256": digest, "bytes": tgz.stat().st_size, "n_files": len(manifest), "reference_tau_5060ti": ref}

def push_bundle(info: dict, bucket: str) -> dict:
  hf = shutil.which("hf") or str(Path.home() / ".local" / "bin" / "hf")
  tgz = Path(info["bundle"]); dest = f"{bucket}/{BUNDLE_REL}"
  for f in (tgz, Path(str(tgz) + ".sha256"), tgz.parent / "bundle_manifest.json"):
    subprocess.run([hf, "buckets", "cp", str(f), f"{dest}/{f.name}"], check=True)
  import tempfile
  with tempfile.TemporaryDirectory() as td:     # round-trip verification of what is actually in the bucket
    subprocess.run([hf, "buckets", "cp", f"{dest}/{tgz.name}", f"{td}/b.tgz"], check=True)
    subprocess.run([hf, "buckets", "cp", f"{dest}/{tgz.name}.sha256", f"{td}/b.sha256"], check=True)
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
    try: tf.extractall(root, filter="data")
    except TypeError: tf.extractall(root)
  man = json.loads((root / "src/runs/v2/selective_bundle/bundle_manifest.json").read_text())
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
  r = subprocess.run([str(py), "-c", "import sys,tinygrad;print(sys.version.split()[0])"], capture_output=True, text=True, env=env)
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
  vs_b4 = [k["beam4_best_us"] / k["method_best_us"] for k in ks if k.get("beam4_valid") and k.get("beam4_best_us") and k.get("method_best_us")]
  wtf = [k["wall_time_fraction"] for k in ks if isinstance(k.get("wall_time_fraction"), (int, float))]
  sel, cal = d.get("selective") or {}, d.get("selective_calibration") or {}
  s = {"method": d.get("method"), "role": d.get("role"), "mode": d.get("mode"), "top_k": d.get("top_k"), "calibrated": d.get("calibrated"),
       "model_class": d.get("model_class"), "checkpoint_sha256": d.get("checkpoint_sha256"),
       "kernels": len(ks), "errors": len(d.get("errors", [])), "valid": sum(bool(k.get("valid")) for k in ks),
       "geomean_speedup_vs_heuristic": gm([k.get("speedup_vs_heuristic") for k in ks]), "geomean_speedup_vs_beam4": gm(vs_b4),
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
  ap = argparse.ArgumentParser(description="tiny-rsi V2-A live Selective-JEPA_BEAM Colab worker")
  ap.add_argument("--bucket", default=DEFAULT_BUCKET)
  ap.add_argument("--gpu-tag", default=None, help="l4 | a100 | g4 (default: derived from nvidia-smi name)")
  ap.add_argument("--hf-token", default=None, help="discouraged (prefer `colab run --env HF_TOKEN=...`)"); ap.add_argument("--hf-token-b64", default=None)
  ap.add_argument("--suite", choices=["v2a", "none"], default="v2a", help="v2a = the 6 Selective-JEPA_BEAM runs; none = only --extra-ckpt runs")
  ap.add_argument("--extra-ckpt", action="append", default=None, help="bucket-relative checkpoint path (repeatable): runs <tag>_latent_k4_cal "
                  "(latent_rollout) AND <tag>_encoder_k4_cal (encoder_score)")
  ap.add_argument("--extra-tag", action="append", default=None, help="run-name tag per --extra-ckpt (default: ckpt stem without 'best_')")
  ap.add_argument("--only", default=None, help="comma-separated run names to keep")
  ap.add_argument("--resume", action="store_true", help="pull $BUCKET/v2/selective_<tag>/ first and skip runs whose JSON already exists")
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
  return tok

def main(argv=None) -> int:
  a = build_parser().parse_args(argv)
  tok = get_token(a)
  if a.make_bundle:
    info = make_bundle(JEPA_LAB, Path(a.bundle_dir))
    if a.push: info["push"] = push_bundle(info, a.bucket)
    print(json.dumps(redact(info), indent=1))
    return 0 if (not a.push or info["push"]["verified"]) else 1
  if a.plan_only: print(json.dumps(plan(a, tok), indent=1)); return 0
  if not tok: log("ERROR: no HF token (set HF_TOKEN via `colab run --env`)"); return 2
  extras = extra_specs(a); build_runs(a, Path(a.root), a.gpu_tag or "x")   # validate --only / --extra-* before any work

  root = Path(a.root); jl = root / "src"; out = root / "out"; work = root / "work"
  deadline = T0 + a.max_wall_min * 60; remaining = lambda: deadline - time.time()
  for d in (out, work): d.mkdir(parents=True, exist_ok=True)
  env = dict(os.environ, HF_TOKEN=tok, HF_HUB_DISABLE_PROGRESS_BARS="1", PYTHONUNBUFFERED="1", UV_NO_PROGRESS="1"); env.pop("PYTHONPATH", None)
  summary = {"worker": "colab_v2_selective_worker", "argv": redact(sys.argv), "bucket": a.bucket, "tinygrad_sha": TG_SHA, "suite": a.suite,
             "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "steps": {}, "errors": [], "warnings": [], "ok": False}
  stop = threading.Event(); threading.Thread(target=heartbeat, args=(stop, a.heartbeat_s), daemon=True).start()
  tag, hf = a.gpu_tag, None
  dest = lambda: f"{a.bucket}/v2/selective_{tag}"

  def step(name):
    STATE["phase"] = name; STATE["progress"] = ""; summary["steps"][name] = {"t_start": round(time.time() - T0, 1)}; log(f"== {name}")
    return summary["steps"][name]
  def write_summary():
    if tag: (out / f"colab_summary_selective_{tag}.json").write_text(json.dumps(redact(summary), indent=1, default=str))
    return out / f"colab_summary_selective_{tag}.json"
  def done(rec, **kw): rec.update(kw, t_end=round(time.time() - T0, 1)); write_summary()
  def push_files(*files):
    """Stream individual files to $BUCKET/v2/selective_<tag>/ immediately (the summary is always re-pushed too)."""
    if not (hf and tag): return None
    rcs = {}
    for f in [*files, write_summary()]:
      if Path(f).exists():
        rcs[Path(f).name] = sh([hf, "buckets", "cp", str(f), f"{dest()}/{Path(f).name}"], env=env, check=False, quiet=True, timeout=600)
    log(f"pushed -> {dest()}/ {rcs}"); return rcs
  def sync_all(final=False):
    if not (hf and tag): return None
    write_summary()
    rc = sh([hf, "buckets", "sync", str(out), dest()], env=env, check=False, quiet=True, timeout=max(120.0, a.upload_reserve_min * 60))
    log(f"sync -> {dest()}/ rc={rc}{' (final)' if final else ''}"); return rc

  rc_final = 1
  try:
    r = step("detect_gpu")
    gpu = detect_gpu(); summary["gpu"] = gpu
    tag = (tag or tag_from_name(gpu["name"])).lower(); summary["gpu_tag"] = tag
    summary["gpu_tag_matches_name"] = tag_from_name(gpu["name"]) == tag
    if not summary["gpu_tag_matches_name"]: summary["warnings"].append(f"--gpu-tag {tag} != nvidia-smi name {gpu['name']!r}")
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
    jv = provision_jepa(root, uv, env)
    for t, rel in extras:
      dst = jl / "runs" / "v2" / "extra_ckpts" / t / Path(rel).name; dst.parent.mkdir(parents=True, exist_ok=True)
      sh([hf, "buckets", "cp", f"{a.bucket}/{rel}", str(dst)], env=env, quiet=True)
    ck_used = {x["name"]: x["checkpoint"] for x in runs}
    ck_unique = {Path(p).stem: p for p in dict.fromkeys(ck_used.values())}
    ck = smoke_checkpoints(jv["python"], jl, env, ck_unique)
    if not ck["ok"]:
      log("checkpoint smoke test failed with system torch -> fresh 3.12 venv + CPU torch 2.14"); log(ck["error"][-600:])
      jv = provision_jepa(root, uv, env, force_fresh=True); ck = smoke_checkpoints(jv["python"], jl, env, ck_unique)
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
      sh([hf, "buckets", "sync", dest(), str(out)], env=env, check=False, quiet=True, timeout=600)
      log(f"resume: existing={[p.name for p in sorted(out.glob('*.json'))]}")
    cache = out / f"beam4_cache_{tag}.json"
    src = f"{a.bucket}/phase3/{tag}/beam4_cache_{tag}.json"
    if not cache.exists():
      rc = sh([hf, "buckets", "cp", src, str(cache)], env=env, check=False, quiet=True, timeout=600)
      if rc != 0 or not cache.exists():
        cache.write_text("{}"); summary["warnings"].append(f"no BEAM=4 cache at {src}: BEAM=4 will be measured LIVE (first run pays it)")
    cov = beam4_coverage(cache, ks); r["beam4_cache"] = {"source": src, "at_start": cov}
    log(f"BEAM=4 cache {src}: {cov.get('covered')}/{cov.get('of')} OOD kernels covered (valid {cov.get('valid')})")
    if cov.get("covered", 0) < len(ks): summary["warnings"].append(f"BEAM=4 cache covers {cov.get('covered')}/{len(ks)}: missing measured live")
    if any(x["selective"] for x in runs):
      vl = jl / VAL_LANCE_REL
      if not vl.exists(): sh([hf, "buckets", "sync", f"{a.bucket}/traces.lance", str(vl)], env=env, quiet=True, timeout=1800)
      r["val_lance"] = {"source": f"{a.bucket}/traces.lance", "path": str(vl),
                        "bytes": sum(f.stat().st_size for f in vl.rglob("*") if f.is_file())}
    ref_p = jl / REF_TAU_REL; ref_tau = json.loads(ref_p.read_text()) if ref_p.exists() else {}
    done(r)

    r = step("guard_and_gpuinfo")
    rc, o = sh([jpy, "scripts/gpu_guard.py", "--check"], env=run_env, cwd=str(jl), capture=True, quiet=True, check=False)
    try: r["guard_check"] = {"rc": rc, **{k: v for k, v in json.loads(o).items() if k in ("ok", "problems", "relaxed", "gpu", "foreign_compute_apps")}}
    except Exception: r["guard_check"] = {"rc": rc, "raw": o[-800:]}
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

    r = step("selective_runs"); recs_runs = []; r["runs"] = recs_runs
    def tau_check(rec):
      tp = (rec.get("summary") or {}).get("tau_parity_vs_5060ti")
      if tp and not tp["match_1e-4"]: summary["warnings"].append(f"{rec['name']}: tau_val {tp['remote_tau_val']} != local 5060Ti {tp['local_tau_val']}")
    for spec in runs:
      fname = spec["out_file"]; fp = out / fname; lf = out / f"{fname}.log"
      if a.resume and fp.exists():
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
        try: rec["summary"] = summarize_search(fp, ref_tau)
        except Exception as e: rec["summary_error"] = f"{type(e).__name__}: {e}"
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
    try: sync_all(final=True)
    except Exception as e: log(f"final sync failed: {e}")
    stop.set(); log(f"done ok={summary['ok']} errors={summary['errors']} warnings={summary['warnings']} -> {a.bucket}/v2/selective_{tag}/")
  return rc_final

if __name__ == "__main__":
  _rc = main()
  if _rc: raise SystemExit(_rc)   # inside the Colab kernel a SystemExit(0) is noise; only raise on failure
