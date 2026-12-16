#!/usr/bin/env python3
"""Phase 3 remote worker (Worker 5B): Cross-GPU trace harvest (3A) + 2-shot counterfactual transfer benchmark (3B) on a Colab VM.

Self-contained (stdlib only at top level): `colab run` uploads ONLY this file and exec()s it inside the remote IPython kernel
with sys.argv set, so everything else (code, corpus_360, ood_transfer_60, AB2 checkpoints) comes from the private bucket:

  colab run --gpu A100 --high-mem -s <session> --timeout 1800 --env HF_TOKEN=<tok> \
      src/scripts/colab_phase3_worker.py --bucket $TINY_RSI_HF_BUCKET --gpu-tag a100 \
      --harvest-kernels 360 --transfer-kernels 60
  (normally launched by src/scripts/colab_burst.sh, which also scrubs the token from colab-cli's local history.)

Token: env HF_TOKEN (preferred, via `colab run --env`), else --hf-token-b64 / --hf-token. It is exported only to child
processes as HF_TOKEN, redacted from every streamed log line, and never written to any output file.

Layout on the VM (mirrors the repo so harvester.py / jepa_search.py resolve REPO = /tmp/tiny-rsi unchanged):
  /tmp/tiny-rsi/src/                 <- phase3_bundle.tar.gz (configs envs models eval scripts data/splits.json runs/...)
  /tmp/tiny-rsi/src/.venv            <- Colab python + --system-site-packages (reuses Colab's torch; controller is CPU-only)
                                             + pylance pyarrow duckdb lightgbm scikit-learn scipy huggingface-hub lejepa@c293d291
                                             (fallback: fresh 3.12 venv + CPU torch>=2.14 if the system torch can't load the ckpts)
  /tmp/tiny-rsi/tinygrad-target/.venv     <- tinygrad @ pinned SHA, `pip install -e .`, ZERO ML deps (checked: no torch/numpy)
  /tmp/tiny-rsi/out/                      <- everything uploaded to $BUCKET/phase3/<gpu_tag>/
Hygiene: tg_worker / jepa_search helpers hold scripts/gpu_guard.GpuGuard exactly as locally (96 MiB L2 scrub, full grid,
  synchronized CUDA events, median+IQR, clock drift > 3 % => invalid, temp > 80 C fail closed). Colab containers can't enable
  persistence mode, so the opt-in GPU_GUARD_ALLOW_NO_PERSIST=1 is set ONLY here (recorded in colab_summary); likewise
  GPU_GUARD_ALLOW_NAMES only if a probe shows nvidia-smi reporting host-namespace PIDs for our own CUDA context.
No nix on Colab: IN_NIX_SHELL/CUDA_PATH are set so harvester.py runs tg_worker directly; jepa_search.py gets --no-nix.
"""
import argparse, base64, hashlib, json, math, os, re, shutil, signal, statistics, subprocess, sys, tarfile, threading, time
from pathlib import Path

TG_REPO = "https://github.com/tinygrad/tinygrad.git"
TG_SHA = "d9597fdd7bdf485cd24957164503076a3d83be30"
LEJEPA = "lejepa @ git+https://github.com/galilai-group/lejepa.git@c293d291ca87cd4fddee9d3fffe4e914c7272052"
JEPA_DEPS = [("numpy", "numpy"), ("pylance", "lance"), ("pyarrow", "pyarrow"), ("duckdb", "duckdb"), ("lightgbm", "lightgbm"),
             ("scikit-learn", "sklearn"), ("scipy", "scipy"), ("huggingface_hub>=2.7", "huggingface_hub"), ("loguru", "loguru"),
             ("pytest", "pytest")]
CKPTS = {"jepa_ab2": "runs/phase2/jepa_ab2/best_jepa_ab2.pt", "supervised_ab2": "runs/phase2/supervised_ab2/best_supervised_ab2.pt"}
# Phase 3B runs, most important first (the first run measures BEAM=4 and fills beam4_cache_<tag>.json for the rest)
TRANSFER_RUNS = [("jepa_ab2", "encoder_score", "jepa_ab2_encoder_k4", True), ("jepa_ab2", "latent_rollout", "jepa_ab2_latent_k4", True),
                 ("supervised_ab2", "encoder_score", "supervised_ab2_encoder_k4", True),
                 ("jepa_ab2", "encoder_score", "jepa_ab2_encoder_k4", False), ("jepa_ab2", "latent_rollout", "jepa_ab2_latent_k4", False)]

T0 = time.time()
STATE = {"phase": "init", "progress": ""}
SECRETS: list = []

def log(*a):
  msg = " ".join(str(x) for x in a)
  for s in SECRETS: msg = msg.replace(s, "***")
  print(f"[p3 {time.time() - T0:7.0f}s] {msg}", flush=True)

def redact(obj):
  s = json.dumps(obj, default=str)
  for t in SECRETS: s = s.replace(t, "***")
  return json.loads(s)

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
  while not stop.wait(every):
    log(f"heartbeat phase={STATE['phase']} {STATE['progress']}")

# ----------------------------------------------------------------------------------------------------------- hardware
def detect_gpu() -> dict:
  q = "name,uuid,memory.total,compute_cap,persistence_mode,driver_version,clocks.max.graphics,clocks.max.memory,power.limit,temperature.gpu"
  r = subprocess.run(["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=60)
  if r.returncode != 0: raise StepError(f"nvidia-smi failed: {r.stderr or r.stdout}")
  vals = [v.strip() for v in r.stdout.strip().splitlines()[0].split(",")]
  info = dict(zip(q.split(","), vals)); info["n_gpus"] = len(r.stdout.strip().splitlines())
  smi = subprocess.run(["nvidia-smi"], capture_output=True, text=True).stdout
  m = re.search(r"CUDA Version:\s*([\d.]+)", smi); info["driver_cuda_version"] = m.group(1) if m else None
  return info

def probe_torch_sm_and_pidns(py: str) -> dict:
  """System torch (if any): SM count + whether nvidia-smi reports our own CUDA context PID (container PID namespace probe)."""
  code = ("import json,os,subprocess,torch\n"
          "p=torch.cuda.get_device_properties(0); x=torch.ones(1,device='cuda'); torch.cuda.synchronize()\n"
          "o=subprocess.run(['nvidia-smi','--query-compute-apps=pid,process_name','--format=csv,noheader'],capture_output=True,text=True).stdout\n"
          "pids=[int(l.split(',')[0]) for l in o.strip().splitlines() if l.strip()]\n"
          "print(json.dumps({'sm_count':p.multi_processor_count,'torch':torch.__version__,'torch_cuda':torch.version.cuda,"
          "'cc':f'{p.major}.{p.minor}','total_mem':p.total_memory,'my_pid':os.getpid(),'smi_pids':pids}))")
  r = subprocess.run([py, "-c", code], capture_output=True, text=True, timeout=300)
  try: return json.loads(r.stdout.strip().splitlines()[-1])
  except Exception: return {"error": (r.stderr or r.stdout)[-500:]}

def tag_from_name(name: str) -> str:
  n = name.upper()
  for k, t in (("H100", "h100"), ("A100", "a100"), ("L4", "l4"), ("T4", "t4"), ("RTX PRO 6000", "g4"), ("6000", "g4"), ("B200", "b200")):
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
  tgz = root / "phase3_bundle.tar.gz"
  sh([hf, "buckets", "cp", f"{bucket}/phase3/phase3_bundle.tar.gz", str(tgz)], env=env, quiet=True)
  sh([hf, "buckets", "cp", f"{bucket}/phase3/phase3_bundle.tar.gz.sha256", str(tgz) + ".sha256"], env=env, quiet=True)
  want = Path(str(tgz) + ".sha256").read_text().split()[0]
  got = hashlib.sha256(tgz.read_bytes()).hexdigest()
  if want != got: raise StepError(f"bundle sha256 mismatch {got} != {want}")
  with tarfile.open(tgz) as tf:
    try: tf.extractall(root, filter="data")
    except TypeError: tf.extractall(root)
  return {"bundle_sha256": got, "bundle_bytes": tgz.stat().st_size}

def provision_tinygrad(root: Path, uv: str, env) -> dict:
  tg = root / "tinygrad-target"
  if not (tg / ".git").exists():
    sh(["git", "clone", "-q", "--filter=blob:none", TG_REPO, str(tg)], env=env)
  sh(["git", "-C", str(tg), "checkout", "-q", TG_SHA], env=env)
  head = subprocess.run(["git", "-C", str(tg), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
  if head != TG_SHA: raise StepError(f"tinygrad HEAD {head} != pinned {TG_SHA}")
  py = tg / ".venv" / "bin" / "python"
  if not py.exists():
    sh([uv, "venv", "-q", "--python", "3.12", str(tg / ".venv")], env=env)
  sh([uv, "pip", "install", "-q", "--python", str(py), "-e", str(tg)], env=env)
  rc, frz = sh([uv, "pip", "freeze", "--python", str(py)], env=env, capture=True, quiet=True)
  pkgs = [l.split("==")[0].split(" @ ")[0].strip().lower() for l in frz.splitlines() if l.strip()]
  bad = [p for p in pkgs if p in ("torch", "numpy", "jax", "tensorflow", "lejepa")]
  if bad: raise StepError(f"tinygrad-target venv must have zero ML deps, found {bad}")
  ver = subprocess.run([str(py), "-c", "import sys,tinygrad;print(sys.version.split()[0])"], capture_output=True, text=True, env=env)
  return {"python": str(py), "head": head, "packages": pkgs, "python_version": ver.stdout.strip()}

def _importable(py: str, mod: str, env) -> bool:
  return subprocess.run([py, "-c", f"import {mod}"], capture_output=True, env=env).returncode == 0

def provision_jepa(root: Path, uv: str, env, force_fresh: bool = False) -> dict:
  jv = root / "src" / ".venv"; py = str(jv / "bin" / "python")
  sys_torch = (not force_fresh and sys.version_info[:2] == (3, 12) and _importable(sys.executable, "torch", env))
  if jv.exists(): shutil.rmtree(jv)
  if sys_torch:
    sh([uv, "venv", "-q", "--system-site-packages", "--python", sys.executable, str(jv)], env=env)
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

def smoke_checkpoints(py: str, jl: Path, env) -> dict:
  code = ("import os,sys,json;os.environ['CUDA_VISIBLE_DEVICES']='';sys.path.insert(0,'.');sys.path.insert(0,'envs/tinygrad_rsi')\n"
          "from jepa_search import load_checkpoint\nout={}\n"
          f"for k,p in {json.dumps(CKPTS)}.items():\n  m,s,c=load_checkpoint(__import__('pathlib').Path(p)); out[k]=type(m).__name__\n"
          "print(json.dumps(out))")
  rc, o = sh([py, "-c", code], env=env, cwd=str(jl), capture=True, quiet=True, check=False)
  if rc != 0: return {"ok": False, "error": o[-1500:]}
  return {"ok": True, "models": json.loads(o.strip().splitlines()[-1])}

# ----------------------------------------------------------------------------------------------------------- results
def summarize_search(p: Path) -> dict:
  d = json.loads(p.read_text()); ks = d.get("kernels", [])
  def gm(xs):
    xs = [x for x in xs if isinstance(x, (int, float)) and x > 0 and math.isfinite(x)]
    return math.exp(sum(math.log(x) for x in xs) / len(xs)) if xs else None
  vs_b4 = [k["beam4_best_us"] / k["method_best_us"] for k in ks if k.get("beam4_valid") and k.get("beam4_best_us") and k.get("method_best_us")]
  wtf = [k["wall_time_fraction"] for k in ks if isinstance(k.get("wall_time_fraction"), (int, float))]
  return {"method": d.get("method"), "role": d.get("role"), "mode": d.get("mode"), "calibrated": d.get("calibrated"),
          "kernels": len(ks), "errors": len(d.get("errors", [])), "valid": sum(bool(k.get("valid")) for k in ks),
          "geomean_speedup_vs_heuristic": gm([k.get("speedup_vs_heuristic") for k in ks]),
          "geomean_speedup_vs_beam4": gm(vs_b4), "median_wall_time_fraction": statistics.median(wtf) if wtf else None,
          "fallback_heuristic": sum(bool(k.get("fallback_heuristic")) for k in ks)}

def lance_stats(py: str, uri: Path, env) -> dict:
  if not uri.exists(): return {"exists": False}
  code = (f"import lance,json,pyarrow.compute as pc;d=lance.dataset({str(uri)!r});"
          "t=d.to_table(columns=['kernel_hash','gpu_id','gpu_spec','valid','tc_used','backend_mode']);"
          "print(json.dumps({'rows':t.num_rows,'kernels':len(set(t.column('kernel_hash').to_pylist())),"
          "'valid':int(pc.sum(t.column('valid')).as_py() or 0),'tc_used':int(pc.sum(t.column('tc_used')).as_py() or 0),"
          "'gpu_ids':sorted(set(t.column('gpu_id').to_pylist())),'backend_modes':sorted(set(t.column('backend_mode').to_pylist())),"
          "'gpu_spec':t.column('gpu_spec')[0].as_py() if t.num_rows else None,'version':d.version}))")
  rc, o = sh([py, "-c", code], env=env, capture=True, quiet=True, check=False)
  try: return {"exists": True, **json.loads(o.strip().splitlines()[-1])}
  except Exception: return {"exists": True, "error": o[-800:]}

# ----------------------------------------------------------------------------------------------------------- main
def main(argv=None) -> int:
  ap = argparse.ArgumentParser(description="tiny-rsi Phase 3 Colab worker")
  ap.add_argument("--bucket", default=os.environ.get("TINY_RSI_HF_BUCKET", "hf://buckets/your-org/tiny-rsi-traces"))
  ap.add_argument("--gpu-tag", default=None, help="a100 | g4 | h100 (default: derived from nvidia-smi name)")
  ap.add_argument("--hf-token", default=None, help="discouraged (prefer `colab run --env HF_TOKEN=...`)")
  ap.add_argument("--hf-token-b64", default=None)
  ap.add_argument("--harvest-kernels", type=int, default=360); ap.add_argument("--transfer-kernels", type=int, default=60)
  ap.add_argument("--beam", type=int, default=4); ap.add_argument("--steps", type=int, default=4)
  ap.add_argument("--max-cands-per-step", type=int, default=12); ap.add_argument("--workers", type=int, default=0, help="0 = cpu_count-2")
  ap.add_argument("--max-wall-min", type=float, default=330, help="hard budget for the whole job (uploads included)")
  ap.add_argument("--harvest-max-min", type=float, default=170, help="cap for Phase 3A (partial Lance is kept + uploaded)")
  ap.add_argument("--upload-reserve-min", type=float, default=8)
  ap.add_argument("--skip-harvest", action="store_true"); ap.add_argument("--skip-transfer", action="store_true")
  ap.add_argument("--resume-transfer", action="store_true", help="sync existing phase3/<tag>/ first and skip already-completed transfer JSONs")
  ap.add_argument("--root", default="/tmp/tiny-rsi"); ap.add_argument("--heartbeat-s", type=float, default=60)
  ap.add_argument("--plan-only", action="store_true", help="print the resolved plan and exit (no installs, no GPU, no network)")
  a = ap.parse_args(argv)

  tok = os.environ.get("HF_TOKEN") or (base64.b64decode(a.hf_token_b64).decode().strip() if a.hf_token_b64 else None) or a.hf_token
  if tok: SECRETS.append(tok)
  argv_red = redact(sys.argv)
  root = Path(a.root); jl = root / "src"; out = root / "out"; work = root / "work"
  deadline = T0 + a.max_wall_min * 60
  remaining = lambda: deadline - time.time()
  summary = {"worker": "colab_phase3_worker", "argv": argv_red, "bucket": a.bucket, "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
             "tinygrad_sha": TG_SHA, "steps": {}, "errors": [], "ok": False}
  if a.plan_only:
    print(json.dumps({"plan_only": True, "argv": argv_red, "token_present": bool(tok), "root": str(root),
                      "transfer_runs": [f"search_bench_{m}_{'cal' if c else 'nocal'}.json" for _, _, m, c in TRANSFER_RUNS],
                      "harvest": {"beam": a.beam, "steps": a.steps, "max_cands_per_step": a.max_cands_per_step, "kernels": a.harvest_kernels},
                      "budget_min": {"total": a.max_wall_min, "harvest": a.harvest_max_min, "upload_reserve": a.upload_reserve_min}}, indent=1))
    return 0
  if not tok: log("ERROR: no HF token (set HF_TOKEN via `colab run --env`)"); return 2
  for d in (out, work): d.mkdir(parents=True, exist_ok=True)
  env = dict(os.environ, HF_TOKEN=tok, HF_HUB_DISABLE_PROGRESS_BARS="1", PYTHONUNBUFFERED="1", UV_NO_PROGRESS="1")
  stop = threading.Event(); threading.Thread(target=heartbeat, args=(stop, a.heartbeat_s), daemon=True).start()
  tag, hf = a.gpu_tag, None

  def step(name):
    STATE["phase"] = name; STATE["progress"] = ""; summary["steps"][name] = {"t_start": round(time.time() - T0, 1)}; log(f"== {name}")
    return summary["steps"][name]
  def done(rec, **kw): rec.update(kw, t_end=round(time.time() - T0, 1)); write_summary()
  def write_summary():
    if tag:
      sname = f"colab_summary_{tag}_harvest.json" if a.skip_transfer else f"colab_summary_{tag}.json"
      (out / sname).write_text(json.dumps(redact(summary), indent=1, default=str))
  def upload(final=False):
    if not (hf and tag): return
    write_summary()
    rc = sh([hf, "buckets", "sync", str(out), f"{a.bucket}/phase3/{tag}"], env=env, check=False, quiet=True,
            timeout=max(120.0, a.upload_reserve_min * 60))
    log(f"upload -> {a.bucket}/phase3/{tag}/ rc={rc}{' (final)' if final else ''}")
    return rc

  rc_final = 1
  try:
    r = step("detect_gpu")
    gpu = detect_gpu(); summary["gpu"] = gpu
    tag = (tag or tag_from_name(gpu["name"])).lower()
    summary["gpu_tag"] = tag; summary["gpu_tag_matches_name"] = tag_from_name(gpu["name"]) == tag
    import multiprocessing as _mp
    summary["host"] = {"cpu_count": os.cpu_count(), "python": sys.version.split()[0],
                       "mem_gb": round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30, 1)}
    log(f"GPU: {gpu['name']} cc={gpu['compute_cap']} mem={gpu['memory.total']}MiB persist={gpu['persistence_mode']} "
        f"driver={gpu['driver_version']} (CUDA {gpu['driver_cuda_version']}) tag={tag} cpus={os.cpu_count()}")
    probe = probe_torch_sm_and_pidns(sys.executable) if _importable(sys.executable, "torch", env) else {"error": "no system torch"}
    summary["gpu"]["sm_count"] = probe.get("sm_count"); summary["system_torch_probe"] = probe
    log(f"SMs={probe.get('sm_count')} system torch={probe.get('torch')} (cuda {probe.get('torch_cuda')})")
    guard_env = {}
    if gpu["persistence_mode"] != "Enabled": guard_env["GPU_GUARD_ALLOW_NO_PERSIST"] = "1"
    if probe.get("smi_pids") and probe.get("my_pid") not in probe["smi_pids"]:
      guard_env["GPU_GUARD_ALLOW_NAMES"] = "python,python3,python3.12"   # container reports host PIDs for our own contexts
    summary["guard_relaxations"] = guard_env
    done(r)

    r = step("provision")
    tools = ensure_base_tools(env); uv = tools["uv_path"]
    hf = provision_hf(root, uv, env)
    bundle = fetch_bundle(hf, a.bucket, root, env)
    tgv = provision_tinygrad(root, uv, env)
    jv = provision_jepa(root, uv, env)
    ck = smoke_checkpoints(jv["python"], jl, env)
    if not ck["ok"]:
      log("checkpoint smoke test failed with system torch -> fresh 3.12 venv + CPU torch 2.14"); log(ck["error"][-600:])
      jv = provision_jepa(root, uv, env, force_fresh=True); ck = smoke_checkpoints(jv["python"], jl, env)
      if not ck["ok"]: raise StepError("checkpoint load failed: " + ck["error"][-600:])
    done(r, tools=tools, bundle=bundle, tinygrad_venv=tgv, jepa_venv=jv, checkpoints=ck)

    cuda_path = next((p for p in ("/usr/local/cuda", "/opt/cuda") if Path(p).exists()), "/usr/local/cuda")
    run_env = dict(env, **guard_env, IN_NIX_SHELL="colab-ubuntu", CUDA_PATH=cuda_path, CC="clang", OMP_NUM_THREADS="4",
                   LD_LIBRARY_PATH=":".join(x for x in ["/usr/lib64-nvidia", f"{cuda_path}/lib64", env.get("LD_LIBRARY_PATH", "")] if x))
    run_env.pop("CUDA_VISIBLE_DEVICES", None)
    jpy, tpy = jv["python"], tgv["python"]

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
    log(f"tinygrad: renderer={ginfo['info'].get('renderer')} gpu_spec={ginfo['gpu_spec']}")
    done(r)

    if not a.skip_transfer:
      r = step("phase3b_transfer")
      if a.resume_transfer and hf and tag:
        sh([hf, "buckets", "sync", f"{a.bucket}/phase3/{tag}", str(out)], env=env, check=False, quiet=True, timeout=600)
        log(f"resumed phase3/{tag}: existing={[p.name for p in sorted(out.glob('*.json'))]}")
      ood = json.loads((jl / "runs/phase3/ood_transfer_60.json").read_text())
      ks = [k["kernel_hash"] for k in ood["kernels"]][: a.transfer_kernels]
      kfile = work / f"transfer_kernels_{len(ks)}.json"; kfile.write_text(json.dumps(ks))
      runs = []
      for ck_key, mode, method, cal in TRANSFER_RUNS:
        left = remaining() - a.upload_reserve_min * 60
        fname = f"search_bench_{method}_{'cal' if cal else 'nocal'}.json"
        if a.resume_transfer and (out / fname).exists():
          rec = {"file": fname, "resumed": True, "summary": summarize_search(out / fname)}
          runs.append(rec); log(f"skip existing {fname}: {json.dumps(rec['summary'])[:300]}"); continue
        if left < 240: runs.append({"file": fname, "skipped": "budget"}); continue
        STATE["progress"] = fname
        cmd = [jpy, "envs/tinygrad_rsi/jepa_search.py", "--checkpoint", str(jl / CKPTS[ck_key]), "--corpus", str(jl / "runs/phase3/corpus_360"),
               "--kernels", str(kfile), "--mode", mode, "--top-k", "4", "--horizon", "6", "--beam-width", "4",
               "--calibrate" if cal else "--no-calibrate", "--cal-mode", "similarity", "--sequential-anchor", "--splits", str(jl / "data/splits.json"),
               "--method", method, "--out-dir", str(out), "--out-file", fname, "--beam4-cache", str(out / f"beam4_cache_{tag}.json"), "--no-nix"]
        t = time.time()
        rc = sh(cmd, env=run_env, cwd=str(jl), timeout=left, check=False, logfile=str(work / f"{fname}.log"))
        rec = {"file": fname, "returncode": rc, "wall_s": round(time.time() - t, 1), "timed_out": rc == -9}
        if (out / fname).exists(): rec["summary"] = summarize_search(out / fname)
        else: summary["errors"].append(f"{fname}: no output (rc={rc})")
        runs.append(rec); log(json.dumps(rec.get("summary", rec))[:400])
        r["runs"] = runs; write_summary(); upload()
      done(r, runs=runs, n_kernels=len(ks))

    if not a.skip_harvest:
      r = step("phase3a_harvest")
      # Put the 5 multi-minute monster kernels last and checkpoint-upload in resumable chunks so a network blip never loses progress.
      idx_p = jl / "runs/phase3/corpus_360/index.json"
      idx_obj = json.loads(idx_p.read_text())
      slow_prefixes = ("2b9f96f10d", "b7c42757f3", "2b51927e73", "9947e010b9", "07c108d7b7")
      ks_all = idx_obj["kernels"]
      fast_ks = [k for k in ks_all if not k["kernel_hash"].startswith(slow_prefixes)]
      slow_ks = [k for k in ks_all if k["kernel_hash"].startswith(slow_prefixes)]
      idx_obj["kernels"] = fast_ks + slow_ks
      idx_p.write_text(json.dumps(idx_obj))
      log(f"ordered corpus_360 fast-first: {len(fast_ks)} normal + {len(slow_ks)} heavy tail")
      lance_out = out / f"traces_{tag}.lance"; stream = work / f"harvest_stream_{tag}.jsonl"
      if a.skip_transfer and hf and not lance_out.exists():
        sh([hf, "buckets", "sync", f"{a.bucket}/phase3/{tag}/traces_{tag}.lance", str(lance_out)], env=env, check=False, quiet=True, timeout=600)
        log(f"pulled existing remote lance for resume: {lance_stats(jpy, lance_out, run_env)}")
      workers = a.workers or max(1, (os.cpu_count() or 4) - 2)
      target_n = min(a.harvest_kernels, len(idx_obj["kernels"]))
      n_fast = min(len(fast_ks), target_n)
      n_slow = max(0, target_n - n_fast)
      chunks = []
      rem_f = n_fast
      while rem_f > 0:
        c = min(120, rem_f); chunks.append(c); rem_f -= c
      if n_slow > 0: chunks.append(n_slow)
      rc = 0; done_so_far = 0
      for ci, c_n in enumerate(chunks):
        budget = min(a.harvest_max_min * 60, remaining() - a.upload_reserve_min * 60)
        if budget < 180: log(f"budget low ({budget:.0f}s) before chunk {ci+1}/{len(chunks)}; stopping harvest cleanly"); break
        cmd = [jpy, "envs/tinygrad_rsi/harvester.py", "--corpus", str(jl / "runs/phase3/corpus_360"), "--out", str(lance_out), "--backend", "cuda",
               "--beam-width", a.beam, "--max-steps", a.steps, "--max-cands-per-step", a.max_cands_per_step, "--padto",
               "--workers", workers, "--summary", str(out / f"harvest_summary_{tag}.json"), "--keep-jsonl", str(stream), "--lock-timeout", "300",
               "--max-kernels", str(c_n)]
        # harvester.py auto-resumes via existing_kernel_hashes(out) when lance_out exists
        stop_prog = threading.Event()
        def prog(base_done=done_so_far, tgt=target_n):
          while not stop_prog.wait(30):
            try:
              n = sum(1 for l in open(stream) if '"type": "kernel_done"' in l)
              STATE["progress"] = f"chunk={ci+1}/{len(chunks)} kernels_done={base_done + n}/{tgt}"
            except OSError: pass
        threading.Thread(target=prog, daemon=True).start()
        rc = sh(cmd, env=run_env, cwd=str(jl), timeout=budget, check=False, logfile=str(work / "harvest.log"))
        stop_prog.set()
        done_so_far += c_n
        hs = out / f"harvest_summary_{tag}.json"
        hsum = json.loads(hs.read_text()) if hs.exists() else None
        r["lance"] = lance_stats(jpy, lance_out, run_env)
        log(f"chunk {ci+1}/{len(chunks)} (+{c_n} -> {done_so_far}/{target_n}) done rc={rc} lance={r['lance']}")
        upload()
        if rc != 0: break
      milestones = chunks
      hs = out / f"harvest_summary_{tag}.json"
      hsum = json.loads(hs.read_text()) if hs.exists() else None
      done(r, returncode=rc, timed_out=rc == -9, workers=workers, milestones=milestones,
           harvest_summary={k: (hsum or {}).get(k) for k in ("kernels_done", "rows_written", "transitions", "valid_rate", "throughput_transitions_per_s",
                                                             "wall_s", "clock_drift_rejections", "heuristic_not_ok", "tc_used_rows", "op_counts",
                                                             "invalid_reasons", "guard", "guard_error", "gpu_spec", "gpu_info")} if hsum else None,
           lance=lance_stats(jpy, lance_out, run_env))
      wl = (hsum or {}).get("worker_log")
      if wl and Path(wl).exists(): shutil.copy(wl, out / f"harvest_worker_{tag}.log")
      if rc != 0: summary["errors"].append(f"harvest rc={rc}")
      upload()
    summary["ok"] = not summary["errors"]
    rc_final = 0 if summary["ok"] else 1
  except Exception as e:
    import traceback
    summary["errors"].append(f"{type(e).__name__}: {e}"); summary["traceback"] = traceback.format_exc()[-3000:]
    log(f"FAILED: {type(e).__name__}: {e}")
  finally:
    summary["wall_s"] = round(time.time() - T0, 1); summary["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    for f in ("harvest.log",):
      if (work / f).exists(): shutil.copy(work / f, out / f"{Path(f).stem}_{tag}.log")
    for f in work.glob("search_bench_*.log"): shutil.copy(f, out / f.name)
    try: upload(final=True)
    except Exception as e: log(f"final upload failed: {e}")
    stop.set()
    log(f"done ok={summary['ok']} errors={summary['errors']} -> {a.bucket}/phase3/{tag}/")
  return rc_final

if __name__ == "__main__":
  _rc = main()
  if _rc: raise SystemExit(_rc)   # (inside the Colab kernel a SystemExit(0) is noise; only raise on failure)
