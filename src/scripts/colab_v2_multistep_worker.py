#!/usr/bin/env python3
"""V2-B remote worker: GraphJEPA-V2-MultiStep (models/multistep_jepa.py) 3-seed sweep + ablations on Colab G4 / A100.

Self-contained (stdlib only at top level): `colab run` uploads ONLY this file; code + data come from the private bucket
  $BUCKET/track_c/track_c_bundle.tar.gz (+ .sha256)   src/{configs,envs,models,eval,scripts} + data/{splits.json,traces.lance}
  $BUCKET/v2/v2_code_bundle.tar.gz (+ .sha256)        overlay: src/models/*.py (incl. multistep_jepa.py) + configs + this worker
  $BUCKET/track_c/l4_v1/ssl/ssl_backbone.pt           pure-SSL LeJEPA backbone (--init-ssl)
Results: per run synced to $BUCKET/v2/multistep/<run_tag>/<tag>/ as soon as the run finishes; aggregate in
  $BUCKET/v2/multistep/<run_tag>/v2_multistep_summary.json (median + IQR over seeds 42/43/44 per eval mode x split).

  python src/scripts/colab_v2_multistep_worker.py --make-code-bundle /tmp/v2_code_bundle.tar.gz   # local: build the overlay
      hf buckets cp /tmp/v2_code_bundle.tar.gz{,.sha256} $TINY_RSI_HF_BUCKET/v2/
  colab run --gpu A100 --high-mem -s v2b --timeout 36000 --env HF_TOKEN=<tok> src/scripts/colab_v2_multistep_worker.py \
      --run-tag a100_v2b --parallel 3
  python src/scripts/colab_v2_multistep_worker.py --plan-only        # JSON plan, no network / GPU / provisioning

Runs: main = init=ssl x seeds (42, 43, 44) x horizon_weights=uniform; ablations (seed 42): init=scratch, horizon_weights=upweight.
Selection inside each run: VAL open-loop latent_rollout regret (H1..4) only; test_ood only in the final eval of the best checkpoint.
Token: env HF_TOKEN (or --hf-token-b64 / --hf-token); passed only to children, redacted from every log line, never written.
Training is not a timing measurement -> no GpuGuard (--no-gpu-guard); runs share the GPU with --parallel concurrent processes.
"""
import argparse, base64, hashlib, io, json, os, shutil, signal, statistics, subprocess, sys, tarfile, threading, time
from pathlib import Path

LEJEPA = "lejepa @ git+https://github.com/galilai-group/lejepa.git@c293d291ca87cd4fddee9d3fffe4e914c7272052"
JEPA_DEPS = [("numpy", "numpy"), ("pylance", "lance"), ("pyarrow", "pyarrow"), ("duckdb", "duckdb"), ("lightgbm", "lightgbm"),
             ("scikit-learn", "sklearn"), ("scipy", "scipy"), ("huggingface_hub>=2.7", "huggingface_hub"), ("pytest", "pytest")]
GPU_5060TI = "GPU-09046acc-1f65-978a-ea60-bcc39589ef07"
MODES = ("latent_rollout", "encoder_score", "hybrid", "latent_1step")
METRICS = ("regret_H1_4", "regret_H1", "regret_H2", "regret_H3", "regret_H4", "spearman", "valid_auroc")
JL_LOCAL = Path(__file__).resolve().parents[1] if "__file__" in globals() else Path.cwd()

T0 = time.time()
STATE = {"phase": "init", "progress": ""}
SECRETS: list = []


def log(*a):
  msg = " ".join(str(x) for x in a)
  for s in SECRETS: msg = msg.replace(s, "***")
  print(f"[v2b {time.time() - T0:7.0f}s] {msg}", flush=True)


def redact(obj):
  s = json.dumps(obj, default=str)
  for t in SECRETS: s = s.replace(t, "***")
  return json.loads(s)


class StepError(RuntimeError): pass


def sh(cmd, *, env=None, cwd=None, timeout=None, check=True, logfile=None, quiet=False, capture=False):
  """Run cmd in its own process group, stream (redacted) output, kill the whole group on timeout."""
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


def detect_gpu() -> dict:
  q = "name,uuid,memory.total,compute_cap,driver_version"
  r = subprocess.run(["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=60)
  if r.returncode != 0: raise StepError(f"nvidia-smi failed: {r.stderr or r.stdout}")
  return dict(zip(q.split(","), [v.strip() for v in r.stdout.strip().splitlines()[0].split(",")]))


# ----------------------------------------------------------------------------------------------------------- code bundle
def code_bundle_members(jl: Path) -> list:
  """Overlay contents (paths relative to the repo root): every models/*.py, configs/*.toml and this worker."""
  files = sorted((jl / "models").glob("*.py")) + sorted((jl / "configs").glob("*.toml")) + [jl / "scripts" / "colab_v2_multistep_worker.py"]
  return [f for f in files if f.is_file()]


def make_code_bundle(out: Path, jl: Path = JL_LOCAL) -> dict:
  """Deterministic tar.gz (sorted, mtime 0) of the overlay + <out>.sha256. Local only; uploading is a separate explicit step."""
  out = Path(out); out.parent.mkdir(parents=True, exist_ok=True)
  members = code_bundle_members(jl)
  if not (jl / "models" / "multistep_jepa.py").is_file(): raise StepError("models/multistep_jepa.py missing")
  with tarfile.open(out, "w:gz") as tf:
    for f in members:
      data = f.read_bytes(); ti = tarfile.TarInfo(f"src/{f.relative_to(jl).as_posix()}")
      ti.size, ti.mtime, ti.mode = len(data), 0, 0o644
      tf.addfile(ti, io.BytesIO(data))
  sha = hashlib.sha256(out.read_bytes()).hexdigest()
  Path(str(out) + ".sha256").write_text(f"{sha}  {out.name}\n")
  return {"bundle": str(out), "sha256": sha, "files": [f"src/{f.relative_to(jl).as_posix()}" for f in members]}


# ----------------------------------------------------------------------------------------------------------- provisioning
def ensure_uv(env) -> str:
  uv = shutil.which("uv")
  if not uv:
    sh([sys.executable, "-m", "pip", "install", "-q", "uv"], env=env, quiet=True)
    uv = shutil.which("uv") or str(Path(sys.executable).parent / "uv")
  return uv


def provision_hf(root: Path, uv: str, env) -> str:
  v = root / "hf-venv"
  if not (v / "bin" / "hf").exists():
    sh([uv, "venv", "-q", "--python", sys.executable, str(v)], env=env)
    sh([uv, "pip", "install", "-q", "--python", str(v / "bin" / "python"), "huggingface_hub>=2.7"], env=env)
  return str(v / "bin" / "hf")


def _fetch_verified(hf: str, uri: str, dst: Path, env) -> str:
  sh([hf, "buckets", "cp", uri, str(dst)], env=env, quiet=True)
  sh([hf, "buckets", "cp", uri + ".sha256", str(dst) + ".sha256"], env=env, quiet=True)
  want = Path(str(dst) + ".sha256").read_text().split()[0]; got = hashlib.sha256(dst.read_bytes()).hexdigest()
  if want != got: raise StepError(f"sha256 mismatch for {uri}: {got} != {want}")
  return got


def _extract(tgz: Path, root: Path):
  with tarfile.open(tgz) as tf:
    try: tf.extractall(root, filter="data")
    except TypeError: tf.extractall(root)


def fetch_inputs(hf: str, a, root: Path, jl: Path, env) -> dict:
  info = {}
  tgz = root / "track_c_bundle.tar.gz"
  info["track_c_bundle_sha256"] = _fetch_verified(hf, f"{a.bucket}/track_c/track_c_bundle.tar.gz", tgz, env); _extract(tgz, root)
  if a.data_bundle_path:      # optional fresher data overlay (e.g. src/data/traces.lance after the multi-GPU merge)
    dtgz = root / "v2_data_bundle.tar.gz"
    lp = jl / "data" / "traces.lance"
    info["v2_data_bundle_sha256"] = _fetch_verified(hf, f"{a.bucket}/{a.data_bundle_path}", dtgz, env)
    if lp.is_dir(): shutil.rmtree(lp)
    _extract(dtgz, root)
  ctgz = root / "v2_code_bundle.tar.gz"
  info["v2_code_bundle_sha256"] = _fetch_verified(hf, f"{a.bucket}/{a.code_bundle_path}", ctgz, env); _extract(ctgz, root)
  if not (jl / "models" / "multistep_jepa.py").is_file(): raise StepError("multistep_jepa.py missing after code overlay")
  bb = Path(a.ssl_backbone_local or (root / "ssl" / "ssl_backbone.pt")); bb.parent.mkdir(parents=True, exist_ok=True)
  if not bb.exists(): sh([hf, "buckets", "cp", a.ssl_backbone_uri, str(bb)], env=env, quiet=True)
  info["ssl_backbone"] = {"uri": a.ssl_backbone_uri, "sha256": hashlib.sha256(bb.read_bytes()).hexdigest(), "bytes": bb.stat().st_size}
  return info


def _importable(py: str, mod: str, env) -> bool:
  return subprocess.run([py, "-c", f"import {mod}"], capture_output=True, env=env).returncode == 0


def provision_jepa(root: Path, uv: str, env) -> dict:
  jv = root / "src" / ".venv"; py = str(jv / "bin" / "python")
  sys_torch = sys.version_info[:2] == (3, 12) and _importable(sys.executable, "torch", env)
  if jv.exists(): shutil.rmtree(jv)
  if sys_torch: sh([uv, "venv", "-q", "--system-site-packages", "--python", sys.executable, str(jv)], env=env)
  else:
    sh([uv, "venv", "-q", "--python", "3.12", str(jv)], env=env)
    sh([uv, "pip", "install", "-q", "--python", py, "torch>=2.14,<2.15"], env=env)
  missing = [pip for pip, mod in JEPA_DEPS if not _importable(py, mod, env)]
  if missing: sh([uv, "pip", "install", "-q", "--python", py, *missing], env=env)
  sh([uv, "pip", "install", "-q", "--python", py, "--no-deps", LEJEPA], env=env)
  code = ("import json,sys,torch,lance,lejepa;print(json.dumps({'python':sys.version.split()[0],'torch':torch.__version__,"
          "'cuda':torch.cuda.is_available(),'lance':lance.__version__}))")
  rc, o = sh([py, "-c", code], env=env, capture=True, quiet=True)
  return {"python": py, "system_site_packages": sys_torch, "installed_missing": missing, "versions": json.loads(o.strip().splitlines()[-1])}


# ----------------------------------------------------------------------------------------------------------- plan
def run_specs(a) -> list:
  """[(tag, group, init, seed, horizon_weights)]: main 3-seed init=ssl sweep + 1-seed ablations."""
  specs = [(f"ms_ssl_{a.horizon_weights}_s{s}", "main", "ssl", s, a.horizon_weights) for s in a.seeds]
  s0 = a.seeds[0]
  for ab in a.ablations:
    if ab == "scratch": specs.append((f"ms_scratch_{a.horizon_weights}_s{s0}", "ablation_init_scratch", "scratch", s0, a.horizon_weights))
    elif ab in ("upweight", "late") or "," in ab:
      hw = ab; specs.append((f"ms_ssl_hw-{hw.replace(',', '-')}_s{s0}", "ablation_horizon_weights", "ssl", s0, hw))
    elif ab == "ss":
      specs.append((f"ms_ssl_{a.horizon_weights}_ss0.2_s{s0}", "ablation_scheduled_sampling", "ssl", s0, a.horizon_weights))
    else: raise SystemExit(f"unknown ablation {ab!r} (scratch | upweight | late | ss | w1,w2,w3,w4)")
  return specs


def build_plan(a, root: Path, out: Path) -> dict:
  """Every command uses ABSOLUTE paths (children run with cwd=src)."""
  jl = root / "src"; py = str(jl / ".venv" / "bin" / "python"); ms = str(jl / "models" / "multistep_jepa.py")
  lance_l, splits = str(jl / "data" / "traces.lance"), str(jl / "data" / "splits.json")
  backbone = a.ssl_backbone_local or str(root / "ssl" / "ssl_backbone.pt")
  runs = []
  for tag, group, init, seed, hw in run_specs(a):
    d = out / tag
    cmd = [py, ms, "--lance", lance_l, "--splits", splits, "--out-dir", str(d), "--name", tag, "--device", a.device,
           "--gpu-id", a.gpu_id, "--seed", str(seed), "--epochs", str(a.epochs), "--batch-size", str(a.batch_size),
           "--horizon-weights", hw, "--enc-critic-weight", str(a.enc_critic_weight), "--no-gpu-guard"]
    if init == "ssl": cmd += ["--init-ssl", backbone]
    if group == "ablation_scheduled_sampling": cmd += ["--scheduled-sampling-p", "0.2"]
    if a.max_steps_per_epoch: cmd += ["--max-steps-per-epoch", str(a.max_steps_per_epoch)]
    cmd += list(a.extra_args or [])
    runs.append({"tag": tag, "group": group, "init": init, "seed": seed, "horizon_weights": hw, "dir": str(d),
                 "checkpoint": str(d / f"best_{tag}.pt"), "summary": str(d / "summary.json"),
                 "bucket_dest": f"{a.bucket}/v2/multistep/{a.run_tag}/{tag}", "cmd": cmd})
  return {"runs": runs, "paths": {"lance": lance_l, "splits": splits, "ssl_backbone": backbone, "out": str(out)},
          "inputs": {"track_c_bundle": f"{a.bucket}/track_c/track_c_bundle.tar.gz", "code_bundle": f"{a.bucket}/{a.code_bundle_path}",
                     "data_bundle": f"{a.bucket}/{a.data_bundle_path}" if a.data_bundle_path else None,
                     "ssl_backbone": a.ssl_backbone_uri}}


# ----------------------------------------------------------------------------------------------------------- aggregate
def _q(xs):
  xs = sorted(x for x in xs if x is not None)
  if not xs: return None
  def pct(p):
    k = (len(xs) - 1) * p; lo = int(k); hi = min(lo + 1, len(xs) - 1); return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)
  return {"median": statistics.median(xs), "iqr": pct(0.75) - pct(0.25), "n": len(xs), "values": xs}


def _run_metrics(summ: dict) -> dict:
  out = {}
  for mode, md in (summ.get("modes") or {}).items():
    for s in ("val", "test_ood"):
      sd = md.get(s) or {}; rg = sd.get("regret") or {}
      out[(mode, s)] = {"regret_H1_4": rg.get("mean_H1_4"), **{f"regret_H{h}": rg.get(f"H{h}") for h in (1, 2, 3, 4)},
                        "spearman": sd.get("spearman"), "valid_auroc": sd.get("valid_auroc")}
  return out


def aggregate(plan: dict) -> dict:
  groups: dict = {}
  for r in plan["runs"]:
    p = Path(r["summary"])
    if not p.exists(): continue
    s = json.loads(p.read_text())
    groups.setdefault(r["group"], []).append((r, _run_metrics(s), s.get("latent_drift")))
  res = {}
  for g, items in groups.items():
    cells = {}
    for mode in MODES:
      for sp in ("val", "test_ood"):
        vals = {m: _q([it[1].get((mode, sp), {}).get(m) for it in items]) for m in METRICS}
        if any(v is not None for v in vals.values()): cells[f"{mode}@{sp}"] = vals
    res[g] = {"tags": [it[0]["tag"] for it in items], "seeds": [it[0]["seed"] for it in items], "cells": cells,
              "latent_drift": {it[0]["tag"]: it[2] for it in items}}
  main = res.get("main", {}).get("cells", {})
  gap = {}
  for sp in ("val", "test_ood"):
    lr, es = (main.get(f"latent_rollout@{sp}") or {}).get("regret_H1_4"), (main.get(f"encoder_score@{sp}") or {}).get("regret_H1_4")
    if lr and es: gap[sp] = {"latent_rollout_minus_encoder_score_median_regret": lr["median"] - es["median"]}
  return {"groups": res, "gap_latent_vs_encoder": gap, "statistic": "median + IQR over seeds", "selection": "val latent_rollout regret H1-4",
          "test_ood": "llama/whisper/moe_synth (never used for selection)"}


# ----------------------------------------------------------------------------------------------------------- main
def main(argv=None) -> int:
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument("--bucket", default=os.environ.get("TINY_RSI_HF_BUCKET", "hf://buckets/your-org/tiny-rsi-traces")); ap.add_argument("--run-tag", default="a100_v2b")
  ap.add_argument("--root", default="/tmp/tiny-rsi"); ap.add_argument("--device", default="cuda", choices=("cuda", "cpu", "auto"))
  ap.add_argument("--seeds", type=lambda s: [int(x) for x in s.split(",")], default=[42, 43, 44])
  ap.add_argument("--ablations", type=lambda s: [x for x in s.split(";") if x], default=["scratch", "upweight"],
                  help="';'-separated: scratch | upweight | late | ss | w1,w2,w3,w4 (seed = first seed)")
  ap.add_argument("--horizon-weights", default="uniform"); ap.add_argument("--enc-critic-weight", type=float, default=0.3)
  ap.add_argument("--epochs", type=int, default=40); ap.add_argument("--batch-size", type=int, default=64)
  ap.add_argument("--max-steps-per-epoch", type=int, default=0)
  ap.add_argument("--gpu-id", default=GPU_5060TI, help="trace rows of this gpu_id only (RTX 5060 Ti)")
  ap.add_argument("--extra-args", nargs=argparse.REMAINDER, default=[], help="appended verbatim to every multistep_jepa.py command")
  ap.add_argument("--code-bundle-path", default="v2/v2_code_bundle.tar.gz")
  ap.add_argument("--data-bundle-path", default=None, help="optional bucket-relative tar.gz (+ .sha256) replacing src/data/traces.lance")
  ap.add_argument("--ssl-backbone-uri", default=os.environ.get("TINY_RSI_HF_BUCKET", "hf://buckets/your-org/tiny-rsi-traces") + "/track_c/l4_v1/ssl/ssl_backbone.pt")
  ap.add_argument("--ssl-backbone-local", default=None)
  ap.add_argument("--parallel", type=int, default=3); ap.add_argument("--run-timeout", type=float, default=6 * 3600)
  ap.add_argument("--hf-token", default=None); ap.add_argument("--hf-token-b64", default=None)
  ap.add_argument("--plan-only", action="store_true", help="print the plan JSON and exit (no provisioning, no GPU, no network)")
  ap.add_argument("--make-code-bundle", default=None, metavar="OUT.tar.gz", help="local: build the v2 code overlay bundle and exit")
  a = ap.parse_args(argv)
  if a.make_code_bundle:
    print(json.dumps(make_code_bundle(Path(a.make_code_bundle)), indent=1)); return 0
  root = Path(a.root).resolve(); out = root / "out" / "v2" / "multistep" / a.run_tag
  plan = build_plan(a, root, out)
  if a.plan_only:
    print(json.dumps({"plan_only": True, "bucket_dest": f"{a.bucket}/v2/multistep/{a.run_tag}", "n_runs": len(plan["runs"]),
                      "parallel": a.parallel, **plan}, indent=1))
    return 0
  tok = os.environ.get("HF_TOKEN") or a.hf_token or (base64.b64decode(a.hf_token_b64).decode().strip() if a.hf_token_b64 else None)
  if not tok: raise SystemExit("HF_TOKEN missing")
  SECRETS.append(tok)
  env = dict(os.environ, HF_TOKEN=tok, PYTHONUNBUFFERED="1", OMP_NUM_THREADS="4")
  out.mkdir(parents=True, exist_ok=True); root.mkdir(parents=True, exist_ok=True)
  summary = {"worker": "colab_v2_multistep_worker", "argv": redact(sys.argv[1:]), "bucket": a.bucket, "run_tag": a.run_tag,
             "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "runs": {}, "errors": []}
  hf = None
  dest = f"{a.bucket}/v2/multistep/{a.run_tag}"
  def write_summary(): (out / "colab_summary.json").write_text(json.dumps(redact(summary), indent=1, default=str))
  def upload_run(r):
    if hf and Path(r["dir"]).is_dir():
      rc = sh([hf, "buckets", "sync", r["dir"], r["bucket_dest"]], env=env, check=False, quiet=True, timeout=1800)
      log(f"upload {r['tag']} -> {r['bucket_dest']} rc={rc}")
  def upload_top(final=False):
    if not hf: return
    write_summary()
    for f in ("colab_summary.json", "plan.json", "v2_multistep_summary.json"):
      if (out / f).exists(): sh([hf, "buckets", "cp", str(out / f), f"{dest}/{f}"], env=env, check=False, quiet=True, timeout=600)
    if (out / "logs").is_dir(): sh([hf, "buckets", "sync", str(out / "logs"), f"{dest}/logs"], env=env, check=False, quiet=True, timeout=600)
    log(f"upload top-level -> {dest}{' (final)' if final else ''}")
  stop = threading.Event(); threading.Thread(target=heartbeat, args=(stop, 120), daemon=True).start()
  try:
    STATE["phase"] = "provision"
    summary["gpu"] = detect_gpu() if a.device != "cpu" else None
    uv = ensure_uv(env); hf = provision_hf(root, uv, env)
    summary["inputs"] = fetch_inputs(hf, a, root, root / "src", env)
    summary["jepa_venv"] = provision_jepa(root, uv, env)
    (out / "plan.json").write_text(json.dumps(plan, indent=1)); upload_top()
    STATE["phase"] = "sweep"
    todo = [r for r in plan["runs"] if not Path(r["summary"]).exists()]
    running, done = [], 0
    logs = out / "logs"; logs.mkdir(exist_ok=True)
    while todo or running:
      while todo and len(running) < a.parallel:
        r = todo.pop(0); Path(r["dir"]).mkdir(parents=True, exist_ok=True)
        lf = open(logs / f"{r['tag']}.log", "w")
        p = subprocess.Popen([str(c) for c in r["cmd"]], stdout=lf, stderr=subprocess.STDOUT, cwd=str(root / "src"), env=env,
                             start_new_session=True)
        running.append((p, r, time.time(), lf)); log(f"start {r['tag']}")
      time.sleep(10)
      for item in list(running):
        p, r, t, lf = item
        if p.poll() is None and time.time() - t > a.run_timeout: os.killpg(p.pid, signal.SIGKILL); p.wait()
        if p.poll() is not None:
          running.remove(item); lf.close(); done += 1
          ok = p.returncode == 0 and Path(r["summary"]).exists()
          summary["runs"][r["tag"]] = {"rc": p.returncode, "ok": ok, "s": round(time.time() - t, 1)}
          if not ok: summary["errors"].append(f"run {r['tag']} rc={p.returncode}")
          log(f"done {r['tag']} rc={p.returncode} ({done}/{len(plan['runs'])})"); upload_run(r); upload_top()
      STATE["progress"] = f"{done} done, {len(running)} running, {len(todo)} queued"
    STATE["phase"] = "aggregate"
    agg = aggregate(plan); (out / "v2_multistep_summary.json").write_text(json.dumps(agg, indent=1, default=str))
    summary["aggregate"] = agg
  except Exception as e:
    summary["errors"].append(f"{type(e).__name__}: {e}"); log(f"ERROR {type(e).__name__}: {e}")
  finally:
    stop.set(); summary["ok"] = not summary["errors"]; summary["elapsed_s"] = round(time.time() - T0, 1)
    write_summary(); upload_top(final=True)
  log(f"done ok={summary['ok']} errors={summary['errors'][:5]}")
  return 0 if summary["ok"] else 1


if __name__ == "__main__":
  rc = main()
  if "ipykernel" not in sys.modules: sys.exit(rc)
