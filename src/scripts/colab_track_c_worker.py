#!/usr/bin/env python3
"""Track C remote worker (Worker 6C): LeJEPA SSL pretraining + 3-seed label-efficiency sweep + one-shot virgin-OOD eval on Colab H100.

Self-contained (stdlib only at top level, like colab_phase3_worker.py): `colab run` uploads ONLY this file; code + data come from
the private bucket `$TINY_RSI_HF_BUCKET/track_c/`:
  track_c_bundle.tar.gz (+ .sha256): src/{configs,envs,models,eval,scripts,pyproject.toml} + data/splits.json +
      data/traces.lance (labeled, 3 train families + dev-OOD) + data/unlabeled_traces.lance (harvest_unlabeled_cpu.py, ZERO labels)
      + data/track_c_virgin_corpus/virgin_ood_lock.json [+ data/virgin_ood_traces.lance once harvested on GPU]

  colab run --gpu H100 --high-mem -s <session> --timeout 36000 --env HF_TOKEN=<tok> src/scripts/colab_track_c_worker.py \
      --bucket $TINY_RSI_HF_BUCKET --run-tag h100_v1
  python src/scripts/colab_track_c_worker.py --plan-only        # prints the full stage plan as JSON, executes nothing

Stages
  1  SSL pretrain   models/ssl_pretrain.py --mode pretrain (L_pred + lambda_sig SIGReg + lambda_inv InvDyn; NO critic, NO labels)
                    on unlabeled_traces.lance (rows of llama/whisper/moe_synth/vit/mamba_ssm or splits val/test_ood abort the run)
  2  sweep          label_frac in {0.1, 0.25, 1.0} x seed in {42, 43, 44} x {JEPA_SSL_probe, JEPA_SSL_finetune, JEPA_scratch,
                    B2_AB2_scratch}; identical family-stratified train-kernel subset per (frac, seed); selection on VAL only
  3  final eval     dev-OOD (llama/whisper/moe_synth: test_ood rows written once by train_torch after selection) + virgin OOD
                    (vit + mamba_ssm, --final-virgin-eval, one-shot ledger) + LeCun latent-uncertainty diagnostic
                    (Spearman/AUROC of ||z_hat_H - E(G_H)||_2 vs |y_hat - y_true|) for every JEPA checkpoint
  4  aggregate      median + IQR over seeds per (method, frac) -> track_c_summary.json; everything synced to
                    $BUCKET/track_c/<run_tag>/ after every stage (resumable: finished runs with summary.json are skipped)
Token: env HF_TOKEN (or --hf-token-b64 / --hf-token); exported only to children, redacted from every log line, never written.
Venv isolation: /tmp/tiny-rsi/src/.venv (torch + lance + lejepa) only; training never imports tinygrad. Every path handed to a
child is ABSOLUTE (children run with cwd=REPO or src). Training is not a timing measurement -> no GpuGuard; runs share the
H100 with --parallel concurrent processes.
"""
import argparse, base64, hashlib, json, os, re, shutil, signal, statistics, subprocess, sys, tarfile, threading, time
from pathlib import Path

LEJEPA = "lejepa @ git+https://github.com/galilai-group/lejepa.git@c293d291ca87cd4fddee9d3fffe4e914c7272052"
JEPA_DEPS = [("numpy", "numpy"), ("pylance", "lance"), ("pyarrow", "pyarrow"), ("duckdb", "duckdb"), ("lightgbm", "lightgbm"),
             ("scikit-learn", "sklearn"), ("scipy", "scipy"), ("huggingface_hub>=2.7", "huggingface_hub"), ("pytest", "pytest")]
METHODS = [("JEPA_SSL_probe", "probe", "jepa"), ("JEPA_SSL_finetune", "finetune", "jepa"), ("JEPA_scratch", "scratch", "jepa"),
           ("B2_AB2_scratch", "scratch", "supervised")]
EXCLUDED = ("llama", "whisper", "moe_synth", "vit", "mamba_ssm")

T0 = time.time()
STATE = {"phase": "init", "progress": ""}
SECRETS: list = []


def log(*a):
  msg = " ".join(str(x) for x in a)
  for s in SECRETS: msg = msg.replace(s, "***")
  print(f"[tc {time.time() - T0:7.0f}s] {msg}", flush=True)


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


def fetch_bundle(hf: str, bucket: str, root: Path, env) -> dict:
  tgz = root / "track_c_bundle.tar.gz"
  sh([hf, "buckets", "cp", f"{bucket}/track_c/track_c_bundle.tar.gz", str(tgz)], env=env, quiet=True)
  sh([hf, "buckets", "cp", f"{bucket}/track_c/track_c_bundle.tar.gz.sha256", str(tgz) + ".sha256"], env=env, quiet=True)
  want = Path(str(tgz) + ".sha256").read_text().split()[0]
  got = hashlib.sha256(tgz.read_bytes()).hexdigest()
  if want != got: raise StepError(f"bundle sha256 mismatch {got} != {want}")
  with tarfile.open(tgz) as tf:
    try: tf.extractall(root, filter="data")
    except TypeError: tf.extractall(root)
  return {"bundle_sha256": got, "bundle_bytes": tgz.stat().st_size}


def _importable(py: str, mod: str, env) -> bool:
  return subprocess.run([py, "-c", f"import {mod}"], capture_output=True, env=env).returncode == 0


def provision_jepa(root: Path, uv: str, env) -> dict:
  jv = root / "src" / ".venv"; py = str(jv / "bin" / "python")
  sys_torch = sys.version_info[:2] == (3, 12) and _importable(sys.executable, "torch", env)
  if jv.exists(): shutil.rmtree(jv)
  if sys_torch: sh([uv, "venv", "-q", "--system-site-packages", "--python", sys.executable, str(jv)], env=env)
  else:
    sh([uv, "venv", "-q", "--python", "3.12", str(jv)], env=env)
    sh([uv, "pip", "install", "-q", "--python", py, "torch>=2.14,<2.15"], env=env)   # CUDA wheel: training runs on the H100
  missing = [pip for pip, mod in JEPA_DEPS if not _importable(py, mod, env)]
  if missing: sh([uv, "pip", "install", "-q", "--python", py, *missing], env=env)
  sh([uv, "pip", "install", "-q", "--python", py, "--no-deps", LEJEPA], env=env)
  code = ("import json,sys,torch,lance,lejepa;print(json.dumps({'python':sys.version.split()[0],'torch':torch.__version__,"
          "'cuda':torch.cuda.is_available(),'lance':lance.__version__}))")
  rc, o = sh([py, "-c", code], env=env, capture=True, quiet=True)
  return {"python": py, "system_site_packages": sys_torch, "installed_missing": missing, "versions": json.loads(o.strip().splitlines()[-1])}


# ----------------------------------------------------------------------------------------------------------- plan
def epochs_for(frac: float, base: int) -> int:
  """Same epoch budget for all 4 methods at a given frac; small subsets get more epochs (bounded optimizer-step gap)."""
  return int(round(base * min(2.0, (1.0 / frac) ** 0.5)))


def build_plan(a, jl: Path, out: Path) -> dict:
  """Every command uses ABSOLUTE paths (children run with cwd=src)."""
  py = str(jl / ".venv" / "bin" / "python"); sp = str(jl / "models" / "ssl_pretrain.py")
  data = jl / "data"; lance_l, splits, unl = str(data / "traces.lance"), str(data / "splits.json"), str(data / "unlabeled_traces.lance")
  lock = str(data / "track_c_virgin_corpus" / "virgin_ood_lock.json"); virgin = str(data / "virgin_ood_traces.lance")
  dev = ["--device", a.device]
  ov = ["--model-overrides", a.model_overrides] if a.model_overrides else []
  ssl_dir = out / "ssl"; backbone = str(ssl_dir / "ssl_backbone.pt"); sweep = out / "sweep"
  plan = {"stage1": {"name": "ssl_pretrain", "out": str(ssl_dir), "checkpoint": backbone,
                     "cmd": [py, sp, "--mode", "pretrain", "--unlabeled", unl, "--splits", splits, "--out-dir", str(ssl_dir), *dev,
                             "--epochs", str(a.ssl_epochs), "--batch-size", str(a.ssl_batch_size), "--lambda-sig", str(a.lambda_sig),
                             "--lambda-inv", str(a.lambda_inv), "--seed", "42", *ov]},
          "stage2": [], "stage3": [], "paths": {"lance": lance_l, "splits": splits, "unlabeled": unl, "virgin_lock": lock,
                                                "virgin_lance": virgin}}
  for frac in a.fracs:
    for seed in a.seeds:
      for name, mode, kind in METHODS:
        tag = f"{name}_f{frac:g}_s{seed}"
        cmd = [py, sp, "--mode", mode, "--lance", lance_l, "--splits", splits, "--out-dir", str(sweep), *dev, "--label-frac", str(frac),
               "--seed", str(seed), "--epochs", str(epochs_for(frac, a.epochs))]
        if mode in ("probe", "finetune"): cmd += ["--backbone", backbone]
        else: cmd += ["--kind", kind, *ov]
        ck = str(sweep / tag / f"best_{tag}.pt")
        plan["stage2"].append({"tag": tag, "method": name, "frac": frac, "seed": seed, "dir": str(sweep / tag), "checkpoint": ck, "cmd": cmd})
        ev = out / "final_eval" / tag
        if kind == "jepa":
          plan["stage3"].append({"tag": tag, "what": "uncertainty", "cmd": [py, sp, "--mode", "uncertainty", "--lance", lance_l, "--splits", splits,
                                 "--checkpoint", ck, "--out-dir", str(ev), *dev, "--virgin-lance", virgin, "--virgin-lock", lock,
                                 "--final-virgin-eval", "--ledger", str(out / "virgin_eval_ledger.json")]})
        plan["stage3"].append({"tag": tag, "what": "virgin_evaluate", "needs_virgin": True,
                               "cmd": [py, sp, "--mode", "evaluate", "--checkpoint", ck, "--out-dir", str(ev), *dev, "--virgin-lance", virgin,
                                       "--virgin-lock", lock, "--final-virgin-eval", "--ledger", str(out / "virgin_eval_ledger.json")]})
  return plan


# ----------------------------------------------------------------------------------------------------------- aggregate
def _q(xs):
  xs = sorted(x for x in xs if x is not None)
  if not xs: return None
  def pct(p):
    k = (len(xs) - 1) * p; lo = int(k); hi = min(lo + 1, len(xs) - 1); return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)
  return {"median": statistics.median(xs), "iqr": pct(0.75) - pct(0.25), "n": len(xs), "values": xs}


def aggregate(plan: dict, out: Path) -> dict:
  cells: dict = {}
  for r in plan["stage2"]:
    s = Path(r["dir"]) / "summary.json"
    if not s.exists(): continue
    d = json.loads(s.read_text()); key = f"{r['method']}@{r['frac']:g}"
    c = cells.setdefault(key, {"method": r["method"], "label_frac": r["frac"], "seeds": [], "dev_ood_regret": [], "dev_ood_spearman": [],
                               "val_regret": [], "val_spearman": [], "virgin_regret": [], "virgin_spearman": [], "unc_spearman_val": [],
                               "unc_spearman_dev_ood": [], "unc_spearman_virgin": [], "unc_auroc_dev_ood": []})
    c["seeds"].append(r["seed"])
    c["dev_ood_regret"].append(d["test_ood"].get("rollout_regret")); c["dev_ood_spearman"].append(d["test_ood"].get("spearman"))
    c["val_regret"].append(d["val"].get("rollout_regret")); c["val_spearman"].append(d["val"].get("spearman"))
    ev = out / "final_eval" / r["tag"]
    for f in ev.glob("virgin_eval_*.json"):
      v = json.loads(f.read_text())["virgin_ood"]; c["virgin_regret"].append(v.get("rollout_regret")); c["virgin_spearman"].append(v.get("spearman"))
    for f in ev.glob("uncertainty_*.json"):
      u = json.loads(f.read_text())["splits"]
      c["unc_spearman_val"].append((u.get("val") or {}).get("spearman_div_err"))
      c["unc_spearman_dev_ood"].append((u.get("test_ood") or {}).get("spearman_div_err"))
      c["unc_auroc_dev_ood"].append((u.get("test_ood") or {}).get("auroc_div_err_gt_median"))
      c["unc_spearman_virgin"].append((u.get("virgin_ood") or {}).get("spearman_div_err"))
  agg = {k: {"method": c["method"], "label_frac": c["label_frac"], "seeds": c["seeds"],
             **{m: _q(v) for m, v in c.items() if isinstance(v, list) and m != "seeds"}} for k, c in sorted(cells.items())}
  return {"cells": agg, "statistic": "median + IQR over seeds (42, 43, 44)", "dev_ood": "llama/whisper/moe_synth (test_ood)",
          "virgin_ood": "vit + mamba_ssm (one-shot, ledgered)"}


# ----------------------------------------------------------------------------------------------------------- main
def main(argv=None) -> int:
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument("--bucket", default=os.environ.get("TINY_RSI_HF_BUCKET", "hf://buckets/your-org/tiny-rsi-traces")); ap.add_argument("--run-tag", default="h100")
  ap.add_argument("--root", default="/tmp/tiny-rsi"); ap.add_argument("--device", default="cuda", choices=("cuda", "cpu", "auto"))
  ap.add_argument("--fracs", type=lambda s: [float(x) for x in s.split(",")], default=[0.1, 0.25, 1.0])
  ap.add_argument("--seeds", type=lambda s: [int(x) for x in s.split(",")], default=[42, 43, 44])
  ap.add_argument("--epochs", type=int, default=40, help="AB2 epochs at label_frac=1.0 (scaled up for smaller fracs)")
  ap.add_argument("--ssl-epochs", type=int, default=30); ap.add_argument("--ssl-batch-size", type=int, default=256)
  ap.add_argument("--lambda-sig", type=float, default=0.05); ap.add_argument("--lambda-inv", type=float, default=0.5)
  ap.add_argument("--model-overrides", default=None, help="JSON JepaConfig overrides (same for SSL backbone and scratch runs)")
  ap.add_argument("--parallel", type=int, default=4); ap.add_argument("--run-timeout", type=float, default=4 * 3600)
  ap.add_argument("--skip-stage", action="append", default=[], choices=("1", "2", "3"))
  ap.add_argument("--ssl-backbone-uri", default=None, help="optional hf:// URI to an existing ssl/ directory (for sharded Stage 2+3)")
  ap.add_argument("--hf-token", default=None); ap.add_argument("--hf-token-b64", default=None)
  ap.add_argument("--plan-only", action="store_true", help="print the plan JSON and exit (no provisioning, no GPU, no network)")
  a = ap.parse_args(argv)
  root = Path(a.root).resolve(); jl = root / "src"; out = root / "out" / "track_c" / a.run_tag
  plan = build_plan(a, jl, out)
  if a.plan_only:
    print(json.dumps({"plan_only": True, "bucket_dest": f"{a.bucket}/track_c/{a.run_tag}", "n_stage2_runs": len(plan["stage2"]),
                      "n_stage3_jobs": len(plan["stage3"]), "excluded_from_ssl": list(EXCLUDED), **plan}, indent=1))
    return 0
  tok = os.environ.get("HF_TOKEN") or a.hf_token or (base64.b64decode(a.hf_token_b64).decode().strip() if a.hf_token_b64 else None)
  if not tok: raise SystemExit("HF_TOKEN missing")
  SECRETS.append(tok)
  env = dict(os.environ, HF_TOKEN=tok, PYTHONUNBUFFERED="1", OMP_NUM_THREADS="4")
  out.mkdir(parents=True, exist_ok=True); root.mkdir(parents=True, exist_ok=True)
  summary = {"worker": "colab_track_c_worker", "argv": redact(sys.argv[1:]), "bucket": a.bucket, "run_tag": a.run_tag,
             "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "stages": {}, "errors": []}
  hf = None
  def write_summary(): (out / "colab_summary.json").write_text(json.dumps(redact(summary), indent=1, default=str))
  def upload(final=False):
    if not hf: return
    write_summary()
    rc = sh([hf, "buckets", "sync", str(out), f"{a.bucket}/track_c/{a.run_tag}"], env=env, check=False, quiet=True, timeout=1800)
    log(f"upload -> {a.bucket}/track_c/{a.run_tag}/ rc={rc}{' (final)' if final else ''}")
  stop = threading.Event(); threading.Thread(target=heartbeat, args=(stop, 120), daemon=True).start()
  try:
    STATE["phase"] = "provision"
    summary["gpu"] = detect_gpu() if a.device != "cpu" else None
    uv = ensure_uv(env); hf = provision_hf(root, uv, env)
    summary["stages"]["provision"] = {"bundle": fetch_bundle(hf, a.bucket, root, env), "jepa_venv": provision_jepa(root, uv, env)}
    plan = build_plan(a, jl, out)          # re-resolve after extraction (same absolute paths)
    (out / "plan.json").write_text(json.dumps(plan, indent=1))
    upload()
    if a.ssl_backbone_uri and hf:
      ssl_dir = Path(plan["stage1"]["out"]); ssl_dir.mkdir(parents=True, exist_ok=True)
      sh([hf, "buckets", "sync", a.ssl_backbone_uri.rstrip("/"), str(ssl_dir)], env=env, quiet=True, timeout=600)
      if not Path(plan["stage1"]["checkpoint"]).exists(): raise StepError(f"ssl_backbone.pt missing after sync from {a.ssl_backbone_uri}")
      log(f"fetched pretrained ssl_backbone.pt from {a.ssl_backbone_uri} ({Path(plan['stage1']['checkpoint']).stat().st_size} bytes)")
    if "1" not in a.skip_stage:
      STATE["phase"] = "stage1_ssl_pretrain"; s1 = plan["stage1"]
      if not Path(s1["checkpoint"]).exists():
        sh(s1["cmd"], env=env, cwd=str(jl), timeout=a.run_timeout * 2, logfile=out / "stage1.log")
      summary["stages"]["stage1"] = json.loads((Path(s1["out"]) / "ssl_pretrain_summary.json").read_text())
      upload()
    if "2" not in a.skip_stage:
      STATE["phase"] = "stage2_sweep"
      todo = [r for r in plan["stage2"] if not (Path(r["dir"]) / "summary.json").exists()]
      running, done, failed = [], 0, []
      logs = out / "logs"; logs.mkdir(exist_ok=True)
      while todo or running:
        while todo and len(running) < a.parallel:
          r = todo.pop(0)
          lf = open(logs / f"{r['tag']}.log", "w")
          p = subprocess.Popen([str(c) for c in r["cmd"]], stdout=lf, stderr=subprocess.STDOUT, cwd=str(jl), env=env, start_new_session=True)
          running.append((p, r, time.time(), lf)); log(f"start {r['tag']}")
        time.sleep(10)
        for item in list(running):
          p, r, t, lf = item
          if p.poll() is None and time.time() - t > a.run_timeout: os.killpg(p.pid, signal.SIGKILL); p.wait()
          if p.poll() is not None:
            running.remove(item); lf.close(); done += 1
            if p.returncode != 0: failed.append(r["tag"]); summary["errors"].append(f"stage2 {r['tag']} rc={p.returncode}")
            log(f"done {r['tag']} rc={p.returncode} ({done}/{len(plan['stage2'])})"); upload()
        STATE["progress"] = f"{done} done, {len(running)} running, {len(todo)} queued"
      summary["stages"]["stage2"] = {"runs": len(plan["stage2"]), "failed": failed}
      upload()
    if "3" not in a.skip_stage:
      STATE["phase"] = "stage3_final_eval"
      virgin_p = Path(plan["paths"]["virgin_lance"])
      if hf:
        vtgz = root / "virgin_ood_traces.tar.gz"
        if sh([hf, "buckets", "cp", f"{a.bucket}/track_c/virgin_ood_traces.tar.gz", str(vtgz)], env=env, check=False, quiet=True) == 0 and vtgz.exists():
          if virgin_p.is_dir(): shutil.rmtree(virgin_p)
          with tarfile.open(vtgz) as tf:
            try: tf.extractall(root, filter="data")
            except TypeError: tf.extractall(root)
          log(f"fetched authoritative virgin_ood_traces.tar.gz ({vtgz.stat().st_size} bytes)")
      have_virgin = virgin_p.is_dir()
      res3 = []
      for j in plan["stage3"]:
        if not Path(j["cmd"][j["cmd"].index("--checkpoint") + 1]).exists(): continue
        cmd = list(j["cmd"])
        if not have_virgin:
          if j.get("needs_virgin"): continue
          i = cmd.index("--virgin-lance"); del cmd[i:i + 2]; cmd.remove("--final-virgin-eval")   # uncertainty on val/test_ood only
        rc = sh(cmd, env=env, cwd=str(jl), check=False, timeout=a.run_timeout, logfile=out / "stage3.log", quiet=True)
        res3.append({"tag": j["tag"], "what": j["what"], "rc": rc})
        if rc != 0: summary["errors"].append(f"stage3 {j['tag']} {j['what']} rc={rc}")
      summary["stages"]["stage3"] = {"virgin_available": have_virgin, "jobs": res3}
    STATE["phase"] = "aggregate"
    agg = aggregate(plan, out); (out / "track_c_summary.json").write_text(json.dumps(agg, indent=1, default=str))
    summary["aggregate"] = agg
  except Exception as e:
    summary["errors"].append(f"{type(e).__name__}: {e}"); log(f"ERROR {type(e).__name__}: {e}")
  finally:
    stop.set(); summary["ok"] = not summary["errors"]; summary["elapsed_s"] = round(time.time() - T0, 1)
    write_summary(); upload(final=True)
  log(f"done ok={summary['ok']} errors={summary['errors'][:5]}")
  return 0 if summary["ok"] else 1


if __name__ == "__main__":
  rc = main()
  if "ipykernel" not in sys.modules: sys.exit(rc)
