#!/usr/bin/env python3
"""Standalone Colab v2.2 H1 worker: same-session 3-seed live causal replication (L4 / A100).

All 15 sm_120-only checkpoints (5 cells x seeds 42/43/44) run in ONE contiguous Colab session per GPU, interleaved by seed
(s42: b2_scratch, b2_sigreg, jepa_noinvdyn, jepa_nosigreg, jepa_scratch -> s43: ... -> s44: ...), so a clock/thermal drift
over the session hits every cell equally. Each run is `jepa_search.py --mode encoder_score --top-k 4 --horizon 6 --beam-width 4
--calibrate --cal-mode similarity --sequential-anchor --no-nix` on the frozen 60 OOD kernels (runs/phase3/ood_transfer_60.json)
against the frozen phase3 BEAM=4 reference ($BUCKET/phase3/<tag>/beam4_cache_<tag>.json).

Inputs (all sha256-verified):  $BUCKET/v21/live_transfer_bundle/live_transfer_bundle.tar.gz (+.sha256)   code + OOD ASTs + splits
                               $BUCKET/v22/h1_3seed_ckpts/{best_*.pt, ckpts_manifest.json}               the 15 checkpoints
Outputs (streamed per run):    $BUCKET/v22/h1_3seed_live/<tag>/search_bench_<run>.json(.log), colab_summary_v22_h1_3seed_<tag>.json

  colab run --gpu L4 --timeout 900 --env HF_TOKEN=... --env TINY_RSI_HF_BUCKET=hf://buckets/<org>/tiny-rsi-traces \
      src/scripts/colab_v22_h1_3seed_worker.py --gpu-tag l4 --resume
  python colab_v22_h1_3seed_worker.py --plan-only --gpu-tag a100          # no installs, no GPU, no network

Two-venv isolation as in colab_v21_live_transfer_worker.py: tinygrad-target/.venv (pinned SHA, zero ML deps) does all GPU
measurement; src/.venv is the CPU-only controller. HF_TOKEN is never passed to GPU children and is redacted everywhere.
"""
import argparse, base64, hashlib, json, math, os, re, shutil, signal, statistics, subprocess, sys, tarfile, threading, time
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
CKPT_REL = "v22/h1_3seed_ckpts"
CKPT_MANIFEST = "ckpts_manifest.json"
LIVE_REL = "v22/h1_3seed_live"
SM_COUNT = {"l4": 58, "a100": 108}
GPU_NAMES = (("A100", "a100"), ("L4", "l4"))
SEEDS = (42, 43, 44)
CELLS = {"b2_scratch": "B2_AB2_scratch", "b2_sigreg": "B2_AB2_SIGReg", "jepa_noinvdyn": "JEPA_noInvDyn",
         "jepa_nosigreg": "JEPA_noSIGReg", "jepa_scratch": "JEPA_scratch"}           # insertion order == per-seed run order
PRIMARY_CONTRASTS = [("jepa_scratch", "b2_scratch"), ("jepa_noinvdyn", "jepa_scratch"), ("jepa_nosigreg", "jepa_scratch"),
                     ("b2_sigreg", "b2_scratch")]
CORPUS_REL = "data/phase1_corpus"
OOD_REL = "runs/phase3/ood_transfer_60.json"
SPLITS_REL = "data/splits.json"
N_KERNELS = 60
COMMON_FLAGS = ["--horizon", "6", "--beam-width", "4", "--calibrate", "--cal-mode", "similarity", "--sequential-anchor", "--no-nix"]
RUN_RE = re.compile(r"^(?P<cell>[a-z0-9_]+)_s(?P<seed>\d+)_enc_k4_cal$")

T0 = time.time()
STATE = {"phase": "init", "progress": ""}
SECRETS: list = []

def add_secret(s):
  if s and s not in SECRETS: SECRETS.append(s)

def scrub(s: str) -> str:
  for t in sorted(SECRETS, key=len, reverse=True): s = s.replace(t, "***")
  return re.sub(r"hf_[A-Za-z0-9]{20,}", "***", s)        # belt and braces: any HF user-token-shaped string

def log(*a):
  print(f"[v22-h1 {time.time() - T0:7.0f}s] {scrub(' '.join(str(x) for x in a))}", flush=True)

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

class Telemetry:
  """Passive nvidia-smi sampler (SM/mem clock, temperature) attributed to the currently running search run."""
  Q = "clocks.sm,clocks.mem,temperature.gpu,power.draw"
  def __init__(self, every: float):
    self.every, self.cur, self.samples, self.lock, self.stop = every, None, {}, threading.Lock(), threading.Event()
  def start(self):
    if self.every > 0: threading.Thread(target=self._loop, daemon=True).start()
    return self
  def begin(self, name):
    with self.lock: self.cur = name; self.samples.setdefault(name, [])
  def end(self):
    with self.lock: self.cur = None
  def _loop(self):
    while not self.stop.wait(self.every):
      with self.lock: name = self.cur
      if name is None: continue
      try:
        r = subprocess.run(["nvidia-smi", f"--query-gpu={self.Q}", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=20)
        v = [x.strip() for x in r.stdout.strip().splitlines()[0].split(",")]
        s = {"t": round(time.time() - T0, 1)}
        for k, x in zip(("sm_mhz", "mem_mhz", "temp_c", "power_w"), v):
          try: s[k] = float(x)
          except ValueError: s[k] = None
        with self.lock:
          if self.cur == name: self.samples[name].append(s)
      except Exception: pass
  def stats(self, name) -> dict | None:
    with self.lock: xs = list(self.samples.get(name) or [])
    return telemetry_stats(xs) if xs else None

def telemetry_stats(xs: list) -> dict:
  def col(k): return [s[k] for s in xs if isinstance(s.get(k), (int, float))]
  sm, mem, tc = col("sm_mhz"), col("mem_mhz"), col("temp_c")
  return {"n_samples": len(xs), "median_clock_mhz": statistics.median(sm) if sm else None,
          "min_clock_mhz": min(sm) if sm else None, "max_clock_mhz": max(sm) if sm else None,
          "median_mem_clock_mhz": statistics.median(mem) if mem else None, "max_temp_c": max(tc) if tc else None,
          "median_temp_c": statistics.median(tc) if tc else None}

# ----------------------------------------------------------------------------------------------------------- run plan
def run_name(cell: str, seed: int) -> str: return f"{cell}_s{seed}_enc_k4_cal"
def ckpt_name(cell: str, seed: int) -> str: return f"best_{CELLS[cell]}_f1_s{seed}.pt"

def all_specs() -> list:
  """(name, cell, seed) in interleaved seed order: every cell at s42, then every cell at s43, then s44."""
  return [(run_name(c, s), c, s) for s in SEEDS for c in CELLS]

def parse_run(name: str):
  m = RUN_RE.match(name or "")
  if not m or m.group("cell") not in CELLS: return None
  return m.group("cell"), int(m.group("seed"))

def build_runs(a, root: Path, tag: str) -> list:
  """Every jepa_search.py invocation (argv after the python executable) in execution order, after --only filtering."""
  jl, out, work = root / "src", root / "out" / tag, root / "work"
  specs = all_specs()
  names = [s[0] for s in specs]
  if len(set(names)) != len(names): raise SystemExit(f"duplicate run names: {names}")
  if a.only:
    want = [x.strip() for x in a.only.split(",") if x.strip()]
    bad = [x for x in want if x not in names]
    if bad: raise SystemExit(f"--only: unknown run(s) {bad}; available: {names}")
    specs = [s for s in specs if s[0] in want]                       # plan order is kept, never the --only order
  runs = []
  for name, cell, seed in specs:
    ck = jl / "runs" / CKPT_REL / ckpt_name(cell, seed)
    fname = f"search_bench_{name}.json"
    args = ["envs/tinygrad_rsi/jepa_search.py", "--checkpoint", str(ck), "--corpus", str(jl / CORPUS_REL),
            "--kernels", str(work / "transfer_kernels_60.json"), "--mode", "encoder_score", "--top-k", "4", *COMMON_FLAGS,
            "--splits", str(jl / SPLITS_REL), "--method", name, "--out-dir", str(out), "--out-file", fname,
            "--beam4-cache", str(out / f"beam4_cache_{tag}.json")]
    runs.append({"name": name, "cell": cell, "model": CELLS[cell], "seed": seed, "checkpoint": str(ck), "checkpoint_file": ck.name,
                 "checkpoint_source": f"{a.bucket}/{CKPT_REL}/{ck.name}", "mode": "encoder_score", "top_k": 4, "out_file": fname,
                 "args": args})
  return runs

def plan(a, tok) -> dict:
  tag, root = a.gpu_tag.lower(), Path(a.root)
  runs = build_runs(a, root, tag)
  return {"plan_only": True, "worker": "colab_v22_h1_3seed_worker", "argv": redact(sys.argv), "token_present": bool(tok),
          "bucket": a.bucket, "root": str(root), "tinygrad_sha": TG_SHA, "gpu_tag": tag, "expected_sm_count": SM_COUNT.get(tag),
          "seeds": list(SEEDS), "cells": dict(CELLS), "n_runs": len(runs), "order": "interleaved by seed (s42 -> s43 -> s44)",
          "bundle": f"{a.bucket}/{BUNDLE_REL}/{BUNDLE_NAME}", "ood_kernels": OOD_REL, "n_kernels": N_KERNELS,
          "checkpoints_source": f"{a.bucket}/{CKPT_REL}/", "checkpoints_manifest": f"{a.bucket}/{CKPT_REL}/{CKPT_MANIFEST}",
          "beam4_cache_source": f"{a.bucket}/phase3/{tag}/beam4_cache_{tag}.json",
          "beam4_cache": str(root / "out" / tag / f"beam4_cache_{tag}.json"),
          "upload_to": f"{a.bucket}/{LIVE_REL}/{tag}/",
          "venvs": {"tinygrad": str(root / "tinygrad-target/.venv") + " (zero ML deps, pip install -e)", "controller": str(root / "src/.venv")},
          "guard_relaxations": {"GPU_GUARD_ALLOW_NO_PERSIST": "1", "GPU_GUARD_ALLOW_NAMES": "python,python3,python3.12"},
          "runs": [{**r, "cmd": ["<src/.venv/bin/python>", *r["args"]]} for r in runs],
          "outputs": [r["out_file"] for r in runs] + [f"{r['out_file']}.log" for r in runs] + [summary_name(tag)],
          "budget_min": {"total": a.max_wall_min, "upload_reserve": a.upload_reserve_min, "min_run_s": a.min_run_s}}

def summary_name(tag: str) -> str: return f"colab_summary_v22_h1_3seed_{tag}.json"

# ----------------------------------------------------------------------------------------------------------- metrics / aggregation
def _fin(x) -> bool: return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)

def gmean(xs):
  xs = [x for x in xs if _fin(x) and x > 0]
  return math.exp(sum(math.log(x) for x in xs) / len(xs)) if xs else None

def _mean_std(xs) -> dict:
  xs = [x for x in xs if _fin(x)]
  return {"mean": statistics.fmean(xs) if xs else None, "std": statistics.stdev(xs) if len(xs) > 1 else None, "n": len(xs)}

def kernel_bad(k: dict):
  """Gate-3 bad-candidate definition (== eval/v21_summary.search_stats): a timed candidate that is numerically OK (reason has no
  numerical/compile/error) with a finite time slower than the heuristic. Returns (n_bad, n_numok, n_timed)."""
  bad = numok = timed = 0
  for t in k.get("timed") or []:
    timed += 1
    reason = str(t.get("reason") or "")
    if "numerical" in reason or "compile" in reason or "error" in reason: continue
    if _fin(t.get("us")):
      numok += 1
      if _fin(k.get("heuristic_us")) and t["us"] > k["heuristic_us"]: bad += 1
  return bad, numok, timed

def _pct_of_beam4(ks) -> float | None:
  pv = gmean([k["beam4_best_us"] / k["method_best_us"] for k in ks if k.get("beam4_valid") and _fin(k.get("beam4_best_us"))
              and k["beam4_best_us"] > 0 and _fin(k.get("method_best_us")) and k["method_best_us"] > 0])
  return 100.0 * pv if pv else None

def run_metrics(doc: dict, telemetry: dict | None = None, wall_s: float | None = None) -> dict:
  ks = doc.get("kernels") or []
  bads = [kernel_bad(k) for k in ks]
  n_bad, n_numok, n_timed = (sum(b[i] for b in bads) for i in range(3))
  mw = sum(float(k.get("method_wall_s") or 0.0) for k in ks if _fin(k.get("method_wall_s")))
  bw = sum(float(k.get("beam4_wall_s") or 0.0) for k in ks if _fin(k.get("beam4_wall_s")))
  tel = telemetry or {}
  return {"method": doc.get("method"), "checkpoint_sha256": doc.get("checkpoint_sha256"), "checkpoint_name": doc.get("checkpoint_name"),
          "model_class": doc.get("model_class"), "n_kernels": len(ks), "errors": len(doc.get("errors") or []),
          "valid_n": sum(bool(k.get("valid")) for k in ks),
          "bad_cand_count": n_bad, "bad_cand_denominator": n_numok, "n_timed": n_timed, "bad_cand_rate": (n_bad / n_numok) if n_numok else None,
          "geomean_speedup_vs_heuristic": gmean([k.get("speedup_vs_heuristic") for k in ks]),
          "pct_of_beam4": _pct_of_beam4(ks), "n_beam4_valid": sum(bool(k.get("beam4_valid")) for k in ks),
          "total_search_s": mw, "beam4_wall_s": bw, "wall_ratio_vs_beam4": (mw / bw) if bw > 0 else None,
          "fallback_heuristic": sum(bool(k.get("fallback_heuristic")) for k in ks), "tc_used": sum(bool(k.get("tc_used")) for k in ks),
          "median_clock_mhz": tel.get("median_clock_mhz"), "max_temp_c": tel.get("max_temp_c"),
          "telemetry_samples": tel.get("n_samples", 0), "run_wall_s": wall_s}

SEED_METRICS = ("valid_n", "bad_cand_rate", "bad_cand_count", "geomean_speedup_vs_heuristic", "pct_of_beam4", "total_search_s",
                "wall_ratio_vs_beam4", "median_clock_mhz", "max_temp_c")

def cell_seed_stats(per_run: dict) -> dict:
  """Per cell: 3-seed mean +- sample std (ddof=1) of every per-run metric (one value per seed)."""
  out = {}
  for cell in CELLS:
    rows = {}
    for name, m in per_run.items():
      p = parse_run(name)
      if p and p[0] == cell: rows[p[1]] = m
    seeds = sorted(rows)
    c = {"model": CELLS[cell], "seeds": seeds, "n_seeds": len(seeds), "complete": seeds == list(SEEDS)}
    for k in SEED_METRICS:
      c[k] = {**_mean_std([rows[s].get(k) for s in seeds]), "values": {str(s): rows[s].get(k) for s in seeds}}
    out[cell] = c
  return out

def _pairs(docs: dict, cell: str) -> dict:
  """(seed, kernel_hash) -> kernel record for every run of `cell`."""
  out = {}
  for name, d in docs.items():
    p = parse_run(name)
    if p and p[0] == cell:
      for k in d.get("kernels") or []: out[(p[1], k["kernel_hash"])] = k
  return out

def fisher_exact_2x2(a: int, b: int, c: int, d: int) -> dict:
  """Two-sided exact Fisher test of [[a, b], [c, d]] (same convention as scipy.stats.fisher_exact)."""
  r1, c1, n = a + b, a + c, a + b + c + d
  lo, hi = max(0, c1 - (n - r1)), min(r1, c1)
  denom = math.comb(n, c1)
  pmf = {x: math.comb(r1, x) * math.comb(n - r1, c1 - x) / denom for x in range(lo, hi + 1)}
  p_obs = pmf.get(a, 0.0)
  p = min(1.0, sum(v for v in pmf.values() if v <= p_obs * (1 + 1e-7)))
  orat = (a * d) / (b * c) if b * c else (math.inf if a * d else math.nan)
  try:
    from scipy.stats import fisher_exact
    p_sc = float(fisher_exact([[a, b], [c, d]], alternative="two-sided")[1])
  except Exception: p_sc = None
  return {"table": [[a, b], [c, d]], "odds_ratio": orat if math.isfinite(orat) else None, "p": p, "p_scipy": p_sc}

def wilcoxon_p(diffs) -> dict:
  d = [x for x in diffs if _fin(x)]
  nz = [x for x in d if x != 0]
  out = {"n": len(d), "n_nonzero": len(nz), "p": None, "statistic": None}
  if len(nz) < 1: return out
  try:
    from scipy.stats import wilcoxon
    r = wilcoxon(d, zero_method="wilcox", alternative="two-sided")
    out.update(p=float(r.pvalue), statistic=float(r.statistic))
  except ImportError: out["note"] = "scipy unavailable"
  except Exception as e: out["note"] = f"{type(e).__name__}: {e}"
  return out

def pooled_cell(docs: dict, cell: str) -> dict:
  P = _pairs(docs, cell); ks = list(P.values())
  bads = [kernel_bad(k) for k in ks]
  n_bad, n_numok = sum(b[0] for b in bads), sum(b[1] for b in bads)
  mw = sum(float(k.get("method_wall_s") or 0.0) for k in ks if _fin(k.get("method_wall_s")))
  bw = sum(float(k.get("beam4_wall_s") or 0.0) for k in ks if _fin(k.get("beam4_wall_s")))
  sp = [k.get("speedup_vs_heuristic") for k in ks]
  vs_b4 = [math.log(k["method_best_us"] / k["beam4_best_us"]) for k in ks if k.get("beam4_valid") and _fin(k.get("beam4_best_us"))
           and k["beam4_best_us"] > 0 and _fin(k.get("method_best_us")) and k["method_best_us"] > 0]
  return {"n_pairs": len(P), "pairs_expected": len(SEEDS) * N_KERNELS, "complete": len(P) == len(SEEDS) * N_KERNELS,
          "seeds": sorted({s for s, _ in P}), "valid_n": sum(bool(k.get("valid")) for k in ks),
          "bad_cand_count": n_bad, "bad_cand_denominator": n_numok, "bad_cand_rate": (n_bad / n_numok) if n_numok else None,
          "geomean_speedup_vs_heuristic": gmean(sp), "pct_of_beam4": _pct_of_beam4(ks),
          "frac_pairs_faster_than_heuristic": (sum(_fin(x) and x > 1 for x in sp) / len(sp)) if sp else None,
          "total_search_s": mw, "beam4_wall_s": bw, "wall_ratio_vs_beam4": (mw / bw) if bw > 0 else None,
          "wilcoxon_log_speedup_vs_heuristic": wilcoxon_p([math.log(x) for x in sp if _fin(x) and x > 0]),
          "wilcoxon_log_time_vs_beam4": wilcoxon_p(vs_b4)}

def compare_cells(docs: dict, a: str, b: str) -> dict:
  """a vs b over matched (seed, kernel) pairs: paired Wilcoxon on log speedup + on per-pair bad fraction, Fisher on bad counts."""
  A, B = _pairs(docs, a), _pairs(docs, b)
  keys = sorted(set(A) & set(B))
  dl, dbad = [], []
  for key in keys:
    sa, sb = A[key].get("speedup_vs_heuristic"), B[key].get("speedup_vs_heuristic")
    if _fin(sa) and _fin(sb) and sa > 0 and sb > 0: dl.append(math.log(sa) - math.log(sb))
    ba, bb = kernel_bad(A[key]), kernel_bad(B[key])
    if ba[1] and bb[1]: dbad.append(ba[0] / ba[1] - bb[0] / bb[1])
  ca = [kernel_bad(A[k]) for k in keys]; cb = [kernel_bad(B[k]) for k in keys]
  bad_a, ok_a = sum(x[0] for x in ca), sum(x[1] for x in ca)
  bad_b, ok_b = sum(x[0] for x in cb), sum(x[1] for x in cb)
  return {"a": a, "b": b, "n_pairs": len(keys), "n_speedup_pairs": len(dl),
          "geomean_ratio_a_over_b": math.exp(statistics.fmean(dl)) if dl else None,
          "wins_a": sum(x > 0 for x in dl), "losses_a": sum(x < 0 for x in dl), "ties": sum(x == 0 for x in dl),
          "wilcoxon_log_speedup": wilcoxon_p(dl),
          "bad_cand_rate_a": bad_a / ok_a if ok_a else None, "bad_cand_rate_b": bad_b / ok_b if ok_b else None,
          "bad_cand_rate_diff": (bad_a / ok_a - bad_b / ok_b) if ok_a and ok_b else None,
          "fisher_bad_cand": fisher_exact_2x2(bad_a, ok_a - bad_a, bad_b, ok_b - bad_b) if ok_a and ok_b else None,
          "wilcoxon_pair_bad_frac": wilcoxon_p(dbad)}

DEFINITIONS = {
  "bad_cand_rate": "Gate-3 (eval/v21_summary.search_stats): bad = timed candidate whose reason has no numerical/compile/error and whose finite "
                   "us > heuristic_us; rate = bad / numerically-OK timed candidates",
  "geomean_speedup_vs_heuristic": "geomean of per-kernel speedup_vs_heuristic over all kernels (heuristic fallback = 1.0x)",
  "pct_of_beam4": "100 * geomean(beam4_best_us / method_best_us) over BEAM=4-valid kernels",
  "total_search_s": "sum of per-kernel method_wall_s", "wall_ratio_vs_beam4": "sum(method_wall_s) / sum(beam4_wall_s)",
  "median_clock_mhz / max_temp_c": "passive nvidia-smi samples taken while the run's jepa_search process was alive",
  "cells": "3-seed mean and sample std (ddof=1) over the per-run values",
  "pooled": "all (seed, kernel) pairs of a cell (3 x 60 = 180); bad rate = sum(bad) / sum(numerically-OK timed)",
  "comparisons": "matched (seed, kernel) pairs: two-sided paired Wilcoxon (zero_method=wilcox) on log speedup and per-pair bad fraction; "
                 "two-sided exact Fisher on [[bad_a, ok_a], [bad_b, ok_b]] candidate counts"}

def aggregate(docs: dict, telemetry: dict | None = None, walls: dict | None = None) -> dict:
  telemetry, walls = telemetry or {}, walls or {}
  runs = {n: run_metrics(d, telemetry.get(n), walls.get(n)) for n, d in docs.items() if parse_run(n)}
  order = [n for n, _, _ in all_specs()]
  runs = {n: runs[n] for n in order if n in runs}
  pairs = [*PRIMARY_CONTRASTS] + [(a, b) for i, a in enumerate(CELLS) for b in list(CELLS)[i + 1:]
                                  if (a, b) not in PRIMARY_CONTRASTS and (b, a) not in PRIMARY_CONTRASTS]
  try: import scipy; sv = scipy.__version__
  except Exception: sv = None
  return {"definitions": DEFINITIONS, "scipy": sv, "n_runs": len(runs), "runs": runs, "cells": cell_seed_stats(runs),
          "pooled": {c: pooled_cell(docs, c) for c in CELLS},
          "comparisons": {f"{a}__vs__{b}": {**compare_cells(docs, a, b), "primary": (a, b) in PRIMARY_CONTRASTS} for a, b in pairs}}

def complete_result(path, spec, kernels, digest) -> bool:
  """A finished, uploadable result: right method/ckpt/mode, calibrated, k=4 and exactly the 60 frozen OOD kernels (no errors)."""
  try:
    d = json.loads(Path(path).read_text()); ks = d["kernels"]
    return (d["method"] == spec["name"] and d["checkpoint_sha256"] == digest and d["mode"] == spec["mode"] and
            bool(d["calibrated"]) and d["top_k"] == spec["top_k"] and len(ks) == len(kernels) == N_KERNELS and not d.get("errors") and
            {r["kernel_hash"] for r in ks} == set(kernels) and any(r.get("valid") for r in ks))
  except (OSError, ValueError, KeyError, TypeError): return False

def beam4_coverage(cache: Path, kernels: list) -> dict:
  try: c = json.loads(cache.read_text()) if cache.exists() else {}
  except Exception as e: return {"error": str(e)}
  have = [h for h in kernels if h in c]
  return {"entries": len(c), "covered": len(have), "of": len(kernels), "valid": sum(bool(c[h].get("valid")) for h in have),
          "missing": [h[:12] for h in kernels if h not in c], "sha256": sha256_file(cache) if cache.exists() else None,
          "entries_digest": hashlib.sha256(json.dumps({h: c[h] for h in have}, sort_keys=True).encode()).hexdigest()}

def verify_checkpoints(manifest: dict, ck_dir: Path, names: list) -> dict:
  """sha256 of every downloaded checkpoint vs ckpts_manifest.json (+ the manifest's own sm_120-only attestation)."""
  files = manifest.get("files") or {}
  res, bad = {}, []
  if not manifest.get("all_sm120_only"): bad.append("manifest: all_sm120_only is not true")
  for n in names:
    rec = files.get(n)
    if rec is None: bad.append(f"{n}: not in manifest"); continue
    p = ck_dir / n
    got = sha256_file(p) if p.exists() else None
    res[n] = {"sha256": got, "expected": rec.get("sha256"), "ok": got == rec.get("sha256"), "sm120_only": bool(rec.get("sm120_only"))}
    if not res[n]["ok"]: bad.append(f"{n}: sha256 {got} != {rec.get('sha256')}")
    if not res[n]["sm120_only"]: bad.append(f"{n}: manifest does not attest sm_120-only")
  return {"ok": not bad, "files": res, "problems": bad}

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

# ----------------------------------------------------------------------------------------------------------- provisioning (== v21 live worker)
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
          "'pyarrow':pyarrow.__version__,'numpy':numpy.__version__,'scipy':scipy.__version__,'huggingface_hub':huggingface_hub.__version__}))")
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

# ----------------------------------------------------------------------------------------------------------- main
def build_parser():
  ap = argparse.ArgumentParser(description="tiny-rsi v2.2 H1 same-session 3-seed live causal replication worker")
  ap.add_argument("--bucket", default=DEFAULT_BUCKET, help="default: $TINY_RSI_HF_BUCKET")
  ap.add_argument("--gpu-tag", required=True, choices=sorted(SM_COUNT), help="GPU class of this Colab session (checked vs nvidia-smi)")
  ap.add_argument("--hf-token-b64", default=None, help="discouraged (prefer `colab run --env HF_TOKEN=...`)")
  ap.add_argument("--only", default=None, help="comma-separated run names to keep (execution order is always the interleaved plan order)")
  ap.add_argument("--resume", action="store_true", help=f"pull $BUCKET/{LIVE_REL}/<tag>/ first and skip runs whose JSON is complete (60 kernels)")
  ap.add_argument("--min-run-s", type=float, default=300, help="skip a run when less budget than this is left")
  ap.add_argument("--max-wall-min", type=float, default=270); ap.add_argument("--upload-reserve-min", type=float, default=10)
  ap.add_argument("--root", default="/tmp/tiny-rsi"); ap.add_argument("--heartbeat-s", type=float, default=60)
  ap.add_argument("--telemetry-s", type=float, default=15, help="nvidia-smi clock/temperature sampling period during runs (0 = off)")
  ap.add_argument("--plan-only", action="store_true", help="print the resolved plan and exit (no installs, no GPU, no network)")
  return ap

def get_token(a):
  tok = os.environ.get("HF_TOKEN") or None
  if not tok and a.hf_token_b64:
    add_secret(a.hf_token_b64); tok = base64.b64decode(a.hf_token_b64).decode().strip()
  for s in (a.hf_token_b64, tok): add_secret(s)
  if tok: add_secret(base64.b64encode(tok.encode()).decode())
  return tok

def main(argv=None) -> int:
  a = build_parser().parse_args(argv)
  tok = get_token(a)
  if a.plan_only: print(json.dumps(redact(plan(a, tok)), indent=1)); return 0
  if os.environ.get("CUDA_VISIBLE_DEVICES") == "": log("live run disabled: CUDA_VISIBLE_DEVICES is empty"); return 2
  if not tok: log("ERROR: no HF token (set HF_TOKEN via `colab run --env`)"); return 2
  tag = a.gpu_tag.lower()
  root = Path(a.root).resolve(); jl = root / "src"; out = root / "out" / tag; work = root / "work"
  deadline = T0 + a.max_wall_min * 60; remaining = lambda: deadline - time.time()
  for d in (out, work): d.mkdir(parents=True, exist_ok=True)
  env = dict(os.environ, HF_TOKEN=tok, HF_HUB_DISABLE_PROGRESS_BARS="1", PYTHONUNBUFFERED="1", UV_NO_PROGRESS="1"); env.pop("PYTHONPATH", None)
  dest = f"{a.bucket}/{LIVE_REL}/{tag}"
  summary = {"worker": "colab_v22_h1_3seed_worker", "argv": redact(sys.argv), "bucket": a.bucket, "tinygrad_sha": TG_SHA, "gpu_tag": tag,
             "upload_to": dest + "/", "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "steps": {}, "errors": [],
             "warnings": [], "ok": False, "final": False}
  stop = threading.Event(); threading.Thread(target=heartbeat, args=(stop, a.heartbeat_s), daemon=True).start()
  tel = Telemetry(a.telemetry_s).start()
  hf, docs, walls, tel_prev = None, {}, {}, {}
  sp = out / summary_name(tag)

  def step(name):
    STATE["phase"] = name; STATE["progress"] = ""; summary["steps"][name] = {"t_start": round(time.time() - T0, 1)}; log(f"== {name}")
    return summary["steps"][name]
  def write_summary():
    telem = {**tel_prev, **{n: tel.stats(n) for n in list(tel.samples) if tel.stats(n)}}
    try: summary["aggregate"] = aggregate(docs, telem, walls)
    except Exception as e: summary["aggregate"] = {"error": f"{type(e).__name__}: {e}"}
    summary["telemetry"] = telem
    sp.write_text(json.dumps(redact(summary), indent=1, default=str)); return sp
  def done(rec, **kw): rec.update(kw, t_end=round(time.time() - T0, 1)); write_summary()
  def push_files(*files):
    """Stream individual files to $BUCKET/v22/h1_3seed_live/<tag>/ immediately (the summary is always re-pushed too)."""
    if not hf: return None
    rcs = {}
    for f in [*files, write_summary()]:
      if Path(f).exists():
        rcs[Path(f).name] = sh([hf, "buckets", "cp", str(f), f"{dest}/{Path(f).name}"], env=env, quiet=True, timeout=600, check=False)
    bad = {k: v for k, v in rcs.items() if v != 0}
    if bad: summary["warnings"].append(f"upload rc!=0: {bad}")
    log(f"pushed -> {dest}/ {rcs}"); return rcs
  rc_final = 1
  try:
    r = step("detect_gpu")
    gpu = detect_gpu(); summary["gpu"] = gpu
    summary["gpu_tag_matches_name"] = tag_from_name(gpu["name"]) == tag
    if not summary["gpu_tag_matches_name"]: raise StepError(f"GPU tag mismatch: --gpu-tag {tag} vs {gpu['name']}")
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
    ck_dir = jl / "runs" / CKPT_REL; ck_dir.mkdir(parents=True, exist_ok=True)
    sh([hf, "buckets", "cp", f"{a.bucket}/{CKPT_REL}/{CKPT_MANIFEST}", str(ck_dir / CKPT_MANIFEST)], env=env, quiet=True)
    manifest = json.loads((ck_dir / CKPT_MANIFEST).read_text())
    need = list(dict.fromkeys(x["checkpoint_file"] for x in runs))
    for n in need: sh([hf, "buckets", "cp", f"{a.bucket}/{CKPT_REL}/{n}", str(ck_dir / n)], env=env, quiet=True, timeout=1200)
    ver = verify_checkpoints(manifest, ck_dir, need)
    if not ver["ok"]: raise StepError(f"checkpoint verification failed: {ver['problems']}")
    log(f"checkpoints: {len(need)} sha256-verified against {CKPT_MANIFEST}")
    ck_unique = {Path(n).stem: str(ck_dir / n) for n in need}
    ck = smoke_checkpoints(jv["python"], jl, env, ck_unique)
    if not ck["ok"]:
      log("checkpoint smoke test failed with system torch -> fresh 3.12 venv + CPU torch 2.14"); log(ck["error"][-600:])
      jv = provision_jepa(root, uv, cpu_env, force_fresh=True); ck = smoke_checkpoints(jv["python"], jl, env, ck_unique)
      if not ck["ok"]: raise StepError("checkpoint load failed: " + ck["error"][-600:])
    mism = [k for k, m in ck["models"].items() if m.get("checkpoint_sha256") not in (None, ver["files"][f"{k}.pt"]["sha256"])]
    if mism: raise StepError(f"jepa_search checkpoint_meta sha256 != manifest for {mism}")
    done(r, tools=tools, bundle=bundle, tinygrad_venv=tgv, jepa_venv=jv, checkpoint_verification=ver,
         checkpoints={k: {f: m.get(f) for f in ("model_class", "checkpoint_kind", "checkpoint_name", "has_predictor", "checkpoint_sha256")}
                      for k, m in ck["models"].items()})

    cuda_path = next((p for p in ("/usr/local/cuda", "/opt/cuda") if Path(p).exists()), "/usr/local/cuda")
    run_env = dict(env, **guard_env, IN_NIX_SHELL="colab-ubuntu", CUDA_PATH=cuda_path, CC="clang", OMP_NUM_THREADS="4",
                   LD_LIBRARY_PATH=":".join(x for x in ["/usr/lib64-nvidia", f"{cuda_path}/lib64", env.get("LD_LIBRARY_PATH", "")] if x))
    run_env.pop("CUDA_VISIBLE_DEVICES", None); run_env.pop("HF_TOKEN", None)   # GPU children never need the token
    jpy, tpy = jv["python"], tgv["python"]

    r = step("inputs")
    ood = json.loads((jl / OOD_REL).read_text()); ks = [k["kernel_hash"] for k in ood["kernels"]]
    if len(ks) != N_KERNELS or len(set(ks)) != N_KERNELS: raise StepError(f"ood_transfer_60.json has {len(ks)} kernels")
    (work / "transfer_kernels_60.json").write_text(json.dumps(ks))
    if a.resume:
      # only finished search results come back into out/; the previous summary goes to work/ (the local one is newer)
      sh([hf, "buckets", "sync", dest, str(out), "--include", "search_bench_*"], env=env, quiet=True, timeout=900, check=False)
      log(f"resume: existing={[p.name for p in sorted(out.glob('search_bench_*.json'))]}")
      prev_p = work / f"prev_{summary_name(tag)}"
      sh([hf, "buckets", "cp", f"{dest}/{summary_name(tag)}", str(prev_p)], env=env, quiet=True, timeout=600, check=False)
      try:
        prev = json.loads(prev_p.read_text())
        tel_prev.update({k: v for k, v in (prev.get("telemetry") or {}).items() if v})
        walls.update({k: v["run_wall_s"] for k, v in ((prev.get("aggregate") or {}).get("runs") or {}).items() if v.get("run_wall_s")})
      except Exception: pass
    cache = out / f"beam4_cache_{tag}.json"; src = f"{a.bucket}/phase3/{tag}/{cache.name}"
    sh([hf, "buckets", "cp", src, str(cache)], env=env, quiet=True, timeout=600)      # always the frozen phase3 reference
    cov = beam4_coverage(cache, ks); r["beam4_cache"] = {"source": src, "at_start": cov}
    if "error" in cov or cov["covered"] != len(ks) or not cov["valid"]: raise StepError(f"invalid or incomplete BEAM=4 reference: {cov}")
    cache_digest = cov["entries_digest"]          # content of the 60 frozen reference entries (file re-serialisation is harmless)
    done(r, n_kernels=len(ks), kernels_sha256=hashlib.sha256(json.dumps(ks).encode()).hexdigest())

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

    r = step("search_runs"); recs_runs = []; r["runs"] = recs_runs
    for i, spec in enumerate(runs):
      fname = spec["out_file"]; fp = out / fname; lf = out / f"{fname}.log"
      digest = ver["files"][spec["checkpoint_file"]]["sha256"]
      if a.resume and complete_result(fp, spec, ks, digest):
        docs[spec["name"]] = json.loads(fp.read_text())
        recs_runs.append({"name": spec["name"], "file": fname, "resumed": True}); log(f"skip existing {fname}"); continue
      left = remaining() - a.upload_reserve_min * 60
      if left < a.min_run_s:
        recs_runs.append({"name": spec["name"], "file": fname, "skipped": "budget"}); summary["errors"].append(f"{fname}: skipped (budget)"); continue
      STATE["progress"] = f"{spec['name']} ({i + 1}/{len(runs)}) left={left / 60:.0f}min"
      for f in (fp, lf):
        if f.exists(): f.unlink()
      t = time.time(); tel.begin(spec["name"])
      try: rc = sh([jpy, *spec["args"]], env=run_env, cwd=str(jl), timeout=left, check=False, logfile=str(lf))
      finally: tel.end()
      walls[spec["name"]] = round(time.time() - t, 1)
      rec = {"name": spec["name"], "file": fname, "returncode": rc, "wall_s": walls[spec["name"]], "timed_out": rc == -9,
             "cmd": ["python", *spec["args"]], "telemetry": tel.stats(spec["name"])}
      if fp.exists():
        ok = complete_result(fp, spec, ks, digest); rec["complete"] = ok
        if not ok: summary["errors"].append(f"{fname}: incomplete or unusable result")
        try: docs[spec["name"]] = json.loads(fp.read_text())
        except Exception as e: summary["errors"].append(f"{fname}: unreadable: {e}")
        if rc != 0: summary["errors"].append(f"{fname}: rc={rc} (partial output kept)")
      else: summary["errors"].append(f"{fname}: no output (rc={rc})")
      after = beam4_coverage(cache, ks); rec["beam4_reference_unchanged"] = after.get("entries_digest") == cache_digest
      if not rec["beam4_reference_unchanged"]: summary["warnings"].append(f"{fname}: BEAM=4 reference cache changed during the run")
      recs_runs.append(rec)
      m = run_metrics(docs[spec["name"]], rec["telemetry"], walls[spec["name"]]) if spec["name"] in docs else {}
      log(json.dumps({k: m.get(k) for k in ("method", "valid_n", "bad_cand_rate", "geomean_speedup_vs_heuristic", "pct_of_beam4",
                                              "wall_ratio_vs_beam4", "median_clock_mhz", "max_temp_c")}, default=str))
      push_files(fp, lf)                                     # incremental: this run's JSON + log (+ refreshed partial summary)
    done(r)
    missing = [x["name"] for x in runs if x["name"] not in docs]
    if missing: summary["warnings"].append(f"runs without results: {missing}")
    summary["ok"] = not summary["errors"]; rc_final = 0 if summary["ok"] else 1
  except Exception as e:
    import traceback
    summary["errors"].append(f"{type(e).__name__}: {e}"); summary["traceback"] = traceback.format_exc()[-3000:]; log(f"FAILED: {type(e).__name__}: {e}")
  finally:
    summary["final"] = True
    summary["wall_s"] = round(time.time() - T0, 1); summary["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    try: write_summary(); push_files()
    except Exception as e:
      summary["ok"] = False; rc_final = 1; summary["errors"].append(f"final upload failed: {e}")
      try: write_summary()
      except Exception: pass
    stop.set(); tel.stop.set()
    log(f"done ok={summary['ok']} runs={len(docs)} errors={summary['errors']} warnings={summary['warnings']} -> {dest}/")
  return rc_final

if __name__ == "__main__":
  _rc = main()
  if _rc: raise SystemExit(_rc)   # inside the Colab kernel a SystemExit(0) is noise; only raise on failure
