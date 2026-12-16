#!/usr/bin/env python3
"""V2 cross-vendor search transfer: RTX 5060 Ti (CUDA sm_120)-trained AB2 checkpoints -> Apple M1 Max (DEV=METAL) -- Worker V2-C-Metal.

Question: do best_jepa_ab2.pt / best_supervised_ab2.pt (trained 100% on NVIDIA CUDA traces, zero Apple data) still pick fast tinygrad
schedules when the compiler backend + GPU vendor change to Metal on an M1 Max? Same 60 test_ood kernels (ood_transfer_60.json), same
search settings as the Colab L4 / A100 transfer runs (top-k 4, horizon 6, beam width 4, cal-mode similarity, sequential anchor).

One file, several roles (stdlib only at module level; tinygrad / torch only inside the remote modes that run in their own venvs):
  LOCAL orchestrator (Linux, CUDA_VISIBLE_DEVICES="", never touches the local GPU): ships code + checkpoints + the 60-kernel corpus slice to
    <mac-host>:~/tiny-rsi-metal/transfer, runs every remote step detached as `nohup caffeinate -dimsu bash <script>` (polled,
    log mirrored), fetches results into src/runs/v2/metal_transfer/, converts timed transitions to an ISOLATED Lance dataset
    (traces_metal.lance, never merged into data/traces.lance) and writes the statistical audit.
  REMOTE modes (`--remote <mode>` on the Mac; all state inside ~/tiny-rsi-metal, XDG_CACHE_HOME/TMPDIR/UV_CACHE_DIR redirected there):
    helper    (venv-tg: CPython 3.12, ZERO packages, tinygrad @ d9597fdd7 via PYTHONPATH, DEV=METAL) JSON-lines RPC server implementing
              jepa_search's backend contract (load | expand | validate | time | beam4 | set_tag | quit) by subclassing jepa_search._Helper
              and REPLACING (in this process only, tg_worker.py is not edited) its two CUDA-only pieces:
                tg_worker.DirectLaunch -> MetalLaunch (tinygrad's standard HCQ link of the program, profile=True)
                tg_worker.ClockWindow  -> MetalWindow (no GPU clock telemetry on macOS without root: logs a reference-kernel drift proxy)
              Timing (MetalTimer): Device.synchronize(); persistent 96 MiB read+write scrub kernel; synchronize; one launch whose duration is
              the GPU timestamp pair tinygrad's own time_call()/BEAM uses (exec_hcq, wait=True); synchronize. warmup=2, repeats=11 by
              default, median + IQR + CV% per schedule. Full launch grid (allow_test_size=False). Numerical check = tg_worker.KernelBench
              (UNOPTIMIZED noopt reference, poisoned outputs, strict TOL / explicit TC_TOL) unchanged.
              Hard limits: compile of one candidate > --cand-timeout-s (15 s) -> error; BEAM=4 beam_search > --beam-timeout-s (120 s) ->
              beam4 invalid ("timeout"), worker pool recycled.
    beam4ref  (venv-tg, stdlib controller) Step A: per kernel live heuristic (hand_coded_optimizations) + BEAM=4 -> beam4_cache_metal.json
              (exact jepa_search --beam4-cache format) + beam4_ref_metal.json (per-kernel medians/IQR/CV%, wall, skips, timeouts).
    search    (jepa-venv: CPU torch 2.14.1 + numpy + scipy, never imports tinygrad) Step B: jepa_search.JepaBeamSearcher on CPU with a
              MetalBackend (RPC client with per-call timeouts; a hung helper is killed + restarted and the kernel is recorded as an error).
  Every timed schedule (heuristic, BEAM=4 pick, every search candidate) is appended to traces_metal.jsonl on the Mac.

  CUDA_VISIBLE_DEVICES="" src/.venv/bin/python src/scripts/metal_transfer_runner.py --plan-only
  CUDA_VISIBLE_DEVICES="" src/.venv/bin/python src/scripts/metal_transfer_runner.py --steps provision estimate
  CUDA_VISIBLE_DEVICES="" src/.venv/bin/python src/scripts/metal_transfer_runner.py --steps beam4 search fetch lance audit --subset all60
"""
from __future__ import annotations
import argparse, hashlib, json, math, os, random, select, shlex, signal, statistics, subprocess, sys, tarfile, time, uuid
from pathlib import Path

HOST = os.environ.get("TINY_RSI_MAC_SSH") or os.environ.get("TINY_RSI_METAL_HOST") or "user@apple-silicon-host"   # --host overrides
REMOTE_DIRNAME = "tiny-rsi-metal"
TG_SHA = "d9597fdd7bdf485cd24957164503076a3d83be30"
GPU_ID = "apple-m1-max-24c"
GPU_SPEC = [24.0, 24.0, 400.0, 10.4, 5.2, 32.0, 32.0, 7.0]   # [cores, L2/SLC-ish MB, GB/s, fp16 TF, fp32 TF, smem KB, mem GB, "cc"] (mission-given)
BACKEND_MODE = "metal"
L2_SCRUB_BYTES = 96 * 1024 * 1024
CKPTS = {"jepa_ab2": "runs/phase2/jepa_ab2/best_jepa_ab2.pt", "supervised_ab2": "runs/phase2/supervised_ab2/best_supervised_ab2.pt"}
# (output tag, checkpoint key, mode, calibrate) -- method name inside the JSON = tag without the _cal/_nocal suffix (as on L4 / A100)
RUNS = [("jepa_ab2_encoder_k4_cal", "jepa_ab2", "encoder_score", True), ("supervised_ab2_encoder_k4_cal", "supervised_ab2", "encoder_score", True),
        ("jepa_ab2_latent_k4_cal", "jepa_ab2", "latent_rollout", True), ("jepa_ab2_encoder_k4_nocal", "jepa_ab2", "encoder_score", False)]
SEARCH_KW = {"top_k": 4, "horizon": 6, "beam_width": 4, "cal_mode": "similarity", "sequential_anchor": True}
FAMILIES = ("llama", "whisper", "moe_synth")
HERE = Path(__file__).resolve().parent
JEPA_LAB = HERE.parent
LOCAL_OUT = JEPA_LAB / "runs" / "v2" / "metal_transfer"
OOD60 = JEPA_LAB / "runs" / "phase3" / "ood_transfer_60.json"
CORPUS = JEPA_LAB / "runs" / "phase3" / "corpus_360"
SPLITS = JEPA_LAB / "data" / "splits.json"
SHIP_CODE = ["scripts/metal_transfer_runner.py", "envs/__init__.py", "envs/tinygrad_rsi/__init__.py", "envs/tinygrad_rsi/jepa_search.py",
             "envs/tinygrad_rsi/tg_worker.py", "envs/tinygrad_rsi/canonicalize.py"]
# cross-hardware reference runs (same 60 kernels, same checkpoints, same search settings) for the 4-target table
XHW = {"rtx5060ti": JEPA_LAB / "runs" / "phase2" / "search_ab2", "l4": JEPA_LAB / "runs" / "phase3" / "l4", "a100": JEPA_LAB / "runs" / "phase3" / "a100"}

def now(): return time.strftime("%Y-%m-%dT%H:%M:%S%z")
def jdump(path, obj):
  path = Path(path); path.parent.mkdir(parents=True, exist_ok=True); tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
  tmp.write_text(json.dumps(_clean(obj), indent=1, default=str, allow_nan=False)); os.replace(tmp, path)
def _clean(x):
  if isinstance(x, dict): return {k: _clean(v) for k, v in x.items()}
  if isinstance(x, (list, tuple)): return [_clean(v) for v in x]
  if isinstance(x, float) and not math.isfinite(x): return None
  return x
def sha256_file(p) -> str:
  h = hashlib.sha256()
  with open(p, "rb") as f:
    for ch in iter(lambda: f.read(1 << 20), b""): h.update(ch)
  return h.hexdigest()

def stats(xs) -> dict:
  """median + IQR (inclusive quartiles) + CV% (sample stdev / mean) of raw repeat times."""
  xs = sorted(float(x) for x in xs if x is not None and math.isfinite(float(x)))
  n = len(xs)
  if n == 0: return {"n": 0, "median": None, "q1": None, "q3": None, "iqr": None, "cv_pct": None}
  q = statistics.quantiles(xs, n=4, method="inclusive") if n > 1 else [xs[0]] * 3
  mean = statistics.fmean(xs); sd = statistics.stdev(xs) if n > 1 else 0.0
  return {"n": n, "median": statistics.median(xs), "q1": q[0], "q3": q[2], "iqr": q[2] - q[0], "cv_pct": 100.0 * sd / mean if mean > 0 else None,
          "min": xs[0], "max": xs[-1]}

def select_kernels(ood: dict, subset: str) -> list[dict]:
  """'all60' -> the 60 kernels in ood_transfer_60.json order; 'strat30' -> the deterministic FIRST 10 per family (file order, no choice)."""
  ks = list(ood["kernels"])
  if subset == "all60": return ks
  if subset == "strat30":
    out = []
    for fam in FAMILIES: out += [k for k in ks if k["model_family"] == fam][:10]
    return out
  if subset == "estimate3":   # one mid-stratum kernel per family (stratum 10 of 0..19): a representative wall-time probe
    return [next(k for k in ks if k["model_family"] == fam and k["stratum"] == 10) for fam in FAMILIES]
  raise ValueError(f"unknown subset {subset!r}")

# ====================================================================================================== RPC client (stdlib)
class MetalBackend:
  """jepa_search backend contract (load/expand/validate/time/beam4) over the venv-tg helper's stdin/stdout, with hard per-call timeouts.
  A call that times out kills the helper (process group) and raises TimeoutError; the next call transparently restarts it."""
  T = {"ready": 300.0, "load": 420.0, "expand": 300.0, "validate": 300.0, "time_per": 90.0, "time_base": 60.0, "beam4": 420.0, "set_tag": 30.0}
  def __init__(self, cmd: list[str], env: dict | None = None, stderr_path: str | None = None, tag: str = "", timeouts: dict | None = None):
    self.cmd, self.env, self.stderr_path, self.tag = cmd, env, stderr_path, tag
    self.T = {**MetalBackend.T, **(timeouts or {})}; self.p = None; self.restarts = 0; self.timeouts: list[dict] = []
  def _start(self):
    errf = open(self.stderr_path, "ab") if self.stderr_path else subprocess.DEVNULL
    self.p = subprocess.Popen(self.cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=errf, env=self.env, start_new_session=True)
    self._buf = b""
    first = self._readline(self.T["ready"])
    if not first or not json.loads(first).get("ready"): raise RuntimeError(f"helper failed to start: {first!r}")
    if self.tag: self._raw("set_tag", self.T["set_tag"], tag=self.tag)
  def _readline(self, timeout: float) -> bytes:
    fd, deadline = self.p.stdout.fileno(), time.monotonic() + timeout
    while b"\n" not in self._buf:
      left = deadline - time.monotonic()
      if left <= 0: raise TimeoutError
      r, _, _ = select.select([fd], [], [], left)
      if not r: continue
      ch = os.read(fd, 1 << 20)
      if not ch: raise RuntimeError(f"helper died (rc={self.p.poll()})")
      self._buf += ch
    line, self._buf = self._buf.split(b"\n", 1)
    return line
  def kill(self):
    if self.p is None: return
    try: os.killpg(self.p.pid, signal.SIGKILL)
    except Exception:
      try: self.p.kill()
      except Exception: pass
    try: self.p.wait(timeout=30)
    except Exception: pass
    self.p = None
  def _raw(self, cmd, timeout, **kw):
    self.p.stdin.write((json.dumps({"cmd": cmd, **kw}) + "\n").encode()); self.p.stdin.flush()
    r = json.loads(self._readline(timeout))
    if not r.pop("ok"): raise RuntimeError(r.get("error"))
    return r
  def _call(self, cmd, timeout, **kw):
    if self.p is None:
      if self.restarts or self.timeouts: self.restarts += 1
      self._start()
    try: return self._raw(cmd, timeout, **kw)
    except TimeoutError:
      self.timeouts.append({"cmd": cmd, "kh": kw.get("kh"), "timeout_s": timeout, "t": now()}); self.kill()
      raise TimeoutError(f"helper call {cmd} exceeded {timeout:.0f}s (helper killed)")
    except RuntimeError as e:
      if "helper died" in str(e): self.kill()
      raise
  def load(self, kh): return self._call("load", self.T["load"], kh=kh)
  def expand(self, kh, prefix, with_graphs=True): return self._call("expand", self.T["expand"], kh=kh, prefix=prefix, with_graphs=with_graphs)["children"]
  def validate(self, kh, seqs, with_graphs=False): return self._call("validate", self.T["validate"], kh=kh, seqs=seqs, with_graphs=with_graphs)["results"]
  def time(self, kh, seqs): return self._call("time", self.T["time_base"] + self.T["time_per"] * len(seqs), kh=kh, seqs=seqs)["results"]
  def beam4(self, kh): return self._call("beam4", self.T["beam4"], kh=kh)
  def close(self):
    if self.p is None: return
    try: self.p.stdin.write(b'{"cmd": "quit"}\n'); self.p.stdin.flush(); self.p.wait(timeout=60)
    except Exception: self.kill()
    self.p = None

# ====================================================================================================== REMOTE: tinygrad helper (venv-tg)
def _metal_env(padto: bool):
  """Must run before tinygrad is imported (tg_worker.ENV_DEFAULTS semantics, DEV=METAL instead of CUDA)."""
  for k, v in {"IGNORE_BEAM_CACHE": "1", "BEAM_UOPS_MAX": "6000", "BEAM_UPCAST_MAX": "256", "BEAM_LOCAL_MAX": "1024", "CACHELEVEL": "0",
               "PARALLEL": "0"}.items(): os.environ[k] = v
  os.environ["DEV"] = "METAL"; os.environ["BEAM_PADTO"] = "1" if padto else "0"

class _Alarm(Exception): pass
def _alarm_handler(signum, frame): raise _Alarm()
class alarm:
  """SIGALRM guard (main thread only); seconds <= 0 disables."""
  def __init__(self, seconds: float): self.s = seconds
  def __enter__(self):
    if self.s and self.s > 0: self.old = signal.signal(signal.SIGALRM, _alarm_handler); signal.setitimer(signal.ITIMER_REAL, self.s)
  def __exit__(self, *a):
    if self.s and self.s > 0: signal.setitimer(signal.ITIMER_REAL, 0); signal.signal(signal.SIGALRM, self.old)
    return False

def build_metal_helper(corpus: Path, repeats: int, warmup: int, padto: bool, beam4_parallel, trace_path: Path, beam_timeout_s: float,
                       cand_timeout_s: float, scrub_mode: str = "ordered", warm_ms: float = 50.0):
  sys.path.insert(0, str(JEPA_LAB / "envs" / "tinygrad_rsi")); sys.path.insert(0, str(JEPA_LAB))
  import jepa_search as JS, tg_worker as W
  import tinygrad
  if "torch" in sys.modules or "numpy" in sys.modules: raise RuntimeError("torch/numpy loaded in the zero-ML-deps tinygrad process")
  from tinygrad import Device, Tensor, dtypes
  from tinygrad.uop.ops import UOp, Ops
  from tinygrad.codegen import to_program
  from tinygrad.codegen.compile import compile_linear
  from tinygrad.engine.realize import link_linear, pm_exec, ExecContext

  class MetalTimer:
    """GpuTimer interface used by tg_worker.KernelBench (ren, device, link, run, sync, time_lin) on METAL."""
    def __init__(self, repeats, warmup):
      self.dev = Device["METAL"]; self.device = self.dev.device; self.ren = self.dev.renderer
      self.repeats, self.warmup, self.scrub_mode = repeats, warmup, scrub_mode; self.warm_ms, self.scrub_us = warm_ms, None; self.last_times: list[float] = []; self.last_walls: list[float] = []
      n = L2_SCRUB_BYTES // 4
      self.scrub_buf = UOp.new_buffer(self.device, n, dtypes.float32)
      ast = (Tensor.empty(n, device=self.device) + 1).schedule_linear().src[0].without_after.src[0]
      self.scrub_prg = to_program(ast, self.ren)
      self.scrub_lin = self.link(self.scrub_prg, [self.scrub_buf, self.scrub_buf])
      self.scrub_prof = self.link(self.scrub_prg, [self.scrub_buf, self.scrub_buf], profile=True)
      self.scrub_bytes = self.scrub_buf.buffer.nbytes; self.scrub_count = 0
    def link(self, prg, args, var_vals=None, profile=False):
      return link_linear(compile_linear(UOp(Ops.LINEAR, src=(prg.call(*args),)), beam=0, profile=profile))
    def run(self, lin, var_vals=None):
      lin = lin.lin if isinstance(lin, MetalLaunch) else lin
      ctx = ExecContext(var_vals or {}, update_stats=False, wait=False, cache=True)
      for c in lin.src: pm_exec.rewrite(c.without_after, ctx)
    def gpu_seconds(self, lin, var_vals=None) -> float:
      """One launch timed with the GPU timestamps tinygrad's time_call() uses (exec_hcq with wait=True), seconds."""
      ctx = ExecContext(var_vals or {}, update_stats=False, wait=True, cache=True); out = []
      for c in lin.src:
        r = pm_exec.rewrite(c2 := c.without_after, ctx)
        out += [x for x in r[c2.arg.hcq is not None:] if x is not None]
      if not out: raise RuntimeError("no GPU timestamp returned (profile linear missing?)")
      return max(out)
    def scrub(self): self.run(self.scrub_lin); self.scrub_count += 1
    def sync(self): self.dev.synchronize()
    def time_once(self, lin: "MetalLaunch", var_vals=None) -> float:
      # ordered (default, = tg_worker's CUDA path): sync; scrub enqueued on the same in-order queue right before the timed launch (no host
      # round trip in between -> the GPU never idles/down-clocks between scrub and kernel); synced: sync; scrub; sync; launch.
      self.sync(); self.scrub()
      if self.scrub_mode == "synced": self.sync()
      t0 = time.perf_counter(); s = self.gpu_seconds(lin.lin, var_vals); self.sync()
      self.last_walls.append((time.perf_counter() - t0) * 1e6)
      return s * 1e6
    def time_lin(self, lin, var_vals=None) -> list[float]:
      self.warm_load()                       # identical sustained load right before EVERY schedule's repeats (compile gaps cool the GPU)
      for _ in range(self.warmup): self.run(lin, var_vals)
      self.sync(); self.last_walls = []
      self.last_times = [self.time_once(lin, var_vals) for _ in range(self.repeats)]
      return list(self.last_times)
    def warm_load(self):
      """~warm_ms of back-to-back 96 MiB scrub launches right before every schedule's warmup+repeats (CUDA ClockWindow analogue: Apple's GPU DVFS only ramps
      up under sustained load, so a cold block would otherwise be timed in a low power state)."""
      if self.warm_ms <= 0: return
      if self.scrub_us is None: self.sync(); self.scrub_us = max(self.ref_us(3), 50.0)
      for _ in range(max(1, int(self.warm_ms * 1e3 / self.scrub_us))): self.scrub()
      self.sync()
    def ref_us(self, n=3) -> float:
      """drift proxy: GPU time of the fixed 96 MiB scrub kernel (median of n)."""
      self.sync(); xs = [self.gpu_seconds(self.scrub_prof) * 1e6 for _ in range(n)]; self.sync(); return statistics.median(xs)
    def stabilize(self, seconds=3.0):
      t0 = time.monotonic(); k = 0
      while time.monotonic() - t0 < seconds:
        for _ in range(8): self.scrub()
        self.sync(); k += 8
      return {"seconds": time.monotonic() - t0, "scrub_launches": k, "ref_us_after": self.ref_us(5)}

  class MetalLaunch:
    """Replaces tg_worker.DirectLaunch (cuLaunchKernel) with tinygrad's standard HCQ-linked launch of the same program + args."""
    def __init__(self, timer, prg, args, var_vals=None): self.lin = timer.link(prg, args, var_vals, profile=True)

  class MetalWindow:
    """Replaces tg_worker.ClockWindow: macOS gives non-root users no GPU clock/temperature telemetry, so the CUDA >3 % clock gate cannot
    be applied. Instead the GPU time of a fixed reference kernel is measured before/after each timed block (logged as ref_drift_pct,
    reported in the audit, NOT silently used to drop rows)."""
    def __init__(self, g, timer): self.t, self.samples = timer, []
    def begin(self): self.samples.append(self.t.ref_us())
    def end(self): self.samples.append(self.t.ref_us())
    def proxy_pct(self):
      return 100.0 * (max(self.samples) - min(self.samples)) / max(min(self.samples), 1e-9) if len(self.samples) >= 2 else None
    def drift(self): return 0.0, 0.0, 0.0, 0.0

  W.DirectLaunch = MetalLaunch; W.ClockWindow = MetalWindow     # process-local replacement; tg_worker.py on disk is untouched

  class MetalHelper(JS._Helper):
    def __init__(self):
      self.W, self.corpus, self.offline, self.padto = W, corpus, False, padto
      from tinygrad.helpers import CPU_COUNT, VIZ
      self.beam4_parallel = (CPU_COUNT if VIZ == 0 and CPU_COUNT > 1 else 0) if beam4_parallel is None or beam4_parallel < 0 else int(beam4_parallel)
      self.index = {k["kernel_hash"]: k for k in W.load_corpus(corpus, None, set())}
      self.kernels, self.guard = {}, None
      self.timer = MetalTimer(repeats, warmup); self.ren = self.timer.ren; self.spec = list(GPU_SPEC)
      self.stabilization = self.timer.stabilize()
      self.tag, self.heur = "", {}
      self.trace = open(trace_path, "a")
      self.info = {"tinygrad_file": tinygrad.__file__, "renderer": type(self.ren).__name__, "arch": getattr(self.ren, "arch", None),
                   "device": self.timer.device, "repeats": repeats, "warmup": warmup, "beam4_parallel": self.beam4_parallel,
                   "scrub_bytes": self.timer.scrub_bytes, "scrub_mode": scrub_mode, "warm_ms": warm_ms, "stabilization": self.stabilization}

    def set_tag(self, tag): self.tag = tag; return {"tag": tag, "info": self.info}

    def _trace(self, kh, q, r, m, source):
      import canonicalize as C
      if not q: return
      try:
        st = self._k(kh); prev = self._apply(st["base"], q[:-1]); s = self._apply(st["base"], q)
        a = s.applied_opts[-1]; hus = self.heur.get(kh)
        ts = m.get("times") or []
        row = {"transition_id": str(uuid.uuid4()), "kernel_hash": kh, "model_family": self.index[kh].get("model_family", ""),
               "backend_mode": BACKEND_MODE, "gpu_id": GPU_ID, "gpu_spec": list(GPU_SPEC), "step": len(q) - 1,
               "uop_graph_t": __import__("base64").b64encode(C.serialize_graph(prev)).decode(),
               "uop_graph_t1": __import__("base64").b64encode(C.serialize_graph(s)).decode(),
               "opt_action": C.encode_opt_action(a, prev), "applied_opts_json": json.dumps(W.encode_opts_list(s.applied_opts, st["base"])),
               "valid": bool(r.get("valid")), "invalid_reason": r.get("reason") or "", "compile_ms": r.get("compile_ms"),
               "exec_us_median": r.get("us"), "exec_us_iqr": r.get("iqr"), "exec_us_cv": m.get("cv"),
               "heuristic_us": hus, "log_speedup": math.log(hus / r["us"]) if r.get("valid") and hus and r.get("us") else None,
               "num_err_max": r.get("num_err") if r.get("num_err") is None or math.isfinite(r["num_err"]) else None,
               "gpu_clock_mhz": None, "gpu_temp_c": None, "tc_used": bool(r.get("tc_used")),
               "source": source, "run_tag": self.tag, "exec_us_times": ts, "wall_us_times": list(self.timer.last_walls),
               "ref_drift_pct": r.get("ref_drift_pct"), "t": now()}
        self.trace.write(json.dumps(_clean(row)) + "\n"); self.trace.flush()
      except Exception as e: print(f"trace row failed {kh[:12]}: {type(e).__name__}: {e}", file=sys.stderr)

    def load(self, kh):
      d = super().load(kh)                           # builds KernelBench (noopt reference) + times the heuristic through MetalTimer
      ts = list(self.timer.last_times); s = stats(ts); self.heur[kh] = d["heuristic_us"]
      d.update(heuristic_iqr=s["iqr"], heuristic_cv_pct=s["cv_pct"], heuristic_times=ts, heuristic_wall_times=list(self.timer.last_walls))
      st = self.kernels[kh]
      q = [W.opt_to_replay(o) for o in st["heur"].applied_opts]
      self._trace(kh, q, {"valid": bool(d["heuristic_ok"]), "us": d["heuristic_us"], "iqr": s["iqr"], "num_err": d["heuristic_num_err"],
                          "tc_used": d["heuristic_tc_used"], "reason": "" if d["heuristic_ok"] else "numerical_mismatch"},
                  {"times": ts, "cv": (s["cv_pct"] or 0) / 100.0}, "heuristic")
      return d

    def time(self, kh, seqs, source="search"):
      st = self._k(kh); kb = st["kb"]
      from tinygrad.codegen.opt import OptOps
      cw = MetalWindow(None, self.timer); cw.begin(); res, ms = [], []
      for q in seqs:
        r = {"replay": q, "valid": False, "us": None, "num_err": None, "reason": "", "compile_ms": None,
             "tc_used": None, "tol_atol": None, "tol_rtol": None, "out_dtypes": None, "tc_tol": None}
        m = {}
        try:
          s = self._apply(st["base"], q)
          t0 = time.perf_counter()
          with alarm(cand_timeout_s): prg = W.compile_sched(s)
          r["compile_ms"] = (time.perf_counter() - t0) * 1e3
          tc = any(o.op is OptOps.TC for o in s.applied_opts)
          r.update(self._tol_meta(kb, tc))
          m = kb.check_and_time(prg, tc)
          r.update(us=m["median"], iqr=m["iqr"], cv_pct=100.0 * m["cv"] if m.get("cv") is not None else None, num_err=m["err"])
          if not m["ok"]: r["reason"] = "numerical_mismatch"
          elif not (math.isfinite(m["median"]) and m["median"] > 0): r["reason"] = "bad_timing"
          else: r["valid"] = True
        except _Alarm: r["reason"] = f"error:compile_timeout>{cand_timeout_s:.0f}s"
        except Exception as e:
          r["reason"] = f"error:{type(e).__name__}:{str(e)[:160]}"
          try: self.timer.sync()
          except Exception: pass
        res.append(r); ms.append((m, list(self.timer.last_walls)))
      cw.end(); d = cw.proxy_pct()
      for r, (m, walls) in zip(res, ms):
        r["ref_drift_pct"] = d; self.timer.last_walls = walls; self._trace(kh, r["replay"], r, m, source)
      return {"results": res, "clock_drift_gfx_pct": None, "clock_drift_mem_pct": None, "max_temp_c": None, "ref_drift_pct": d}

    def beam4(self, kh, amt=4):
      from tinygrad.codegen.opt.search import beam_search
      from tinygrad.helpers import Context
      from tinygrad.engine.worker import get_worker_pool, terminate_worker_pool
      if os.environ.get("BEAM_PADTO") != ("1" if self.padto else "0") or os.environ.get("IGNORE_BEAM_CACHE") != "1":
        raise RuntimeError(f"beam4 env drifted: BEAM_PADTO={os.environ.get('BEAM_PADTO')} IGNORE_BEAM_CACHE={os.environ.get('IGNORE_BEAM_CACHE')}")
      st = self._k(kh)
      with Context(PARALLEL=self.beam4_parallel, IGNORE_BEAM_CACHE=1):
        get_worker_pool()                            # pool spawn outside the timed region (as in jepa_search._Helper.beam4)
        t0 = time.perf_counter()
        try:
          with alarm(beam_timeout_s): s = beam_search(st["base"].copy(), amt, allow_test_size=False)
        except _Alarm:
          wall = time.perf_counter() - t0
          try: terminate_worker_pool()
          except Exception: pass
          try: self.timer.sync()
          except Exception: pass
          return {"wall_s": wall, "replay": None, "parallel": self.beam4_parallel, "us": None, "valid": False, "num_err": None,
                  "reason": f"timeout:beam4>{beam_timeout_s:.0f}s", "tc_used": None, "tol_atol": None, "tol_rtol": None, "out_dtypes": None,
                  "timed_out": True}
        wall = time.perf_counter() - t0
      replay = [W.opt_to_replay(o) for o in s.applied_opts]
      r = self.time(kh, [replay], source="beam4")["results"][0]
      return {"wall_s": wall, "replay": replay, "parallel": self.beam4_parallel, "timed_out": False, "iqr": r.get("iqr"), "cv_pct": r.get("cv_pct"),
              "ref_drift_pct": r.get("ref_drift_pct"),
              **{k: r.get(k) for k in ("us", "valid", "num_err", "reason", "tc_used", "tol_atol", "tol_rtol", "out_dtypes")}}

    def close(self):
      super().close()
      try: self.trace.close()
      except Exception: pass

  return MetalHelper()

def remote_helper(a) -> int:
  out = sys.stdout; sys.stdout = sys.stderr           # anything tinygrad prints must not corrupt the RPC channel
  _metal_env(a.padto)
  h = build_metal_helper(Path(a.corpus), a.repeats, a.warmup, a.padto, a.beam4_parallel, Path(a.trace), a.beam_timeout_s, a.cand_timeout_s, a.scrub_mode, a.warm_ms)
  out.write(json.dumps({"ready": True, "info": h.info}, default=str) + "\n"); out.flush()
  try:
    for line in sys.stdin:
      if not line.strip(): continue
      req = json.loads(line); cmd = req.pop("cmd")
      if cmd == "quit": break
      try: resp = {"ok": True, **getattr(h, cmd)(**req)}
      except Exception as e: resp = {"ok": False, "error": f"{type(e).__name__}: {e}"}
      out.write(json.dumps(_clean(resp), default=str) + "\n"); out.flush()
  finally: h.close()
  return 0

# ====================================================================================================== REMOTE: controllers
def helper_cmd(a, tag: str) -> tuple[list[str], dict]:
  """venv-tg helper command + env (PYTHONPATH = pinned tinygrad clone only, DEV=METAL, CUDA hidden)."""
  base = Path(a.remote_base)
  cmd = [str(base / "venv-tg" / "bin" / "python"), str(Path(__file__).resolve()), "--remote", "helper", "--corpus", a.corpus,
         "--trace", str(Path(a.out_dir) / "traces_metal.jsonl"), "--repeats", str(a.repeats), "--warmup", str(a.warmup),
         "--beam-timeout-s", str(a.beam_timeout_s), "--cand-timeout-s", str(a.cand_timeout_s), "--scrub-mode", a.scrub_mode, "--warm-ms", str(a.warm_ms)] + (["--beam4-parallel", str(a.beam4_parallel)] if a.beam4_parallel is not None else [])
  env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "VIRTUAL_ENV")}
  env.update(PYTHONPATH=str(base / "tinygrad"), DEV="METAL", CUDA_VISIBLE_DEVICES="", PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1")
  return cmd, env

def _kernels(a) -> list[str]:
  ks = json.loads(Path(a.kernels).read_text())
  return [k["kernel_hash"] if isinstance(k, dict) else k for k in (ks.get("kernels", ks) if isinstance(ks, dict) else ks)]

def remote_beam4ref(a) -> int:
  """Step A: live heuristic + BEAM=4 per kernel -> beam4_cache_metal.json (jepa_search cache format) + beam4_ref_metal.json (details)."""
  out = Path(a.out_dir); cache_p, ref_p = out / "beam4_cache_metal.json", out / "beam4_ref_metal.json"
  cache = json.loads(cache_p.read_text()) if cache_p.exists() else {}
  ref = json.loads(ref_p.read_text()) if ref_p.exists() else {"kernels": {}, "runs": []}
  cmd, env = helper_cmd(a, "beam4ref")
  be = MetalBackend(cmd, env, str(out / "logs" / "helper_beam4ref.stderr"), tag="beam4ref")
  run = {"started_at": now(), "kernels": [], "repeats": a.repeats, "warmup": a.warmup, "beam_timeout_s": a.beam_timeout_s, "cand_timeout_s": a.cand_timeout_s}
  ref["runs"].append(run); t_all = time.time()
  try:
    for i, kh in enumerate(_kernels(a)):
      if kh in cache and kh in ref["kernels"]: continue
      t0 = time.time(); rec = {"kernel_hash": kh, "t": now()}
      try:
        info = be.load(kh)
        rec.update({k: info.get(k) for k in ("model_family", "heuristic_us", "heuristic_iqr", "heuristic_cv_pct", "heuristic_ok", "heuristic_num_err",
                                             "heuristic_tc_used", "out_dtypes", "heuristic_times")})
        rec["heuristic_opts"] = [o.get("replay") for o in info.get("heur_opts", [])]
        try: b4 = be.beam4(kh)
        except TimeoutError as e: b4 = {"wall_s": be.T["beam4"], "replay": None, "us": None, "valid": False, "num_err": None, "reason": f"timeout:rpc:{e}", "timed_out": True}
        rec["beam4"] = b4
        cache[kh] = {**{k: b4.get(k) for k in ("wall_s", "us", "valid", "num_err", "reason", "replay", "parallel")}, "heuristic_us": info.get("heuristic_us")}
      except Exception as e:
        rec["error"] = f"{type(e).__name__}: {str(e)[:300]}"; rec["skipped"] = True
      rec["kernel_wall_s"] = time.time() - t0; ref["kernels"][kh] = rec; run["kernels"].append(kh)
      jdump(cache_p, cache); jdump(ref_p, ref)
      b = rec.get("beam4") or {}
      print(f"[{i + 1}] {kh[:12]} {rec.get('model_family')} heur={rec.get('heuristic_us')} cv%={rec.get('heuristic_cv_pct')} "
            f"b4={b.get('us')} valid={b.get('valid')} reason={b.get('reason')!r} b4wall={b.get('wall_s')} kernel_wall={rec['kernel_wall_s']:.1f}s "
            f"{('ERROR ' + rec['error']) if rec.get('error') else ''}", flush=True)
  finally:
    be.close(); run.update(finished_at=now(), wall_s=time.time() - t_all, helper_timeouts=be.timeouts, helper_restarts=be.restarts); jdump(ref_p, ref)
  return 0

def remote_search(a) -> int:
  """Step B: one transfer run (checkpoint x mode x calibrate) with jepa_search.JepaBeamSearcher on CPU, Metal helper for all timing."""
  os.environ["CUDA_VISIBLE_DEVICES"] = ""
  sys.path.insert(0, str(JEPA_LAB / "envs" / "tinygrad_rsi")); sys.path.insert(0, str(JEPA_LAB))
  import torch
  import jepa_search as JS
  torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "2")))
  tag, ck, mode, cal = next(r for r in RUNS if r[0] == a.run)
  ck_path = JEPA_LAB / CKPTS[ck]
  model, scaler, cfg = JS.load_checkpoint(ck_path)
  out = Path(a.out_dir); out_p = out / f"search_bench_{tag}.json"
  k2f = json.loads(Path(a.k2f).read_text())["kernel_to_family"]
  cache_p = out / "beam4_cache_metal.json"; cache = json.loads(cache_p.read_text())
  cmd, env = helper_cmd(a, tag)
  be = MetalBackend(cmd, env, str(out / "logs" / f"helper_{tag}.stderr"), tag=tag)
  s = JS.JepaBeamSearcher(model, scaler, be, mode, SEARCH_KW["top_k"], SEARCH_KW["horizon"], SEARCH_KW["beam_width"], cal, SEARCH_KW["cal_mode"],
                          SEARCH_KW["sequential_anchor"], False, kernel_to_family=k2f, beam4_cache=cache_p)
  method = tag.rsplit("_", 1)[0]
  res = json.loads(out_p.read_text()) if out_p.exists() else None
  if res is None:
    res = {"method": method, "role": s.role, "mode": mode, "top_k": s.top_k, "calibrated": bool(cal), "horizon": s.horizon, "beam_width": s.beam_width,
           **JS.checkpoint_meta(ck_path, model, cfg), "kernels": [], "errors": [], "hardware": {"gpu_id": GPU_ID, "gpu_spec": GPU_SPEC,
           "backend_mode": BACKEND_MODE, "device": "METAL", "tinygrad_sha": TG_SHA}, "transfer": "zero-shot CUDA sm_120 -> Apple M1 Max METAL",
           "search_kw": SEARCH_KW, "repeats": a.repeats, "warmup": a.warmup, "torch_threads": torch.get_num_threads(), "runs": []}
  done = {k["kernel_hash"] for k in res["kernels"]}
  run = {"started_at": now()}; res["runs"].append(run); t_all = time.time()
  try:
    for i, kh in enumerate(_kernels(a)):
      if kh in done: continue
      t0 = time.time()
      if kh not in cache or cache[kh].get("heuristic_us") is None:
        res["errors"].append({"kernel_hash": kh, "error": "skipped: no Metal heuristic/BEAM=4 reference (Step A skipped or failed)"}); continue
      try:
        rec = s.search_kernel(kh, beam4=True); rec["kernel_wall_s"] = time.time() - t0; res["kernels"].append(rec)
        print(f"[{i + 1}] {kh[:12]} {rec['model_family']} heur={rec['heuristic_us']:.2f} best={rec['method_best_us']:.2f} "
              f"x{rec['speedup_vs_heuristic']:.3f} b4={rec['beam4_best_us']} fb={rec['fallback_heuristic']} wall={rec['method_wall_s']:.1f}s", flush=True)
      except Exception as e:
        res["errors"].append({"kernel_hash": kh, "error": f"{type(e).__name__}: {str(e)[:300]}"}); print(f"[{i + 1}] {kh[:12]} ERROR {e}", flush=True)
      jdump(out_p, res)
  finally:
    be.close(); run.update(finished_at=now(), wall_s=time.time() - t_all, helper_timeouts=be.timeouts, helper_restarts=be.restarts); jdump(out_p, res)
  return 0

# ====================================================================================================== LOCAL: Lance (isolated)
def trace_rows_for_lance(jsonl_paths: list[Path]) -> list[dict]:
  rows = []
  for p in jsonl_paths:
    if not p.exists(): continue
    for line in p.read_text().splitlines():
      if not line.strip(): continue
      r = json.loads(line)
      if r.get("backend_mode") != BACKEND_MODE or r.get("gpu_id") != GPU_ID: raise ValueError(f"foreign row in Metal trace log: {r.get('transition_id')}")
      if r.get("heuristic_us") is None: continue        # cannot express log_speedup without the live heuristic
      rows.append(r)
  return rows

def write_metal_lance(rows: list[dict], uri: Path) -> dict:
  """traces.lance schema (TRACES_SCHEMA) + 4 Metal-only columns; backend_mode='metal' (rejected by lance_schema.validate_rows on purpose,
  so these rows can never be appended to the CUDA dataset through the harvester path). Overwrites `uri` (derived artifact)."""
  sys.path.insert(0, str(JEPA_LAB / "envs" / "tinygrad_rsi"))
  import pyarrow as pa, lance
  from lance_schema import TRACES_SCHEMA, normalize_row
  if "traces.lance" in str(uri.resolve()).replace(str(LOCAL_OUT.resolve()), ""): raise RuntimeError(f"refusing to write {uri}")
  if uri.resolve().parent != LOCAL_OUT.resolve() and not os.environ.get("METAL_LANCE_ANY_DIR"): raise RuntimeError(f"Lance target must live in {LOCAL_OUT}")
  extra = [("source", pa.string()), ("run_tag", pa.string()), ("ref_drift_pct", pa.float32()), ("wall_us_median", pa.float32())]
  schema = pa.schema(list(TRACES_SCHEMA) + [pa.field(n, t) for n, t in extra])
  norm = []
  for r in rows:
    n = normalize_row(r)
    if n["valid"] and not (n["exec_us_median"] and math.isfinite(n["exec_us_median"]) and n["exec_us_median"] > 0): raise ValueError("valid row w/o time")
    w = stats(r.get("wall_us_times") or [])["median"]
    n.update(source=r.get("source"), run_tag=r.get("run_tag"), ref_drift_pct=float("nan") if r.get("ref_drift_pct") is None else float(r["ref_drift_pct"]),
             wall_us_median=float("nan") if w is None else float(w))
    norm.append(n)
  tbl = pa.Table.from_pylist(norm, schema=schema)
  lance.write_dataset(tbl, str(uri), schema=schema, mode="overwrite")
  ds = lance.dataset(str(uri))
  return {"uri": str(uri), "rows": ds.count_rows(), "kernels": len({r["kernel_hash"] for r in norm}), "valid": sum(r["valid"] for r in norm),
          "by_source": {s: sum(1 for r in norm if r["source"] == s) for s in sorted({r["source"] or "" for r in norm})},
          "gpu_id": GPU_ID, "backend_mode": BACKEND_MODE, "gpu_spec": GPU_SPEC, "lance_version": lance.__version__, "schema": [f.name for f in schema]}

# ====================================================================================================== LOCAL: orchestrator
def remote_base_cls():
  sys.path.insert(0, str(HERE))
  from metal_v2_runner import Remote
  class TransferRemote(Remote):
    def preamble(self) -> str:   # the mission-mandated in-sandbox cache/tmp dirs (cache/, tmp/, uv-cache/)
      b = self.base
      return (f"set -euo pipefail; export B={b}; export PATH=/opt/homebrew/bin:/usr/bin:/bin:/usr/sbin:/sbin; "
              f"export UV_CACHE_DIR=$B/uv-cache UV_PYTHON_INSTALL_DIR=$B/.uv-python UV_PYTHON_PREFERENCE=only-managed UV_NO_PROGRESS=1 "
              f"XDG_CACHE_HOME=$B/cache TMPDIR=$B/tmp PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2; "
              f"mkdir -p $B/tmp $B/cache $B/transfer/out/logs; cd $B/transfer; ")
  return TransferRemote

def build_bundle(path: Path, kernels: list[dict]) -> dict:
  """tar.gz of everything the Mac needs, paths relative to src/: code, AB2 checkpoints, 60-kernel corpus slice, kernel lists."""
  idx = json.loads((CORPUS / "index.json").read_text()); want = {k["kernel_hash"] for k in kernels}
  sl = dict(idx, kernels=[k for k in idx["kernels"] if k["kernel_hash"] in want], note="Worker V2-C-Metal: 60-kernel ood_transfer_60 slice of corpus_360")
  if len(sl["kernels"]) != len(want): raise RuntimeError("corpus_360 is missing ood_transfer_60 kernels")
  sp = json.loads(SPLITS.read_text()); test_ood = set(sp["splits"]["test_ood"]) if isinstance(sp["splits"].get("test_ood"), list) else None
  k2f = {k["kernel_hash"]: sp["kernel_to_family"][k["kernel_hash"]] for k in kernels}
  if test_ood is not None and not want <= test_ood: raise RuntimeError("LEAKAGE GUARD: a transfer kernel is not in splits test_ood")
  tmpd = LOCAL_OUT / "inputs"; tmpd.mkdir(parents=True, exist_ok=True)
  (tmpd / "corpus_index_60.json").write_text(json.dumps(sl, indent=1))
  (tmpd / "kernel_to_family_60.json").write_text(json.dumps({"kernel_to_family": k2f, "source": "data/splits.json (read-only)"}, indent=1))
  ood = json.loads(OOD60.read_text())
  for sub in ("all60", "strat30", "estimate3"): (tmpd / f"kernels_{sub}.json").write_text(json.dumps([k["kernel_hash"] for k in select_kernels(ood, sub)]))
  files = {f"src/{p}": JEPA_LAB / p for p in SHIP_CODE}
  files.update({f"src/models/{p.name}": p for p in sorted((JEPA_LAB / "models").glob("*.py"))})
  files.update({f"src/{v}": JEPA_LAB / v for v in CKPTS.values()})
  files["src/runs/phase3/corpus_360/index.json"] = tmpd / "corpus_index_60.json"
  files.update({f"src/runs/phase3/corpus_360/{k['ast_file']}": CORPUS / k["ast_file"] for k in sl["kernels"]})
  files.update({f"inputs/{p.name}": p for p in sorted(tmpd.glob("*.json"))})
  with tarfile.open(path, "w:gz") as tf:
    for arc, src in files.items(): tf.add(str(src), arcname=arc)
  return {"bundle": str(path), "sha256": sha256_file(path), "n_files": len(files), "checkpoints": {k: sha256_file(JEPA_LAB / v) for k, v in CKPTS.items()},
          "test_ood_verified": test_ood is not None}

def step_bodies(a) -> dict:
  tg, jp = "$B/venv-tg/bin/python", "$B/jepa-venv/bin/python"
  r = "$B/transfer/src/scripts/metal_transfer_runner.py"
  common = (f"--remote-base $B --corpus $B/transfer/src/runs/phase3/corpus_360 --out-dir $B/transfer/out --repeats {a.repeats} --warmup {a.warmup} "
            f"--beam-timeout-s {a.beam_timeout_s} --cand-timeout-s {a.cand_timeout_s} --scrub-mode {a.scrub_mode} --warm-ms {a.warm_ms}" + (f" --beam4-parallel {a.beam4_parallel}" if a.beam4_parallel is not None else ""))
  state = "pmset -g therm || true; pmset -g batt | head -2 || true; uptime"
  verify = (f'test "$(git -C $B/tinygrad rev-parse HEAD)" = "{TG_SHA}"; test -z "$(git -C $B/tinygrad status --porcelain)"; '
            f'test -z "$(uv pip freeze --python {tg} 2>/dev/null)"; {jp} -c "import torch,numpy,scipy;print(\'jepa-venv torch\',torch.__version__)"')
  b = {
    "provision": f"""mkdir -p $B/transfer && cd $B/transfer && tar xzf $B/transfer/bundle.tgz && shasum -a 256 $B/transfer/bundle.tgz
[ -x {jp} ] || uv venv -q --python 3.12 $B/jepa-venv
uv pip install -q --python {jp} torch==2.14.1 numpy==2.5.5 scipy
{verify}
echo "venv-tg freeze (must be empty): [$(uv pip freeze --python {tg})]"; {jp} -I -c "import tinygrad" 2>/dev/null && {{ echo "tinygrad must not be importable in jepa-venv"; exit 4; }} || true
env PYTHONPATH=$B/tinygrad DEV=METAL {tg} -c "from tinygrad import Device; print(Device['METAL'].renderer, Device['METAL'].arch if hasattr(Device['METAL'],'arch') else '')"
echo PROVISION_OK""",
    "estimate": f"{verify}; {state}\n{tg} {r} --remote beam4ref {common} --kernels $B/transfer/inputs/kernels_estimate3.json\n{state}",
    "beam4": f"{verify}; {state}\n{tg} {r} --remote beam4ref {common} --kernels $B/transfer/inputs/kernels_{a.subset}.json\n{state}",
  }
  for tag, *_ in RUNS:
    b[f"search_{tag}"] = (f"{verify}; {state}\n{jp} {r} --remote search --run {tag} {common} --kernels $B/transfer/inputs/kernels_{a.subset}.json "
                          f"--k2f $B/transfer/inputs/kernel_to_family_60.json\n{state}")
  return b

# ====================================================================================================== LOCAL: statistical audit
def gmean(xs):
  xs = [float(x) for x in xs if x is not None and x > 0 and math.isfinite(x)]
  return math.exp(sum(map(math.log, xs)) / len(xs)) if xs else None

def paired_bootstrap(d: list[float], n_boot: int = 10000, seed: int = 42) -> dict:
  """kernel-cluster paired bootstrap of mean(d) (d = per-kernel log ratio): percentile 95% CI of exp(mean), +1-smoothed two-sided p."""
  if not d: return {"n": 0}
  rng = random.Random(seed); n = len(d); means = []
  for _ in range(n_boot):
    s = 0.0
    for _ in range(n): s += d[rng.randrange(n)]
    means.append(s / n)
  means.sort(); m = sum(d) / n
  lo, hi = means[int(0.025 * n_boot)], means[min(n_boot - 1, int(0.975 * n_boot))]
  le, ge = sum(x <= 0 for x in means), sum(x >= 0 for x in means)
  return {"n": n, "ratio": math.exp(m), "ci95": [math.exp(lo), math.exp(hi)], "p_boot": min(1.0, 2 * (min(le, ge) + 1) / (n_boot + 1))}

def wilcoxon_p(d: list[float]):
  nz = [x for x in d if abs(x) > 1e-12]
  if len(nz) < 1: return None
  try:
    from scipy.stats import wilcoxon
    return float(wilcoxon(nz, zero_method="wilcox", alternative="two-sided").pvalue)
  except Exception: return None

def compare_paired(a: dict, b: dict, keys: list[str], val) -> dict:
  """paired comparison of val(rec) (> 0, higher = better) between method dicts a and b over kernel keys present in both."""
  pairs = [(val(a[k]), val(b[k])) for k in keys if k in a and k in b]
  pairs = [(x, y) for x, y in pairs if x and y and x > 0 and y > 0]
  d = [math.log(x) - math.log(y) for x, y in pairs]
  return {**paired_bootstrap(d), "p_wilcoxon": wilcoxon_p(d), "wins": sum(x > 1e-12 for x in d), "losses": sum(x < -1e-12 for x in d),
          "ties": sum(abs(x) <= 1e-12 for x in d), "gmean_a": gmean([x for x, _ in pairs]), "gmean_b": gmean([y for _, y in pairs])}

def load_search(p: Path) -> dict:
  if not p.exists(): return {}
  return {k["kernel_hash"]: k for k in json.loads(p.read_text()).get("kernels", []) if k.get("heuristic_us")}

def slot_speedup(rec: dict, slot: int):
  t = rec.get("timed") or []
  if slot >= len(t): return None
  r = t[slot]
  return rec["heuristic_us"] / r["us"] if r.get("valid") and r.get("us") else None

def method_summary(m: dict, keys: list[str]) -> dict:
  rs = [m[k] for k in keys if k in m]
  b4ok = [r for r in rs if r.get("beam4_valid")]
  cands = [c for r in rs for c in (r.get("timed") or [])]
  bad = [c for r, c in ((r, c) for r in rs for c in (r.get("timed") or [])) if not c.get("valid") or not c.get("us") or r["heuristic_us"] / c["us"] < 1.0]
  slow_valid = [c for r in rs for c in (r.get("timed") or []) if c.get("valid") and c.get("us") and r["heuristic_us"] / c["us"] < 1.0]
  s0 = [slot_speedup(r, 0) for r in rs]
  sw, bw = sum(r.get("method_wall_s") or 0 for r in rs), sum(r.get("beam4_wall_s") or 0 for r in rs)
  return {"n": len(rs), "gmean_speedup_vs_heuristic": gmean([r["speedup_vs_heuristic"] for r in rs]),
          "n_beam4_valid": len(b4ok), "gmean_speedup_beam4_valid": gmean([r["speedup_vs_heuristic"] for r in b4ok]),
          "gmean_beam4_speedup": gmean([r["heuristic_us"] / r["beam4_best_us"] for r in b4ok if r.get("beam4_best_us")]),
          "pct_of_beam4": (100 * gmean([r["beam4_best_us"] / r["method_best_us"] for r in b4ok if r.get("beam4_best_us")]) if b4ok else None),
          "fallback_heuristic": sum(bool(r.get("fallback_heuristic")) for r in rs), "valid_selected": sum(bool(r.get("valid")) for r in rs),
          "n_timed": len(cands), "bad_candidate_rate": len(bad) / len(cands) if cands else None,
          "slower_valid_candidate_rate": len(slow_valid) / len(cands) if cands else None,
          "invalid_candidates": sum(1 for c in cands if not c.get("valid")),
          "invalid_reasons": _count(c.get("reason", "")[:40] for c in cands if not c.get("valid")),
          "slot0_n_valid": sum(x is not None for x in s0), "slot0_gmean_unclamped_valid": gmean([x for x in s0 if x]),
          "slot0_gmean_clamped": gmean([max(1.0, x) if x else 1.0 for x in s0]), "slot0_bad_rate": sum(1 for x in s0 if not x or x < 1.0) / len(s0) if s0 else None,
          "total_method_wall_s": sw, "total_beam4_wall_s": bw, "wall_fraction_total": sw / bw if bw else None,
          "median_wall_time_fraction": statistics.median([r["wall_time_fraction"] for r in rs if r.get("wall_time_fraction")]) if any(r.get("wall_time_fraction") for r in rs) else None}

def _count(it) -> dict:
  d: dict = {}
  for x in it: d[x] = d.get(x, 0) + 1
  return dict(sorted(d.items(), key=lambda kv: -kv[1]))

def jepa_vs_b2(J: dict, B: dict, keys: list[str], k2f: dict) -> dict:
  sp = lambda r: r["speedup_vs_heuristic"]
  out = {"overall": compare_paired(J, B, keys, sp)}
  out["per_family"] = {f: compare_paired(J, B, [k for k in keys if k2f.get(k) == f], sp) for f in FAMILIES}
  both_b4 = [k for k in keys if k in J and k in B and J[k].get("beam4_valid")]
  out["beam4_valid_only"] = compare_paired(J, B, both_b4, sp)
  s0 = lambda r: slot_speedup(r, 0)
  out["slot0_unclamped_both_valid"] = compare_paired(J, B, keys, s0)
  out["slot0_clamped"] = compare_paired(J, B, keys, lambda r: max(1.0, slot_speedup(r, 0) or 1.0))
  out["wall_time_B_over_J"] = compare_paired(B, J, keys, lambda r: r.get("method_wall_s"))   # >1 => JEPA used less wall-time
  return out

def audit(local_out: Path, subset: str) -> dict:
  ood = json.loads(OOD60.read_text()); planned = [k["kernel_hash"] for k in select_kernels(ood, subset)]
  sp = json.loads(SPLITS.read_text()); k2f = sp["kernel_to_family"]; test_ood = set(sp["splits"]["test_ood"])
  runs = {tag: load_search(local_out / f"search_bench_{tag}.json") for tag, *_ in RUNS}
  J, B = runs["jepa_ab2_encoder_k4_cal"], runs["supervised_ab2_encoder_k4_cal"]
  keys = [k for k in planned if k in J and k in B]
  ref = json.loads((local_out / "beam4_ref_metal.json").read_text()) if (local_out / "beam4_ref_metal.json").exists() else {"kernels": {}}
  rows = [json.loads(l) for l in (local_out / "traces_metal.jsonl").read_text().splitlines() if l.strip()] if (local_out / "traces_metal.jsonl").exists() else []
  cvs = [100 * r["exec_us_cv"] for r in rows if r.get("valid") and r.get("exec_us_cv") is not None]
  drifts = [r["ref_drift_pct"] for r in rows if r.get("ref_drift_pct") is not None]
  hcv = [v["heuristic_cv_pct"] for v in ref["kernels"].values() if v.get("heuristic_cv_pct") is not None]
  q = lambda xs, p: (sorted(xs)[min(len(xs) - 1, int(p * len(xs)))] if xs else None)
  noise = {"timed_rows": len(rows), "valid_rows": len(cvs),
           "cv_pct_all_valid_rows": {"median": statistics.median(cvs) if cvs else None, "p90": q(cvs, 0.9), "max": max(cvs, default=None),
                                     "frac_gt_5": sum(c > 5 for c in cvs) / len(cvs) if cvs else None, "frac_gt_10": sum(c > 10 for c in cvs) / len(cvs) if cvs else None},
           "heuristic_cv_pct_stepA": {"median": statistics.median(hcv) if hcv else None, "p90": q(hcv, 0.9), "max": max(hcv, default=None)},
           "ref_kernel_drift_pct": {"median": statistics.median(drifts) if drifts else None, "p90": q(drifts, 0.9), "max": max(drifts, default=None),
                                    "frac_gt_3": sum(d > 3 for d in drifts) / len(drifts) if drifts else None},
           "note": "macOS exposes no GPU clock/temp telemetry to non-root users: the CUDA >3% clock-drift gate is replaced by a logged "
                   "reference-kernel (96 MiB scrub) GPU-time drift proxy; no rows were dropped on it (sensitivity slice below)."}
  # low-noise sensitivity slice: kernels whose J and B timing windows all had ref drift <= 3 % and Step-A heuristic CV <= 5 %
  mx: dict = {}
  for r in rows:
    if r.get("ref_drift_pct") is not None: k = (r.get("run_tag"), r["kernel_hash"]); mx[k] = max(mx.get(k, 0.0), r["ref_drift_pct"])
  quiet = [k for k in keys if mx.get(("jepa_ab2_encoder_k4_cal", k), 0) <= 3 and mx.get(("supervised_ab2_encoder_k4_cal", k), 0) <= 3
           and (ref["kernels"].get(k, {}).get("heuristic_cv_pct") or 0) <= 5]
  sp_ = lambda r: r["speedup_vs_heuristic"]
  res = {"audit": "V2-C-Metal cross-vendor transfer CUDA sm_120 -> Apple M1 Max METAL (zero-shot; calibrated = 2-anchor sequential counterfactual)",
         "generated_at": now(), "cpu_only": True, "bootstrap_resamples": 10000, "bootstrap_seed": 42, "subset": subset,
         "leakage_guard": {"all_planned_in_test_ood": all(k in test_ood for k in planned), "splits_sha256_file": sha256_file(SPLITS), "n_planned": len(planned)},
         "hardware": {"gpu_id": GPU_ID, "gpu_spec": GPU_SPEC, "backend_mode": BACKEND_MODE, "tinygrad_sha": TG_SHA},
         "coverage": {tag: {"kernels": len(m), "errors": _search_errors(local_out / f"search_bench_{tag}.json")} for tag, m in runs.items()},
         "step_a": _step_a_summary(ref, planned),
         "methods": {tag: method_summary(m, keys) for tag, m in runs.items()},
         "jepa_enc_vs_b2_ab2": jepa_vs_b2(J, B, keys, k2f),
         "jepa_enc_vs_b2_ab2_low_noise": {"n": len(quiet), "kernels": quiet, "cmp": compare_paired(J, B, quiet, sp_)},
         "secondary": {"enc_cal_vs_enc_nocal": compare_paired(J, runs["jepa_ab2_encoder_k4_nocal"], keys, sp_),
                       "latent_cal_vs_b2_ab2": compare_paired(runs["jepa_ab2_latent_k4_cal"], B, keys, sp_),
                       "enc_cal_vs_latent_cal": compare_paired(J, runs["jepa_ab2_latent_k4_cal"], keys, sp_)},
         "noise": noise, "n_paired": len(keys), "paired_kernels": keys}
  # 4-target table (same metric code on each hardware's own files; kernel set = that hardware's own J/B intersection within `planned`)
  xt = {}
  for hw, d in XHW.items():
    Jh, Bh = load_search(d / "search_bench_jepa_ab2_encoder_k4_cal.json"), load_search(d / "search_bench_supervised_ab2_encoder_k4_cal.json")
    kk = [k for k in planned if k in Jh and k in Bh]
    if kk: xt[hw] = {"n": len(kk), "jepa": method_summary(Jh, kk), "b2": method_summary(Bh, kk), "cmp": compare_paired(Jh, Bh, kk, sp_),
                     "slot0_unclamped": compare_paired(Jh, Bh, kk, lambda r: slot_speedup(r, 0))}
  xt["apple_m1_max_metal"] = {"n": len(keys), "jepa": res["methods"]["jepa_ab2_encoder_k4_cal"], "b2": res["methods"]["supervised_ab2_encoder_k4_cal"],
                              "cmp": res["jepa_enc_vs_b2_ab2"]["overall"], "slot0_unclamped": res["jepa_enc_vs_b2_ab2"]["slot0_unclamped_both_valid"]}
  res["cross_hardware"] = xt
  return res

def _search_errors(p: Path) -> list:
  return json.loads(p.read_text()).get("errors", []) if p.exists() else ["missing"]

def _step_a_summary(ref: dict, planned: list[str]) -> dict:
  ks = ref.get("kernels", {})
  b4 = {k: v.get("beam4") or {} for k, v in ks.items()}
  return {"n_planned": len(planned), "n_measured": sum(1 for k in planned if k in ks and not ks[k].get("skipped")),
          "skipped": [{"kernel_hash": k, "error": ks[k].get("error")} for k in planned if k in ks and ks[k].get("skipped")],
          "not_attempted": [k for k in planned if k not in ks],
          "beam4_valid": sum(1 for k in planned if b4.get(k, {}).get("valid")),
          "beam4_timeouts": [k for k in planned if b4.get(k, {}).get("timed_out")],
          "beam4_invalid_reasons": _count((b4[k].get("reason") or "")[:40] for k in planned if k in b4 and b4[k] and not b4[k].get("valid")),
          "heuristic_invalid": [k for k in planned if k in ks and ks[k].get("heuristic_ok") is False],
          "gmean_beam4_speedup_vs_heuristic_valid": gmean([ks[k]["heuristic_us"] / b4[k]["us"] for k in planned if b4.get(k, {}).get("valid") and b4[k].get("us")]),
          "total_beam4_wall_s": sum((b4.get(k, {}).get("wall_s") or 0) for k in planned),
          "total_stepA_wall_s": sum((ks.get(k, {}).get("kernel_wall_s") or 0) for k in planned)}

def _f(x, nd=3, suf=""):
  return "n/a" if x is None else (f"{x:.{nd}f}{suf}" if isinstance(x, float) else f"{x}{suf}")
def _p(x): return "n/a" if x is None else (f"{x:.2e}" if x < 1e-3 else f"{x:.4f}")
def _cmp_row(name, c):
  ci = c.get("ci95") or [None, None]
  return (f"| {name} | {c.get('n', 0)} | {_f(c.get('gmean_a'))}x | {_f(c.get('gmean_b'))}x | **{_f(c.get('ratio'))}x** | [{_f(ci[0])}, {_f(ci[1])}] | "
          f"{_p(c.get('p_boot'))} | {_p(c.get('p_wilcoxon'))} | +{c.get('wins', 0)} / -{c.get('losses', 0)} / ={c.get('ties', 0)} |")

def audit_markdown(r: dict, verdict: str = "") -> str:
  L = [f"# Cross-vendor transfer audit: RTX 5060 Ti CUDA sm_120 -> Apple M1 Max `DEV=METAL`", "",
       f"Generated {r['generated_at']} (CPU only). Kernel subset `{r['subset']}` ({r['leakage_guard']['n_planned']} planned, all in splits `test_ood`: "
       f"{r['leakage_guard']['all_planned_in_test_ood']}), paired n = {r['n_paired']}. Paired kernel bootstrap 10,000 resamples (seed 42) + two-sided "
       f"Wilcoxon signed-rank. Checkpoints were trained on CUDA traces only; zero Apple/Metal data.", ""]
  if verdict: L += ["## Verdict", "", verdict.strip(), ""]
  a = r["step_a"]
  L += ["## Step A: Metal BEAM=4 + heuristic reference", "",
        f"- measured {a['n_measured']}/{a['n_planned']}; BEAM=4 valid {a['beam4_valid']}; BEAM=4 timeouts {len(a['beam4_timeouts'])}; "
        f"skipped {len(a['skipped'])}; not attempted {len(a['not_attempted'])}; heuristic numerically invalid {len(a['heuristic_invalid'])}",
        f"- BEAM=4 geomean speedup vs heuristic (valid): {_f(a['gmean_beam4_speedup_vs_heuristic_valid'])}x; total BEAM=4 wall {_f(a['total_beam4_wall_s'], 1)} s",
        f"- BEAM=4 invalid reasons: `{json.dumps(a['beam4_invalid_reasons'])}`", ""]
  if a["skipped"]: L += ["Skipped kernels: " + ", ".join(f"`{s['kernel_hash'][:12]}` ({(s['error'] or '')[:80]})" for s in a["skipped"]), ""]
  L += ["## Methods on Metal (paired kernel set)", "",
        "| method | n | geomean vs heur | % of BEAM=4 (b4-valid) | fallback | bad-cand rate (<1.0x or invalid) | slot-0 gmean (valid) | slot-0 bad | wall / BEAM=4 wall |",
        "|---|---|---|---|---|---|---|---|---|"]
  for t, m in r["methods"].items():
    L.append(f"| `{t}` | {m['n']} | {_f(m['gmean_speedup_vs_heuristic'])}x | {_f(m['pct_of_beam4'], 1, '%')} | {m['fallback_heuristic']} | "
             f"{_f(m['bad_candidate_rate'])} | {_f(m['slot0_gmean_unclamped_valid'])}x | {_f(m['slot0_bad_rate'])} | {_f(m['wall_fraction_total'])} |")
  hdr = ["| slice | n | JEPA_enc | B2_AB2 | ratio | 95% CI | p_boot | p_wilcoxon | W/L/T |", "|---|---|---|---|---|---|---|---|---|"]
  c = r["jepa_enc_vs_b2_ab2"]
  L += ["", "## JEPA_enc (`best_jepa_ab2`, encoder_score, cal) vs B2_AB2 (`best_supervised_ab2`, encoder_score, cal)", ""] + hdr
  L.append(_cmp_row("overall", c["overall"]))
  for f, v in c["per_family"].items(): L.append(_cmp_row(f, v))
  L.append(_cmp_row("BEAM=4-valid kernels", c["beam4_valid_only"]))
  L.append(_cmp_row("slot 0 (pure 1-shot, both valid)", c["slot0_unclamped_both_valid"]))
  L.append(_cmp_row("slot 0 clamped (invalid/slower -> 1.0x)", c["slot0_clamped"]))
  L.append(_cmp_row("low-noise slice (ref drift <=3%, heur CV <=5%)", r["jepa_enc_vs_b2_ab2_low_noise"]["cmp"]))
  w = c["wall_time_B_over_J"]
  L += ["", f"Wall-time: B2 / JEPA geomean = {_f(w.get('ratio'))}x (CI {[_f(x) for x in (w.get('ci95') or [])]}, Wilcoxon p = {_p(w.get('p_wilcoxon'))}).", "",
        "## Secondary comparisons", ""] + hdr
  for k, v in r["secondary"].items(): L.append(_cmp_row(k, v))
  L += ["", "## 4 hardware targets (same 60-kernel OOD protocol, JEPA_enc vs B2_AB2, each target's own BEAM=4 / heuristic)", "",
        "| target | n | JEPA_enc gmean | B2_AB2 gmean | ratio | 95% CI | p_wilcoxon | W/L/T | JEPA % of BEAM=4 | B2 % of BEAM=4 | JEPA bad-cand | B2 bad-cand | slot-0 ratio (p_wil) |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
  for hw, x in r["cross_hardware"].items():
    cc, ci = x["cmp"], x["cmp"].get("ci95") or [None, None]
    L.append(f"| {hw} | {x['n']} | {_f(x['jepa']['gmean_speedup_vs_heuristic'])}x | {_f(x['b2']['gmean_speedup_vs_heuristic'])}x | **{_f(cc.get('ratio'))}x** | "
             f"[{_f(ci[0])}, {_f(ci[1])}] | {_p(cc.get('p_wilcoxon'))} | +{cc.get('wins')}/-{cc.get('losses')}/={cc.get('ties')} | "
             f"{_f(x['jepa']['pct_of_beam4'], 1, '%')} | {_f(x['b2']['pct_of_beam4'], 1, '%')} | {_f(x['jepa']['bad_candidate_rate'])} | "
             f"{_f(x['b2']['bad_candidate_rate'])} | {_f(x['slot0_unclamped'].get('ratio'))}x ({_p(x['slot0_unclamped'].get('p_wilcoxon'))}) |")
  n = r["noise"]
  L += ["", "## macOS timing noise (honest)", "",
        f"- timed rows {n['timed_rows']} (valid {n['valid_rows']}); per-schedule CV% over repeats: median {_f(n['cv_pct_all_valid_rows']['median'], 2)}, "
        f"p90 {_f(n['cv_pct_all_valid_rows']['p90'], 2)}, max {_f(n['cv_pct_all_valid_rows']['max'], 1)}, >5%: {_f(n['cv_pct_all_valid_rows']['frac_gt_5'])}, "
        f">10%: {_f(n['cv_pct_all_valid_rows']['frac_gt_10'])}",
        f"- Step-A heuristic CV%: median {_f(n['heuristic_cv_pct_stepA']['median'], 2)}, p90 {_f(n['heuristic_cv_pct_stepA']['p90'], 2)}, max {_f(n['heuristic_cv_pct_stepA']['max'], 1)}",
        f"- reference-kernel drift proxy per timing window: median {_f(n['ref_kernel_drift_pct']['median'], 2)}%, p90 {_f(n['ref_kernel_drift_pct']['p90'], 2)}%, "
        f"max {_f(n['ref_kernel_drift_pct']['max'], 1)}%, windows >3%: {_f(n['ref_kernel_drift_pct']['frac_gt_3'])}",
        f"- {n['note']}", "", "## Coverage / errors", ""]
  for t, v in r["coverage"].items(): L.append(f"- `{t}`: {v['kernels']} kernels, {len(v['errors'])} errors {json.dumps(v['errors'])[:400]}")
  return "\n".join(L) + "\n"

# ====================================================================================================== CLI
def build_parser():
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument("--remote", choices=["helper", "beam4ref", "search"])
  ap.add_argument("--remote-base", default=os.environ.get("TINY_RSI_METAL_BASE", str(Path.home() / REMOTE_DIRNAME)))   # runs ON the Mac (--remote modes)
  ap.add_argument("--corpus"); ap.add_argument("--trace"); ap.add_argument("--out-dir"); ap.add_argument("--kernels"); ap.add_argument("--k2f")
  ap.add_argument("--run", choices=[r[0] for r in RUNS])
  ap.add_argument("--repeats", type=int, default=11); ap.add_argument("--warmup", type=int, default=2)
  ap.add_argument("--padto", action=argparse.BooleanOptionalAction, default=True)
  ap.add_argument("--beam4-parallel", type=int, default=None); ap.add_argument("--beam-timeout-s", type=float, default=120.0)
  ap.add_argument("--cand-timeout-s", type=float, default=15.0)
  ap.add_argument("--scrub-mode", choices=["ordered", "synced"], default="ordered", help="see MetalTimer.time_once")
  ap.add_argument("--warm-ms", type=float, default=50.0, help="sustained scrub load before every timed block (MetalTimer.warm_load)")
  ap.add_argument("--host", default=HOST)
  ap.add_argument("--steps", nargs="+", default=[], help="provision estimate beam4 search search_<tag> fetch lance audit")
  ap.add_argument("--subset", choices=["all60", "strat30"], default="all60")
  ap.add_argument("--plan-only", action="store_true"); ap.add_argument("--local-out", default=str(LOCAL_OUT))
  ap.add_argument("--verdict-file", default=None, help="markdown verdict paragraph spliced into the audit .md")
  return ap

def main(argv=None) -> int:
  a = build_parser().parse_args(argv)
  if a.remote == "helper": return remote_helper(a)
  if a.remote == "beam4ref": return remote_beam4ref(a)
  if a.remote == "search": return remote_search(a)
  os.environ["CUDA_VISIBLE_DEVICES"] = ""                      # this worker never touches the local GPU
  local_out = Path(a.local_out); local_out.mkdir(parents=True, exist_ok=True)
  steps = [s for st in a.steps for s in ([f"search_{t}" for t, *_ in RUNS] if st == "search" else [st])]
  if a.plan_only:
    print(json.dumps({"host": a.host, "remote": f"~/{REMOTE_DIRNAME}/transfer", "steps": steps, "runs": RUNS, "search_kw": SEARCH_KW, "subset": a.subset,
                      "repeats": a.repeats, "warmup": a.warmup, "beam_timeout_s": a.beam_timeout_s, "cand_timeout_s": a.cand_timeout_s,
                      "gpu_id": GPU_ID, "gpu_spec": GPU_SPEC, "scripts": step_bodies(a)}, indent=1)); return 0
  log_p = local_out / "runner_log.json"
  log = json.loads(log_p.read_text()) if log_p.exists() else {"invocations": []}
  inv = {"started_at": now(), "argv": sys.argv, "steps": {}}; log["invocations"].append(inv)
  rem = None
  def R():
    nonlocal rem
    if rem is None: rem = remote_base_cls()(a.host, local_out / "logs")
    return rem
  rc_all = 0
  try:
    for s in steps:
      t0 = time.time(); print(f"== step {s}", flush=True); rec: dict = {}
      if s == "provision":
        ood = json.loads(OOD60.read_text())
        rec["bundle"] = build_bundle(local_out / "inputs" / "bundle.tgz", select_kernels(ood, "all60"))
        R().ssh(f"mkdir -p {R().base}/transfer/out/logs {R().base}/tmp {R().base}/cache", timeout=60)
        R().scp_to([local_out / "inputs" / "bundle.tgz"], f"{R().base}/transfer")
        rc = R().run_step("v2c_provision", step_bodies(a)["provision"], timeout_s=1800, poll_s=10)
      elif s in ("estimate", "beam4") or s.startswith("search_"):
        R().scp_to([HERE / "metal_transfer_runner.py"], f"{R().base}/transfer/src/scripts")    # keep the remote runner in sync
        tmo = {"estimate": 1800, "beam4": 4 * 3600}.get(s, 4 * 3600)
        rc = R().run_step(f"v2c_{s}", step_bodies(a)[s], timeout_s=tmo, poll_s=30)
      elif s == "fetch":
        R().scp_from(f"{R().base}/transfer/out/.", local_out); rc = 0
      elif s == "lance":
        rows = trace_rows_for_lance([local_out / "traces_metal.jsonl"])
        rec["lance"] = write_metal_lance(rows, local_out / "traces_metal.lance"); jdump(local_out / "traces_metal_lance_summary.json", rec["lance"]); rc = 0
      elif s == "audit":
        res = audit(local_out, a.subset); jdump(local_out / "metal_transfer_audit.json", res)
        v = Path(a.verdict_file).read_text() if a.verdict_file else ""
        (local_out / "metal_transfer_audit.md").write_text(audit_markdown(res, v)); rc = 0
        print(json.dumps(res["cross_hardware"]["apple_m1_max_metal"]["cmp"], indent=1))
      else: raise SystemExit(f"unknown step {s}")
      inv["steps"][s] = {"rc": rc, "wall_s": round(time.time() - t0, 1), **rec}
      print(f"== step {s} rc={rc} ({time.time() - t0:.0f}s)", flush=True)
      if rc != 0:
        rc_all = rc
        if s == "provision": break
  finally:
    inv["finished_at"] = now()
    if rem is not None: inv["commands"] = rem.cmds
    jdump(log_p, log)
  return 0 if rc_all == 0 else 1

if __name__ == "__main__":
  sys.exit(main())
