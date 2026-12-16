#!/usr/bin/env python3
"""JEPA_BEAM: model-guided schedule search for tinygrad kernels (Worker 4A, Phase 2).

Venv isolation (AGENTS.md): this file has TWO roles and never mixes torch with tinygrad in one process.
  * controller  (src/.venv, torch, CPU-only scoring): loads the JEPA checkpoint, scores candidates, applies the
                counterfactual residual, decides which top-K schedules to compile/time. Sets CUDA_VISIBLE_DEVICES="" for
                itself before torch is imported, so torch can never open a CUDA context.
  * helper      (tinygrad-target/.venv via `nix develop`, `--helper`, STDLIB + TINYGRAD ONLY, never imports torch): the sole
                CUDA context. Holds scripts/gpu_guard.GpuGuard, expands Scheduler states (get_kernel_actions), compiles and
                times ONLY the schedules the controller asks for with tg_worker's hygienic KernelBench (noopt reference
                numerical check, persistent 96 MiB L2 scrub before every repeat, full launch grid / allow_test_size=False,
                synchronized CUDA-event timing, median+IQR, clock-drift window > 3 % => rows invalid).
  JSON-lines RPC over the helper's stdin/stdout: load | expand | validate | time | beam4 | quit.

Modes (controller):
  --mode latent_rollout : z0 = E(G_0) once; candidate action trees up to horizon H expanded purely in latent space with
                          P_phi (depth-1 action set from the helper is reused at every depth -> deeper sequences are checked
                          cheaply with `validate` before timing); critic on z_hat; residual r_k; time top-K.
  --mode encoder_score  : helper expands real Scheduler states (CPU only) level by level (beam width W, depth H); each child
                          G_{t+1} is scored with E(G_{t+1}) + critic + r_k; time top-K.
  --mode hybrid         : (JepaWorldModel only; ValueError for B2) encoder_score's expansion, every child scored by BOTH the
                          encoder view Critic(E(G_{t+1}), z0) and the latent view Critic(P_phi(z_parent, a), z0) of the same
                          checkpoint: y, p, z = 0.5 * (enc + lat); heuristic anchor = 0.5 * (Critic(E(G_heur)) + Critic(rollout)).
Tolerances (AGENTS.md): every timed schedule carries tc_used / tol_atol / tol_rtol / out_dtypes exactly as enforced by
  tg_worker.KernelBench.check_and_time (TC_TOL only for TC schedules on bf16/f16 operands, else TOL; None = bit-exact), and every
  kernel record carries num_tol_atol / num_tol_rtol / tc_used / out_dtypes of the selected schedule (heuristic on fallback) + "timed".
Calibration (--calibrate): anchor 1 = heuristic schedule (y_obs = 0, y_hat = model score of the heuristic); with
  --sequential-anchor the calibrated top-1 is timed first and becomes anchor 2, then the remaining K-1 are re-ranked.
Output: search_bench_<method>.json (contract with Worker 4B's benchmark_card.py), or --out-file NAME inside --out-dir (so a
  --calibrate and a --no-calibrate run can share --method; benchmark_card pairs them by method + mode). Top-level "role" is C for
  JepaWorldModel checkpoints and B2 for SupervisedGraphBaseline (encoder_score only); default method names start with
  jepa_/supervised_ accordingly.
BEAM=4 reference: --beam4-cache FILE reuses {kernel_hash: {wall_s, us, valid, num_err, reason, replay, parallel, heuristic_us}}
  entries and atomically (tmp + os.replace) appends every newly measured kernel; heuristic_us is always measured live.
  --beam4-parallel N: tinygrad's PARALLEL is a ContextVar (stock default = CPU count); tg_worker._setup_env forces PARALLEL=0,
  so the helper restores the stock default (or N) with Context(PARALLEL=N) around beam_search only (pool spawned before the timed
  region, terminated on close). BEAM_PADTO / IGNORE_BEAM_CACHE=1 / allow_test_size=False stay enforced.

Live Selective-JEPA_BEAM (Worker V2-A; opt-in, --selective-mode none == v1 behaviour):
  Every JEPA kernel record carries top1_div = ||P_phi^H(z_0, a_1..H) - E_theta(G_H)||_2 and top1_reldiv (= div / ||E(G_H)||) of the
  candidate s* ranked #1 by the model BEFORE any timing (definition identical to eval/eval_abstention_curve.py). With
  --selective-mode none it is a post-hoc diagnostic (computed after method_wall_s is taken); otherwise it routes the kernel:
    escalate_beam4 : div > tau -> BEAM=4 schedule (--beam4-cache or live), method_wall_s = lookahead_s + beam4_wall_s (no free lunch),
                     records escalated / escalation_reason / pre_escalation_top1_div / tau_val.
    expand_k       : div > tau -> compile + time --selective-expand-k candidates instead of --top-k (real wall time).
  tau: --selective-tau, or --selective-q-val q -> tau_val = quantile_q of VAL top-1 div (splits.json val kernels ONLY, Lance scan
  pushed down to kernel_hash IN val, gpu_id = RTX 5060 Ti); metadata stored under "selective_calibration" in the output JSON.
  load_checkpoint() handles Phase 2 (jepa / supervised), Track C finetune/probe/scratch and SSL-backbone (jepa_cfg) layouts.

v2.1 H2 extensions (opt-in; defaults reproduce the V2-A behaviour and record schema exactly):
  --ensemble-checkpoints P1..PM : M models (B2_AB2 seeds or JEPA) score EVERY candidate (encoder_score: Critic_m(E_m(G_s), E_m(G_0));
      latent_rollout: JEPA members only, Critic_m(P_phi_m^H(E_m(G_0), a_1..H), E_m(G_0))). Ranking, beam pruning and the
      counterfactual calibration run on the ensemble MEAN (anchor y_hat = ensemble mean on the heuristic; similarity features =
      concatenated member latents). The M-model inference is inside lookahead_s / method_wall_s (real wall clock; ens_score_s logs
      it). ens_top1_std = std_m(y_m(s*)) (ddof=0) of the top-1 candidate, ens_kernel_mean_std over all scored candidates.
  --selective-signal {divergence, ensemble_var}: route expand_k / escalate_beam4 on top-1 div (default) or on ens_top1_std; the
      ensemble_var tau is the VAL quantile of the ensemble top-1 std (val rows only, eval/eval_ensemble_uncertainty definitions).
  --selective-norm {none, per_step, matched_h} (divergence only): per_step compares div / H (H = len(actions) of s*) against a tau
      calibrated on VAL div / H; matched_h calibrates tau on VAL top-1 picks restricted to the deepest VAL horizon H_ref (= max VAL H,
      typically 4) and compares div / f(H / H_ref) (f = 1 | linear | sqrt, --selective-h-scaling) i.e. tau_effective = tau * f.
      Records log div_raw, div_norm, signal_value, tau_effective, selective_norm, selective_h_ref.

v2.2-2 extensions (opt-in; defaults reproduce the v2.1 behaviour and decisions exactly):
  --selective-signal also accepts jepa_div (= divergence) / b2_ensemble_std (= ensemble_var) and the cheap 1x signals
      hetero_nll    : sigma = exp(0.5 log_var) of a B2_AB2_HeteroNLL checkpoint at s* (encoder_score)
      mahalanobis   : sqrt((z - mu)^T Sigma^-1 (z - mu)) of s*'s latent (E(G_{t+1}) in encoder_score, z_hat in latent_rollout) with
                      the TRAIN-only stats of --mahalanobis-stats (eval/eval_cheap_uncertainty.py --save-mahalanobis-stats)
      valid_entropy : H(p_valid(s*)) (0 extra forward passes)
      mc_dropout    : std of y(s*) over --mc-samples stochastic passes (only nn.Dropout active, seed --mc-seed + t)
    tau_val = VAL quantile q (--selective-q-val) of the same signal at the same VAL top-1 picks (splits.json val kernels only,
    sm_120 gpu_id); metadata under "selective_calibration". Records add top1_signal_s (cost of the signal, inside lookahead_s when
    it routes the kernel).
  Per-kernel timing breakdown (always on; additive record keys, --no-timing-breakdown drops them): load_s (helper load incl. live
    heuristic timing; outside method_wall_s), and inside the method region [t0, method_wall]: ast_materialize_s (helper expand /
    validate RPCs = CPU apply_opt + graph building/serialization, plus controller graph decoding), model_infer_s (forward time of
    encoder / action encoder / predictor / critic modules, measured with forward hooks), compile_and_time_s (helper `time` RPCs =
    real GPU compile + hygienic timing), beam4_call_s (escalation BEAM=4 RPC), other_s, total_search_s (= method_wall_s).
    --beam-width 16 --horizon 8 (deep open-loop crossover) works for encoder_score and latent_rollout (--max-latent-nodes caps the
    latent tree, default 4096 as before).

  # controller (src venv; spawns the helper through nix develop + tinygrad-target/.venv):
  CUDA_VISIBLE_DEVICES="" src/.venv/bin/python src/envs/tinygrad_rsi/jepa_search.py --checkpoint runs/phase2/jepa/best_jepa.pt \
      --corpus src/data/phase1_corpus --kernels hashes.json --mode latent_rollout --top-k 4 --calibrate --out-dir runs/phase2/search
"""
from __future__ import annotations

import argparse, base64, json, math, os, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
JEPA_LAB = HERE.parents[1]
REPO = JEPA_LAB.parent
TG_PY = REPO / "tinygrad-target" / ".venv" / "bin" / "python"

# ====================================================================================================== helper (tinygrad venv)
class _Helper:
  """Runs inside tinygrad-target/.venv. stdlib + tinygrad only."""
  def __init__(self, corpus: Path, offline: bool, repeats: int, warmup: int, padto: bool, beam4_parallel: int | None = None):
    sys.path.insert(0, str(HERE)); sys.path.insert(0, str(JEPA_LAB))
    import tg_worker as W
    W._setup_env("cuda", padto)        # forces PARALLEL=0 in os.environ (data-collection compile timings stay single-process)
    self.W, self.corpus, self.offline, self.padto = W, corpus, offline, padto
    # BEAM=4 fairness: tinygrad.helpers.PARALLEL is a ContextVar whose stock default is the CPU count (when > 1 and VIZ == 0), i.e.
    # BEAM compiles candidates in a spawn worker pool. _setup_env's PARALLEL=0 would pin BEAM=4 to ONE core and inflate its
    # wall-clock (=> flatter wall_time_fraction for us). beam4() therefore re-enables tinygrad's real default via
    # Context(PARALLEL=n) right around beam_search; None / < 0 -> tinygrad's default formula, 0 -> serial (old behaviour).
    from tinygrad.helpers import CPU_COUNT, VIZ
    self.beam4_parallel = (CPU_COUNT if VIZ == 0 and CPU_COUNT > 1 else 0) if beam4_parallel is None or beam4_parallel < 0 else int(beam4_parallel)
    self.index = {k["kernel_hash"]: k for k in W.load_corpus(corpus, None, set())}
    self.kernels: dict = {}
    self.guard = self.timer = None
    if offline:
      from tinygrad.helpers import Target
      from tinygrad.renderer.cstyle import CUDARenderer
      self.ren = CUDARenderer(Target(device="CUDA", arch="sm_120"))   # no CUDA context: expand/validate only
      self.spec = [0.0] * 8
    else:
      from scripts.gpu_guard import GpuGuard
      self.guard = GpuGuard(timeout_s=120); self.guard.__enter__()
      self.timer = W.GpuTimer("CUDA", repeats, warmup); self.ren = self.timer.ren
      self.spec, _ = W.gpu_spec("CUDA")
      self.timer.stabilize()

  def close(self):
    try:                                          # BEAM worker pool (spawned lazily by beam4) must not outlive the helper
      from tinygrad.engine.worker import terminate_worker_pool
      terminate_worker_pool()
    except Exception: pass
    if self.guard is not None:
      g, self.guard = self.guard, None
      g.__exit__(None, None, None)

  def _k(self, kh):
    if kh in self.kernels: return self.kernels[kh]
    import pickle
    W = self.W
    ast = pickle.loads((self.corpus / self.index[kh]["ast_file"]).read_bytes())
    if self.offline:
      from tinygrad.codegen.opt.heuristic import hand_coded_optimizations
      base = W.base_scheduler(W.preopt_sink(ast, self.ren), self.ren)
      st = {"base": base, "heur": hand_coded_optimizations(base.copy()), "kb": None, "ast": ast}
    else:
      kb = W.KernelBench(self.timer, ast)
      st = {"base": kb.base, "heur": kb.heur, "kb": kb, "ast": ast}
    self.kernels = {kh: st}                       # keep only the current kernel's buffers alive
    return st

  def _tol_meta(self, kb, tc_used: bool) -> dict:
    """Numerical tolerance ACTUALLY enforced by kb.check_and_time(prg, tc_used) (AGENTS.md: explicit tolerances logged).
    Mirrors tg_worker exactly: tt = kb.tc_tol(tc_used) (TC_TOL[half_kind] iff a TC schedule on bf16/f16 operands, else None);
    per output slot i, tg_worker.compare uses W._tol(kb._dt(i), tt) and falls back to a bit-exact comparison when that is None
    (non-float) or the dtype has no struct fmt (other than bf16). -> max atol / rtol over the tolerance-checked outputs (None when
    every output is compared bit-exactly), the TC flag, the per-output dtype names, and the TC override (None = default TOL)."""
    if kb is None: return {"tc_used": bool(tc_used), "tol_atol": None, "tol_rtol": None, "out_dtypes": [], "tc_tol": None}
    W = self.W; tt = kb.tc_tol(bool(tc_used)); atol = rtol = None; dts = []
    for i in kb.outs:
      dt = kb._dt(i); dts.append(dt.name); tol = W._tol(dt, tt)
      if tol is None or (dt.fmt is None and dt.name not in ("bf16", "bfloat16")): continue     # compare(): bit-exact branch
      atol = tol[0] if atol is None else max(atol, tol[0]); rtol = tol[1] if rtol is None else max(rtol, tol[1])
    return {"tc_used": bool(tc_used), "tol_atol": atol, "tol_rtol": rtol, "out_dtypes": dts, "tc_tol": list(tt) if tt else None}

  def _apply(self, base, replay):
    s = base.copy()
    for o in replay: s.apply_opt(self.W.replay_to_opt(o))
    return s

  def load(self, kh):
    import canonicalize as C
    st = self._k(kh); W = self.W
    hus = herr = None; hok = True; htol = self._tol_meta(None, False)
    if st["kb"] is not None:
      cw = W.ClockWindow(self.guard, self.timer); cw.begin(); r = st["kb"].check_and_time(st["kb"].heur_prg, st["kb"].heur_tc); cw.end()
      hus, herr, hok = r["median"], r["err"], bool(r["ok"])
      htol = self._tol_meta(st["kb"], st["kb"].heur_tc)
    return {"kernel_hash": kh, "model_family": self.index[kh].get("model_family", ""), "gpu_spec": self.spec, "heuristic_us": hus,
            "heuristic_num_err": herr, "heuristic_ok": hok, "heuristic_tc_used": htol["tc_used"], "heuristic_tol_atol": htol["tol_atol"],
            "heuristic_tol_rtol": htol["tol_rtol"], "out_dtypes": htol["out_dtypes"],
            "base_graph": base64.b64encode(C.serialize_graph(st["base"])).decode(),
            "heur_graph": base64.b64encode(C.serialize_graph(st["heur"])).decode(),
            "heur_opts": W.encode_opts_list(st["heur"].applied_opts, st["base"])}

  def expand(self, kh, prefix, with_graphs=True):
    import canonicalize as C
    from tinygrad.codegen.opt.search import get_kernel_actions
    st = self._k(kh); s = self._apply(st["base"], prefix)
    out = []
    for s2 in get_kernel_actions(s, include_0=False).values():
      a = s2.applied_opts[-1]
      out.append({"replay": [self.W.opt_to_replay(o) for o in s2.applied_opts], "action": C.encode_opt_action(a, s),
                  "graph": base64.b64encode(C.serialize_graph(s2)).decode() if with_graphs else None})
    return {"children": out}

  def validate(self, kh, seqs, with_graphs=False):
    import canonicalize as C
    st = self._k(kh); res = []
    for q in seqs:
      try:
        s = self._apply(st["base"], q)
        res.append({"ok": True, "graph": base64.b64encode(C.serialize_graph(s)).decode() if with_graphs else None})
      except Exception as e: res.append({"ok": False, "err": f"{type(e).__name__}: {str(e)[:120]}"})
    return {"results": res}

  def time(self, kh, seqs):
    if self.offline: raise RuntimeError("helper is --offline: no timing")
    W = self.W; st = self._k(kh); kb = st["kb"]
    from tinygrad.codegen.opt import OptOps
    cw = W.ClockWindow(self.guard, self.timer); cw.begin(); res = []
    for q in seqs:
      r = {"replay": q, "valid": False, "us": None, "num_err": None, "reason": "", "compile_ms": None,
           "tc_used": None, "tol_atol": None, "tol_rtol": None, "out_dtypes": None, "tc_tol": None}
      try:
        s = self._apply(st["base"], q)
        t0 = time.perf_counter(); prg = W.compile_sched(s); r["compile_ms"] = (time.perf_counter() - t0) * 1e3
        tc = any(o.op is OptOps.TC for o in s.applied_opts)
        r.update(self._tol_meta(kb, tc))           # the tolerances check_and_time(prg, tc) enforces below
        m = kb.check_and_time(prg, tc)
        r.update(us=m["median"], iqr=m["iqr"], num_err=m["err"])
        if not m["ok"]: r["reason"] = "numerical_mismatch"
        elif not (math.isfinite(m["median"]) and m["median"] > 0): r["reason"] = "bad_timing"
        else: r["valid"] = True
      except Exception as e:
        r["reason"] = f"error:{type(e).__name__}:{str(e)[:160]}"
        try: self.timer.sync()
        except Exception: pass
      res.append(r)
    cw.end(); d_gfx, d_mem, tmax, _ = cw.drift()
    if d_gfx > 3.0 or d_mem > 3.0 or tmax > 80.0:
      for r in res:
        if r["valid"]: r["valid"] = False; r["reason"] = f"clock_drift:{d_gfx:.2f}%gfx/{d_mem:.2f}%mem"
    return {"results": res, "clock_drift_gfx_pct": d_gfx, "clock_drift_mem_pct": d_mem, "max_temp_c": tmax}

  def beam4(self, kh, amt=4):
    if self.offline: raise RuntimeError("helper is --offline: no timing")
    from tinygrad.codegen.opt.search import beam_search
    from tinygrad.helpers import Context
    from tinygrad.engine.worker import get_worker_pool
    # hygiene invariants (fail closed): PADTO in the BEAM action space, no beam disk cache, full-size timing (allow_test_size=False)
    if os.environ.get("BEAM_PADTO") != ("1" if self.padto else "0") or os.environ.get("IGNORE_BEAM_CACHE") != "1":
      raise RuntimeError(f"beam4 env drifted: BEAM_PADTO={os.environ.get('BEAM_PADTO')} IGNORE_BEAM_CACHE={os.environ.get('IGNORE_BEAM_CACHE')}")
    st = self._k(kh)
    with Context(PARALLEL=self.beam4_parallel, IGNORE_BEAM_CACHE=1):
      get_worker_pool()   # one-time spawn of the compile pool OUTSIDE the timed region (a long-lived BEAM process pays it once)
      t0 = time.perf_counter(); s = beam_search(st["base"].copy(), amt, allow_test_size=False); wall = time.perf_counter() - t0
    replay = [self.W.opt_to_replay(o) for o in s.applied_opts]
    r = self.time(kh, [replay])["results"][0]
    return {"wall_s": wall, "replay": replay, "parallel": self.beam4_parallel,
            **{k: r.get(k) for k in ("us", "valid", "num_err", "reason", "tc_used", "tol_atol", "tol_rtol", "out_dtypes")}}

def helper_main(args) -> int:
  out = sys.stdout
  sys.stdout = sys.stderr                      # anything tinygrad prints must not corrupt the RPC channel
  h = _Helper(args.corpus, args.offline, args.repeats, args.warmup, args.padto, args.beam4_parallel)
  out.write(json.dumps({"ready": True, "offline": args.offline}) + "\n"); out.flush()
  try:
    for line in sys.stdin:
      if not line.strip(): continue
      req = json.loads(line); cmd = req.pop("cmd")
      if cmd == "quit": break
      try: resp = {"ok": True, **getattr(h, cmd)(**req)}
      except Exception as e: resp = {"ok": False, "error": f"{type(e).__name__}: {e}"}
      out.write(json.dumps(resp, default=str) + "\n"); out.flush()
  finally: h.close()
  return 0

# ====================================================================================================== controller (src venv)
class SubprocessBackend:
  """Talks to the helper in tinygrad-target/.venv (optionally wrapped in `nix develop`)."""
  def __init__(self, corpus: Path, offline: bool = False, use_nix: bool = True, extra_args: list[str] | None = None, python: Path = TG_PY):
    import subprocess
    env = dict(os.environ)
    orig = env.pop("_JEPA_SEARCH_ORIG_CVD", None)
    if offline: env["CUDA_VISIBLE_DEVICES"] = ""          # offline helper never needs the GPU
    elif orig is not None: env["CUDA_VISIBLE_DEVICES"] = orig
    else: env.pop("CUDA_VISIBLE_DEVICES", None)
    cmd = [str(python), str(Path(__file__).resolve()), "--helper", "--corpus", str(corpus)] + (["--offline"] if offline else []) + (extra_args or [])
    if use_nix: cmd = ["nix", "develop", str(REPO), "--command"] + cmd
    self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL if offline else None, text=True, env=env, cwd=str(REPO))
    first = self.p.stdout.readline()
    if not first or not json.loads(first).get("ready"): raise RuntimeError(f"helper failed to start: {first!r}")
  def _call(self, cmd, **kw):
    self.p.stdin.write(json.dumps({"cmd": cmd, **kw}) + "\n"); self.p.stdin.flush()
    line = self.p.stdout.readline()
    if not line: raise RuntimeError("helper died")
    r = json.loads(line)
    if not r.pop("ok"): raise RuntimeError(r.get("error"))
    return r
  def load(self, kh): return self._call("load", kh=kh)
  def expand(self, kh, prefix, with_graphs=True): return self._call("expand", kh=kh, prefix=prefix, with_graphs=with_graphs)["children"]
  def validate(self, kh, seqs, with_graphs=False): return self._call("validate", kh=kh, seqs=seqs, with_graphs=with_graphs)["results"]
  def time(self, kh, seqs): return self._call("time", kh=kh, seqs=seqs)["results"]
  def beam4(self, kh): return self._call("beam4", kh=kh)
  def close(self):
    if self.p.poll() is not None:
      rc = self.p.returncode
      if rc != 0: raise RuntimeError(f"helper exited with code {rc} (possible postflight GpuGuard failure)")
      return
    try:
      self.p.stdin.write(json.dumps({"cmd": "quit"}) + "\n"); self.p.stdin.flush()
      rc = self.p.wait(timeout=60)
    except Exception:
      self.p.kill()
      try: self.p.wait(timeout=5)
      except Exception: pass
      raise
    if rc != 0:
      raise RuntimeError(f"helper exited with code {rc} (possible postflight GpuGuard failure)")

_TB = {"decode_s": 0.0}             # controller-side graph deserialization time (part of ast_materialize_s)

def _decode(b64: str) -> dict:
  t = time.perf_counter()
  if str(HERE) not in sys.path: sys.path.insert(0, str(HERE))
  from canonicalize import deserialize_graph
  g = deserialize_graph(base64.b64decode(b64))
  _TB["decode_s"] += time.perf_counter() - t
  return g

class _TimedBackend:
  """Per-kernel accounting proxy around the helper backend (installed only for the duration of search_kernel)."""
  KEY = {"load": "load_s", "expand": "ast_rpc_s", "validate": "ast_rpc_s", "time": "compile_and_time_s", "beam4": "beam4_call_s"}
  def __init__(self, be, acc): object.__setattr__(self, "_be", be); object.__setattr__(self, "_acc", acc)
  def __getattr__(self, k): return getattr(self._be, k)
  def __setattr__(self, k, v): setattr(self._be, k, v)
  def _t(self, name, *a, **kw):
    t = time.perf_counter()
    try: return getattr(self._be, name)(*a, **kw)
    finally: self._acc[self.KEY[name]] = self._acc.get(self.KEY[name], 0.0) + time.perf_counter() - t
  def load(self, *a, **kw): return self._t("load", *a, **kw)
  def expand(self, *a, **kw): return self._t("expand", *a, **kw)
  def validate(self, *a, **kw): return self._t("validate", *a, **kw)
  def time(self, *a, **kw): return self._t("time", *a, **kw)
  def beam4(self, *a, **kw): return self._t("beam4", *a, **kw)

class _InferClock:
  """Forward-time of the neural modules (encoder / action_enc / predictor / critic of the primary + ensemble members) via forward
  pre/post hooks (outermost call only, so nested module calls are never double counted). remove() detaches every hook."""
  def __init__(self, models, acc):
    self.acc, self.depth, self.t0, self.handles = acc, 0, 0.0, []
    seen = set()
    for m in models:
      for name in ("encoder", "action_enc", "predictor", "critic"):
        mod = getattr(m, name, None)
        if mod is None or id(mod) in seen or not hasattr(mod, "register_forward_hook"): continue
        seen.add(id(mod))
        self.handles += [mod.register_forward_pre_hook(self._pre), mod.register_forward_hook(self._post)]
  def _pre(self, *_):
    if self.depth == 0: self.t0 = time.perf_counter()
    self.depth += 1
  def _post(self, *_):
    self.depth -= 1
    if self.depth == 0: self.acc["model_infer_s"] = self.acc.get("model_infer_s", 0.0) + time.perf_counter() - self.t0
  def remove(self):
    for h in self.handles: h.remove()
    self.handles = []

class JepaBeamSearcher:
  """Controller-side search. `backend` implements load/expand/validate/time/beam4 (SubprocessBackend or a CPU mock).
  `kernel_to_family` (splits.json) maps kernel_hash -> canonical model_family for the output records."""
  # v2.1 H2 defaults at class level so subclasses that bypass __init__ (b1_live_search.B1Searcher) keep the V2-A behaviour
  ensemble = None; ensemble_labels = None; selective_signal = "divergence"; selective_norm = "none"
  selective_h_ref = None; selective_h_scaling = "none"; _v21 = False
  # v2.2-2 defaults (class level for the same reason)
  selective_signal_requested = None; mahalanobis_stats = None; mc_samples = 10; mc_seed = 0; timing_breakdown = True
  _tb_acc = None; _tb_marks = None
  def __init__(self, model, scaler, backend, mode: str = "latent_rollout", top_k: int = 4, horizon: int = 2, beam_width: int = 4,
               calibrate: bool = True, cal_mode: str = "similarity", sequential_anchor: bool = True, latent_shift: bool = False,
               max_latent_nodes: int = 4096, valid_threshold: float = 0.5, kernel_to_family: dict | None = None,
               beam4_cache: Path | str | None = None, role: str | None = None, selective_mode: str = "none",
               selective_tau: float | None = None, selective_expand_k: int = 8, selective_calibration: dict | None = None,
               ensemble_models: list | None = None, ensemble_labels: list | None = None, selective_signal: str = "divergence",
               selective_norm: str = "none", selective_h_ref: int | None = None, selective_h_scaling: str = "none",
               mahalanobis_stats: dict | None = None, mc_samples: int = 10, mc_seed: int = 0, timing_breakdown: bool = True):
    self.k2f = kernel_to_family or {}
    import torch
    if mode not in MODES: raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
    # JepaWorldModel supports every mode; SupervisedGraphBaseline (B2: encoder + critic only, no predictor/action encoder) only
    # encoder_score, which touches nothing but model.encoder and model.critic. hybrid needs BOTH E and P_phi (JEPA-only).
    if mode in ("latent_rollout", "hybrid") and not (hasattr(model, "predictor") and hasattr(model, "action_enc")):
      raise ValueError(f"mode={mode} needs a world model with predictor/action_enc; {type(model).__name__} supports encoder_score only")
    self.role = role or default_role(model)
    self.beam4_cache_path = Path(beam4_cache) if beam4_cache else None
    self.beam4_cache: dict = (json.loads(self.beam4_cache_path.read_text()) if self.beam4_cache_path and self.beam4_cache_path.exists()
                              and self.beam4_cache_path.stat().st_size else {})
    self.torch, self.model, self.scaler, self.backend = torch, model.eval(), scaler, backend
    self.mode, self.top_k, self.horizon, self.beam_width = mode, top_k, horizon, beam_width
    self.calibrate, self.cal_mode, self.sequential, self.latent_shift = calibrate, cal_mode, sequential_anchor, latent_shift
    self.max_latent_nodes, self.valid_threshold = max_latent_nodes, valid_threshold
    self.device = next(model.parameters()).device
    assert self.device.type == "cpu", "controller scoring must stay on CPU (the helper owns the only CUDA context)"
    # Live Selective-JEPA_BEAM (opt-in; "none" == v1 behaviour, only adds the zero-decision top1_div diagnostics to each record)
    if selective_mode not in SELECTIVE_MODES: raise ValueError(f"selective_mode must be one of {SELECTIVE_MODES}, got {selective_mode!r}")
    self.has_world_model = hasattr(model, "predictor") and hasattr(model, "action_enc")
    req_signal = selective_signal
    selective_signal = SIGNAL_ALIASES.get(selective_signal, selective_signal)       # v2.2 aliases -> v2.1 canonical names
    self._init_v21(model, mode, latent_shift, ensemble_models, ensemble_labels, selective_mode, selective_signal, selective_norm,
                   selective_h_ref, selective_h_scaling)
    self.selective_signal_requested = req_signal
    self._init_v22(model, mode, selective_signal, mahalanobis_stats, mc_samples, mc_seed)
    self.timing_breakdown = bool(timing_breakdown)
    if selective_mode != "none":
      if self.selective_signal == "divergence" and not self.has_world_model:
        raise ValueError(f"selective_mode={selective_mode} needs a JEPA world model (predictor/action_enc)")
      if selective_tau is None or not math.isfinite(float(selective_tau)):
        raise ValueError(f"selective_mode={selective_mode} needs a finite selective_tau (explicit or VAL-calibrated)")
      if selective_mode == "expand_k" and int(selective_expand_k) < 1: raise ValueError("selective_expand_k must be >= 1")
    self.selective_mode = selective_mode
    self.selective_tau = float(selective_tau) if selective_tau is not None else None
    self.selective_expand_k = int(selective_expand_k)
    self.selective_calibration = selective_calibration

  def _init_v21(self, model, mode, latent_shift, ensemble_models, ensemble_labels, selective_mode, signal, norm, h_ref, h_scaling):
    if signal not in SELECTIVE_SIGNALS: raise ValueError(f"selective_signal must be one of {SELECTIVE_SIGNALS}, got {signal!r}")
    if norm not in SELECTIVE_NORMS: raise ValueError(f"selective_norm must be one of {SELECTIVE_NORMS}, got {norm!r}")
    if h_scaling not in H_SCALINGS: raise ValueError(f"selective_h_scaling must be one of {H_SCALINGS}, got {h_scaling!r}")
    if norm != "none" and signal != "divergence": raise ValueError("selective_norm applies to the divergence signal only")
    if norm == "matched_h" and (h_ref is None or int(h_ref) < 1): raise ValueError("selective_norm=matched_h needs selective_h_ref >= 1")
    ens = [(m.eval(), sc) for m, sc in (ensemble_models or [])]
    if signal == "ensemble_var" and selective_mode != "none" and len(ens) < 2:
      raise ValueError("selective_signal=ensemble_var needs >= 2 ensemble_models")
    if ens:
      if mode == "hybrid": raise ValueError("ensemble scoring supports mode encoder_score / latent_rollout (not hybrid)")
      if mode == "latent_rollout" and not all(hasattr(m, "predictor") and hasattr(m, "action_enc") for m, _ in ens):
        raise ValueError("ensemble latent_rollout needs JEPA world-model members; use encoder_score for B2 members")
      if latent_shift: raise ValueError("latent_shift is not defined for ensemble scoring")
      for m, _ in ens: assert next(m.parameters()).device.type == "cpu", "ensemble members must stay on CPU"
    self.ensemble = ens or None
    self.ensemble_labels = list(ensemble_labels) if ensemble_labels else ([f"m{i}" for i in range(len(ens))] if ens else None)
    self.selective_signal, self.selective_norm = signal, norm
    self.selective_h_ref, self.selective_h_scaling = (int(h_ref) if h_ref is not None else None), h_scaling
    self._v21 = bool(ens) or signal != "divergence" or norm != "none"

  def _init_v22(self, model, mode, signal, maha, mc_samples, mc_seed):
    self.mahalanobis_stats, self.mc_samples, self.mc_seed = maha, int(mc_samples), int(mc_seed)
    if signal not in V22_SIGNALS: return
    if self.ensemble: raise ValueError(f"selective_signal={signal} is a single-model (1x / MC) signal; drop --ensemble-checkpoints")
    if mode == "hybrid": raise ValueError(f"selective_signal={signal} supports mode encoder_score / latent_rollout")
    if signal == "hetero_nll":
      if not (getattr(model, "hetero_nll", False) and hasattr(getattr(model, "critic", None), "forward_full")):
        raise ValueError("selective_signal=hetero_nll needs a B2_AB2_HeteroNLL checkpoint (critic.forward_full -> log_var)")
      if mode != "encoder_score": raise ValueError("selective_signal=hetero_nll needs mode encoder_score")
    if signal == "mahalanobis":
      if not maha or "mu" not in maha or "precision" not in maha:
        raise ValueError("selective_signal=mahalanobis needs mahalanobis_stats (--mahalanobis-stats JSON, train-split fit)")
      if maha.get("fit_split", "train") != "train": raise ValueError("mahalanobis_stats must be fit on the train split only")
    if signal == "mc_dropout":
      import torch.nn as nn
      if self.mc_samples < 2: raise ValueError("selective_signal=mc_dropout needs mc_samples >= 2")
      if not any(isinstance(m, nn.Dropout) and float(m.p) > 0 for m in model.modules()):
        raise ValueError("selective_signal=mc_dropout needs a model with nn.Dropout(p > 0)")
    self._v21 = True

  def _v22_signal(self, kh, cand: dict, z0, gpu, info: dict) -> dict:
    """Routing value of the pre-timing top-1 candidate s* for the v2.2 cheap signals (definitions identical to
    eval/eval_cheap_uncertainty.py and to the VAL calibration in calibrate_selective_tau)."""
    import numpy as np
    from eval.eval_cheap_uncertainty import mahalanobis_distance, mc_dropout_mode
    from models.baselines import binary_entropy
    t = time.perf_counter(); torch = self.torch; sig = self.selective_signal; v = None
    with torch.no_grad():
      if sig == "valid_entropy": v = float(binary_entropy(np.array([cand["p"]]))[0])
      elif sig == "hetero_nll":
        z = cand.get("z_enc") if cand.get("z_enc") is not None else cand["z"]
        _, _, lv = self.model.critic.forward_full(z[None].to(z0.dtype), z0)
        v = float(torch.exp(0.5 * lv.float())[0])
      elif sig == "mahalanobis":
        z = next(x for x in (cand.get("z_enc"), cand.get("z_lat"), cand.get("z")) if x is not None)
        v = float(mahalanobis_distance(z.float()[None].numpy(), self.mahalanobis_stats)[0])
      elif sig == "mc_dropout":
        base = _decode(info["base_graph"]); ys = []
        g = None if self.mode == "latent_rollout" else self._target_graph(kh, cand["replay"])
        if self.mode != "latent_rollout" and g is None: return {"signal_value": None, "top1_signal_s": time.perf_counter() - t}
        with mc_dropout_mode(self.model):
          for i in range(self.mc_samples):
            torch.manual_seed(self.mc_seed + i)
            if self.mode == "latent_rollout":
              zz = self._encode([base], gpu)
              zh = self.model.predictor.rollout(zz, [self._act([a]) for a in cand["actions"]])[-1]
              y, _ = self._critic(zh, zz)
            else:
              zz = self._encode([base, g], gpu); y, _ = self._critic(zz[1:], zz[:1])
            ys.append(float(y[0]))
        v = float(np.std(ys))
    return {"signal_value": v, "top1_signal_s": time.perf_counter() - t}

  # ---- per-kernel timing breakdown (v2.2-2) ---------------------------------------------------------------------------
  def _tb_mark(self, name: str):
    if self._tb_acc is not None: self._tb_marks[name] = {**self._tb_acc, "decode_s": _TB["decode_s"]}

  def _tb_fields(self, rec: dict) -> dict:
    s, e = self._tb_marks.get("start"), self._tb_marks.get("end")
    if s is None or e is None: return {}
    d = lambda k: max(0.0, e.get(k, 0.0) - s.get(k, 0.0))
    ast, inf, ct, b4 = d("ast_rpc_s") + d("decode_s"), d("model_infer_s"), d("compile_and_time_s"), d("beam4_call_s")
    total = rec.get("method_wall_s")
    return {"load_s": self._tb_acc.get("load_s"), "ast_materialize_s": ast, "ast_rpc_s": d("ast_rpc_s"), "graph_decode_s": d("decode_s"),
            "model_infer_s": inf, "compile_and_time_s": ct, "beam4_call_s": b4,
            "other_s": (max(0.0, total - ast - inf - ct - b4) if total is not None else None), "total_search_s": total}

  # ---- ensemble helpers (v2.1 H2) -------------------------------------------------------------------------------------
  def _ens_encode(self, m, sc, graphs, gpu):
    from models.dataset import graph_to_tensors, collate_graphs
    gb = collate_graphs([graph_to_tensors(g) for g in graphs], gpu[None, :].expand(len(graphs), -1), sc)
    with self.torch.no_grad(): return m.encoder(gb)

  def _ens_critic(self, m, z, z0):
    with self.torch.no_grad():
      y, v = m.critic(z, z0.expand_as(z))
    return y.numpy().astype(float), self.torch.sigmoid(v).numpy().astype(float)

  def _ens_combine(self, Y, P, Z):
    """members -> (mean y, mean p, concatenated latent features [n, sum d], member Y [M, n])."""
    import numpy as np
    Y, P = np.stack(Y), np.stack(P)
    return Y.mean(0), P.mean(0), self.torch.cat([z.float() for z in Z], dim=-1), Y

  def _ens_graphs(self, graphs, gpu, z_primary=None):
    """Encoder view of every member on decoded candidate graphs (reuses the primary encoding when the primary IS member m)."""
    t = time.perf_counter(); Y, P, Z = [], [], []
    for (m, sc), z0 in zip(self.ensemble, self._ens_z0):
      z = z_primary if (z_primary is not None and m is self.model) else self._ens_encode(m, sc, graphs, gpu)
      y, p = self._ens_critic(m, z, z0); Y.append(y); P.append(p); Z.append(z)
    self._ens_s += time.perf_counter() - t
    return self._ens_combine(Y, P, Z)

  def _ens_latent_step(self, parents: list, actions: list):
    """latent view: parents = per-member stacked parent latents [K, d]; returns combine(...) + next latents per member."""
    t = time.perf_counter(); Y, P, Z = [], [], []
    for (m, sc), z0, zp in zip(self.ensemble, self._ens_z0, parents):
      from models.dataset import collate_actions
      with self.torch.no_grad(): zn = m.predictor(zp, m.action_enc(collate_actions(actions)))
      y, p = self._ens_critic(m, zn, z0); Y.append(y); P.append(p); Z.append(zn)
    self._ens_s += time.perf_counter() - t
    return (*self._ens_combine(Y, P, Z), Z)

  def _ens_root(self, base_graph, heur_graph, heur_acts, gpu):
    """Per kernel: member z0 = E_m(G_0) and the ensemble-mean heuristic anchor (y_hat, feat) for the counterfactual calibration."""
    t = time.perf_counter(); self._ens_z0, Y, Z = [], [], []
    for m, sc in self.ensemble:
      z = self._ens_encode(m, sc, [base_graph, heur_graph], gpu); z0 = z[:1]; self._ens_z0.append(z0)
      if self.mode == "latent_rollout" and heur_acts:
        from models.dataset import collate_actions
        with self.torch.no_grad(): zh = m.predictor.rollout(z0, [m.action_enc(collate_actions([a])) for a in heur_acts])[-1]
      else: zh = z[1:2]
      y, _ = self._ens_critic(m, zh, z0); Y.append(float(y[0])); Z.append(zh[0].float())
    self._ens_s += time.perf_counter() - t
    import numpy as np
    return float(np.mean(Y)), self.torch.cat(Z).numpy()

  def _h_scale(self, H) -> float:
    if self.selective_norm != "matched_h" or not H: return 1.0
    r = float(H) / float(self.selective_h_ref)
    return {"none": 1.0, "linear": r, "sqrt": math.sqrt(r)}[self.selective_h_scaling]

  def _signal_info(self, div_info: dict, cand: dict | None) -> dict:
    """Routing signal of the top-1 candidate: divergence (raw / div/H / div/f(H/H_ref)) or ensemble std."""
    if self.selective_signal == "ensemble_var":
      v = cand.get("ens_std") if cand else None
      return {"signal_value": v, "div_raw": div_info.get("top1_div"), "div_norm": None, "tau_effective": self.selective_tau}
    if self.selective_signal in V22_SIGNALS:
      v = (cand or {}).get("_v22_signal")
      return {"signal_value": v, "div_raw": div_info.get("top1_div"), "div_norm": None, "tau_effective": self.selective_tau}
    d, H = div_info.get("top1_div"), div_info.get("top1_H")
    if d is None: return {"signal_value": None, "div_raw": None, "div_norm": None, "tau_effective": self.selective_tau}
    if self.selective_norm == "per_step": dn = d / max(int(H or 1), 1); f = 1.0
    else: f = self._h_scale(H); dn = d / f
    tau_eff = None if self.selective_tau is None else (self.selective_tau * f if self.selective_norm == "matched_h" else self.selective_tau)
    return {"signal_value": dn, "div_raw": d, "div_norm": dn, "tau_effective": tau_eff}

  def _escalation_reason(self) -> str:
    if self.selective_signal == "ensemble_var": return "ens_std > tau"
    if self.selective_signal in V22_SIGNALS: return f"{self.selective_signal} > tau"
    return {"none": "div > tau", "per_step": "div/H > tau", "matched_h": "div/f(H/H_ref) > tau"}[self.selective_norm]

  # ---- model helpers --------------------------------------------------------------------------------------------------
  def _encode(self, graphs: list[dict], gpu):
    from models.dataset import graph_to_tensors, collate_graphs
    gb = collate_graphs([graph_to_tensors(g) for g in graphs], gpu[None, :].expand(len(graphs), -1), self.scaler)
    with self.torch.no_grad(): return self.model.encoder(gb)
  def _act(self, acts: list[dict]):
    from models.dataset import collate_actions
    return self.model.action_enc(collate_actions(acts))
  def _critic(self, z, z0):
    with self.torch.no_grad():
      y, v = self.model.critic(z, z0.expand_as(z))
    return y.numpy().astype(float), self.torch.sigmoid(v).numpy().astype(float)
  def _score(self, y, p, cal, feats):
    import numpy as np
    s = cal.calibrate(y, feats) if (cal is not None and self.calibrate) else np.asarray(y, float)
    return np.where(p >= self.valid_threshold, s, s - 10.0)

  # ---- candidate generation -------------------------------------------------------------------------------------------
  @staticmethod
  def _redundant_step(pre: list, op) -> bool:
    """Reject trivial no-op extensions: repeating SWAP(a,b) immediately undoes it; repeating PADTO/TC is idempotent/illegal."""
    if not pre: return False
    name = op[0] if isinstance(op, (list, tuple)) and op else ""
    if name == "SWAP" and op == pre[-1]: return True
    if name in ("PADTO", "TC") and op in pre: return True
    return False

  def _candidates_encoder(self, kh, z0, gpu, cal, base_graph_hash: str | None = None):
    import hashlib, numpy as np
    cands, frontier, seen_rep = [], [[]], set()
    acts_of = {json.dumps([]): []}                    # replay -> action dicts a_1..a_H (for the top-1 latent divergence)
    seen_gh = {base_graph_hash} if base_graph_hash else set()
    for depth in range(1, self.horizon + 1):
      kids = []
      for pre in frontier:
        for c in self.backend.expand(kh, pre, with_graphs=True):
          if self._redundant_step(pre, c["replay"][-1]): continue
          key = json.dumps(c["replay"])
          if key in seen_rep: continue
          seen_rep.add(key)
          if c.get("graph"):
            gh = hashlib.blake2b(base64.b64decode(c["graph"]), digest_size=16).hexdigest()
            if gh in seen_gh: continue
            seen_gh.add(gh)
          kids.append(c)
      if not kids: break
      gs = [_decode(c["graph"]) for c in kids]
      z = self._encode(gs, gpu)
      y, p = self._critic(z, z0)
      for c in kids: acts_of[json.dumps(c["replay"])] = acts_of.get(json.dumps(c["replay"][:-1]), []) + [c["action"]]
      if self.ensemble:      # v2.1: ensemble mean drives ranking / pruning / calibration features; primary z_enc kept for div
        y, p, zf, Ym = self._ens_graphs(gs, gpu, z_primary=z)
        for i, (c, zi) in enumerate(zip(kids, z)):
          cands.append({"replay": c["replay"], "z": zf[i], "y": float(y[i]), "p": float(p[i]), "depth": depth, "checked": True,
                        "actions": acts_of[json.dumps(c["replay"])], "z_enc": zi, "y_members": Ym[:, i].tolist(),
                        "ens_std": float(Ym[:, i].std())})
        z = zf
      else:
        for c, zi, yi, pi in zip(kids, z, y, p):
          cands.append({"replay": c["replay"], "z": zi, "y": float(yi), "p": float(pi), "depth": depth, "checked": True,
                        "actions": acts_of[json.dumps(c["replay"])], "z_enc": zi})
      s = self._score(y, p, cal, z.numpy())
      frontier = [kids[i]["replay"] for i in np.argsort(-s)[: self.beam_width]]
    return cands

  def _candidates_hybrid(self, kh, z0, gpu, cal, base_graph_hash: str | None = None):
    """JEPA dual-consistency scoring (Ablation 2, JepaWorldModel only). Same legal-child expansion as encoder_score (real
    Scheduler children with graphs, canonical-graph + replay dedup, redundant no-op filter, beam W over H levels), and every child
    is scored by BOTH views of the single checkpoint: z_enc = E(G_{t+1}) and z_lat = P_phi(z_lat_parent, a) (z_lat_parent = z0 at
    depth 1, then the parent's predicted latent). y = 0.5 (y_enc + y_lat), p = 0.5 (p_enc + p_lat), z = 0.5 (z_enc + z_lat)."""
    import hashlib, numpy as np
    cands, frontier, seen_rep = [], [([], z0[0])], set()
    seen_gh = {base_graph_hash} if base_graph_hash else set()
    acts_of = {json.dumps([]): []}
    for depth in range(1, self.horizon + 1):
      kids, parent_zs = [], []
      for pre, zp in frontier:
        for c in self.backend.expand(kh, pre, with_graphs=True):
          if self._redundant_step(pre, c["replay"][-1]): continue
          key = json.dumps(c["replay"])
          if key in seen_rep: continue
          seen_rep.add(key)
          if c.get("graph"):
            gh = hashlib.blake2b(base64.b64decode(c["graph"]), digest_size=16).hexdigest()
            if gh in seen_gh: continue
            seen_gh.add(gh)
          if not c.get("graph"): continue          # the encoder view needs G_{t+1}
          kids.append(c); parent_zs.append(zp)
      if not kids: break
      z_enc = self._encode([_decode(c["graph"]) for c in kids], gpu)
      with self.torch.no_grad():
        z_lat = self.model.predictor(self.torch.stack(parent_zs), self._act([c["action"] for c in kids]))
      ye, pe = self._critic(z_enc, z0); yl, pl = self._critic(z_lat, z0)
      y, p = 0.5 * (ye + yl), 0.5 * (pe + pl); z = 0.5 * (z_enc + z_lat)
      for i, c in enumerate(kids):
        acts_of[json.dumps(c["replay"])] = acts_of.get(json.dumps(c["replay"][:-1]), []) + [c["action"]]
        cands.append({"replay": c["replay"], "z": z[i], "y": float(y[i]), "p": float(p[i]), "depth": depth, "checked": True,
                      "y_enc": float(ye[i]), "y_lat": float(yl[i]), "actions": acts_of[json.dumps(c["replay"])],
                      "z_enc": z_enc[i], "z_lat": z_lat[i]})
      s = self._score(y, p, cal, z.numpy())
      keep = [int(i) for i in np.argsort(-s)[: self.beam_width]]
      frontier = [(kids[i]["replay"], z_lat[i]) for i in keep]
    return cands

  def _candidates_latent(self, kh, z0, cal):
    """Pure latent rollout over real legal child actions: encode G_0 ONCE, query tinygrad's CPU Scheduler for exact
    legal Opt children (with_graphs=False: zero graph serialization / zero GraphEncoder calls after step 0), and advance
    latents with P_phi(z_parent, action_emb). Handles newly created axes after TC/PADTO/SPLIT cleanly."""
    import numpy as np
    shift = cal.latent_delta() if (cal is not None and self.calibrate and self.latent_shift) else None
    cands, seen = [], set()
    frontier = [([], z0[0])]
    acts_of = {json.dumps([]): []}
    ens_parent = {json.dumps([]): [z[0] for z in self._ens_z0]} if self.ensemble else None
    for depth in range(1, self.horizon + 1):
      if not frontier: break
      kids, parent_zs = [], []
      for pre, zp in frontier:
        for c in self.backend.expand(kh, pre, with_graphs=False):
          if self._redundant_step(pre, c["replay"][-1]): continue
          key = json.dumps(c["replay"])
          if key in seen: continue
          seen.add(key); kids.append(c); parent_zs.append(zp)
      if not kids: break
      zp_t = self.torch.stack(parent_zs)                                        # [K, D]
      a_emb = self._act([c["action"] for c in kids])                            # [K, d_a]
      with self.torch.no_grad():
        zn = self.model.predictor(zp_t, a_emb)                                  # batched latent transition
      zsc = zn + self.torch.as_tensor(shift, dtype=zn.dtype) if shift is not None else zn
      y, p = self._critic(zsc, z0)
      if self.ensemble:      # v2.1: every member rolls out its own latent chain; ranking / calibration on the ensemble mean
        parents = [self.torch.stack([ens_parent[json.dumps(c["replay"][:-1])][m] for c in kids]) for m in range(len(self.ensemble))]
        y, p, zsc, Ym, Zm = self._ens_latent_step(parents, [c["action"] for c in kids])
        for i, c in enumerate(kids): ens_parent[json.dumps(c["replay"])] = [Zm[m][i] for m in range(len(self.ensemble))]
      for i, (c, zi, yi, pi) in enumerate(zip(kids, zn, y, p)):
        acts_of[json.dumps(c["replay"])] = acts_of.get(json.dumps(c["replay"][:-1]), []) + [c["action"]]
        cd = {"replay": c["replay"], "z": zi, "y": float(yi), "p": float(pi), "depth": depth, "checked": True,
              "actions": acts_of[json.dumps(c["replay"])], "z_lat": zi}
        if self.ensemble: cd.update(z=zsc[i], y_members=Ym[:, i].tolist(), ens_std=float(Ym[:, i].std()))
        cands.append(cd)
      s = self._score(y, p, cal, zsc.numpy())
      keep = [int(i) for i in np.argsort(-s)[: self.beam_width]]
      frontier = [(kids[i]["replay"], zn[i]) for i in keep]
      if len(cands) > self.max_latent_nodes: break
    return cands

  # ---- epistemic uncertainty of the top-1 schedule (Selective-JEPA_BEAM) ------------------------------------------------
  def _target_graph(self, kh, replay):
    """Observed G_H = the real Scheduler state after `replay` (CPU only: helper `validate` with graphs; fallback: re-expand the
    parent prefix and pick the matching child). Returns the decoded graph dict or None."""
    try:
      r = self.backend.validate(kh, [replay], with_graphs=True)[0]
      if r.get("ok") and r.get("graph"): return _decode(r["graph"])
    except Exception: pass
    for c in self.backend.expand(kh, list(replay[:-1]), with_graphs=True):
      if json.dumps(c["replay"]) == json.dumps(replay) and c.get("graph"): return _decode(c["graph"])
    return None

  def top1_divergence(self, kh, cand: dict, z0, gpu) -> dict:
    """div(k, s*) = ||P_phi^H(z_0, a_{1..H}) - E_theta(G_H)||_2 and reldiv = div / max(||E_theta(G_H)||_2, 1e-6) along the
    candidate s* (exactly eval/eval_abstention_curve.encode_and_rollout_store and models/ssl_pretrain.latent_uncertainty).
    z_hat reuses the candidate's rollout latent (latent_rollout / hybrid: P_phi chained from z_0 over the same actions) or is rolled
    out explicitly (encoder_score: H tiny predictor calls); E_theta(G_H) reuses the expansion encoding (encoder_score / hybrid) or
    costs ONE extra encoder call on the top-1 G_H (latent_rollout). None for models without predictor (B2)."""
    out = {"top1_div": None, "top1_reldiv": None, "top1_H": None, "top1_replay": cand.get("replay"), "top1_div_s": None}
    if not self.has_world_model or not cand.get("actions"): return out
    t = time.perf_counter(); torch = self.torch
    with torch.no_grad():
      zh = cand.get("z_lat")
      if zh is None:
        zh = self.model.predictor.rollout(z0, [self._act([a]) for a in cand["actions"]])[-1][0]
      zt = cand.get("z_enc")
      if zt is None:
        g = self._target_graph(kh, cand["replay"])
        if g is None: return {**out, "top1_div_s": time.perf_counter() - t}
        zt = self._encode([g], gpu)[0]
      zh, zt = zh.float(), zt.float()
      div = float((zh - zt).norm(dim=-1)); rel = div / float(zt.norm(dim=-1).clamp_min(1e-6))
    return {**out, "top1_div": div, "top1_reldiv": rel, "top1_H": len(cand["actions"]), "top1_div_s": time.perf_counter() - t}

  @staticmethod
  def _plausible(seq):  # same opt twice in one schedule is never useful
    return len({json.dumps(o) for o in seq}) == len(seq)

  # ---- per-kernel search -------------------------------------------------------------------------------------------------
  def search_kernel(self, kh: str, beam4: bool = True) -> dict:
    """v2.2-2: per-kernel timing breakdown around the unchanged search (_search_kernel_impl); additive record keys only."""
    if not self.timing_breakdown or not hasattr(self.model, "named_modules"): return self._search_kernel_impl(kh, beam4)  # torch models only
    be, self._tb_acc, self._tb_marks = self.backend, {}, {}
    self.backend = _TimedBackend(be, self._tb_acc)
    clock = _InferClock([self.model] + [m for m, _ in (self.ensemble or [])], self._tb_acc)
    try:
      rec = self._search_kernel_impl(kh, beam4)
      rec.update(self._tb_fields(rec))
      return rec
    finally:
      self.backend = be; clock.remove(); self._tb_acc = None

  def _search_kernel_impl(self, kh: str, beam4: bool = True) -> dict:
    import numpy as np
    from models.dataset import gpu_spec_features
    from models.counterfactual import CounterfactualCalibrator, topk_indices
    info = self.backend.load(kh)
    t0 = time.perf_counter()
    self._tb_mark("start")
    gpu = gpu_spec_features(info["gpu_spec"])
    z = self._encode([_decode(info["base_graph"]), _decode(info["heur_graph"])], gpu)
    z0, zh_obs = z[:1], z[1:2]
    cal = CounterfactualCalibrator(mode=self.cal_mode) if self.calibrate else None
    self._ens_s = 0.0
    if self.ensemble:     # v2.1: member root latents + ensemble-mean heuristic anchor (inside the timed lookahead)
      heur_acts = [{k: v for k, v in a.items() if k != "replay"} for a in info.get("heur_opts", [])]
      ya, fa = self._ens_root(_decode(info["base_graph"]), _decode(info["heur_graph"]), heur_acts, gpu)
      if cal is not None: cal.add_anchor(0.0, ya, feat=fa)
    elif cal is not None:   # anchor 1: heuristic schedule, y_obs = log(heur/heur) = 0
      heur_acts = [{k: v for k, v in a.items() if k != "replay"} for a in info.get("heur_opts", [])]
      if self.mode == "latent_rollout" and heur_acts:
        with self.torch.no_grad(): zhat = self.model.predictor.rollout(z0, [self._act([a]) for a in heur_acts])[-1]
        yh, _ = self._critic(zhat, z0); cal.add_anchor(0.0, float(yh[0]), feat=zhat[0].numpy(), dz=(zh_obs - zhat)[0].numpy())
      elif self.mode == "hybrid" and heur_acts:   # same 0.5/0.5 combination as the candidates: observed E(G_heur) + rollout
        with self.torch.no_grad(): zhat = self.model.predictor.rollout(z0, [self._act([a]) for a in heur_acts])[-1]
        yo, _ = self._critic(zh_obs, z0); yr, _ = self._critic(zhat, z0)
        cal.add_anchor(0.0, float(0.5 * (yo[0] + yr[0])), feat=(0.5 * (zh_obs + zhat))[0].numpy())
      else:
        yh, _ = self._critic(zh_obs, z0); cal.add_anchor(0.0, float(yh[0]), feat=zh_obs[0].numpy())
    import hashlib
    base_gh = hashlib.blake2b(base64.b64decode(info["base_graph"]), digest_size=16).hexdigest() if info.get("base_graph") else None
    if self.mode == "encoder_score": cands = self._candidates_encoder(kh, z0, gpu, cal, base_graph_hash=base_gh)
    elif self.mode == "hybrid": cands = self._candidates_hybrid(kh, z0, gpu, cal, base_graph_hash=base_gh)
    else: cands = self._candidates_latent(kh, z0, cal)
    heur_us = info["heuristic_us"]
    timed, n_compiled = [], 0
    def scores():
      if not cands: return np.zeros(0)
      return self._score(np.array([c["y"] for c in cands]), np.array([c["p"] for c in cands]), cal,
                         np.stack([c["z"].numpy() for c in cands]))
    def take(n, exclude):
      """next n candidates by calibrated score whose schedules apply cleanly (deeper latent sequences checked on CPU)."""
      order = topk_indices(scores(), len(cands), exclude=exclude); out = []
      unchecked = [i for i in order[: 4 * n + 8] if not cands[i]["checked"]]
      if unchecked:
        for i, r in zip(unchecked, self.backend.validate(kh, [cands[i]["replay"] for i in unchecked])):
          cands[i]["checked"] = True; cands[i]["bad"] = not r["ok"]
      for i in order:
        if len(out) >= n: break
        if cands[i]["checked"] and not cands[i].get("bad"): out.append(i)
      return out
    def run(idx):
      nonlocal n_compiled
      res = self.backend.time(kh, [cands[i]["replay"] for i in idx]); n_compiled += len(idx)
      for i, r in zip(idx, res): timed.append((i, r))
      return res
    # s* = the candidate ranked #1 by the model BEFORE any GPU timing (identical to the first pick of both timing paths below)
    top1 = take(1, []) if cands else []
    sel_mode = self.selective_mode
    div_info = {"top1_div": None, "top1_reldiv": None, "top1_H": None, "top1_replay": None, "top1_div_s": None}
    route_div = sel_mode != "none" and self.selective_signal == "divergence"
    if route_div and top1:                   # the routing decision depends on div -> its cost is inside the method wall-time
      div_info = self.top1_divergence(kh, cands[top1[0]], z0, gpu)
    v22 = self.selective_signal in V22_SIGNALS and bool(top1)
    if v22 and sel_mode != "none":           # v2.2 routing signal: computed inside the lookahead (its cost is part of method_wall)
      v22_out = self._v22_signal(kh, cands[top1[0]], z0, gpu, info); cands[top1[0]]["_v22_signal"] = v22_out["signal_value"]
    sig = self._signal_info(div_info, cands[top1[0]] if top1 else None) if self._v21 else None
    if sig is None:
      escalate = bool(sel_mode != "none" and div_info["top1_div"] is not None and div_info["top1_div"] > self.selective_tau)
    else:
      escalate = bool(sel_mode != "none" and sig["signal_value"] is not None and sig["signal_value"] > self.selective_tau)
    lookahead_s = time.perf_counter() - t0   # encode + expansion + scoring (+ div): everything spent before any compile/time
    n_take = self.selective_expand_k if (escalate and sel_mode == "expand_k") else self.top_k
    ens_info = self._ens_kernel_info(cands, top1) if self._v21 else None
    if escalate and sel_mode == "escalate_beam4":
      rec = self._escalated_record(kh, info, t0, lookahead_s, div_info, len(cands), sig=sig, ens_info=ens_info)
      if v22: rec["top1_signal_s"] = v22_out["top1_signal_s"]
      if self._v21 and not route_div and top1 and self.has_world_model and rec.get("top1_div") is None:   # post-hoc diagnostic
        d = self.top1_divergence(kh, cands[top1[0]], z0, gpu); rec.update(d); rec["div_raw"] = d["top1_div"]
      return rec
    chosen: list[int] = []
    if cands:
      if cal is not None and self.sequential and n_take >= 2:
        # Sequential counterfactual calibration: observe each timed candidate (valid speedup OR failure penalty) to steer
        # subsequent picks away from failing regions and toward high-performing latent neighborhoods (same K compiles).
        for _ in range(n_take):
          nxt = take(1, chosen)
          if not nxt: break
          chosen += nxt
          for i, r in zip(nxt, run(nxt)):
            if r["valid"] and heur_us and r.get("us"):
              cal.add_anchor(math.log(heur_us / r["us"]), cands[i]["y"], feat=cands[i]["z"].numpy())
            else:
              cal.add_anchor(-3.0, cands[i]["y"], feat=cands[i]["z"].numpy())
      else:
        chosen = take(n_take, []); run(chosen)
    method_wall = time.perf_counter() - t0
    self._tb_mark("end")
    if v22 and sel_mode == "none":           # diagnostic only -> after method_wall
      v22_out = self._v22_signal(kh, cands[top1[0]], z0, gpu, info); cands[top1[0]]["_v22_signal"] = v22_out["signal_value"]
      sig = self._signal_info(div_info, cands[top1[0]])
    if top1 and not route_div and div_info["top1_div"] is None:   # diagnostic only (no decision depends on it) -> after method_wall
      div_info = self.top1_divergence(kh, cands[top1[0]], z0, gpu)
      if sig is not None and sig.get("div_raw") is None: sig = {**sig, "div_raw": div_info["top1_div"]}
    ok = [(i, r) for i, r in timed if r["valid"]]
    best_i, best_r = min(ok, key=lambda x: x[1]["us"]) if ok else (None, None)
    method_us = heur_us if best_r is None or (heur_us and best_r["us"] >= heur_us) else best_r["us"]
    b4, b4_cached = self._beam4(kh, heur_us) if beam4 else (None, False)
    b4_raw_ok = bool(b4 and b4.get("valid") and b4.get("us"))
    # Symmetric with method_us: if BEAM=4's selected schedule fails numerical verification, it falls back to heuristic_us (1.0x).
    b4_us = b4["us"] if b4_raw_ok else (heur_us if b4 is not None else None)
    frac = None   # excess-speedup capture (s_m - 1) / (s_b - 1), defined only where BEAM=4 beats the heuristic
    if b4_us and heur_us and method_us and heur_us / b4_us > 1: frac = (heur_us / method_us - 1) / (heur_us / b4_us - 1)
    errs = [r["num_err"] for _, r in ok if r.get("num_err") is not None]
    if method_us == heur_us and info.get("heuristic_num_err") is not None: errs.append(info["heuristic_num_err"])
    sel_valid = bool(info.get("heuristic_ok", True)) if best_r is None or method_us == heur_us else bool(best_r["valid"])
    fb = best_r is None or method_us == heur_us
    # explicit numerical tolerances (AGENTS.md) of the SELECTED schedule (the heuristic's when we fall back), as enforced by
    # tg_worker.KernelBench.check_and_time; None = bit-exact comparison (or not reported by the backend)
    tol = ({"num_tol_atol": info.get("heuristic_tol_atol"), "num_tol_rtol": info.get("heuristic_tol_rtol"),
            "tc_used": info.get("heuristic_tc_used"), "out_dtypes": info.get("out_dtypes")} if fb else
           {"num_tol_atol": best_r.get("tol_atol"), "num_tol_rtol": best_r.get("tol_rtol"), "tc_used": best_r.get("tc_used"),
            "out_dtypes": best_r.get("out_dtypes", info.get("out_dtypes"))})
    timed_log = [{"replay": r.get("replay", cands[i]["replay"]), "valid": bool(r.get("valid")), "us": r.get("us"), "num_err": r.get("num_err"),
                  "reason": r.get("reason", ""), "tc_used": r.get("tc_used"), "tol_atol": r.get("tol_atol"), "tol_rtol": r.get("tol_rtol"),
                  "out_dtypes": r.get("out_dtypes")} for i, r in timed]
    return {"kernel_hash": kh, "model_family": self.k2f.get(kh) or info.get("model_family", ""), "heuristic_us": heur_us,
            "beam4_best_us": b4_us, "beam4_valid": b4_raw_ok if b4 is not None else None,
            "beam4_reason": b4.get("reason", "") if b4 is not None else None,
            "beam4_wall_s": b4["wall_s"] if b4 else None, "method_best_us": method_us,
            "method_wall_s": method_wall, "speedup_vs_heuristic": (heur_us / method_us) if heur_us and method_us else None,
            "beam4_speedup_fraction": frac,
            "wall_time_fraction": (method_wall / b4["wall_s"]) if b4 and b4.get("wall_s") else None,
            "num_compiled": n_compiled, "num_err_max": max(errs, default=None), "valid": sel_valid,
            "selected_replay": cands[best_i]["replay"] if best_i is not None and method_us != heur_us else [],
            "fallback_heuristic": method_us == heur_us, "num_candidates_scored": len(cands), "beam4_cached": b4_cached,
            **tol, "timed": timed_log,
            "beam4_parallel": b4.get("parallel") if b4 else None,
            "beam4_heuristic_us_ratio": (heur_us / b4["heuristic_us"]) if b4 and heur_us and b4.get("heuristic_us") else None,
            **self._selective_fields(div_info, escalate, lookahead_s, n_take, sig=sig, ens_info=ens_info),
            **({"top1_signal_s": v22_out["top1_signal_s"]} if v22 else {})}

  def _ens_kernel_info(self, cands: list, top1: list) -> dict:
    """v2.1 per-kernel ensemble diagnostics: top-1 member predictions / std / var and the kernel-mean std over all candidates."""
    if not self.ensemble:
      return {"ensemble_m": None, "ens_top1_std": None, "ens_top1_var": None, "ens_top1_members": None, "ens_kernel_mean_std": None,
              "ens_score_s": None}
    c = cands[top1[0]] if top1 else None
    stds = [x["ens_std"] for x in cands if x.get("ens_std") is not None]
    return {"ensemble_m": len(self.ensemble), "ens_top1_std": c.get("ens_std") if c else None,
            "ens_top1_var": (c["ens_std"] ** 2) if c and c.get("ens_std") is not None else None,
            "ens_top1_members": c.get("y_members") if c else None,
            "ens_kernel_mean_std": (sum(stds) / len(stds)) if stds else None, "ens_score_s": self._ens_s}

  def _selective_fields(self, div_info: dict, escalate: bool, lookahead_s: float, k_used: int, sig: dict | None = None,
                        ens_info: dict | None = None) -> dict:
    out = {**div_info, "selective_mode": self.selective_mode, "tau_val": self.selective_tau, "lookahead_s": lookahead_s,
           "escalated": bool(escalate), "escalation_reason": (self._escalation_reason() if self._v21 else "div > tau") if escalate else None,
           "pre_escalation_top1_div": div_info.get("top1_div") if escalate else None,
           "selective_k_used": k_used if self.selective_mode != "escalate_beam4" or not escalate else 0}
    if self._v21:          # v2.1 fields only when a v2.1 option is active (default record schema unchanged)
      sig = sig or {"signal_value": None, "div_raw": div_info.get("top1_div"), "div_norm": None, "tau_effective": self.selective_tau}
      if self.selective_signal_requested not in (None, self.selective_signal): out["selective_signal_requested"] = self.selective_signal_requested
      out.update({"selective_signal": self.selective_signal, "selective_norm": self.selective_norm,
                  "selective_h_ref": self.selective_h_ref, "selective_h_scaling": self.selective_h_scaling, **sig,
                  **(ens_info or self._ens_kernel_info([], []))})
    return out

  def _escalated_record(self, kh: str, info: dict, t0: float, lookahead_s: float, div_info: dict, n_cands: int,
                        sig: dict | None = None, ens_info: dict | None = None) -> dict:
    """escalate_beam4: top1_div > tau -> the kernel is handed to BEAM=4 (no JEPA candidate is compiled/timed). Honest wall-time:
    method_wall_s = lookahead_s (all JEPA encode/expand/score/div work already spent) + beam4_wall_s (the full BEAM=4 search cost,
    cached or live) -- never less than either part. The BEAM=4 schedule is used only if it passed the numerical check and beats
    the heuristic; otherwise the kernel falls back to the heuristic schedule (1.0x), symmetric with the non-escalated path."""
    heur_us = info["heuristic_us"]
    b4, b4_cached = self._beam4(kh, heur_us)
    b4_raw_ok = bool(b4 and b4.get("valid") and b4.get("us"))
    b4_wall = float(b4.get("wall_s") or 0.0)
    elapsed = time.perf_counter() - t0
    method_wall = lookahead_s + b4_wall if b4_cached else max(elapsed, lookahead_s + b4_wall)
    self._tb_mark("end")
    use_b4 = b4_raw_ok and heur_us and b4["us"] < heur_us
    b4_us = b4["us"] if b4_raw_ok else heur_us
    method_us = b4["us"] if use_b4 else heur_us
    frac = None
    if b4_us and heur_us and method_us and heur_us / b4_us > 1: frac = (heur_us / method_us - 1) / (heur_us / b4_us - 1)
    if use_b4:
      errs = [b4["num_err"]] if b4.get("num_err") is not None else []
      tol = {"num_tol_atol": b4.get("tol_atol"), "num_tol_rtol": b4.get("tol_rtol"), "tc_used": b4.get("tc_used"),
             "out_dtypes": b4.get("out_dtypes") or info.get("out_dtypes")}
      sel_valid = True
    else:
      errs = [info["heuristic_num_err"]] if info.get("heuristic_num_err") is not None else []
      tol = {"num_tol_atol": info.get("heuristic_tol_atol"), "num_tol_rtol": info.get("heuristic_tol_rtol"),
             "tc_used": info.get("heuristic_tc_used"), "out_dtypes": info.get("out_dtypes")}
      sel_valid = bool(info.get("heuristic_ok", True))
    return {"kernel_hash": kh, "model_family": self.k2f.get(kh) or info.get("model_family", ""), "heuristic_us": heur_us,
            "beam4_best_us": b4_us, "beam4_valid": b4_raw_ok, "beam4_reason": b4.get("reason", ""), "beam4_wall_s": b4.get("wall_s"),
            "method_best_us": method_us, "method_wall_s": method_wall,
            "speedup_vs_heuristic": (heur_us / method_us) if heur_us and method_us else None, "beam4_speedup_fraction": frac,
            "wall_time_fraction": (method_wall / b4["wall_s"]) if b4.get("wall_s") else None,
            "num_compiled": 0, "num_err_max": max(errs, default=None), "valid": sel_valid,
            "selected_replay": list(b4.get("replay") or []) if use_b4 else [], "fallback_heuristic": not use_b4,
            "num_candidates_scored": n_cands, "beam4_cached": b4_cached, **tol, "timed": [],
            "beam4_parallel": b4.get("parallel"),
            "beam4_heuristic_us_ratio": (heur_us / b4["heuristic_us"]) if heur_us and b4.get("heuristic_us") else None,
            "selected_source": "beam4" if use_b4 else "heuristic", "beam4_replay": b4.get("replay"),
            **self._selective_fields(div_info, True, lookahead_s, 0, sig=sig, ens_info=ens_info)}

  # ---- BEAM=4 reference (optionally cached across runs) -----------------------------------------------------------------
  def _beam4(self, kh: str, heur_us) -> tuple[dict, bool]:
    """BEAM=4 result for kh. heuristic_us is ALWAYS measured live (backend.load) by the caller; a cached entry only replaces the
    expensive beam_search + its timing. The heuristic time seen when the entry was measured is stored alongside
    (`heuristic_us`) so drift between sessions is visible in the record (`beam4_heuristic_us_ratio`, ~1.0 when consistent)."""
    if self.beam4_cache_path is not None and kh in self.beam4_cache: return dict(self.beam4_cache[kh]), True
    b4 = self.backend.beam4(kh)
    if self.beam4_cache_path is not None:
      self.beam4_cache[kh] = {**{k: b4.get(k) for k in ("wall_s", "us", "valid", "num_err", "reason", "replay", "parallel")}, "heuristic_us": heur_us}
      self._flush_beam4_cache()
    return b4, False

  def _flush_beam4_cache(self):
    p = self.beam4_cache_path; p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f".{p.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(_clean(self.beam4_cache), indent=1, allow_nan=False)); os.replace(tmp, p)   # atomic: never half-written

MODES = ("latent_rollout", "encoder_score", "hybrid")
SELECTIVE_MODES = ("none", "escalate_beam4", "expand_k")
V22_SIGNALS = ("hetero_nll", "mahalanobis", "valid_entropy", "mc_dropout")
SIGNAL_ALIASES = {"jepa_div": "divergence", "b2_ensemble_std": "ensemble_var"}
SELECTIVE_SIGNALS = ("divergence", "ensemble_var", "jepa_div", "b2_ensemble_std") + V22_SIGNALS
SIGNAL_DEFINITIONS = {"divergence": "div (none) | div/H (per_step) | div/f(H/H_ref) (matched_h) of s*",
                      "ensemble_var": "std_m(y_m(s*)), ddof=0, over ensemble members",
                      "hetero_nll": "B2_AB2_HeteroNLL sigma(s*) = exp(0.5 * log_var)",
                      "mahalanobis": "sqrt((z - mu)^T Sigma^-1 (z - mu)) of s*'s latent; (mu, Sigma) Ledoit-Wolf on TRAIN rows only",
                      "valid_entropy": "H(p_valid(s*)) = -p ln p - (1-p) ln(1-p)",
                      "mc_dropout": "std_t y_t(s*) over T stochastic passes (only nn.Dropout active, seed mc_seed + t)"}
SELECTIVE_NORMS = ("none", "per_step", "matched_h")
H_SCALINGS = ("none", "linear", "sqrt")

def default_role(model) -> str:
  """benchmark_card.role_of roles: C = Graph-JEPA world model, B2 = supervised graph transformer baseline."""
  return "B2" if type(model).__name__ in ("SupervisedGraphBaseline", "SupervisedHeteroNLLBaseline") else "C"   # v2.2: hetero = B2 family

def default_method(model, mode: str, top_k: int, calibrate: bool) -> str:
  """e.g. jepa_latent_rollout_k4_cal, jepa_encoder_score_k4_cal, jepa_hybrid_k4_cal, supervised_encoder_score_k4_nocal."""
  if mode not in MODES: raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
  prefix = "supervised" if default_role(model) == "B2" else "jepa"     # role_of() keys on these substrings
  return f"{prefix}_{mode}_k{top_k}_{'cal' if calibrate else 'nocal'}"

def _clean(x):
  if isinstance(x, dict): return {k: _clean(v) for k, v in x.items()}
  if isinstance(x, list): return [_clean(v) for v in x]
  if isinstance(x, float) and not math.isfinite(x): return None
  return x

def run_search(searcher: JepaBeamSearcher, kernels: list[str], method: str, out_path: Path | None = None, beam4: bool = True,
               extra_meta: dict | None = None) -> dict:
  res = {"method": method, "role": searcher.role, "mode": searcher.mode, "top_k": searcher.top_k, "calibrated": bool(searcher.calibrate),
         "horizon": searcher.horizon, "beam_width": searcher.beam_width, "kernels": []}
  if extra_meta: res.update(extra_meta)
  res["selective"] = {"mode": searcher.selective_mode, "tau_val": searcher.selective_tau,
                      "expand_k": searcher.selective_expand_k if searcher.selective_mode == "expand_k" else None,
                      "div_definition": "||P_phi^H(E(G_0), a_1..H) - E(G_H)||_2 along the pre-timing top-1 candidate s*"}
  if searcher._v21:
    res["selective"].update(signal=searcher.selective_signal, norm=searcher.selective_norm, h_ref=searcher.selective_h_ref,
                            h_scaling=searcher.selective_h_scaling, ensemble_m=len(searcher.ensemble) if searcher.ensemble else None,
                            ensemble_labels=searcher.ensemble_labels,
                            signal_definition=SIGNAL_DEFINITIONS[searcher.selective_signal])
    if searcher.selective_signal_requested not in (None, searcher.selective_signal):
      res["selective"]["signal_requested"] = searcher.selective_signal_requested
    if searcher.selective_signal in V22_SIGNALS:
      res["selective"].update(mc_samples=searcher.mc_samples if searcher.selective_signal == "mc_dropout" else None,
                              mc_seed=searcher.mc_seed if searcher.selective_signal == "mc_dropout" else None,
                              mahalanobis_stats_checkpoint_sha256=(searcher.mahalanobis_stats or {}).get("checkpoint_sha256")
                              if searcher.selective_signal == "mahalanobis" else None)
  if searcher.timing_breakdown:
    res["timing_breakdown_fields"] = ["load_s", "ast_materialize_s", "model_infer_s", "compile_and_time_s", "beam4_call_s", "other_s",
                                      "total_search_s"]
  res["selective_calibration"] = searcher.selective_calibration
  for kh in kernels:
    try: res["kernels"].append(searcher.search_kernel(kh, beam4=beam4))
    except Exception as e: res.setdefault("errors", []).append({"kernel_hash": kh, "error": f"{type(e).__name__}: {e}"})
  ks = res["kernels"]
  res["selective"].update(n_kernels=len(ks), n_escalated=sum(1 for k in ks if k.get("escalated")),
                          n_top1_div=sum(1 for k in ks if k.get("top1_div") is not None))
  res = _clean(res)
  if out_path is not None:
    out_path.parent.mkdir(parents=True, exist_ok=True); out_path.write_text(json.dumps(res, indent=1, allow_nan=False))
  return res

def _strip_state_prefixes(sd: dict) -> dict:
  """torch.compile ('_orig_mod.') / DDP ('module.') wrappers -> plain module keys."""
  out = {}
  for k, v in sd.items():
    for pre in ("_orig_mod.", "module."):
      while k.startswith(pre): k = k[len(pre):]
    out[k] = v
  return out

def load_checkpoint(path: Path):
  """CPU load of every checkpoint layout produced so far (strict state_dict match, model.eval()):
    * Phase 2 models/train.py:  {"model", "cfg": {"model": {"kind": "jepa"|"supervised", "params"}}, "scaler", "epoch"}
      (best_jepa_ab2.pt, best_supervised_ab2.pt) and Track C ssl_pretrain --mode labeled (JEPA_SSL_finetune / _probe / _scratch):
      same layout, kind "jepa". GraphJEPA-V2-MultiStep (models/multistep_jepa.save_checkpoint): same + aliases
      {"model_state", "config", "kind", "arch"} (aliases alone are accepted too).
    * Track C SSL backbone (ssl_pretrain --mode pretrain): {"model", "jepa_cfg", "scaler"} (cfg synthesized like
      models/ssl_pretrain.load_ckpt_model).
    * Unknown kind strings (e.g. future GraphJEPA-V2 variants) whose state_dict has predictor/action_enc weights are loaded as
      JepaWorldModel from cfg.model.params; '_orig_mod.' / 'module.' key prefixes are stripped.
  Returns (model, FeatureScaler, cfg)."""
  import torch
  from models.train import build_model
  from models.dataset import FeatureScaler
  from models.jepa_world_model import JepaWorldModel, JepaConfig
  ck = torch.load(path, map_location="cpu", weights_only=False)
  if "model" not in ck and "model_state" in ck: ck["model"] = ck["model_state"]      # GraphJEPA-V2-MultiStep alias keys
  if "cfg" not in ck and isinstance(ck.get("config"), dict) and "model" in ck["config"]: ck["cfg"] = ck["config"]
  sd = _strip_state_prefixes(ck["model"])
  if "cfg" in ck:
    cfg = ck["cfg"]
    try: m = build_model(cfg)
    except ValueError:
      if not any(k.startswith(("predictor.", "action_enc.")) for k in sd): raise
      m = JepaWorldModel(JepaConfig.from_dict(cfg["model"].get("params", {})))
  elif "jepa_cfg" in ck:
    m = JepaWorldModel(JepaConfig.from_dict(ck["jepa_cfg"]))
    cfg = {"model": {"kind": "jepa", "name": "ssl_backbone", "params": dict(ck["jepa_cfg"])}, "train": {}}
  else: raise ValueError(f"{path}: unrecognized checkpoint layout (keys {sorted(ck)})")
  m.load_state_dict(sd); m.eval()
  return m, FeatureScaler.from_state(ck["scaler"]), cfg

def checkpoint_meta(path: Path, model=None, cfg: dict | None = None) -> dict:
  import hashlib
  h = hashlib.sha256()
  with open(path, "rb") as f:
    for ch in iter(lambda: f.read(1 << 20), b""): h.update(ch)
  m = (cfg or {}).get("model", {})
  return {"checkpoint": str(path), "checkpoint_sha256": h.hexdigest(), "checkpoint_kind": m.get("kind"), "checkpoint_name": m.get("name"),
          "checkpoint_arch": m.get("arch"),
          "model_class": type(model).__name__ if model is not None else None,
          "has_predictor": bool(model is not None and hasattr(model, "predictor"))}

# ====================================================================================================== selective calibration
DEFAULT_5060TI_GPU_ID = "GPU-09046acc-1f65-978a-ea60-bcc39589ef07"
_VAL_LANCE_BACKUP = JEPA_LAB / "runs" / "phase3" / "traces_backup_5060ti" / "traces.lance.bak-20261212T204623-8440"

def default_val_lance() -> Path:
  return _VAL_LANCE_BACKUP if _VAL_LANCE_BACKUP.exists() else JEPA_LAB / "data" / "traces.lance"

def load_val_rows_only(lance_uri, splits_path, gpu_id: str | None = DEFAULT_5060TI_GPU_ID, backend_mode: str | None = "cuda_nvrtc",
                       limit: int | None = None) -> tuple[list[dict], dict]:
  """Read ONLY rows of splits.json 'val' kernels (kernel_hash IN val pushed down into the Lance scan, so test_ood / train rows are
  never materialized), filtered to one GPU + backend. Fails closed on virgin datasets, forbidden families, multi-GPU rows, or any
  returned row outside the val set."""
  if "virgin" in str(lance_uri).lower(): raise RuntimeError(f"VIRGIN GUARD: refusing to read virgin dataset {lance_uri}")
  import lance
  from models.dataset import load_splits
  sp = load_splits(splits_path); sets = sp["_sets"]
  val = sorted(sets["val"])
  if not val: raise RuntimeError("splits.json has an empty val split")
  ds = lance.dataset(str(lance_uri)); names = ds.schema.names
  cols = [c for c in ("transition_id", "kernel_hash", "model_family", "step", "gpu_id", "gpu_spec", "uop_graph_t", "uop_graph_t1",
                      "opt_action", "applied_opts_json", "valid", "log_speedup", "heuristic_us", "exec_us_median", "backend_mode") if c in names]
  clauses = ["kernel_hash IN (" + ", ".join("'" + h.replace("'", "''") + "'" for h in val) + ")"]
  if backend_mode and "backend_mode" in names: clauses.append(f"backend_mode = '{backend_mode}'")
  if gpu_id and "gpu_id" in names: clauses.append(f"gpu_id = '{gpu_id}'")
  rows = ds.to_table(columns=cols, filter=" AND ".join(clauses), limit=limit).to_pylist()
  vset = sets["val"]; other = set().union(*(v for k, v in sets.items() if k != "val"))
  bad = [r["kernel_hash"] for r in rows if r["kernel_hash"] not in vset or r["kernel_hash"] in other]
  if bad: raise RuntimeError(f"SPLIT LEAK: {len(bad)} non-val rows returned by the val-only scan")
  gids = sorted({r.get("gpu_id") for r in rows if r.get("gpu_id") is not None})
  if len(gids) > 1: raise RuntimeError(f"Multi-GPU val rows {gids}; pass a gpu_id")
  fams = {r.get("model_family") for r in rows} & {"vit", "mamba_ssm"}
  if fams: raise RuntimeError(f"VIRGIN GUARD: forbidden families {sorted(fams)} in val rows")
  return rows, {"val_lance": str(lance_uri), "splits_path": str(splits_path), "splits_sha256_integrity": sp.get("sha256_integrity"),
                "gpu_id_filter": gpu_id, "gpu_ids_seen": gids, "backend_mode": backend_mode, "n_val_rows": len(rows),
                "n_val_kernels": len({r["kernel_hash"] for r in rows}), "n_val_kernels_in_splits": len(vset),
                "test_ood_rows_read": sum(1 for r in rows if r["kernel_hash"] in sets.get("test_ood", set())),
                "train_rows_read": sum(1 for r in rows if r["kernel_hash"] in sets.get("train", set()))}

SCORE_MODE_OF = {"latent_rollout": "latent", "encoder_score": "encoder", "hybrid": "hybrid"}

def calibrate_selective_tau(model, scaler, q: float, val_lance=None, splits_path=None, search_mode: str = "latent_rollout",
                            max_h: int | None = 2, gpu_id: str | None = DEFAULT_5060TI_GPU_ID, backend_mode: str | None = "cuda_nvrtc",
                            limit: int | None = None, batch_size: int = 256, signal: str = "divergence", norm: str = "none",
                            ensemble: list | None = None, mahalanobis_stats: dict | None = None, mc_samples: int = 10,
                            mc_seed: int = 0) -> tuple[float, dict]:
  """tau_val = np.quantile(top1_div over VAL kernels, q) with the exact eval/eval_abstention_curve.py pipeline
  (encode_and_rollout_store -> score_store_with_critic -> select_top1_per_kernel; same L2 div; root-anchored chains up to H=4), the
  top-1 picked with the critic view matching the live --mode (hybrid: 0.5 * (latent + encoder)), restricted to candidates with
  H <= max_h (the live search horizon) unless max_h is None. Reads ONLY val rows (load_val_rows_only).
  v2.1 (defaults = V2-A exactly): signal="ensemble_var" -> tau = quantile_q of the ensemble top-1 std (ensemble = [(model, scaler)],
  eval/eval_ensemble_uncertainty member definitions, view encoder_root for encoder_score / latent for latent_rollout);
  norm="per_step" -> quantile of div / H of the VAL top-1; norm="matched_h" -> top-1 picked among VAL candidates of the deepest
  available horizon H_ref = max VAL H (<= max_h) only, quantile of raw div at H_ref (meta["h_ref"])."""
  import numpy as np
  if not (0.0 < float(q) <= 1.0): raise ValueError(f"selective q must be in (0, 1], got {q}")
  if signal not in SELECTIVE_SIGNALS or norm not in SELECTIVE_NORMS: raise ValueError(f"bad signal/norm {signal!r}/{norm!r}")
  signal = SIGNAL_ALIASES.get(signal, signal)
  if signal in V22_SIGNALS:
    if norm != "none": raise ValueError("selective_norm applies to the divergence signal only")
    return _calibrate_v22(model, scaler, q, val_lance, splits_path, search_mode, max_h, gpu_id, backend_mode, limit, batch_size, signal,
                          mahalanobis_stats, mc_samples, mc_seed)
  if signal == "ensemble_var" and (not ensemble or len(ensemble) < 2): raise ValueError("ensemble_var calibration needs >= 2 members")
  if norm != "none" and signal != "divergence": raise ValueError("selective_norm applies to the divergence signal only")
  if signal == "ensemble_var" or norm != "none":
    return _calibrate_v21(model, scaler, q, val_lance, splits_path, search_mode, max_h, gpu_id, backend_mode, limit, batch_size,
                          signal, norm, ensemble)
  t = time.time()
  val_lance = Path(val_lance) if val_lance else default_val_lance()
  splits_path = Path(splits_path) if splits_path else JEPA_LAB / "data" / "splits.json"
  rows, meta = load_val_rows_only(val_lance, splits_path, gpu_id=gpu_id, backend_mode=backend_mode, limit=limit)
  from models.dataset import TraceStore, load_splits
  import eval.eval_abstention_curve as AC
  store = TraceStore(rows, "val", load_splits(splits_path).get("kernel_to_family", {}))
  lat = AC.encode_and_rollout_store(model, store, scaler, bs=batch_size, max_h=4)
  recs = AC.score_store_with_critic(model, store, lat)
  sm = SCORE_MODE_OF[search_mode]
  if sm == "hybrid":
    for r in recs:
      r["pred_y_hybrid"] = 0.5 * (r["pred_y_latent"] + r["pred_y_encoder"]); r["pred_p_hybrid"] = 0.5 * (r["pred_p_latent"] + r["pred_p_encoder"])
  if max_h is not None: recs = [r for r in recs if int(r["H"]) <= int(max_h)]
  sel = AC.select_top1_per_kernel(AC.group_by_kernel(recs), score_mode=sm)
  divs = np.array([r["div"] for r in sel if r["div"] is not None], np.float64)
  if not len(divs): raise RuntimeError("no VAL kernel with a finite top-1 divergence; cannot calibrate tau")
  tau = float(np.quantile(divs, float(q)))
  return tau, {**meta, "source": "val_quantile", "q": float(q), "tau_val": tau, "score_mode": sm, "max_h": max_h,
               "n_val_kernels_with_div": int(len(divs)), "val_abstain_rate": float((divs > tau).mean()),
               "val_top1_div_quantiles": {str(x): float(np.quantile(divs, x)) for x in (0.1, 0.25, 0.5, 0.75, 0.8, 0.85, 0.9, 0.95)},
               "val_top1_div_mean": float(divs.mean()), "val_kernel_hashes_sha256": __import__("hashlib").sha256(
                   "\n".join(sorted(r["kernel_hash"] for r in sel)).encode()).hexdigest(),
               "n_val_rows_used": len(recs), "wall_s": round(time.time() - t, 2)}

def _calibrate_v21(model, scaler, q, val_lance, splits_path, search_mode, max_h, gpu_id, backend_mode, limit, batch_size, signal, norm,
                   ensemble) -> tuple[float, dict]:
  import hashlib, numpy as np
  t = time.time()
  val_lance = Path(val_lance) if val_lance else default_val_lance()
  splits_path = Path(splits_path) if splits_path else JEPA_LAB / "data" / "splits.json"
  rows, meta = load_val_rows_only(val_lance, splits_path, gpu_id=gpu_id, backend_mode=backend_mode, limit=limit)
  from models.dataset import TraceStore, load_splits
  import eval.eval_abstention_curve as AC
  store = TraceStore(rows, "val", load_splits(splits_path).get("kernel_to_family", {}))
  sm = SCORE_MODE_OF[search_mode]
  h_ref = None
  if signal == "ensemble_var":
    import eval.eval_ensemble_uncertainty as EU
    view = "latent" if search_mode == "latent_rollout" else "encoder_root"
    Y, P = [], []
    for m, sc in ensemble:
      o = EU.member_row_predictions(m, store, sc, view=view, bs=batch_size); Y.append(o["y"]); P.append(o["p"])
    st = EU.ensemble_stats(np.stack(Y), np.stack(P))
    recs = [r for r in EU.base_records(store) if max_h is None or r["H"] <= int(max_h)]
    sel = EU.select_with(recs, st["mean_y"], st["mean_p"], "ens")
    vals = np.array([st["std_y"][r["_i"]] for r in sel], np.float64)
    hs = [r["selected_H"] for r in sel]; meta_extra = {"ensemble_m": len(ensemble), "ensemble_view": view,
                                                      "std_definition": "population std (ddof=0) at the ensemble-mean top-1"}
  else:
    lat = AC.encode_and_rollout_store(model, store, scaler, bs=batch_size, max_h=4)
    recs = AC.score_store_with_critic(model, store, lat)
    if sm == "hybrid":
      for r in recs:
        r["pred_y_hybrid"] = 0.5 * (r["pred_y_latent"] + r["pred_y_encoder"]); r["pred_p_hybrid"] = 0.5 * (r["pred_p_latent"] + r["pred_p_encoder"])
    if max_h is not None: recs = [r for r in recs if int(r["H"]) <= int(max_h)]
    if norm == "matched_h":
      h_ref = max((int(r["H"]) for r in recs if r["div"] is not None), default=None)
      if h_ref is None: raise RuntimeError("no VAL candidate with a finite divergence; cannot calibrate matched_h tau")
      recs = [r for r in recs if int(r["H"]) == h_ref]
    sel = [r for r in AC.select_top1_per_kernel(AC.group_by_kernel(recs), score_mode=sm) if r["div"] is not None]
    hs = [int(r["selected_H"]) for r in sel]
    vals = np.array([r["div"] / (max(h, 1) if norm == "per_step" else 1.0) for r, h in zip(sel, hs)], np.float64)
    meta_extra = {"div_raw_val_median": float(np.median([r["div"] for r in sel])) if sel else None}
  vals = vals[np.isfinite(vals)]
  if not len(vals): raise RuntimeError("no VAL kernel with a finite top-1 signal; cannot calibrate tau")
  tau = float(np.quantile(vals, float(q)))
  per_h = {str(h): int(sum(1 for x in hs if x == h)) for h in sorted(set(hs))}
  return tau, {**meta, "source": "val_quantile", "q": float(q), "tau_val": tau, "score_mode": sm, "max_h": max_h, "signal": signal,
               "norm_mode": norm, "h_ref": h_ref, "n_val_kernels_with_div": int(len(vals)), "n_val_kernels_per_selected_H": per_h,
               "val_abstain_rate": float((vals > tau).mean()),
               "val_top1_signal_quantiles": {str(x): float(np.quantile(vals, x)) for x in (0.1, 0.25, 0.5, 0.75, 0.8, 0.85, 0.9, 0.95)},
               "val_top1_signal_mean": float(vals.mean()),
               "val_kernel_hashes_sha256": hashlib.sha256("\n".join(sorted(r["kernel_hash"] for r in sel)).encode()).hexdigest(),
               "n_val_rows_used": len(recs), "wall_s": round(time.time() - t, 2), **meta_extra}

class _PinnedMC:
  """MC-Dropout over helpers that call model.eval() internally (eval_abstention_curve): only nn.Dropout in train mode and
  model.eval temporarily pinned to a no-op; fully restored (model.eval()) on exit."""
  def __init__(self, model): self.model = model
  def __enter__(self):
    from eval.eval_cheap_uncertainty import mc_dropout_mode
    self.cm = mc_dropout_mode(self.model); drops = self.cm.__enter__()
    object.__setattr__(self.model, "eval", lambda *a, **k: self.model)
    return drops
  def __exit__(self, *exc):
    try: object.__delattr__(self.model, "eval")
    finally: self.cm.__exit__(*exc)

def _calibrate_v22(model, scaler, q, val_lance, splits_path, search_mode, max_h, gpu_id, backend_mode, limit, batch_size, signal,
                   maha, mc_samples, mc_seed) -> tuple[float, dict]:
  """VAL-only tau for the v2.2 cheap signals at the SAME top-1 picks the live search ranks first: encoder_score -> AB2 root view
  Critic(E(G_{t+1}), E(G_0)) (eval_cheap_uncertainty.b2_outputs, = EU.b2_row_predictions); latent_rollout -> eval_abstention_curve
  latent view. Signal at the pick: valid_entropy H(p) | hetero_nll sigma | mahalanobis of E(G_{t+1}) / z_hat | mc_dropout std_t y_t."""
  import hashlib, numpy as np, torch
  import eval.eval_cheap_uncertainty as CU
  import eval.eval_ensemble_uncertainty as EU
  import eval.eval_abstention_curve as AC
  from models.baselines import binary_entropy
  from models.dataset import TraceStore, load_splits
  if search_mode not in ("encoder_score", "latent_rollout"): raise ValueError(f"{signal} calibration supports encoder_score / latent_rollout")
  if signal == "hetero_nll" and search_mode != "encoder_score": raise ValueError("hetero_nll needs encoder_score")
  if signal == "mahalanobis" and not maha: raise ValueError("mahalanobis calibration needs mahalanobis_stats")
  t = time.time()
  val_lance = Path(val_lance) if val_lance else default_val_lance()
  splits_path = Path(splits_path) if splits_path else JEPA_LAB / "data" / "splits.json"
  rows, meta = load_val_rows_only(val_lance, splits_path, gpu_id=gpu_id, backend_mode=backend_mode, limit=limit)
  store = TraceStore(rows, "val", load_splits(splits_path).get("kernel_to_family", {}))
  extra = {}
  with torch.no_grad():
    if search_mode == "encoder_score":
      o = CU.b2_outputs(model, store, scaler, bs=batch_size)
      recs = [r for r in EU.base_records(store) if max_h is None or r["H"] <= int(max_h)]
      sel = EU.select_with(recs, o["y"], o["p"], "enc"); idx = [r["_i"] for r in sel]
      if signal == "valid_entropy": vals = binary_entropy(o["p"][idx])
      elif signal == "hetero_nll":
        if o["sigma"] is None: raise ValueError("hetero_nll calibration needs a B2_AB2_HeteroNLL checkpoint")
        vals = o["sigma"][idx]
      elif signal == "mahalanobis": vals = CU.mahalanobis_distance(o["z1"][idx].numpy(), maha)
      else:
        mc = CU.mc_dropout_outputs(model, store, scaler, T=mc_samples, seed=mc_seed, bs=batch_size); vals = mc["std_y"][idx]
    else:
      lat = AC.encode_and_rollout_store(model, store, scaler, bs=batch_size, max_h=4)
      recs = AC.score_store_with_critic(model, store, lat)
      tid = {r["transition_id"]: i for i, r in enumerate(recs)}
      recs = [r for r in recs if max_h is None or int(r["H"]) <= int(max_h)]
      sel = AC.select_top1_per_kernel(AC.group_by_kernel(recs), score_mode="latent"); idx = [tid[r["selected_transition_id"]] for r in sel]
      if signal == "valid_entropy": vals = binary_entropy(np.array([r["pred_p"] for r in sel]))
      elif signal == "mahalanobis": vals = CU.mahalanobis_distance(lat["zh"][idx].numpy(), maha)
      else:
        Y = []
        with _PinnedMC(model):
          for i in range(int(mc_samples)):
            torch.manual_seed(int(mc_seed) + i)
            l2 = AC.encode_and_rollout_store(model, store, scaler, bs=batch_size, max_h=4)
            Y.append([r["pred_y_latent"] for r in AC.score_store_with_critic(model, store, l2)])
        vals = np.asarray(Y, np.float64).std(0)[idx]
  vals = np.asarray(vals, np.float64); vals = vals[np.isfinite(vals)]
  if not len(vals): raise RuntimeError(f"no VAL kernel with a finite top-1 {signal}; cannot calibrate tau")
  tau = float(np.quantile(vals, float(q)))
  if signal == "mahalanobis": extra = {"mahalanobis_stats_checkpoint_sha256": maha.get("checkpoint_sha256"), "mahalanobis_fit_split": maha.get("fit_split")}
  if signal == "mc_dropout": extra = {"mc_samples": int(mc_samples), "mc_seed": int(mc_seed)}
  hs = [int(r["selected_H"]) for r in sel]
  return tau, {**meta, "source": "val_quantile", "q": float(q), "tau_val": tau, "score_mode": SCORE_MODE_OF[search_mode], "max_h": max_h,
               "signal": signal, "signal_definition": SIGNAL_DEFINITIONS[signal], "norm_mode": "none", "h_ref": None,
               "n_val_kernels_with_signal": int(len(vals)), "n_val_kernels_per_selected_H": {str(h): hs.count(h) for h in sorted(set(hs))},
               "val_abstain_rate": float((vals > tau).mean()),
               "val_top1_signal_quantiles": {str(x): float(np.quantile(vals, x)) for x in (0.1, 0.25, 0.5, 0.75, 0.8, 0.85, 0.9, 0.95)},
               "val_top1_signal_mean": float(vals.mean()),
               "val_kernel_hashes_sha256": hashlib.sha256("\n".join(sorted(r["kernel_hash"] for r in sel)).encode()).hexdigest(),
               "n_val_rows_used": len(recs), "wall_s": round(time.time() - t, 2), **extra}

def resolve_selective(args, model, scaler, ensemble: list | None = None) -> tuple[float | None, dict | None]:
  """CLI -> (tau, calibration metadata). Explicit --selective-tau wins; else VAL-quantile calibration with --selective-q-val."""
  signal, norm = getattr(args, "selective_signal", "divergence"), getattr(args, "selective_norm", "none")
  if args.selective_tau is not None:
    meta = {"source": "explicit", "tau_val": float(args.selective_tau)}
    if signal != "divergence" or norm != "none":
      meta.update(signal=signal, norm_mode=norm, h_ref=getattr(args, "selective_h_ref", None))
    return float(args.selective_tau), meta
  if args.selective_q_val is None:
    if args.selective_mode != "none": raise SystemExit("--selective-mode != none needs --selective-tau or --selective-q-val")
    return None, None
  max_h = None if args.selective_val_max_h is not None and args.selective_val_max_h <= 0 else (args.selective_val_max_h or args.horizon)
  return calibrate_selective_tau(model, scaler, args.selective_q_val, val_lance=args.val_lance,
                                 splits_path=args.splits or JEPA_LAB / "data" / "splits.json", search_mode=args.mode, max_h=max_h,
                                 gpu_id=args.selective_val_gpu_id or None, limit=args.selective_val_limit,
                                 signal=signal, norm=norm, ensemble=ensemble, mahalanobis_stats=getattr(args, "_mahalanobis_stats", None),
                                 mc_samples=getattr(args, "mc_samples", 10), mc_seed=getattr(args, "mc_seed", 0))

def controller_main(args) -> int:
  # torch must never see the GPU in this process: remember the original value for the helper, then hide devices
  if "_JEPA_SEARCH_ORIG_CVD" not in os.environ and "CUDA_VISIBLE_DEVICES" in os.environ:
    os.environ["_JEPA_SEARCH_ORIG_CVD"] = os.environ["CUDA_VISIBLE_DEVICES"]
  os.environ["CUDA_VISIBLE_DEVICES"] = ""
  if args.helper_cuda_visible_devices is not None: os.environ["_JEPA_SEARCH_ORIG_CVD"] = args.helper_cuda_visible_devices
  sys.path.insert(0, str(JEPA_LAB))
  import torch
  torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "2")))
  ens_paths = list(getattr(args, "ensemble_checkpoints", None) or [])
  ens_loaded = [(Path(p), *load_checkpoint(Path(p))) for p in ens_paths]
  if args.checkpoint is None or (ens_loaded and Path(args.checkpoint).resolve() == ens_loaded[0][0].resolve()):
    args.checkpoint = ens_loaded[0][0]; model, scaler, cfg = ens_loaded[0][1:]   # primary IS member 0 (shared encodings)
  else:
    model, scaler, cfg = load_checkpoint(args.checkpoint)
  ensemble = [(m, sc) for _, m, sc, _ in ens_loaded] or None
  args._mahalanobis_stats = None
  if getattr(args, "mahalanobis_stats", None):          # v2.2: train-only stats must belong to THIS checkpoint's encoder
    from eval.eval_cheap_uncertainty import load_mahalanobis_stats
    st = load_mahalanobis_stats(args.mahalanobis_stats); ck_sha = checkpoint_meta(args.checkpoint)["checkpoint_sha256"]
    if st.get("checkpoint_sha256") and st["checkpoint_sha256"] != ck_sha:
      raise SystemExit(f"--mahalanobis-stats was fit for checkpoint {st['checkpoint_sha256'][:12]}, not {ck_sha[:12]}")
    st["stats_path"] = str(args.mahalanobis_stats); args._mahalanobis_stats = st
  if SIGNAL_ALIASES.get(args.selective_signal, args.selective_signal) == "mahalanobis" and args._mahalanobis_stats is None:
    raise SystemExit("--selective-signal mahalanobis needs --mahalanobis-stats")
  tau, sel_cal = resolve_selective(args, model, scaler, ensemble=ensemble)
  if args.selective_norm == "matched_h" and args.selective_h_ref is None and sel_cal: args.selective_h_ref = sel_cal.get("h_ref")
  meta = {**checkpoint_meta(args.checkpoint, model, cfg), "selective_q_val": args.selective_q_val}
  if ens_loaded:
    meta["ensemble_checkpoints"] = [checkpoint_meta(p, m, c) for p, m, _, c in ens_loaded]
  if args.selective_calibrate_only:
    out = Path(args.out_dir) / (args.out_file or "selective_calibration.json"); out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(_clean({**meta, "selective_calibration": sel_cal}), indent=1, allow_nan=False))
    print(json.dumps({"tau_val": tau, "out": str(out)})); return 0
  if args.kernels is None: raise SystemExit("--kernels is required")
  ks = json.loads(Path(args.kernels).read_text())
  ks = list(ks) if not isinstance(ks, dict) else list(ks.get("kernels", ks))
  ks = [k["kernel_hash"] if isinstance(k, dict) else k for k in ks]
  backend = SubprocessBackend(args.corpus, offline=False, use_nix=not args.no_nix,
                              extra_args=["--repeats", str(args.repeats), "--warmup", str(args.warmup)] + ([] if args.padto else ["--no-padto"])
                              + ([] if args.beam4_parallel is None else ["--beam4-parallel", str(args.beam4_parallel)]))
  try:
    s = JepaBeamSearcher(model, scaler, backend, args.mode, args.top_k, args.horizon, args.beam_width, args.calibrate,
                         args.cal_mode, args.sequential_anchor, args.latent_shift,
                         kernel_to_family=json.loads(args.splits.read_text()).get("kernel_to_family") if args.splits else None,
                         beam4_cache=args.beam4_cache, role=args.role, selective_mode=args.selective_mode, selective_tau=tau,
                         selective_expand_k=args.selective_expand_k, selective_calibration=sel_cal,
                         ensemble_models=ensemble, ensemble_labels=[p.stem for p, *_ in ens_loaded] or None,
                         selective_signal=args.selective_signal, selective_norm=args.selective_norm,
                         selective_h_ref=args.selective_h_ref, selective_h_scaling=args.selective_h_scaling,
                         mahalanobis_stats=args._mahalanobis_stats, mc_samples=args.mc_samples, mc_seed=args.mc_seed,
                         timing_breakdown=args.timing_breakdown)
    s.max_latent_nodes = int(args.max_latent_nodes)
    method = args.method or default_method(model, args.mode, args.top_k, args.calibrate)
    if ensemble and not args.method: method += f"_ens{len(ensemble)}"
    if args.selective_mode != "none" and not args.method:
      method += f"_sel_{args.selective_mode}" + (f"{args.selective_expand_k}" if args.selective_mode == "expand_k" else "")
      if args.selective_signal != "divergence": method += f"_{args.selective_signal}"
      if args.selective_norm != "none": method += f"_{args.selective_norm}"
    res = run_search(s, ks, method, Path(args.out_dir) / (args.out_file or f"search_bench_{method}.json"), beam4=not args.skip_beam4,
                     extra_meta=meta)
  finally: backend.close()
  print(json.dumps({"method": res["method"], "kernels": len(res["kernels"]), "errors": len(res.get("errors", []))}))
  return 0

def main(argv=None) -> int:
  ap = argparse.ArgumentParser()
  ap.add_argument("--helper", action="store_true", help="internal: run the tinygrad-side RPC helper (tinygrad-target/.venv)")
  ap.add_argument("--offline", action="store_true", help="helper without GPU (expand/validate only)")
  ap.add_argument("--corpus", type=Path, default=JEPA_LAB / "data" / "phase1_corpus")
  ap.add_argument("--repeats", type=int, default=7); ap.add_argument("--warmup", type=int, default=2)
  ap.add_argument("--padto", action=argparse.BooleanOptionalAction, default=True)
  ap.add_argument("--checkpoint", type=Path); ap.add_argument("--kernels", type=Path, help="JSON list of kernel hashes")
  ap.add_argument("--mode", choices=list(MODES), default="latent_rollout",
                  help="hybrid (JepaWorldModel only): 0.5 * (Critic(E(G_{t+1}), z0) + Critic(P_phi(z_parent, a), z0))")
  ap.add_argument("--top-k", type=int, default=4); ap.add_argument("--horizon", type=int, default=2)
  ap.add_argument("--beam-width", type=int, default=4)
  ap.add_argument("--calibrate", action=argparse.BooleanOptionalAction, default=True)
  ap.add_argument("--cal-mode", choices=["median", "precision", "similarity"], default="similarity")
  ap.add_argument("--sequential-anchor", action=argparse.BooleanOptionalAction, default=True)
  ap.add_argument("--latent-shift", action=argparse.BooleanOptionalAction, default=False)
  ap.add_argument("--skip-beam4", action="store_true"); ap.add_argument("--no-nix", action="store_true")
  ap.add_argument("--helper-cuda-visible-devices", default=None)
  ap.add_argument("--splits", type=Path, default=None, help="splits.json: canonical model_family per kernel_hash")
  ap.add_argument("--method", default=None); ap.add_argument("--out-dir", default=str(JEPA_LAB / "runs" / "phase2" / "search"))
  ap.add_argument("--out-file", default=None, help="output filename inside --out-dir (default search_bench_<method>.json); lets a "
                  "calibrated and an uncalibrated run share --method (benchmark_card pairs them by method+mode) without clobbering")
  ap.add_argument("--beam4-cache", type=Path, default=None, help="JSON {kernel_hash: {wall_s, us, valid, num_err, reason, replay}}: "
                  "reuse BEAM=4 results, measure + atomically append missing kernels")
  ap.add_argument("--beam4-parallel", type=int, default=None, help="BEAM=4 compile-pool size (tinygrad PARALLEL ContextVar); "
                  "default: tinygrad's stock default (CPU count); 0 = serial")
  ap.add_argument("--role", choices=["C", "B1", "B2"], default=None, help="override role (default: C for JEPA, B2 for supervised)")
  # ---- Live Selective-JEPA_BEAM (opt-in; defaults reproduce v1 exactly) ----
  ap.add_argument("--selective-mode", choices=list(SELECTIVE_MODES), default="none",
                  help="route on top-1 latent divergence div(k, s*) > tau: escalate_beam4 = hand the kernel to BEAM=4 (wall = lookahead + "
                  "beam4_wall_s); expand_k = compile/time --selective-expand-k candidates instead of --top-k")
  ap.add_argument("--selective-tau", type=float, default=None, help="explicit divergence threshold tau (skips VAL calibration)")
  ap.add_argument("--selective-q-val", type=float, default=None,
                  help="auto-calibrate tau_val = quantile_q(top1_div) STRICTLY on splits.json val kernels of --val-lance (e.g. 0.80)")
  ap.add_argument("--val-lance", type=Path, default=None, help=f"calibration traces (default {_VAL_LANCE_BACKUP.name} if present, "
                  "else src/data/traces.lance), filtered to --selective-val-gpu-id")
  ap.add_argument("--selective-val-gpu-id", default=DEFAULT_5060TI_GPU_ID, help="gpu_id filter for VAL calibration ('' = none)")
  ap.add_argument("--selective-val-max-h", type=int, default=None, help="max chain horizon H of VAL top-1 candidates "
                  "(default: --horizon; <= 0 = all H <= 4 as in eval_abstention_curve.py)")
  ap.add_argument("--selective-val-limit", type=int, default=None, help=argparse.SUPPRESS)
  ap.add_argument("--selective-expand-k", type=int, default=8, help="K compiled/timed when expand_k triggers")
  ap.add_argument("--selective-calibrate-only", action="store_true",
                  help="only run the VAL calibration and write --out-dir/--out-file (default selective_calibration.json); no helper")
  # ---- v2.1 H2: deep-ensemble scoring + horizon-normalized / ensemble-variance selective routing (defaults = V2-A) ----
  ap.add_argument("--ensemble-checkpoints", nargs="+", type=Path, default=None,
                  help="M checkpoints (B2_AB2 seeds or JEPA) scoring every candidate; ranking + counterfactual calibration on the ensemble "
                  "mean, ens_top1_std logged; --checkpoint defaults to the first member (primary for expansion / div)")
  ap.add_argument("--selective-signal", choices=list(SELECTIVE_SIGNALS), default="divergence",
                  help="routing signal of the top-1: latent divergence (default; alias jepa_div), ensemble std (ensemble_var / "
                  "b2_ensemble_std; needs --ensemble-checkpoints), or the v2.2 cheap signals hetero_nll | mahalanobis | valid_entropy | "
                  "mc_dropout (tau_val calibrated on VAL with the same signal)")
  ap.add_argument("--selective-norm", choices=list(SELECTIVE_NORMS), default="none",
                  help="divergence normalisation: per_step = div/H (VAL + live); matched_h = tau from VAL picks at H_ref = max VAL H")
  ap.add_argument("--selective-h-ref", type=int, default=None, help="matched_h reference horizon (default: from VAL calibration)")
  ap.add_argument("--selective-h-scaling", choices=list(H_SCALINGS), default="none",
                  help="matched_h extrapolation of tau to the live top-1 horizon H: tau * {1, H/H_ref, sqrt(H/H_ref)}")
  # ---- v2.2-2: cheap uncertainty signals + deep-horizon timing breakdown (defaults = v2.1 behaviour) ----
  ap.add_argument("--mahalanobis-stats", type=Path, default=None,
                  help="train-only Mahalanobis stats JSON of --checkpoint (eval/eval_cheap_uncertainty.py --save-mahalanobis-stats)")
  ap.add_argument("--mc-samples", type=int, default=10, help="MC-Dropout stochastic passes for --selective-signal mc_dropout")
  ap.add_argument("--mc-seed", type=int, default=0, help="MC-Dropout base torch seed (pass t uses mc_seed + t)")
  ap.add_argument("--timing-breakdown", action=argparse.BooleanOptionalAction, default=True,
                  help="per-kernel ast_materialize_s / model_infer_s / compile_and_time_s / total_search_s record fields")
  ap.add_argument("--max-latent-nodes", type=int, default=4096, help="latent_rollout tree cap (raise for --beam-width 16 --horizon 8)")
  args = ap.parse_args(argv)
  if args.helper: return helper_main(args)
  if args.checkpoint is None and args.ensemble_checkpoints: pass
  elif args.checkpoint is None or (args.kernels is None and not args.selective_calibrate_only):
    ap.error("--checkpoint and --kernels are required")
  if args.kernels is None and not args.selective_calibrate_only: ap.error("--checkpoint and --kernels are required")
  return controller_main(args)

if __name__ == "__main__":
  sys.exit(main() or 0)
