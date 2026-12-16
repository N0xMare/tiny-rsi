#!/usr/bin/env python3
"""Phase-0 kernel corpus capture (Worker 2A). Python stdlib + tinygrad ONLY (run in tinygrad-target/.venv).

  nix develop . --command tinygrad-target/.venv/bin/python \
      src/envs/tinygrad_rsi/capture.py --out src/data/phase0_corpus --target-min 60 --target-max 100

Mechanism: tinygrad's CAPTURE_PROCESS_REPLAY=1 makes `do_to_program` (rewrite_group replay="process_replay") append
pickle((fn, (ast, renderer), kwargs, ctxvars, ret)) to `tinygrad.uop.ops.replay_capture` for every compiled kernel. We force
in-process compilation (PARALLEL=0) and disable the schedule/source caches (SCACHE=0) so every kernel is lowered here, read the
captured SINK ASTs straight from that list (cleared before exit so nothing is written to the diskcache), canonicalize, dedupe by
kernel_hash, and keep non-trivial CUDA compute kernels that pass Scheduler(ast, ren) + hand_coded_optimizations.
Workloads: random-weight (no downloads) resnet / gpt2 / qwen_block blocks in fp32 / fp16 / bf16 at several shapes.

Phase 1 (`--preset phase1`, Worker 3B): 6 model families from workloads.py (resnet/gpt2/qwen = train/val, llama/whisper/moe_synth =
held-out OOD). Inputs are Tensor.empty buffers and graphs go through Tensor.export + Tensor.compile only (ALLOW_DEVICE_USAGE=0,
DEV=CUDA::sm_120 pins the arch): ASTs are captured from do_to_program exactly as in phase0 but the CUDA device is never opened
(asserted). Filters: max-buffer numel >= --min-numel, summed buffer bytes <= --max-buf-bytes, global cross-family kernel_hash
dedup (train<->OOD collisions dropped from both sides), ~15% non-reduce kernels, quota-balanced per family.

  nix develop . --command tinygrad-target/.venv/bin/python src/envs/tinygrad_rsi/capture.py \
      --preset phase1 --out src/data/phase1_corpus --target-total 2200 --min-per-family 250 --min-numel 4096 \
      --max-buf-bytes 268435456
"""
from __future__ import annotations

import os
os.environ["CAPTURE_PROCESS_REPLAY"] = "1"   # must be set before tinygrad is imported
os.environ.setdefault("PARALLEL", "0")       # compile in-process so captures land in this process' replay_capture
os.environ["SCACHE"] = "0"                   # no linear/schedule cache hits -> every kernel goes through do_to_program

def _peek_preset(argv) -> str:
  for i, a in enumerate(argv):
    if a == "--preset" and i + 1 < len(argv): return argv[i + 1]
    if a.startswith("--preset="): return a.split("=", 1)[1]
  return "phase0"

def _peek_arch(argv) -> str:
  for i, a in enumerate(argv):
    if a == "--arch" and i + 1 < len(argv): return argv[i + 1]
    if a.startswith("--arch="): return a.split("=", 1)[1]
  return "sm_120"

PRESET = _peek_preset(__import__("sys").argv[1:]) if __name__ == "__main__" else "phase0"
if PRESET == "phase1":
  # compile-only capture: pin the CUDA arch in DEV so tinygrad never opens the CUDA device (no context, no GPU work).
  # DEV=CUDA::<arch> is still the NVRTC CUDA backend (device=CUDA, renderer=default CUDARenderer, arch pinned).
  if os.environ.get("DEV", "CUDA") in ("", "CUDA"): os.environ["DEV"] = f"CUDA::{_peek_arch(__import__('sys').argv[1:])}"
else:
  os.environ.setdefault("DEV", "CUDA")

import argparse, datetime, json, pickle, subprocess, sys, time
from pathlib import Path

HERE = Path(__file__).resolve()
JEPA_LAB = HERE.parents[2]
REPO = JEPA_LAB.parent
TARGET = REPO / "tinygrad-target"
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(JEPA_LAB))

from canonicalize import canonicalize_ast  # noqa: E402

FAMILIES = ("resnet", "gpt2", "qwen_block")


# ----------------------------------------------------------------------------------------------------------------------
# workloads (tinygrad imported lazily, after env setup)

def _workloads():
  from tinygrad import Tensor, dtypes, nn

  DT = {"fp32": dtypes.float32, "fp16": dtypes.float16, "bf16": dtypes.bfloat16}

  def w(*shape, dt, scale=0.05):
    return (Tensor.randn(*shape) * scale).cast(dt).contiguous().realize()

  # ---------------- resnet ----------------
  class Conv:
    def __init__(self, cin, cout, k, stride=1, pad=None, dt=dtypes.float32):
      self.w = w(cout, cin, k, k, dt=dt); self.stride = stride; self.pad = k // 2 if pad is None else pad
    def __call__(self, x): return x.conv2d(self.w, stride=self.stride, padding=self.pad)

  class BN:  # inference-mode batchnorm with random running stats
    def __init__(self, c, dt):
      self.g, self.b = (w(c, dt=dt) + 1).realize(), w(c, dt=dt)
      self.m, self.v = w(c, dt=dt), (w(c, dt=dt).abs() + 1).realize()
    def __call__(self, x):
      sh = (1, -1, 1, 1)
      return (x - self.m.reshape(sh)) * (self.g / (self.v + 1e-5).sqrt()).reshape(sh) + self.b.reshape(sh)

  class Basic:
    def __init__(self, cin, cout, stride, dt):
      self.c1, self.b1 = Conv(cin, cout, 3, stride, dt=dt), BN(cout, dt)
      self.c2, self.b2 = Conv(cout, cout, 3, 1, dt=dt), BN(cout, dt)
      self.sc = (Conv(cin, cout, 1, stride, 0, dt=dt), BN(cout, dt)) if stride != 1 or cin != cout else None
    def __call__(self, x):
      o = self.b2(self.c2(self.b1(self.c1(x)).relu()))
      return (o + (self.sc[1](self.sc[0](x)) if self.sc else x)).relu()

  class Bottleneck:
    def __init__(self, cin, mid, stride, dt):
      cout = mid * 4
      self.c1, self.b1 = Conv(cin, mid, 1, dt=dt), BN(mid, dt)
      self.c2, self.b2 = Conv(mid, mid, 3, stride, dt=dt), BN(mid, dt)
      self.c3, self.b3 = Conv(mid, cout, 1, dt=dt), BN(cout, dt)
      self.sc = (Conv(cin, cout, 1, stride, 0, dt=dt), BN(cout, dt)) if stride != 1 or cin != cout else None
    def __call__(self, x):
      o = self.b1(self.c1(x)).relu(); o = self.b2(self.c2(o)).relu(); o = self.b3(self.c3(o))
      return (o + (self.sc[1](self.sc[0](x)) if self.sc else x)).relu()

  def resnet(bs, hw, width, dt_name, bottleneck):
    dt = DT[dt_name]
    stem, bn = Conv(3, width, 7, 2, 3, dt=dt), BN(width, dt)
    if bottleneck: blocks = [Bottleneck(width, width, 1, dt), Bottleneck(width * 4, width * 2, 2, dt)]; cfin = width * 8
    else: blocks = [Basic(width, width, 1, dt), Basic(width, width * 2, 2, dt)]; cfin = width * 2
    fc, fcb = w(cfin, 10, dt=dt), w(10, dt=dt)
    x = w(bs, 3, hw, hw, dt=dt, scale=1.0)
    def run():
      h = bn(stem(x)).relu().max_pool2d(kernel_size=3, stride=2, padding=1)
      for b in blocks: h = b(h)
      return (h.mean((2, 3)) @ fc + fcb).log_softmax(-1)
    return run

  # ---------------- gpt2 ----------------
  def layernorm(x, g, b, eps=1e-5): return x.layernorm(eps=eps) * g + b

  def gpt2(bs, T, d, heads, vocab, dt_name):
    dt = DT[dt_name]; hd = d // heads
    wte, wpe = w(vocab, d, dt=dt), w(64, d, dt=dt)
    ln1g, ln1b, ln2g, ln2b, lnfg, lnfb = [(w(d, dt=dt) + (1 if i % 2 == 0 else 0)).realize() for i in range(6)]
    qkv_w, qkv_b, proj_w, proj_b = w(d, 3 * d, dt=dt), w(3 * d, dt=dt), w(d, d, dt=dt), w(d, dt=dt)
    fc_w, fc_b, fp_w, fp_b = w(d, 4 * d, dt=dt), w(4 * d, dt=dt), w(4 * d, d, dt=dt), w(d, dt=dt)
    tok = Tensor([[(i * 7 + j * 3) % vocab for j in range(T)] for i in range(bs)]).realize()
    def run():
      x = wte[tok] + wpe[:T]
      h = layernorm(x, ln1g, ln1b) @ qkv_w + qkv_b
      q, k, v = [t.reshape(bs, T, heads, hd).transpose(1, 2) for t in h.chunk(3, dim=-1)]
      att = (q @ k.transpose(-2, -1)) * (1.0 / hd ** 0.5)
      mask = Tensor.ones(T, T, dtype=dtypes.bool).tril()
      att = mask.where(att, float("-inf")).softmax(-1)
      y = (att @ v).transpose(1, 2).reshape(bs, T, d) @ proj_w + proj_b
      x = x + y
      x = x + ((layernorm(x, ln2g, ln2b) @ fc_w + fc_b).gelu() @ fp_w + fp_b)
      return layernorm(x, lnfg, lnfb) @ wte.T
    return run

  # ---------------- qwen block (RMSNorm + RoPE + GQA + SwiGLU) ----------------
  def rmsnorm(x, g, eps=1e-6):
    xf = x.float()
    return (xf * (xf.square().mean(-1, keepdim=True) + eps).rsqrt()).cast(x.dtype) * g

  def rope(x, cos, sin):  # x: (B, H, T, hd)
    x1, x2 = x.chunk(2, dim=-1)
    return x * cos + Tensor.cat(-x2, x1, dim=-1) * sin

  def qwen_block(bs, T, d, nh, nkv, inter, dt_name):
    dt = DT[dt_name]; hd = d // nh
    g1, g2 = (w(d, dt=dt) + 1).realize(), (w(d, dt=dt) + 1).realize()
    qw, qb, kw, kb, vw, vb = w(d, nh * hd, dt=dt), w(nh * hd, dt=dt), w(d, nkv * hd, dt=dt), w(nkv * hd, dt=dt), w(d, nkv * hd, dt=dt), w(nkv * hd, dt=dt)
    ow, gw, uw, dw = w(nh * hd, d, dt=dt), w(d, inter, dt=dt), w(d, inter, dt=dt), w(inter, d, dt=dt)
    qn, kn = (w(hd, dt=dt) + 1).realize(), (w(hd, dt=dt) + 1).realize()   # qwen3-style q/k norm
    inv = 1.0 / (10000 ** (Tensor.arange(0, hd, 2).float() / hd))
    fr = Tensor.arange(T).float().reshape(T, 1) * inv.reshape(1, -1)
    fr = Tensor.cat(fr, fr, dim=-1)
    cos, sin = fr.cos().cast(dt).contiguous().realize(), fr.sin().cast(dt).contiguous().realize()
    x = w(bs, T, d, dt=dt, scale=1.0)
    def run():
      h = rmsnorm(x, g1)
      q = (h @ qw + qb).reshape(bs, T, nh, hd)
      k = (h @ kw + kb).reshape(bs, T, nkv, hd)
      v = (h @ vw + vb).reshape(bs, T, nkv, hd)
      q, k = rmsnorm(q, qn).transpose(1, 2), rmsnorm(k, kn).transpose(1, 2)
      v = v.transpose(1, 2)
      q, k = rope(q, cos, sin), rope(k, cos, sin)
      rep = nh // nkv
      k = k.reshape(bs, nkv, 1, T, hd).expand(bs, nkv, rep, T, hd).reshape(bs, nh, T, hd)
      v = v.reshape(bs, nkv, 1, T, hd).expand(bs, nkv, rep, T, hd).reshape(bs, nh, T, hd)
      a = q.scaled_dot_product_attention(k, v, is_causal=True)
      o = a.transpose(1, 2).reshape(bs, T, nh * hd) @ ow
      x2 = x + o
      h2 = rmsnorm(x2, g2)
      return x2 + ((h2 @ gw).silu() * (h2 @ uw)) @ dw
    return run

  return {
    "resnet": [
      ("resnet_basic_b1_32_w16_fp32", lambda: resnet(1, 32, 16, "fp32", False)),
      ("resnet_basic_b2_48_w16_fp16", lambda: resnet(2, 48, 16, "fp16", False)),
      ("resnet_bneck_b1_32_w16_fp32", lambda: resnet(1, 32, 16, "fp32", True)),
      ("resnet_bneck_b2_64_w32_fp16", lambda: resnet(2, 64, 32, "fp16", True)),
      ("resnet_basic_b1_64_w32_bf16", lambda: resnet(1, 64, 32, "bf16", False)),
    ],
    "gpt2": [
      ("gpt2_b1_T16_d64_fp32", lambda: gpt2(1, 16, 64, 4, 256, "fp32")),
      ("gpt2_b2_T32_d128_fp16", lambda: gpt2(2, 32, 128, 4, 512, "fp16")),
      ("gpt2_b1_T64_d96_bf16", lambda: gpt2(1, 64, 96, 3, 384, "bf16")),
      ("gpt2_b4_T24_d128_fp32", lambda: gpt2(4, 24, 128, 8, 1000, "fp32")),
    ],
    "qwen_block": [
      ("qwen_b1_T16_d128_bf16", lambda: qwen_block(1, 16, 128, 4, 2, 256, "bf16")),
      ("qwen_b2_T32_d256_fp16", lambda: qwen_block(2, 32, 256, 8, 2, 512, "fp16")),
      ("qwen_b1_T48_d192_fp32", lambda: qwen_block(1, 48, 192, 6, 3, 384, "fp32")),
      ("qwen_b1_T64_d128_bf16", lambda: qwen_block(1, 64, 128, 4, 1, 352, "bf16")),
    ],
  }


# ----------------------------------------------------------------------------------------------------------------------
# filtering

def _nontrivial(ast) -> tuple[bool, str]:
  from tinygrad.uop.ops import Ops, GroupOp
  from tinygrad.dtype import dtypes
  topo = ast.toposort()
  if any(u.op is Ops.THREEFRY for u in topo): return False, "rng_init"
  if not any(u.op is Ops.STORE for u in topo): return False, "no_store"
  if not any(u.op is Ops.INDEX and u.src[0].op is Ops.PARAM for u in topo if u.src): return False, "no_buffer"
  has_reduce = any(u.op is Ops.REDUCE for u in topo)
  float_alu = sum(1 for u in topo if u.op in GroupOp.ALU and dtypes.is_float(u.dtype.base if hasattr(u.dtype, "base") else u.dtype))
  if not has_reduce and float_alu == 0: return False, "copy_or_cast"
  return True, "ok"


def _sched_ok(ast, ren) -> tuple[bool, str, str]:
  from tinygrad.codegen.opt.postrange import Scheduler
  from tinygrad.codegen.opt.heuristic import hand_coded_optimizations
  from tinygrad.helpers import ansistrip
  try:
    s = Scheduler(ast, ren)
    if s.shape_len == 0: return False, "no_axes", ""
    s2 = hand_coded_optimizations(s)
    return True, "ok", ansistrip(s2.get_optimized_ast().arg.name)
  except Exception as e:
    return False, f"sched_error:{type(e).__name__}:{e}"[:200], ""


VERIFY_SNIPPET = r"""
import json, pickle, sys
from tinygrad.helpers import Target
from tinygrad.renderer.cstyle import CUDARenderer
from tinygrad.codegen.opt.postrange import Scheduler
from tinygrad.codegen.opt.heuristic import hand_coded_optimizations
out = sys.argv[1]; arch = sys.argv[2]
ren = CUDARenderer(Target(device="CUDA", arch=arch))
idx = json.load(open(out + "/index.json"))
bad = []
for k in idx["kernels"]:
  try:
    ast = pickle.load(open(out + "/" + k["ast_file"], "rb"))
    s = hand_coded_optimizations(Scheduler(ast, ren)); assert s.shape_len > 0
  except Exception as e: bad.append((k["kernel_hash"], repr(e)[:200]))
print(json.dumps({"checked": len(idx["kernels"]), "bad": bad}))
"""


# ----------------------------------------------------------------------------------------------------------------------

def main(argv=None) -> int:
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument("--preset", choices=("phase0", "phase1"), default="phase0",
                  help="phase0 = original 3-family realized capture (default, unchanged); phase1 = 6-family compile-only corpus")
  ap.add_argument("--out", default=None, help="default: data/phase0_corpus (phase0) or data/phase1_corpus (phase1)")
  ap.add_argument("--target-min", type=int, default=60)
  ap.add_argument("--target-max", type=int, default=100)
  ap.add_argument("--lock-timeout", type=float, default=120.0)
  ap.add_argument("--seed", type=int, default=1337)
  # phase1-only flags
  ap.add_argument("--target-total", type=int, default=2200)
  ap.add_argument("--min-per-family", type=int, default=250)
  ap.add_argument("--min-numel", type=int, default=4096, help="drop kernels whose largest buffer has < this many elements")
  ap.add_argument("--max-buf-bytes", type=int, default=268435456, help="drop kernels whose summed buffer bytes exceed this")
  ap.add_argument("--nonreduce-frac", type=float, default=0.15, help="target fraction of non-reduce kernels per family")
  ap.add_argument("--families", default=None, help="comma list (phase1 smoke tests); default all 6")
  ap.add_argument("--max-workloads", type=int, default=0, help="cap workloads per family (phase1 smoke tests); 0 = all")
  ap.add_argument("--arch", default="sm_120", help="CUDA arch pinned for compile-only phase1 capture")
  ap.add_argument("--hold-gpu-guard", action="store_true", help="phase1: hold GpuGuard anyway (capture never opens CUDA)")
  args = ap.parse_args(argv)
  if args.out is None: args.out = str(JEPA_LAB / "data" / ("phase1_corpus" if args.preset == "phase1" else "phase0_corpus"))
  if args.preset == "phase1": return main_phase1(args)
  out = Path(args.out); out.mkdir(parents=True, exist_ok=True)

  from scripts.gpu_guard import GpuGuard, GpuGuardError
  from tinygrad import Tensor, Device
  import tinygrad.uop.ops as tops

  t0 = time.time()
  found: dict[str, dict] = {}           # kernel_hash -> record (first occurrence wins)
  per_family: dict[str, list[str]] = {f: [] for f in FAMILIES}
  rejects: dict[str, int] = {}
  workload_log: list[dict] = []
  guard_report: dict = {}
  guard_warning = None
  arch = "sm_120"
  # acquire lock + clean preflight; retry (bounded) while another worker's job is still on the GPU
  deadline = time.monotonic() + args.lock_timeout
  while True:
    guard = GpuGuard(timeout_s=max(1.0, deadline - time.monotonic()))
    try:
      guard.__enter__(); break
    except GpuGuardError as e:
      if time.monotonic() >= deadline: raise
      print(f"[capture] waiting for GPU: {str(e)[:160]}", flush=True); time.sleep(5)
  try:
    Tensor.manual_seed(args.seed)
    Tensor.training = False
    dev = Device[Device.DEFAULT]
    arch = getattr(dev.renderer.target, "arch", "") or arch
    wl = _workloads()
    for fam in FAMILIES:
      for name, build in wl[fam]:
        tops.replay_capture.clear()
        run = build()                    # weight init (rand kernels) happens here, then discarded
        tops.replay_capture.clear()
        out_t = run().realize()
        Device[Device.DEFAULT].synchronize()
        _ = out_t.shape
        n_new = n_seen = 0
        for _key, blob in list(tops.replay_capture):
          fn, fargs, _kw, _cv, _ret = pickle.loads(blob)
          if fn != "do_to_program" or len(fargs) < 2: continue
          ast, ren = fargs[0], fargs[1]
          if type(ren).__name__ not in ("CUDARenderer", "PTXRenderer", "NVCCRenderer"): rejects["non_cuda"] = rejects.get("non_cuda", 0) + 1; continue
          from tinygrad.uop.ops import Ops
          if ast.op is not Ops.SINK: rejects["not_sink"] = rejects.get("not_sink", 0) + 1; continue
          n_seen += 1
          ok, why = _nontrivial(ast)
          if not ok: rejects[why] = rejects.get(why, 0) + 1; continue
          c = canonicalize_ast(ast)
          h = c["kernel_hash"]
          if h in found: rejects["dup"] = rejects.get("dup", 0) + 1; continue
          ok, why, kname = _sched_ok(ast, ren)
          if not ok: rejects[why.split(":")[0]] = rejects.get(why.split(":")[0], 0) + 1; continue
          found[h] = {"kernel_hash": h, "model_family": fam, "workload": name, "kernel_name": kname, "num_uops": c["num_uops"],
                      "has_reduce": c["has_reduce"], "param_dtypes": c["param_dtypes"], "param_shapes": c["param_shapes"],
                      "ast_file": f"{h}.pkl", "_ast": ast}
          per_family[fam].append(h); n_new += 1
        tops.replay_capture.clear()
        workload_log.append({"family": fam, "workload": name, "captured_cuda_kernels": n_seen, "new_unique": n_new})
        print(f"[capture] {fam:10s} {name:32s} cuda_kernels={n_seen:3d} new_unique={n_new:3d} total={len(found)}", flush=True)
  finally:
    tops.replay_capture.clear()   # never let the atexit hook dump captures into the shared diskcache
    try: guard.__exit__(None, None, None)
    except GpuGuardError as e: guard_warning = str(e)   # capture is not a timing run; record but don't fail
    guard_report = guard.report

  # balanced selection up to target-max: round-robin across families in capture order
  selected: list[str] = []
  queues = {f: list(per_family[f]) for f in FAMILIES}
  while len(selected) < args.target_max and any(queues.values()):
    for f in FAMILIES:
      if queues[f] and len(selected) < args.target_max: selected.append(queues[f].pop(0))
  if len(selected) < args.target_min:
    print(f"[capture] ERROR: only {len(selected)} unique kernels (< target-min {args.target_min})", file=sys.stderr)
    return 2

  # write artifacts (remove stale pkls from previous runs)
  for p in out.glob("*.pkl"): p.unlink()
  kernels = []
  for h in selected:
    rec = found[h]
    (out / rec["ast_file"]).write_bytes(pickle.dumps(rec["_ast"]))
    kernels.append({k: v for k, v in rec.items() if not k.startswith("_")})
  sha = subprocess.run(["git", "-C", str(TARGET), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
  fams = {f: sum(1 for k in kernels if k["model_family"] == f) for f in FAMILIES}
  index = {"tinygrad_sha": sha, "created_at": datetime.datetime.now(datetime.timezone.utc).isoformat(), "count": len(kernels),
           "families": fams, "device": Device.DEFAULT, "renderer_arch": arch, "kernels": kernels}
  (out / "index.json").write_text(json.dumps(index, indent=1))

  # verify in a fresh interpreter (offline renderer: no CUDA context, no GPU use)
  r = subprocess.run([sys.executable, "-c", VERIFY_SNIPPET, str(out), arch], capture_output=True, text=True, cwd=str(REPO))
  try: verify = json.loads(r.stdout.strip().splitlines()[-1])
  except Exception: verify = {"error": (r.stdout + r.stderr)[-2000:]}
  meta = {"elapsed_s": round(time.time() - t0, 2), "unique_found": len(found), "selected": len(selected), "rejects": rejects,
          "workloads": workload_log, "fresh_process_verify": verify, "gpu_guard_warning": guard_warning,
          "gpu_guard_report": guard_report, "env": {k: os.environ.get(k) for k in ("DEV", "PARALLEL", "SCACHE", "CAPTURE_PROCESS_REPLAY")}}
  (out / "capture_meta.json").write_text(json.dumps(meta, indent=1, default=str))
  print(json.dumps({"count": len(kernels), "families": fams, "unique_found": len(found), "verify": verify, "rejects": rejects}))
  return 0 if verify.get("bad") == [] else 3


# ======================================================================================================================
# Phase 1 (Worker 3B): 6-family compile-only corpus with global cross-family dedup + anti-triviality filters

def _buf_stats(ast) -> dict:
  """Per-kernel buffer footprint straight from the AST's buffer PARAMs (numel x itemsize)."""
  from tinygrad.uop.ops import Ops
  from tinygrad.dtype import AddrSpace
  sizes = []
  for u in ast.toposort():
    if u.op is Ops.PARAM and getattr(u.arg, "addrspace", None) is not AddrSpace.ALU:
      dt = u.dtype
      try: n = int(u.max_numel())
      except Exception: n = int(getattr(dt, "size", 0) or 0)
      base = getattr(dt, "base", dt)
      sizes.append((n, n * int(base.itemsize)))
  if not sizes: return {"max_numel": 0, "total_buf_bytes": 0, "max_single_buf_bytes": 0, "n_bufs": 0}
  return {"max_numel": max(n for n, _ in sizes), "total_buf_bytes": sum(b for _, b in sizes),
          "max_single_buf_bytes": max(b for _, b in sizes), "n_bufs": len(sizes)}


VERIFY_SNIPPET_P1 = r"""
import json, pickle, sys, collections
sys.path.insert(0, sys.argv[3])
from canonicalize import canonicalize_ast
from tinygrad.helpers import Target
from tinygrad.renderer.cstyle import CUDARenderer
from tinygrad.codegen.opt.postrange import Scheduler
from tinygrad.codegen.opt.heuristic import hand_coded_optimizations
from tinygrad.uop.ops import Ops
from tinygrad.dtype import AddrSpace
out, arch = sys.argv[1], sys.argv[2]
ren = CUDARenderer(Target(device="CUDA", arch=arch))
idx = json.load(open(out + "/index.json"))
cap = idx["filters"]["max_buf_bytes"]; min_numel = idx["filters"]["min_numel"]
bad, hash_mismatch, over_cap, under_numel = [], [], [], []
fams = collections.defaultdict(set)
for k in idx["kernels"]:
  try:
    ast = pickle.load(open(out + "/" + k["ast_file"], "rb"))
    if canonicalize_ast(ast)["kernel_hash"] != k["kernel_hash"]: hash_mismatch.append(k["kernel_hash"])
    s = hand_coded_optimizations(Scheduler(ast, ren)); assert s.shape_len > 0
    bufs = [p for p in ast.toposort() if p.op is Ops.PARAM and getattr(p.arg, "addrspace", None) is not AddrSpace.ALU]
    tot = sum(int(p.max_numel()) * getattr(p.dtype, "base", p.dtype).itemsize for p in bufs); mx = max(int(p.max_numel()) for p in bufs)
    if tot > cap: over_cap.append(k["kernel_hash"])
    if mx < min_numel: under_numel.append(k["kernel_hash"])
  except Exception as e: bad.append((k["kernel_hash"], repr(e)[:200]))
  fams[k["kernel_hash"]].add(k["model_family"])
n = len(idx["kernels"])
print(json.dumps({"checked": n, "reloaded_ok": n - len(bad), "bad": bad, "hash_mismatch": hash_mismatch,
                  "duplicate_hash_entries": n - len(fams), "cross_family_hashes": sum(1 for v in fams.values() if len(v) > 1),
                  "over_max_buf_bytes": over_cap, "under_min_numel": under_numel}))
"""


def _select_family(cands: list[dict], quota: int, nr_frac: float) -> list[dict]:
  """Deterministic diverse selection: round-robin over workloads, separately for reduce / non-reduce, non-reduce ~= nr_frac."""
  def rr(items, n):
    queues: dict[str, list] = {}
    for c in items: queues.setdefault(c["workload"], []).append(c)
    qs, outl = list(queues.values()), []
    while len(outl) < n and any(qs):
      for q in qs:
        if q and len(outl) < n: outl.append(q.pop(0))
    return outl
  red = [c for c in cands if c["has_reduce"]]; nred = [c for c in cands if not c["has_reduce"]]
  if len(cands) <= quota: return cands
  n_nr = min(len(nred), round(nr_frac * quota))
  n_r = min(len(red), quota - n_nr)
  n_nr = min(len(nred), quota - n_r, max(n_nr, round(0.20 * quota)))   # back-fill non-reduce only up to a 20% ceiling
  sel = set(id(c) for c in rr(red, n_r) + rr(nred, n_nr))
  return [c for c in cands if id(c) in sel]   # keep capture order


def main_phase1(args) -> int:
  import collections, statistics
  from workloads import FAMILIES as P1_FAMILIES, SPLIT_ROLE, FAMILY_WEIGHTS, all_workloads
  from tinygrad import Tensor, Device
  from tinygrad.uop.ops import Ops
  import tinygrad.uop.ops as tops
  import tinygrad.codegen as tcg

  t0 = time.time()
  out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
  fams = tuple(f.strip() for f in args.families.split(",")) if args.families else P1_FAMILIES
  wl = all_workloads(args.seed, fams)
  guard = None
  if args.hold_gpu_guard:
    from scripts.gpu_guard import GpuGuard, GpuGuardError
    deadline = time.monotonic() + args.lock_timeout
    while True:
      guard = GpuGuard(timeout_s=max(1.0, deadline - time.monotonic()))
      try: guard.__enter__(); break
      except GpuGuardError as e:
        if time.monotonic() >= deadline: raise
        print(f"[capture] waiting for GPU: {str(e)[:160]}", flush=True); time.sleep(10)

  per_family: dict[str, dict[str, dict]] = {f: {} for f in fams}   # family -> hash -> record (first occurrence in family)
  hash_fams: dict[str, list[str]] = collections.defaultdict(list)  # hash -> families it was captured in (capture order)
  rejects: dict[str, collections.Counter] = {f: collections.Counter() for f in fams}
  workload_log, failures = [], []
  try:
    for fam in fams:
      tcg.to_program_cache.clear()   # so a kernel shared with an earlier family is re-captured (needed for overlap detection)
      ws = wl[fam][:args.max_workloads] if args.max_workloads else wl[fam]
      for w in ws:
        tw = time.time(); tops.replay_capture.clear()
        try:
          outs = [t for t in w.build() if t is not None]
          fn, _externs = Tensor.export(*outs)
          Tensor.compile(fn)
        except Exception as e:
          failures.append({"family": fam, "workload": w.name, "error": f"{type(e).__name__}: {e}"[:300]})
          print(f"[capture] FAIL {fam} {w.name}: {type(e).__name__}: {str(e)[:160]}", flush=True)
          tops.replay_capture.clear(); continue
        n_seen = n_new = 0
        for _key, blob in list(tops.replay_capture):
          fname, fargs, _kw, _cv, _ret = pickle.loads(blob)
          if fname != "do_to_program" or len(fargs) < 2: continue
          ast, ren = fargs[0], fargs[1]
          if type(ren).__name__ not in ("CUDARenderer", "PTXRenderer", "NVCCRenderer"): continue   # host-side CPU glue
          if ast.op is not Ops.SINK: rejects[fam]["not_sink"] += 1; continue
          n_seen += 1
          ok, why = _nontrivial(ast)
          if not ok: rejects[fam][why] += 1; continue
          bs = _buf_stats(ast)
          if bs["max_numel"] < args.min_numel: rejects[fam]["tiny_numel"] += 1; continue
          if bs["total_buf_bytes"] > args.max_buf_bytes: rejects[fam]["over_max_buf_bytes"] += 1; continue
          c = canonicalize_ast(ast); h = c["kernel_hash"]
          if fam not in hash_fams[h]: hash_fams[h].append(fam)
          if h in per_family[fam]: rejects[fam]["dup_in_family"] += 1; continue
          ok, why, kname = _sched_ok(ast, ren)
          if not ok: rejects[fam][why.split(":")[0]] += 1; continue
          per_family[fam][h] = {"kernel_hash": h, "model_family": fam, "split_role": SPLIT_ROLE[fam], "workload": w.name,
                                "workload_kind": w.kind, "workload_dtype": w.dtype, "kernel_name": kname, "num_uops": c["num_uops"],
                                "has_reduce": c["has_reduce"], "param_dtypes": c["param_dtypes"], "param_shapes": c["param_shapes"],
                                **bs, "ast_file": f"{h}.pkl", "_ast": ast}
          n_new += 1
        tops.replay_capture.clear()
        workload_log.append({"family": fam, "workload": w.name, "kind": w.kind, "dtype": w.dtype, "captured_cuda_kernels": n_seen,
                             "new_unique_in_family": n_new, "secs": round(time.time() - tw, 2)})
        print(f"[capture] {fam:9s} {w.name:52s} cuda={n_seen:3d} new={n_new:3d} fam_total={len(per_family[fam]):4d} "
              f"{time.time() - tw:5.1f}s", flush=True)
  finally:
    tops.replay_capture.clear()   # never let the atexit hook dump captures into the shared diskcache
    if guard is not None:
      try: guard.__exit__(None, None, None)
      except Exception as e: print(f"[capture] guard warning: {e}", flush=True)
  cuda_opened = any(d.split(":")[0] == "CUDA" for d in Device._opened_devices)

  # ---- global cross-family dedup (guaranteed 0 overlap by construction) ----
  dropped_boundary, dropped_same_role = collections.Counter(), collections.Counter()
  global_seen_hashes: set[str] = set()
  pools: dict[str, list[dict]] = {}
  for fam in fams:
    pool = []
    for h, rec in per_family[fam].items():
      fl = hash_fams[h]
      if len({SPLIT_ROLE[f] for f in fl}) > 1: dropped_boundary[fam] += 1; continue          # train<->OOD collision: drop everywhere
      if h in global_seen_hashes or fl[0] != fam: dropped_same_role[fam] += 1; continue      # same-role collision: first family wins
      global_seen_hashes.add(h); pool.append(rec)
    pools[fam] = pool

  # ---- quota-based balanced selection ----
  wsum = sum(FAMILY_WEIGHTS[f] for f in fams)
  quotas = {f: max(args.min_per_family, round(args.target_total * FAMILY_WEIGHTS[f] / wsum)) for f in fams}
  selected = {f: _select_family(pools[f], quotas[f], args.nonreduce_frac) for f in fams}
  # redistribute shortfall to families (same split role first) with spare candidates
  short = sum(quotas[f] - len(selected[f]) for f in fams if len(selected[f]) < quotas[f])
  if short > 0:
    for f in sorted(fams, key=lambda f: -(len(pools[f]) - len(selected[f]))):
      extra = min(short, len(pools[f]) - len(selected[f]))
      if extra > 0:
        selected[f] = _select_family(pools[f], len(selected[f]) + extra, args.nonreduce_frac); short -= extra
      if short <= 0: break

  # ---- write artifacts ----
  for p in out.glob("*.pkl"): p.unlink()
  kernels = []
  for f in fams:
    for rec in selected[f]:
      (out / rec["ast_file"]).write_bytes(pickle.dumps(rec["_ast"]))
      kernels.append({k: v for k, v in rec.items() if not k.startswith("_")})
  sha = subprocess.run(["git", "-C", str(TARGET), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
  fam_counts = {f: len(selected[f]) for f in fams}
  index = {"preset": "phase1", "tinygrad_sha": sha, "created_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
           "count": len(kernels), "families": fam_counts, "split_roles": {f: SPLIT_ROLE[f] for f in fams},
           "device": os.environ.get("DEV"), "renderer_arch": args.arch, "seed": args.seed,
           "filters": {"min_numel": args.min_numel, "max_buf_bytes": args.max_buf_bytes, "nonreduce_frac": args.nonreduce_frac},
           "kernels": kernels}
  (out / "index.json").write_text(json.dumps(index, indent=1))

  r = subprocess.run([sys.executable, "-c", VERIFY_SNIPPET_P1, str(out), args.arch, str(HERE.parent)], capture_output=True,
                     text=True, cwd=str(REPO), env={**os.environ, "CAPTURE_PROCESS_REPLAY": "0"})
  try: verify = json.loads(r.stdout.strip().splitlines()[-1])
  except Exception: verify = {"error": (r.stdout + r.stderr)[-2000:]}
  meta = {"elapsed_s": round(time.time() - t0, 2), "quotas": quotas, "selected": fam_counts,
          "unique_in_family_before_global_dedup": {f: len(per_family[f]) for f in fams},
          "pool_after_global_dedup": {f: len(pools[f]) for f in fams},
          "dropped_train_ood_boundary": dict(dropped_boundary), "dropped_same_role_collision": dict(dropped_same_role),
          "rejects": {f: dict(v) for f, v in rejects.items()}, "failures": failures, "workloads": workload_log,
          "cuda_device_opened": cuda_opened, "gpu_guard_held": guard is not None,
          "gpu_guard_report": getattr(guard, "report", None), "fresh_process_verify": verify,
          "env": {k: os.environ.get(k) for k in ("DEV", "PARALLEL", "SCACHE", "CAPTURE_PROCESS_REPLAY")}}
  (out / "capture_meta.json").write_text(json.dumps(meta, indent=1, default=str))
  print(json.dumps({"count": len(kernels), "families": fam_counts, "pools": meta["pool_after_global_dedup"],
                    "dropped_boundary": dict(dropped_boundary), "failures": len(failures), "cuda_device_opened": cuda_opened,
                    "verify": {k: (v if not isinstance(v, list) else len(v)) for k, v in verify.items()}}))
  ok = verify.get("bad") == [] and not verify.get("hash_mismatch") and verify.get("cross_family_hashes") == 0 \
       and not verify.get("over_max_buf_bytes") and not cuda_opened
  if args.families is None and (min(fam_counts.values()) < args.min_per_family): print("[capture] WARNING: family below min", flush=True); ok = False
  return 0 if ok else 3


if __name__ == "__main__":
  sys.exit(main())
