#!/usr/bin/env python3
"""PyTorch eager / torch.compile roofline benchmark of the EXACT 4 whole models of eval/real_model_e2e_bench.py (Track V2.2-3).

Venv isolation: runs ONLY in src/.venv (torch). This file NEVER imports tinygrad; tinygrad numbers are read from the saved
real_model_e2e_bench.py JSON (--tinygrad-e2e-json, e.g. runs/v21/real_model_e2e/real_e2e_v21-r3-cap-guarded_cuda.json: rows carry
both `master` (= *_base) and `patched` (= *_patch) results) for a side-by-side table.

Models (1:1 PyTorch ports of tinygrad's extra/models/llama.py, extra/models/resnet.py, examples/beautiful_mnist.py with the
real_model_e2e_bench.py WORKLOADS configs):
  llama_decode        6-layer Llama: dim 512, SwiGLU hidden 1536, GQA 8 q-heads / 4 kv-heads (head_dim 64, kv heads repeated
                      like tinygrad repeat_kv == repeat_interleave), vocab 4096, max_context 256, interleaved (Meta) RoPE theta 1e4,
                      RMSNorm eps 1e-5 (computed in fp32, cast back), KV cache (2, 1, 256, 4, 64) in the model dtype. Cold = prefill
                      of T=64 tokens at start_pos 0 (additive -inf triu(1) mask) + first decode; steady step = batch-1 decode of 1
                      token at start_pos 64 (attends 65 cached positions, rewrites cache row 64 -> idempotent replays).
  llama_prefill       same model; steady step = 64-token prefill at start_pos 0 (rewrites cache rows 0..63, idempotent).
  resnet18_train      ResNet-18 (BasicBlock [2,2,2,2], 7x7/2 stem, zero-pad + 3x3/2 maxpool, BN train mode), 100 classes,
                      B=16 x 3x64x64 (uniform[0,1) inputs), fc on fp32-cast features (tinygrad `fc(out.cast(float32))`), fp32 CE
                      (logits.float()), backward, AdamW update.
  mnist_convnet_train beautiful_mnist Model: conv5(1->32) relu conv5(32->32) relu BN maxpool2 conv3(32->64) relu conv3(64->64) relu BN
                      maxpool2 flatten linear(576->10); B=256 x 1x28x28 (randn), fp32 CE, backward, AdamW update.
  AdamW = tinygrad nn.optim.AdamW exactly: lr 1e-3, b1 0.9, b2 0.999, eps 1e-8, decoupled weight_decay 0.01, m/v state in FP32 for every
  param dtype, update computed in fp32 and cast to the param dtype (torch.optim.AdamW would keep bf16 state -> not used).
  dtypes bf16 / fp32: ALL params + float buffers (KV cache, BN running stats, RoPE table) cast like real_model_e2e_bench._cast_model.
  fp32 runs with TF32 DISABLED (torch.backends.{cuda.matmul,cudnn}.allow_tf32 = False): no silent precision reduction.
  Init: same distributions as tinygrad (Linear/Conv uniform(+-1/sqrt(fan_in)) = torch default, Embedding glorot_uniform, norms 1/0),
  seeded torch.manual_seed(1234 + 7919*seed) on CPU (bitwise different RNG stream than tinygrad -> parity is checked WITHIN PyTorch:
  compiled vs eager on seeds [0, 1]).

Modes per (model, dtype), each in a FRESH worker process with fresh TORCHINDUCTOR_CACHE_DIR + TRITON_CACHE_DIR temp dirs and
torch._dynamo.reset() (honest, uncached cold compile):
  pytorch_eager | pytorch_compile_default (torch.compile(fn, mode="default", dynamic=False)) |
  pytorch_compile_max_autotune (torch.compile(fn, mode="max-autotune", dynamic=False); cudagraph step marks; inductor errors are
  recorded per row, never crash the suite).
Measurements:
  cold_compile_s    wall clock of the first compile + first realized step(s) (decode: prefill + first decode call; prefill: first
                    prefill; train: first train step), model/inputs built + CUDA context warmed BEFORE the clock, synchronized after.
  steady_ms_*       warmup=3 untimed steps, then repeats=15 timed steps; each step preceded by torch.cuda.synchronize() + 96 MiB
                    read+write L2 flush + torch.cuda.synchronize(), wall clock read after the closing synchronize; median + IQR.
                    Inside scripts/gpu_guard.GpuGuard; clocks sampled with g.mark() UNDER a reference matmul load before and after
                    the timed region (tg_worker.ClockWindow protocol); drift > 3 % or temp > 80 C -> retried (max 3) then rejected.
  parity            compiled vs eager outputs (decode: prefill + decode logits; prefill: logits; train: 4-step losses + final head
                    weight) for seeds [0, 1]: max_abs_diff and allclose with explicit E2E tolerances (bf16 0.25/0.05, f32 1e-3/1e-3).
Roofline (analytical, exact closed forms -- see analytic_profile()):
  flops_per_step    matmul-class FLOPs (2*M*N*K for every Linear/GEMM, conv, attention QK^T and PV; forward, plus backward
                    grad-input (skipped for the first layer, whose input needs no grad) + grad-weight for training) -- the same
                    convention as torch.utils.flop_counter (cross-checked exactly in --dry-run). Elementwise/norm/softmax excluded.
  min_bytes_per_step compulsory DRAM traffic lower bound (each tensor touched the minimum number of times, ideal fusion): weights,
                    embedding rows, KV-cache reads/writes, logits, inputs; training adds saved activations (written fwd + read bwd,
                    the raw input read twice), gradients (write + read), fp32 Adam m/v (read + write), param write, BN running stats.
  OI = flops / bytes.  Peaks: GDDR7 448.0 GB/s (28 Gbps x 128 bit / 8);
     peak_TFLOPS = SM_count x FLOP_per_clk_per_SM x f_clk. FLOP/clk/SM: bf16 dense Tensor Core with fp32 accumulate = 512 (GeForce
     Blackwell sm_120 runs fp32-accumulate HMMA at half the fp16-accumulate rate; cf. RTX 5090: 170 SM x 512 x 2.407 GHz = 209.5 TFLOPS),
     fp32 FMA = 128 lanes x 2 = 256 (no TF32). f_clk: rated boost 2572 MHz AND locked 2500 MHz. SM count from
     torch.cuda.get_device_properties(0).multi_processor_count (36 on RTX 5060 Ti; spec fallback when no GPU).
     => RTX 5060 Ti: bf16 47.41 TFLOPS @2572 / 46.08 @2500; fp32 23.70 @2572 / 23.04 @2500.
  pct_peak_bw = (bytes/t)/BW; pct_peak_tflops = (flops/t)/peak; roofline_pct = (flops/t) / min(peak, BW*OI).

  CUDA_VISIBLE_DEVICES="" src/.venv/bin/python src/eval/pytorch_roofline_bench.py --dry-run --out-json /tmp/pt_dry.json
  nix develop <repo> --command src/.venv/bin/python src/eval/pytorch_roofline_bench.py \
      --tinygrad-e2e-json src/runs/v21/real_model_e2e/real_e2e_v21-r3-cap-guarded_cuda.json --out-json src/runs/v22/pytorch_roofline.json
"""
from __future__ import annotations
import argparse, glob, json, math, os, shlex, shutil, statistics, subprocess, sys, tempfile, time, traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
JEPA_LAB, REPO = HERE.parent, HERE.parent.parent
TG_E2E_DEFAULT = JEPA_LAB / "runs" / "v21" / "real_model_e2e" / "real_e2e_v21-r3-cap-guarded_cuda.json"

# ---- shared with eval/real_model_e2e_bench.py (kept literal: this file must not import the tinygrad-side module tree) ----------
TRAIN_STEPS = 4
WORKLOADS = {
  "llama_decode":   {"kind": "decode", "cfg": {"dim": 512, "hidden_dim": 1536, "n_heads": 8, "n_kv_heads": 4, "n_layers": 6, "vocab_size": 4096, "max_context": 256, "T": 64},
                     "tiny": {"dim": 64, "hidden_dim": 128, "n_heads": 4, "n_kv_heads": 2, "n_layers": 2, "vocab_size": 128, "max_context": 32, "T": 8}},
  "llama_prefill":  {"kind": "prefill", "cfg": {"dim": 512, "hidden_dim": 1536, "n_heads": 8, "n_kv_heads": 4, "n_layers": 6, "vocab_size": 4096, "max_context": 256, "T": 64},
                     "tiny": {"dim": 64, "hidden_dim": 128, "n_heads": 4, "n_kv_heads": 2, "n_layers": 2, "vocab_size": 128, "max_context": 32, "T": 8}},
  "resnet18_train": {"kind": "train", "cfg": {"B": 16, "HW": 64, "classes": 100}, "tiny": {"B": 2, "HW": 32, "classes": 10}},
  "mnist_convnet_train": {"kind": "train", "cfg": {"B": 256}, "tiny": {"B": 8}},
}
NORM_EPS = 1e-5                       # real_model_e2e_bench: Transformer(..., 1e-5, ...)
ROPE_THETA = 10000.0
ADAMW = {"lr": 1e-3, "b1": 0.9, "b2": 0.999, "eps": 1e-8, "weight_decay": 0.01}
DTYPES = ("bf16", "fp32")
MODES = ("pytorch_eager", "pytorch_compile_default", "pytorch_compile_max_autotune")
COMPILE_MODE = {"pytorch_compile_default": "default", "pytorch_compile_max_autotune": "max-autotune"}
L2_FLUSH_BYTES = 96 * 1024 * 1024
DRIFT_PCT, MAX_TEMP_C = 3.0, 80.0
E2E_TOL = {"f32": (1e-3, 1e-3), "bf16": (0.25, 0.05)}      # == e2e_bench.E2E_TOL (explicit, logged)
DTYPE_TAG = {"bf16": "bf16", "fp32": "f32"}
ESZ = {"bf16": 2, "fp32": 4}
TOKEN_BYTES = 4                       # int32 token ids / labels (tinygrad dtypes.int32; negligible either way)

# ---- RTX 5060 Ti hardware spec ------------------------------------------------------------------------------------------------
HW = {"name": "NVIDIA GeForce RTX 5060 Ti", "mem_bw_gbs": 448.0, "mem": "16 GB GDDR7, 28 Gbps x 128-bit / 8 = 448.0 GB/s",
      "sm_count_spec": 36, "boost_mhz": 2572.0, "locked_mhz": 2500.0, "l2_mib": 32,
      "flop_per_clk_per_sm": {"bf16": 512, "fp32": 256},
      "formula": "peak_TFLOPS = SM_count * FLOP_per_clk_per_SM * f_clk_MHz * 1e6 / 1e12; bf16 = dense Tensor Core HMMA with fp32 "
                 "accumulate (512 FLOP/clk/SM on GeForce Blackwell sm_120: half of the fp16-accumulate rate), fp32 = 128 FP32 lanes * 2 "
                 "(FMA) = 256 FLOP/clk/SM (TF32 disabled); peak_BW = 448.0 GB/s; attainable = min(peak_TFLOPS, BW * OI)"}

def peak_table(sm_count: int | None = None) -> dict:
  sm = int(sm_count or HW["sm_count_spec"])
  out = {"sm_count": sm, "mem_bw_gbs": HW["mem_bw_gbs"], "clocks_mhz": {"boost": HW["boost_mhz"], "locked": HW["locked_mhz"]}, "formula": HW["formula"]}
  for dt, fpc in HW["flop_per_clk_per_sm"].items():
    out[dt] = {"flop_per_clk_per_sm": fpc, **{f"peak_tflops_{k}": sm * fpc * HW[f"{k}_mhz"] * 1e6 / 1e12 for k in ("boost", "locked")}}
  for k in ("boost", "locked"): out[f"ridge_oi_{k}"] = {dt: out[dt][f"peak_tflops_{k}"] * 1e3 / HW["mem_bw_gbs"] for dt in HW["flop_per_clk_per_sm"]}
  return out

# ================================================================================================== analytical FLOPs / bytes
def _conv_out(h, k, s, p): return (h + 2 * p - k) // s + 1

def llama_params(c: dict) -> dict:
  D, H, L, V, hd = c["dim"], c["hidden_dim"], c["n_layers"], c["vocab_size"], c["dim"] // c["n_heads"]
  KV = c["n_kv_heads"] * hd
  per_layer = D * D + 2 * D * KV + D * D + 3 * D * H + 2 * D
  return {"per_layer": per_layer, "embedding": V * D, "output": V * D, "final_norm": D, "total": L * per_layer + 2 * V * D + D}

def llama_profile(c: dict, kind: str, dt: str) -> dict:
  D, H, L, V, nh, nkv = c["dim"], c["hidden_dim"], c["n_layers"], c["vocab_size"], c["n_heads"], c["n_kv_heads"]
  hd = D // nh; KV = nkv * hd; e = ESZ[dt]
  T, sp = (1, c["T"]) if kind == "decode" else (c["T"], 0)      # tokens processed, start_pos
  S = sp + T                                                     # attended kv length
  proj = 2 * T * (D * nh * hd + 2 * D * KV + nh * hd * D)
  ffn = 2 * T * 3 * D * H
  attn = 2 * 2 * nh * T * S * hd                                 # QK^T + PV, dense (masked prefill counts the full T x T)
  out = 2 * T * D * V
  flops = L * (proj + ffn + attn) + out
  P = llama_params(c)
  b = {"weights": (P["total"] - P["embedding"]) * e, "embedding_rows": T * D * e, "kv_cache_read": 2 * L * sp * KV * e,
       "kv_cache_write": 2 * L * T * KV * e, "logits_write": T * V * e, "tokens": T * TOKEN_BYTES, "rope_table": T * hd * e}
  return {"flops_per_step": flops, "flops_breakdown": {"qkvo_proj": L * proj, "ffn": L * ffn, "attention": L * attn, "lm_head": out},
          "bytes_breakdown": b, "n_params": P["total"], "tokens_per_step": T, "kv_len": S}

def resnet18_layers(c: dict) -> list[dict]:
  """(kind, cin, cout, k, stride, pad, hin, hout, needs_input_grad, act_bytes_factor) for every conv/linear of tinygrad ResNet(18)."""
  B, h = c["B"], c["HW"]; L = []
  def conv(cin, cout, k, s, p, hin, first=False):
    ho = _conv_out(hin, k, s, p); L.append({"kind": "conv", "cin": cin, "cout": cout, "k": k, "s": s, "p": p, "hin": hin, "hout": ho, "B": B, "input_grad": not first}); return ho
  h1 = conv(3, 64, 7, 2, 3, h, first=True)
  hp = _conv_out(h1, 3, 2, 1)                                   # pad 1 + maxpool 3x3 stride 2
  cin, hh = 64, hp
  for planes, stride in ((64, 1), (128, 2), (256, 2), (512, 2)):
    for bi in range(2):
      s = stride if bi == 0 else 1
      ho = conv(cin, planes, 3, s, 1, hh); conv(planes, planes, 3, 1, 1, ho)
      if s != 1 or cin != planes: conv(cin, planes, 1, s, 0, hh)
      cin, hh = planes, ho
  L.append({"kind": "linear", "in": 512, "out": c["classes"], "B": B, "input_grad": True, "fp32_input": True, "bias": True})
  return L

def mnist_layers(c: dict) -> list[dict]:
  B = c["B"]; L = []
  def conv(cin, cout, k, hin, first=False):
    ho = _conv_out(hin, k, 1, 0); L.append({"kind": "conv", "cin": cin, "cout": cout, "k": k, "s": 1, "p": 0, "hin": hin, "hout": ho, "B": B, "input_grad": not first, "bias": True}); return ho
  h = conv(1, 32, 5, 28, first=True); h = conv(32, 32, 5, h); h //= 2
  h = conv(32, 64, 3, h); h = conv(64, 64, 3, h); h //= 2
  L.append({"kind": "linear", "in": 64 * h * h, "out": 10, "B": B, "input_grad": True, "bias": True})
  return L

def _layer_fwd_flops(l):
  if l["kind"] == "conv": return 2 * l["B"] * l["cout"] * l["hout"] ** 2 * l["cin"] * l["k"] ** 2
  return 2 * l["B"] * l["in"] * l["out"]
def _layer_in_elems(l): return l["B"] * l["cin"] * l["hin"] ** 2 if l["kind"] == "conv" else l["B"] * l["in"]
def _layer_params(l):
  if l["kind"] == "conv": return l["cout"] * l["cin"] * l["k"] ** 2 + (l["cout"] if l.get("bias") else 0)
  return l["in"] * l["out"] + (l["out"] if l.get("bias") else 0)

def train_profile(layers: list[dict], bn_channels: list[int], c: dict, dt: str, in_shape: tuple) -> dict:
  e = ESZ[dt]
  fwd = sum(_layer_fwd_flops(l) for l in layers)
  bwd_w = fwd; bwd_i = sum(_layer_fwd_flops(l) for l in layers if l["input_grad"])
  P = sum(_layer_params(l) for l in layers) + 2 * sum(bn_channels)
  acts = sum(_layer_in_elems(l) * (4 if l.get("fp32_input") else e) for l in layers)    # first layer input == X (read fwd + bwd)
  x_bytes = math.prod(in_shape) * e
  b = {"input_x": 0, "labels": c["B"] * TOKEN_BYTES, "saved_activations_w_r": 2 * acts, "params_read": P * e, "params_write": P * e,
       "grads_write_read": 2 * P * e, "adam_m_v_fp32_read_write": 4 * 4 * P, "bn_running_stats_r_w": 2 * 2 * sum(bn_channels) * e, "loss": 4}
  assert _layer_in_elems(layers[0]) * e == x_bytes
  return {"flops_per_step": fwd + bwd_w + bwd_i, "flops_breakdown": {"forward": fwd, "backward_grad_weight": bwd_w, "backward_grad_input": bwd_i},
          "bytes_breakdown": b, "n_params": P, "n_layers_gemm_conv": len(layers)}

def analytic_profile(name: str, dt: str, tiny: bool = False) -> dict:
  """Exact closed-form flops_per_step / min_bytes_per_step / OI for workload `name` in dtype `dt` (pure; no torch)."""
  W = WORKLOADS[name]; c = W["tiny" if tiny else "cfg"]
  if W["kind"] in ("decode", "prefill"): p = llama_profile(c, W["kind"], dt)
  elif name == "resnet18_train":
    L = resnet18_layers(c); bn = [64] + [l["cout"] for l in L[1:-1]]             # one BN after every conv
    p = train_profile(L, bn, c, dt, (c["B"], 3, c["HW"], c["HW"]))
  else:
    p = train_profile(mnist_layers(c), [32, 64], c, dt, (c["B"], 1, 28, 28))
  p["min_bytes_per_step"] = sum(p["bytes_breakdown"].values())
  p["oi_flop_per_byte"] = p["flops_per_step"] / p["min_bytes_per_step"]
  p.update(workload=name, dtype=dt, kind=W["kind"], cfg=c,
           flops_convention="matmul-class (Linear/GEMM, conv, attention QK^T+PV) 2*M*N*K; fwd + bwd(grad_input except first layer, grad_weight) for training; == torch.utils.flop_counter",
           bytes_convention="compulsory DRAM traffic lower bound (ideal fusion; see module docstring)")
  return p

def roofline(flops: float, nbytes: float, step_ms: float | None, dt: str, peaks: dict) -> dict:
  """% peak memory BW, % peak TFLOPS (boost + locked clocks) and roofline_pct = achieved / min(peak, BW*OI)."""
  oi = flops / nbytes; bw = peaks["mem_bw_gbs"]
  r = {"oi_flop_per_byte": oi, "step_ms": step_ms}
  for k in ("boost", "locked"):
    pk = peaks[dt][f"peak_tflops_{k}"]; att = min(pk, bw * oi / 1e3)
    r[f"attainable_tflops_{k}"] = att; r[f"bound_{k}"] = "memory" if bw * oi / 1e3 < pk else "compute"
    if step_ms and step_ms > 0:
      ach = flops / (step_ms / 1e3) / 1e12
      r.update({f"pct_peak_tflops_{k}": 100 * ach / pk, f"roofline_pct_{k}": 100 * ach / att})
    else: r.update({f"pct_peak_tflops_{k}": None, f"roofline_pct_{k}": None})
  if step_ms and step_ms > 0:
    r["achieved_tflops"] = flops / (step_ms / 1e3) / 1e12; r["achieved_gbs"] = nbytes / (step_ms / 1e3) / 1e9
    r["pct_peak_bw"] = 100 * r["achieved_gbs"] / bw
  else: r.update(achieved_tflops=None, achieved_gbs=None, pct_peak_bw=None)
  return r

# ================================================================================================== stats / io
def _stats(xs: list[float]) -> dict:
  med = statistics.median(xs)
  q = statistics.quantiles(xs, n=4, method="inclusive") if len(xs) >= 2 else [med, med, med]
  return {"median": med, "iqr": q[2] - q[0], "q1": q[0], "q3": q[2], "n": len(xs)}

def atomic_write_json(path, obj) -> None:
  path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
  fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
  with os.fdopen(fd, "w") as f: json.dump(obj, f, indent=1, default=str); f.flush(); os.fsync(f.fileno())
  os.replace(tmp, path)

# ================================================================================================== PyTorch models (torch imported lazily)
def _torch():
  import torch
  return torch

def _tdt(dt):
  torch = _torch(); return {"bf16": torch.bfloat16, "fp32": torch.float32}[dt]

def make_models():
  """Defines the nn.Module classes (deferred so the analytical part stays importable without torch)."""
  torch = _torch(); nn = torch.nn; F = torch.nn.functional

  class RMSNorm(nn.Module):                     # tinygrad nn.RMSNorm: (x.float().rmsnorm(eps) * weight).cast(x.dtype)
    def __init__(self, dim, eps):
      super().__init__(); self.eps = eps; self.weight = nn.Parameter(torch.ones(dim))
    def forward(self, x):
      xf = x.float(); r = xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + self.eps)
      return (r * self.weight).to(x.dtype)

  def rope(x, c, d):                            # meta interleaved pairs: (a + ib)(c + id)
    x = x.reshape(*x.shape[:-1], -1, 2); a, b = x[..., 0], x[..., 1]
    return torch.stack((a * c - b * d, a * d + b * c), dim=-1).flatten(3)

  class Attention(nn.Module):
    def __init__(self, dim, n_heads, n_kv_heads, max_context):
      super().__init__()
      self.nh, self.nkv, self.hd = n_heads, n_kv_heads, dim // n_heads; self.n_rep = n_heads // n_kv_heads
      self.wq = nn.Linear(dim, n_heads * self.hd, bias=False); self.wk = nn.Linear(dim, n_kv_heads * self.hd, bias=False)
      self.wv = nn.Linear(dim, n_kv_heads * self.hd, bias=False); self.wo = nn.Linear(n_heads * self.hd, dim, bias=False)
      self.register_buffer("cache_kv", torch.zeros(2, 1, max_context, n_kv_heads, self.hd), persistent=False)
    def forward(self, x, start_pos: int, fc, fd, mask):
      B, T, _ = x.shape
      xq = self.wq(x).view(B, T, self.nh, self.hd); xk = self.wk(x).view(B, T, self.nkv, self.hd); xv = self.wv(x).view(B, T, self.nkv, self.hd)
      xq, xk = rope(xq, fc, fd), rope(xk, fc, fd)
      self.cache_kv[0, :, start_pos:start_pos + T] = xk; self.cache_kv[1, :, start_pos:start_pos + T] = xv
      keys = self.cache_kv[0, :, :start_pos + T].repeat_interleave(self.n_rep, dim=2)       # == tinygrad repeat_kv
      values = self.cache_kv[1, :, :start_pos + T].repeat_interleave(self.n_rep, dim=2)
      attn = F.scaled_dot_product_attention(xq.transpose(1, 2), keys.transpose(1, 2), values.transpose(1, 2), attn_mask=mask)
      return self.wo(attn.transpose(1, 2).reshape(B, T, -1))

  class FeedForward(nn.Module):
    def __init__(self, dim, hidden):
      super().__init__(); self.w1 = nn.Linear(dim, hidden, bias=False); self.w2 = nn.Linear(hidden, dim, bias=False); self.w3 = nn.Linear(dim, hidden, bias=False)
    def forward(self, x): return self.w2(F.silu(self.w1(x)) * self.w3(x))

  class Block(nn.Module):
    def __init__(self, c):
      super().__init__()
      self.attention = Attention(c["dim"], c["n_heads"], c["n_kv_heads"], c["max_context"]); self.feed_forward = FeedForward(c["dim"], c["hidden_dim"])
      self.attention_norm = RMSNorm(c["dim"], NORM_EPS); self.ffn_norm = RMSNorm(c["dim"], NORM_EPS)
    def forward(self, x, start_pos, fc, fd, mask):
      h = x + self.attention(self.attention_norm(x), start_pos, fc, fd, mask)
      return h + self.feed_forward(self.ffn_norm(h))

  class Transformer(nn.Module):
    def __init__(self, c):
      super().__init__()
      self.layers = nn.ModuleList([Block(c) for _ in range(c["n_layers"])])
      self.norm = RMSNorm(c["dim"], NORM_EPS); self.tok_embeddings = nn.Embedding(c["vocab_size"], c["dim"])
      nn.init.xavier_uniform_(self.tok_embeddings.weight)                                    # tinygrad Embedding: glorot_uniform
      self.output = nn.Linear(c["dim"], c["vocab_size"], bias=False)
      hd = c["dim"] // c["n_heads"]
      freqs = 1.0 / (ROPE_THETA ** (torch.arange(0, hd, 2, dtype=torch.float32)[: hd // 2] / hd))
      freqs = torch.arange(c["max_context"] * 2, dtype=torch.float32).unsqueeze(1) * freqs.unsqueeze(0)
      self.register_buffer("freqs_cis", torch.stack((freqs.cos(), freqs.sin()), dim=-1).reshape(1, c["max_context"] * 2, 1, hd // 2, 2), persistent=False)
    def forward(self, tokens, start_pos: int):
      _, T = tokens.shape
      h = self.tok_embeddings(tokens)
      f = self.freqs_cis.to(h.dtype)[:, start_pos:start_pos + T]
      fc, fd = f[..., 0], f[..., 1]
      mask = torch.full((1, 1, T, start_pos + T), float("-inf"), dtype=h.dtype, device=h.device).triu(start_pos + 1) if T > 1 else None
      for layer in self.layers: h = layer(h, start_pos, fc, fd, mask)
      return self.output(self.norm(h))

  class BasicBlock(nn.Module):
    def __init__(self, cin, planes, stride):
      super().__init__()
      self.conv1 = nn.Conv2d(cin, planes, 3, stride, 1, bias=False); self.bn1 = nn.BatchNorm2d(planes)
      self.conv2 = nn.Conv2d(planes, planes, 3, 1, 1, bias=False); self.bn2 = nn.BatchNorm2d(planes)
      self.downsample = nn.Sequential(nn.Conv2d(cin, planes, 1, stride, bias=False), nn.BatchNorm2d(planes)) if stride != 1 or cin != planes else nn.Sequential()
    def forward(self, x):
      out = F.relu(self.bn1(self.conv1(x))); out = self.bn2(self.conv2(out))
      return F.relu(out + self.downsample(x))

  class ResNet18(nn.Module):
    def __init__(self, classes):
      super().__init__()
      self.conv1 = nn.Conv2d(3, 64, 7, 2, 3, bias=False); self.bn1 = nn.BatchNorm2d(64)
      blocks, cin = [], 64
      for planes, stride in ((64, 1), (128, 2), (256, 2), (512, 2)):
        for bi in range(2): blocks.append(BasicBlock(cin, planes, stride if bi == 0 else 1)); cin = planes
      self.blocks = nn.Sequential(*blocks); self.fc = nn.Linear(512, classes)
    def forward(self, x):
      out = F.relu(self.bn1(self.conv1(x)))
      out = F.max_pool2d(F.pad(out, (1, 1, 1, 1)), 3, 2)        # tinygrad: out.pad([1,1,1,1]).max_pool2d((3,3), 2) (zero pad, post-ReLU)
      out = self.blocks(out).mean((2, 3))
      return F.linear(out.float(), self.fc.weight.float(), self.fc.bias.float())   # tinygrad: self.fc(out.cast(dtypes.float32))

  class MnistConvNet(nn.Module):
    def __init__(self):
      super().__init__()
      self.layers = nn.Sequential(nn.Conv2d(1, 32, 5), nn.ReLU(), nn.Conv2d(32, 32, 5), nn.ReLU(), nn.BatchNorm2d(32), nn.MaxPool2d(2),
                                  nn.Conv2d(32, 64, 3), nn.ReLU(), nn.Conv2d(64, 64, 3), nn.ReLU(), nn.BatchNorm2d(64), nn.MaxPool2d(2),
                                  nn.Flatten(1), nn.Linear(576, 10))
    def forward(self, x): return self.layers(x)

  return {"Transformer": Transformer, "ResNet18": ResNet18, "MnistConvNet": MnistConvNet}

class Fp32StateAdamW:
  """tinygrad nn.optim.AdamW (LAMB adam=True, r=1): m,v fp32; up = m_hat/(sqrt(v_hat)+eps) + wd*p; p -= (lr*up).cast(p.dtype)."""
  def __init__(self, params, device, lr, b1, b2, eps, weight_decay):
    torch = _torch()
    self.params = [p for p in params if p.requires_grad]
    self.lr, self.b1, self.b2, self.eps, self.wd = lr, b1, b2, eps, weight_decay
    self.m = [torch.zeros_like(p, dtype=torch.float32) for p in self.params]
    self.v = [torch.zeros_like(p, dtype=torch.float32) for p in self.params]
    self.b1_t = torch.ones((), dtype=torch.float32, device=device); self.b2_t = torch.ones((), dtype=torch.float32, device=device)
  def zero_grad(self):
    for p in self.params: p.grad = None
  def reset(self):
    for t in self.m + self.v: t.zero_()
    self.b1_t.fill_(1.0); self.b2_t.fill_(1.0)
  def step(self):
    torch = _torch()
    with torch.no_grad():
      self.b1_t.mul_(self.b1); self.b2_t.mul_(self.b2)
      g = [p.grad.float() for p in self.params]
      torch._foreach_mul_(self.m, self.b1); torch._foreach_add_(self.m, g, alpha=1.0 - self.b1)
      torch._foreach_mul_(self.v, self.b2); torch._foreach_addcmul_(self.v, g, g, value=1.0 - self.b2)
      bc1, bc2 = 1.0 - self.b1_t, 1.0 - self.b2_t
      for p, m, v in zip(self.params, self.m, self.v):
        up = (m / bc1) / ((v / bc2).sqrt() + self.eps) + self.wd * p.float()
        p.sub_((self.lr * up).to(p.dtype))

class Workload:
  """One (model, dtype) on `device`: seeded params + inputs, step closures, in-place reseed (compiled graphs stay valid)."""
  def __init__(self, name: str, dt: str, seed: int, device: str, tiny: bool = False):
    torch = _torch(); self.torch = torch
    self.name, self.dt, self.device, self.tiny = name, dt, device, tiny
    self.kind = WORKLOADS[name]["kind"]; self.c = WORKLOADS[name]["tiny" if tiny else "cfg"]
    self.model = self._make(seed).to(device)
    self.inputs = [x.to(device) for x in self._inputs(seed)]
    self.opt = Fp32StateAdamW(self.model.parameters(), device, **ADAMW) if self.kind == "train" else None
    if self.kind == "train": self.model.train()
    else: self.model.eval().requires_grad_(False)  # never retain autograd history via the persistent KV cache

  def _make(self, seed):
    torch = self.torch; M = make_models()
    torch.manual_seed(1234 + 7919 * seed)
    if self.kind in ("decode", "prefill"): m = M["Transformer"](self.c)
    elif self.name == "resnet18_train": m = M["ResNet18"](self.c["classes"])
    else: m = M["MnistConvNet"]()
    return m.to(_tdt(self.dt))                   # ALL float params + buffers (KV cache, BN stats, RoPE table) -> dtype

  def _inputs(self, seed):
    torch = self.torch; g = torch.Generator().manual_seed(4321 + 7919 * seed); c = self.c; d = _tdt(self.dt)
    if self.kind in ("decode", "prefill"):
      return [torch.randint(0, c["vocab_size"], (1, c["T"]), generator=g), torch.randint(0, c["vocab_size"], (1, 1), generator=g)]
    if self.name == "resnet18_train":
      return [torch.rand(c["B"], 3, c["HW"], c["HW"], generator=g).to(d), torch.randint(0, c["classes"], (c["B"],), generator=g)]
    return [torch.randn(c["B"], 1, 28, 28, generator=g).to(d), torch.randint(0, 10, (c["B"],), generator=g)]

  def reseed(self, seed: int):
    torch = self.torch
    with torch.no_grad():
      twin = self._make(seed); self.model.load_state_dict(twin.state_dict())
      for b in self.model.buffers():
        if b.dtype.is_floating_point and b.ndim == 5 and b.shape[0] == 2: b.zero_()            # KV caches
      for x, y in zip(self.inputs, self._inputs(seed)): x.copy_(y)
    if self.opt is not None: self.opt.zero_grad(); self.opt.reset()

  # ---- step functions (uncompiled python callables; torch.compile wraps them) ----
  def forward(self, tokens, start_pos: int): return self.model(tokens, start_pos)
  def train_step(self, x, y):
    F = self.torch.nn.functional
    self.opt.zero_grad()
    loss = F.cross_entropy(self.model(x).float(), y)
    loss.backward()
    self.opt.step()
    return loss.detach()
  def head(self):
    m = self.model
    return (m.fc.weight if self.name == "resnet18_train" else m.layers[-1].weight).detach()

  def cold(self, fn):
    """First compile + first realized step(s); returns the step closure for the steady state."""
    if self.kind == "train":
      x, y = self.inputs; fn(x, y); return lambda: fn(x, y)
    toks, tok = self.inputs; T = self.c["T"]
    fn(toks, 0)
    if self.kind == "prefill": return lambda: fn(toks, 0)
    fn(tok, T); return lambda: fn(tok, T)

  def outputs(self, fn, mark=None) -> list:
    """Parity outputs from the CURRENT (freshly reseeded) state."""
    torch = self.torch; mk = mark or (lambda: None)
    if self.kind == "train":
      x, y = self.inputs; losses = []
      for _ in range(TRAIN_STEPS): mk(); losses.append(fn(x, y).float().clone())
      return [torch.stack(losses), self.head().clone()]
    toks, tok = self.inputs
    mk(); p = fn(toks, 0).clone()
    if self.kind == "prefill": return [p]
    mk(); return [p, fn(tok, self.c["T"]).clone()]

def compare(ref: list, out: list, dt: str) -> dict:
  torch = _torch(); atol, rtol = E2E_TOL[DTYPE_TAG[dt]]; mx = 0.0; ok = True; dmatch = len(ref) == len(out) > 0
  for r, o in zip(ref, out):
    if r.dtype != o.dtype or r.shape != o.shape:
      dmatch = False; continue
    rf, of = r.double().cpu(), o.double().cpu(); fin = torch.isfinite(rf) & torch.isfinite(of)
    ok &= bool(fin.all())
    d = (rf - of).abs()[fin]
    if d.numel(): mx = max(mx, float(d.max())); ok &= bool((d <= atol + rtol * rf.abs()[fin]).all())
  return {"max_abs_diff": mx, "allclose": bool(ok and dmatch), "dtype_shape_match": bool(dmatch), "atol": atol, "rtol": rtol}

# ================================================================================================== GPU worker (fresh process / mode)
def _descendants() -> set[int]:
  kids, me = {}, os.getpid()
  for d in Path("/proc").iterdir():
    if d.name.isdigit():
      try: kids.setdefault(int(d.joinpath("stat").read_text().rsplit(")", 1)[1].split()[1]), []).append(int(d.name))
      except Exception: pass
  out, todo = set(), [me]
  while todo:
    for k in kids.get(todo.pop(), []):
      if k not in out: out.add(k); todo.append(k)
  return out

class TorchClockWindow:
  """tg_worker.ClockWindow protocol in PyTorch: clocks sampled (g.mark()) while ~80 ms of reference matmul load is in flight."""
  def __init__(self, g, warm_s=0.04):
    torch = _torch(); self.g, self.torch, self.warm_s, self.samples = g, torch, warm_s, []
    self.a = torch.randn(2048, 2048, device="cuda"); self.b = torch.randn(2048, 2048, device="cuda")
    torch.cuda.synchronize(); t0 = time.perf_counter()
    for _ in range(5): self.a @ self.b
    torch.cuda.synchronize(); self.iter_s = max((time.perf_counter() - t0) / 5, 1e-5)
  def load(self, s: float):
    for _ in range(max(1, int(s / self.iter_s))): self.a @ self.b
  def _snap(self):
    m = self.g.mark()["gpu"]
    return float(m.get("clocks.current.graphics") or 0), float(m.get("clocks.current.memory") or 0), float(m.get("temperature.gpu") or 0)
  def begin(self):
    self.load(self.warm_s); self.load(0.08); self.samples.append(self._snap()); self.torch.cuda.synchronize()
  def end(self):
    self.load(0.08); self.samples.append(self._snap()); self.torch.cuda.synchronize()
  def drift(self):
    d = lambda xs: (max(xs) - min(xs)) / max(max(xs), 1) * 100 if xs else 0.0
    gf = [s[0] for s in self.samples[-2:]]; mm = [s[1] for s in self.samples[-2:]]
    return d(gf), d(mm), max((s[2] for s in self.samples), default=0.0), statistics.median(gf) if gf else 0.0

def worker_main(job_path: Path, result_path: Path) -> int:
  job = json.loads(Path(job_path).read_text()); t_start = time.time()
  res: dict = {"workload": job["workload"], "dtype": job["dtype"], "mode": job["mode"], "status": "error",
               "env": {k: os.environ.get(k) for k in ("TORCHINDUCTOR_CACHE_DIR", "TRITON_CACHE_DIR", "CC", "TRITON_LIBCUDA_PATH", "CUDA_VISIBLE_DEVICES")}}
  g = None
  try:
    sys.path.insert(0, str(JEPA_LAB))
    from scripts.gpu_guard import GpuGuard
    guard = GpuGuard(timeout_s=job.get("lock_timeout", 120)); guard.__enter__(); g = guard
    torch = _torch(); import torch._dynamo
    if job["mode"] != "pytorch_eager" and (cc := os.environ.get("ROOFLINE_TRITON_CC")):
      # Do not replace the flake's CC; only Triton's CPython extension needs libc headers.
      from triton.runtime import build
      find = build._find_compiler
      build._find_compiler = lambda language: cc if language == "c" else find(language)
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.set_float32_matmul_precision("highest")
    res.update(torch_version=torch.__version__, cuda=torch.version.cuda, tf32=False)
    assert torch.cuda.is_available(), "CUDA not available"
    props = torch.cuda.get_device_properties(0); res["device"] = {"name": props.name, "sm_count": props.multi_processor_count, "cc": f"{props.major}.{props.minor}"}
    torch.zeros(1, device="cuda"); torch.cuda.synchronize()                                   # CUDA context: excluded from cold
    name, dt, mode = job["workload"], job["dtype"], job["mode"]; seeds = job["seeds"]
    wl = Workload(name, dt, seeds[0], "cuda"); torch.cuda.synchronize()
    raw = wl.train_step if wl.kind == "train" else wl.forward
    torch._dynamo.reset()
    cg = mode == "pytorch_compile_max_autotune"
    mark = (lambda: torch.compiler.cudagraph_mark_step_begin()) if cg else (lambda: None)
    flush = torch.zeros(L2_FLUSH_BYTES // 4, dtype=torch.float32, device="cuda"); res["l2_flush_bytes"] = flush.numel() * 4
    cold_window = TorchClockWindow(g); cold_window.load(2.0); cold_window.begin()
    try:
      flush.add_(1.0); torch.cuda.synchronize(); t0 = time.perf_counter()
      fn = raw if mode == "pytorch_eager" else torch.compile(raw, mode=COMPILE_MODE[mode], dynamic=False)
      fn_m = (lambda *a: (mark(), fn(*a))[1]) if cg else fn
      step = wl.cold(fn_m); torch.cuda.synchronize(); res["cold_compile_s"] = time.perf_counter() - t0
    except Exception as e:
      res.update(status="compile_error", error=f"{type(e).__name__}: {e}"[:2000], traceback=traceback.format_exc()[-4000:]); return 0
    cold_window.end()
    gfx, mem, temp, _ = cold_window.drift()
    res["cold_clock_window"] = {"gfx": gfx, "mem": mem, "tmax": temp}
    if max(gfx, mem) > DRIFT_PCT or temp > MAX_TEMP_C:
      res.update(status="rejected", drift_rejected=True, error="cold clock/temperature gate failed"); return 0
    try:
      from torch._dynamo.utils import counters
      res["dynamo_counters"] = {k: dict(v) for k, v in counters.items() if k in ("stats", "graph_break", "inductor") and v}
    except Exception: pass
    # ---- steady state ----
    cw = TorchClockWindow(g); cw.load(2.0); torch.cuda.synchronize()
    hist = []
    for attempt in range(job.get("max_attempts", 3)):
      for _ in range(job["warmup"]): step()
      torch.cuda.synchronize(); cw.begin(); times = []
      for _ in range(job["repeats"]):
        torch.cuda.synchronize(); flush.add_(1.0); torch.cuda.synchronize()
        t0 = time.perf_counter(); step(); torch.cuda.synchronize(); times.append((time.perf_counter() - t0) * 1e3)
      cw.end(); d_gfx, d_mem, tmax, gmed = cw.drift(); hist.append({"gfx": d_gfx, "mem": d_mem, "tmax": tmax})
      rejected = d_gfx > DRIFT_PCT or d_mem > DRIFT_PCT or tmax > MAX_TEMP_C
      if not rejected: break
      cw.load(0.5)
    st = _stats(times)
    res.update(steady_ms_median=st["median"], steady_ms_iqr=st["iqr"], steady_ms_q1=st["q1"], steady_ms_q3=st["q3"], steady_times_ms=times,
               clock_drift_gfx_pct=d_gfx, clock_drift_mem_pct=d_mem, max_temp_c=tmax, gpu_clock_mhz=gmed, drift_rejected=rejected,
               attempts=attempt + 1, drift_history=hist, repeats=job["repeats"], warmup=job["warmup"])
    # ---- parity vs eager (seeds) ----
    par = {}
    if mode != "pytorch_eager":
      for s in seeds:
        try:
          wl.reseed(s); ref = wl.outputs(raw); wl.reseed(s); out = wl.outputs(fn, mark); par[str(s)] = compare(ref, out, dt)
        except Exception as e: par[str(s)] = {"error": f"{type(e).__name__}: {e}"[:600], "allclose": False, "max_abs_diff": None}
      res["parity"] = par; res["parity_allclose"] = all(v.get("allclose") for v in par.values())
      res["parity_max_abs_diff"] = max((v["max_abs_diff"] for v in par.values() if v.get("max_abs_diff") is not None), default=None)
    else: res.update(parity=None, parity_allclose=True, parity_max_abs_diff=0.0, parity_note="eager is the reference")
    res["status"] = "measured"
  except BaseException as e:
    res.update(error=f"{type(e).__name__}: {e}"[:2000], traceback=traceback.format_exc()[-4000:])
  finally:
    if g is not None:
      g.allowed_pids |= _descendants()                    # inductor compile-pool children of THIS worker are ours, not foreign
      try: g.__exit__(None, None, None)
      except Exception as e:
        probs = g.report.get("problems") or [str(e)]
        res["guard_postflight_warning"] = str(e)[:300]
        if probs: res["guard_fatal"] = probs
      res["guard"] = {k: g.report.get(k) for k in ("graphics_clock_drift_pct", "memory_clock_drift_pct", "max_temp_c", "problems", "ok")}
    res["worker_wall_s"] = round(time.time() - t_start, 2)
    res["tinygrad_loaded"] = "tinygrad" in sys.modules
    atomic_write_json(result_path, res)
  return 0

# ================================================================================================== controller
def _by_version(paths: list[str]) -> list[str]:
  """newest wrapper first: /nix/store/<hash>-gcc-wrapper-16.2.0/bin/gcc -> (16, 2, 0)"""
  def ver(p):
    tail = Path(p).parents[1].name.rsplit("-", 1)[-1]
    return tuple(int(x) if x.isdigit() else 0 for x in tail.split("."))
  return sorted(paths, key=ver, reverse=True)

def find_triton_cc(explicit: str | None = None) -> dict:
  """Triton builds its CUDA launcher with $CC (needs libc headers + Python.h). The flake's unwrapped clang has no libc include path,
  so probe candidates by compiling a tiny Python-extension .so and pick the first that works (recorded in the report)."""
  import sysconfig
  inc = sysconfig.get_paths()["include"]
  cands = [explicit] if explicit else [os.environ.get("CC"), shutil.which("gcc"), shutil.which("cc"), shutil.which("clang")] + \
          _by_version(glob.glob("/nix/store/*-gcc-wrapper-*/bin/gcc")) + _by_version(glob.glob("/nix/store/*-clang-wrapper-*/bin/clang"))
  tried = []
  with tempfile.TemporaryDirectory(prefix="cc_probe_") as td:
    src = Path(td) / "p.c"; src.write_text("#include <stdlib.h>\n#include <Python.h>\nint f(void){return (int)(size_t)malloc(0);}\n")
    for c in [c for c in cands if c]:
      try:
        p = subprocess.run([c, "-shared", "-fPIC", "-O1", str(src), f"-I{inc}", "-o", str(Path(td) / "p.so")], capture_output=True, text=True, timeout=60)
        tried.append({"cc": c, "ok": p.returncode == 0, "err": p.stderr[-200:] if p.returncode else ""})
        if p.returncode == 0: return {"cc": c, "tried": tried}
      except Exception as e: tried.append({"cc": c, "ok": False, "err": str(e)[:200]})
  return {"cc": None, "tried": tried}

def worker_env(work: Path, tag: str, cc: str | None) -> dict:
  env = dict(os.environ); env.pop("PYTHONPATH", None)
  ind, tri = work / f"inductor_{tag}", work / f"triton_{tag}"
  for d in (ind, tri):
    shutil.rmtree(d, ignore_errors=True); d.mkdir(parents=True)
  env.update(TORCHINDUCTOR_CACHE_DIR=str(ind), TRITON_CACHE_DIR=str(tri), PYTHONDONTWRITEBYTECODE="1")
  if cc: env["ROOFLINE_TRITON_CC"] = cc
  env["CUDA_CACHE_PATH"] = str(tri / "driver")
  if "TRITON_LIBCUDA_PATH" not in env and Path("/run/opengl-driver/lib/libcuda.so.1").exists(): env["TRITON_LIBCUDA_PATH"] = "/run/opengl-driver/lib"
  return env

def run_worker(job: dict, work: Path, tag: str, cc: str | None, timeout_s: int = 3 * 3600) -> tuple[dict, dict]:
  jp, rp = work / f"{tag}.job.json", work / f"{tag}.result.json"
  atomic_write_json(jp, job)
  if rp.exists(): rp.unlink()
  cmd = [sys.executable, str(Path(__file__).resolve()), "--worker", "--job", str(jp), "--result", str(rp)]
  rec = {"tag": tag, "cmd": shlex.join(cmd)}; t0 = time.time()
  try:
    p = subprocess.run(cmd, cwd=str(REPO), env=worker_env(work, tag, cc), capture_output=True, text=True, timeout=timeout_s)
    rec.update(returncode=p.returncode, stderr_tail=p.stderr[-2000:])
  except subprocess.TimeoutExpired: rec.update(returncode=None, error="timeout")
  rec["wall_s"] = round(time.time() - t0, 2)
  for d in (work / f"inductor_{tag}", work / f"triton_{tag}"): shutil.rmtree(d, ignore_errors=True)
  out = json.loads(rp.read_text()) if rp.exists() else {"status": "error", "error": f"no worker result (rc={rec.get('returncode')}): {rec.get('stderr_tail', '')[-800:]}"}
  return out, rec

ROW_KEYS = ("workload", "dtype", "mode", "status", "cold_compile_s", "steady_ms_median", "steady_ms_iqr", "parity_allclose", "parity_max_abs_diff",
            "drift_rejected", "flops_per_step", "min_bytes_per_step", "oi_flop_per_byte", "pct_peak_bw", "pct_peak_tflops_boost", "pct_peak_tflops_locked",
            "roofline_pct_boost", "roofline_pct_locked", "valid")

def make_row(w: dict, prof: dict, peaks: dict) -> dict:
  st = w.get("status", "error")
  rf = roofline(prof["flops_per_step"], prof["min_bytes_per_step"], w.get("steady_ms_median") if st == "measured" else None, w["dtype"], peaks)
  row = {"workload": w["workload"], "dtype": w["dtype"], "mode": w["mode"], "status": st, "cold_compile_s": w.get("cold_compile_s"),
         "steady_ms_median": w.get("steady_ms_median"), "steady_ms_iqr": w.get("steady_ms_iqr"), "parity_allclose": w.get("parity_allclose"),
         "parity_max_abs_diff": w.get("parity_max_abs_diff"), "drift_rejected": bool(w.get("drift_rejected")),
         "flops_per_step": prof["flops_per_step"], "min_bytes_per_step": prof["min_bytes_per_step"], "oi_flop_per_byte": prof["oi_flop_per_byte"],
         **{k: rf.get(k) for k in ("pct_peak_bw", "pct_peak_tflops_boost", "pct_peak_tflops_locked", "roofline_pct_boost", "roofline_pct_locked", "achieved_tflops", "achieved_gbs")},
         "error": w.get("error"), "guard_fatal": w.get("guard_fatal")}
  row["valid"] = bool(st == "measured" and not row["drift_rejected"] and row["parity_allclose"] and not w.get("guard_fatal") and not w.get("error"))
  return row

def load_tinygrad_e2e(path: Path | None) -> dict:
  """real_model_e2e_bench JSON -> {(workload, dtype): {"tinygrad_stock": {...}, "tinygrad_patched": {...}}} (base = master, patch)."""
  if not path: return {}
  d = json.loads(Path(path).read_text()); out = {}
  for r in d.get("rows", []):
    for tag, sfx in (("tinygrad_stock", "base"), ("tinygrad_patched", "patch")):
      out.setdefault((r["workload"], r["dtype"]), {})[tag] = {
        "step_ms": r.get(f"step_ms_{sfx}"), "step_iqr": r.get(f"step_iqr_{sfx}"), "cold_s": r.get(f"cold_s_{sfx}"), "kernels": r.get(f"kernels_{sfx}"),
        "valid": bool(r.get("valid")) if sfx == "patch" else (r.get("status") == "measured" and not r.get("errors")),
        "repo": d.get("base_repo") if sfx == "base" else d.get("patch_repo"), "status": r.get("status")}
  return {"source": str(path), "base_repo": d.get("base_repo"), "patch_repo": d.get("patch_repo"), "rows": out}

def comparison_table(rows: list[dict], tg: dict, items: list[tuple[str, str]], peaks: dict, tiny: bool = False) -> list[dict]:
  """Unified per-(model, dtype) table: PyTorch eager / compile-default / compile-max-autotune vs tinygrad stock / patched."""
  out = []
  for name, dt in items:
    prof = analytic_profile(name, dt, tiny)
    pt = {r["mode"]: r for r in rows if r["workload"] == name and r["dtype"] == dt}
    eager_ms = (pt.get("pytorch_eager") or {}).get("steady_ms_median")
    ents = [(m, pt[m].get("steady_ms_median"), pt[m].get("steady_ms_iqr"), pt[m].get("cold_compile_s"), pt[m].get("valid"), "cold_compile_s: first compile + first step(s)") for m in MODES if m in pt]
    for tag, r in ({} if tiny else tg.get("rows", {}).get((name, dt)) or {}).items():
      ents.append((tag, r.get("step_ms"), r.get("step_iqr"), r.get("cold_s"), r.get("valid"), "cold_s: real_model_e2e_bench first step (BEAM=0, CACHELEVEL=0)"))
    for reg, ms, iqr, cold, valid, note in ents:
      rf = roofline(prof["flops_per_step"], prof["min_bytes_per_step"], ms, dt, peaks)
      out.append({"workload": name, "dtype": dt, "regime": reg, "ms_per_step": ms, "ms_iqr": iqr, "speedup_vs_pytorch_eager": (eager_ms / ms) if eager_ms and ms else None,
                  "pct_peak_bw": rf["pct_peak_bw"], "pct_peak_tflops_boost": rf["pct_peak_tflops_boost"], "pct_peak_tflops_locked": rf["pct_peak_tflops_locked"],
                  "roofline_pct_boost": rf["roofline_pct_boost"], "roofline_pct_locked": rf["roofline_pct_locked"], "cold_s": cold, "valid": valid,
                  "oi_flop_per_byte": prof["oi_flop_per_byte"], "cold_note": note})
  return out

def markdown(table: list[dict]) -> str:
  g = lambda x, f="{:.3f}": "—" if not isinstance(x, (int, float)) else f.format(x)
  L = ["| workload | dtype | regime | ms/step ±IQR | speedup vs eager | %BW | %TFLOPS boost/locked | roofline % boost/locked | cold s | valid |",
       "|---|---|---|---|---|---|---|---|---|---|"]
  for r in table:
    L.append(f"| {r['workload']} | {r['dtype']} | {r['regime']} | {g(r['ms_per_step'])} ±{g(r['ms_iqr'])} | {g(r['speedup_vs_pytorch_eager'], '{:.3f}x')} | "
             f"{g(r['pct_peak_bw'], '{:.1f}')} | {g(r['pct_peak_tflops_boost'], '{:.1f}')}/{g(r['pct_peak_tflops_locked'], '{:.1f}')} | "
             f"{g(r['roofline_pct_boost'], '{:.1f}')}/{g(r['roofline_pct_locked'], '{:.1f}')} | {g(r['cold_s'], '{:.2f}')} | {r['valid']} |")
  return "\n".join(L) + "\n"

def validate_report(rep: dict) -> list[str]:
  probs = [f"missing top-level {k}" for k in ("mode", "hygiene", "hardware", "analytic", "rows", "comparison") if k not in rep]
  h = rep.get("hygiene", {})
  if h.get("l2_flush_bytes") != L2_FLUSH_BYTES: probs.append("hygiene.l2_flush_bytes != 96 MiB")
  if (h.get("repeats"), h.get("warmup")) != (15, 3) and not rep.get("tiny"): probs.append("hygiene repeats/warmup != 15/3")
  if h.get("tf32") is not False: probs.append("hygiene.tf32 must be False")
  if rep.get("tinygrad_imported") is not False: probs.append("tinygrad was imported")
  for k, p in rep.get("analytic", {}).items():
    for f in ("flops_per_step", "min_bytes_per_step", "oi_flop_per_byte", "bytes_breakdown"):
      if f not in p: probs.append(f"analytic {k}: missing {f}")
    if p.get("min_bytes_per_step") and abs(sum(p["bytes_breakdown"].values()) - p["min_bytes_per_step"]) > 0: probs.append(f"analytic {k}: bytes breakdown != total")
  for i, r in enumerate(rep.get("rows", [])):
    probs += [f"row {i}: missing {k}" for k in ROW_KEYS if k not in r]
    if r.get("mode") not in MODES: probs.append(f"row {i}: bad mode")
    if r.get("valid") and not (r.get("status") == "measured" and r.get("parity_allclose") and not r.get("drift_rejected")): probs.append(f"row {i}: valid but gate failed")
  return probs

# ================================================================================================== dry run (CPU)
def compile_smoke(name: str, dt: str, seeds, backend: str = "aot_eager") -> dict:
  """CPU: torch.compile(step, backend=aot_eager, dynamic=False) on the TINY config -> Dynamo + AOTAutograd trace the exact step functions
  the GPU workers compile with inductor (KV-cache mutation, graph break at backward, fp32-state AdamW); parity vs eager on `seeds`."""
  torch = _torch(); import torch._dynamo
  from torch._dynamo.utils import counters
  torch._dynamo.reset(); counters.clear()
  out = {"backend": backend, "config": "tiny"}
  try:
    with torch.backends.mkldnn.flags(enabled=(dt != "bf16")):
      wl = Workload(name, dt, seeds[0], "cpu", tiny=True); raw = wl.train_step if wl.kind == "train" else wl.forward
      fn = torch.compile(raw, backend=backend, dynamic=False)
      par = {}
      for s in seeds:
        wl.reseed(s); ref = wl.outputs(raw); wl.reseed(s); o = wl.outputs(fn); par[str(s)] = compare(ref, o, dt)
    out.update(per_seed=par, allclose=all(v["allclose"] for v in par.values()), max_abs_diff=max(v["max_abs_diff"] for v in par.values()),
               graph_breaks=sum(counters["graph_break"].values()), unique_graphs=counters["stats"].get("unique_graphs"))
  except Exception as e:
    out.update(allclose=False, error=f"{type(e).__name__}: {e}"[:800], traceback=traceback.format_exc()[-2000:])
  return out

def dry_run(items, tiny: bool, tg: dict, seeds, compile_backend: str | None = "aot_eager") -> dict:
  torch = _torch(); torch.set_num_threads(max(1, min(8, os.cpu_count() or 1)))
  from torch.utils.flop_counter import FlopCounterMode
  from torch.nn.attention import sdpa_kernel, SDPBackend
  peaks = peak_table(None); out = {}
  for name, dt in items:
    rec = {"workload": name, "dtype": dt}; t0 = time.perf_counter()
    try:
      prof = analytic_profile(name, dt, tiny)
      wl = Workload(name, dt, seeds[0], "cpu", tiny)
      rec["n_params_model"] = sum(p.numel() for p in wl.model.parameters()); rec["n_params_analytic"] = prof["n_params"]
      raw = wl.train_step if wl.kind == "train" else wl.forward
      with torch.no_grad() if wl.kind != "train" else torch.enable_grad():
        if wl.kind == "decode":
          wl.forward(wl.inputs[0], 0)
          with sdpa_kernel(SDPBackend.MATH), FlopCounterMode(display=False) as fc: o = wl.forward(wl.inputs[1], wl.c["T"])
        elif wl.kind == "prefill":
          with sdpa_kernel(SDPBackend.MATH), FlopCounterMode(display=False) as fc: o = wl.forward(wl.inputs[0], 0)
        else:   # oneDNN rejects bf16 conv backward on some CPUs -> native (slow) conv kernels for the CPU check only
          with torch.backends.mkldnn.flags(enabled=(dt != "bf16")), FlopCounterMode(display=False) as fc: o = raw(*wl.inputs)
      rec["flops_counter"] = int(fc.get_total_flops()); rec["flops_analytic"] = prof["flops_per_step"]
      rec["flops_match"] = rec["flops_counter"] == rec["flops_analytic"]
      rec["params_match"] = rec["n_params_model"] == rec["n_params_analytic"]
      rec["out_shape"], rec["out_dtype"] = list(o.shape), str(o.dtype).replace("torch.", "")
      rec["finite"] = bool(torch.isfinite(o.float()).all())
      # reseed determinism + parity plumbing (eager vs eager must be bit-identical)
      with torch.backends.mkldnn.flags(enabled=(dt != "bf16")):
        wl.reseed(seeds[0]); a = wl.outputs(raw); wl.reseed(seeds[0]); b = wl.outputs(raw); cmpr = compare(a, b, dt)
      rec["reseed_bitexact"] = cmpr["max_abs_diff"] == 0.0 and cmpr["allclose"]
      exp_shape = {"decode": [1, 1, wl.c.get("vocab_size", 0)], "prefill": [1, wl.c.get("T", 0), wl.c.get("vocab_size", 0)]}.get(wl.kind, [])
      rec["shape_ok"] = (rec["out_shape"] == exp_shape) if wl.kind != "train" else (rec["out_shape"] == [] and rec["out_dtype"] == "float32")
      rec["compile_smoke"] = compile_smoke(name, dt, seeds) if compile_backend else None
      rec["ok"] = bool(rec["flops_match"] and rec["params_match"] and rec["finite"] and rec["reseed_bitexact"] and rec["shape_ok"]
                       and (rec["compile_smoke"] is None or rec["compile_smoke"].get("allclose")))
      rec["roofline_example_tinygrad_stock"] = None
      tgr = (tg.get("rows", {}).get((name, dt)) or {}).get("tinygrad_stock")
      if tgr and tgr.get("step_ms") and not tiny: rec["roofline_example_tinygrad_stock"] = roofline(prof["flops_per_step"], prof["min_bytes_per_step"], tgr["step_ms"], dt, peaks)
    except Exception as e:
      rec.update(ok=False, error=f"{type(e).__name__}: {e}"[:800], traceback=traceback.format_exc()[-2000:])
    rec["cpu_wall_s"] = round(time.perf_counter() - t0, 3); out[f"{name}:{dt}"] = rec
  return out

# ================================================================================================== main
def parse_items(models, dtypes):
  for m in models:
    if m not in WORKLOADS: raise SystemExit(f"unknown model {m!r}; choose from {list(WORKLOADS)}")
  for d in dtypes:
    if d not in DTYPES: raise SystemExit(f"unknown dtype {d!r}; choose from {list(DTYPES)}")
  return [(m, d) for m in models for d in dtypes]

def build_parser():
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument("--worker", action="store_true"); ap.add_argument("--job"); ap.add_argument("--result")
  ap.add_argument("--dry-run", action="store_true", help="CPU: shapes, analytic FLOPs (== torch FlopCounterMode), bytes, roofline math, schema")
  ap.add_argument("--tiny", action="store_true", help="with --dry-run: scaled-down configs")
  ap.add_argument("--no-compile-smoke", action="store_true", help="with --dry-run: skip the CPU torch.compile(backend=aot_eager) trace smoke")
  ap.add_argument("--models", nargs="+", default=list(WORKLOADS)); ap.add_argument("--dtypes", nargs="+", default=list(DTYPES))
  ap.add_argument("--modes", nargs="+", default=list(MODES), choices=list(MODES))
  ap.add_argument("--repeats", type=int, default=15); ap.add_argument("--warmup", type=int, default=3)
  ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1]); ap.add_argument("--lock-timeout", type=float, default=120)
  ap.add_argument("--tinygrad-e2e-json", type=Path, default=None, help=f"saved real_model_e2e_bench JSON (e.g. {TG_E2E_DEFAULT.relative_to(REPO)})")
  ap.add_argument("--triton-cc", default=None, help="C compiler for Triton's launcher (default: auto-probe; see find_triton_cc)")
  ap.add_argument("--from-json", type=Path, help="re-render rows/comparison from an existing report (CPU)")
  ap.add_argument("--validate", type=Path); ap.add_argument("--work-dir", type=Path); ap.add_argument("--out-json", type=Path)
  return ap

def main(argv=None) -> int:
  a = build_parser().parse_args(argv)
  if a.worker: return worker_main(Path(a.job), Path(a.result))
  if a.validate:
    probs = validate_report(json.loads(a.validate.read_text())); print(json.dumps({"ok": not probs, "problems": probs}, indent=1)); return 0 if not probs else 1
  items = parse_items(a.models, a.dtypes); tg = load_tinygrad_e2e(a.tinygrad_e2e_json)
  hygiene = {"l2_flush_bytes": L2_FLUSH_BYTES, "repeats": a.repeats, "warmup": a.warmup, "drift_reject_pct": DRIFT_PCT, "max_temp_c": MAX_TEMP_C,
             "sync": "torch.cuda.synchronize() before/after every timed step + around the L2 flush", "lock": "scripts/gpu_guard.GpuGuard (exclusive)",
             "tf32": False, "cold": "fresh worker process per (model, dtype, mode), fresh TORCHINDUCTOR_CACHE_DIR/TRITON_CACHE_DIR, torch._dynamo.reset()",
             "compile_kwargs": {"dynamic": False, "fullgraph": False}, "seeds": a.seeds, "tolerances": E2E_TOL, "train_steps": TRAIN_STEPS}
  if a.from_json:
    rep = json.loads(a.from_json.read_text()); peaks = rep["hardware"]["peaks"]
    rep["comparison"] = comparison_table(rep["rows"], tg or {"rows": {}}, [tuple(x) for x in rep["items"]], peaks, rep.get("tiny", False))
    rep["markdown"] = markdown(rep["comparison"]); rep["schema_problems"] = validate_report(rep)
    if a.out_json: atomic_write_json(a.out_json, rep)
    print(rep["markdown"]); return 0
  if a.dry_run:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    peaks = peak_table(None)
    analytic = {f"{n}:{d}": analytic_profile(n, d, a.tiny) for n, d in items}
    dr = dry_run(items, a.tiny, tg, a.seeds, None if a.no_compile_smoke else "aot_eager")
    # schema check on synthetic rows (status dry_run -> never valid)
    rows = [make_row({"workload": n, "dtype": d, "mode": m, "status": "dry_run"}, analytic[f"{n}:{d}"], peaks) for n, d in items for m in a.modes]
    rep = {"mode": "dry_run", "tiny": a.tiny, "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "items": items, "hygiene": dict(hygiene, tf32=False),
           "hardware": {**HW, "peaks": peaks}, "analytic": analytic, "dry_run": dr, "rows": rows, "tinygrad_e2e": {k: v for k, v in tg.items() if k != "rows"} if tg else None,
           "comparison": comparison_table(rows, tg or {"rows": {}}, items, peaks, a.tiny), "triton_cc_probe": find_triton_cc(a.triton_cc)}
    rep["markdown"] = markdown(rep["comparison"])
    rep["tinygrad_imported"] = "tinygrad" in sys.modules
    rep["schema_problems"] = validate_report(rep)
    rep["ok"] = all(v.get("ok") for v in dr.values()) and not rep["schema_problems"] and not rep["tinygrad_imported"]
    if a.out_json: atomic_write_json(a.out_json, rep)
    print(json.dumps({k: {f: v.get(f) for f in ("ok", "flops_match", "params_match", "flops_analytic", "reseed_bitexact", "shape_ok", "error") if f in v}
                         | {"compile_smoke": {f: (v.get("compile_smoke") or {}).get(f) for f in ("allclose", "max_abs_diff", "graph_breaks", "error")}} for k, v in dr.items()}
                     | {"schema_problems": rep["schema_problems"], "tinygrad_imported": rep["tinygrad_imported"], "triton_cc": rep["triton_cc_probe"]["cc"], "ok": rep["ok"]}, indent=1))
    return 0 if rep["ok"] else 1
  # ---- GPU run ----
  if os.environ.get("CUDA_VISIBLE_DEVICES") == "": raise SystemExit("GPU benchmark requested but CUDA_VISIBLE_DEVICES='' (use --dry-run)")
  work = Path(a.work_dir or tempfile.mkdtemp(prefix="pt_roofline_", dir="/tmp")); work.mkdir(parents=True, exist_ok=True)
  cc = find_triton_cc(a.triton_cc); raw, rows, cmds, sm = {}, [], [], None
  for name, dt in items:
    prof = analytic_profile(name, dt)
    for mode in a.modes:
      job = {"workload": name, "dtype": dt, "mode": mode, "repeats": a.repeats, "warmup": a.warmup, "seeds": a.seeds, "lock_timeout": a.lock_timeout}
      w, c = run_worker(job, work, f"{name}_{dt}_{mode}", cc["cc"]); cmds.append(c); raw[f"{name}:{dt}:{mode}"] = w
      sm = sm or (w.get("device") or {}).get("sm_count")
      rows.append(make_row(w, prof, peak_table(sm)))
      print(json.dumps({k: rows[-1][k] for k in ("workload", "dtype", "mode", "status", "cold_compile_s", "steady_ms_median", "roofline_pct_boost", "valid")}), flush=True)
  peaks = peak_table(sm)
  rows = [make_row(raw[f"{r['workload']}:{r['dtype']}:{r['mode']}"], analytic_profile(r["workload"], r["dtype"]), peaks) for r in rows]
  comp = comparison_table(rows, tg or {"rows": {}}, items, peaks)
  rep = {"mode": "pytorch_roofline_bench", "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "items": items, "hygiene": hygiene,
         "hardware": {**HW, "peaks": peaks}, "analytic": {f"{n}:{d}": analytic_profile(n, d) for n, d in items}, "rows": rows, "raw": raw,
         "tinygrad_e2e": {k: v for k, v in tg.items() if k != "rows"} if tg else None, "comparison": comp, "markdown": markdown(comp),
         "triton_cc_probe": cc, "commands": cmds, "tinygrad_imported": "tinygrad" in sys.modules}
  rep["schema_problems"] = validate_report(rep)
  if a.out_json: atomic_write_json(a.out_json, rep); a.out_json.with_suffix(".md").write_text(rep["markdown"])
  print(rep["markdown"])
  return 0 if not rep["schema_problems"] else 1

if __name__ == "__main__":
  sys.exit(main())
