#!/usr/bin/env python3
"""Phase-1 multi-family workload generators (Worker 3B). Python stdlib + tinygrad ONLY (run in tinygrad-target/.venv).

Every workload is a deterministic, parameterized *random-weight-free* graph: all weights/activations are `Tensor.empty(...)`
buffers (no checkpoints, no RNG kernels, nothing constant-folds into the AST). `Workload.build()` returns the list of output
Tensors to export/compile; tinygrad's scheduler turns them into kernel ASTs identical to what a realized run would lower
(inputs are buffer PARAMs either way). Forward AND backward (autograd) graphs are included for kernel diversity.

Families (6), designed for strict OOD family splits:
  in-distribution (train/val): resnet, gpt2, qwen
  held-out OOD (test only)   : llama, whisper, moe_synth

Shapes are chosen so that every single tensor in a workload stays well under the 256 MiB per-kernel working-set ceiling enforced
by capture.py (`--max-buf-bytes`); large real-model dims (Llama-70B, vocab heads) use tensor-parallel / vocab-chunk slices.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Callable

TRAIN_FAMILIES = ("resnet", "gpt2", "qwen")
OOD_FAMILIES = ("llama", "whisper", "moe_synth")
FAMILIES = TRAIN_FAMILIES + OOD_FAMILIES
SPLIT_ROLE = {**{f: "train_val" for f in TRAIN_FAMILIES}, **{f: "ood_test" for f in OOD_FAMILIES}}
# relative per-family quota weights (sum = 1): resnet/gpt2/qwen ~450, llama ~310, whisper ~280, moe_synth ~310 at total=2250
FAMILY_WEIGHTS = {"resnet": 0.20, "gpt2": 0.20, "qwen": 0.20, "llama": 0.138, "whisper": 0.124, "moe_synth": 0.138}
DT_BYTES = {"fp32": 4, "fp16": 2, "bf16": 2}
MiB = 1 << 20
DESIGN_CAP = 192 * MiB   # generator-side guard on the largest single tensor of any workload (capture enforces the real cap)


@dataclass(frozen=True)
class Workload:
  family: str
  name: str
  dtype: str
  kind: str                       # e.g. "fwd", "bwd", "decode", "prefill"
  build: Callable[[], list] = field(compare=False, repr=False)
  meta: tuple = ()                # ((key, value), ...) hashable shape/config metadata


def _dt(name):
  from tinygrad import dtypes
  return {"fp32": dtypes.float32, "fp16": dtypes.float16, "bf16": dtypes.bfloat16}[name]


def _E(*shape, dt, grad=False):
  from tinygrad import Tensor
  return Tensor.empty(*shape, dtype=_dt(dt) if isinstance(dt, str) else dt)   # `grad` marks params for _grads (documentation)


def _fits(dt: str, *shapes) -> bool:
  return all(math.prod(s) * DT_BYTES[dt] <= DESIGN_CAP for s in shapes)


def _grads(loss, params) -> list:
  return list(loss.gradient(*params))   # explicit autograd wrt the listed params only


def _loss(t):
  return t.float().square().mean()


# ======================================================================================================================
# shared building blocks

def _layernorm(x, g, b, axis=-1, eps=1e-5): return x.layernorm(axis=axis, eps=eps) * g + b

def _rmsnorm(x, g, eps=1e-6):
  xf = x.float()
  return (xf * (xf.square().mean(-1, keepdim=True) + eps).rsqrt()).cast(x.dtype) * g

def _rope_half(x, cos, sin):          # HF / Qwen "rotate_half" RoPE; x: (B, H, T, hd), cos/sin: (T, hd)
  from tinygrad import Tensor
  x1, x2 = x.chunk(2, dim=-1)
  return x * cos + Tensor.cat(-x2, x1, dim=-1) * sin

def _rope_interleaved(x, cos, sin):   # Meta-Llama complex-pair RoPE; x: (B, H, T, hd), cos/sin: (T, hd//2)
  B, H, T, hd = x.shape
  xr = x.reshape(B, H, T, hd // 2, 2)
  a, b = xr[..., 0], xr[..., 1]
  return (a * cos - b * sin).unsqueeze(-1).cat((a * sin + b * cos).unsqueeze(-1), dim=-1).reshape(B, H, T, hd)

def _gqa_expand(k, nh):               # (B, nkv, S, hd) -> (B, nh, S, hd)
  B, nkv, S, hd = k.shape
  return k.reshape(B, nkv, 1, S, hd).expand(B, nkv, nh // nkv, S, hd).reshape(B, nh, S, hd)

def _attn(q, k, v, causal=False, scale=None):
  return q.scaled_dot_product_attention(k, v, is_causal=causal) if scale is None else \
         ((q @ k.transpose(-2, -1)) * scale).softmax(-1) @ v


# ======================================================================================================================
# 1. resnet (ResNet-50/101 + ConvNeXt-S/B building blocks)

def _resnet(rng: random.Random) -> list[Workload]:
  W: list[Workload] = []
  Bs, HWs, Cs = (1, 4, 16, 32, 64), (7, 14, 28, 56, 112, 224), (32, 64, 96, 128, 192, 256, 384, 512, 768, 1024)
  dts = ("fp32", "fp16", "bf16")

  def bn_eval(x, c, dt):
    g, b, m, iv = _E(c, dt=dt), _E(c, dt=dt), _E(c, dt=dt), _E(c, dt=dt)
    return x.batchnorm(g, b, m, iv)

  def bn_train(x, g, b):
    m = x.mean((0, 2, 3), keepdim=True); v = (x - m).square().mean((0, 2, 3), keepdim=True)
    return (x - m) * (v + 1e-5).rsqrt() * g.reshape(1, -1, 1, 1) + b.reshape(1, -1, 1, 1)

  def act(x, a): return {"relu": x.relu, "gelu": x.gelu, "silu": x.silu}[a]()

  def pick_bhw(C, dt, min_hw=7, max_bytes=96 * MiB):
    for _ in range(64):
      B, HW = rng.choice(Bs), rng.choice(HWs)
      if HW >= min_hw and B * C * HW * HW * DT_BYTES[dt] <= max_bytes: return B, HW
    return 1, min_hw

  # (a) conv-norm-act units over the full kernel/stride/group grid
  convs = [(1, 1, 1), (3, 1, 1), (3, 2, 1), (5, 1, 1), (7, 1, 1), (1, 2, 1), (3, 1, 0), (7, 1, 0), (5, 2, 0)]  # (k, stride, groups: 0=dw)
  for i in range(48):
    k, s, g = convs[i % len(convs)]
    dt = dts[i % 3]
    C = rng.choice(Cs); Co = C if g == 0 else rng.choice(Cs)
    B, HW = pick_bhw(max(C, Co), dt)
    a, norm = ("relu", "gelu", "silu")[i % 3], ("bn", "gn", "ln")[(i // 3) % 3]
    def build(C=C, Co=Co, B=B, HW=HW, k=k, s=s, g=g, dt=dt, a=a, norm=norm):
      x = _E(B, C, HW, HW, dt=dt)
      w = _E(Co, 1 if g == 0 else C, k, k, dt=dt)
      y = x.conv2d(w, groups=C if g == 0 else 1, stride=s, padding=k // 2)
      if norm == "bn": y = bn_eval(y, Co, dt)
      elif norm == "gn":
        G = 32 if Co % 32 == 0 else 8
        y = y.reshape(B, G, -1).layernorm(eps=1e-5).reshape(y.shape) * _E(1, Co, 1, 1, dt=dt) + _E(1, Co, 1, 1, dt=dt)
      else: y = y.permute(0, 2, 3, 1).layernorm().permute(0, 3, 1, 2) * _E(1, Co, 1, 1, dt=dt)
      return [act(y, a)]
    W.append(Workload("resnet", f"conv{k}x{k}s{s}{'dw' if g == 0 else ''}_{norm}_{a}_b{B}_c{C}-{Co}_hw{HW}_{dt}", dt, "fwd", build))

  # (b) ResNet-50/101 bottleneck blocks (1x1 -> 3x3(stride) -> 1x1 + projection shortcut, BN, ReLU)
  for i in range(24):
    dt = dts[i % 3]; mid = rng.choice((64, 128, 256, 512)); s = (1, 2)[i % 2]
    cin = mid * 4 if s == 1 else mid * 2
    B, HW = pick_bhw(mid * 4, dt, max_bytes=64 * MiB)
    def build(mid=mid, s=s, cin=cin, B=B, HW=HW, dt=dt):
      x = _E(B, cin, HW, HW, dt=dt)
      o = bn_eval(x.conv2d(_E(mid, cin, 1, 1, dt=dt)), mid, dt).relu()
      o = bn_eval(o.conv2d(_E(mid, mid, 3, 3, dt=dt), stride=s, padding=1), mid, dt).relu()
      o = bn_eval(o.conv2d(_E(mid * 4, mid, 1, 1, dt=dt)), mid * 4, dt)
      sc = x if (s == 1 and cin == mid * 4) else bn_eval(x.conv2d(_E(mid * 4, cin, 1, 1, dt=dt), stride=s), mid * 4, dt)
      return [(o + sc).relu()]
    W.append(Workload("resnet", f"bottleneck_m{mid}_s{s}_b{B}_hw{HW}_{dt}", dt, "fwd", build))

  # (c) ConvNeXt-S/B blocks (dw7x7 -> LN(channels-last) -> 4C Linear -> GELU -> C Linear -> layer-scale + residual)
  for i in range(18):
    dt = dts[i % 3]; C = rng.choice((96, 128, 192, 256, 384, 512, 768, 1024))
    B, HW = pick_bhw(4 * C, dt, max_bytes=96 * MiB)
    def build(C=C, B=B, HW=HW, dt=dt):
      x = _E(B, C, HW, HW, dt=dt)
      h = x.conv2d(_E(C, 1, 7, 7, dt=dt), _E(C, dt=dt), groups=C, padding=3).permute(0, 2, 3, 1)
      h = _layernorm(h, _E(C, dt=dt), _E(C, dt=dt), eps=1e-6)
      h = (h @ _E(C, 4 * C, dt=dt) + _E(4 * C, dt=dt)).gelu() @ _E(4 * C, C, dt=dt) + _E(C, dt=dt)
      return [x + (h * _E(C, dt=dt)).permute(0, 3, 1, 2)]
    W.append(Workload("resnet", f"convnext_c{C}_b{B}_hw{HW}_{dt}", dt, "fwd", build))

  # (d) stem: 7x7/2 conv + BN + ReLU + 3x3/2 maxpool ; (e) SE ; (f) head: global pool + FC + log_softmax ; (g) avgpool downsample
  for i in range(10):
    dt = dts[i % 3]; Co = rng.choice((32, 64, 96)); B = rng.choice((1, 4, 16)); HW = rng.choice((112, 224))
    if B * Co * (HW // 2) ** 2 * DT_BYTES[dt] > 96 * MiB: B = 1
    def build(Co=Co, B=B, HW=HW, dt=dt):
      x = _E(B, 3, HW, HW, dt=dt)
      return [bn_eval(x.conv2d(_E(Co, 3, 7, 7, dt=dt), stride=2, padding=3), Co, dt).relu().max_pool2d(kernel_size=(3, 3), stride=2, padding=1)]
    W.append(Workload("resnet", f"stem_c{Co}_b{B}_hw{HW}_{dt}", dt, "fwd", build))
  for i in range(12):
    dt = dts[i % 3]; C = rng.choice(Cs); B, HW = pick_bhw(C, dt)
    def build(C=C, B=B, HW=HW, dt=dt):
      x = _E(B, C, HW, HW, dt=dt); r = max(8, C // 16)
      s = (x.mean((2, 3)) @ _E(C, r, dt=dt) + _E(r, dt=dt)).relu() @ _E(r, C, dt=dt) + _E(C, dt=dt)
      return [(x * s.sigmoid().reshape(B, C, 1, 1) + _E(B, C, HW, HW, dt=dt)).relu()]
    W.append(Workload("resnet", f"se_c{C}_b{B}_hw{HW}_{dt}", dt, "fwd", build))
  for i in range(9):
    dt = dts[i % 3]; C = rng.choice((512, 768, 1024, 2048)); B = rng.choice(Bs); HW = rng.choice((7, 14))
    def build(C=C, B=B, HW=HW, dt=dt):
      x = _E(B, C, HW, HW, dt=dt)
      return [(x.mean((2, 3)) @ _E(C, 1000, dt=dt) + _E(1000, dt=dt)).log_softmax(-1)]
    W.append(Workload("resnet", f"head_c{C}_b{B}_hw{HW}_{dt}", dt, "fwd", build))
  for i in range(9):
    dt = dts[i % 3]; C = rng.choice(Cs); B, HW = pick_bhw(C, dt, min_hw=14)
    pool = ("avg", "max")[i % 2]
    def build(C=C, B=B, HW=HW, dt=dt, pool=pool):
      x = _E(B, C, HW, HW, dt=dt)
      p = x.avg_pool2d((2, 2)) if pool == "avg" else x.max_pool2d((3, 3), stride=2, padding=1)
      return [p.conv2d(_E(2 * C, C, 1, 1, dt=dt))]
    W.append(Workload("resnet", f"{pool}pool_down_c{C}_b{B}_hw{HW}_{dt}", dt, "fwd", build))

  # (h) backward: conv3x3 + train-mode BN + ReLU (+ residual), grads wrt input/weight/gamma/beta
  for i in range(18):
    dt = dts[i % 3]; C = rng.choice((32, 64, 96, 128, 192, 256)); B, HW = pick_bhw(C, dt, max_bytes=32 * MiB)
    k = (3, 1, 3, 7)[i % 4]; g = 0 if k == 7 else 1
    def build(C=C, B=B, HW=HW, dt=dt, k=k, g=g):
      x, w = _E(B, C, HW, HW, dt=dt, grad=True), _E(C, 1 if g == 0 else C, k, k, dt=dt, grad=True)
      gm, bt = _E(C, dt=dt, grad=True), _E(C, dt=dt, grad=True)
      y = bn_train(x.conv2d(w, groups=C if g == 0 else 1, padding=k // 2), gm, bt).relu() + x
      return _grads(_loss(y), [x, w, gm, bt])
    W.append(Workload("resnet", f"bwd_conv{k}{'dw' if g == 0 else ''}_bn_relu_c{C}_b{B}_hw{HW}_{dt}", dt, "bwd", build))
  return W


# ======================================================================================================================
# 2. gpt2 (Small/Medium/Large/XL)

GPT2 = {"small": (768, 12), "medium": (1024, 16), "large": (1280, 20), "xl": (1600, 25)}

def _gpt2(rng: random.Random) -> list[Workload]:
  W: list[Workload] = []
  Ts, dts = (64, 128, 256, 512, 1024, 2048), ("fp32", "fp16", "bf16")
  sizes = list(GPT2)

  def block_parts(B, T, D, H, dt, fused, parts):
    hd = D // H
    x = _E(B, T, D, dt=dt)
    outs = []
    if "attn" in parts:
      h = _layernorm(x, _E(D, dt=dt), _E(D, dt=dt))
      if fused:
        qkv = h @ _E(D, 3 * D, dt=dt) + _E(3 * D, dt=dt)
        q, k, v = [t.reshape(B, T, H, hd).transpose(1, 2) for t in qkv.chunk(3, dim=-1)]
      else:
        q, k, v = [(h @ _E(D, D, dt=dt) + _E(D, dt=dt)).reshape(B, T, H, hd).transpose(1, 2) for _ in range(3)]
      y = _attn(q, k, v, causal=True).transpose(1, 2).reshape(B, T, D) @ _E(D, D, dt=dt) + _E(D, dt=dt)
      x = x + y
      outs.append(x)
    if "mlp" in parts:
      x = x + ((_layernorm(x, _E(D, dt=dt), _E(D, dt=dt)) @ _E(D, 4 * D, dt=dt) + _E(4 * D, dt=dt)).gelu() @ _E(4 * D, D, dt=dt) + _E(D, dt=dt))
      outs = [x]
    return outs

  # (a) prefill attention sub-blocks and MLP sub-blocks
  for i in range(40):
    size = sizes[i % 4]; D, H = GPT2[size]; dt = dts[(i // 4) % 3]; T = Ts[i % 6] if i % 7 else rng.choice(Ts)
    part = ("attn", "mlp")[i % 2]; fused = (i // 2) % 2 == 0
    B = rng.choice((1, 2, 4, 8))
    while B > 1 and not _fits(dt, (B, H, T, T), (B, T, 4 * D)): B //= 2
    if not _fits(dt, (B, H, T, T)): T = 1024
    def build(B=B, T=T, D=D, H=H, dt=dt, fused=fused, part=part): return block_parts(B, T, D, H, dt, fused, (part,))
    W.append(Workload("gpt2", f"{part}{'_fusedqkv' if fused and part == 'attn' else ''}_{size}_b{B}_T{T}_{dt}", dt, "prefill", build))

  # (b) decode: T=1 query against a KV cache of length S (matvec attention) + MLP matvecs
  for i in range(18):
    size = sizes[i % 4]; D, H = GPT2[size]; dt = dts[i % 3]; S = rng.choice((128, 256, 512, 1024, 2048)); B = rng.choice((1, 4, 16, 32))
    def build(B=B, S=S, D=D, H=H, dt=dt):
      hd = D // H
      x = _E(B, 1, D, dt=dt)
      h = _layernorm(x, _E(D, dt=dt), _E(D, dt=dt)) @ _E(D, 3 * D, dt=dt) + _E(3 * D, dt=dt)
      q = h[..., :D].reshape(B, 1, H, hd).transpose(1, 2)
      kc, vc = _E(B, H, S, hd, dt=dt), _E(B, H, S, hd, dt=dt)
      y = _attn(q, kc, vc, scale=1 / math.sqrt(hd)).transpose(1, 2).reshape(B, 1, D) @ _E(D, D, dt=dt)
      x = x + y
      return [x + (_layernorm(x, _E(D, dt=dt), _E(D, dt=dt)) @ _E(D, 4 * D, dt=dt)).gelu() @ _E(4 * D, D, dt=dt)]
    W.append(Workload("gpt2", f"decode_{size}_b{B}_S{S}_{dt}", dt, "decode", build))

  # (c) LM head over vocab chunks + softmax / cross-entropy (vocab 50257 split into chunks)
  for i in range(16):
    size = sizes[i % 4]; D, _ = GPT2[size]; dt = dts[i % 3]
    Vc = rng.choice((4096, 8192, 12565, 16384, 25129)); N = rng.choice((64, 256, 512, 1024, 2048))
    while not _fits(dt, (N, Vc), (Vc, D)): N //= 2
    loss = i % 2 == 0
    def build(D=D, Vc=Vc, N=N, dt=dt, loss=loss):
      from tinygrad import Tensor, dtypes
      x = _layernorm(_E(N, D, dt=dt), _E(D, dt=dt), _E(D, dt=dt))
      logits = x @ _E(Vc, D, dt=dt).T
      if not loss: return [logits.softmax(-1)]
      return [logits.float().sparse_categorical_crossentropy(Tensor.empty(N, dtype=dtypes.int32))]
    W.append(Workload("gpt2", f"lmhead{'_xent' if loss else '_softmax'}_{size}_N{N}_V{Vc}_{dt}", dt, "fwd", build))

  # (d) embeddings (token gather + position add) and standalone fused residual+LN
  for i in range(8):
    size = sizes[i % 4]; D, _ = GPT2[size]; dt = dts[i % 3]; T = rng.choice(Ts); B = rng.choice((1, 4, 8))
    def build(D=D, T=T, B=B, dt=dt):
      from tinygrad import Tensor, dtypes
      tok = Tensor.empty(B, T, dtype=dtypes.int32)
      x = _E(8192, D, dt=dt)[tok] + _E(T, D, dt=dt)
      return [_layernorm(x + _E(B, T, D, dt=dt), _E(D, dt=dt), _E(D, dt=dt))]
    W.append(Workload("gpt2", f"embed_ln_{size}_b{B}_T{T}_{dt}", dt, "fwd", build))

  # (e) backward: attention / MLP / LN grads at training shapes
  for i in range(16):
    size = sizes[i % 4]; D, H = GPT2[size]; dt = dts[i % 3]; T = rng.choice((64, 128, 256, 512)); B = rng.choice((1, 2, 4))
    part = ("attn", "mlp")[i % 2]
    def build(B=B, T=T, D=D, H=H, dt=dt, part=part):
      hd = D // H
      x = _E(B, T, D, dt=dt, grad=True)
      g, b = _E(D, dt=dt, grad=True), _E(D, dt=dt, grad=True)
      h = _layernorm(x, g, b)
      if part == "attn":
        wq = _E(D, 3 * D, dt=dt, grad=True)
        q, k, v = [t.reshape(B, T, H, hd).transpose(1, 2) for t in (h @ wq).chunk(3, dim=-1)]
        y = _attn(q, k, v, causal=True).transpose(1, 2).reshape(B, T, D)
        ps = [x, g, b, wq]
      else:
        w1, w2 = _E(D, 4 * D, dt=dt, grad=True), _E(4 * D, D, dt=dt, grad=True)
        y = (h @ w1).gelu() @ w2
        ps = [x, g, b, w1, w2]
      return _grads(_loss(x + y), ps)
    W.append(Workload("gpt2", f"bwd_{part}_{size}_b{B}_T{T}_{dt}", dt, "bwd", build))
  return W


# ======================================================================================================================
# 3. qwen (Qwen-2.5 / Qwen-3): RMSNorm, GQA, rotate-half RoPE, SwiGLU; qwen3 adds per-head q/k RMSNorm

QWEN = {  # name: (D, n_heads, n_kv, head_dim, intermediate, qk_norm, qkv_bias)
  "q2.5-1.5b": (1536, 12, 2, 128, 8960, False, True), "q2.5-3b": (2048, 16, 2, 128, 11008, False, True),
  "q3-1.7b": (2048, 16, 8, 128, 6144, True, False), "q2.5-7b": (3584, 28, 4, 128, 18944, False, True),
  "q3-d3072": (3072, 24, 8, 128, 9728, True, False), "q3-8b": (4096, 32, 8, 128, 12288, True, False),
}

def _rope_tables(T, hd, theta, dt, interleaved=False, offset=0):
  return _E(T, hd // 2 if interleaved else hd, dt=dt), _E(T, hd // 2 if interleaved else hd, dt=dt)


def _gqa_attn_block(fam, B, T, D, nh, nkv, hd, dt, qk_norm, bias, rope, S=None):
  """RMSNorm -> q/k/v proj (GQA) -> [q/k norm] -> RoPE -> attention (causal prefill, or decode vs KV cache) -> o_proj + residual."""
  x = _E(B, T, D, dt=dt)
  h = _rmsnorm(x, _E(D, dt=dt))
  q = h @ _E(D, nh * hd, dt=dt); k = h @ _E(D, nkv * hd, dt=dt); v = h @ _E(D, nkv * hd, dt=dt)
  if bias: q, k, v = q + _E(nh * hd, dt=dt), k + _E(nkv * hd, dt=dt), v + _E(nkv * hd, dt=dt)
  q, k, v = q.reshape(B, T, nh, hd), k.reshape(B, T, nkv, hd), v.reshape(B, T, nkv, hd)
  if qk_norm: q, k = _rmsnorm(q, _E(hd, dt=dt)), _rmsnorm(k, _E(hd, dt=dt))
  q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
  cos, sin = _rope_tables(T, hd, 0, dt, interleaved=rope is _rope_interleaved)
  q, k = rope(q, cos, sin), rope(k, cos, sin)
  if S is None:
    a = _attn(q, _gqa_expand(k, nh), _gqa_expand(v, nh), causal=True)
  else:  # decode / chunked prefill against a KV cache of length S (new k/v concatenated)
    kc, vc = _E(B, nkv, S, hd, dt=dt).cat(k, dim=2), _E(B, nkv, S, hd, dt=dt).cat(v, dim=2)
    a = _attn(q, _gqa_expand(kc, nh), _gqa_expand(vc, nh), scale=1 / math.sqrt(hd))
  return [x + a.transpose(1, 2).reshape(B, T, nh * hd) @ _E(nh * hd, D, dt=dt)]


def _swiglu_block(B, T, D, I, dt):
  x = _E(B, T, D, dt=dt)
  h = _rmsnorm(x, _E(D, dt=dt))
  return [x + ((h @ _E(D, I, dt=dt)).silu() * (h @ _E(D, I, dt=dt))) @ _E(I, D, dt=dt)]


def _qwen(rng: random.Random) -> list[Workload]:
  W: list[Workload] = []
  Ts, dts, names = (1, 32, 128, 512, 1024), ("bf16", "fp16", "fp32"), list(QWEN)
  for i in range(30):   # attention: prefill (T>1) or decode (T=1 vs KV cache)
    n = names[i % len(names)]; D, nh, nkv, hd, I, qkn, bias = QWEN[n]; dt = dts[(i // 6) % 3]; T = Ts[i % 5]
    B = rng.choice((1, 2, 4, 8)) if T >= 128 else rng.choice((1, 4, 16))
    while B > 1 and not _fits(dt, (B, nh, T, T), (B, T, D)): B //= 2
    S = rng.choice((256, 1024, 2048)) if T <= 32 else None
    def build(B=B, T=T, D=D, nh=nh, nkv=nkv, hd=hd, dt=dt, qkn=qkn, bias=bias, S=S):
      return _gqa_attn_block("qwen", B, T, D, nh, nkv, hd, dt, qkn, bias, _rope_half, S)
    W.append(Workload("qwen", f"attn_{n}_b{B}_T{T}{f'_S{S}' if S else ''}_{dt}", dt, "decode" if S else "prefill", build))
  for i in range(24):   # SwiGLU MLP (TP slices for fp32 big intermediates)
    n = names[i % len(names)]; D, _, _, _, I, _, _ = QWEN[n]; dt = dts[(i // 6) % 3]; T = Ts[i % 5]
    tp = 1
    while not _fits(dt, (D, I // tp)): tp *= 2
    B = rng.choice((1, 2, 4)) if T >= 128 else rng.choice((1, 8, 32))
    while B > 1 and not _fits(dt, (B, T, I // tp)): B //= 2
    def build(B=B, T=T, D=D, I=I // tp, dt=dt): return _swiglu_block(B, T, D, I, dt)
    W.append(Workload("qwen", f"swiglu_{n}_tp{tp}_b{B}_T{T}_{dt}", dt, "fwd", build))
  for i in range(10):   # standalone RMSNorm + RoPE application (memory-bound elementwise)
    n = names[i % len(names)]; D, nh, nkv, hd, *_ = QWEN[n]; dt = dts[i % 3]; T = rng.choice((128, 512, 1024)); B = rng.choice((1, 2, 4))
    def build(B=B, T=T, D=D, nh=nh, hd=hd, dt=dt):
      x = _rmsnorm(_E(B, T, D, dt=dt) + _E(B, T, D, dt=dt), _E(D, dt=dt))
      cos, sin = _rope_tables(T, hd, 0, dt)
      return [x, _rope_half(_E(B, T, nh, hd, dt=dt).transpose(1, 2), cos, sin)]
    W.append(Workload("qwen", f"rmsnorm_rope_{n}_b{B}_T{T}_{dt}", dt, "fwd", build))
  for i in range(8):    # LM head chunk (vocab 151936 -> chunks) + log-softmax
    n = names[i % len(names)]; D = QWEN[n][0]; dt = dts[i % 3]; Vc = rng.choice((4096, 9496, 18992)); N = rng.choice((32, 128, 512))
    while not _fits(dt, (Vc, D), (N, Vc)): Vc //= 2
    def build(D=D, Vc=Vc, N=N, dt=dt): return [(_rmsnorm(_E(N, D, dt=dt), _E(D, dt=dt)) @ _E(D, Vc, dt=dt)).float().log_softmax(-1)]
    W.append(Workload("qwen", f"lmhead_{n}_N{N}_V{Vc}_{dt}", dt, "fwd", build))
  for i in range(12):   # backward: SwiGLU + RMSNorm grads, GQA attention grads (training shapes, TP slices)
    n = names[i % len(names)]; D, nh, nkv, hd, I, _, _ = QWEN[n]; dt = dts[i % 3]; T = rng.choice((64, 128, 256)); part = ("mlp", "attn")[i % 2]
    tp = 4 if D >= 3072 else 2
    def build(B=1, T=T, D=D, nh=nh, nkv=nkv, hd=hd, I=I // tp, dt=dt, part=part):
      x, g = _E(B, T, D, dt=dt, grad=True), _E(D, dt=dt, grad=True)
      h = _rmsnorm(x, g)
      if part == "mlp":
        wg, wu, wd = _E(D, I, dt=dt, grad=True), _E(D, I, dt=dt, grad=True), _E(I, D, dt=dt, grad=True)
        return _grads(_loss(x + ((h @ wg).silu() * (h @ wu)) @ wd), [x, g, wg, wu, wd])
      wq, wk = _E(D, nh * hd, dt=dt, grad=True), _E(D, nkv * hd, dt=dt, grad=True)
      q, k = (h @ wq).reshape(B, T, nh, hd).transpose(1, 2), (h @ wk).reshape(B, T, nkv, hd).transpose(1, 2)
      cos, sin = _rope_tables(T, hd, 0, dt)
      q, k = _rope_half(q, cos, sin), _rope_half(k, cos, sin)
      a = _attn(q, _gqa_expand(k, nh), _gqa_expand(k, nh), causal=True)
      return _grads(_loss(a), [x, g, wq, wk])
    W.append(Workload("qwen", f"bwd_{part}_{n}_tp{tp}_T{T}_{dt}", dt, "bwd", build))
  return W


# ======================================================================================================================
# 4. llama (Llama-3 8B / 70B) — OOD. Meta interleaved (complex-pair) RoPE, theta 5e5, GQA 32/8 and 64/8, TP slices for 70B.

LLAMA = {"8b": (4096, 32, 8, 128, 14336), "70b": (8192, 64, 8, 128, 28672)}

def _llama(rng: random.Random) -> list[Workload]:
  W: list[Workload] = []
  dts, Ts = ("bf16", "fp16", "fp32"), (1, 128, 512, 1024)
  cfgs = [("8b", 1), ("8b", 2), ("70b", 4), ("70b", 8)]   # (model, tensor-parallel degree)
  for i in range(32):
    m, tp = cfgs[i % 4]; D, nh, nkv, hd, I = LLAMA[m]; dt = dts[(i // 4) % 3]; T = Ts[(i + i // 4) % 4]
    nh_s, nkv_s = nh // tp, max(1, nkv // tp)
    B = rng.choice((1, 4, 8, 16, 32)) if T == 1 else rng.choice((1, 2, 4))
    while B > 1 and not _fits(dt, (B, nh_s, T, T), (B, T, D)): B //= 2
    S = rng.choice((512, 2048, 4096, 8192)) if T == 1 else None
    def build(B=B, T=T, D=D, nh=nh_s, nkv=nkv_s, hd=hd, dt=dt, S=S):
      return _gqa_attn_block("llama", B, T, D, nh, nkv, hd, dt, False, False, _rope_interleaved, S)
    W.append(Workload("llama", f"attn_{m}_tp{tp}_b{B}_T{T}{f'_S{S}' if S else ''}_{dt}", dt, "decode" if S else "prefill", build))
  for i in range(24):
    m, tp = cfgs[i % 4]; D, _, _, _, I = LLAMA[m]; dt = dts[(i // 4) % 3]; T = Ts[(i + i // 4) % 4]
    while not _fits(dt, (D, I // tp)): tp *= 2
    B = rng.choice((1, 8, 32)) if T == 1 else rng.choice((1, 2))
    while B > 1 and not _fits(dt, (B, T, I // tp)): B //= 2
    def build(B=B, T=T, D=D, I=I // tp, dt=dt): return _swiglu_block(B, T, D, I, dt)
    W.append(Workload("llama", f"swiglu_{m}_tp{tp}_b{B}_T{T}_{dt}", dt, "decode" if T == 1 else "prefill", build))
  for i in range(12):  # memory-bound elementwise / norm: interleaved RoPE apply, residual+RMSNorm, fused SiLU*up, KV-cache cast
    m, tp = cfgs[i % 4]; D, nh, nkv, hd, I = LLAMA[m]; dt = dts[i % 3]; T = rng.choice((128, 512, 1024)); B = rng.choice((1, 2, 4))
    op = ("rope", "res_rms", "silu_mul", "kv_cast")[i % 4]
    def build(B=B, T=T, D=D, nh=nh // tp, nkv=max(1, nkv // tp), hd=hd, I=I // (tp * 2), dt=dt, op=op):
      if op == "rope":
        cos, sin = _rope_tables(T, hd, 0, dt, interleaved=True)
        return [_rope_interleaved(_E(B, T, nh, hd, dt=dt).transpose(1, 2), cos, sin)]
      if op == "res_rms":
        x = _E(B, T, D, dt=dt) + _E(B, T, D, dt=dt)
        return [x, _rmsnorm(x, _E(D, dt=dt))]
      if op == "silu_mul": return [_E(B, T, I, dt=dt).silu() * _E(B, T, I, dt=dt)]
      return [(_E(B, T, nkv, hd, dt=dt).transpose(1, 2).float() * 0.5).cast(_dt(dt)) + _E(B, nkv, T, hd, dt=dt)]
    W.append(Workload("llama", f"ew_{op}_{m}_tp{tp}_b{B}_T{T}_{dt}", dt, "fwd", build))
  for i in range(8):   # LM head chunk (vocab 128256) + sampling-style softmax / argmax
    m = ("8b", "70b")[i % 2]; D = LLAMA[m][0]; dt = dts[i % 3]; Vc = rng.choice((4008, 8016, 16032)); N = rng.choice((1, 8, 64, 256))
    while not _fits(dt, (Vc, D)): Vc //= 2
    def build(D=D, Vc=Vc, N=N, dt=dt):
      lg = _rmsnorm(_E(N, D, dt=dt), _E(D, dt=dt)) @ _E(D, Vc, dt=dt)
      return [(lg.float() / 0.7).softmax(-1), lg.argmax(-1)]
    W.append(Workload("llama", f"lmhead_{m}_N{N}_V{Vc}_{dt}", dt, "fwd", build))
  for i in range(6):   # backward (LoRA-style fine-tune shapes): RMSNorm + SwiGLU slice grads
    m, tp = cfgs[i % 4]; D, _, _, _, I = LLAMA[m]; dt = dts[i % 3]; T = rng.choice((128, 256))
    tp = max(tp, 4)
    def build(T=T, D=D, I=I // tp, dt=dt):
      x, g = _E(1, T, D, dt=dt, grad=True), _E(D, dt=dt, grad=True)
      wg, wu = _E(D, I, dt=dt, grad=True), _E(D, I, dt=dt, grad=True)
      h = _rmsnorm(x, g)
      return _grads(_loss((h @ wg).silu() * (h @ wu)), [x, g, wg, wu])
    W.append(Workload("llama", f"bwd_swiglu_{m}_tp{tp}_T{T}_{dt}", dt, "bwd", build))
  return W


# ======================================================================================================================
# 5. whisper (Small / Medium / Large-v3) — OOD. Conv1d frontend, encoder self-attn, decoder causal self-attn + cross-attn.

WHISPER = {"small": (768, 12, 80), "medium": (1024, 16, 80), "large-v3": (1280, 20, 128)}

def _whisper(rng: random.Random) -> list[Workload]:
  W: list[Workload] = []
  dts, names = ("fp16", "fp32", "bf16"), list(WHISPER)
  for i in range(15):   # audio frontend: conv1d(mel->D,k3,s1)+GELU, conv1d(D->D,k3,s2)+GELU, + sinusoidal pos-emb
    n = names[i % 3]; D, H, mel = WHISPER[n]; dt = dts[(i // 3) % 3]; Ta = (750, 1500, 3000)[(i + i // 3) % 3]; B = rng.choice((1, 2, 4, 8))
    while B > 1 and not _fits(dt, (B, D, Ta)): B //= 2
    def build(B=B, D=D, mel=mel, Ta=Ta, dt=dt):
      x = _E(B, mel, Ta, dt=dt)
      h = x.conv2d(_E(D, mel, 3, dt=dt), _E(D, dt=dt), padding=1).gelu()
      h = h.conv2d(_E(D, D, 3, dt=dt), _E(D, dt=dt), stride=2, padding=1).gelu()
      return [h.permute(0, 2, 1) + _E(h.shape[2], D, dt=dt)]
    W.append(Workload("whisper", f"frontend_{n}_b{B}_Ta{Ta}_{dt}", dt, "fwd", build))
  for i in range(18):   # encoder block halves: LN -> bidirectional self-attn (+bias) ; LN -> GELU MLP
    n = names[i % 3]; D, H, _ = WHISPER[n]; dt = dts[(i // 3) % 3]; Te = (750, 1500)[(i // 2) % 2]; part = ("attn", "mlp")[i % 2]
    B = rng.choice((1, 2, 4))
    while B > 1 and not _fits(dt, (B, H, Te, Te), (B, Te, 4 * D)): B //= 2
    def build(B=B, Te=Te, D=D, H=H, dt=dt, part=part):
      hd = D // H
      x = _E(B, Te, D, dt=dt)
      h = _layernorm(x, _E(D, dt=dt), _E(D, dt=dt))
      if part == "mlp": return [x + (h @ _E(D, 4 * D, dt=dt) + _E(4 * D, dt=dt)).gelu() @ _E(4 * D, D, dt=dt) + _E(D, dt=dt)]
      q = (h @ _E(D, D, dt=dt) + _E(D, dt=dt)).reshape(B, Te, H, hd).transpose(1, 2)
      k = (h @ _E(D, D, dt=dt)).reshape(B, Te, H, hd).transpose(1, 2)     # whisper k_proj has no bias
      v = (h @ _E(D, D, dt=dt) + _E(D, dt=dt)).reshape(B, Te, H, hd).transpose(1, 2)
      return [x + _attn(q, k, v).transpose(1, 2).reshape(B, Te, D) @ _E(D, D, dt=dt) + _E(D, dt=dt)]
    W.append(Workload("whisper", f"enc_{part}_{n}_b{B}_Te{Te}_{dt}", dt, "fwd", build))
  for i in range(24):   # decoder: causal self-attn (T_dec) / cross-attn (T_dec x T_enc) against encoder K/V
    n = names[i % 3]; D, H, _ = WHISPER[n]; dt = dts[(i // 3) % 3]; Td = (1, 32, 128, 448)[i % 4]; Te = (750, 1500)[(i // 4) % 2]
    part = ("cross", "self")[(i // 2) % 2] if Td > 1 else "cross"
    B = rng.choice((1, 4, 8)) if Td <= 32 else rng.choice((1, 2))
    while B > 1 and not _fits(dt, (B, H, Td, Te)): B //= 2
    def build(B=B, Td=Td, Te=Te, D=D, H=H, dt=dt, part=part):
      hd = D // H
      x = _E(B, Td, D, dt=dt)
      h = _layernorm(x, _E(D, dt=dt), _E(D, dt=dt))
      q = (h @ _E(D, D, dt=dt) + _E(D, dt=dt)).reshape(B, Td, H, hd).transpose(1, 2)
      if part == "cross":
        enc = _E(B, Te, D, dt=dt)
        k = (enc @ _E(D, D, dt=dt)).reshape(B, Te, H, hd).transpose(1, 2)
        v = (enc @ _E(D, D, dt=dt) + _E(D, dt=dt)).reshape(B, Te, H, hd).transpose(1, 2)
        a = _attn(q, k, v)
      else:
        k = (h @ _E(D, D, dt=dt)).reshape(B, Td, H, hd).transpose(1, 2)
        v = (h @ _E(D, D, dt=dt) + _E(D, dt=dt)).reshape(B, Td, H, hd).transpose(1, 2)
        a = _attn(q, k, v, causal=True)
      return [x + a.transpose(1, 2).reshape(B, Td, D) @ _E(D, D, dt=dt) + _E(D, dt=dt)]
    W.append(Workload("whisper", f"dec_{part}_{n}_b{B}_Td{Td}_Te{Te if part == 'cross' else 0}_{dt}", dt,
                      "decode" if Td == 1 else "prefill", build))
  for i in range(6):    # decoder token embedding + logits over vocab chunk (51865 -> chunks), log-softmax
    n = names[i % 3]; D = WHISPER[n][0]; dt = dts[i % 3]; Vc = rng.choice((5187, 10373, 17289)); N = rng.choice((1, 32, 448))
    def build(D=D, Vc=Vc, N=N, dt=dt):
      return [(_layernorm(_E(N, D, dt=dt), _E(D, dt=dt), _E(D, dt=dt)) @ _E(Vc, D, dt=dt).T).float().log_softmax(-1)]
    W.append(Workload("whisper", f"logits_{n}_N{N}_V{Vc}_{dt}", dt, "fwd", build))
  for i in range(6):    # backward: conv1d frontend + encoder MLP grads (fine-tune)
    n = names[i % 3]; D, H, mel = WHISPER[n]; dt = dts[i % 3]; Ta = (750, 1500)[i % 2]
    def build(D=D, mel=mel, Ta=Ta, dt=dt):
      x, w1, w2 = _E(1, mel, Ta, dt=dt, grad=True), _E(D, mel, 3, dt=dt, grad=True), _E(D, D, 3, dt=dt, grad=True)
      h = x.conv2d(w1, padding=1).gelu().conv2d(w2, stride=2, padding=1).gelu()
      return _grads(_loss(h), [x, w1, w2])
    W.append(Workload("whisper", f"bwd_frontend_{n}_Ta{Ta}_{dt}", dt, "bwd", build))
  return W


# ======================================================================================================================
# 6. moe_synth — OOD. Irregular / prime / non-power-of-two geometry + MoE routing to stress PADTO & boundary masking.

PRIMES = (37, 73, 113, 197, 333, 509, 777, 1021, 1535, 2053, 3071, 4093)

def _moe(rng: random.Random) -> list[Workload]:
  W: list[Workload] = []
  dts = ("fp32", "fp16", "bf16")
  for i in range(22):   # router: logits -> softmax -> top-k -> renormalized gates; dense weighted combine of expert outputs
    E = rng.choice((8, 16, 37, 64, 73)); k = rng.choice((1, 2, 4, 8)); k = min(k, E); N = rng.choice((113, 509, 1021, 2053, 4093))
    D = rng.choice((333, 777, 1021, 1535, 2053)); dt = dts[i % 3]
    while not _fits(dt, (E, N, D)) and N > 113: N = N // 2 + 1
    def build(E=E, k=k, N=N, D=D, dt=dt):
      x = _E(N, D, dt=dt)
      p = (x @ _E(D, E, dt=dt)).float().softmax(-1)
      thr = p.max(-1, keepdim=True) if k == 1 else p.topk(k, dim=-1)[0][:, -1:]
      g = (p >= thr).where(p, 0.0); g = g / g.sum(-1, keepdim=True)
      y = _E(E, N, D, dt=dt)
      return [g, (g.T.reshape(E, N, 1).cast(y.dtype) * y).sum(0)]
    W.append(Workload("moe_synth", f"router_E{E}_k{k}_N{N}_D{D}_{dt}", dt, "fwd", build))
  for i in range(22):   # expert batched SwiGLU GEMMs on capacity-padded token buckets (E, C, D) x (E, D, F)
    E = rng.choice((4, 8, 16, 37)); C = rng.choice((37, 73, 113, 197, 333, 509)); D = rng.choice(PRIMES[4:10]); F = rng.choice(PRIMES[3:11])
    dt = dts[i % 3]
    while not _fits(dt, (E, D, F)) and E > 2: E //= 2
    def build(E=E, C=C, D=D, F=F, dt=dt):
      x = _E(E, C, D, dt=dt)
      h = (x @ _E(E, D, F, dt=dt)).silu() * (x @ _E(E, D, F, dt=dt))
      return [h @ _E(E, F, D, dt=dt)]
    W.append(Workload("moe_synth", f"experts_E{E}_C{C}_D{D}_F{F}_{dt}", dt, "fwd", build))
  for i in range(32):   # odd-dim GEMMs / batched matmuls with fused epilogues
    M, K, N = rng.choice(PRIMES), rng.choice(PRIMES), rng.choice(PRIMES); Bt = rng.choice((1, 1, 3, 7)); dt = dts[i % 3]
    if M * N < 4096: N = 4093
    epi = ("none", "gelu", "bias_relu", "softmax")[i % 4]
    while not _fits(dt, (Bt, M, K), (Bt, K, N), (Bt, M, N)) and Bt > 1: Bt //= 2
    def build(M=M, K=K, N=N, Bt=Bt, dt=dt, epi=epi):
      y = _E(Bt, M, K, dt=dt) @ _E(Bt, K, N, dt=dt)
      if epi == "gelu": y = y.gelu()
      elif epi == "bias_relu": y = (y + _E(N, dt=dt)).relu()
      elif epi == "softmax": y = y.softmax(-1)
      return [y]
    W.append(Workload("moe_synth", f"gemm_{epi}_b{Bt}_{M}x{K}x{N}_{dt}", dt, "fwd", build))
  for i in range(16):   # irregular convs: odd channels / spatial sizes, odd kernels, strides, depthwise
    Ci, Co = rng.choice((3, 37, 73, 113, 197)), rng.choice((37, 73, 113, 197, 333)); HW = rng.choice((17, 37, 73, 113)); k = rng.choice((1, 3, 5))
    s = rng.choice((1, 2)); dw = i % 4 == 3; B = rng.choice((1, 3, 7)); dt = dts[i % 3]
    def build(Ci=Ci, Co=Co, HW=HW, k=k, s=s, dw=dw, B=B, dt=dt):
      x = _E(B, Ci, HW, HW + 4, dt=dt)
      y = x.conv2d(_E(Ci, 1, k, k, dt=dt), groups=Ci, stride=s, padding=k // 2) if dw else x.conv2d(_E(Co, Ci, k, k, dt=dt), stride=s, padding=k // 2)
      return [y.silu()]
    W.append(Workload("moe_synth", f"conv{k}s{s}{'dw' if dw else ''}_b{B}_c{Ci}-{Co}_hw{HW}_{dt}", dt, "fwd", build))
  for i in range(34):   # irregular reductions / norms over prime axes: sum, max, var, logsumexp, layernorm, rmsnorm, cumsum
    R, Cc = rng.choice(PRIMES), rng.choice(PRIMES[2:]); op = ("sum", "max", "var", "lse", "ln", "rms", "argmax", "cumsum")[i % 8]; dt = dts[i % 3]
    if R * Cc < 8192: Cc = 4093
    def build(R=R, Cc=Cc, op=op, dt=dt):
      x = _E(R, Cc, dt=dt)
      if op == "sum": return [x.sum(0)]
      if op == "max": return [x.max(-1) - x.min(-1)]
      if op == "var": return [x.float().var(-1)]
      if op == "lse": return [x.float().logsumexp(-1)]
      if op == "ln": return [x.layernorm()]
      if op == "rms": return [_rmsnorm(x, _E(Cc, dt=dt))]
      if op == "argmax": return [x.argmax(0)]
      return [x[:, :min(Cc, 333)].float().cumsum(-1)]
    W.append(Workload("moe_synth", f"reduce_{op}_{R}x{Cc}_{dt}", dt, "fwd", build))
  for i in range(10):   # boundary masking elementwise: pad to non-pow2, shifted slices, masked fill on odd shapes
    R, Cc = rng.choice(PRIMES[3:]), rng.choice(PRIMES[3:]); dt = dts[i % 3]
    def build(R=R, Cc=Cc, dt=dt):
      x = _E(R, Cc, dt=dt)
      p = x.pad(((3, 5), (0, 7))).gelu()
      return [p, (x[1:, :-1] * x[:-1, 1:]).silu() + _E(R - 1, Cc - 1, dt=dt)]
    W.append(Workload("moe_synth", f"pad_mask_{R}x{Cc}_{dt}", dt, "fwd", build))
  for i in range(10):   # backward: expert GEMM + router grads on odd shapes
    E = rng.choice((4, 8, 13)); C = rng.choice((37, 113, 197)); D = rng.choice((333, 509, 777)); F = rng.choice((509, 1021, 1535)); dt = dts[i % 3]
    def build(E=E, C=C, D=D, F=F, dt=dt):
      x, w1, w2, wr = _E(E, C, D, dt=dt, grad=True), _E(E, D, F, dt=dt, grad=True), _E(E, F, D, dt=dt, grad=True), _E(D, E, dt=dt, grad=True)
      gate = (x.mean(0) @ wr).softmax(-1)          # (C, E)
      y = (x @ w1).gelu() @ w2                     # (E, C, D)
      return _grads(_loss((gate.T.reshape(E, C, 1) * y).sum(0)), [x, w1, w2, wr])
    W.append(Workload("moe_synth", f"bwd_experts_E{E}_C{C}_D{D}_F{F}_{dt}", dt, "bwd", build))
  return W


# ======================================================================================================================

_GENERATORS = {"resnet": _resnet, "gpt2": _gpt2, "qwen": _qwen, "llama": _llama, "whisper": _whisper, "moe_synth": _moe}


def family_workloads(family: str, seed: int = 1337) -> list[Workload]:
  """Deterministic workload list for one family (same seed -> same names/shapes/order)."""
  ws = _GENERATORS[family](random.Random(f"{family}:{seed}"))
  seen, out = set(), []
  for w in ws:             # drop accidental duplicate configs (same name) while preserving order
    if w.name not in seen: seen.add(w.name); out.append(w)
  return out


def all_workloads(seed: int = 1337, families=FAMILIES) -> dict[str, list[Workload]]:
  return {f: family_workloads(f, seed) for f in families}


if __name__ == "__main__":
  import json, sys
  wl = all_workloads(int(sys.argv[1]) if len(sys.argv) > 1 else 1337)
  print(json.dumps({f: {"n": len(v), "names": [w.name for w in v][:5]} for f, v in wl.items()}, indent=1))
