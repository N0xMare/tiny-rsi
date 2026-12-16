#!/usr/bin/env python3
"""Track C (Worker 6C) workload builders + CPU-only AST capture. Python stdlib + tinygrad ONLY (run in tinygrad-target/.venv).

Families
  unlabeled SSL pretraining (never timed, zero runtime labels): convnext, unet, dit, gqa_mla, depthwise_mobilenet ("mobilenet")
  VIRGIN OOD test (strictly locked, evaluated ONCE at the very end): vit, mamba_ssm

Capture is compile-free and GPU-free: DEV=NULL (tinygrad's NULL device: NullRenderer, no-op compiler, no CUDA context, no NVRTC)
and CUDA_VISIBLE_DEVICES="". `tinygrad.codegen.do_to_program` is wrapped to record its (ast, renderer) argument -- the exact kernel
SINK the CUDA path receives. Verified: DEV=NULL ASTs canonicalize to the SAME kernel_hash as the Phase 1 DEV=CUDA::sm_120 corpus,
so the overlap check against src/data/phase1_corpus/index.json is meaningful (every new kernel must be absent from it).

Dedup policy (asserted, exit code 3 on violation):
  * any kernel_hash present in the Phase 1 corpus is dropped (0 % overlap with Phase 1, train/val/test alike);
  * a kernel_hash produced by both a pretraining family and a virgin family is dropped from BOTH (virgin kernels are never
    pretrained on, not even as an identical AST from another family); same-role collisions: first family wins.
  * Scheduler(ast, CUDARenderer(sm_120)) + hand_coded_optimizations must succeed (same filter as Phase 1), min_numel / max bytes.

  CUDA_VISIBLE_DEVICES="" DEV=NULL nix develop . --command tinygrad-target/.venv/bin/python \
      src/envs/tinygrad_rsi/virgin_workloads.py --out-pretrain src/data/track_c_pretrain_corpus \
      --out-virgin src/data/track_c_virgin_corpus
"""
from __future__ import annotations

import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""          # belt and braces: this module never needs a GPU
if __name__ == "__main__":
  os.environ["DEV"] = "NULL"                     # compile-free capture device (overrides any inherited DEV=CUDA)
  os.environ.setdefault("PARALLEL", "0")
  os.environ["SCACHE"] = "0"

import argparse, datetime, hashlib, json, math, pickle, random, subprocess, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
JEPA_LAB = HERE.parents[1]; REPO = JEPA_LAB.parent
sys.path.insert(0, str(HERE))
from workloads import Workload, _E, _layernorm, _rmsnorm, _rope_half, _gqa_expand, _attn, _grads, _loss, _fits, DT_BYTES, MiB  # noqa: E402

PRETRAIN_FAMILIES = ("convnext", "unet", "dit", "gqa_mla", "depthwise_mobilenet")
VIRGIN_FAMILIES = ("vit", "mamba_ssm")
TRACK_C_FAMILIES = PRETRAIN_FAMILIES + VIRGIN_FAMILIES
DEV_OOD_FAMILIES = ("llama", "whisper", "moe_synth")
FAMILY_ALIASES = {"mobilenet": "depthwise_mobilenet", "depthwise": "depthwise_mobilenet", "gqa": "gqa_mla", "mla": "gqa_mla",
                  "mamba": "mamba_ssm"}
SPLIT_ROLE = {**{f: "unlabeled_pretrain" for f in PRETRAIN_FAMILIES}, **{f: "virgin_ood" for f in VIRGIN_FAMILIES}}
DTS = ("fp32", "fp16", "bf16")


def canon_family(f: str) -> str:
  f = f.strip(); return FAMILY_ALIASES.get(f, f)


def _act(x, a): return {"relu": x.relu, "gelu": x.gelu, "silu": x.silu, "relu6": lambda: x.relu6(), "hswish": x.hardswish}[a]()


def _gn(x, C, dt, G=32):
  B = x.shape[0]; G = G if C % G == 0 else (8 if C % 8 == 0 else 1)
  return x.reshape(B, G, -1).layernorm(eps=1e-5).reshape(x.shape) * _E(1, C, 1, 1, dt=dt) + _E(1, C, 1, 1, dt=dt)


def _bn(x, C, dt):
  return x.batchnorm(_E(C, dt=dt), _E(C, dt=dt), _E(C, dt=dt), _E(C, dt=dt))


def _pick(rng, opts, ok, tries=64):
  for _ in range(tries):
    c = tuple(rng.choice(o) for o in opts)
    if ok(*c): return c
  return tuple(o[0] for o in opts)


# ======================================================================================================================
# unlabeled pretraining families

def _convnext(rng: random.Random) -> list[Workload]:
  """ConvNeXt-V1/V2: patchify stem, dw7x7 + LN(channels-last) + GRN MLP blocks, LN + 2x2/s2 downsample, head, backward."""
  W = []
  Cs, HWs, Bs = (64, 80, 96, 128, 160, 192, 320, 384, 640, 768), (7, 14, 28, 56), (1, 2, 4, 8, 16, 32)
  for i in range(30):   # (a) V2 block with Global Response Norm
    dt = DTS[i % 3]; v2 = i % 2 == 0
    C, HW, B = _pick(rng, (Cs, HWs, Bs), lambda C, HW, B: B * HW * HW * 4 * C * DT_BYTES[dt] <= 64 * MiB)
    def build(C=C, HW=HW, B=B, dt=dt, v2=v2):
      x = _E(B, HW, HW, C, dt=dt)                                   # channels-last stream
      h = x.permute(0, 3, 1, 2).conv2d(_E(C, 1, 7, 7, dt=dt), _E(C, dt=dt), groups=C, padding=3).permute(0, 2, 3, 1)
      h = (_layernorm(h, _E(C, dt=dt), _E(C, dt=dt), eps=1e-6) @ _E(C, 4 * C, dt=dt) + _E(4 * C, dt=dt)).gelu()
      if v2:
        gx = h.float().square().sum((1, 2), keepdim=True).sqrt()
        nx = gx / (gx.mean(-1, keepdim=True) + 1e-6)
        h = _E(4 * C, dt=dt) * (h * nx.cast(h.dtype)) + _E(4 * C, dt=dt) + h
      else: h = h * _E(4 * C, dt=dt)
      return [x + h @ _E(4 * C, C, dt=dt)]
    W.append(Workload("convnext", f"{'v2grn' if v2 else 'v1ls'}_block_c{C}_b{B}_hw{HW}_{dt}", dt, "fwd", build))
  for i in range(12):   # (b) 4x4/s4 patchify stem + LN, (c) LN + 2x2/s2 downsample
    dt = DTS[i % 3]; C = rng.choice((64, 96, 128, 192)); B = rng.choice((1, 4, 8, 16)); HW = rng.choice((128, 224, 256))
    while B > 1 and B * 3 * HW * HW * DT_BYTES[dt] > 32 * MiB: B //= 2
    def build(C=C, B=B, HW=HW, dt=dt):
      y = _E(B, 3, HW, HW, dt=dt).conv2d(_E(C, 3, 4, 4, dt=dt), _E(C, dt=dt), stride=4).permute(0, 2, 3, 1)
      return [_layernorm(y, _E(C, dt=dt), _E(C, dt=dt), eps=1e-6)]
    W.append(Workload("convnext", f"stem4x4_c{C}_b{B}_hw{HW}_{dt}", dt, "fwd", build))
    Ci = rng.choice((96, 192, 384)); Bd = rng.choice((2, 8, 16)); HWd = rng.choice((14, 28, 56))
    def build(Ci=Ci, B=Bd, HW=HWd, dt=dt):
      x = _layernorm(_E(B, HW, HW, Ci, dt=dt), _E(Ci, dt=dt), _E(Ci, dt=dt), eps=1e-6).permute(0, 3, 1, 2)
      return [x.conv2d(_E(2 * Ci, Ci, 2, 2, dt=dt), _E(2 * Ci, dt=dt), stride=2)]
    W.append(Workload("convnext", f"downsample_ln2x2_c{Ci}_b{Bd}_hw{HWd}_{dt}", dt, "fwd", build))
  for i in range(6):    # (d) head: global avg pool + LN + Linear(num_classes)
    dt = DTS[i % 3]; C = rng.choice((640, 768, 1024)); B = rng.choice((8, 32, 64)); N = rng.choice((1000, 21841 // 7))
    def build(C=C, B=B, N=N, dt=dt):
      h = _layernorm(_E(B, 7, 7, C, dt=dt).mean((1, 2)), _E(C, dt=dt), _E(C, dt=dt), eps=1e-6)
      return [(h @ _E(C, N, dt=dt) + _E(N, dt=dt)).softmax(-1)]
    W.append(Workload("convnext", f"head_c{C}_b{B}_n{N}_{dt}", dt, "fwd", build))
  for i in range(10):   # (e) backward through a V2 block
    dt = DTS[i % 3]; C = rng.choice((64, 96, 128, 192)); B = rng.choice((1, 2, 4)); HW = rng.choice((14, 28))
    def build(C=C, B=B, HW=HW, dt=dt):
      x, wd, w1, w2, g = (_E(B, HW, HW, C, dt=dt), _E(C, 1, 7, 7, dt=dt), _E(C, 4 * C, dt=dt), _E(4 * C, C, dt=dt), _E(C, dt=dt))
      h = x.permute(0, 3, 1, 2).conv2d(wd, groups=C, padding=3).permute(0, 2, 3, 1)
      h = (_layernorm(h, g, _E(C, dt=dt), eps=1e-6) @ w1).gelu()
      gx = h.float().square().sum((1, 2), keepdim=True).sqrt(); h = h * (gx / (gx.mean(-1, keepdim=True) + 1e-6)).cast(h.dtype) + h
      return _grads(_loss(x + h @ w2), [x, wd, w1, w2, g])
    W.append(Workload("convnext", f"bwd_v2block_c{C}_b{B}_hw{HW}_{dt}", dt, "bwd", build))
  return W


def _unet(rng: random.Random) -> list[Workload]:
  """Diffusion U-Net (SD/DDPM style): GN-SiLU-conv ResBlocks with timestep-embedding injection, skip-concat, nearest-2x upsample,
  strided downsample, spatial self-attention, sinusoidal timestep MLP, backward."""
  W = []
  Cs, HWs = (64, 128, 192, 256, 320, 448, 640), (8, 16, 32, 64)
  for i in range(28):   # (a) ResBlock (+ time embedding, optional channel change -> 1x1 skip)
    dt = DTS[i % 3]; Ci, Co, HW = _pick(rng, (Cs, Cs, HWs), lambda a, b, h: max(a, b) * h * h * 4 * DT_BYTES[dt] <= 48 * MiB)
    B = rng.choice((1, 2, 4)); Tdim = rng.choice((512, 1024, 1280))
    def build(Ci=Ci, Co=Co, HW=HW, B=B, Tdim=Tdim, dt=dt):
      x, temb = _E(B, Ci, HW, HW, dt=dt), _E(B, Tdim, dt=dt)
      h = _gn(x, Ci, dt).silu().conv2d(_E(Co, Ci, 3, 3, dt=dt), _E(Co, dt=dt), padding=1)
      h = h + (temb.silu() @ _E(Tdim, Co, dt=dt) + _E(Co, dt=dt)).reshape(B, Co, 1, 1)
      h = _gn(h, Co, dt).silu().conv2d(_E(Co, Co, 3, 3, dt=dt), _E(Co, dt=dt), padding=1)
      sk = x if Ci == Co else x.conv2d(_E(Co, Ci, 1, 1, dt=dt))
      return [(h + sk) * (1 / math.sqrt(2))]
    W.append(Workload("unet", f"resblock_c{Ci}-{Co}_b{B}_hw{HW}_t{Tdim}_{dt}", dt, "fwd", build))
  for i in range(14):   # (b) up path: skip-concat + nearest 2x upsample + conv ; (c) down path: 3x3/s2 conv
    dt = DTS[i % 3]; C, HW = _pick(rng, (Cs, HWs), lambda c, h: c * 4 * h * h * 4 * DT_BYTES[dt] <= 48 * MiB); B = rng.choice((1, 2, 4))
    def build(C=C, HW=HW, B=B, dt=dt):
      x = _E(B, C, HW, HW, dt=dt).cat(_E(B, C // 2, HW, HW, dt=dt), dim=1)
      up = x.reshape(B, C + C // 2, HW, 1, HW, 1).expand(B, C + C // 2, HW, 2, HW, 2).reshape(B, C + C // 2, 2 * HW, 2 * HW)
      return [up.conv2d(_E(C, C + C // 2, 3, 3, dt=dt), _E(C, dt=dt), padding=1)]
    W.append(Workload("unet", f"up_cat_nn2x_conv_c{C}_b{B}_hw{HW}_{dt}", dt, "fwd", build))
    def build(C=C, HW=HW, B=B, dt=dt):
      return [_E(B, C, 2 * HW, 2 * HW, dt=dt).conv2d(_E(C, C, 3, 3, dt=dt), _E(C, dt=dt), stride=2, padding=1)]
    W.append(Workload("unet", f"down_s2_c{C}_b{B}_hw{2 * HW}_{dt}", dt, "fwd", build))
  for i in range(12):   # (d) spatial self-attention over HW tokens (GN -> qkv 1x1 -> softmax attn -> proj + residual)
    dt = DTS[i % 3]; C = rng.choice((128, 256, 320, 512, 640)); HW = rng.choice((8, 16, 32)); H = rng.choice((1, 4, 8)); B = rng.choice((1, 2))
    if not _fits(dt, (B, H, HW * HW, HW * HW)): HW = 16
    def build(C=C, HW=HW, H=H, B=B, dt=dt):
      x = _E(B, C, HW, HW, dt=dt); T = HW * HW; hd = C // H
      h = _gn(x, C, dt).reshape(B, C, T).transpose(1, 2)
      q, k, v = [(h @ _E(C, C, dt=dt)).reshape(B, T, H, hd).transpose(1, 2) for _ in range(3)]
      o = _attn(q, k, v).transpose(1, 2).reshape(B, T, C) @ _E(C, C, dt=dt)
      return [x + o.transpose(1, 2).reshape(B, C, HW, HW)]
    W.append(Workload("unet", f"spatial_attn_c{C}_h{H}_b{B}_hw{HW}_{dt}", dt, "fwd", build))
  for i in range(6):    # (e) sinusoidal timestep embedding + 2-layer SiLU MLP
    dt = DTS[i % 3]; D = rng.choice((320, 384, 512)); B = rng.choice((16, 64, 256))
    def build(D=D, B=B, dt=dt):
      from tinygrad import Tensor
      t = _E(B, dt="fp32"); half = D // 2
      fr = (Tensor.arange(half).float() * (-math.log(10000.0) / half)).exp()
      e = (t.reshape(B, 1) * fr.reshape(1, half)); e = e.cos().cat(e.sin(), dim=-1).cast(_E(1, dt=dt).dtype)
      return [((e @ _E(D, 4 * D, dt=dt) + _E(4 * D, dt=dt)).silu() @ _E(4 * D, 4 * D, dt=dt) + _E(4 * D, dt=dt))]
    W.append(Workload("unet", f"timestep_mlp_d{D}_b{B}_{dt}", dt, "fwd", build))
  for i in range(10):   # (f) backward through a GN-SiLU-conv ResBlock half
    dt = DTS[i % 3]; C = rng.choice((64, 128, 192)); HW = rng.choice((16, 32)); B = rng.choice((1, 2))
    def build(C=C, HW=HW, B=B, dt=dt):
      x, w, g = _E(B, C, HW, HW, dt=dt), _E(C, C, 3, 3, dt=dt), _E(1, C, 1, 1, dt=dt)
      G = 32 if C % 32 == 0 else 8
      h = (x.reshape(B, G, -1).layernorm(eps=1e-5).reshape(x.shape) * g).silu().conv2d(w, padding=1)
      return _grads(_loss(h + x), [x, w, g])
    W.append(Workload("unet", f"bwd_gn_silu_conv_c{C}_b{B}_hw{HW}_{dt}", dt, "bwd", build))
  return W


def _dit(rng: random.Random) -> list[Workload]:
  """Diffusion Transformer (DiT-S/B/L/XL): latent patch-embed, adaLN-Zero modulated attention + MLP, final unpatchify, backward."""
  W = []
  cfgs = {"S": (384, 6), "B": (768, 12), "L": (1024, 16), "XL": (1152, 16)}
  names = list(cfgs)
  def modulate(x, shift, scale): return x.layernorm(eps=1e-6) * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)
  for i in range(32):   # (a) adaLN-Zero attention half / MLP half
    nm = names[i % 4]; D, H = cfgs[nm]; dt = DTS[(i // 4) % 3]; P = rng.choice((2, 4)); L = rng.choice((32, 64)); T = (L // P) ** 2
    B = rng.choice((1, 2, 4, 8)); part = ("attn", "mlp")[i % 2]
    while B > 1 and not _fits(dt, (B, H, T, T), (B, T, 4 * D)): B //= 2
    def build(D=D, H=H, T=T, B=B, dt=dt, part=part):
      x, c = _E(B, T, D, dt=dt), _E(B, D, dt=dt)
      mod = (c.silu() @ _E(D, 6 * D, dt=dt) + _E(6 * D, dt=dt)).chunk(6, dim=-1)
      if part == "attn":
        h = modulate(x, mod[0], mod[1]); hd = D // H
        q, k, v = [t.reshape(B, T, H, hd).transpose(1, 2) for t in (h @ _E(D, 3 * D, dt=dt) + _E(3 * D, dt=dt)).chunk(3, dim=-1)]
        o = _attn(q, k, v).transpose(1, 2).reshape(B, T, D) @ _E(D, D, dt=dt)
        return [x + mod[2].unsqueeze(1) * o]
      h = (modulate(x, mod[3], mod[4]) @ _E(D, 4 * D, dt=dt) + _E(4 * D, dt=dt)).gelu() @ _E(4 * D, D, dt=dt)
      return [x + mod[5].unsqueeze(1) * h]
    W.append(Workload("dit", f"adaln_{part}_{nm}_b{B}_T{T}_{dt}", dt, "fwd", build))
  for i in range(12):   # (b) latent patch embed (conv p x p, stride p) + 2D sin-cos pos-emb add ; (c) final layer + unpatchify
    nm = names[i % 4]; D, _ = cfgs[nm]; dt = DTS[i % 3]; P = rng.choice((2, 4, 8)); L = rng.choice((32, 64)); B = rng.choice((2, 8, 32))
    def build(D=D, P=P, L=L, B=B, dt=dt):
      y = _E(B, 4, L, L, dt=dt).conv2d(_E(D, 4, P, P, dt=dt), _E(D, dt=dt), stride=P)
      return [y.flatten(2).transpose(1, 2) + _E(1, (L // P) ** 2, D, dt=dt)]
    W.append(Workload("dit", f"patch_embed_{nm}_p{P}_L{L}_b{B}_{dt}", dt, "fwd", build))
    def build(D=D, P=P, L=L, B=B, dt=dt):
      T, g = (L // P) ** 2, L // P; x, c = _E(B, T, D, dt=dt), _E(B, D, dt=dt)
      sh, sc = (c.silu() @ _E(D, 2 * D, dt=dt)).chunk(2, dim=-1)
      y = modulate(x, sh, sc) @ _E(D, P * P * 8, dt=dt) + _E(P * P * 8, dt=dt)
      return [y.reshape(B, g, g, P, P, 8).permute(0, 5, 1, 3, 2, 4).reshape(B, 8, L, L)]
    W.append(Workload("dit", f"final_unpatchify_{nm}_p{P}_L{L}_b{B}_{dt}", dt, "fwd", build))
  for i in range(10):   # (d) backward through an adaLN-modulated MLP
    nm = names[i % 2]; D, _ = cfgs[nm]; dt = DTS[i % 3]; T = rng.choice((64, 256)); B = rng.choice((1, 2, 4))
    def build(D=D, T=T, B=B, dt=dt):
      x, c, wm, w1, w2 = _E(B, T, D, dt=dt), _E(B, D, dt=dt), _E(D, 3 * D, dt=dt), _E(D, 4 * D, dt=dt), _E(4 * D, D, dt=dt)
      sh, sc, gt = (c.silu() @ wm).chunk(3, dim=-1)
      return _grads(_loss(x + gt.unsqueeze(1) * ((modulate(x, sh, sc) @ w1).gelu() @ w2)), [x, c, wm, w1, w2])
    W.append(Workload("dit", f"bwd_adaln_mlp_{nm}_b{B}_T{T}_{dt}", dt, "bwd", build))
  return W


def _gqa_mla(rng: random.Random) -> list[Workload]:
  """Grouped-query attention (Mistral/Gemma geometries, nkv in 1/2/4/8) and DeepSeek-V2/V3 Multi-head Latent Attention
  (low-rank compressed KV + decoupled RoPE, absorbed-weight decode over the latent cache), plus backward."""
  W = []
  for i in range(22):   # (a) GQA prefill: RMSNorm -> q/k/v proj (nkv < nh) -> RoPE -> causal attention -> o-proj
    dt = DTS[i % 3]; D, nh, nkv = rng.choice(((2048, 16, 2), (2560, 20, 4), (3072, 24, 8), (4096, 32, 8), (2304, 8, 4), (1536, 12, 1)))
    hd = D // nh; T = rng.choice((128, 256, 512, 1024)); B = rng.choice((1, 2, 4))
    while B > 1 and not _fits(dt, (B, nh, T, T)): B //= 2
    def build(D=D, nh=nh, nkv=nkv, hd=hd, T=T, B=B, dt=dt):
      x = _rmsnorm(_E(B, T, D, dt=dt), _E(D, dt=dt)); cos, sin = _E(T, hd, dt=dt), _E(T, hd, dt=dt)
      q = _rope_half((x @ _E(D, nh * hd, dt=dt)).reshape(B, T, nh, hd).transpose(1, 2), cos, sin)
      k = _rope_half((x @ _E(D, nkv * hd, dt=dt)).reshape(B, T, nkv, hd).transpose(1, 2), cos, sin)
      v = (x @ _E(D, nkv * hd, dt=dt)).reshape(B, T, nkv, hd).transpose(1, 2)
      o = _attn(q, _gqa_expand(k, nh), _gqa_expand(v, nh), causal=True)
      return [o.transpose(1, 2).reshape(B, T, nh * hd) @ _E(nh * hd, D, dt=dt)]
    W.append(Workload("gqa_mla", f"gqa_prefill_d{D}_h{nh}kv{nkv}_b{B}_T{T}_{dt}", dt, "prefill", build))
  for i in range(22):   # (b) MLA prefill: q low-rank (D->rq->nh*(dn+dr)), kv latent (D->rkv) + shared rope key, up-projections
    dt = DTS[i % 3]; D, nh, rq, rkv = rng.choice(((2048, 16, 768, 512), (5120, 40, 1536, 512), (3072, 24, 1024, 384), (1536, 12, 512, 256)))
    dn, dr, dv = 128, 64, 128; T = rng.choice((64, 128, 256, 512)); B = rng.choice((1, 2))
    while T > 64 and not _fits(dt, (B, nh, T, T), (B, T, nh * (dn + dr))): T //= 2
    def build(D=D, nh=nh, rq=rq, rkv=rkv, dn=dn, dr=dr, dv=dv, T=T, B=B, dt=dt):
      from tinygrad import Tensor
      x = _E(B, T, D, dt=dt); cos, sin = _E(T, dr, dt=dt), _E(T, dr, dt=dt)
      cq = _rmsnorm(x @ _E(D, rq, dt=dt), _E(rq, dt=dt))
      q = (cq @ _E(rq, nh * (dn + dr), dt=dt)).reshape(B, T, nh, dn + dr).transpose(1, 2)
      qn, qr = q[..., :dn], _rope_half(q[..., dn:], cos, sin)
      ckv = _rmsnorm(x @ _E(D, rkv, dt=dt), _E(rkv, dt=dt))
      kr = _rope_half((x @ _E(D, dr, dt=dt)).reshape(B, 1, T, dr), cos, sin).expand(B, nh, T, dr)
      kv = (ckv @ _E(rkv, nh * (dn + dv), dt=dt)).reshape(B, T, nh, dn + dv).transpose(1, 2)
      k = Tensor.cat(kv[..., :dn], kr, dim=-1); qq = Tensor.cat(qn, qr, dim=-1)
      o = _attn(qq, k, kv[..., dn:], causal=True, scale=1 / math.sqrt(dn + dr))
      return [o.transpose(1, 2).reshape(B, T, nh * dv) @ _E(nh * dv, D, dt=dt)]
    W.append(Workload("gqa_mla", f"mla_prefill_d{D}_h{nh}_rq{rq}_rkv{rkv}_b{B}_T{T}_{dt}", dt, "prefill", build))
  for i in range(16):   # (c) MLA decode with absorbed W_uk / W_uv over the compressed latent cache (B, S, rkv)
    dt = DTS[i % 3]; nh, rkv, dn, dr = rng.choice(((16, 512, 128, 64), (40, 512, 128, 64), (24, 384, 96, 32))); S = rng.choice((512, 1024, 2048, 4096))
    B = rng.choice((1, 4, 16, 32))
    while B > 1 and not _fits(dt, (B, S, rkv), (B, nh, S)): B //= 2
    def build(nh=nh, rkv=rkv, dn=dn, dr=dr, S=S, B=B, dt=dt):
      qn, qr = _E(B, nh, 1, dn, dt=dt), _E(B, nh, 1, dr, dt=dt)
      cache, kr = _E(B, 1, S, rkv, dt=dt), _E(B, 1, S, dr, dt=dt)
      q_lat = qn @ _E(1, nh, dn, rkv, dt=dt)                                       # absorb W_uk into the query
      s = ((q_lat @ cache.transpose(-2, -1)) + (qr @ kr.transpose(-2, -1))) * (1 / math.sqrt(dn + dr))
      o_lat = s.float().softmax(-1).cast(cache.dtype) @ cache                     # (B, nh, 1, rkv)
      return [(o_lat @ _E(1, nh, rkv, dn, dt=dt)).reshape(B, nh * dn)]           # absorb W_uv
    W.append(Workload("gqa_mla", f"mla_decode_absorbed_h{nh}_rkv{rkv}_S{S}_b{B}_{dt}", dt, "decode", build))
  for i in range(10):   # (d) GQA decode against a grouped KV cache
    dt = DTS[i % 3]; nh, nkv, hd = rng.choice(((32, 8, 128), (16, 2, 128), (24, 8, 128), (8, 1, 256))); S = rng.choice((1024, 2048, 4096)); B = rng.choice((1, 8, 32))
    while B > 1 and not _fits(dt, (B, nkv, S, hd)): B //= 2
    def build(nh=nh, nkv=nkv, hd=hd, S=S, B=B, dt=dt):
      q = _E(B, nkv, nh // nkv, hd, dt=dt); k, v = _E(B, nkv, S, hd, dt=dt), _E(B, nkv, S, hd, dt=dt)
      return [((q @ k.transpose(-2, -1)) * (1 / math.sqrt(hd))).float().softmax(-1).cast(v.dtype) @ v]
    W.append(Workload("gqa_mla", f"gqa_decode_h{nh}kv{nkv}_hd{hd}_S{S}_b{B}_{dt}", dt, "decode", build))
  for i in range(10):   # (e) backward through MLA low-rank KV projection + attention scores
    dt = DTS[i % 3]; D, rkv, nh = rng.choice(((1024, 256, 8), (2048, 512, 16))); T = rng.choice((64, 128)); B = 1
    def build(D=D, rkv=rkv, nh=nh, T=T, B=B, dt=dt):
      x, wd, wu, wq = _E(B, T, D, dt=dt), _E(D, rkv, dt=dt), _E(rkv, nh * 64, dt=dt), _E(D, nh * 64, dt=dt)
      k = (x @ wd @ wu).reshape(B, T, nh, 64).transpose(1, 2); q = (x @ wq).reshape(B, T, nh, 64).transpose(1, 2)
      return _grads(_loss((q @ k.transpose(-2, -1)).softmax(-1)), [x, wd, wu, wq])
    W.append(Workload("gqa_mla", f"bwd_mla_kv_d{D}_rkv{rkv}_T{T}_{dt}", dt, "bwd", build))
  return W


def _mobilenet(rng: random.Random) -> list[Workload]:
  """MobileNetV2/V3 + EfficientNet: inverted residuals (1x1 expand -> depthwise kxk -> 1x1 project), ReLU6 / hardswish / SiLU,
  hardsigmoid / sigmoid squeeze-excite, depthwise-separable convs, backward through depthwise convs."""
  W = []
  Cs, HWs, Bs = (16, 24, 32, 40, 48, 64, 80, 96, 112, 160, 192, 320), (7, 14, 28, 56, 112), (1, 4, 8, 16, 32)
  for i in range(36):   # (a) inverted residual / MBConv
    dt = DTS[i % 3]; k = (3, 5, 3, 7)[i % 4]; s = (1, 2, 1)[i % 3]; e = rng.choice((3, 4, 6)); act = ("relu6", "hswish", "silu")[(i // 2) % 3]
    se = act != "relu6" and i % 2 == 0
    C, HW, B = _pick(rng, (Cs, HWs, Bs), lambda C, HW, B: B * C * e * HW * HW * DT_BYTES[dt] <= 64 * MiB)
    Co = C if s == 1 else rng.choice([c for c in Cs if c >= C] or [C])
    def build(C=C, Co=Co, HW=HW, B=B, k=k, s=s, e=e, act=act, se=se, dt=dt):
      x = _E(B, C, HW, HW, dt=dt); M = C * e
      h = _act(_bn(x.conv2d(_E(M, C, 1, 1, dt=dt)), M, dt), act)
      h = _act(_bn(h.conv2d(_E(M, 1, k, k, dt=dt), groups=M, stride=s, padding=k // 2), M, dt), act)
      if se:
        r = max(8, M // 4); g = (h.mean((2, 3)) @ _E(M, r, dt=dt) + _E(r, dt=dt)).relu() @ _E(r, M, dt=dt) + _E(M, dt=dt)
        h = h * (g.hardsigmoid() if act == "hswish" else g.sigmoid()).reshape(B, M, 1, 1)
      o = _bn(h.conv2d(_E(Co, M, 1, 1, dt=dt)), Co, dt)
      return [o + x if (s == 1 and C == Co) else o]
    W.append(Workload("depthwise_mobilenet", f"mbconv{k}x{k}s{s}_e{e}_{act}{'_se' if se else ''}_c{C}-{Co}_b{B}_hw{HW}_{dt}", dt, "fwd", build))
  for i in range(14):   # (b) depthwise-separable conv (dw kxk + BN + act, pw 1x1 + BN + act), odd strides/dilations
    dt = DTS[i % 3]; k = rng.choice((3, 5)); s = rng.choice((1, 2)); d = rng.choice((1, 1, 2)); act = ("relu", "relu6", "hswish")[i % 3]
    C, HW, B = _pick(rng, (Cs, HWs, Bs), lambda C, HW, B: B * 2 * C * HW * HW * DT_BYTES[dt] <= 48 * MiB)
    def build(C=C, HW=HW, B=B, k=k, s=s, d=d, act=act, dt=dt):
      x = _E(B, C, HW, HW, dt=dt)
      h = _act(_bn(x.conv2d(_E(C, 1, k, k, dt=dt), groups=C, stride=s, dilation=d, padding=d * (k // 2)), C, dt), act)
      return [_act(_bn(h.conv2d(_E(2 * C, C, 1, 1, dt=dt)), 2 * C, dt), act)]
    W.append(Workload("depthwise_mobilenet", f"dwsep{k}x{k}s{s}d{d}_{act}_c{C}_b{B}_hw{HW}_{dt}", dt, "fwd", build))
  for i in range(6):    # (c) V3 last stage: 1x1 conv + hswish + avgpool + Linear + hswish + classifier
    dt = DTS[i % 3]; C = rng.choice((96, 160)); B = rng.choice((8, 32, 64))
    def build(C=C, B=B, dt=dt):
      h = _bn(_E(B, C, 7, 7, dt=dt).conv2d(_E(6 * C, C, 1, 1, dt=dt)), 6 * C, dt).hardswish().mean((2, 3))
      return [(h @ _E(6 * C, 1280, dt=dt) + _E(1280, dt=dt)).hardswish() @ _E(1280, 1000, dt=dt)]
    W.append(Workload("depthwise_mobilenet", f"v3_head_c{C}_b{B}_{dt}", dt, "fwd", build))
  for i in range(12):   # (d) backward through dw conv + BN(train) + ReLU6 (+ pointwise)
    dt = DTS[i % 3]; k = (3, 5)[i % 2]; C = rng.choice((32, 64, 96, 144)); HW = rng.choice((14, 28, 56)); B = rng.choice((1, 4, 8))
    while B > 1 and B * C * HW * HW * DT_BYTES[dt] > 16 * MiB: B //= 2
    def build(C=C, HW=HW, B=B, k=k, dt=dt):
      x, w, pw, g = _E(B, C, HW, HW, dt=dt), _E(C, 1, k, k, dt=dt), _E(C, C, 1, 1, dt=dt), _E(C, dt=dt)
      y = x.conv2d(w, groups=C, padding=k // 2)
      m = y.mean((0, 2, 3), keepdim=True); v = (y - m).square().mean((0, 2, 3), keepdim=True)
      y = ((y - m) * (v + 1e-5).rsqrt() * g.reshape(1, -1, 1, 1)).relu6().conv2d(pw)
      return _grads(_loss(y), [x, w, pw, g])
    W.append(Workload("depthwise_mobilenet", f"bwd_dw{k}x{k}_bn_relu6_pw_c{C}_b{B}_hw{HW}_{dt}", dt, "bwd", build))
  return W


# ======================================================================================================================
# VIRGIN OOD families (never pretrained on, never labeled before the final one-shot evaluation)

def _vit(rng: random.Random) -> list[Workload]:
  """Vision Transformer (ViT-S/B/L/H): 16x16 / 14x14 patchify + [CLS] concat + learned pos-emb, pre-LN non-causal MHSA,
  GELU MLP, LN + classifier head on [CLS], backward."""
  W = []
  cfgs = {"S": (384, 6), "B": (768, 12), "L": (1024, 16), "H": (1280, 16)}
  names = list(cfgs)
  for i in range(16):   # (a) patchify + cls + pos-emb
    nm = names[i % 4]; D, _ = cfgs[nm]; dt = DTS[i % 3]; P = rng.choice((14, 16, 32)); HW = rng.choice((224, 384)); B = rng.choice((1, 8, 32, 64))
    while B > 1 and B * 3 * HW * HW * DT_BYTES[dt] > 64 * MiB: B //= 2
    def build(D=D, P=P, HW=HW, B=B, dt=dt):
      g = HW // P; x = _E(B, 3, HW, HW, dt=dt).conv2d(_E(D, 3, P, P, dt=dt), _E(D, dt=dt), stride=P).flatten(2).transpose(1, 2)
      x = _E(1, 1, D, dt=dt).expand(B, 1, D).cat(x, dim=1)
      return [x + _E(1, g * g + 1, D, dt=dt)]
    W.append(Workload("vit", f"patchify_cls_pos_{nm}_p{P}_hw{HW}_b{B}_{dt}", dt, "fwd", build))
  for i in range(32):   # (b) pre-LN MHSA sub-block (fused qkv w/ bias), (c) pre-LN GELU MLP sub-block
    nm = names[i % 4]; D, H = cfgs[nm]; dt = DTS[(i // 4) % 3]; T = rng.choice((197, 257, 577, 50)); B = rng.choice((1, 4, 8, 16, 32))
    part = ("attn", "mlp")[i % 2]
    while B > 1 and not _fits(dt, (B, H, T, T), (B, T, 4 * D)): B //= 2
    def build(D=D, H=H, T=T, B=B, dt=dt, part=part):
      x = _E(B, T, D, dt=dt); h = _layernorm(x, _E(D, dt=dt), _E(D, dt=dt), eps=1e-6)
      if part == "attn":
        hd = D // H
        q, k, v = [t.reshape(B, T, H, hd).transpose(1, 2) for t in (h @ _E(D, 3 * D, dt=dt) + _E(3 * D, dt=dt)).chunk(3, dim=-1)]
        return [x + (_attn(q, k, v).transpose(1, 2).reshape(B, T, D) @ _E(D, D, dt=dt) + _E(D, dt=dt))]
      return [x + ((h @ _E(D, 4 * D, dt=dt) + _E(4 * D, dt=dt)).gelu() @ _E(4 * D, D, dt=dt) + _E(D, dt=dt))]
    W.append(Workload("vit", f"{part}_{nm}_b{B}_T{T}_{dt}", dt, "fwd", build))
  for i in range(6):    # (d) final LN + [CLS] classifier head
    nm = names[i % 4]; D, _ = cfgs[nm]; dt = DTS[i % 3]; B = rng.choice((32, 64, 128)); T = rng.choice((197, 577))
    def build(D=D, B=B, T=T, dt=dt):
      cls = _layernorm(_E(B, T, D, dt=dt), _E(D, dt=dt), _E(D, dt=dt), eps=1e-6)[:, 0]
      return [(cls @ _E(D, 1000, dt=dt) + _E(1000, dt=dt)).log_softmax(-1)]
    W.append(Workload("vit", f"cls_head_{nm}_b{B}_T{T}_{dt}", dt, "fwd", build))
  for i in range(10):   # (e) backward through a pre-LN MLP / MHSA sub-block
    nm = names[i % 2]; D, H = cfgs[nm]; dt = DTS[i % 3]; T = rng.choice((50, 197)); B = rng.choice((1, 2, 4)); part = ("mlp", "attn")[i % 2]
    def build(D=D, H=H, T=T, B=B, dt=dt, part=part):
      x, g = _E(B, T, D, dt=dt), _E(D, dt=dt); h = x.layernorm(eps=1e-6) * g
      if part == "mlp":
        w1, w2 = _E(D, 4 * D, dt=dt), _E(4 * D, D, dt=dt)
        return _grads(_loss(x + (h @ w1).gelu() @ w2), [x, g, w1, w2])
      wqkv, hd = _E(D, 3 * D, dt=dt), D // H
      q, k, v = [t.reshape(B, T, H, hd).transpose(1, 2) for t in (h @ wqkv).chunk(3, dim=-1)]
      return _grads(_loss(x + _attn(q, k, v).transpose(1, 2).reshape(B, T, D)), [x, g, wqkv])
    W.append(Workload("vit", f"bwd_{part}_{nm}_b{B}_T{T}_{dt}", dt, "bwd", build))
  return W


def _mamba(rng: random.Random) -> list[Workload]:
  """Mamba / Mamba-2 selective SSM: in_proj (x, z), depthwise causal conv1d (k=4) + SiLU, x_proj -> (dt, B, C) + softplus dt_proj,
  ZOH discretization exp(dt*A), chunked selective scan (SSD segsum form: within-chunk masked decay matrix + inter-chunk state
  carry), explicit short recurrence, gated output y * SiLU(z) -> RMSNorm -> out_proj, backward."""
  W = []
  cfgs = {"130m": 768, "370m": 1024, "790m": 1536, "1.4b": 2048, "2.8b": 2560}
  names = list(cfgs)
  for i in range(16):   # (a) in_proj + depthwise causal conv1d + SiLU
    nm = names[i % 5]; D = cfgs[nm]; Di = 2 * D; dt = DTS[i % 3]; L = rng.choice((128, 256, 512, 1024, 2048)); B = rng.choice((1, 2, 4, 8))
    while B > 1 and not _fits(dt, (B, L, 2 * Di)): B //= 2
    def build(D=D, Di=Di, L=L, B=B, dt=dt):
      xz = _E(B, L, D, dt=dt) @ _E(D, 2 * Di, dt=dt)
      x, z = xz[..., :Di], xz[..., Di:]
      xc = x.transpose(1, 2).reshape(B, Di, 1, L).conv2d(_E(Di, 1, 1, 4, dt=dt), _E(Di, dt=dt), groups=Di, padding=(3, 0, 0, 0))
      return [xc[..., :L].reshape(B, Di, L).transpose(1, 2).silu(), z.silu()]
    W.append(Workload("mamba_ssm", f"inproj_dwconv1d_silu_{nm}_b{B}_L{L}_{dt}", dt, "fwd", build))
  for i in range(14):   # (b) x_proj -> (dt, B, C), dt_proj + softplus, ZOH discretization dA = exp(dt*A), dBx
    nm = names[i % 5]; Di = 2 * cfgs[nm]; R = math.ceil(cfgs[nm] / 16); N = rng.choice((16, 64)); dt = DTS[i % 3]
    L = rng.choice((64, 128, 256)); B = 1
    while L > 16 and not _fits("fp32", (B, L, Di, N)): L //= 2
    def build(Di=Di, R=R, N=N, L=L, B=B, dt=dt):
      x = _E(B, L, Di, dt=dt); dbc = x @ _E(Di, R + 2 * N, dt=dt)
      dtr, Bm, Cm = dbc[..., :R], dbc[..., R:R + N], dbc[..., R + N:]
      delta = (dtr @ _E(R, Di, dt=dt) + _E(Di, dt=dt)).float().softplus()                  # (B, L, Di)
      dA = (delta.unsqueeze(-1) * _E(Di, N, dt="fp32")).exp()                              # (B, L, Di, N)
      dBx = delta.unsqueeze(-1) * Bm.float().unsqueeze(2) * x.float().unsqueeze(-1)
      return [dA, dBx, Cm]
    W.append(Workload("mamba_ssm", f"xproj_softplus_zoh_{nm}_N{N}_b{B}_L{L}_{dt}", dt, "fwd", build))
  for i in range(16):   # (c) Mamba-2 SSD chunked scan: segsum decay mask within chunks + inter-chunk state passing
    H, P, N = rng.choice(((24, 64, 64), (32, 64, 128), (48, 64, 128), (16, 128, 64))); Lc = rng.choice((64, 128, 256)); nc = rng.choice((2, 4, 8))
    dt = DTS[i % 3]; B = rng.choice((1, 2))
    while B > 1 and not _fits("fp32", (B, nc, H, Lc, Lc)): B //= 2
    def build(H=H, P=P, N=N, Lc=Lc, nc=nc, B=B, dt=dt):
      from tinygrad import Tensor
      x = _E(B, nc, Lc, H, P, dt=dt); a = _E(B, H, nc, Lc, dt="fp32")                     # a = dt * A (log decay, <= 0)
      Bm, Cm = _E(B, nc, Lc, H, N, dt=dt), _E(B, nc, Lc, H, N, dt=dt)
      acs = a.cumsum(-1)                                                                   # (B, H, nc, Lc)
      seg = acs.unsqueeze(-1) - acs.unsqueeze(-2)                                          # (B, H, nc, Lc, Lc)
      Lm = Tensor.ones(Lc, Lc, dtype="bool").tril().where(seg, -math.inf).exp()
      sc = (Cm.permute(0, 3, 1, 2, 4) @ Bm.permute(0, 3, 1, 4, 2)).float()                 # (B, H, nc, Lc, Lc)
      y_diag = (sc * Lm).cast(x.dtype) @ x.permute(0, 3, 1, 2, 4)                          # (B, H, nc, Lc, P)
      decay = (acs[..., -1:] - acs).exp()                                                  # (B, H, nc, Lc)
      states = (Bm.permute(0, 3, 1, 4, 2).float() * decay.unsqueeze(-2)).cast(x.dtype) @ x.permute(0, 3, 1, 2, 4)   # (B,H,nc,N,P)
      y_off = (Cm.permute(0, 3, 1, 2, 4).float() * acs.exp().unsqueeze(-1)).cast(x.dtype) @ states.cumsum(2)
      return [(y_diag + y_off).permute(0, 2, 3, 1, 4).reshape(B, nc * Lc, H * P)]
    W.append(Workload("mamba_ssm", f"ssd_chunk_scan_h{H}p{P}n{N}_Lc{Lc}x{nc}_b{B}_{dt}", dt, "fwd", build))
  for i in range(8):    # (d) explicit selective recurrence h_t = dA_t * h_{t-1} + dBx_t, y_t = <C_t, h_t> (short decode window)
    Di = rng.choice((1536, 2048, 3072)); N = 16; T = rng.choice((4, 6, 8)); B = rng.choice((1, 4, 16)); dt = DTS[i % 3]
    def build(Di=Di, N=N, T=T, B=B, dt=dt):
      dA, dBx, Cm = _E(B, T, Di, N, dt="fp32"), _E(B, T, Di, N, dt="fp32"), _E(B, T, N, dt=dt)
      h, ys = _E(B, Di, N, dt="fp32"), []
      for t in range(T):
        h = dA[:, t] * h + dBx[:, t]; ys.append((h * Cm[:, t].float().unsqueeze(1)).sum(-1))
      return [ys[0].stack(*ys[1:], dim=1).cast(Cm.dtype), h]
    W.append(Workload("mamba_ssm", f"selective_recurrence_d{Di}_T{T}_b{B}_{dt}", dt, "decode", build))
  for i in range(12):   # (e) gated output: y * SiLU(z) -> RMSNorm (Mamba-2 norm-before-gate variant alternates) -> out_proj + residual
    nm = names[i % 5]; D = cfgs[nm]; Di = 2 * D; dt = DTS[i % 3]; L = rng.choice((128, 512, 1024, 2048)); B = rng.choice((1, 2, 4))
    while B > 1 and not _fits(dt, (B, L, Di)): B //= 2
    nbg = i % 2 == 1
    def build(D=D, Di=Di, L=L, B=B, dt=dt, nbg=nbg):
      y, z, res = _E(B, L, Di, dt=dt), _E(B, L, Di, dt=dt), _E(B, L, D, dt=dt)
      g = _rmsnorm(y, _E(Di, dt=dt)) * z.silu() if nbg else _rmsnorm(y * z.silu(), _E(Di, dt=dt))
      return [res + g @ _E(Di, D, dt=dt)]
    W.append(Workload("mamba_ssm", f"gated_out_{'nbg' if nbg else 'gn'}_{nm}_b{B}_L{L}_{dt}", dt, "fwd", build))
  for i in range(8):    # (f) backward through the gated output projection + depthwise conv1d
    D = rng.choice((768, 1024)); Di = 2 * D; L = rng.choice((64, 256)); dt = DTS[i % 3]
    def build(D=D, Di=Di, L=L, dt=dt):
      x, z, wc, wo = _E(1, L, Di, dt=dt), _E(1, L, Di, dt=dt), _E(Di, 1, 1, 4, dt=dt), _E(Di, D, dt=dt)
      xc = x.transpose(1, 2).reshape(1, Di, 1, L).conv2d(wc, groups=Di, padding=(3, 0, 0, 0))[..., :L].reshape(1, Di, L).transpose(1, 2)
      return _grads(_loss((xc.silu() * z.silu()) @ wo), [x, z, wc, wo])
    W.append(Workload("mamba_ssm", f"bwd_dwconv1d_gate_out_d{D}_L{L}_{dt}", dt, "bwd", build))
  return W


_GENERATORS = {"convnext": _convnext, "unet": _unet, "dit": _dit, "gqa_mla": _gqa_mla, "depthwise_mobilenet": _mobilenet,
               "vit": _vit, "mamba_ssm": _mamba}


def family_workloads(family: str, seed: int = 6006) -> list[Workload]:
  family = canon_family(family)
  ws = _GENERATORS[family](random.Random(f"trackc:{family}:{seed}"))
  seen, out = set(), []
  for w in ws:
    if w.name not in seen: seen.add(w.name); out.append(w)
  return out


# ======================================================================================================================
# capture (DEV=NULL, compile-free)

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


def _buf_stats(ast) -> dict:
  from tinygrad.uop.ops import Ops
  from tinygrad.dtype import AddrSpace
  sizes = []
  for u in ast.toposort():
    if u.op is Ops.PARAM and getattr(u.arg, "addrspace", None) is not AddrSpace.ALU:
      try: n = int(u.max_numel())
      except Exception: n = int(getattr(u.dtype, "size", 0) or 0)
      sizes.append((n, n * int(getattr(u.dtype, "base", u.dtype).itemsize)))
  if not sizes: return {"max_numel": 0, "total_buf_bytes": 0, "max_single_buf_bytes": 0, "n_bufs": 0}
  return {"max_numel": max(n for n, _ in sizes), "total_buf_bytes": sum(b for _, b in sizes),
          "max_single_buf_bytes": max(b for _, b in sizes), "n_bufs": len(sizes)}


def cuda_renderer(arch: str = "sm_120"):
  """CUDARenderer object for Scheduler/search only (no NVRTC compile, no device)."""
  from tinygrad.helpers import Target
  from tinygrad.renderer.cstyle import CUDARenderer
  return CUDARenderer(Target(device="CUDA", arch=arch))


def _sched_ok(ast, ren) -> tuple[bool, str, str]:
  from tinygrad.codegen.opt.postrange import Scheduler
  from tinygrad.codegen.opt.heuristic import hand_coded_optimizations
  from tinygrad.helpers import ansistrip
  try:
    s = Scheduler(ast, ren)
    if s.shape_len == 0: return False, "no_axes", ""
    return True, "ok", ansistrip(hand_coded_optimizations(s).get_optimized_ast().arg.name)
  except Exception as e: return False, f"sched_error:{type(e).__name__}:{e}"[:200], ""


def load_phase1_hashes(index_path: Path) -> set[str]:
  return {k["kernel_hash"] for k in json.loads(Path(index_path).read_text())["kernels"]}


def capture_families(families, seed=6006, max_workloads=0, min_numel=4096, max_buf_bytes=256 * MiB, arch="sm_120", log=print):
  """-> (per_family {fam: {hash: rec}}, hash_fams {hash: [fams]}, rejects, failures, workload_log). DEV must be NULL."""
  import collections
  from canonicalize import canonicalize_ast
  from tinygrad import Tensor
  from tinygrad.uop.ops import Ops
  import tinygrad.codegen as tcg
  ren_cuda = cuda_renderer(arch)
  CAP: list = []
  orig = tcg.do_to_program
  def _rec(ast, renderer):
    CAP.append((ast, renderer)); return orig(ast, renderer)
  tcg.do_to_program = _rec
  per_family = {f: {} for f in families}; hash_fams = collections.defaultdict(list)
  rejects = {f: collections.Counter() for f in families}; failures, wlog = [], []
  try:
    for fam in families:
      tcg.to_program_cache.clear()
      ws = family_workloads(fam, seed); ws = ws[:max_workloads] if max_workloads else ws
      for w in ws:
        tw = time.time(); CAP.clear()
        try:
          outs = [t for t in w.build() if t is not None]
          fn, _ = Tensor.export(*outs); Tensor.compile(fn)
        except Exception as e:
          failures.append({"family": fam, "workload": w.name, "error": f"{type(e).__name__}: {e}"[:300]})
          log(f"[virgin] FAIL {fam} {w.name}: {type(e).__name__}: {str(e)[:160]}"); continue
        n_seen = n_new = 0
        for ast, ren in list(CAP):
          if type(ren).__name__ not in ("NullRenderer", "CUDARenderer", "PTXRenderer"): continue   # host-side CPU glue
          if ast.op is not Ops.SINK: rejects[fam]["not_sink"] += 1; continue
          n_seen += 1
          ok, why = _nontrivial(ast)
          if not ok: rejects[fam][why] += 1; continue
          bs = _buf_stats(ast)
          if bs["max_numel"] < min_numel: rejects[fam]["tiny_numel"] += 1; continue
          if bs["total_buf_bytes"] > max_buf_bytes: rejects[fam]["over_max_buf_bytes"] += 1; continue
          try: c = canonicalize_ast(ast)
          except Exception as e: rejects[fam]["canon_error"] += 1; continue
          h = c["kernel_hash"]
          if fam not in hash_fams[h]: hash_fams[h].append(fam)
          if h in per_family[fam]: rejects[fam]["dup_in_family"] += 1; continue
          ok, why, kname = _sched_ok(ast, ren_cuda)
          if not ok: rejects[fam][why.split(":")[0]] += 1; continue
          per_family[fam][h] = {"kernel_hash": h, "model_family": fam, "split_role": SPLIT_ROLE[fam], "workload": w.name,
                                "workload_kind": w.kind, "workload_dtype": w.dtype, "kernel_name": kname, "num_uops": c["num_uops"],
                                "has_reduce": c["has_reduce"], "param_dtypes": c["param_dtypes"], "param_shapes": c["param_shapes"],
                                **bs, "ast_file": f"{h}.pkl", "_ast": ast}
          n_new += 1
        CAP.clear()
        wlog.append({"family": fam, "workload": w.name, "kind": w.kind, "dtype": w.dtype, "kernels": n_seen, "new": n_new,
                     "secs": round(time.time() - tw, 2)})
        log(f"[virgin] {fam:19s} {w.name:58s} k={n_seen:3d} new={n_new:3d} fam_total={len(per_family[fam]):4d} {time.time() - tw:5.1f}s")
  finally:
    tcg.do_to_program = orig
  return per_family, hash_fams, rejects, failures, wlog


def dedup_pools(per_family, hash_fams, phase1: set[str]):
  """Global dedup -> pools {fam: [rec]} + counters. Guarantees: no Phase-1 hash, no pretrain<->virgin shared hash, no dup hash."""
  import collections
  dropped = {"phase1_overlap": collections.Counter(), "pretrain_virgin_boundary": collections.Counter(), "same_role_collision": collections.Counter()}
  seen, pools = set(), {}
  for fam, recs in per_family.items():
    pool = []
    for h, rec in recs.items():
      fl = hash_fams[h]
      if h in phase1: dropped["phase1_overlap"][fam] += 1; continue
      if len({SPLIT_ROLE[f] for f in fl}) > 1: dropped["pretrain_virgin_boundary"][fam] += 1; continue
      if h in seen or fl[0] != fam: dropped["same_role_collision"][fam] += 1; continue
      seen.add(h); pool.append(rec)
    pools[fam] = pool
  return pools, {k: dict(v) for k, v in dropped.items()}


def _select(pool: list[dict], quota: int) -> list[dict]:
  """Round-robin over workloads (diverse), capture order preserved."""
  if quota <= 0 or len(pool) <= quota: return pool
  qs: dict[str, list] = {}
  for r in pool: qs.setdefault(r["workload"], []).append(r)
  sel, lst = [], list(qs.values())
  while len(sel) < quota and any(lst):
    for q in lst:
      if q and len(sel) < quota: sel.append(q.pop(0))
  ids = {id(r) for r in sel}
  return [r for r in pool if id(r) in ids]


def write_corpus(out: Path, recs_by_fam: dict, role: str, meta: dict) -> dict:
  out.mkdir(parents=True, exist_ok=True)
  for p in out.glob("*.pkl"): p.unlink()
  kernels = []
  for fam, recs in recs_by_fam.items():
    for r in recs:
      (out / r["ast_file"]).write_bytes(pickle.dumps(r["_ast"]))
      kernels.append({k: v for k, v in r.items() if not k.startswith("_")})
  sha = subprocess.run(["git", "-C", str(REPO / "tinygrad-target"), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
  idx = {"preset": f"track_c_{role}", "tinygrad_sha": sha, "created_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
         "count": len(kernels), "families": {f: len(v) for f, v in recs_by_fam.items()},
         "split_roles": {f: SPLIT_ROLE[f] for f in recs_by_fam}, "device": os.environ.get("DEV"), "renderer_arch": meta.get("arch"),
         "seed": meta.get("seed"), "filters": meta.get("filters"), "kernels": kernels}
  (out / "index.json").write_text(json.dumps(idx, indent=1))
  return idx


def hash_digest(hashes) -> str:
  return hashlib.sha256("\n".join(sorted(hashes)).encode()).hexdigest()


def main(argv=None) -> int:
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument("--out-pretrain", type=Path, default=JEPA_LAB / "data" / "track_c_pretrain_corpus")
  ap.add_argument("--out-virgin", type=Path, default=JEPA_LAB / "data" / "track_c_virgin_corpus")
  ap.add_argument("--families", default=",".join(TRACK_C_FAMILIES), help="comma list (aliases: mobilenet, mamba, gqa, mla)")
  ap.add_argument("--phase1-index", type=Path, default=JEPA_LAB / "data" / "phase1_corpus" / "index.json")
  ap.add_argument("--seed", type=int, default=6006); ap.add_argument("--arch", default="sm_120")
  ap.add_argument("--max-workloads", type=int, default=0, help="per family (0 = all)")
  ap.add_argument("--pretrain-quota", type=int, default=250); ap.add_argument("--virgin-quota", type=int, default=120)
  ap.add_argument("--min-numel", type=int, default=4096); ap.add_argument("--max-buf-bytes", type=int, default=256 * MiB)
  ap.add_argument("--summary", type=Path)
  args = ap.parse_args(argv)
  assert os.environ.get("DEV") == "NULL", "virgin_workloads capture must run with DEV=NULL (compile-free, GPU-free)"
  t0 = time.time()
  fams = tuple(dict.fromkeys(canon_family(f) for f in args.families.split(",") if f.strip()))
  bad = [f for f in fams if f not in _GENERATORS]
  if bad: raise SystemExit(f"unknown families {bad}")
  phase1 = load_phase1_hashes(args.phase1_index)
  per_family, hash_fams, rejects, failures, wlog = capture_families(fams, args.seed, args.max_workloads, args.min_numel,
                                                                     args.max_buf_bytes, args.arch)
  pools, dropped = dedup_pools(per_family, hash_fams, phase1)
  sel = {f: _select(pools[f], args.pretrain_quota if SPLIT_ROLE[f] == "unlabeled_pretrain" else args.virgin_quota) for f in fams}
  filt = {"min_numel": args.min_numel, "max_buf_bytes": args.max_buf_bytes, "pretrain_quota": args.pretrain_quota, "virgin_quota": args.virgin_quota}
  meta = {"arch": args.arch, "seed": args.seed, "filters": filt}
  pre = {f: v for f, v in sel.items() if SPLIT_ROLE[f] == "unlabeled_pretrain"}
  vir = {f: v for f, v in sel.items() if SPLIT_ROLE[f] == "virgin_ood"}
  res = {"families": {f: len(v) for f, v in sel.items()}, "phase1_hashes": len(phase1)}
  all_new = [r["kernel_hash"] for v in sel.values() for r in v]
  overlap = sorted(set(all_new) & phase1)
  pv = sorted({r["kernel_hash"] for v in pre.values() for r in v} & {r["kernel_hash"] for v in vir.values() for r in v})
  res.update(phase1_overlap=len(overlap), phase1_overlap_frac=(len(overlap) / max(1, len(all_new))), pretrain_virgin_overlap=len(pv),
             duplicate_hashes=len(all_new) - len(set(all_new)))
  if pre:
    idx = write_corpus(args.out_pretrain, pre, "unlabeled_pretrain", meta); res["pretrain_corpus"] = str(args.out_pretrain)
    res["pretrain_count"] = idx["count"]
  if vir:
    idx = write_corpus(args.out_virgin, vir, "virgin_ood", meta); res["virgin_corpus"] = str(args.out_virgin)
    vh = [k["kernel_hash"] for k in idx["kernels"]]
    lock = {"locked": True, "families": list(vir), "count": len(vh), "kernel_hash_sha256": hash_digest(vh),
            "created_at": idx["created_at"], "policy": "virgin OOD: never pretrained / trained / tuned / selected on; labeled once on GPU; "
            "evaluated ONCE at the end (ssl_pretrain.py --mode evaluate --final-virgin-eval)", "kernel_hashes": sorted(vh)}
    (args.out_virgin / "virgin_ood_lock.json").write_text(json.dumps(lock, indent=1))
    res["virgin_count"] = len(vh); res["virgin_lock_sha256"] = lock["kernel_hash_sha256"]
  from tinygrad import Device
  cuda_opened = any(d.split(":")[0] in ("CUDA", "NV") for d in Device._opened_devices)
  res.update(cuda_device_opened=cuda_opened, opened_devices=sorted(Device._opened_devices), failures=len(failures),
             elapsed_s=round(time.time() - t0, 1), dev=os.environ.get("DEV"), cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"))
  full = {**res, "unique_in_family": {f: len(v) for f, v in per_family.items()}, "pool_after_dedup": {f: len(v) for f, v in pools.items()},
          "dropped": dropped, "rejects": {f: dict(v) for f, v in rejects.items()}, "failure_list": failures, "workloads": wlog}
  for d in ([args.out_pretrain] if pre else []) + ([args.out_virgin] if vir else []):
    (d / "capture_meta.json").write_text(json.dumps(full, indent=1, default=str))
  if args.summary: args.summary.parent.mkdir(parents=True, exist_ok=True); args.summary.write_text(json.dumps(full, indent=1, default=str))
  print(json.dumps(res))
  ok = not overlap and not pv and res["duplicate_hashes"] == 0 and not cuda_opened
  return 0 if ok else 3


if __name__ == "__main__":
  sys.exit(main())
