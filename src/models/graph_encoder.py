"""GraphEncoder E_theta: kernel UOp graph (+ gpu_spec) -> z in R^256 (Worker 4A, Phase 2). Pure PyTorch.

4-layer edge-conditioned graph transformer (sparse attention over the UOp DAG edges, both directions):
  * pre-LN, multi-head attention restricted to graph neighbours, per-head additive operand-slot/direction edge bias,
    slot/direction embeddings added to keys & values (edge-conditioned messages), plus a gated self path;
  * residual FFN (GELU, 3x);
  * readout = [attentive pool | mean pool | max pool] (+ standardized graph summary + gpu_spec) -> MLP -> z (dim 256).
Scatter softmax / aggregation are computed in fp32 so the module is bf16-autocast safe.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .dataset import (OP_VOCAB, DTYPE_VOCAB, N_ACCESS, N_AXIS_TYPE, N_SLOTS, NODE_CONT_DIM, GSUM_DIM, GPU_SPEC_DIM, GraphBatch)

N_EDGE_TYPES = 2 * N_SLOTS          # (slot, direction): forward src->dst = slot, reverse dst->src = N_SLOTS + slot

def scatter_softmax(scores: torch.Tensor, index: torch.Tensor, n: int) -> torch.Tensor:
  """softmax of scores [E, H] grouped by index [E] over n groups (fp32)."""
  s = scores.float()
  mx = torch.full((n, s.shape[1]), -float("inf"), device=s.device).scatter_reduce(0, index[:, None].expand_as(s), s, "amax", include_self=True)
  ex = (s - mx[index]).exp()
  den = torch.zeros((n, s.shape[1]), device=s.device).index_add_(0, index, ex)
  return ex / den[index].clamp_min(1e-20)

class EdgeAttnLayer(nn.Module):
  def __init__(self, d: int, heads: int, ffn_mult: int = 4, dropout: float = 0.0):
    super().__init__()
    assert d % heads == 0
    self.d, self.h, self.dh = d, heads, d // heads
    self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
    self.qkv = nn.Linear(d, 3 * d)
    self.self_v = nn.Linear(d, d)
    self.out = nn.Linear(d, d)
    self.edge_kv = nn.Embedding(N_EDGE_TYPES, 2 * d)
    self.edge_bias = nn.Embedding(N_EDGE_TYPES, heads)
    self.ffn = nn.Sequential(nn.Linear(d, ffn_mult * d), nn.GELU(), nn.Linear(ffn_mult * d, d))
    self.drop = nn.Dropout(dropout)
    nn.init.normal_(self.edge_kv.weight, std=0.02); nn.init.zeros_(self.edge_bias.weight)

  def forward(self, x: torch.Tensor, src: torch.Tensor, dst: torch.Tensor, etype: torch.Tensor) -> torch.Tensor:
    n = x.shape[0]
    h = self.ln1(x)
    q, k, v = self.qkv(h).chunk(3, dim=-1)
    ek, ev = self.edge_kv(etype).chunk(2, dim=-1)
    qe = q[dst].view(-1, self.h, self.dh)
    ke = (k[src] + ek).view(-1, self.h, self.dh)
    ve = (v[src] + ev).view(-1, self.h, self.dh)
    score = (qe * ke).sum(-1) / math.sqrt(self.dh) + self.edge_bias(etype)
    att = scatter_softmax(score, dst, n)                                  # [E, H] fp32
    msg = (att[..., None] * ve.float()).reshape(-1, self.d)
    agg = torch.zeros((n, self.d), device=x.device, dtype=torch.float32).index_add_(0, dst, msg)
    upd = self.out(agg.to(h.dtype) + self.self_v(h))
    x = x + self.drop(upd)
    x = x + self.drop(self.ffn(self.ln2(x)))
    return x

class GraphEncoder(nn.Module):
  def __init__(self, d_model: int = 256, z_dim: int = 256, layers: int = 4, heads: int = 8, ffn_mult: int = 3, dropout: float = 0.0):
    super().__init__()
    self.d, self.z_dim = d_model, z_dim
    self.op_emb = nn.Embedding(OP_VOCAB, d_model)
    self.dt_emb = nn.Embedding(len(DTYPE_VOCAB), d_model)
    self.acc_emb = nn.Embedding(N_ACCESS, d_model)
    self.ax_emb = nn.Embedding(N_AXIS_TYPE, d_model)
    self.cont = nn.Linear(NODE_CONT_DIM, d_model)
    self.in_ln = nn.LayerNorm(d_model)
    self.layers = nn.ModuleList([EdgeAttnLayer(d_model, heads, ffn_mult, dropout) for _ in range(layers)])
    self.final_ln = nn.LayerNorm(d_model)
    self.pool_gate = nn.Sequential(nn.Linear(d_model, d_model // 2), nn.GELU(), nn.Linear(d_model // 2, 1))
    self.ctx = nn.Sequential(nn.Linear(GSUM_DIM + GPU_SPEC_DIM, d_model), nn.GELU(), nn.Linear(d_model, d_model))
    self.head = nn.Sequential(nn.Linear(4 * d_model, 2 * d_model), nn.GELU(), nn.LayerNorm(2 * d_model), nn.Linear(2 * d_model, z_dim))

  def node_embed(self, g: GraphBatch) -> torch.Tensor:
    c = g.x_cat
    x = self.op_emb(c[:, 0]) + self.dt_emb(c[:, 1]) + self.acc_emb(c[:, 2]) + self.ax_emb(c[:, 3]) + self.cont(g.x_cont)
    return self.in_ln(x)

  def forward(self, g: GraphBatch) -> torch.Tensor:
    x = self.node_embed(g)
    s, d = g.edge_index[0], g.edge_index[1]
    src = torch.cat([s, d]); dst = torch.cat([d, s])
    et = torch.cat([g.edge_slot, g.edge_slot + N_SLOTS])
    for layer in self.layers: x = layer(x, src, dst, et)
    x = self.final_ln(x)
    B, b = g.num_graphs, g.batch
    xf = x.float()
    w = scatter_softmax(self.pool_gate(x).float(), b, B)                   # [N, 1]
    att = torch.zeros((B, self.d), device=x.device).index_add_(0, b, w * xf)
    cnt = torch.zeros((B,), device=x.device).index_add_(0, b, torch.ones_like(b, dtype=torch.float32)).clamp_min(1)[:, None]
    mean = torch.zeros((B, self.d), device=x.device).index_add_(0, b, xf) / cnt
    mx = torch.full((B, self.d), -float("inf"), device=x.device).scatter_reduce(0, b[:, None].expand_as(xf), xf, "amax", include_self=True)
    mx = torch.where(torch.isfinite(mx), mx, torch.zeros_like(mx))
    ctx = self.ctx(torch.cat([g.gsum, g.gpu], -1).to(x.dtype))
    return self.head(torch.cat([att.to(x.dtype), mean.to(x.dtype), mx.to(x.dtype), ctx], -1))

def count_params(m: nn.Module) -> int:
  return sum(p.numel() for p in m.parameters())
