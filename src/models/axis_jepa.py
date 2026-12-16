"""Axis-token graph JEPA. All horizons share the same residual dynamics."""
import math
from dataclasses import dataclass, fields

import torch
from torch import nn

from .dataset import GraphBatch, N_SLOTS, collate_graphs, graph_to_tensors
from .graph_encoder import GraphEncoder, scatter_softmax
from .jepa_world_model import ActionEncoder, InvDynHead, make_sigreg
from .v3_action_vocab import ActionVocab

MAX_AXES = 16


def extract_axis_features(g_dict):
  gf = g_dict.get('graph_features', {})
  shape = gf.get('full_shape', [])[:MAX_AXES]
  types, red = gf.get('axis_types', []), gf.get('reduce_mask', [])
  ranges = [(i,n) for i,n in enumerate(g_dict['nodes']) if n.get('op') == 'RANGE']
  idx = torch.full((MAX_AXES,), -1, dtype=torch.long)
  typ, is_red = torch.zeros_like(idx), torch.zeros_like(idx)
  lengths = torch.zeros(MAX_AXES)
  for k,s in enumerate(shape):
    # First compatible unused RANGE in serialization order. Missing metadata
    # is a wildcard, but don't steal a contradictory match from a later slot.
    nd = {}
    for j,(i,n) in enumerate(ranges):
      if k < len(types) and n.get('axis_type', types[k]) != types[k]: continue
      if k < len(red) and n.get('is_reduce', red[k]) != red[k]: continue
      idx[k], nd = ranges.pop(j)
      break
    typ[k] = max(0, min(9, int(types[k] if k < len(types) else nd.get('axis_type', 0))))
    is_red[k] = int(bool(red[k] if k < len(red) else nd.get('is_reduce', False)))
    lengths[k] = math.log2(max(1, s)) / 16
  return dict(axis_node_idx=idx, axis_type=typ, axis_is_red=is_red, axis_log2_len=lengths,
              axis_mask=torch.arange(MAX_AXES) < len(shape))


@dataclass
class AxisGraphBatch:
  graph: GraphBatch
  axis_node_idx: torch.Tensor
  axis_type: torch.Tensor
  axis_is_red: torch.Tensor
  axis_log2_len: torch.Tensor
  axis_mask: torch.Tensor
  memory: torch.Tensor

  def to(self, device): return AxisGraphBatch(*(getattr(self, f.name).to(device) for f in fields(self)))


def axis_graph_tensors(g, tensors=None):
  return {**(graph_to_tensors(g) if tensors is None else tensors), **extract_axis_features(g),
          'memory':torch.tensor([n.get('op') in ('LOAD','STORE') for n in g['nodes']], dtype=torch.bool)}


def collate_axis_graphs(graphs, gpu_specs, scaler=None):
  gs = [axis_graph_tensors(g) if 'nodes' in g else g for g in graphs]
  graph = collate_graphs(gs, gpu_specs, scaler)
  slots = {k:torch.stack([g[k] for g in gs]) for k in ('axis_node_idx','axis_type','axis_is_red','axis_log2_len','axis_mask')}
  idx = slots['axis_node_idx']
  offsets = torch.tensor([0]+[g['num_nodes'] for g in gs[:-1]]).cumsum(0)
  slots['axis_node_idx'] = torch.where(idx >= 0, idx + offsets[:,None], -1)
  return AxisGraphBatch(graph, **slots, memory=torch.cat([g['memory'] for g in gs]))


def mlp(n, d):
  return nn.Sequential(nn.Linear(n, 2*d), nn.GELU(), nn.LayerNorm(2*d), nn.Linear(2*d, d))


class AxisGraphEncoder(GraphEncoder):
  def __init__(self, d_model=256, layers=4, heads=8, ffn_mult=3, dropout=0.):
    d = d_model
    super().__init__(d, d, layers, heads, ffn_mult, dropout)  # shared EdgeAttnLayer stack
    self.head = mlp(5*d, d)
    self.red = nn.Embedding(2,d)
    self.length = nn.Linear(1,d)
    self.pos = nn.Embedding(MAX_AXES,d)
    self.axis_head = nn.Sequential(nn.LayerNorm(d), mlp(d,d))
    self.empty_axis_tok = nn.Parameter(torch.randn(d)*.02)

  def forward(self, batch):
    g = batch.graph
    x = self.node_embed(g)
    s,t = g.edge_index
    src, dst = torch.cat((s,t)), torch.cat((t,s))
    et = torch.cat((g.edge_slot, g.edge_slot+N_SLOTS))
    for layer in self.layers: x = layer(x,src,dst,et)
    x = self.final_ln(x).float()
    b,B = g.batch,g.num_graphs
    def pool(v): return v.new_zeros(B,v.size(1)).index_add_(0,b,v)
    att = pool(scatter_softmax(self.pool_gate(x), b, B)*x)
    mean = pool(x)/pool(torch.ones_like(x[:,:1])).clamp_min(1)
    mx = x.new_full((B,self.d), -torch.inf).scatter_reduce_(0,b[:,None].expand_as(x),x,'amax')
    mem = batch.memory[:,None].float()
    ctx = self.ctx(torch.cat((g.gsum,g.gpu),-1))
    glob = self.head(torch.cat((att,mean,mx.masked_fill(mx.isneginf(),0),pool(mem*x)/pool(mem).clamp_min(1),ctx),-1))
    # The extra zero row also makes an entirely empty input DAG safe.
    ax = torch.cat((x,x.new_zeros(1,self.d)))[batch.axis_node_idx]
    ax = ax + self.ax_emb(batch.axis_type) + self.red(batch.axis_is_red) + self.pos.weight
    ax = self.axis_head(ax + self.length(batch.axis_log2_len[...,None]))
    ax = torch.where(batch.axis_mask[...,None], ax, self.empty_axis_tok)
    return torch.cat((glob[:,None],ax),1), batch.axis_mask


class AxisLatentPredictor(nn.Module):
  def __init__(self, d_model=256, d_action=128, heads=8, layers=2):
    super().__init__()
    d = d_model
    # Inactive tokens otherwise have permutation symmetry and cannot predict
    # which slot will become active on a SPLIT.
    self.slot_pos = nn.Parameter(torch.randn(1,MAX_AXES+1,d)*.02)
    self.target_axis_proj = nn.Linear(d_action,d)
    self.swap_dst_proj = nn.Linear(d_action,d)
    self.tc_global_proj = nn.Linear(d_action,d)
    self.film = nn.ModuleList(nn.Linear(d_action,2*d) for _ in range(layers))
    self.blocks = nn.ModuleList(nn.TransformerEncoderLayer(d,heads,3*d,dropout=0.,activation='gelu',
                                                        batch_first=True,norm_first=True) for _ in range(layers))
    self.norm, self.out, self.active = nn.LayerNorm(d), nn.Linear(d,d), nn.Linear(d,1)
    self.register_buffer('slots',torch.arange(MAX_AXES+1),persistent=False)

  def step(self, Z, a_emb, a_dict):
    op,axis = a_dict['op'],a_dict['axis']
    dst = a_dict.get('swap_dst')
    if dst is None: dst = a_dict['log_arg'].round().long().clamp(0,15)
    indices = torch.stack((axis+1,dst+1,torch.zeros_like(axis)),1)
    valid = torch.stack((axis>=0,(op==4)&(dst>=0),op==1),1)
    routing = (indices[:,None,:]==self.slots[None,:,None]) & valid[:,None,:]
    updates = torch.stack((self.target_axis_proj(a_emb),self.swap_dst_proj(a_emb),self.tc_global_proj(a_emb)),1)
    h = Z + self.slot_pos + torch.bmm(routing.to(updates.dtype),updates)
    for film,block in zip(self.film,self.blocks):
      scale,shift = film(a_emb[:,None]).chunk(2,-1)
      h = block(h*(1+scale)+shift)
    h = self.norm(h)
    return Z+self.out(h), self.active(h[:,1:]).squeeze(-1)

  forward = step

  def rollout(self, Z_0, a_embs, a_dicts):
    """Batch-major tensors or sequences of per-step tensors/dicts -> [B,H,17,d], [B,H,16]."""
    if torch.is_tensor(a_embs): a_embs = a_embs.unbind(1)
    if isinstance(a_dicts,dict): a_dicts = [{k:v[:,i] for k,v in a_dicts.items()} for i in range(len(a_embs))]
    if not 1 <= len(a_embs) <= 12: raise ValueError('expected 1..12 steps')
    states, logits, z = [], [], Z_0
    for emb,a in zip(a_embs,a_dicts,strict=True):
      z,l = self.step(z,emb,a)
      states.append(z); logits.append(l)
    return torch.stack(states,1),torch.stack(logits,1)


class ActionPolicyHead(nn.Module):
  """Compute both axis roles in one GEMM, then gather scalars, never [B,V,d]."""
  def __init__(self, vocab: ActionVocab, d_model=256):
    super().__init__()
    self.global_score = nn.Linear(d_model,len(vocab))
    self.role_score = nn.Linear(d_model,2*len(vocab),bias=False)
    idx = torch.cat((vocab.axis,vocab.swap_dst))
    self.register_buffer('indices',idx.clamp(0,15)[None,None,:])
    self.register_buffer('missing',(idx<0)|(idx>=16))

  def forward(self,Z):
    scores = self.role_score(Z[:,1:]).gather(1,self.indices.expand(len(Z),-1,-1)).squeeze(1)
    target,dst = scores.masked_fill(self.missing,0).chunk(2,-1)
    return self.global_score(Z[:,0])+target+dst


class AxisInvDynHead(InvDynHead):
  def __init__(self,d_model=256):
    super().__init__(d_model,2*d_model)
    self.slot = nn.Linear(d_model,1)

  def forward(self,z,z1):
    pred = super().forward(z[:,0],z1[:,0])
    pred['axis'] = pred['axis'] + self.slot(z1[:,1:]-z[:,1:]).squeeze(-1)
    return pred


class AxisCriticHead(nn.Module):
  def __init__(self,d_model=256):
    super().__init__()
    self.gate = nn.Linear(d_model,1)
    self.net = nn.Sequential(mlp(6*d_model,d_model),nn.Linear(d_model,2))

  def pool(self,z,mask):
    axes = z[:,1:]
    scores = self.gate(axes).float().squeeze(-1).masked_fill(~mask,-1e9)
    weights = scores.softmax(-1)*mask
    return torch.cat((z[:,0],(axes*weights[...,None]).sum(1)),1)

  def forward(self,Z,Z_0,axis_mask,root_mask=None):
    if root_mask is None: root_mask = axis_mask
    x = torch.cat((self.pool(Z,axis_mask),self.pool(Z_0,root_mask),self.pool(Z-Z_0,axis_mask|root_mask)),1)
    return self.net(x).float().unbind(-1)


def sig_features(z,mask):
  m = mask[...,None]
  return torch.cat((z[:,0],(z[:,1:]*m).sum(1)/m.sum(1).clamp_min(1)),1)


def token_mean(values,mask):
  return (values[...,0]+(values[...,1:]*mask).sum(-1))/(1+mask.sum(-1))


def rollout_divergence(Z_hat,Z_true,H,axis_mask=None):
  """Mean token L2 / H. Pass the true mask when the state has inactive axes."""
  distances = (Z_hat-Z_true).float().norm(dim=-1)
  return (distances.mean(-1) if axis_mask is None else token_mean(distances,axis_mask))/H


class AxisGraphJEPA(nn.Module):
  def __init__(self,vocab,d_model=256,heads=8,layers=4,d_action=128,sig_num_slices=1024):
    super().__init__()
    self.encoder = AxisGraphEncoder(d_model,layers,heads)
    self.action_encoder = ActionEncoder(d_action)
    self.predictor = AxisLatentPredictor(d_model,d_action,heads)
    self.policy = ActionPolicyHead(vocab,d_model)
    self.invdyn = AxisInvDynHead(d_model)
    self.critic = AxisCriticHead(d_model)
    self.sigreg = make_sigreg(sig_num_slices,n_points=17)

  def encode(self,batch): return self.encoder(batch)

  def forward(self,batch,actions):
    z,mask = self.encode(batch)
    states,logits = self.predictor.rollout(z,self.action_encoder(actions),actions)
    return z,mask,states,logits
