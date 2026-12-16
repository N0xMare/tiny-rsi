"""Train and evaluate the v3 axis model. Run via python -m models.train_v3.

SSL uses an explicit column allowlist, never the speed/validity columns. Each
terminal contributes one root-prefix chain. Only states with enumerated legal
sets receive policy supervision. On legacy traces we additionally report a
separate observed-sibling proxy, not exhaustive legality ground truth.
"""
import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import queue
import sys
import threading
import time

import lance
import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

if __package__ in (None, ''): sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from models.axis_jepa import (AxisGraphJEPA, axis_graph_tensors, collate_axis_graphs, rollout_divergence,
                              sig_features, token_mean)
from models.dataset import (JEPA_LAB, FeatureScaler, KernelGroupBatchSampler, TraceStore, collate_actions,
                            deserialize_graph, load_splits)
from models.jepa_world_model import critic_loss, effective_rank, invdyn_loss, pairwise_rank_loss
from models.v3_action_vocab import ActionVocab, DEFAULT_VOCAB, canonical_replay_key

DATA = JEPA_LAB/'data'
GPU_5060TI = 'GPU-09046acc-1f65-978a-ea60-bcc39589ef07'
EXCLUDED = {'llama','whisper','moe_synth','vit','mamba_ssm'}
SSL_COLUMNS = ['kernel_hash','model_family','transition_id','step','gpu_id','gpu_spec','uop_graph_t','uop_graph_t1',
               'opt_action','applied_opts_json','legal_replays_json','legal_replays','backend_mode']


def ssl_partition(ds, splits, val_fraction, lock):
  """Check the whole input before decoding a graph. Keep kernel siblings together."""
  if not 0 < val_fraction < 1: raise ValueError('expected 0 < ssl-val-frac < 1')
  held = set().union(*(v for k,v in splits['_sets'].items() if k != 'train'))
  if not lock.is_file(): raise ValueError('leakage guard: missing virgin lock')
  held.update(json.loads(lock.read_text())['kernel_hashes'])
  kernels = set()
  for batch in ds.to_batches(columns=['kernel_hash','model_family']):
    for kh,family in zip(*[x.to_pylist() for x in batch.columns]):
      canonical = splits.get('kernel_to_family',{}).get(kh)
      if not kh or not family or kh in held or family in EXCLUDED or canonical in EXCLUDED:
        raise ValueError(f'leakage guard: forbidden SSL row {kh} / {family}')
      kernels.add(kh)
  if len(kernels)<2: raise ValueError('need two or more SSL kernels for hash holdout')
  ordered = sorted(kernels,key=lambda k:hashlib.sha256(('ssl-val:'+k).encode()).digest())
  val = set(ordered[:min(len(kernels)-1,max(1,round(val_fraction*len(kernels))))])
  return {'ssl_train':kernels-val, 'ssl_val':val}


def read_rows(ds, allowed, ssl, gpu_id):
  cols = SSL_COLUMNS if ssl else SSL_COLUMNS + ['valid','log_speedup']
  if gpu_id and 'gpu_id' not in ds.schema.names: raise ValueError('missing gpu_id')
  for batch in ds.to_batches(columns=[k for k in cols if k in ds.schema.names],batch_size=512):
    for r in batch.to_pylist():
      if r['kernel_hash'] not in allowed or (gpu_id and r['gpu_id'] != gpu_id): continue
      if r.get('backend_mode','cuda_nvrtc') != 'cuda_nvrtc': continue
      yield r


class AxisStore(TraceStore):
  """Lazy-decoded tensor store (compressed blobs in RAM; decoded on demand + cached). Partition prefix joins by GPU + kernel."""
  _MAX_CACHE = 250000

  def _add(self, blob):
    if not blob: return None
    raw = bytes(blob)
    key = hashlib.blake2b(raw,digest_size=16).digest()
    if key not in self._blobs: self._blobs[key] = raw
    return key

  def get_graph(self, key):
    g = self.graphs.get(key)
    if g is None:
      g = axis_graph_tensors(deserialize_graph(self._blobs[key]))
      if len(self.graphs) >= self._MAX_CACHE:
        for old in list(self.graphs.keys())[:self._MAX_CACHE // 4]:
          del self.graphs[old]
      self.graphs[key] = g
    return g

  def train_gsums(self):
    keys = sorted(self._blobs.keys())
    if len(keys) > 20000:
      stride = max(1, len(keys) // 20000)
      keys = keys[::stride][:20000]
    if not keys: return torch.zeros((1, 24))
    return torch.stack([self.get_graph(k)['gsum'] for k in keys])

  def __init__(self, rows, split, vocab, families):
    self.ssl = split.startswith('ssl_')
    self._blobs = {}
    self.legal, self.observed = {}, defaultdict(set)
    def stream():
      for raw in rows:
        yield raw  # TraceStore appends the normalized transition before resuming here
        r = self.rows[-1]
        r['gpu_id'] = raw.get('gpu_id','')
        r['group'] = (r['kernel_hash'],r['gpu_id'])
        state = (r['group'],r['g_t'])
        legal = raw.get('legal_replays_json') or raw.get('legal_replays')
        if legal is not None and state not in self.legal:
          self.legal[state] = vocab.legal_mask_from_replays(json.loads(legal) if isinstance(legal,str) else legal)
        applied = r.pop('applied')
        r['path'] = tuple(canonical_replay_key(a['replay'] if isinstance(a,dict) and 'replay' in a else a) for a in applied)
        if not self.ssl and r['path']:
          aid = vocab.key_to_id.get(r['path'][-1],-1)
          if aid >= 0: self.observed[state].add(aid)
    super().__init__(stream(),split,families)
    if not self.rows: raise ValueError(f'no rows for {split}')
    if any(not r['g_t'] for r in self.rows): raise ValueError('missing parent graph')
    if self.ssl and any((r['group'],r['g_t']) not in self.legal for r in self.rows):
      raise ValueError('SSL requires legal_replays_json for every parent')
    self.proxy = {}
    for key,ids in self.observed.items():
      mask = torch.zeros(len(vocab),dtype=torch.bool)
      mask[list(ids)] = True
      self.proxy[key] = mask
    self.observed.clear()
    idx = {(r['group'],r['path']):i for i,r in enumerate(self.rows) if r['path']}
    self.chains = []
    for i,r in enumerate(self.rows):
      path = r.pop('path')
      chain = [i]
      while len(path)>1 and len(chain)<(8 if self.ssl else 4):
        path = path[:-1]
        parent = idx.get((r['group'],path))
        if parent is None: break
        chain.append(parent)
      self.chains.append({'rows':chain[::-1]})


def attach_legal_labels(store, path, vocab):
  """Join an offline enumeration sidecar on (kernel, GPU, serialized parent).

  No performance columns are scanned. Missing parents remain unsupervised;
  never combine sampled siblings with complete labels in one metric.
  """
  parents = {(r['group'],r['g_t']) for r in store.rows}
  dataset = lance.dataset(str(path))
  for batch in dataset.to_batches(columns=['kernel_hash','gpu_id','uop_graph_t','legal_replays_json']):
    for r in batch.to_pylist():
      digest = hashlib.blake2b(r['uop_graph_t'],digest_size=16).digest()
      state = ((r['kernel_hash'],r['gpu_id']),digest)
      if state not in parents: continue
      label = vocab.legal_mask_from_replays(json.loads(r['legal_replays_json']))
      if state in store.legal and not torch.equal(label,store.legal[state]):
        raise ValueError('conflicting legal enumeration for parent')
      store.legal[state] = label
  if not store.legal: raise ValueError(f'no legal-label matches for {store.split}')


def fit_scaler(store):
  if store.split not in ('train','ssl_train'): raise ValueError('leakage guard: non-train scaler fit')
  return FeatureScaler.fit(store.train_gsums(),'train')


def batches(store, args, epoch=None):
  sampler = KernelGroupBatchSampler(store.chains,store,args.batch_size,min(4,args.batch_size),epoch is not None,args.seed+(epoch or 0))
  for i,indices in enumerate(sampler):
    if epoch is not None and args.max_steps_per_epoch and i >= args.max_steps_per_epoch: break
    yield [[store.rows[j] for j in store.chains[k]['rows']] for k in indices]


def collate(store, chains, scaler, device, seen_policy=None):
  """One disjoint-union encoding of all unique graph/device pairs per batch."""
  B,H = len(chains),max(map(len,chains))
  lookup, groups, roots = {},{},{}
  graphs, specs, source, dest, positions, acts, k_ids = [],[],[],[],[],[],[]
  def intern(r,key):
    if key is None: return -1
    state = (r['group'],key)
    if state not in lookup:
      lookup[state] = len(graphs)
      graphs.append(store.get_graph(key)); specs.append(r['gpu'])
    return lookup[state]
  for b,chain in enumerate(chains):
    group = chain[0]['group']
    k_ids.append(groups.setdefault(group,len(groups)))
    roots.setdefault(group,intern(chain[0],chain[0]['g_t']))
    for h,r in enumerate(chain):
      acts.append(r['action'])
      source.append(intern(r,r['g_t']))
      dest.append(intern(r,r['g_t1'] or (chain[h+1]['g_t'] if h+1<len(chain) else None)))
      positions.append(b*H+h)
    acts.extend([None]*(H-len(chain)))
  def ids(xs): return torch.tensor(xs,device=device,dtype=torch.long)
  def targets(table):
    keys = [k for k in lookup if k in table and (seen_policy is None or k not in seen_policy)]
    if seen_policy is not None: seen_policy.update(keys)
    return (ids([lookup[k] for k in keys]),torch.stack([table[k] for k in keys]).to(device)) if keys else (None,None)
  root = [lookup[(c[0]['group'],c[0]['g_t'])] for c in chains]
  sig = sorted((set(dest)-{-1}-set(root))|set(roots.values()))
  term = ids([b*H+len(c)-1 for b,c in enumerate(chains)])
  batch = dict(graphs=collate_axis_graphs(graphs,specs,scaler).to(device), root=ids(root), sig=ids(sig),
               source=ids(source), dest=ids(dest), positions=ids(positions), term=term, kids=ids(k_ids),
               terminal=ids([lookup[(c[-1]['group'],c[-1]['g_t1'])] if c[-1]['g_t1'] else -1 for c in chains]),
               legal=targets(store.legal),proxy=targets(store.proxy) if not store.legal and seen_policy is not None else (None,None),
               actions={k:v.view(B,H).to(device) for k,v in collate_actions(acts).items()})
  if not store.ssl:
    for k in ('y','valid','y_ok'): batch[k] = torch.tensor([c[-1][k] for c in chains],device=device)
  return batch


def forward_batch(model,b,args,train):
  use_bf16 = (args.device == 'cuda' and torch.cuda.is_available())
  with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=use_bf16):
    z,mask = model.encode(b['graphs'])
    root,a = b['root'],b['actions']
    z0,m0 = z[root],mask[root]
    rollout,active = model.predictor.rollout(z0,model.action_encoder(a),a)
    pred,active = rollout.flatten(0,1),active.flatten(0,1)
    ok = b['dest'] >= 0
    dst,src,pos = b['dest'][ok],b['source'][ok],b['positions'][ok]
    loss = z.float().sum()*0
    stats = {}
    if train and len(pos):
      target,hat,m = z[dst].float(),pred[pos].float(),mask[dst]
      mse = token_mean((hat-target).square().mean(-1),m)
      cosine = token_mean(1-F.cosine_similarity(hat,target,dim=-1),m)
      loss = (mse+cosine).mean()+.5*F.binary_cross_entropy_with_logits(active[pos].float(),m.float())
      inv,_ = invdyn_loss(model.invdyn(z[src],z[dst]),{k:v.flatten()[pos] for k,v in a.items()})
      loss = loss + args.lambda_inv*inv
    if not train and len(pos):
      inv = model.invdyn(z[src],z[dst])
      # Aggregate counts, not batch means (variable-length chains, missing axes).
      for field in ('op','axis'):
        label = a[field].flatten()[pos] - int(field=='op')
        defined = label >= 0
        correct = (inv[field].argmax(-1)==label) & defined
        stats[f'invdyn_{field}_acc'] = torch.stack([correct.sum(),defined.sum()]).cpu().numpy()
    if train:
      s = b['sig']
      loss = loss + args.lambda_sig*model.sigreg(sig_features(z[s],mask[s]).float())
    policy = None
    lookup,labels = b['legal']
    if lookup is not None: policy = (model.policy(z[lookup]).float(),labels)
    if train and policy is not None:
      pol = F.binary_cross_entropy_with_logits(policy[0],labels.float())
      # A leaf without an enumerated successor set is unknown, not all-negative.
      rev = lookup.new_full((len(z),),-1)
      rev[lookup] = torch.arange(len(lookup),device=z.device)
      known = rev[dst]>=0
      if known.any(): pol = pol+.5*F.binary_cross_entropy_with_logits(model.policy(pred[pos[known]]).float(),labels[rev[dst[known]]].float())
      loss = loss+args.lambda_policy*pol
    elif not train and b['proxy'][0] is not None:
      ix,labels = b['proxy']
      policy = (model.policy(z[ix]).float(),labels)
    terminal = b['terminal']
    has = terminal>=0
    last = pred[b['term']]
    true,tm = z[terminal[has]],mask[terminal[has]]
    scores = {}
    if 'y' in b:
      for mode,state,state_mask,which in [('latent_rollout',last,active[b['term']]>0,slice(None)),('encoder_score',true,tm,has)]:
        if not len(state): continue
        yp,v = model.critic(state,z0[which],state_mask,m0[which])
        if not train:
          scores[mode] = (yp.float(),v.float().sigmoid())
          continue
        y,valid,ym = b['y'][which],b['valid'][which].float(),b['y_ok'][which]
        crit = critic_loss(yp.float(),v.float(),y,valid,ym,valid_neg_weight=5.)[0]
        loss = loss+crit+args.lambda_rank*pairwise_rank_loss(yp.float(),y,ym,b['kids'][which])
    if train: return loss
    lengths = b['term']%rollout.size(1)+1
    return dict(stats=stats,policy=policy,rank=sig_features(z[b['sig']],mask[b['sig']]).float(),scores=scores,
                mse=token_mean((last[has].float()-true.float()).square().mean(-1),tm),
                div=rollout_divergence(last[has].float(),true.float(),lengths[has],tm))


def average(values):
  vals = [v for v in values if v is not None and math.isfinite(v)]
  return float(np.mean(vals)) if vals else None


def policy_metrics(samples):
  result = {'policy_auroc':None,'policy_recall_at_16':None,'policy_recall_at_24':None}
  if not samples: return result
  logits,truth = (torch.cat(xs) for xs in zip(*samples))
  lf, tf = logits.flatten(), truth.flatten()
  if tf.numel() > 400000:
    stride = max(1, tf.numel() // 400000)
    lf, tf = lf[::stride], tf[::stride]
  if tf.any() and not tf.all(): result['policy_auroc'] = float(roc_auc_score(tf.numpy(),lf.numpy()))
  for k in (16,24):
    count = truth.sum(1)
    hits = truth.gather(1,logits.topk(min(k,truth.size(1))).indices).sum(1)
    if count.any(): result[f'policy_recall_at_{k}'] = float((hits[count>0]/count[count>0]).mean())
  return result


def regret(rows,mode,k):
  """Top-K log-speedup regret vs the kernel oracle, with a 1x fallback."""
  groups = defaultdict(list)
  for r in rows: groups[r['kernel_hash'],r['gpu_id']].append(r)
  def best(rs): return max([0.]+[r['y'] for r in rs if r['y'] is not None])
  regrets = []
  for group in groups.values():
    ranked = sorted((r for r in group if r.get(mode) is not None),key=lambda r:-r[mode])
    regrets.append(best(group)-best(ranked[:k]))
  return average(regrets)


def calibration_x(r): return [1.,r['latent_rollout'],r['valid_prob'],r['divergence'] or 0.]


def fit_calibrator(rows):
  """Ridge correction of rollout scores, on training terminals only."""
  if any(r['split']!='train' for r in rows): raise ValueError('leakage guard: calibration requires train')
  data = [r for r in rows if r['y'] is not None]
  if not data: return [0.]*4
  x = np.asarray([calibration_x(r) for r in data])
  residual = np.asarray([r['y']-r['latent_rollout'] for r in data])
  return np.linalg.solve(x.T@x+np.eye(4),x.T@residual).tolist()


def divergence_metrics(rows):
  # One open-loop pass. Select the top rollout per kernel, then abstain in
  # descending div/H order. Risk is failure to beat the 1x heuristic.
  picks = {}
  for r in rows:
    if r['divergence'] is None: continue
    key = (r['kernel_hash'],r['gpu_id'])
    if key not in picks or r['latent_rollout']>picks[key]['latent_rollout']: picks[key] = r
  ordered = sorted(picks.values(),key=lambda r:r['divergence'])
  risks = [float(r['y'] is None or r['y']<0) for r in ordered]
  div = [r['divergence'] for r in ordered]
  corr = float(spearmanr(div,risks).statistic) if len(set(div))>1 and len(set(risks))>1 else None
  return {'divergence_aurc':average(np.cumsum(risks)/np.arange(1,len(risks)+1)),
          'divergence_spearman':corr,'divergence_n':len(risks)}


@torch.no_grad()
def evaluate(model,store,scaler,args,calibration=None,max_batches=0):
  model.eval()
  rows,policies,ranks = [],[],[]
  acc = defaultdict(lambda:np.zeros(2))
  mses = defaultdict(list)
  seen_policy = set()
  for bi, chains in enumerate(batches(store,args)):
    if max_batches and bi >= max_batches: break
    b = collate(store,chains,scaler,args.device,seen_policy)
    out = forward_batch(model,b,args,False)
    if len(ranks)<16: ranks.append(out['rank'].cpu())
    if out['policy'] is not None: policies.append(tuple(x.cpu() for x in out['policy']))
    for k,v in out['stats'].items(): acc[k] += v
    ms,ds = iter(out['mse'].tolist()),iter(out['div'].tolist())
    scores = {k:iter(zip(y.tolist(),v.tolist())) for k,(y,v) in out['scores'].items()}
    for chain in chains:
      r,H = chain[-1],len(chain)
      mse,div = (next(ms),next(ds)) if r['g_t1'] else (None,None)
      mses[H].append(mse)
      if store.ssl: continue
      record = dict(split=store.split,H=H,mse=mse,divergence=div,y=r['y'] if r['y_ok'] else None,
                    valid=r['valid'],**{k:r[k] for k in ('kernel_hash','transition_id','gpu_id','model_family')})
      record['latent_rollout'],record['valid_prob'] = next(scores['latent_rollout'])
      record['encoder_score'] = next(scores['encoder_score'])[0] if r['g_t1'] else None
      if calibration is not None:
        record['calibrated'] = record['latent_rollout']+float(np.dot(calibration,calibration_x(record)))
      rows.append(record)
  metrics = {k:float(acc[k][0]/acc[k][1]) if acc[k][1] else None for k in ('invdyn_op_acc','invdyn_axis_acc')}
  metrics.update(policy_metrics(policies) if store.legal else policy_metrics([]))
  if not store.legal: metrics['observed_siblings_proxy'] = policy_metrics(policies)
  metrics.update(policy_states=len(seen_policy),policy_source='enumerated' if store.legal else 'observed_siblings_proxy',
                 eff_rank=effective_rank(torch.cat(ranks)),
                 kernels=len({r['kernel_hash'] for r in store.rows}),rows=len(store.rows),
                 token_mse={str(h):average(mses[h]) for h in range(1,9 if store.ssl else 5)})
  if rows:
    metrics.update(divergence_metrics(rows))
    metrics['regret'] = {mode:{str(h):{str(k):regret([r for r in rows if r['H']==h],mode,k) for k in args.top_k}
                             for h in range(1,5)} for mode in ('encoder_score','latent_rollout','calibrated') if mode in rows[0]}
  return metrics,rows


def save_json(path,obj):
  temp = path.with_suffix('.tmp')
  temp.write_text(json.dumps(obj,indent=2,allow_nan=False))
  temp.replace(path)


def parse_args(argv):
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument('--mode',choices=('pretrain','finetune','scratch','eval'),required=True)
  p.add_argument('--lance',type=Path)
  p.add_argument('--ssl-lance',type=Path)
  p.add_argument('--legal-lance',type=Path,help='eval-only enumeration: kernel_hash, gpu_id, uop_graph_t, legal_replays_json')
  p.add_argument('--splits',type=Path,default=DATA/'splits.json')
  p.add_argument('--virgin-lock',type=Path,default=DATA/'track_c_virgin_corpus/virgin_ood_lock.json')
  p.add_argument('--vocab','--action-vocab',type=Path,default=DEFAULT_VOCAB)
  p.add_argument('--backbone','--ssl-backbone',type=Path)
  p.add_argument('--checkpoint','--ckpt',type=Path)
  p.add_argument('--out','--out-dir',type=Path,required=True)
  gpu = p.add_mutually_exclusive_group()
  gpu.add_argument('--gpu-id',default=GPU_5060TI)
  gpu.add_argument('--all-gpus',action='store_true')
  p.add_argument('--device',default='cpu',choices=['cpu','cuda'])
  p.add_argument('--top-k',type=lambda x:[int(k) for k in x.split(',')],default=[1,3,5])
  for name,default in dict(seed=42,epochs=10,batch_size=32,max_steps_per_epoch=0,val_max_batches=0,d_model=256,layers=4,heads=8,
                           d_action=128,sig_num_slices=1024,ssl_every=4).items():
    p.add_argument('--'+name.replace('_','-'),type=int,default=default)
  for name,default in dict(lr=.0003,lambda_sig=.05,lambda_inv=.5,lambda_policy=1.,lambda_rank=1.,ssl_val_frac=.1).items():
    p.add_argument('--'+name.replace('_','-'),type=float,default=default)
  a = p.parse_args(argv)
  if a.mode=='finetune' and not a.backbone: p.error('finetune requires --backbone')
  if a.mode=='eval' and not a.checkpoint: p.error('eval requires --checkpoint')
  if min(a.epochs,a.batch_size)<1 or min(a.max_steps_per_epoch,a.ssl_every)<0: p.error('invalid training limits')
  return a


def main(argv=None):
  a = parse_args(argv)
  torch.manual_seed(a.seed)
  a.out.mkdir(parents=True,exist_ok=True)
  sp = load_splits(a.splits)
  digest = hashlib.sha256(a.splits.read_bytes()).hexdigest()
  pre = a.mode=='pretrain'
  cfg = {k:getattr(a,k) for k in ('d_model','layers','heads','d_action','sig_num_slices')}
  path = {'finetune':a.backbone,'eval':a.checkpoint}.get(a.mode)
  ck = torch.load(path,map_location='cpu',weights_only=True) if path else None
  if ck:
    if ck['splits_sha256']!=digest or ck['scaler']['fit_split']!='train': raise ValueError('leakage guard: incompatible checkpoint')
    if (ck['mode']=='pretrain') != (a.mode=='finetune'): raise ValueError('wrong checkpoint stage')
    cfg,vocab = ck['config'],ActionVocab(ck['action_vocab'])
  else: vocab = ActionVocab.load(a.vocab,digest)
  model = AxisGraphJEPA(vocab,**cfg).to(a.device)
  if ck: model.load_state_dict(ck['model'])
  families = sp.get('kernel_to_family',{})
  def labeled(split):
    ds = lance.dataset(str(a.lance or DATA/'traces.lance'))
    rows = read_rows(ds,sp['_sets'][split],False,None if a.all_gpus else a.gpu_id)
    store = AxisStore(rows,split,vocab,families)
    if a.mode=='eval' and a.legal_lance: attach_legal_labels(store,a.legal_lance,vocab)
    return store
  partition_hash = ck.get('ssl_partition') if ck else None
  if pre or a.ssl_lance:
    uri = a.ssl_lance or a.lance or DATA/'v3_ssl_traces.lance'
    ds = lance.dataset(str(uri))
    partition = ssl_partition(ds,sp,ck['ssl_val_frac'] if ck else a.ssl_val_frac,a.virgin_lock)
    def ssl(split): return AxisStore(read_rows(ds,partition[split],True,None),split,vocab,families)
    partition_hash = hashlib.sha256(json.dumps({k:sorted(v) for k,v in partition.items()},sort_keys=True).encode()).hexdigest()
    if ck and ck.get('ssl_partition') and partition_hash != ck['ssl_partition']:
      raise ValueError('leakage guard: SSL kernel partition changed')
  summary = dict(mode=a.mode,seed=a.seed,splits_sha256=digest,vocab_size=len(vocab),config=cfg,
                 ssl_partition=partition_hash,gpu_id=None if a.all_gpus else a.gpu_id,
                 arguments={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()})
  if a.mode=='eval':
    scaler = FeatureScaler.from_state(ck['scaler'])
    preds = {}
    for split in ('val','test_ood'):
      summary[split],preds[split] = evaluate(model,labeled(split),scaler,a,ck['calibration'])
    if a.ssl_lance: summary['ssl_val'],_ = evaluate(model,ssl('ssl_val'),scaler,a)
    save_json(a.out/'eval_preds.json',preds)
  else:
    train = ssl('ssl_train') if pre else labeled('train')
    scaler = FeatureScaler.from_state(ck['scaler']) if (ck and a.mode=='finetune') else fit_scaler(train)
    aux = ssl('ssl_train') if a.ssl_lance and a.ssl_every and not pre else None
    val = ssl('ssl_val') if pre else labeled('val')
    optim = torch.optim.AdamW(model.parameters(),lr=a.lr,weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optim,T_max=max(1,a.epochs),eta_min=a.lr*0.05)
    summary['epochs'] = []
    steps = 0
    best_score,best_epoch,best_state = float('inf'),0,None
    def _sel_score(m):
      if pre:
        ms = [v for v in (m.get('token_mse') or {}).values() if v is not None and math.isfinite(v)]
        return float(np.mean(ms)) if ms else float('inf')
      reg = (m.get('regret') or {}).get('latent_rollout') or {}
      vals = [h.get('3') for h in reg.values() if isinstance(h,dict) and h.get('3') is not None and math.isfinite(h.get('3'))]
      return float(np.mean(vals)) if vals else float('inf')
    def _prefetch(chain_iter, store_ref):
      q = queue.Queue(maxsize=4)
      sentinel = object()
      err = []
      def worker():
        try:
          for ch in chain_iter:
            q.put(collate(store_ref, ch, scaler, 'cpu'))
        except Exception as exc:
          err.append(exc)
        finally:
          q.put(sentinel)
      t = threading.Thread(target=worker, daemon=True)
      t.start()
      while True:
        item = q.get()
        if item is sentinel: break
        yield item
      t.join()
      if err: raise err[0]

    def _to_dev(batch_cpu):
      if a.device == 'cpu': return batch_cpu
      out = {}
      for k, v in batch_cpu.items():
        if k == 'graphs': out[k] = v.to(a.device)
        elif k in ('legal', 'proxy'): out[k] = tuple(x.to(a.device) if x is not None else None for x in v)
        elif k == 'actions': out[k] = {ak: av.to(a.device) for ak, av in v.items()}
        elif isinstance(v, torch.Tensor): out[k] = v.to(a.device)
        else: out[k] = v
      return out

    print(json.dumps({'status': 'data_ready', 'mode': a.mode, 'train_rows': len(train.rows), 'train_blobs': len(train._blobs),
                      'val_rows': len(val.rows), 'aux_rows': len(aux.rows) if aux else 0}), flush=True)
    for epoch in range(a.epochs):
      model.train()
      losses = []
      t_ep = time.perf_counter()
      ep_steps = 0
      if aux: stream = iter(batches(aux,a,epoch))
      for b_cpu in _prefetch(batches(train,a,epoch), train):
        optim.zero_grad(set_to_none=True)
        loss = forward_batch(model,_to_dev(b_cpu),a,True)
        if aux and (steps+1)%a.ssl_every==0:
          replay = next(stream,None)
          if replay is None:
            stream = iter(batches(aux,a,epoch)); replay = next(stream)
          loss = loss + forward_batch(model,collate(aux,replay,scaler,a.device),a,True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        optim.step()
        steps += 1
        ep_steps += 1
        losses.append(float(loss.detach()))
        if ep_steps % 200 == 0:
          dt = max(1e-3, time.perf_counter() - t_ep)
          print(json.dumps({'progress': a.mode, 'epoch': epoch+1, 'ep_steps': ep_steps,
                            'loss': round(float(np.mean(losses[-200:])), 4), 'steps_per_s': round(ep_steps/dt, 2)}), flush=True)
      sched.step()
      # Strictly val-only selection (ssl_val in pretrain; val in finetune/scratch; test_ood never touched).
      metrics,_ = evaluate(model,val,scaler,a,max_batches=a.val_max_batches if pre else 0)
      sc = _sel_score(metrics)
      if sc < best_score or best_state is None:
        best_score,best_epoch = sc,epoch+1
        best_state = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
      rec = dict(epoch=epoch+1,steps=steps,lr=float(optim.param_groups[0]['lr']),train_loss=average(losses),
                 sel_score=sc if math.isfinite(sc) else None,best_epoch=best_epoch,**{val.split:metrics})
      summary['epochs'].append(rec)
      print(json.dumps(rec,allow_nan=False),flush=True)
    if best_state is not None: model.load_state_dict(best_state)
    calibration = None if pre else fit_calibrator(evaluate(model,train,scaler,a)[1])
    filename = 'axis_ssl_backbone.pt' if pre else 'axis_jepa.pt'
    state = dict(mode=a.mode,config=cfg,model=model.state_dict(),action_vocab=vocab.state_dict(),scaler=scaler.state_dict(),
                 splits_sha256=digest,ssl_partition=partition_hash,calibration=calibration,ssl_val_frac=ck['ssl_val_frac'] if ck else a.ssl_val_frac,
                 best_epoch=best_epoch)
    torch.save(state,a.out/(filename+'.tmp'))
    (a.out/(filename+'.tmp')).replace(a.out/filename)
    summary.update(checkpoint=filename,steps=steps,best_epoch=best_epoch,best_sel_score=best_score if math.isfinite(best_score) else None)
  save_json(a.out/'summary.json',summary)
  return summary


if __name__=='__main__': main()
