"""Strict CUDA architecture x frozen-kernel holdouts. Run from src: python -m models.logo_multigpu --help.

Inference contract: eval_modes.load_checkpoint restores the ordinary AB2 network and graph scaler.
Set store.rows[*]['gpu'] with apply_gpu_norm(store, ck['logo']['gpu_norm']) BEFORE building any batch:
Alternatively, use load_logo_checkpoint(path, device) with UNMODIFIED Phase 2 batches. It applies
LOGO normalization inside the encoder. Never apply both transforms; never refit on inference data.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import replace
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

from . import train as T
from .baselines import rollout_entries
from .dataset import TRACE_COLUMNS, FeatureScaler, TraceStore, batch_to, load_splits, make_loader
from .eval_modes import load_checkpoint, predict_h1, predict_latent_root
from .ssl_pretrain import CONFIGS, ssl_forward_losses

SAME = 'train_val_kernels'
OOD = 'double_ood'


def arch_tag(spec):
  x = np.asarray(spec, dtype=float)
  if x.shape != (8,) or not np.isfinite(x).all() or x.min() < 0 or x[7] <= 0:
    raise ValueError(f'invalid gpu_spec: {spec}')
  cc = round(x[7] * 10)
  if abs(cc - x[7] * 10) > .001: raise ValueError(f'invalid compute capability {x[7]}')
  return f'sm_{cc}'


def partition(rows, sp, sources, target):
  """Group by physical device as well as split: replay prefixes, sibling ranks and oracle pools are device-local."""
  if not sources or len(set(sources)) != len(sources) or target in sources: raise ValueError('invalid LOGO fold')
  sets = sp['_sets']; groups = defaultdict(list); gpu_arch = {}
  for r in rows:
    spec, kh, gpu = r['gpu_spec'], r['kernel_hash'], r['gpu_id']
    a = arch_tag(spec)
    if gpu_arch.setdefault(gpu, a) != a: raise ValueError('inconsistent architecture for GPU')
    if a not in (*sources, target): continue
    split = next((s for s in ('train', 'val', 'test_ood') if kh in sets[s]), None)
    if split is None: raise ValueError(f'kernel absent from frozen splits: {kh}')
    fam = sp.get('kernel_to_family', {}).get(kh, r['model_family'])
    if (fam in ('llama', 'whisper', 'moe_synth')) != (split == 'test_ood'):
      raise ValueError(f'family/split mismatch for {kh}: {fam}/{split}')
    if a == target: role = OOD if split == 'test_ood' else SAME
    elif split == 'test_ood': continue
    else: role = split
    groups[role, a, gpu].append(r)
  for role, a in [(s, a) for s in ('train', 'val') for a in sources] + [(s, target) for s in (SAME, OOD)]:
    if not any(k[:2] == (role, a) for k in groups): raise ValueError(f'empty required cohort: {role}/{a}')
  return groups


def fit_gpu_norm(train):
  # One observation per distinct source GPU descriptor, not per beam sibling or UUID.
  if not train or any(s.split != 'train' for s in train): raise ValueError('train stores only')
  specs = sorted({tuple(r['gpu_raw']) for s in train for r in s.rows})
  x = np.log1p(np.asarray(specs, dtype=float)); std = x.std(0)
  return dict(mean=x.mean(0).tolist(), scale=np.where(std < 1e-8, 1., std).tolist(), specs=specs)


def apply_gpu_norm(store, norm):
  cache = {}
  for r in store.rows:
    k = tuple(r['gpu_raw'])
    if k not in cache:
      cache[k] = torch.tensor((np.log1p(k) - norm['mean']) / norm['scale'], dtype=torch.float32)
    r['gpu'] = cache[k]


def load_logo_checkpoint(path, device):
  """Adapter for ordinary Phase 2 loaders/live inference (they emit log1p[:7]/5, cc/10).

  The model/state dict is unchanged. Only the per-call graph view is replaced, so even
  when context and candidate share a batch neither tensor is mutated/normalized twice.
  """
  model, scaler, cfg, ck = load_checkpoint(path, device)
  norm = ck['logo']['gpu_norm']
  mean = torch.tensor(norm['mean'], device=device, dtype=torch.float32)
  scale = torch.tensor(norm['scale'], device=device, dtype=torch.float32)
  def normalize(module, inputs):
    g, = inputs
    logs = torch.cat([g.gpu[:, :7] * 5, torch.log1p(g.gpu[:, 7:] * 10)], dim=-1)
    return (replace(g, gpu=(logs - mean.to(logs)) / scale.to(logs)),)
  model.encoder.register_forward_pre_hook(normalize)
  return model, scaler, cfg, ck


def arch_weights(counts, mode):
  power = {'none': 1, 'sqrt': .5, 'equal': 0}[mode]
  w = np.array(counts, dtype=float) ** power
  return w / w.sum()


def mixed_epoch(loaders, counts, steps, mode, seed):
  # Select an architecture by desired row mass, then a physical device by within-arch size.
  # Keep AB2 sibling chunks intact; exhaust a device's shuffled loader before cycling it.
  keys = sorted(loaders); archs = sorted({a for a, _ in keys})
  totals = Counter()
  for (a, g), n in counts.items(): totals[a] += n
  q = dict(zip(archs, arch_weights([totals[a] for a in archs], mode)))
  weights = [q[a] * counts[a, g] / totals[a] for a, g in keys]
  it = {}; rng = np.random.default_rng(seed)
  for idx in rng.choice(len(keys), size=steps, p=weights):
    k = keys[idx]
    if k not in it: it[k] = iter(loaders[k])
    batch = next(it[k], None)
    if batch is None: it[k] = iter(loaders[k]); batch = next(it[k])
    yield batch


def score(model, stores, scaler, device, bs, kind):
  model.eval(); rr = defaultdict(list); n = 0; digest = hashlib.sha256()
  for (_, gpu), s in sorted(stores.items()):
    if kind == 'jepa': rows, _, _ = predict_latent_root(model, s, scaler, device, bs)
    else: rows, _ = predict_h1(model, s, scaler, device, bs, 'encoder', root_g0_for_h1=True)
    n += len(rows)
    for r in sorted(rows, key=lambda r:r['transition_id']):
      # H1 collation casts targets to float32; use the same precision for both methods.
      y = r['true_log_speedup']
      r['true_log_speedup'] = float(np.float32(y)) if y is not None else None
      digest.update(json.dumps([gpu, r['transition_id'], r['true_log_speedup'], r['true_valid']]).encode())
    if not all(math.isfinite(r['pred_log_speedup']) and math.isfinite(r['pred_valid_prob']) for r in rows):
      raise ValueError('non-finite predictions')
    for e in rollout_entries(sorted(rows,key=lambda r:r['transition_id']), horizons=(4,)):
      rr[e['kernel_hash']].append(e['regret'])
  per = {k:float(np.mean(v)) for k,v in rr.items()}
  if not per: raise ValueError('no H4 oracle pools')
  return dict(rows=n, kernels=len(per), regret_h4=float(np.mean(list(per.values()))), per_kernel=per, cohort_sha256=digest.hexdigest())


def paired(left, right):
  """Matched seeds first averaged within kernel, then paired percentile bootstrap and two-sided signed-rank test."""
  from scipy.stats import wilcoxon
  if len(left) != len(right) or not left: raise ValueError('unmatched seeds')
  keys = sorted(left[0]['per_kernel']); deltas = []
  for a, b in zip(left, right):
    if (not left[0]['cohort_sha256'] == a['cohort_sha256'] == b['cohort_sha256'] or sorted(a['per_kernel']) != keys or sorted(b['per_kernel']) != keys):
      raise ValueError('unmatched cohorts')
    deltas.append([a['per_kernel'][k] - b['per_kernel'][k] for k in keys])
  d = np.mean(deltas, axis=0); rng = np.random.default_rng(42)
  boot = np.concatenate([rng.choice(d, size=(100, len(d))).mean(1) for _ in range(50)])
  return dict(kernels=len(d), seeds=len(left), mean_delta=float(d.mean()), ci95=np.quantile(boot,[.025,.975]).tolist(),
              wilcoxon_p=float(wilcoxon(d).pvalue) if np.any(d) else 1.)


def matrix_comparisons(reports):
  groups = defaultdict(dict)
  for r in reports:
    key = (r['eval_arch'], tuple(r['train_archs']), r['method']); seed = r['seed']
    if seed in groups[key]: raise ValueError('duplicate run')
    groups[key][seed] = r['scores']
  out = []
  for (target, src, method), left in groups.items():
    comparators = []
    if method != 'B2_AB2': comparators.append((src, 'B2_AB2'))
    if len(src) > 1: comparators.append((('sm_120',), method))
    for other, baseline in comparators:
      right = groups[target, other, baseline]
      if set(left) != set(right): raise ValueError('matrix lacks paired seeds')
      roles = ['all', SAME, OOD] + (['val'] if src == other else [])
      out.append(dict(target=target, left=[src, method], right=[other, baseline], seeds=sorted(left),
                      delta_regret_h4={s:paired([left[i][s] for i in sorted(left)], [right[i][s] for i in sorted(left)]) for s in roles}))
  return out


def checked_ssl(path, model, sources, train_hashes, split_sha):
  ck = torch.load(path, map_location='cpu', weights_only=True); p = ck.get('logo_ssl', {})
  if (p.get('splits_sha256') != split_sha or not p.get('train_archs') or not set(p['train_archs']) <= set(sources)
      or not p.get('kernel_hashes') or not set(p['kernel_hashes']) <= train_hashes):
    raise ValueError('SSL lacks matching source-arch/train-kernel provenance; use --ssl-epochs to pretrain inside the fold')
  for name in ('encoder', 'predictor', 'invdyn', 'action_enc'):
    getattr(model, name).load_state_dict({k.removeprefix(name+'.'):v for k,v in ck['model'].items() if k.startswith(name+'.')})


def run(args):
  import lance
  sources = args.train_archs.split(','); target = args.eval_arch; kind = args.kind
  if args.init_ssl and args.ssl_epochs or (args.init_ssl or args.ssl_epochs) and kind != 'jepa': raise ValueError('invalid SSL flags')
  cfg = T.load_config(CONFIGS[kind]); tc = cfg['train']; tc.update(seed=args.seed, epochs=args.epochs, batch_size=args.batch_size,
    gpu_guard=False, select_metric='val_kernel_regret_h4', monitor_ood=False)
  bs = args.batch_size; device = T.pick_device(args.device); torch.manual_seed(args.seed)
  sp = load_splits(args.splits); split_sha = hashlib.sha256(Path(args.splits).read_bytes()).hexdigest()
  ds = lance.dataset(str(args.lance)); batches = ds.to_batches(columns=TRACE_COLUMNS+['gpu_id'], filter="backend_mode = 'cuda_nvrtc'", batch_size=512)
  groups = partition((r for b in batches for r in b.to_pylist()), sp, sources, target)
  def stores(role):
    out = {}
    for key in list(groups):
      s, a, g = key
      if s != role: continue
      store = TraceStore(groups.pop(key), s, sp.get('kernel_to_family')); store.raw_graphs.clear(); out[a,g] = store
    return out
  train, val = stores('train'), stores('val'); counts = {k:len(s.rows) for k,s in train.items()}
  hashes = {r['kernel_hash'] for s in train.values() for r in s.rows}
  norm = fit_gpu_norm(list(train.values())); scaler = FeatureScaler.fit(torch.cat([s.train_gsums() for s in train.values()]), 'train')
  for s in (*train.values(), *val.values()): apply_gpu_norm(s, norm)
  loaders = {k:make_loader(s, scaler, bs, True, max_h=tc['max_h'], kernel_group_size=4, root_only=kind=='jepa',
                           root_g0_for_h1=kind=='supervised', seed=args.seed) for k,s in train.items()}
  # Same update budget as the largest source architecture on both sides of the transfer comparison.
  steps = max(sum(len(l) for (a,_),l in loaders.items() if a == arch) for arch in sources)
  model = T.build_model(cfg).to(device); out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
  method = 'B2_AB2' if kind == 'supervised' else ('JEPA_SSL' if args.init_ssl or args.ssl_epochs else 'JEPA_scratch')
  meta = dict(train_archs=sources, eval_arch=target, seed=args.seed, method=method, gpu_norm=norm, splits_sha256=split_sha,
              lance_version=ds.version, gpu_balance=args.gpu_balance, steps_per_epoch=steps, train_rows_by_gpu={g:n for (_,g),n in counts.items()},
              ssl_epochs=args.ssl_epochs, init_ssl=str(args.init_ssl or ''))
  if args.init_ssl: checked_ssl(args.init_ssl, model, sources, hashes, split_sha)
  best = math.inf; checkpoint = out/'best.pt'
  for ssl, epochs in [(True,args.ssl_epochs),(False,args.epochs)]:
    if not epochs: continue
    decay, no_decay = [], []
    for n,p in model.named_parameters():
      (no_decay if p.ndim < 2 or 'emb' in n or 'norm' in n or '.ln' in n else decay).append(p)
    opt = torch.optim.AdamW([{'params':decay, 'weight_decay':tc['weight_decay']}, {'params':no_decay, 'weight_decay':0.}], lr=tc['lr'], betas=(.9,.95))
    total = steps*epochs; sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i:T.lr_lambda(i,total,int(tc['warmup_frac']*total)))
    for epoch in range(epochs):
      model.train()
      for b in mixed_epoch(loaders, counts, steps, args.gpu_balance, args.seed+epoch):
        b = batch_to(b, device); opt.zero_grad(set_to_none=True)
        with T._autocast(device): loss, _ = ssl_forward_losses(model,b) if ssl else model.forward_losses(b)
        loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), tc['grad_clip'], error_if_nonfinite=True); opt.step(); sched.step()
      if not ssl:
        v = score(model,val,scaler,device,bs,kind)['regret_h4']; print(f'epoch={epoch} val_regret_h4={v:.6g}', flush=True)
        if v < best:
          best = v; torch.save(dict(model=model.state_dict(), cfg=cfg, scaler=scaler.state_dict(), epoch=epoch, logo=meta), checkpoint)
    if ssl:
      torch.save(dict(model=model.state_dict(), logo_ssl=dict(train_archs=sources,kernel_hashes=sorted(hashes),splits_sha256=split_sha)),out/'ssl_backbone.pt')
  if not math.isfinite(best): raise ValueError('no finite source-val checkpoint')
  del train, loaders, model, opt, sched
  model, scaler, _, ck = load_checkpoint(checkpoint, device)
  scores = {'val':score(model,val,scaler,device,bs,kind)}
  for role in (SAME,OOD):
    held = stores(role)
    for s in held.values(): apply_gpu_norm(s, ck['logo']['gpu_norm'])
    scores[role] = score(model,held,scaler,device,bs,kind)
  a,b = scores[SAME], scores[OOD]; per = {**a['per_kernel'], **b['per_kernel']}
  scores['all'] = dict(rows=a['rows']+b['rows'], kernels=len(per), regret_h4=float(np.mean(list(per.values()))), per_kernel=per,
                       cohort_sha256=a['cohort_sha256']+b['cohort_sha256'])
  result = dict(**meta, best_epoch=ck['epoch'], scores=scores, cohort_aliases={'same_kernel_new_gpu':SAME})
  (out/'report.json').write_text(json.dumps(result, indent=2, allow_nan=False)); return result


def main():
  if sys.argv[1:2] == ['preflight']:
    import lance
    p = argparse.ArgumentParser(description='Validate every matrix cohort using metadata only'); p.add_argument('--lance',default='data/traces.lance'); p.add_argument('--splits',default='data/splits.json')
    a = p.parse_args(sys.argv[2:]); sp = load_splits(a.splits)
    rows = lance.dataset(a.lance).to_table(columns=['gpu_spec','gpu_id','kernel_hash','model_family'], filter="backend_mode = 'cuda_nvrtc'").to_pylist()
    for target, aux in [('sm_89','sm_80'), ('sm_80','sm_89')]:
      groups = partition(rows, sp, ['sm_120',aux], target)
      print(target, {str(k):len(v) for k,v in groups.items()})
    return
  if sys.argv[1:2] == ['compare']:
    p = argparse.ArgumentParser(description='Paired contrasts from a completed matrix'); p.add_argument('root',type=Path)
    root = p.parse_args(sys.argv[2:]).root; files = sorted(root.glob('*/report.json'))
    if not files: p.error('no reports found')
    contrasts = matrix_comparisons([json.loads(f.read_text()) for f in files])
    (root/'comparisons.json').write_text(json.dumps(contrasts, indent=2, allow_nan=False)); return
  p = argparse.ArgumentParser(description=__doc__); p.add_argument('--train-archs',required=True); p.add_argument('--eval-arch',required=True)
  p.add_argument('--kind',choices=['jepa','supervised'],required=True); p.add_argument('--gpu-balance',choices=['none','sqrt','equal'],default='sqrt')
  p.add_argument('--splits',default='data/splits.json'); p.add_argument('--lance',default='data/traces.lance'); p.add_argument('--out-dir',required=True)
  p.add_argument('--device',choices=['cpu','cuda'],default='cpu'); p.add_argument('--epochs',type=int,default=40); p.add_argument('--seed',type=int,default=42)
  p.add_argument('--batch-size',type=int,default=64); p.add_argument('--init-ssl'); p.add_argument('--ssl-epochs',type=int,default=0)
  a=p.parse_args()
  if a.epochs < 1 or a.ssl_epochs < 0 or a.batch_size < 4: p.error('require epochs>=1, ssl-epochs>=0, batch-size>=4')
  run(a)


if __name__ == '__main__': main()
