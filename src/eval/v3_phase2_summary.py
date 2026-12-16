"""File-only Phase 2 card. Paired ratios use only clean intersections.

Live inference compares mean oracle percentage-point differences, resampling
whole kernels. LOGO macro averages devices within seed before population SD.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import re
from statistics import fmean, median, pstdev

import numpy as np
from scipy.stats import wilcoxon

LAB = Path(__file__).resolve().parents[1]
LOCAL = 'rtx_5060ti'
MODELS = ('TritonJEPA', 'TritonSupervisedMLP', 'TritonHeteroNLL', 'TritonLGBM')
METRICS = [f'{field}@{k}' for field in ('oracle_pct','regret') for k in (1,2,4,8)] + [
  'mae_0shot','mae_1shot','mae_2shot','delta_2shot','aurc','invdyn_accuracy','effective_rank']
BASES = ('TritonSupervisedMLP.k4','TritonLGBM.k4','TritonHeteroNLL.k4','TritonHeteroNLL.selective')
POLICIES = (*BASES,'exhaustive','torch.default','torch.max-autotune',
            *(f'JEPA.{k}.{n}shot' for k in ('k2','k4','selective') for n in (0,2)))
PATCHES = ('pr1-coalesced-group-reduce','v21-r3-cap-guarded')
BAD = re.compile(r'\b(?:pending|tbd|nan|inf|infinity)\b',re.I)


def loads(text):
  if BAD.search(text): raise ValueError('disallowed token')
  def finite(s):
    x = float(s)
    if not math.isfinite(x): raise ValueError('nonfinite input')
    return x
  return json.loads(text,parse_float=finite,parse_constant=finite)


def read(path):
  return loads(path.read_text()) if path.is_file() else {}


def label(s):
  if not re.fullmatch('[a-zA-Z0-9_-]{1,64}',s): raise ValueError('unsafe identifier')
  return s


def num(x):
  return x if type(x) in (float,int) and math.isfinite(x) else None


def positive(x):
  return (num(x) or 0) > 0


def gm(values):
  return math.exp(fmean(map(math.log,values))) if values else None


def drift(r):
  if r.get('drift_rejected') or r.get('reason')=='clock_drift': return True
  for k,x in r.items():
    if x is None: continue
    if k != 'first_drift_pct' and (k.startswith('clock_drift_') or k.endswith('_drift_pct')):
      if num(x) is None or not 0 <= x <= 3 + 1e-9: return True
    if k in ('temp_c','max_temp_c') and (num(x) is None or x>80): return True
  # BEAM and patch caches store raw pre/post graphics, memory and temperature.
  clocks = r.get('clocks')
  if isinstance(clocks,list) and len(clocks)==2 and all(isinstance(t,list) and len(t)>=3 for t in clocks):
    a,b = clocks
    if any(num(t[2]) is None or t[2]>80 for t in clocks): return True
    for x,y in zip(a[:2],b[:2]):
      if positive(x) and positive(y) and abs(x-y)/max(x,y)>.03: return True
  return any(drift(r[k]) for k in ('cold_clocks','steady_clocks','clocks') if isinstance(r.get(k),dict))


def selected(r):
  if not r.get('fallback_heuristic'):
    for t in r.get('timed') or []:
      if t.get('selected') or ('selected_replay' in r and t.get('replay')==r['selected_replay']): yield t
  for t in r.get('trials') or []:
    if t.get('selected') or ('config' in r and t.get('config')==r['config']): yield t
  yield from r.get('selections') or []


def clean(r):
  return (not drift(r) and not r.get('offline') and not r.get('dry') and not r.get('dry_run')
          and r.get('valid',True) is True and r.get('allclose') is not False
          and (r.get('parity') or {}).get('allclose') is not False and all(map(clean,selected(r))))


def whole(folder):
  rows = []
  for suffix,k in (('',2),('_k1',1)):
    doc = read(folder/f'whole_model_v3_fast{suffix}.json')
    if not clean(doc) or doc.get('allow_test_size'): continue
    for r in doc.get('rows',[]):
      w,dt,mode = map(label,(r['workload'],r['dtype'],r['regime']))
      cold = r.get('cold_compile_s',r.get('warm_daemon_cold_s' if mode.startswith('warm') else 'end_to_end_cold_s'))
      step = r.get('steady_ms_median')
      if not (clean(r) and r.get('valid') and r.get('allclose') and positive(cold) and positive(step)): continue
      refs = {}
      for b in doc.get('crossovers',[]):
        if (b['workload'],b['dtype'],b['a'])!=(w,dt,mode) or not clean(b): continue
        c,t = b['baseline_cold_s'],b['baseline_step_ms']
        if not positive(c) or not positive(t): continue
        n = (c-cold)*1000/(step-t) if step!=t else None
        refs[label(b['b'])] = dict(source=label(b['source']),cold_s=c,steady_ms=t,
          n_star=n if n is not None and n>=0 else None,
          eventual_winner='phase2' if (step,cold)<(t,c) else 'baseline' if (step,cold)>(t,c) else 'tie')
      stock = r.get('stock') or {}
      live = stock.get('steady_ms_median') if clean(stock) else None
      def speed(source):
        return next((b['cold_s']/cold for name,b in refs.items() if source in (name,b['source'])),None)
      rows.append(dict(workload=w,dtype=dt,regime=mode,top_k=num(doc.get('top_k',k)),cold_s=cold,
        **{key:num(r.get(key)) for key in ('warm_daemon_cold_s','end_to_end_cold_s','daemon_init_s','steady_ms_median','steady_ms_iqr')},
        speedup_vs_live_stock=live/step if positive(live) else None,cold_speedup_vs_v3_p1=speed('v3_phase1'),
        cold_speedup_vs_v22_jepa=speed('tinygrad_jepa_beam'),below_20s=cold<20,below_25s=cold<25,
        valid=True,allclose=True,crossovers=refs))
  return dict(rows=rows) if rows else None


def axis(doc,cache):
  raw = doc['kernels']
  usable = clean(doc) and not doc.get('allow_test_size')
  rows = [r for r in raw if usable and clean(r) and r.get('valid') and positive(r.get('method_best_us'))
          and positive(r.get('heuristic_us')) and positive(r.get('method_wall_s'))]
  bad = [t['us']>r['heuristic_us'] for r in rows for t in r.get('timed') or [] if clean(t) and positive(t.get('us'))
         and not any(x in (t.get('reason') or '') for x in ('compile','error','numerical'))]
  ratios,wall,beam = [],[],[]
  for r in rows:
    b = cache.get(r['kernel_hash'],{})
    us = b.get('us',r.get('beam4_best_us'))
    secs = b.get('wall_s',r.get('beam4_wall_s'))
    if (not cache or b) and clean(b) and r.get('beam4_valid',bool(b)) and r.get('beam4_reason')!='clock_drift' and positive(us) and positive(secs):
      ratios.append(us/r['method_best_us'])
      beam.append(secs)
      wall.append(r['method_wall_s'])
  def avg(key,scale=1):
    vals = [r[key] for r in rows if num(r.get(key)) is not None]
    return scale*fmean(vals) if vals else None
  return dict(n_total=len(raw),n_valid=len(rows),n_beam4_valid=len(beam),
    geomean_vs_heuristic=gm([r['heuristic_us']/r['method_best_us'] for r in rows]),
    pct_of_beam4=100*gm(ratios) if ratios else None,total_wall_s=math.fsum(r['method_wall_s'] for r in rows),
    wall_pct_of_beam4=100*math.fsum(wall)/math.fsum(beam) if beam else None,
    bad_cand_count=sum(bad),bad_cand_denominator=len(bad),bad_cand_rate=fmean(bad) if bad else None,
    replay_legal_rate=avg('replay_legal_rate'),mean_latent_beam_ms=avg('latent_beam_gpu_s',1000),
    n_drift_rejected_timed=sum(drift(t) for r in raw for t in r.get('timed') or []),
    n_drift_rejected_selected=sum(r.get('valid',False) and (drift(r) or any(map(drift,selected(r)))) for r in raw),
    n_drift_rejected_invalidated=sum(not r.get('valid') and drift(r) for r in raw))


def patches(folder,results):
  stock = read(folder/'stock.json')
  out = {}
  for name in PATCHES:
    patch = read(folder/(name+'.json'))
    report = results.get(name,{})
    ratios = report.get('speedup_vs_stock',{})
    if stock and patch:
      ratios = {k:stock[k]['heuristic_us']/patch[k]['heuristic_us'] for k in sorted(stock.keys() & patch.keys())
                if all(clean(r) and positive(r.get('heuristic_us')) for r in (stock[k],patch[k]))}
    vals = [v for k,v in ratios.items() if positive(v) and clean(stock.get(k,{})) and clean(patch.get(k,{}))
            and (not stock or k in stock) and (not patch or k in patch)]
    out[name] = dict(n_paired=len(vals),geomean_speedup_vs_stock=gm(vals),median_speedup_vs_stock=median(vals) if vals else None,
                     min_speedup=min(vals,default=None),max_speedup=max(vals,default=None),
                     smoke_passed=results.get(name+'_smoke',{}).get('passed') is True)
  return out


def transfers(folder):
  out = {}
  for path in sorted(folder.glob('*/*_p2_summary.json')):
    d = read(path)
    if not d.get('complete') or not clean(d): continue
    sub = path.parent
    cache = next((read(p) for p in sorted(sub.glob('beam4_cache*.json'))),{})
    methods = {label(p.stem):axis(read(p),cache) for p in sorted(sub.glob('axis_*.json'))}
    if methods: out[label(sub.name)] = dict(methods=methods,patches=patches(sub,d.get('results',{})))
  return out


def corpus(doc,hashes):
  rows = doc['rows']
  digest = doc.get('splits_sha256')
  hashes.add(digest)
  times = defaultdict(list)
  by_kernel = defaultdict(list)
  usable = clean(doc)
  kernels = set()
  specs = set()
  for r in rows:
    hashes.add(r.get('splits_sha256',digest))
    kernels.add(r['spec']['kernel_hash'])
    specs.add(tuple(num(x) for x in r['gpu_spec']))
    if usable and clean(r) and r.get('valid') and positive(r.get('exec_us_median')):
      family = label(r['spec']['family'])
      times[family].append(r['exec_us_median'])
      by_kernel[family,r['spec']['kernel_hash']].append(r['exec_us_median'])
  if len(specs)!=1: raise ValueError('expected one architecture per harvest')
  # The pooled spread includes shape variation; also isolate tuning at fixed shape.
  spreads = defaultdict(list)
  for (family,_),v in by_kernel.items():
    if len(v)>1: spreads[family].append(max(v)/min(v))
  return dict(n_total=len(rows),n_valid=sum(map(len,times.values())),n_drift_rejected=sum(map(drift,rows)),
              n_kernels=len(kernels),gpu_spec=list(specs.pop()),splits_sha256=digest if re.fullmatch('[0-9a-f]{64}',digest or '') else None,
              median_within_kernel_spread={k:median(v) for k,v in spreads.items()},
              family_speed_spread={k:max(v)/min(v) for k,v in times.items()})


def scores(doc,corpora,logo=False):
  # Use the numerical device vector, not the order of input folders, to identify held-out folds.
  names = {tuple(v['gpu_spec']):k for k,v in corpora.items()}
  specs = sorted({tuple(r['held_gpu']) for r in doc['results'] if r.get('held_gpu')})
  groups = defaultdict(list)
  for r in doc['results']:
    if r['model'] not in MODELS or r['split'] not in ('val','test_ood') or not clean(r): continue
    if logo:
      spec = tuple(r['held_gpu'])
      groups[names.get(spec,f'gpu_{specs.index(spec)+1}')].append(r)
    groups['macro'].append(r)
  def aggregate(rows,devices):
    result = {}
    for split in ('val','test_ood'):
      result[split] = {}
      for model in MODELS:
        subset = [r for r in rows if r['model']==model and r['split']==split]
        metrics = {}
        for key in METRICS:
          seeds = defaultdict(list)
          for r in subset:
            if num(r.get(key)) is not None: seeds[r['seed']].append(r[key])
          vals = [fmean(v) for v in seeds.values() if len(v)==devices]
          metrics[key] = dict(n=len(vals),mean=fmean(vals) if vals else None,std=pstdev(vals) if vals else None)
        if subset: result[split][model] = metrics
    return result
  if not logo: return aggregate(groups['macro'],1)
  return {k:aggregate(v,len(specs) if k=='macro' else 1) for k,v in groups.items()}


def comparison(a,b):
  diff = np.array([a[k]-b[k] for k in sorted(a.keys() & b.keys())])
  if not len(diff): return dict(n_paired=0,wilcoxon_p=None,bootstrap_ci95=None)
  p = float(wilcoxon(diff).pvalue) if len(diff)>1 and diff.any() else 1.
  draws = np.random.default_rng(42).choice(diff,size=(10000,len(diff))).mean(axis=1)
  return dict(n_paired=len(diff),mean_delta_pp=float(diff.mean()),wilcoxon_p=p,
              bootstrap_ci95=np.percentile(draws,[2.5,97.5]).tolist())


def live(path):
  values = defaultdict(dict)
  walls = defaultdict(list)
  totals = defaultdict(int)
  for line in path.read_text().splitlines():
    if not line.strip(): continue
    row = loads(line)
    key = row['spec']['kernel_hash']
    ex = row['results'].get('exhaustive',{})
    for name,r in row['results'].items():
      if name not in POLICIES: continue
      totals[name] += 1
      if row.get('quick') or not clean(row) or not all(clean(t) and t.get('valid') and positive(t.get('wall_ms')) for t in (ex,r)): continue
      if not positive(r.get('oracle_pct')): continue
      if key in values[name]: raise ValueError('duplicate live kernel')
      values[name][key] = r['oracle_pct']
      walls[name].append((ex['wall_ms'],r['wall_ms']))
  policies = {}
  for name,n in totals.items():
    vals = list(values[name].values())
    wall = math.fsum(w for _,w in walls[name])
    policies[name] = dict(n_valid=len(vals),n_total=n,mean_oracle_pct=fmean(vals) if vals else None,
      median_oracle_pct=median(vals) if vals else None,iqr_oracle_pct=float(np.subtract(*np.percentile(vals,[75,25]))) if vals else None,
      total_wall_s=wall/1000,wall_speedup_total=math.fsum(e for e,_ in walls[name])/wall if wall else None,
      median_wall_speedup=median(e/w for e,w in walls[name]) if wall else None)
  paired = {k:{b:comparison(values[k],values[b]) for b in BASES} for k in ('JEPA.k4.0shot','JEPA.selective.2shot')}
  return dict(policies=policies,paired_vs=paired,bootstrap_seed=42,bootstrap_reps=10000)


def spend(folder):
  # Receipts can contain full command transcripts. Export only typed facts.
  result = {}
  for provider in ('vast','runpod'):
    attempts = []
    stock = re.compile(r'no[_ ]?stock|out.of.stock|gpu unavailable|stock exhaustion',re.I)
    for path in sorted(folder.glob(f'cloud_receipt_{provider}_*.json')):
      r = read(path)
      gpu = next((name for name in ('mi350x','h100','4090','a100') if name in path.stem.lower()),'other')
      attempts.append(dict(gpu=gpu,est_spend_usd=num(r.get('est_spend_usd')),destroyed_verified=r.get('destroyed_verified') is True,
                           completed=r.get('completed') is True,fail_fast_smoke=r.get('smoke_ok') is False,
                           out_of_stock=bool(stock.search(str(r.get('failure'))+' '+str(r.get('failure_detail'))))))
    logs = sorted(folder.glob(provider+'*supervisor.log'))
    exhausted = any(stock.search(p.read_text(errors='replace')) for p in logs)
    if attempts or exhausted:
      result[provider] = dict(attempts=attempts,n_attempts=len(attempts),
        est_spend_usd=math.fsum(a['est_spend_usd'] or 0 for a in attempts),
        all_destroyed_verified=bool(attempts) and all(a['destroyed_verified'] for a in attempts),
        out_of_stock=exhausted or any(a['out_of_stock'] for a in attempts),
        fail_fast_smoke=any(a['fail_fast_smoke'] for a in attempts))
  return result


def build_summary(root=LAB):
  runs = Path(root)/'runs'
  folder = runs/'v3_p2'
  corpora,online,hashes = {},{},set()
  paths = {LOCAL:(folder/'triton_5060ti/harvest.json',folder/'triton_5060ti_live.jsonl')}
  for sub in sorted(folder.glob('*')):
    if not sub.is_dir() or sub.name=='triton_5060ti': continue
    harvest = sub/'triton/harvest.json'
    if not harvest.exists(): harvest = sub/'harvest.json'
    if harvest.exists() or (sub/'live.jsonl').exists():
      paths[label(sub.name.removesuffix('_triton'))] = harvest,sub/'live.jsonl'
  for gpu,(harvest,ledger) in paths.items():
    if harvest.exists(): corpora[gpu] = corpus(read(harvest),hashes)
    if ledger.exists():
      report = live(ledger)
      if report['policies']: online[gpu] = report
  train = read(folder/'triton_5060ti_models/train.json')
  logo = read(folder/'triton_logo/logo.json')
  for doc in (train,logo):
    if doc: hashes.add(doc.get('splits_sha256'))
  consistent = len(hashes)==1 and bool(re.fullmatch('[a-f0-9]{64}',next(iter(hashes)) or ''))
  cloud = transfers(folder)
  result = dict(whole_model_coldstart_collapse=whole(folder),cloud_zero_ast_transfer=cloud,
    triton_corpora=corpora,triton_live_autotuner=online,triton_offline_5060ti=scores(train,corpora) if train else None,
    cloud_spend_audit=spend(folder))
  missing = [k for k,v in result.items() if not v]
  for section,required in [('triton_corpora',(LOCAL,'h100')),('triton_live_autotuner',(LOCAL,'h100')),('cloud_zero_ast_transfer',('h100',))]:
    for gpu in required:
      if gpu not in result[section]: missing.append(section+'.'+gpu)
  for gpu in (LOCAL,'h100'):
    if gpu in online:
      policies = online[gpu]['policies']
      if not policies.get('exhaustive',{}).get('n_valid') or not any(p.startswith('JEPA.') and m['n_valid'] for p,m in policies.items()):
        missing.append('live_pairs.'+gpu)
    if gpu in corpora and not corpora[gpu]['n_valid']: missing.append('valid_corpus.'+gpu)
  if 'h100' in cloud and not any(v['n_valid'] for v in cloud['h100']['methods'].values()): missing.append('valid_transfer.h100')
  if train:
    for split,models in result['triton_offline_5060ti'].items():
      if any(models.get(m,{}).get('oracle_pct@4',{}).get('n')!=3 for m in MODELS): missing.append('offline.'+split)
  if not consistent: missing.append('consistent_splits')
  result['triton_logo'] = scores(logo,corpora,True) if logo else None
  result['zero_ast_5060ti'] = {label(p.stem.removeprefix('search_bench_')):axis(read(p),{})
                              for p in sorted((runs/'v3/stage3_5060ti').glob('search_bench_axis_*.json'))}
  result['status'] = dict(missing_required=sorted(missing),gpus_present=sorted(set(corpora)|set(online)|set(cloud)),
                          splits_sha256_consistent=consistent)
  return result


def dumps(summary):
  text = json.dumps(summary,sort_keys=True,indent=2,allow_nan=False)+'\n'
  if BAD.search(text): raise ValueError('disallowed output token')
  return text


def main(argv=None):
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument('--root',type=Path,default=LAB)
  p.add_argument('--out',type=Path)
  p.add_argument('--strict',action='store_true')
  a = p.parse_args(argv)
  try:
    result = build_summary(a.root)
    text = dumps(result)
  except (ValueError,OverflowError,KeyError,TypeError):
    p.error('invalid Phase 2 artifact: check schema, identifiers and finite numeric values')
  if a.strict and result['status']['missing_required']:
    print(dumps(result['status']))
    return 1
  out = a.out or a.root/'runs/v3_p2/v3_phase2_summary.json'
  out.parent.mkdir(parents=True,exist_ok=True)
  tmp = out.with_suffix('.json.tmp')
  tmp.write_text(text,encoding='utf-8')
  tmp.replace(out)
  return 0


if __name__=='__main__': raise SystemExit(main())
