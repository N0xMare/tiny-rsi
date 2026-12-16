"""CPU-only v3 Phase 1 card. Never forward raw run metadata.

Stage 1 compares BEAM runtimes directly (BEAM4 us / BEAM16 us). Stage 3
uses each session's heuristic-normalized speed on one intersection; Wilcoxon
uses their paired differences, bootstrap resamples kernel pairs. IQR is Q3-Q1.
Stage 2 reports population SD over available seeds, with no imputation.
"""
from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

LAB = Path(__file__).resolve().parents[1]
P2 = 'v22/priority2_5060ti/'
LIVE = P2 + 'live_1x_same_session/search_bench_'
REFERENCES = {
  'beam4': 'phase2/search/beam4_cache_60.json',
  'beam16': 'v3/beam16_oracle_60.json',
  'v22_jepa': LIVE + 'jepa_ab2_sel_expk8_q90_samesess.json',
  'v2b': P2 + 'deep_horizon_60/search_bench_v2b_ms_s42_b16_h8_latent_k4_cal_n60.json',
  'b2_ens5': 'v21/h2_live/search_bench_b2_ens5_k4_sel_expk8_q90.json',
  'b2_hetero': LIVE + 'b2_hetero_s43_sel_expk8_q90_samesess.json',
}
SEEDS = ('ssl', 'finetune_s42_eval', 'finetune_s43_eval', 'scratch_s42_eval')
OPTIONAL_FINETUNE = 'finetune_s44_eval'
GATE_ORACLE_PCT, GATE_WALL_PCT = 95, 5
METRICS = ('invdyn_op_acc', 'invdyn_axis_acc', 'eff_rank', 'divergence_aurc',
           'policy_auroc', 'policy_recall_at_16', 'policy_recall_at_24')


def read(path):
  return json.loads(path.read_text()) if path.is_file() else None


def number(x):
  return x if type(x) in (int, float) and math.isfinite(x) else None


def positive(x):
  return (number(x) or 0) > 0


def project(row, fields):
  return {k: number(row[k]) for k in fields if k in row}


def label(s):
  if not re.fullmatch(r'[a-zA-Z0-9_-]{1,64}', s): raise ValueError('invalid workload or dtype')
  return s


def corpus(doc):
  if not doc: return None
  result = project(doc, ('dataset_rows', 'kernels_selected', 'vocab_size'))
  g = doc.get('leakage_guard') or {}
  guard = project(g, ('n_excluded', 'n_val_test_overlap'))
  if 'excluded_families' in g: guard['excluded_families'] = sorted(map(label, g['excluded_families']))
  if 'rejected' in g: guard['rejected'] = project(g['rejected'], ('heldout', 'invalid', 'duplicate', 'excluded'))
  if re.fullmatch('[0-9a-f]{64}', g.get('splits_sha256', '')): guard['splits_sha256'] = g['splits_sha256']
  return dict(result, leakage_guard=guard)


def distribution(values, suffix):
  q1, med, q3 = np.percentile(values, [25, 50, 75])
  return {'median_'+suffix: float(med), 'iqr_'+suffix: float(q3-q1)}


def gm(values):
  return float(np.exp(np.mean(np.log(values))))


def index(doc, beam=False):
  result = {}
  if not doc or doc.get('offline'): return result
  rows = doc.items() if beam else ((r['kernel_hash'], r) for r in doc.get('kernels', []))
  for key, r in rows:
    if not r.get('valid') or r.get('offline') or r.get('drift_rejected') or r.get('reason') == 'clock_drift': continue
    if any(k in r and r[k] is not None and (number(r[k]) is None or not 0 <= r[k] <= limit)
           for k,limit in [('clock_drift_gfx_pct',3),('clock_drift_mem_pct',3),('max_temp_c',80)]): continue
    if not beam and not r.get('fallback_heuristic') and r.get('selected_replay'):
      sel_t = next((t for t in (r.get('timed') or []) if t.get('replay') == r.get('selected_replay')), None)
      if sel_t and (sel_t.get('drift_rejected') or sel_t.get('reason') == 'clock_drift' or sel_t.get('valid') is False or
                    any(k in sel_t and sel_t[k] is not None and (number(sel_t[k]) is None or not 0 <= sel_t[k] <= limit)
                    for k,limit in [('clock_drift_gfx_pct',3),('clock_drift_mem_pct',3),('max_temp_c',80)])): continue
    wall = r.get('wall_s') if beam else r.get('method_wall_s', r.get('total_search_s'))
    us = r.get('us' if beam else 'method_best_us')
    heur = r.get('heuristic_us')
    if beam and (not positive(us) or not positive(heur)): continue
    speed = r.get('speedup_vs_heuristic')
    if positive(heur) and positive(us): speed = heur/us
    if not positive(wall) or not positive(speed) or (us is not None and not positive(us)): continue
    if key in result: raise ValueError('duplicate kernel')
    result[key] = dict(r, wall=wall, speed=speed, best=us)
    if not beam: result[key].setdefault('selective_k_used',doc.get('top_k'))
  return result


def oracle(refs, raw):
  if not raw or not refs.get('beam4'): return None
  a, b = refs['beam16'], refs['beam4']
  keys = sorted(a.keys() & b.keys())
  result = dict(n_valid=len(a), n_paired=len(keys), n_records=len(raw),
                n_timeouts=sum('timeout' in str(r.get('reason', '')) for r in raw.values()))
  if not keys: return result
  speeds = [a[k]['speed'] for k in keys]
  ratios = np.array([b[k]['best']/a[k]['best'] for k in keys])
  wall = math.fsum(a[k]['wall'] for k in keys)
  return dict(result, geomean_vs_heuristic=gm(speeds), geomean_vs_beam4=gm(ratios), total_wall_s=wall,
              wall_ratio_vs_beam4=wall/math.fsum(b[k]['wall'] for k in keys), wins=int(sum(ratios>1)),
              ties=int(sum(ratios==1)), losses=int(sum(ratios<1)), **distribution(speeds, 'vs_heuristic'),
              **distribution(ratios, 'vs_beam4'), **distribution([a[k]['wall'] for k in keys], 'wall_s'))


def metrics(row, horizon):
  result = {k: number(row.get(k)) for k in METRICS}
  if row.get('observed_siblings_proxy'):
    result['observed_siblings_proxy'] = project(row['observed_siblings_proxy'], METRICS[4:])
  result['token_mse'] = {str(h): number(row.get('token_mse', {}).get(str(h))) for h in range(1, horizon+1)}
  result['regret'] = {mode: {h: {k: number(x) for k,x in ks.items() if k.isdigit()}
                             for h,ks in row.get('regret', {}).get(mode, {}).items() if h in ('1','2','3','4')}
                      for mode in ('latent_rollout','encoder_score')}
  return result


def aggregate(seeds, scratch):
  """Walk metric dictionaries down to scalar observations. Delta is seed mean minus scratch."""
  maps = [s for s in [*seeds, scratch] if isinstance(s, dict)]
  if maps:
    return {k: aggregate([s.get(k) for s in seeds if s], (scratch or {}).get(k)) for k in sorted(set().union(*maps))}
  xs = [x for x in seeds if x is not None]
  mean = float(np.mean(xs)) if xs else None
  return dict(n=len(xs), mean=mean, std=float(np.std(xs)) if xs else None, scratch=scratch,
              delta=mean-scratch if mean is not None and scratch is not None else None)


def axis(docs):
  if not any(docs.values()): return None
  ssl = docs['ssl'] or {}
  best = next((e for e in ssl.get('epochs', []) if e['epoch']==ssl.get('best_epoch')), ssl)
  out = {'pretrain_ssl_val': metrics(best['ssl_val'], 8) if best.get('ssl_val') else None}
  for split, horizon in [('ssl_val',8), ('test_ood',4)]:
    def score(name):
      row = (docs.get(name) or {}).get(split)
      return metrics(row, horizon) if row else None
    seeds = [score(k) for k in (*SEEDS, OPTIONAL_FINETUNE) if k.startswith("finetune_")]
    scratch = score("scratch_s42_eval")
    out[split] = aggregate(seeds, scratch) if any(seeds) or scratch else None
  return out


def stats(rows):
  speeds = [r['speed'] for r in rows]
  bad = [t['us'] > r['heuristic_us'] for r in rows for t in r.get('timed') or []
         if number(t.get('us')) is not None and positive(r.get('heuristic_us')) and not t.get('drift_rejected') and
         not any(s in (t.get('reason') or '') for s in ('numerical', 'compile', 'error', 'clock_drift'))]
  def avg(field, scale=1):
    xs = [r[field] for r in rows if number(r.get(field)) is not None]
    return scale*math.fsum(xs)/len(xs) if xs else None
  return dict(n=len(rows), geomean_vs_heuristic=gm(speeds), **distribution(speeds, 'vs_heuristic'),
              total_wall_s=math.fsum(r['wall'] for r in rows), bad_cand_rate=sum(bad)/len(bad) if bad else None,
              bad_cand_count=sum(bad), bad_cand_denominator=len(bad),
              mean_k=avg('selective_k_used'), mean_latent_beam_ms=avg('latent_beam_gpu_s',1000),
              mean_ast_s=avg('ast_materialize_s'), mean_compile_s=avg('compile_and_time_s'),
              mean_infer_s=avg('model_infer_s'), replay_legal_rate=avg('replay_legal_rate'))


def paired(x, y, draws):
  diff = x-y
  p = float(wilcoxon(diff).pvalue) if len(x)>1 and diff.any() else 1.
  ratios = x/y
  ci = np.percentile(np.exp(np.log(ratios)[draws].mean(axis=1)), [2.5,97.5])
  return dict(wilcoxon_p=p, gmean_ratio=gm(ratios), bootstrap_ci95=ci.tolist())


def pareto(refs, live):
  if not live or not refs.get('beam4') or not refs.get('beam16'): return None
  all_rows = {k:v for k,v in refs.items() if v}
  all_rows.update({k:rows for k,(_,rows) in live.items()})
  keys = sorted(set.intersection(*(set(rows) for rows in all_rows.values())))
  if not keys: return None
  methods = {k:stats([rows[i] for i in keys]) for k,rows in all_rows.items()}
  b4, b16 = methods['beam4'], methods['beam16']
  draws = np.random.default_rng(42).integers(len(keys), size=(10000,len(keys)))
  for name,m in methods.items():
    m.update(pct_of_beam16_oracle=100*m['geomean_vs_heuristic']/b16['geomean_vs_heuristic'],
             pct_of_beam4=100*m['geomean_vs_heuristic']/b4['geomean_vs_heuristic'],
             wall_pct_beam4=100*m['total_wall_s']/b4['total_wall_s'],
             speedup_wall_vs_beam4=b4['total_wall_s']/m['total_wall_s'],
             speedup_wall_vs_beam16=b16['total_wall_s']/m['total_wall_s'])
    if name not in live: continue
    m['config'] = live[name][0]
    speeds = np.array([all_rows[name][i]['speed'] for i in keys])
    m['paired_vs'] = {ref: paired(speeds, np.array([all_rows[ref][i]['speed'] for i in keys]), draws)
                      for ref in ('beam16','beam4','v22_jepa') if ref in methods}
  frontier, best = [], 0
  for key in sorted(methods, key=lambda k:(methods[k]['total_wall_s'], -methods[k]['geomean_vs_heuristic'])):
    if methods[key]['geomean_vs_heuristic'] > best:
      frontier.append(key)
      best = methods[key]['geomean_vs_heuristic']
  result = dict(n_paired=len(keys), methods=methods, frontier=frontier, bootstrap_seed=42, bootstrap_reps=len(draws))
  # The historical 50.8% claim is for all V2-B kernels, NOT this intersection.
  history = list(refs['v2b'].values())
  if history and all(number(r.get('ast_materialize_s')) is not None for r in history):
    result['v2b_full_run'] = dict(n=len(history),ast_pct=100*math.fsum(r['ast_materialize_s'] for r in history)
                                                       /math.fsum(r['wall'] for r in history))
  return result


def config_id(path, doc):
  # Retain only public configuration tokens, not arbitrary run names or timestamps.
  tokens = re.findall(r'(?<![a-z0-9])(?:v3[-_]?\d{1,2}|pure|axis|zero|ast|sel|expk\d+|[bkhqs]\d{1,3}|cal|nocal|weighted|critic)(?![a-z0-9])', path.stem.lower())
  return '_'.join(tokens) or 'k'+str(number(doc.get('top_k')) or 0)


def scan(folder):
  runs = {}
  for path in sorted(folder.rglob('*.json')):
    doc = read(path)
    if not isinstance(doc,dict) or not isinstance(doc.get('kernels'),list) or not doc['kernels']: continue
    if not isinstance(doc['kernels'][0],dict) or 'kernel_hash' not in doc['kernels'][0] or doc.get('offline'): continue
    if doc.get('method') and not re.search(r'zero[-_ ]?ast|v3',str(doc['method']),re.I): continue
    rows = index(doc)
    if not rows: continue
    tag = config_id(path,doc)
    key = tag
    i = 1
    while key in runs:
      i += 1
      key = f'{tag}_{i}'
    cfg = project(doc, ('top_k','beam_width','horizon','branch_factor','selective_q_val','compile_workers'))
    cfg.update(project(doc.get('selective') or {}, ('tau_val','expand_k')))
    if doc.get('score_mode') in ('weighted','critic_only'): cfg['score_mode'] = doc['score_mode']
    for field in ('pure_zero_ast','seed_root_legal','calibrated'):
      if isinstance(doc.get(field),bool): cfg[field] = doc[field]
    runs[key] = cfg, rows
  return runs


def transfers(folder, missing):
  result = {}
  for gpu in ('l4','a100'):
    sub = next((d for d in sorted(folder.glob('*')) if d.name.lower()==gpu),folder/gpu)
    doc = read(sub/'transfer_summary.json') or {}
    fields = ('kernels','n_valid','geomean_speedup_vs_heuristic','pct_of_beam4','n_beam4_valid','wall_s','beam4_wall_s',
              'wall_pct_of_beam4','bad_cand_rate','bad_cand_count','bad_cand_denominator',
              'replay_legal_rate','mean_latent_beam_gpu_s')
    reported = {config_id(Path(k),v): project(v,fields) for k,v in doc.get('methods',{}).items()}
    raw_by_name = {}
    for path in sorted(sub.rglob('*.json')):
      rdoc = read(path)
      if isinstance(rdoc,dict) and isinstance(rdoc.get('kernels'),list) and rdoc['kernels'] and isinstance(rdoc['kernels'][0],dict) and 'kernel_hash' in rdoc['kernels'][0]:
        raw_by_name[config_id(path, rdoc)] = rdoc['kernels']
    methods = {}
    for name,(_,rows) in scan(sub).items():
      m = stats(list(rows.values()))
      ratios = [r['beam4_best_us']/r['best'] for r in rows.values() if r.get('beam4_valid') and positive(r['best']) and positive(r.get('beam4_best_us'))]
      m['n_beam4_valid'] = len(ratios)
      m['pct_of_beam4'] = 100*gm(ratios) if ratios else None
      if all(positive(r.get('beam4_wall_s')) for r in rows.values()):
        m['wall_pct_of_beam4'] = 100*m['total_wall_s']/math.fsum(r['beam4_wall_s'] for r in rows.values())
      raw_rows = raw_by_name.get(name) or []
      if raw_rows:
        m['n_total'] = len(raw_rows)
        m['n_drift_rejected_timed'] = sum(1 for r in raw_rows for t in (r.get('timed') or []) if t.get('drift_rejected') or t.get('reason') == 'clock_drift')
        m['n_drift_rejected_invalidated'] = sum(1 for r in raw_rows if not r.get('valid') and r.get('drift_rejected'))
        def _sel_drifted(r):
          if not r.get('valid'): return False
          if r.get('drift_rejected'): return True
          if not r.get('fallback_heuristic') and r.get('selected_replay'):
            return any(t.get('replay') == r.get('selected_replay') and (t.get('drift_rejected') or t.get('reason') == 'clock_drift') for t in (r.get('timed') or []))
          return False
        m['n_drift_rejected_selected'] = sum(1 for r in raw_rows if _sel_drifted(r))
      methods[name] = m
    if not reported or not reported.keys() <= methods.keys(): missing.append('transfer_'+gpu)
    if reported or methods: result[gpu] = dict(reported=reported, methods=methods)
  return result or None


def measured(row):
  return (row.get('valid') and not row.get('drift_rejected') and row.get('allclose') is not False and
          row.get('parity_allclose') is not False and positive(row.get('cold_compile_s')) and positive(row.get('steady_ms_median')))


def whole(doc, old):
  if not doc or not old or doc.get('dry_run'): return None
  rows = []
  for row in doc['rows']:
    if not measured(row): continue
    w, dt = label(row['workload']), label(row['dtype'])
    cold, step = row['cold_compile_s'], row['steady_ms_median']
    comparisons = {}
    for ref in old['rows']:
      if (ref['workload'],ref['dtype']) != (w,dt) or not measured(ref): continue
      c,t = ref['cold_compile_s'],ref['steady_ms_median']
      n = (c-cold)*1000/(step-t) if step!=t else None
      comparisons[label(ref['regime'])] = dict(cold_s=c, steady_ms=t, collapse_ratio=c/cold,
          n_star=n if n is not None and n>=0 else None, eventual_winner='v3' if (step,cold)<(t,c) else 'baseline' if (step,cold)>(t,c) else 'tie')
    # Include the producer's same-workload live stock fallback when no historical row exists.
    for pair in doc.get('crossovers',[]):
      if (pair['workload'],pair['dtype']) == (w,dt) and pair.get('source')=='live_stock':
        comparisons.setdefault(label(pair['b']),dict(source='live_stock',**project(pair,('baseline_cold_s','baseline_step_ms','n_star'))))
    jepa = comparisons.get('tinygrad_jepa_beam',{})
    rows.append(dict(workload=w,dtype=dt,cold_s=cold,steady_ms=step,steady_iqr_ms=number(row.get('steady_ms_iqr')),
                     cold_collapse_ratio=jepa.get('collapse_ratio'), n_star=jepa.get('n_star'), comparisons=comparisons))
  return dict(rows=rows) if rows else None


def pilot(doc, trace):
  if not doc or doc.get('dry_run'): return None
  groups = {}
  for r in doc['rows']:
    if r['status']!='ok' or r['mode'] not in ('eager','compile_default','compile_max_autotune'): continue
    if (r.get('parity') or {}).get('allclose') is False: continue
    t = r['steady_ms']
    if positive(t['median']) and positive(r['cold_s']):
      modes = groups.setdefault((label(r['kernel']),label(r['dtype'])),{})
      modes[r['mode']] = dict(cold_s=r['cold_s'],median_ms=t['median'],iqr_ms=number(t.get('iqr')))
  rows = []
  for (kernel,dt), modes in sorted(groups.items()):
    row = dict(kernel=kernel,dtype=dt,modes=modes)
    if len(modes)==3:
      e,d,m = (modes[key] for key in ('eager','compile_default','compile_max_autotune'))
      saved = d['median_ms']-m['median_ms']
      extra = m['cold_s']-d['cold_s']
      n = extra*1000/saved if saved>0 else None
      row.update(speedup=d['median_ms']/m['median_ms'],vs_eager=e['median_ms']/m['median_ms'],extra_cold_s=extra,
                 N_breakeven=n,first_step=max(0,math.ceil(n)) if n is not None else None)
    rows.append(row)
  direct = {}
  traces = (trace or {}).get('traces',[])
  for dt in sorted({label(r['dtype']) for r in traces}):
    configs = [r for r in traces if r['dtype']==dt]
    ok = [r for r in configs if r['status']=='ok' and positive(r['exec_us']['median'])
          and (r.get('parity') or {}).get('allclose') is not False]
    sweep = dict(n_configs=len(configs),n_valid=len(ok))
    if ok:
      best = min(ok,key=lambda r:r['exec_us']['median'])
      sweep.update(best_exec_us=best['exec_us']['median'],best_iqr_us=number(best['exec_us'].get('iqr')),
                   best_config=project(best['config'],('BLOCK_M','BLOCK_N','BLOCK_K','num_warps','num_stages')),
                   **distribution([r['exec_us']['median'] for r in ok],'exec_us'),
                   **distribution([r['compile_ms'] for r in ok],'compile_ms'))
    direct[dt] = sweep
  if not rows: return None
  pairs = [r for r in rows if 'speedup' in r]
  return dict(rows=rows,direct_sweep=direct or None,geomean_speedup=gm([r['speedup'] for r in pairs]) if pairs else None,
              total_autotune_wall_s=math.fsum(r['modes']['compile_max_autotune']['cold_s'] for r in rows if 'compile_max_autotune' in r['modes']),
              paired_extra_cold_s=math.fsum(r['extra_cold_s'] for r in pairs))


def build_summary(root=LAB, stage2_dir=None):
  runs = Path(root)/'runs'
  v3 = runs/'v3'
  stage2 = Path(stage2_dir) if stage2_dir else v3/'stage2'
  if stage2_dir and not stage2.is_absolute() and not stage2.exists():
    stage2 = next((base/stage2 for base in (Path(root),v3) if (base/stage2).is_dir()),stage2)
  missing = []
  docs = {name:read(stage2/name/'summary.json') for name in SEEDS}
  missing.extend('stage2_'+k for k,d in docs.items() if not d)
  docs[OPTIONAL_FINETUNE] = read(stage2/OPTIONAL_FINETUNE/'summary.json')
  raw = {name:read(runs/path) for name,path in REFERENCES.items()}
  refs = {k:index(d,k in ('beam16','beam4')) for k,d in raw.items()}
  missing.extend(k for k,d in refs.items() if not d)
  if raw['beam4'] and raw['beam16'] and raw['beam4'].keys()-raw['beam16'].keys(): missing.append('beam16_incomplete')
  live = scan(v3/'stage3_5060ti')
  trace = read(v3/'triton_config_traces.json')
  if not trace or not trace.get('traces'): missing.append('triton_config_traces')
  sections = dict(stage1_ssl_corpus=corpus(read(v3/'harvest_v3_ssl_summary.json')),
                  stage1_beam16_oracle=oracle(refs,raw['beam16']), stage2_axis_jepa=axis(docs),
                  stage3_pareto_5060ti=pareto(refs,live), stage3_cross_gpu_transfer=transfers(v3/'stage3_transfer',missing),
                  stage3_whole_model_coldstart=whole(read(v3/'whole_model_v3.json'),read(runs/'v22/whole_model_crossover.json')),
                  stage4_triton_pilot=pilot(read(v3/'triton_autotune_pilot.json'),trace))
  missing.extend(k for k,v in sections.items() if not v)
  return dict(sections,status={'missing_required':sorted(missing)})


def dumps(summary):
  return json.dumps(summary,indent=1,sort_keys=True,allow_nan=False)+'\n'


def main(argv=None):
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument('--root',type=Path,default=LAB)
  p.add_argument('--out',type=Path)
  p.add_argument('--stage2-dir',type=Path)
  p.add_argument('--strict',action='store_true')
  a = p.parse_args(argv)
  result = build_summary(a.root,a.stage2_dir)
  if a.strict and result['status']['missing_required']:
    print(dumps(result['status']))
    return 1
  out = a.out or a.root/'runs/v3/v3_consolidated_summary.json'
  out.parent.mkdir(exist_ok=True,parents=True)
  tmp = out.with_suffix('.json.tmp')
  tmp.write_text(dumps(result),encoding='utf-8')
  tmp.replace(out)
  return 0


if __name__=='__main__': raise SystemExit(main())
