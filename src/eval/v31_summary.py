"""Phase A file-only summary. Comparisons are left vs right on sorted clean pairs.

Speedup intervals are geometric ratios; signed ranks use raw speedup differences.
Oracle deltas are percentage points. Bad-rate bootstrap resamples whole pairs
(including zero-count kernels), then recomputes both pooled candidate fractions.
Signed ranks for rates require a defined fraction on both sides.
"""
import argparse
import math
import importlib.util
from pathlib import Path
from statistics import fmean, median, pstdev

import numpy as np
from scipy.stats import wilcoxon

if __package__:
    from . import v3_phase2_summary as phase2
else:
    # Also support runpy consumers without modifying the interpreter search path.
    spec = importlib.util.spec_from_file_location('v3_phase2_summary', Path(__file__).with_name('v3_phase2_summary.py'))
    phase2 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(phase2)

LAB = Path(__file__).resolve().parents[1]
SEEDS = (42, 43, 44)
BASELINES = ('random_k2', 'random_k4', 'random_k8', 'bo_k4', 'bo_k8')
AXIS = {2: 'axis_zero_ast_k2', 4: 'axis_zero_ast_k4_cal', 8: 'axis_zero_ast_k8_cal'}
POLICIES = ('exhaustive', 'JEPA.k4.0shot', 'JEPA.k4.2shot',
            *(b.replace('_', '.') for b in BASELINES),
            *(f'JEPA.{k}.adaptive2shot' for k in ('k4', 'k8', 'selective')))
LIVE_FIELDS = ('geomean_vs_heuristic', 'pct_of_beam4', 'pct_of_beam16', 'total_wall_s',
               'wall_pct_of_beam4', 'bad_cand_rate', 'replay_legal_rate', 'n_drift_rejected_selected')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def identity(row):
    key = row['kernel_hash']
    require(isinstance(key, str) and key.strip(), 'invalid kernel identity')
    return key


def signed_rank(diff):
    return float(wilcoxon(diff).pvalue) if len(diff) > 1 and diff.any() else 1.0


def paired(left, right, rates=False):
    keys = sorted(left.keys() & right.keys())
    n = len(keys)
    if not n:
        return {'n_paired': 0}
    a, b = (np.array([data[k] for k in keys], dtype=float) for data in (left, right))
    rng = np.random.default_rng(42)
    draws = rng.integers(n, size=(10000, n))
    if rates:
        valid = (a[:, 1] > 0) & (b[:, 1] > 0)
        require(valid.any(), 'no paired candidate rates')
        # Redraw undefined resamples rather than treating 0/0 as a zero rate.
        totals = np.column_stack((a, b))
        sums = totals[draws].sum(axis=1)
        while (empty := (sums[:, 1] == 0) | (sums[:, 3] == 0)).any():
            sums[empty] = totals[rng.integers(n, size=(empty.sum(), n))].sum(axis=1)
        sample = sums[:, 0]/sums[:, 1] - sums[:, 2]/sums[:, 3]
        x, y = (v[:, 0].sum()/v[:, 1].sum() for v in (a, b))
        diff = a[valid, 0] / a[valid, 1] - b[valid, 0] / b[valid, 1]
        result = dict(pooled_delta=float(x-y), n_wilcoxon=len(diff), n_bootstrap_valid=len(sample))
    else:
        diff = a-b
        logs = np.log(a/b)
        sample = np.exp(logs[draws].mean(axis=1))
        result = dict(gmean_ratio=float(np.exp(logs.mean())))
    return dict(result, n_paired=n, wilcoxon_p=signed_rank(diff),
                bootstrap_ci95=np.percentile(sample, [2.5, 97.5]).tolist())


def search(doc, caches, k):
    require(phase2.clean(doc) and not doc.get('allow_test_size') and doc.get('top_k', k) == k,
            'invalid live search or budget')
    raw = doc['kernels']
    require(len({identity(r) for r in raw}) == len(raw), 'duplicate search kernel')
    require(all(r.get('n_drift_rejected_selected', 0) == 0 for r in [doc, *raw]), 'selected drift')
    speeds, counts, legal = {}, {}, []
    beams = {4: [], 16: []}
    walls = []
    for r in raw:
        if r.get('valid') is not True:
            continue
        require(not phase2.drift(r) and not any(map(phase2.drift, phase2.selected(r))), 'selected drift')
        if not phase2.clean(r) or not all(phase2.positive(r.get(f)) for f in
                                         ('heuristic_us', 'method_best_us', 'method_wall_s')):
            continue
        key = identity(r)
        best = r['method_best_us']
        speeds[key] = r['heuristic_us'] / best
        walls.append(r['method_wall_s'])
        timed = r['timed']
        require(len(timed) <= k, 'over budget')
        bad = [t['us'] > r['heuristic_us'] for t in timed if phase2.clean(t) and phase2.positive(t.get('us'))
               and not any(s in (t.get('reason') or '') for s in ('compile', 'error', 'numerical', 'clock_drift'))]
        counts[key] = (sum(bad), len(bad))
        if r.get('replay_legal_rate') is not None:
            rate = phase2.num(r['replay_legal_rate'])
            require(rate is not None and 0 <= rate <= 1, 'invalid legal rate')
            legal.append(rate)
        # _baseline substitutes the heuristic for invalid cache entries, notably
        # BEAM16 where the producer does not serialize a validity flag.
        for width, cache in caches.items():
            prefix = f'beam{width}_'
            ref = cache.get(key, {})
            if cache and (not ref or not phase2.clean(ref) or ref.get('valid') is not True):
                continue
            us = ref.get('us', r.get(prefix+'best_us'))
            wall = ref.get('wall_s', r.get(prefix+'wall_s'))
            if (r.get(prefix+'valid', True) is not True or r.get(prefix+'reason') == 'clock_drift'
                    or not phase2.positive(us) or (width == 4 and not phase2.positive(wall))):
                continue
            beams[width].append((us/best, r['method_wall_s'], wall))
    require(speeds, 'no clean search kernels')
    hits, size = map(sum, zip(*counts.values()))
    result = dict(n_total=len(raw), n_valid=len(speeds), geomean_vs_heuristic=phase2.gm(list(speeds.values())),
                  total_wall_s=math.fsum(walls), bad_cand_count=hits, bad_cand_denominator=size,
                  bad_cand_rate=hits/size if size else None, n_drift_rejected_selected=0,
                  replay_legal_rate=fmean(legal) if legal else None)
    for width, pairs in beams.items():
        result[f'n_beam{width}_valid'] = len(pairs)
        result[f'pct_of_beam{width}'] = 100*phase2.gm([p[0] for p in pairs]) if pairs else None
    b4 = beams[4]
    result['wall_pct_of_beam4'] = (100*math.fsum(p[1] for p in b4)/math.fsum(p[2] for p in b4) if b4 else None)
    return result, speeds, counts


def offline(doc):
    val, ood = doc['ssl_val'], doc['test_ood']
    values = dict(ssl_val_policy_auroc=val['policy_auroc'], ssl_val_token_mse_h8=val['token_mse']['8'],
                  test_ood_divergence_aurc=ood['divergence_aurc'], test_ood_invdyn_op_acc=ood['invdyn_op_acc'],
                  test_ood_invdyn_axis_acc=ood['invdyn_axis_acc'])
    require(all(phase2.num(v) is not None for v in values.values()), 'invalid offline metric')
    return values


def summarize(seeds, fields):
    stats = {}
    for field in fields:
        vals = [r[field] for r in seeds.values() if r[field] is not None]
        if vals:
            stats[field] = dict(n=len(vals), mean=fmean(vals), std=pstdev(vals))
    return dict(per_seed=seeds, aggregate=stats)


def ablation(runs, caches, missing):
    result = {'live': {}, 'offline': {}}
    speeds, counts = {}, {}
    splits = set()
    for arm, stage in [('ssl', 'finetune'), ('scratch', 'scratch')]:
        live, scores = {}, {}
        speeds[arm], counts[arm] = {}, {}
        for seed in SEEDS:
            name = f'{arm}_s{seed}'
            path = runs/'v31/ssl_vs_scratch_live'/f'search_bench_{name}_k4_cal.json'
            if path.is_file():
                doc = phase2.read(path)
                require(doc.get('seed', seed) == seed, 'live seed mismatch')
                row, speed, bad = search(doc, caches, 4)
                live[str(seed)] = row
                if len(speed) != 60 or row['n_total'] != 60 or any(row[f] is None for f in LIVE_FIELDS):
                    missing.append('live_metrics.'+name)
                speeds[arm].update({(seed, h): v for h, v in speed.items()})
                counts[arm].update({(seed, h): v for h, v in bad.items()})
            else:
                missing.append('live.'+name)
            path = runs/'v3/stage2'/f'{stage}_s{seed}_eval/summary.json'
            if path.is_file():
                doc = phase2.read(path)
                # The eval RNG can differ from the training seed (finetune_s44).
                checkpoint = doc.get('arguments', {}).get('checkpoint')
                if checkpoint:
                    require(Path(checkpoint).parent.name == f'{stage}_s{seed}', 'offline checkpoint mismatch')
                else:
                    require(doc.get('seed', seed) == seed, 'offline seed mismatch')
                splits.add(doc.get('splits_sha256'))
                scores[str(seed)] = offline(doc)
            else:
                missing.append('offline.'+name)
        result['live'][arm] = summarize(live, LIVE_FIELDS)
        result['offline'][arm] = summarize(scores, next(iter(scores.values()), {}))
    require(len(splits) <= 1, 'inconsistent offline splits')
    ssl, scratch = (result['offline'][arm]['aggregate'] for arm in ('ssl', 'scratch'))
    result['offline']['delta_ssl_minus_scratch'] = {
        field: ssl[field]['mean']-scratch[field]['mean'] for field in ssl if field in scratch
    }
    a, b = speeds['ssl'], speeds['scratch']
    if len(a.keys() & b.keys()) != 180 or len({h for _, h in a}) != 60:
        missing.append('matched_180')
    result['paired_ssl_vs_scratch'] = dict(speedup=paired(a, b),
                                         bad_cand_rate=paired(counts['ssl'], counts['scratch'], rates=True))
    return result


def changed(row):
    flag = row['order_changed']
    require(type(flag) is bool and row.get('reranked', True) is True, 'invalid order_changed')
    cal = row.get('calibration') or {}
    require(cal.get('order_changed', flag) is flag, 'inconsistent order_changed')
    if 'selected_indices' in row or 'prior_indices' in cal:
        ids = row['selected_indices']
        prior = cal['prior_indices']
        require(len(ids) == len(set(ids)) == row.get('k', len(ids)) and ids[:2] == cal['anchors']
                and len(set(prior + ids[:2])) == len(ids)
                and len(prior) == len(ids)-2 and (prior != ids[2:]) == flag, 'order_changed audit failed')
        if 'prior_scores' in cal:
            scores, residual = (np.asarray(cal[f], dtype=float) for f in ('prior_scores', 'residual'))
            require(scores.ndim == 1 and scores.shape == residual.shape, 'invalid rerank scores')
            remaining = np.setdiff1d(np.arange(len(scores)), ids[:2])
            for values, expected in ((scores, prior), (scores+residual, ids[2:])):
                top = remaining[np.argsort(-values[remaining], kind='stable')[:len(prior)]]
                require(top.tolist() == expected, 'order_changed score audit failed')
    return flag


def triton(path, missing):
    values = {name: {} for name in POLICIES}
    seen = set()
    if path.exists():
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            row = phase2.loads(line)
            key = identity(row['spec'])
            require(key not in seen, 'duplicate live kernel')
            seen.add(key)
            require(not row.get('quick') and row['spec'].get('split', 'test_ood') == 'test_ood', 'not full OOD')
            results = row['results']
            ex = results['exhaustive']
            for name in POLICIES:
                if name not in results:
                    missing.append('triton.'+name)
                    continue
                r = results[name]
                require(r.get('policy', name) == name and r.get('seed', 42) == 42, 'policy or seed mismatch')
                if not phase2.clean(row) or not all(t.get('valid') is True and phase2.clean(t)
                                                    and phase2.positive(t.get('wall_ms')) for t in (r, ex)):
                    continue
                require(phase2.positive(r.get('oracle_pct')), 'invalid oracle percentage')
                audit = False
                if name.endswith('.adaptive2shot'):
                    audit = changed(r)
                    if 'selected_indices' not in r:
                        missing.append('rerank_evidence.'+name)
                if name != 'exhaustive' and 'k' in r:
                    budgets = (4, 8) if '.selective.' in name else (int(name.split('.')[1][-1]),)
                    require(r['k'] in budgets, 'incorrect Triton budget')
                values[name][key] = (r['oracle_pct'], r['wall_ms'], ex['wall_ms'], audit)
    if len(seen) != 36:  # three OOD families x six shapes x two dtypes
        missing.append('triton_ood_36')
    policies, oracle = {}, {}
    for name, data in values.items():
        oracle[name] = {k: v[0] for k, v in data.items()}
        if not data:
            missing.append('triton.'+name)
            continue
        pct, walls, exhaustive, changes = zip(*data.values())
        wall = math.fsum(walls)
        stats = dict(n_total=len(seen), n_valid=len(data), mean_oracle_pct=fmean(pct), median_oracle_pct=median(pct),
                     iqr_oracle_pct=float(np.subtract(*np.percentile(pct, [75, 25]))), total_wall_s=wall/1000,
                     wall_speedup_total=math.fsum(exhaustive)/wall)
        if name.endswith('.adaptive2shot'):
            stats.update(n_order_changed=sum(changes), pct_order_changed=100*fmean(changes))
        policies[name] = stats
    comparisons = {}
    for names, refs in [(('JEPA.k4.0shot', 'JEPA.k4.adaptive2shot'), ('random.k4', 'bo.k4', 'JEPA.k4.2shot')),
                        (('JEPA.k8.adaptive2shot', 'JEPA.selective.adaptive2shot'), ('random.k8', 'bo.k8'))]:
        for name in names:
            comparisons[name] = {ref: phase2.comparison(oracle[name], oracle[ref]) for ref in refs}
            if any(not row['n_paired'] for row in comparisons[name].values()):
                missing.append('triton_pairs.'+name)
    return dict(policies=policies, paired_vs=comparisons)


def build_summary(root=LAB):
    runs = Path(root)/'runs'
    missing = []
    caches = {4: phase2.read(runs/'phase2/search/beam4_cache_60.json'),
              16: phase2.read(runs/'v3/beam16_oracle_60.json')}
    methods, speeds, comparisons = {}, {}, {}
    for name in (*AXIS.values(), *BASELINES):
        axis = name in AXIS.values()
        folder = 'v3/stage3_5060ti' if axis else 'v31/tinygrad'
        path = runs/folder/f'search_bench_{name}.json'
        if not path.is_file():
            missing.append(name)
            continue
        doc = phase2.read(path)
        require(doc.get('policy', name) == name, 'search policy mismatch')
        k = next(k for k, tag in AXIS.items() if tag == name) if axis else int(name[-1])
        stats, speeds[name], _ = search(doc, caches, k)
        methods[name] = stats
        if stats['n_total'] != 60 or any(stats[f] is None for f in LIVE_FIELDS[:6]):
            missing.append('metrics.'+name)
        if not caches[16] and any('beam16_valid' not in r for r in doc['kernels']):
            missing.append('beam16_validity')
    for name in BASELINES:
        ref = AXIS[int(name[-1])]
        comp = paired(speeds.get(ref, {}), speeds.get(name, {}))
        comparisons[name] = dict(axis_method=ref, **comp)
        if not comp['n_paired']:
            missing.append('paired.'+name)
    result = dict(bootstrap_seed=42, bootstrap_reps=10000,
                  tinygrad=dict(methods=methods, paired_axis_vs=comparisons),
                  ssl_vs_scratch=ablation(runs, caches, missing),
                  triton=triton(runs/'v31/triton_live_s42.jsonl', missing))
    result['status'] = dict(missing_required=sorted(set(missing)))
    return result


def dumps(summary):
    text = phase2.dumps(summary)
    require('/home/' not in text and 'buckets/' not in text, 'private output')
    return text


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=LAB)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--strict', action='store_true')
    parser.add_argument('--allow-partial', action='store_true', help='permit missing inputs or small fixtures')
    args = parser.parse_args(argv)
    try:
        result = build_summary(args.root)
        text = dumps(result)
    except (ValueError, LookupError, TypeError, AttributeError, ArithmeticError, OSError):
        parser.error('invalid Phase A artifact: check schema, drift, pairing and finite values')
    if args.strict and result['status']['missing_required'] and not args.allow_partial:
        print(dumps(result['status']))
        return 1
    out = args.out or args.root/'runs/v31/v31_summary.json'
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix('.json.tmp')
    tmp.write_text(text, encoding='utf-8')
    tmp.replace(out)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
