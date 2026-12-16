"""Equal-budget random walks and sequential GP-EI over legal schedule trajectories."""
import argparse
import json
import math
import os
import random
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.special import ndtr
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern
from sklearn.preprocessing import StandardScaler

if __package__:
    from . import zero_ast_search as Z
else:
    import zero_ast_search as Z

LAB = Z.LAB
OPS = ('TC', 'SPLIT', 'PADTO', 'SWAP')
METHODS = ('random_k2', 'random_k4', 'random_k8', 'bo_k4', 'bo_k8')


def features(actions):
    """Canonical action metadata at the parent scheduler, padded in trajectory order."""
    ops = [a['op_name'] for a in actions]
    x = [len(ops), int('TC' in ops), *(ops.count(op) for op in OPS)]
    for a in actions:
        x.extend([*(int(a['op_name'] == op) for op in OPS), a['axis_idx'], a['axis_type'],
                  int(a['is_reduce']), a['split_target_axis_type'], int(a['split_top']), a['log_arg']])
    return x + [0] * (10 * (4 - len(actions)))


def sample_pool(backend, kh, size, seed):
    """Uniform depth then uniform outgoing edge, not uniform over all leaves.

    Cache get_kernel_actions RPCs by prefix. Prune exhausted subtrees separately
    for each target depth, so even small legal spaces terminate without retries.
    """
    rng = random.Random(f'{seed}:{kh}')
    edges, available = {}, {}
    depths = list(range(1, 5))
    pool, seen = [], set()

    def walk(path, replay, actions, depth):
        if len(path) == depth:
            key = json.dumps(replay, sort_keys=True)
            if key not in seen:
                seen.add(key)
                pool.append((replay, actions))
            return True
        if path not in edges:
            edges[path] = [c for c in backend.expand(kh, replay, with_graphs=False)
                           if c['action']['op_name'] in OPS]
        if (path, depth) not in available:
            available[path, depth] = list(range(len(edges[path])))
        choices = available[path, depth]
        if choices:
            i = rng.choice(choices)
            child = edges[path][i]
            if walk(path + (i,), child['replay'], actions + [child['action']], depth):
                choices.remove(i)
        return not choices

    while depths and len(pool) < size:
        depth = rng.choice(depths)
        if walk((), [], [], depth):
            depths.remove(depth)
    return pool


def expected_improvement(mu, std, best):
    gain = np.asarray(mu) - best
    std = np.asarray(std)
    z = gain / np.maximum(std, 1e-12)
    return np.maximum(0., gain * ndtr(z) + std * np.exp(-.5*z*z) / math.sqrt(2*math.pi))


def bo_next(x, indices, values):
    """Fixed hyperparameters: few observations, no unstable MLE or held-out labels."""
    if not indices:
        return 0  # seeded first walk
    remaining = np.setdiff1d(np.arange(len(x)), indices)
    y = np.array([v if v is not None and math.isfinite(v) else -5. for v in values])
    length = math.sqrt(max(1, np.count_nonzero(np.ptp(x, axis=0))))
    gp = GaussianProcessRegressor(kernel=Matern(length, nu=2.5), optimizer=None, alpha=1e-3)
    gp.fit(x[indices], y)
    mu, std = gp.predict(x[remaining], return_std=True)
    return int(remaining[np.argmax(expected_improvement(mu, std, y.max()))])


def search(backend, kh, args, caches):
    info = backend.load(kh)
    start = perf_counter()  # same boundary as ZeroAstBeamSearcher: excludes heuristic
    heur = info['heuristic_us']
    k = int(args.method[-1])
    bo = args.method.startswith('bo')
    pool = sample_pool(backend, kh, 64 if bo else k, args.seed)
    replays = [r for r, _ in pool]
    timed, ids, values = [], [], []
    if pool and bo:
        x = StandardScaler().fit_transform([features(a) for _, a in pool])
    # Direct KernelBench launches (full grid, no shrunk test size or beam search).
    if not args.plan_only and pool:
        if bo:
            for _ in range(min(k, len(pool))):
                i = bo_next(x, ids, values)
                row, = backend.parallel_compile_and_time(kh, [replays[i]], args.compile_workers)
                timed.append(row)
                ids.append(i)
                ok = row['valid'] and not row.get('drift_rejected')
                values.append(math.log(heur / row['us']) if ok else None)
        else:
            timed = backend.parallel_compile_and_time(kh, replays, args.compile_workers)
    wall = perf_counter() - start
    ok = [r for r in timed if r['valid'] and not r.get('drift_rejected')]
    winner = min(ok, key=lambda r: r['us'], default=None)
    if winner and winner['us'] >= heur:
        winner = None
    best = winner['us'] if winner else heur
    drift = bool(info['heuristic_drift_rejected'])
    (b4, u4), (_, u16) = [Z._baseline(cache, kh, heur) for cache in caches]
    selected = winner or {key: info['heuristic_' + key] for key in (
        'tc_used', 'tol_atol', 'tol_rtol', 'clock_drift_gfx_pct', 'clock_drift_mem_pct', 'max_temp_c')}
    rec = dict(kernel_hash=kh, model_family=info['model_family'], offline=args.plan_only,
               valid=bool(info['heuristic_ok'] and not drift and not args.plan_only),
               heuristic_us=heur, heuristic_iqr=info['heuristic_iqr'], method_best_us=best,
               speedup_vs_heuristic=heur/best if best else None, method_wall_s=None if args.plan_only else wall,
               beam4_best_us=u4, beam4_wall_s=b4.get('wall_s'), beam4_valid=b4.get('valid'),
               beam4_cached=bool(b4), beam16_best_us=u16, timed=timed, num_compiled=len(timed),
               pool_size=len(pool), budget_shortfall=max(0, k-len(pool)), fallback_heuristic=not winner,
               selected_replay=winner['replay'] if winner else [], drift_rejected=drift,
               n_drift_rejected_timed=sum(bool(r.get('drift_rejected')) for r in timed),
               n_drift_rejected_selected=int(drift), out_dtypes=info['out_dtypes'],
               num_tol_atol=selected['tol_atol'], num_tol_rtol=selected['tol_rtol'],
               num_err_max=max((v for v in [info['heuristic_num_err'], *(r['num_err'] for r in ok)]
                                if v is not None), default=None))
    for key in ('tc_used', 'clock_drift_gfx_pct', 'clock_drift_mem_pct', 'max_temp_c'):
        rec[key] = selected[key]
    if args.plan_only:
        rec['planned_pool'] = replays
    return rec


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--method', choices=METHODS, required=True)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--plan-only', '--dry-run', action='store_true')
    p.add_argument('--kernels', type=Path, default=LAB/'runs/v2/selective_5060ti/kernels_60.json')
    p.add_argument('--corpus', type=Path, default=LAB/'data/phase1_corpus')
    p.add_argument('--beam4-cache', type=Path, default=LAB/'runs/phase2/search/beam4_cache_60.json')
    p.add_argument('--beam16-cache', type=Path, default=LAB/'runs/v3/beam16_oracle_60.json')
    p.add_argument('--out-dir', type=Path, default=LAB/'runs/v31')
    p.add_argument('--out-file', type=Path)
    p.add_argument('--compile-workers', type=int, default=8)
    p.add_argument('--repeats', type=int, default=7)
    p.add_argument('--warmup', type=int, default=2)
    args = p.parse_args(argv)
    if args.repeats < 3 or min(args.warmup, args.compile_workers) < 1:
        p.error('need >=3 repeats and positive warmup/workers')
    if not args.plan_only and (os.getenv('GPU_GUARD_ALLOW_NO_PERSIST') == '1' or os.getenv('GPU_GUARD_ALLOW_NAMES')):
        p.error('strict GPU guard required')
    out = args.out_file
    if not args.plan_only and not out:
        out = args.out_dir / f'search_bench_{args.method}.json'
    if out and (out.name == 'splits.json' or 'virgin' in str(out.resolve()).lower() or
                out.resolve() in [f.resolve() for f in (args.kernels, args.beam4_cache, args.beam16_cache)]):
        p.error('protected output path')
    keys = json.loads(args.kernels.read_text())
    if isinstance(keys, dict):
        keys = keys.get('kernels', keys)
    caches = [{} if args.plan_only else json.loads(f.read_text()) for f in (args.beam4_cache, args.beam16_cache)]
    # v3_summary.scan accepts only method tags containing v3 or zero_ast.
    result = dict(method=f'v31_{args.method}', policy=args.method, seed=args.seed,
                  top_k=int(args.method[-1]), horizon=4, repeats=args.repeats, warmup=args.warmup,
                  compile_workers=args.compile_workers, offline=args.plan_only, kernels=[])
    backend = Z.SubprocessBackend(args.corpus, args.plan_only, args.repeats, args.warmup)
    try:
        for key in keys:
            kh = key['kernel_hash'] if isinstance(key, dict) else key
            result['kernels'].append(search(backend, kh, args, caches))
    finally:
        backend.close()  # fail closed before writing if guard rejects the session
    for field in ('n_drift_rejected_timed', 'n_drift_rejected_selected'):
        result[field] = sum(r[field] for r in result['kernels'])
    text = json.dumps(Z.js._clean(result), allow_nan=False, indent=1)
    if out:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text + '\n')
        print(json.dumps(dict(out=str(out), kernels=len(result['kernels']))))
    else:
        print(text)


if __name__ == '__main__':
    main()
