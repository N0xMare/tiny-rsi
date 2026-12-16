"""CPU-only checks for the paired v3.1 benchmark runners."""
import ast
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB))
from envs.tinygrad_rsi import baseline_search_v31 as B
from envs.triton_jepa import live_autotuner as L

H, K = L.H, L.K
GPU = H.detect_gpu_spec('RTX 5060 Ti')
SPEC = next(s for s in K.make_catalog() if s['split'] == 'test_ood')


@pytest.fixture(scope='module', autouse=True)
def cpu():
    assert os.environ['CUDA_VISIBLE_DEVICES'] == ''
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(threads)


def test_plan_only_real_helper(tmp_path):
    kh = '8bb84f295b9937d5d16748b424df569e1e12ebef96bbce1b8efb623f6b70edcd'
    if not (LAB / 'data/phase1_corpus' / (kh + '.pkl')).exists():
        pytest.skip('local phase 1 corpus required')
    keys, out = tmp_path / 'keys.json', tmp_path / 'plan.json'
    keys.write_text(json.dumps([kh]))
    B.main(['--plan-only', '--method', 'random_k8', '--kernels', str(keys), '--out-file', str(out)])
    row, = json.loads(out.read_text())['kernels']
    assert row['offline'] and not row['valid'] and not row['timed']
    assert row['method_wall_s'] is row['method_best_us'] is None
    pool = row['planned_pool']
    assert len(set(map(json.dumps, pool))) == len(pool) == 8
    assert all(1 <= len(seq) <= 4 and all(a[0] in B.OPS for a in seq) for seq in pool)


def action(i):
    return dict(op_name='SPLIT', axis_idx=i, axis_type=1, is_reduce=False,
                split_target_axis_type=2, split_top=False, log_arg=i)


def test_pool_features_and_exhaustion():
    def expand(kh, prefix, **kw):
        return [] if prefix else [dict(action=action(i), replay=[['SPLIT', i, i]]) for i in range(3)]
    backend = SimpleNamespace(expand=expand)
    pool = B.sample_pool(backend, 'k', 64, 42)
    assert len(pool) == 3 and pool == B.sample_pool(backend, 'k', 64, 42)
    x = B.features([action(1)])
    y = B.features([dict(action(1), op_name='TC'), action(2)])
    assert len(x) == len(y) and y[:6] == [2, 1, 1, 1, 0, 0]
    assert x != B.features([dict(action(1), log_arg=2)])
    assert x != B.features([dict(action(1), axis_type=3)])


def test_ei_and_online_acquisition():
    grid = np.linspace(-2, 2, 10)
    assert np.all(np.diff(B.expected_improvement(grid, 1., 0.)) > 0)
    assert np.all(np.diff(B.expected_improvement(0., grid + 2, 0.)) > 0)
    assert np.allclose(B.expected_improvement(grid, 0., 0.), grid.clip(0))
    x = grid[:, None]
    ids, y = [], []
    for v in [None, np.nan, -1., 2., 0., .1, -.3, .2]:
        i = B.bo_next(x, ids, y)
        assert i not in ids
        ids.append(i)
        y.append(v)
    assert B.bo_next(x, [0, 9], [1., -1.]) != B.bo_next(x, [0, 9], [-1., 1.])


@pytest.mark.parametrize('method', B.METHODS)
def test_search_budget_and_drift(monkeypatch, method):
    calls = []
    def time_batch(kh, seqs, workers):
        assert workers == 8
        calls.append(len(seqs))
        return [dict(valid=True, us=.1 if j == 0 else 5., drift_rejected=j == 0,
                     replay=r, num_err=0., tc_used=False, tol_atol=0., tol_rtol=0.,
                     clock_drift_mem_pct=0., clock_drift_gfx_pct=4. if j == 0 else 0., max_temp_c=60.)
                for j, r in enumerate(seqs, sum(calls[:-1]))]
    backend = SimpleNamespace(parallel_compile_and_time=time_batch, load=lambda kh: dict(
        heuristic_us=10., heuristic_iqr=.1, heuristic_ok=True, heuristic_num_err=0.,
        heuristic_drift_rejected=False, out_dtypes=['float'], model_family='f'))
    monkeypatch.setattr(B, 'sample_pool', lambda b, kh, n, seed: [([i], [action(i)]) for i in range(n)])
    opts = SimpleNamespace(method=method, compile_workers=8, seed=42, plan_only=False)
    cache = {'k': dict(valid=True, us=4., wall_s=.1)}
    row = B.search(backend, 'k', opts, [cache, cache])
    k = int(method[-1])
    assert calls == ([1]*k if method.startswith('bo') else [k])
    assert len({r['replay'][0] for r in row['timed']}) == k
    assert row['n_drift_rejected_timed'] == 1 and not row['n_drift_rejected_selected']
    assert row['speedup_vs_heuristic'] == 2 and row['beam4_best_us'] == 4


@pytest.fixture
def oracle(monkeypatch):
    monkeypatch.setattr(H, 'sync_time', H.time.perf_counter)
    configs = K.configs(SPEC)

    def run(policy, anchor=1., **kwargs):
        history = []
        def measure(s, c, *args):
            history.append(configs.index(c))
            t = anchor if len(history) == 2 else 10.
            return dict(H.blank(s, c, GPU), valid=t is not None, exec_us_median=t, exec_us_iqr=.1)
        result = L.tune(SimpleNamespace(gpu=GPU, measure=measure), SPEC, (), None, policy, **kwargs)
        assert result['selected_indices'] == history
        assert len(set(history)) == len(history) == result['k']
        json.dumps(result, allow_nan=False)
        return result
    return run


@pytest.mark.parametrize('k', [2, 4, 8])
def test_random(oracle, k):
    name = f'random.k{k}'
    ids = oracle(name)['selected_indices']
    assert len(ids) == k and ids == oracle('random.k8')['selected_indices'][:k]
    assert ids != oracle(name, seed=99)['selected_indices']
    assert all(0 <= i < 36 for i in ids)


@pytest.mark.parametrize('k', [4, 8])
def test_triton_bo(oracle, k):
    x = np.asarray([H.encode_config_action(c, SPEC, GPU)[0] for c in K.configs(SPEC)], float)
    d = np.linalg.norm((x - x[0]) / np.maximum(x.std(0), 1e-12), axis=1)
    ids = oracle(f'bo.k{k}')['selected_indices']
    assert len(ids) == k and ids[0] == 0 and d[ids[1]] == pytest.approx(max(d))
    assert ids[2:] != oracle(f'bo.k{k}', anchor=100.)['selected_indices'][2:]
    assert oracle(f'bo.k{k}', anchor=None)['k'] == k


@pytest.mark.parametrize('label,tau,k', [('k4', None, 4), ('k8', None, 8),
                                         ('selective', .4, 8), ('selective', .6, 4)])
def test_two_shot_feedback(monkeypatch, oracle, label, tau, k):
    # Even non-anchors lie near the default, odd ones near the JEPA top tile.
    scores = -.01 * np.arange(36)
    scores[1] = .1
    z = (np.arange(36) % 2)[:, None]
    monkeypatch.setattr(L, 'adaptive_prior', lambda *_: (scores, z, np.full(36, .5)))
    policy = f'JEPA.{label}.adaptive2shot'
    fast, slow, bad = [oracle(policy, anchor=t, tau=tau) for t in (1., 100., None)]
    for r in (fast, slow, bad):
        assert r['k'] == k and r['selected_indices'][:2] == [0, 1]
        assert r['reranked'] and r['order_changed']
        assert r['selected_indices'][2:] != r['calibration']['prior_indices']
    assert fast['selected_indices'][2:] != slow['selected_indices'][2:]
    assert fast['selected_indices'][2] == 3 and slow['selected_indices'][2] == 2
    assert bad['calibration']['observations'][1] < 0


def test_real_prior_and_threshold(monkeypatch):
    train = next(s for s in K.make_catalog() if s['split'] == 'train')
    scale = L.M.fit_scaler([H.blank(train, c, GPU) for c in K.configs(train)])
    bundle = L.M.TritonJEPA().eval(), scale
    rows = [H.blank(SPEC, c, GPU) for c in K.configs(SPEC)]
    scores, latent, u = L.adaptive_prior(bundle, rows)
    pred = L.M.predict(bundle, rows, ranking_only=True)
    assert np.allclose(scores, pred['score']) and np.allclose(u, pred['uncertainty'])
    assert latent.shape == (36, 192)
    def val_only(bundle, rows):
        assert all(r['spec']['split'] == 'val' and not r['valid'] for r in rows)
        return None, None, np.arange(36)
    monkeypatch.setattr(L, 'adaptive_prior', val_only)
    assert L.adaptive_threshold(bundle, GPU) == 17.5


def test_policy_modes_and_import_isolation(capsys):
    for args, expected in [([], L.LEGACY), (['--v31-baselines'], L.PAIRED)]:
        L.main(['--dry-run', *args])
        assert json.loads(capsys.readouterr().out)['policies'] == list(expected)
    assert not any(p.startswith('torch.') for p in L.PAIRED)
    for path in Path(L.__file__).parent.rglob('*.py'):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, (ast.ImportFrom, ast.Import)):
                assert 'tinygrad' not in ast.unparse(node)
