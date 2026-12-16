"""CPU-only Phase A integration tests. All artifacts are synthetic and temporary."""
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
from scipy.stats import wilcoxon

LAB = Path(__file__).resolve().parents[1]


@pytest.fixture
def summary(monkeypatch):
    monkeypatch.syspath_prepend(str(LAB))
    from eval import v31_summary
    return v31_summary


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))


def kernel(i, speed=2, bad=True):
    return dict(kernel_hash=f'h{i}', valid=True, heuristic_us=12, method_best_us=12/speed,
                method_wall_s=1, beam4_best_us=6, beam4_wall_s=10, beam4_valid=True,
                beam16_best_us=3, replay_legal_rate=.75, selected_replay=[1],
                timed=[dict(valid=True, us=12/speed, replay=[1]), dict(valid=True, us=13 if bad else 10, replay=[2])])


def triton_row(i, policies):
    results = {}
    for name in policies:
        ex = name == 'exhaustive'
        r = dict(policy=name, valid=True, wall_ms=100 if ex else 10,
                 oracle_pct=100 if ex else 70+i+5*name.startswith('JEPA.'))
        if name.endswith('.adaptive2shot'):
            k = 8 if '.k8.' in name else 4
            ids = list(range(k))
            prior = ids[2:]
            changed = i % 2 == 0
            if changed:
                ids[2], ids[3] = ids[3], ids[2]
            r.update(k=k, selected_indices=ids, reranked=True, order_changed=changed,
                     calibration=dict(anchors=[0, 1], prior_indices=prior, order_changed=changed))
        results[name] = r
    return dict(spec=dict(kernel_hash=f't{i}', split='test_ood'), results=results, quick=False)


def fixture(runs, s):
    write(runs/'v3/beam16_oracle_60.json', {f'h{i}': dict(valid=i != 1, us=3) for i in range(60)})
    for name in (*s.AXIS.values(), *s.BASELINES):
        axis = name in s.AXIS.values()
        directory = 'v3/stage3_5060ti' if axis else 'v31/tinygrad'
        rows = [kernel(i, 4 if axis else 2) for i in range(60)]
        rows[0]['beam4_valid'] = False
        write(runs/directory/f'search_bench_{name}.json', dict(kernels=rows))
    for seed in (42, 43, 44):
        for arm, stage in [('ssl', 'finetune'), ('scratch', 'scratch')]:
            speed = seed-40 if arm == 'ssl' else 1
            rows = [kernel(i, speed, arm == 'scratch') for i in range(60)]
            write(runs/'v31/ssl_vs_scratch_live'/f'search_bench_{arm}_s{seed}_k4_cal.json', dict(kernels=rows))
            doc = dict(seed=42, arguments=dict(checkpoint='/' + 'home/' + f'private/{stage}_s{seed}/axis_jepa.pt'),
                       owner='hf://buckets/secret-owner', ssl_val=dict(policy_auroc=.8, token_mse={'8': .2}),
                       test_ood=dict(divergence_aurc=.1, invdyn_op_acc=.9, invdyn_axis_acc=.7))
            write(runs/'v3/stage2'/f'{stage}_s{seed}_eval/summary.json', doc)
    (runs/'v31/triton_live_s42.jsonl').write_text('\n'.join(json.dumps(triton_row(i, s.POLICIES)) for i in range(36)))


def test_strict_byte_identical_complete(tmp_path, summary):
    fixture(tmp_path/'runs', summary)
    out = tmp_path/'card.json'
    cmd = [sys.executable, str(LAB/'eval/v31_summary.py'), '--root', str(tmp_path), '--strict', '--out', str(out)]
    subprocess.run(cmd, check=True)
    first = out.read_bytes()
    subprocess.run(cmd, check=True)
    assert first == out.read_bytes()
    assert not any(t in first for t in (b'/' + b'home/', b'secret-owner', b'NaN', b'Inf', b'PENDING', b'TBD'))
    data = json.loads(first)
    assert not data['status']['missing_required']
    assert data['bootstrap_seed'] == 42 and data['bootstrap_reps'] == 10000
    tiny = data['tinygrad']
    assert len(tiny['paired_axis_vs']) == 5
    for name, p in tiny['paired_axis_vs'].items():
        r = tiny['methods'][name]
        assert (r['n_valid'], r['n_beam4_valid'], r['n_beam16_valid']) == (60, 59, 59)
        assert (r['pct_of_beam4'], r['pct_of_beam16']) == pytest.approx((100, 50))
        assert r['wall_pct_of_beam4'] == 10 and r['total_wall_s'] == 60
        assert r['bad_cand_rate'] == .5 and r['n_drift_rejected_selected'] == 0
        assert p['n_paired'] == 60 and p['bootstrap_ci95'] == pytest.approx([2, 2])
        assert p['wilcoxon_p'] == wilcoxon(np.full(60, 2.)).pvalue
    ab = data['ssl_vs_scratch']
    ssl = ab['live']['ssl']
    assert ssl['aggregate']['geomean_vs_heuristic'] == pytest.approx(dict(n=3, mean=3, std=(2/3)**.5))
    assert ssl['per_seed']['42']['replay_legal_rate'] == .75
    assert ab['offline']['scratch']['aggregate']['ssl_val_token_mse_h8']['mean'] == pytest.approx(.2)
    assert ab['offline']['ssl']['per_seed']['44']['test_ood_invdyn_axis_acc'] == .7
    paired = ab['paired_ssl_vs_scratch']
    assert paired['speedup']['n_paired'] == paired['bad_cand_rate']['n_wilcoxon'] == 180
    assert paired['speedup']['gmean_ratio'] == pytest.approx(24**(1/3))
    assert paired['bad_cand_rate']['bootstrap_ci95'] == [-.5, -.5]
    assert paired['bad_cand_rate']['wilcoxon_p'] == wilcoxon(np.full(180, -.5)).pvalue
    tr = data['triton']
    assert len(tr['policies']) == 11 and sum(map(len, tr['paired_vs'].values())) == 10
    adaptive = 'JEPA.k4.adaptive2shot'
    assert tr['policies'][adaptive] == pytest.approx(dict(n_total=36, n_valid=36, n_order_changed=18,
        pct_order_changed=50, total_wall_s=.36, wall_speedup_total=10, mean_oracle_pct=92.5,
        median_oracle_pct=92.5, iqr_oracle_pct=17.5))
    assert tr['paired_vs'][adaptive]['JEPA.k4.2shot']['wilcoxon_p'] == 1
    assert tr['paired_vs'][adaptive]['random.k4']['bootstrap_ci95'] == [5, 5]


def test_partial_intersection_and_ci(tmp_path, summary):
    rows = [kernel(i, i+1) for i in range(9)]
    rows[4]['valid'] = False
    rows[5]['timed'][1]['drift_rejected'] = True
    write(tmp_path/'runs/v3/stage3_5060ti/search_bench_axis_zero_ast_k2.json', dict(kernels=rows))
    write(tmp_path/'runs/v31/tinygrad/search_bench_random_k2.json', dict(kernels=[kernel(i) for i in reversed(range(2, 10))]))
    out = tmp_path/'out.json'
    args = ['--root', str(tmp_path), '--out', str(out), '--strict']
    assert summary.main(args) != 0 and not out.exists()
    assert summary.main(args+['--allow-partial']) == 0
    tiny = json.loads(out.read_text())['tinygrad']
    assert tiny['methods']['axis_zero_ast_k2']['bad_cand_denominator'] == 15
    p = tiny['paired_axis_vs']['random_k2']
    speeds = np.array([3, 4, 6, 7, 8, 9])
    assert p['n_paired'] == 6 and p['wilcoxon_p'] == wilcoxon(speeds-2).pvalue
    samples = np.random.default_rng(42).choice(speeds/2, size=(10000, 6))
    assert p['bootstrap_ci95'] == pytest.approx(np.percentile(np.prod(samples, axis=1)**(1/6), [2.5, 97.5]))


@pytest.mark.parametrize('where', ['doc', 'kernel', 'winner', 'clock'])
def test_selected_drift_always_fatal(tmp_path, summary, where):
    row = kernel(0)
    doc = dict(kernels=[row])
    if where in ('doc', 'kernel'):
        (doc if where == 'doc' else row)['n_drift_rejected_selected'] = 1
    elif where == 'winner':
        row['timed'][0]['drift_rejected'] = True
    else:
        row['clock_drift_mem_pct'] = 3.1
    write(tmp_path/'runs/v31/tinygrad/search_bench_bo_k4.json', doc)
    with pytest.raises(ValueError, match='selected drift'):
        summary.build_summary(tmp_path)


@pytest.mark.parametrize('token', ['NaN', 'Inf', 'TBD', 'PENDING', float('inf')])
def test_bad_artifact(tmp_path, summary, token):
    write(tmp_path/'runs/v31/tinygrad/search_bench_bo_k8.json', dict(kernels=[kernel(0)], note=token))
    with pytest.raises(ValueError):
        summary.build_summary(tmp_path)


def test_adaptive_evidence_and_clean_intersection(tmp_path, summary):
    path = tmp_path/'live.jsonl'
    rows = [triton_row(i, summary.POLICIES) for i in range(3)]
    name = 'JEPA.k4.adaptive2shot'
    rows[0]['results'][name]['drift_rejected'] = True
    rows[1]['results']['bo.k4']['valid'] = False
    path.write_text('\n'.join(map(json.dumps, rows)))
    data = summary.triton(path, [])
    assert data['policies'][name]['n_order_changed'] == 1
    assert data['paired_vs'][name]['bo.k4']['n_paired'] == 1
    r = rows[2]['results'][name]
    r['calibration']['order_changed'] = r['order_changed'] = False
    path.write_text('\n'.join(map(json.dumps, rows)))
    with pytest.raises(ValueError, match='order_changed'):
        summary.triton(path, [])


def test_duplicate_identity_and_empty_candidate_pairs(summary):
    with pytest.raises(ValueError, match='duplicate'):
        summary.search(dict(kernels=[kernel(0), kernel(0)]), {4: {}, 16: {}}, 2)
    result = summary.paired({'a': (0, 0), 'b': (1, 2)}, {'a': (1, 1), 'b': (0, 1)}, rates=True)
    assert result['n_paired'] == 2 and result['n_wilcoxon'] == 1
    assert result['pooled_delta'] == 0 and result['n_bootstrap_valid'] == 10000


def test_rerank_residual_audit(summary):
    row = triton_row(0, summary.POLICIES)['results']['JEPA.k4.adaptive2shot']
    row['calibration'].update(prior_scores=[0, 3, 2, 1], residual=[0, 0, 0, 2])
    assert summary.changed(row)
    row['calibration']['residual'][-1] = 0
    with pytest.raises(ValueError, match='score audit'):
        summary.changed(row)
