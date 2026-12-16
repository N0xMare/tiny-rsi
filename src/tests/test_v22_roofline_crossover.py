"""CPU regression checks. Run from the flake shell; subprocesses always hide CUDA."""
import itertools
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB / 'eval'))
import pytorch_roofline_bench as pt
import whole_model_crossover_bench as cross

# Full model totals (matmul-class FLOPs, ideal bf16 bytes, ideal fp32 bytes).
TOTALS = {
    'llama_decode': (42_741_760, 42_365_060, 84_730_116),
    'llama_prefill': (2_734_686_208, 42_947_840, 85_895_424),
    'resnet18_train': (13_909_032_960, 280_974_756, 382_238_916),
    'mnist_convnet_train': (20_059_717_632, 29_848_308, 58_289_988),
}


@pytest.mark.parametrize('name,dt', list(itertools.product(TOTALS, ['bf16', 'fp32'])))
def test_roofline(name, dt):
    config = cross.real.WORKLOADS[name]
    for field in ('cfg', 'kind', 'tiny'):
        assert pt.WORKLOADS[name][field] == config[field]
    p = pt.analytic_profile(name, dt)
    flops, bf, fp = TOTALS[name]
    size = bf if dt == 'bf16' else fp
    assert sum(p['flops_breakdown'].values()) == p['flops_per_step'] == flops
    assert sum(p['bytes_breakdown'].values()) == p['min_bytes_per_step'] == size
    assert p['oi_flop_per_byte'] == flops / size
    peaks = pt.peak_table()
    assert peaks['mem_bw_gbs'] == 448 == 28 * 128 / 8
    r = pt.roofline(flops, size, 2., dt, peaks)
    assert r['achieved_tflops'] == pytest.approx(flops / 2e9)
    assert r['pct_peak_bw'] == pytest.approx(100 * size / 2e6 / 448)
    for clock, mhz in [('boost', 2572), ('locked', 2500)]:
        peak = 36 * (512 if dt == 'bf16' else 256) * mhz / 1e6
        limit = min(peak, .448 * flops / size)
        assert peaks[dt]['peak_tflops_'+clock] == peak
        assert r['attainable_tflops_'+clock] == pytest.approx(limit)
        assert r['pct_peak_tflops_'+clock] == pytest.approx(100 * flops / 2e9 / peak)
        assert r['roofline_pct_'+clock] == pytest.approx(100 * flops / 2e9 / limit)
    assert pt.roofline(flops, size, None, dt, peaks)['roofline_pct_locked'] is None


@pytest.mark.parametrize('inputs,case,n,winner,breaks', [
    ((1, 3, 5, 1), 'finite', 2000, 'B', True),
    ((5, 1, 1, 3), 'finite', 2000, 'A', True),
    ((0, 4, 1, 1), 'finite', 1000/3, 'B', True),
    ((1, 1, 2, 2), 'a_dominates', None, 'A', False),
    ((2, 2, 1, 1), 'b_dominates', None, 'B', True),
    ((2, 2, 2, 1), 'b_dominates', 0, 'B', True),
    ((1, 2, 3, 2), 'equal_speed', None, 'A', False),
    ((1, 2, 1, 2), 'tie', None, 'tie', True),
])
def test_break_even(inputs, case, n, winner, breaks):
    assert cross.crossover(*inputs) == dict(case=case, n_star=n, eventual_winner=winner, b_breaks_even=breaks)
    if n is not None:
        assert cross.total_time(*inputs[:2], n) == pytest.approx(cross.total_time(*inputs[2:], n))
    assert cross.total_time(4, 1.5, 1000) == 5.5


def dry(tmp_path, module, *args):
    out = tmp_path / 'report.json'
    subprocess.run([sys.executable, module.__file__, '--dry-run', '--out-json', str(out), *args],
                   cwd=LAB.parent, env=dict(os.environ, CUDA_VISIBLE_DEVICES='', PYTHONDONTWRITEBYTECODE='1'),
                   check=True, timeout=600, stdout=subprocess.DEVNULL)
    report = json.loads(out.read_text())
    assert report['ok'] and report['tinygrad_imported'] is False
    assert report['hygiene']['l2_flush_bytes'] == 96 * 1024**2
    assert report['hygiene']['warmup'] == 3 and report['hygiene']['repeats'] == 15
    return report


def test_pytorch_cli(tmp_path):
    saved = tmp_path / 'tinygrad.json'
    saved.write_text(json.dumps({'rows':[dict(workload='llama_decode', dtype='bf16', status='measured',
                                               step_ms_base=2, step_ms_patch=1, valid=True)]}))
    rep = dry(tmp_path, pt, '--models', 'llama_decode', '--dtypes', 'bf16', '--tinygrad-e2e-json', str(saved))
    assert not rep['schema_problems'] and pt.validate_report(rep) == []
    rec = rep['dry_run']['llama_decode:bf16']
    assert rec['compile_smoke']['allclose'] and rec['flops_counter'] == TOTALS['llama_decode'][0]
    assert {r['mode'] for r in rep['rows']} == set(pt.MODES)
    assert all(not r['valid'] for r in rep['rows'])
    assert [r['ms_per_step'] for r in rep['comparison'] if r['regime'].startswith('tinygrad')] == [2, 1]


@pytest.mark.skipif(not (LAB.parent / "tinygrad-target/.venv/bin/python").exists(), reason="tinygrad-target/.venv not present")
def test_whole_model_cli(tmp_path):
    saved = tmp_path / 'pytorch.json'
    rows = [dict(workload='llama_decode', dtype='bf16', status='measured', mode=m, cold_compile_s=2,
                 steady_ms_median=1., steady_ms_iqr=.1, valid=True, parity_allclose=True) for m in pt.MODES]
    rows.append(dict(rows[0], workload='mnist_convnet_train', valid=False, parity_allclose=False))
    saved.write_text(json.dumps({'rows':rows}))
    rep = dry(tmp_path, cross, '--pytorch-json', str(saved))
    assert rep['mode'] == 'dry_run' and rep['synthetic_tinygrad']
    assert rep['hygiene']['allow_test_size'] is False and rep['hygiene']['BEAM_ESTIMATE'] == 0
    for name, modes in [('llama_decode', cross.REGIMES+pt.MODES), ('mnist_convnet_train', cross.REGIMES)]:
        by_regime = {r['regime']:r for r in rep['rows'] if r['workload']==name}
        assert set(by_regime) == set(modes)
        assert {(p['a'],p['b']) for p in rep['crossovers'] if p['workload']==name} == set(itertools.combinations(modes, 2))
        for mode, r in by_regime.items():
            assert r['total_s'] == {str(n):r['cold_compile_s']+n*r['steady_ms_median']/1000 for n in cross.STEPS}
            if mode in cross.REGIMES:
                assert not r['valid'] and r['allclose'] is None
                assert r['cold_compile_s'] == r['t_extract_s'] + r['t_jepa_search_s'] + r['t_jit_compile_s']
        r = by_regime[cross.JEPA]
        assert r['jit_captured'] and r['scheduler_keys_verified'] and r['cache_hit_rate'] == 1
        assert len(r['selections']) == r['n_unique_kernels'] == r['n_jepa_hits_in_jit'] > 0
        assert any(e['winner'] for e in r['selections'])
        key = r['cache_key_example']
        assert len(bytes.fromhex(key.pop('ast'))) == 32
        assert key == dict(amt=4, allow_test_size=False, device='NULL', suffix='')
