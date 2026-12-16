"""CPU-only contract tests; no driver, guard lock, or in-repo output required."""
import ast
import itertools
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest
import torch

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB / 'eval'))
import triton_autotune_pilot as pilot


@pytest.fixture(scope='module', autouse=True)
def one_thread():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


@pytest.mark.parametrize('name,dt', list(itertools.product(pilot.SPECS, pilot.DTYPES)))
def test_tiny_forward(name, dt):
    mod, args, expected, _ = pilot.workload(name, dt, tiny=True)
    y = mod(*args)
    assert y.shape == expected and y.dtype == pilot.DTYPES[dt]
    assert y.device.type == 'cpu' and torch.isfinite(y).all()
    if name == 'irregular_strided_softmax':
        assert args[0].stride(-1) != 1 and y.triu(1).count_nonzero() == 0
        torch.testing.assert_close(y.float().sum(-1), torch.ones_like(y[..., 0]).float(), atol=.005, rtol=0)
    elif name == 'moe_router_topk_gemm':
        x, router, experts = args
        scores, ids = (x.float() @ router).topk(2, -1)
        selected = torch.stack([torch.stack([v @ experts[i] for i in which]) for v, which in zip(x, ids)])
        ref = (selected.float() * scores.softmax(-1).unsqueeze(-1)).sum(1)
        torch.testing.assert_close(y, ref.to(y.dtype), atol=.01 if dt == 'bf16' else 1e-5, rtol=.01)
    elif name == 'gqa_causal_attn':
        q, k, v = (a.float() for a in args)
        logits = q @ k.repeat_interleave(2, 1).transpose(-1, -2) / q.size(-1)**.5
        logits.masked_fill_(torch.ones_like(logits, dtype=torch.bool).triu(1), -torch.inf)
        ref = logits.softmax(-1) @ v.repeat_interleave(2, 1)
        torch.testing.assert_close(y.float(), ref, atol=.015 if dt == 'bf16' else 1e-5, rtol=.01)
    elif name == 'int8_weight_only_dequant_gemv':
        assert args[1].dtype == torch.int8


def test_config_plan_and_stats():
    assert 24 <= len(pilot.CONFIGS) <= 36
    assert len({tuple(sorted(c.items())) for c in pilot.CONFIGS}) == len(pilot.CONFIGS)
    st = pilot.roof._stats([9, 2, 1, 3, 4])
    assert st['median'] == 3 and st['iqr'] == 2
    assert pilot.breakeven(1, 2, 5, 2) == pytest.approx(1000/3)
    assert pilot.breakeven(2, 1, 5, 3) == -500
    assert pilot.breakeven(1, 2, 1, 1) is None
    assert pilot.breakeven(1, 2, 1, 2) is None
    rows = [dict(kernel='a', dtype=dt, status='ok', mode=mode, cold_s=cold, steady_ms={'median': ms})
            for dt, default in [('bf16', 5), ('fp32', 8)]
            for mode, cold, ms in zip(pilot.MODES, [0.1, 1., 2.], [10., default, 2.])]
    summary = pilot.summarize(rows)
    assert summary['total_autotune_wall_s'] == 4
    assert summary['geomean_speedup'] == pytest.approx(10**.5)
    assert summary['comparisons'][0]['first_step'] == 334
    rows[2]['status'] = 'mismatch'
    assert pilot.summarize(rows)['geomean_speedup'] == 4


def test_parity_rejects_bad_outputs():
    x = torch.ones(4, 4)
    assert not pilot.parity(x * 2, x, 'fp32')['allclose']
    with pytest.raises(ValueError):
        pilot.parity(x.bfloat16(), x, 'fp32')
    with pytest.raises(ValueError):
        pilot.parity(x * torch.nan, x, 'fp32')


def test_no_tinygrad_imports():
    for node in ast.walk(ast.parse(Path(pilot.__file__).read_text())):
        if isinstance(node, ast.Import):
            assert all(a.name.split('.')[0] != 'tinygrad' for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            assert (node.module or '').split('.')[0] != 'tinygrad'


def test_dry_run(tmp_path):
    out = tmp_path / 'pilot.json'
    result = subprocess.run([sys.executable, '-B', pilot.__file__, '--dry-run', '--out', str(out)],
                            env=dict(os.environ, CUDA_VISIBLE_DEVICES=''), text=True, capture_output=True, check=True)
    assert json.loads(result.stdout)['ok']
    report = json.loads(out.read_text())
    assert report['dry_run'] and not report['tinygrad_imported'] and not report['guards']
    assert len(report['rows']) == 48 and len(report['cpu_checks']) == 16
    assert all(r['status'] == 'dry_run' and r['cold_s'] is None for r in report['rows'])
    traces = json.loads((tmp_path / 'triton_config_traces.json').read_text())['traces']
    assert len(traces) == 2*len(pilot.CONFIGS) and all(t['exec_us'] is None for t in traces)


def test_filtered_cli_no_cuda(monkeypatch, tmp_path):
    def forbidden(*args, **kwargs):
        pytest.fail('GPU access during dry run')
    monkeypatch.setattr(torch.cuda, '_lazy_init', forbidden)
    monkeypatch.setattr(pilot, 'isolated', forbidden)
    out = tmp_path / 'pilot.json'
    assert pilot.main(['--dry-run', '--kernels', 'fused_rmsnorm_silu,gqa_causal_attn', '--skip-direct', '--out', str(out)]) == 0
    assert len(json.loads(out.read_text())['rows']) == 12
    assert not (tmp_path / 'triton_config_traces.json').exists()
    for flags in (['--kernels', 'unknown'], ['--repeats', '1'], ['--kernels', 'gqa_causal_attn,gqa_causal_attn']):
        with pytest.raises(SystemExit) as exc:
            pilot.main(['--dry-run', *flags])
        assert exc.value.code == 2
