"""CPU contracts for the frozen B1 runner; never start a tinygrad helper."""
import json
import os
from pathlib import Path
import sys

os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ.setdefault('OMP_NUM_THREADS', '2')
LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB))
import numpy as np
import pytest
from envs.tinygrad_rsi import b1_live_search as B
from eval.build_benchmarks import _summarize_search_bench_doc
from models import dataset as D
from models.baselines import LightGBMBaseline


@pytest.fixture(autouse=True)
def forbid_helper_and_fit(monkeypatch):
  def forbidden(*a, **kw): pytest.fail('must not start helper, read traces, or fit')
  monkeypatch.setattr(B.JS, 'SubprocessBackend', forbidden)
  monkeypatch.setattr(D, 'read_lance_rows', forbidden)
  monkeypatch.setattr(D, 'load_split_stores', forbidden)
  monkeypatch.setattr(LightGBMBaseline, 'fit', forbidden)


class Recorder:
  def __init__(self): self.calls = []
  def predict(self, X):
    self.calls.append(X.copy())
    return X[:, -9], (X[:, -9] != 5).astype(float)  # large log_arg=5 invalid, log_arg=4 wins


class Tree(B.MockBackend):
  def __init__(self): self.expanded, self.timed, self.validated = [], [], []
  def load(self, kh):
    self.info = info = super().load(kh)
    self.first = self.expand(kh, [], True)[0]
    self.last = self.expand(kh, self.first['replay'], True)[1]
    info.update(gpu_spec=[290, 5, 167, 95, 22, 47, 97, 12], heur_graph=self.last['graph'],
                heur_opts=[dict(c['action'], replay=c['replay'][-1]) for c in (self.first, self.last)])
    self.expanded.clear()
    return info
  def validate(self, kh, seqs, with_graphs):
    assert with_graphs and seqs == [self.first['replay']]; self.validated.extend(seqs)
    return [dict(ok=True, graph=self.first['graph'])]
  def expand(self, kh, prefix, with_graphs):
    children = super().expand(kh, prefix, with_graphs)
    self.expanded.append((prefix, children)); return children
  def time(self, kh, seqs):
    self.timed.append(seqs); return super().time(kh, seqs)


@pytest.mark.parametrize('cal', [False, True])
def test_features_beam_and_budget(cal, tmp_path):
  m, b = Recorder(), Tree()
  cache = tmp_path/'cache.json'
  cache.write_text(json.dumps({'k': {'us': 8., 'valid': True, 'wall_s': 2., 'heuristic_us': 10.}}))
  s = B.B1Searcher(m, b, cal, beam4_cache=cache)
  r = s.search_kernel('k')
  assert r['beam4_cached'] and r['beam4_wall_s'] == 2.
  assert r['num_compiled'] == len(r['timed']) == 4 and r['num_candidates_scored'] == 105
  assert [len(batch) for batch in b.timed] == ([1]*4 if cal else [4])
  assert b.timed[0][0][-1][-1]['t'][0] == 16
  assert len(m.calls) == 6 + int(cal) and bool(b.validated) == cal
  decode = B.JS._decode
  raw = b.info['gpu_spec']
  if cal:
    expected = D.extract_tabular_features(decode(b.last['graph']), b.last['action'], raw, decode(b.first['graph']))
    np.testing.assert_array_equal(m.calls[0][0], expected)
  # Check *every* transition, including non-root parents. Match Phase-2 tabular_matrix's call exactly.
  for depth, X in enumerate(m.calls[int(cal):]):
    expected = [D.extract_tabular_features(decode(c['graph']), c['action'], raw, decode(b.graph(prefix)))
                for prefix, kids in b.expanded if len(prefix) == depth for c in kids]
    np.testing.assert_array_equal(X, np.stack(expected))


@pytest.mark.skipif(not (B.ARTIFACT / "lgbm_meta.json").is_file(), reason="frozen B1 LightGBM artifact not present")
def test_frozen_artifact_load_has_no_split_data_dependency(tmp_path):
  m = B.load_artifact(B.ARTIFACT)
  assert m.clf is not None and m.reg is not None
  x = D.extract_tabular_features({}, None, [0.] * 8, {})
  y, p = m.predict(x[None, :]); assert np.isfinite(y[0]) and 0 <= p[0] <= 1
  with pytest.raises(FileNotFoundError): B.load_artifact(tmp_path)
  assert not list(tmp_path.iterdir())  # missing never causes a silent refit


SCHEMA = set('''kernel_hash model_family heuristic_us beam4_best_us beam4_valid beam4_reason beam4_wall_s method_best_us
method_wall_s speedup_vs_heuristic beam4_speedup_fraction wall_time_fraction num_compiled num_err_max valid selected_replay
fallback_heuristic num_candidates_scored beam4_cached num_tol_atol num_tol_rtol tc_used out_dtypes timed beam4_parallel
beam4_heuristic_us_ratio top1_div top1_reldiv top1_H top1_replay top1_div_s selective_mode tau_val lookahead_s escalated
escalation_reason pre_escalation_top1_div selective_k_used'''.split())

@pytest.mark.skipif(not (B.ARTIFACT / "lgbm_meta.json").is_file(), reason="frozen B1 LightGBM artifact not present")
@pytest.mark.parametrize('cal', [False, True])
def test_cli_dry_run_card_contract(tmp_path, cal):
  kh = json.loads((LAB/'data/splits.json').read_text())['splits']['test_ood'][0]
  kernels = tmp_path/'kernels.json'; kernels.write_text(json.dumps([kh]))
  cache = tmp_path/'cache.json'
  assert B.main(['--dry-run', '--kernels', str(kernels), '--out-dir', str(tmp_path), '--beam4-cache', str(cache)] +
                ([] if cal else ['--no-calibrate'])) == 0
  method = 'b1_lgbm_k4_' + ('cal' if cal else 'nocal'); p = tmp_path/f'mock_search_bench_{method}.json'
  d = json.loads(p.read_text()); r, = d['kernels']
  assert d['dry_run'] and d['horizon'] == 6 and d['top_k'] == d['beam_width'] == 4 and d['calibrated'] == cal
  assert not cache.exists() and not list(tmp_path.glob('search_bench_*.json'))
  assert r.keys() == SCHEMA and r['kernel_hash'] == kh and len(r['timed']) == 4
  summary = _summarize_search_bench_doc(d, p.name)
  assert summary['method'] == 'b1_lgbm_k4' and summary['role'] == 'B1'
  assert summary['n_valid'] == summary['n_b4_valid'] == 1 and summary['n_errors'] == 0


@pytest.mark.skipif(not (LAB / "runs/phase2/search/ood_bench_kernels.json").is_file(), reason="ood_bench_kernels.json not present")
def test_plan_ood_guard(tmp_path, capsys):
  assert B.main(['--plan-only', '--out-dir', str(tmp_path)]) == 0
  assert json.loads(capsys.readouterr().out)['kernels'] == 60 and not list(tmp_path.iterdir())
  sp = json.loads((LAB/'data/splits.json').read_text()); p = tmp_path/'bad.json'
  p.write_text(json.dumps(sp['splits']['train'][:1]))
  with pytest.raises(SystemExit): B.main(['--plan-only', '--kernels', str(p)])
