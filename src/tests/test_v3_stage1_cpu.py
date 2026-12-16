"""Stage 1 CPU only. Real venv boundary for SSL, no live oracle or guard."""
import hashlib, json, os, subprocess, sys
from collections import Counter
from contextlib import nullcontext
from pathlib import Path

import pytest

LAB = Path(__file__).resolve().parents[1]
HERE = LAB / 'envs/tinygrad_rsi'
sys.path.insert(0, str(HERE))
import harvest_v3_ssl_cpu as ssl
import harvest_beam16_oracle as oracle

ENV = dict(os.environ, CUDA_VISIBLE_DEVICES='', DEV='NULL', PYTHONDONTWRITEBYTECODE='1')
SPLITS = LAB / 'data/splits.json'


def run(script, *args):
  return subprocess.run([sys.executable, HERE / script, *args], cwd=LAB.parent, env=ENV,
                        text=True, capture_output=True, timeout=300, check=True)


@pytest.mark.skipif(
  not (LAB / "data/phase1_corpus/index.json").is_file() or not (LAB.parent / "tinygrad-target/.venv/bin/python").exists(),
  reason="phase1_corpus / tinygrad-target/.venv not present",
)
def test_ssl_end_to_end(tmp_path):
  import lance
  from lance_schema import OPT_ACTION_TYPE
  out, vocab, summary = tmp_path / 'ssl.lance', tmp_path / 'v3_action_vocab.json', tmp_path / 'summary.json'
  def harvest(dest, workers, *extra):
    run('harvest_v3_ssl_cpu.py', '--limit-kernels', '4', '--out', dest, '--workers', str(workers),
        '--summary-out', summary, '--vocab-out', vocab, *extra)
    return json.loads(summary.read_text())
  stats = harvest(out, 2)
  assert stats['kernels_selected'] == 4
  worker = stats['worker_summary']
  assert worker['dev'] == 'NULL' and worker['cuda_visible_devices'] == ''
  assert worker['cuda_device_opened'] is False and not any('CUDA' in d for d in worker['opened_devices'])
  original = vocab.read_bytes()
  doc = json.loads(original)
  proof = doc['leakage_guard']
  assert proof['n_val_test_overlap'] == proof['n_excluded'] == 0
  assert proof['splits_sha256'] == hashlib.sha256(SPLITS.read_bytes()).hexdigest()
  assert set(proof['excluded_families']) == set(ssl.EXCLUDED_FAMILIES)
  entries = doc['actions']
  assert [e['id'] for e in entries] == list(range(len(entries)))
  def key(replay): return json.dumps(replay, sort_keys=True)
  order = [(e['op_enum'], e['axis_idx'], key(e['replay'])) for e in entries]
  assert order == sorted(set(order))
  counts = {key(e['replay']):e['count'] for e in entries}
  assert len(counts) == len(entries)
  sp = json.loads(SPLITS.read_text())['splits']
  heldout = set(sp['val'] + sp['test_ood'])
  ds = lance.dataset(str(out))
  assert ds.schema.field('opt_action').type == OPT_ACTION_TYPE
  rows = ds.to_table().to_pylist()
  assert len(rows) == stats['dataset_rows'] == len({r['transition_id'] for r in rows})
  assert len({r['kernel_hash'] for r in rows}) == 4
  assert 4 <= max(r['step'] for r in rows) <= 7
  parents, labels, observed = {}, {}, Counter()
  edges = {}
  for r in rows:
    h, fam = r['kernel_hash'], r['model_family']
    assert h not in heldout and fam not in ssl.EXCLUDED_FAMILIES
    assert h in sp['train'] or fam in ssl.PRETRAIN_FAMILIES
    assert r['valid'] is False and r['log_speedup'] is None and not r['labeled']
    assert all(r[f] is None for f in ('exec_us_median', 'exec_us_iqr', 'heuristic_us'))
    assert all(r[f] == 0 for f in ('compile_ms', 'gpu_clock_mhz', 'gpu_temp_c'))
    opts = json.loads(r['applied_opts_json'])
    prefix = json.loads(r['parent_replay_json'])
    assert len(prefix) == r['step'] and prefix == [x['replay'] for x in opts[:-1]]
    replay = opts[-1]['replay']
    legal = json.loads(r['legal_replays_json'])
    assert legal and replay in legal and all(key(a) in counts for a in legal)
    assert opts[-1]['op_name'] == replay[0] == r['opt_action']['op_name']
    p = h, key(prefix)
    edges[h, key(prefix+[replay])] = r['uop_graph_t1']
    assert parents.setdefault(p, (legal, r['uop_graph_t'])) == (legal, r['uop_graph_t'])
    if r['legal_opt_actions_json'] is not None:
      assert p not in labels
      labels[p] = json.loads(r['legal_opt_actions_json'])
      assert [a['op_name'] for a in labels[p]] == [a[0] for a in legal]
      observed.update(key(a) for a in legal)
  assert counts == observed and labels.keys() == parents.keys()
  for p, (_, graph) in parents.items():
    if p[1] != '[]': assert graph == edges[p]
  vocab.unlink()
  assert harvest(out, 2, '--resume')['kernels_resumed_skip'] == 4
  assert vocab.read_bytes() == original and lance.dataset(str(out)).count_rows() == len(rows)
  harvest(tmp_path / 'repeat.lance', 1)
  assert vocab.read_bytes() == original


def test_leakage_both_processes(tmp_path):
  sp = tmp_path / 'splits.json'
  sp.write_text(json.dumps(dict(splits=dict(train=['ok','overlap','excluded'], val=['overlap'], test_ood=['ood']))))
  dirs = [tmp_path / c for c in ssl.CORPORA]
  for path, pairs in zip(dirs, [[('ok','resnet'), ('overlap','gpt2'), ('excluded','llama'), ('wrong','unet')],
                                [('ood','convnext'), ('pre','unet'), ('unknown','resnet'), ('virgin','vit')]]):
    path.mkdir()
    (path / 'index.json').write_text(json.dumps({'kernels':[dict(kernel_hash=h, model_family=f) for h,f in pairs]}))
  allowed, _ = ssl.select_kernels(dirs, sp)
  assert set(allowed) == {'ok','pre'}
  for banned in ('overlap','excluded','wrong','ood','unknown','virgin'):
    p = subprocess.run([sys.executable, HERE / 'harvest_v3_ssl_cpu.py', '--role', 'worker', '--splits', sp,
                        '--corpus', dirs[0], '--corpus', dirs[1]], env=ENV, capture_output=True, text=True,
                       input=json.dumps([banned]), timeout=10)
    assert p.returncode and 'unapproved worker kernel' in p.stderr
  if all((LAB / 'data' / c / 'index.json').is_file() for c in ssl.CORPORA):
    allowed, _ = ssl.select_kernels([LAB / 'data' / c for c in ssl.CORPORA], SPLITS)
    assert len(allowed) == 2372


def fixture_args(tmp_path):
  args = []
  for name, data in [('kernels', {'kernels':[{'kernel_hash':'a'}, 'b']}), ('beam4-cache', {'a':result(), 'b':result()}),
                     ('splits', {'splits':dict(train=['train'], val=['v'], test_ood=['a','b'])})]:
    path = tmp_path / f'{name}.json'
    path.write_text(json.dumps(data))
    args.extend(['--'+name, str(path)])
  return [*args, '--out', str(tmp_path / 'out.json')]


def result(**kw):
  return dict(dict(us=10, iqr=1, heuristic_us=20, heuristic_iqr=2, valid=True, reason='', wall_s=3, parallel=20,
                   num_err=0., heuristic_num_err=0., max_temp_c=70, clock_drift_gfx_pct=0., clock_drift_mem_pct=0., replay=[]), **kw)


def test_oracle_plan(tmp_path):
  args = fixture_args(tmp_path)
  plan = json.loads(run('harvest_beam16_oracle.py', '--dry-run', *args).stdout)
  assert plan['dry_run'] and plan['test_ood'] == plan['pending'] == plan['cached_beam4'] == 2
  assert plan['beam'] == 16 and plan['beam_parallel'] == 20 and not plan['allow_test_size']
  assert plan['scrub_bytes'] == 96 * 1024**2
  assert plan['env'] == dict(DEV='CUDA', BEAM_PADTO='1', IGNORE_BEAM_CACHE='1', BEAM_UOPS_MAX='6000',
                             BEAM_LOCAL_MAX='1024', BEAM_UPCAST_MAX='256', CACHELEVEL='0')
  assert not (tmp_path / 'out.json').exists()
  for bad in (['v'], ['train'], ['unknown'], ['a','a'], []):
    Path(args[1]).write_text(json.dumps(bad))
    with pytest.raises(ValueError, match='test_ood'): oracle.main(['--dry-run', *args])


def test_oracle_atomic(tmp_path):
  path = tmp_path / 'oracle.json'
  oracle.atomic_save(path, {'a':result()})
  saved = path.read_bytes()
  with pytest.raises(ValueError): oracle.atomic_save(path, {'b':result(us=float('nan'))})
  assert path.read_bytes() == saved and list(tmp_path.iterdir()) == [path]


def test_oracle_retries_and_resume(tmp_path, monkeypatch):
  args = fixture_args(tmp_path)
  path = Path(args[-1])
  class Fake:
    calls = []
    def _call(self, cmd, kh, amt):
      assert cmd == 'beam4' and amt == 16
      self.calls.append(kh)
      if kh == 'a': return result(clock_drift_gfx_pct=3.0)
      assert json.loads(path.read_text())['a']['valid']
      if self.calls.count('b') <= 3: return result(clock_drift_mem_pct=3.001)
      return result()
  fake = Fake()
  monkeypatch.setattr(oracle, 'backend_for', lambda _:nullcontext(fake))
  assert oracle.main(args) == 1
  first = json.loads(path.read_text())
  assert fake.calls == ['a','b','b','b'] and not first['b']['valid'] and first['b']['attempts'] == 3
  assert oracle.main([*args, '--resume']) == 0
  assert fake.calls == ['a','b','b','b','b'] and json.loads(path.read_text())['b']['valid']
  monkeypatch.setattr(oracle, 'backend_for', lambda _:pytest.fail('resume touched GPU'))
  assert oracle.main([*args, '--resume']) == 0


def test_oracle_summary():
  live = {'a':result(us=5), 'b':result(), 'c':result(us=20), 'invalid':result(valid=False)}
  cache = {h:result(wall_s=1) for h in live}
  summary = oracle.summarize(live, cache)
  assert summary == pytest.approx(dict(n_valid=3, n_paired=3, geomean_vs_heuristic=2, geomean_vs_beam4=1,
                                       wall_ratio=3, wins=1, ties=1, losses=1))
  assert oracle.summarize(live, {})['wall_ratio'] is None


def test_oracle_each_repeat_scrubbed_and_synced():
  events = []
  class Timer:
    def sync(self): events.append('sync')
    def scrub(self): events.append('96MiB')
  def calls(clear_l2):
    assert not clear_l2
    for elapsed in (3, 4):
      events.append('run')
      yield elapsed
    raise RuntimeError('timing failed')
  times = oracle.scrubbed_calls(Timer(), calls, clear_l2=True)
  assert [next(times), next(times)] == [3, 4]
  assert events == ['sync', '96MiB', 'sync', 'run', 'sync'] * 2
  with pytest.raises(RuntimeError, match='timing failed'): next(times)
  assert events[-1] == 'sync'


@pytest.mark.parametrize('fields', [dict(clock_drift_gfx_pct=3.01), dict(max_temp_c=81), dict(clock_drift_mem_pct=None),
                                    dict(heuristic_num_err=float('inf')), dict(iqr=None), dict(valid=False)])
def test_oracle_resume_rejects_bad_telemetry(fields):
  assert not oracle.checked(result(**fields))
