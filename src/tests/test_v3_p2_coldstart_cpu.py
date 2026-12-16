"""CPU and DEV=NULL only; no measured claims or external checkpoints required."""
import base64
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from types import SimpleNamespace
import zlib

import pytest

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB))
from envs.tinygrad_rsi import zero_ast_daemon as daemon
from eval import whole_model_v3_fast as fast


@pytest.fixture(autouse=True)
def cpu(monkeypatch):
  monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '')


def result(us, replay, **kwargs):
  row = dict(us=us, iqr=.1, valid=True, tol_atol=1e-4, tol_rtol=1e-3, out_dtypes=['f32'],
             replay=replay, drift_rejected=False, clock_drift_gfx_pct=0., clock_drift_mem_pct=0., max_temp_c=80.)
  return dict(row, **kwargs)


def test_runner_real_cpu_forward_reuse_and_shutdown(tmp_path, monkeypatch):
  from envs.tinygrad_rsi import zero_ast_search as z
  load = z.load_checkpoint
  calls = []
  def small(*args):
    model, scaler, vocab = load(None, *args[1:])
    model.register_forward_hook(lambda *_: calls.append('forward'))
    return model, scaler, vocab
  monkeypatch.setattr(z, 'load_checkpoint', small)
  graph = dict(nodes=[dict(op='CONST', op_id=1), dict(op='RANGE', op_id=2, axis_type=2, is_reduce=False)],
               edges=dict(src=[0], dst=[1], slot=[0]), graph_features=dict(full_shape=[8], axis_types=[2], reduce_mask=[False]))
  blob = base64.b64encode(zlib.compress(json.dumps(graph).encode())).decode()
  class Fake:
    def __init__(self, folder, repeats, warmup): assert (repeats, warmup) == (3, 1)
    def _call(self, cmd, **kw):
      calls.append(cmd)
      if cmd == 'roots': return dict(roots={'k':dict(graph=blob, legal=[runner.vocab.decode(0)])}, spec=[0.]*8)
      assert kw['workers'] == 8 and kw['top_k'] in (1, 2)
      proposal = kw['proposals']['k'][0]
      return dict(kernels=[daemon.choose('k', [], [result(2., []), result(1., proposal)])])
    def close(self): calls.append('close')
  entry = dict(kernel_hash='k', key=dict(ast='k', allow_test_size=False), heuristic=[])
  (tmp_path/'index.json').write_text(json.dumps(dict(kernels=[entry])))
  with daemon.WarmAxisSearchRunner(Path(__file__), backend=Fake) as runner:
    assert runner.daemon_init_s > 0 and calls == ['forward']
    model = runner.model
    for k in (1, 2):
      data = runner.search(tmp_path, top_k=k)
      assert data['t_jepa_search_s'] >= data['t_search_infer_s'] > 0
      assert runner.model is model and json.loads((tmp_path/'winners.json').read_text())[0]['winner']
    with pytest.raises(ValueError): runner.search(tmp_path, repeats=2)
  assert calls == ['forward'] + ['roots', 'batch', 'close']*2
  assert runner.model is None and not z.torch.cuda.is_initialized()
  with pytest.raises(RuntimeError, match='closed'): runner.search(tmp_path)


def test_model_wide_submission_no_serial_compile():
  tasks = []
  class Pool:
    def apply_async(self, fn, args):
      tasks.append((fn, *args[0]))
      return object()  # no get() permitted until the entire batch has been submitted
  W = SimpleNamespace(_pool_compile=object())
  plans = {'a':(b'A', [['heur'], ['top1'], ['top2']]), 'b':(b'B', [['heur'], ['top1']])}
  jobs = daemon.submit(SimpleNamespace(pool=Pool()), W, plans)
  assert [len(v) for v in jobs.values()] == [4, 3]
  assert [t[1] for t in tasks] == [-1,0,1,2,-1,0,1]
  for fn, i, kh, sink, seq in tasks:
    assert sink == plans[kh][0] and seq == ([[]]+plans[kh][1])[i+1]
    assert fn is (daemon._reference if i <= 0 else W._pool_compile)


@pytest.mark.parametrize('candidate, fallback', [
  (result(2, ['slow']), True), (result(1, ['tie']), True), (result(.5, ['ok'], clock_drift_mem_pct=3), False),
  (result(.5, ['bad'], drift_rejected=True), True), (result(.5, ['bad'], clock_drift_gfx_pct=3.01), True),
  (result(.5, ['bad'], valid=False), True), (result(.5, ['bad'], iqr=float('nan')), True)])
def test_choose(candidate, fallback):
  selection = daemon.choose('k', ['h'], [result(1, ['h']), candidate])
  assert selection['fallback_heuristic'] is fallback
  assert selection['selected_replay'] == (['h'] if fallback else candidate['replay'])
  if candidate['drift_rejected'] or candidate['clock_drift_gfx_pct'] > 3:
    assert not candidate['valid'] and candidate['reason'] == 'clock_drift'


def test_reject_unsafe_or_duplicate(tmp_path):
  for opts in [dict(max_temp_c=81), dict(clock_drift_mem_pct=3.001), dict(valid=False)]:
    with pytest.raises(RuntimeError): daemon.choose('k', [], [result(1, [], **opts), result(.1, ['winner'])])
  entry = dict(kernel_hash='k', key=dict(ast='k', allow_test_size=False))
  (tmp_path/'index.json').write_text(json.dumps(dict(kernels=[entry, entry])))
  with pytest.raises(ValueError): daemon.entries(tmp_path)


@pytest.mark.parametrize('mode,cold', [(fast.CPU, 25.), (fast.WARM, 19.), ('cold_cuda_fast', 25.)])
def test_account_and_crossovers(mode, cold):
  ref = dict(workload='llama_decode', dtype='bf16', valid=True, steady_ms_median=2., cold_compile_s=30.)
  row = fast.account(dict(ref, steady_ms_median=3., t_extract_s=5., t_jit_compile_s=4., t_jepa_search_s=10.), mode, 6.)
  assert row['cold_compile_s'] == cold and row['warm_daemon_cold_s'] == 19 and row['end_to_end_cold_s'] == 25
  assert row['below_25s'] == row['below_20s'] == (mode == fast.WARM)
  refs = [dict(ref, regime=fast.phase1.V3)]
  items = fast.compare(row, [dict(ref, regime=fast.base.JEPA)], refs)
  assert {item['source'] for item in items} == {'v22', 'v3_phase1'}
  assert all(item['a'] == mode and item['n_star'] == (30-cold)*1000 for item in items)
  assert not fast.compare(row, [], [dict(refs[0], dtype='fp32'), dict(refs[0], valid=False)])
  assert not fast.compare(dict(row, valid=False), [], refs)


@pytest.mark.skipif(not (LAB.parent / "tinygrad-target/.venv/bin/python").exists(), reason="tinygrad-target/.venv not present")
def test_cli_dry_run(tmp_path):
  out = tmp_path/'report.json'
  p = subprocess.run([sys.executable, '-B', fast.__file__, '--dry-run', '--models', 'llama_decode', '--mode', fast.WARM,
                      '--out-json', out], capture_output=True, text=True, check=True, timeout=180)
  report = json.loads(p.stdout)
  assert report == json.loads(out.read_text()) and report['ok'] and not report['crossovers']
  assert report['flush_bytes'] == 96*1024**2 and not report['allow_test_size']
  assert [report[k] for k in ('top_k','compile_workers','search_repeats','search_warmup','warmup','repeats')] == [2,8,3,1,3,15]
  row, = report['rows']
  assert row['status'] == 'synthetic' and not row['valid'] and row['parity'] == dict(finite=None, allclose=None)
  assert row['cache_hit_rate'] == 1 and row['jit_captured'] and row['scheduler_keys_verified']
  assert row['cache_key_example']['device'] == 'NULL' and not row['cache_key_example']['allow_test_size']
  assert set('daemon_init_s t_extract_s t_search_load_s t_search_infer_s t_search_compile_time_s t_jepa_search_s '
             't_jit_compile_s cold_compile_s warm_daemon_cold_s end_to_end_cold_s steady_ms_median steady_ms_iqr '
             'below_20s below_25s'.split()) <= row.keys()


@pytest.mark.parametrize('args', [['--search-repeats','2'], ['--search-warmup','0'], ['--compile-workers','0'],
                                  ['--top-k','3'], ['--mode',fast.CPU,'--search-device','cuda'], ['--out-json','splits.json']])
def test_cli_rejects_invalid(args):
  with pytest.raises(SystemExit) as e: fast.main(['--dry-run', *args])
  assert e.value.code == 2


def test_scrub_hygiene():
  for path in (daemon.__file__, fast.__file__, __file__):
    text = Path(path).read_text()
    assert not re.search(r'/(?:home|Users)/[\w.-]+/|hf:' + r'//buckets/[\w.-]+/', text)


@pytest.mark.skipif(not (LAB.parent / "tinygrad-target/.venv/bin/python").exists(), reason="tinygrad-target/.venv not present")
def test_real_spawn_pool_dev_null(tmp_path):
  """Run the CPU scheduler and a multi-sink pool inside the actual ML-free venv."""
  base = fast.base
  job = dict(workload='llama_decode', dtype='bf16', regime=base.JEPA, dry=True, warmup=3, repeats=15)
  base.launch(job, tmp_path, 'extract')
  env = dict(os.environ, DEV='NULL', CACHELEVEL='0', PYTHONDONTWRITEBYTECODE='1', XDG_CACHE_HOME=str(tmp_path),
             PYTHONPATH=os.pathsep.join(map(str, [base.real.TG_REPO, LAB, LAB/'envs/tinygrad_rsi'])))
  script = '''
import sys, pickle
from pathlib import Path
import zero_ast_daemon as d, tg_worker as W
from tinygrad import Device
assert Device.DEFAULT == 'NULL'
h = d._BatchHelper.__new__(d._BatchHelper)  # no GPU guard or timer in DEV=NULL
h.ren, h.corpus, h.W, h.spec = Device['NULL'].renderer, Path(sys.argv[1]), W, [0.]*8
h.index = {e['kernel_hash']:e for e in d.entries(h.corpus)}
roots = h.roots()['roots']
plans = {k:(state[1], h.schedules(k, [[a] for a in roots[k]['legal']], 2)) for k,state in list(h.states.items())[:3]}
pool = W.CompilePool(h.ren, 2)
try:
  jobs = d.submit(pool, W, plans)
  assert len(jobs) == 3 and any(len(group) > 2 for group in jobs.values())
  for group in jobs.values():
    for i, job in enumerate(group, -1):
      idx, blob, _, _, reason, _ = job.get(30)
      assert idx == i and not reason and pickle.loads(blob).arg is not None
finally: pool.close()
assert 'torch' not in sys.modules
'''
  subprocess.run([base.real.TG_PY, '-B', '-c', script, tmp_path], env=env, check=True, timeout=120)
