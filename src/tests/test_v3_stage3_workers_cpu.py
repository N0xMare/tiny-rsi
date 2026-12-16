"""No network, CUDA, persistent cache or artifact writes."""
import base64
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tarfile

import pytest

LAB = Path(__file__).resolve().parents[1]
WORKER = LAB/'scripts/colab_v3_zero_ast_transfer_worker.py'
BENCH = LAB/'eval/whole_model_v3_bench.py'


def load(path):
  spec = importlib.util.spec_from_file_location(path.stem, path)
  mod = importlib.util.module_from_spec(spec)
  old = sys.path[:]
  try:
    sys.path.insert(0, str(path.parent))
    spec.loader.exec_module(mod)
  finally: sys.path[:] = old
  return mod


def cli(script, *args, env=None):
  child = dict(os.environ, CUDA_VISIBLE_DEVICES='', PYTHONDONTWRITEBYTECODE='1')
  child.pop('TINY_RSI_HF_BUCKET', None)
  child.pop('HF_TOKEN', None)
  child.update(env or {})
  p = subprocess.run([sys.executable, '-B', script, *args], text=True, capture_output=True, env=child, timeout=180)
  assert p.returncode == 0, p.stderr + p.stdout
  for secret in (child.get('HF_TOKEN'), args[args.index('--hf-token')+1] if '--hf-token' in args else None):
    if secret:
      for form in (secret, base64.b64encode(secret.encode()).decode()): assert form not in p.stdout+p.stderr
  return json.loads(p.stdout)


@pytest.mark.parametrize('tag', ['l4', 'a100'])
def test_plan(tmp_path, tag):
  plan = cli(WORKER, '--plan-only', '--gpu-tag', tag, '--run-tag', 'run1', '--hf-token', 'hf_fake_cli_secret',
             '--root', tmp_path/'unused', env={'HF_TOKEN':'hf_fake_env_secret'})
  assert not (tmp_path/'unused').exists()
  assert plan['bucket_dest'] == f'hf://buckets/your-org/tiny-rsi-traces/v3/run1/{tag}'
  assert plan['beam4_cache'] == f'phase3/{tag}/beam4_cache_{tag}.json'
  assert plan['val_lance'] == 'traces.lance' and plan['kernels'] == 60
  assert [r['name'] for r in plan['runs']] == ['axis_zero_ast_k2', 'axis_zero_ast_sel_k2_k6', 'axis_pure_zero_ast_k2']
  seed, sel, pure = [r['cmd'] for r in plan['runs']]
  for cmd in (seed, sel, pure):
    assert cmd[:2] == ['.venv/bin/python', 'envs/tinygrad_rsi/zero_ast_search.py']
    for flag, value in [('device','cuda'), ('beam-width','24'), ('horizon','4'), ('branch-factor','24'),
                        ('alpha-legal','0.25'), ('min-legal-prob','0.15'), ('replay-buffer','64'),
                        ('compile-workers','8'), ('top-k','2'), ('vocab','configs/v3_action_vocab.json')]:
      assert cmd[cmd.index('--'+flag)+1] == value
  assert '--seed-root-legal' in seed and '--selective-mode' not in seed
  assert sel[sel.index('--selective-mode')+1:][:5] == ['expand_k','--selective-expand-k','6','--selective-q-val','0.90']
  assert '--val-lance' in sel and '--tau-val' not in sel
  assert '--pure-zero-ast' in pure and '--seed-root-legal' not in pure


def test_override_and_redaction():
  token = 'hf_not_a_real_token'
  plan = cli(WORKER, '--plan-only', '--checkpoint-path', 'v3/other/axis_jepa.pt', '--tau-val', '0.125',
             '--run-tag', token, env={'TINY_RSI_HF_BUCKET':'hf://buckets/your-org/data/', 'HF_TOKEN':token})
  assert plan['bucket_dest'].startswith('hf://buckets/your-org/data/v3/')
  assert plan['checkpoint_path'] == 'v3/other/axis_jepa.pt'
  sel = plan['runs'][1]['cmd']
  assert plan['val_lance'] is None and '--val-lance' not in sel and sel[sel.index('--tau-val')+1] == '0.125'


def test_portable_sources():
  for script in (WORKER, BENCH):
    text = script.read_text()
    assert str(LAB) not in text and ('/'+'home/') not in text and ('/'+'Users/') not in text
    assert set(re.findall(r'hf://buckets/([^/]+)/', text)) <= {'your-org'}


@pytest.mark.skipif(not (LAB / "runs/phase3/corpus_360/index.json").is_file(), reason="runs/phase3/corpus_360 not present")
def test_code_bundle(tmp_path):
  path = tmp_path/'worker.tar.gz'
  info = cli(WORKER, '--make-code-bundle', path, env={'HF_TOKEN':'hf_sentinel_token'})
  assert info['sha256'] == hashlib.sha256(path.read_bytes()).hexdigest() == Path(str(path)+'.sha256').read_text().split()[0]
  with tarfile.open(path) as tf:
    assert all(m.isfile() and m.name.startswith('src/') and '..' not in Path(m.name).parts for m in tf)
    for rel in ('envs/tinygrad_rsi/zero_ast_search.py', 'models/axis_jepa.py', 'models/train_v3.py', 'configs/v3_action_vocab.json',
                'scripts/colab_v2_selective_worker.py', 'scripts/colab_v2_multistep_worker.py', 'scripts/gpu_guard.py',
                'runs/phase3/ood_transfer_60.json', 'runs/phase3/corpus_360/index.json', 'data/splits.json'):
      assert tf.extractfile('src/'+rel).read() == (LAB/rel).read_bytes()
    assert not any('virgin' in name or '.venv' in name or name.endswith('.pt') for name in tf.getnames())
    assert all(b'hf_sentinel_token' not in tf.extractfile(m).read() for m in tf)


def test_transfer_metrics():
  worker = load(WORKER)
  row = dict(kernel_hash='one', valid=True, heuristic_us=8, method_best_us=4, speedup_vs_heuristic=2,
             method_wall_s=1, beam4_valid=True, beam4_cached=True, beam4_best_us=3, beam4_wall_s=10,
             replay_legal_rate=.5, latent_beam_gpu_s=.2, timed=[dict(us=4), dict(us=9), dict(us=12, reason='numerical_mismatch')])
  doc = dict(kernels=[row, dict(row, kernel_hash='two', speedup_vs_heuristic=1, latent_beam_gpu_s=.4)])
  s = worker.summarize(doc, ['one', 'two'])
  assert s['geomean_speedup_vs_heuristic'] == pytest.approx(2**.5)
  assert s['pct_of_beam4'] == 75 and s['wall_pct_of_beam4'] == 10 and s['wall_s'] == 2
  assert s['replay_legal_rate'] == s['bad_cand_rate'] == .5 and s['mean_latent_beam_gpu_s'] == pytest.approx(.3)
  with pytest.raises(ValueError): worker.summarize(doc, ['one'])


@pytest.mark.skipif(not (LAB.parent / "tinygrad-target/.venv/bin/python").exists(), reason="tinygrad-target/.venv not present")
def test_dry_run(tmp_path):
  out = tmp_path/'report.json'
  report = cli(BENCH, '--dry-run', '--out-json', out)
  assert report == json.loads(out.read_text())
  assert report['dry_run'] and report['ok'] and not report['crossovers']
  assert (report['flush_bytes'], report['warmup'], report['repeats']) == (96*1024**2, 3, 15)
  assert [r['workload'] for r in report['rows']] == ['llama_decode', 'resnet18_train']
  for r in report['rows']:
    assert r['dtype'] == 'bf16' and r['status'] == 'synthetic' and not r['valid']
    assert r['scheduler_keys_verified'] and r['cache_hit_rate'] == 1 and r['jit_captured']
    assert r['cold_speedup_vs_v22_jepa'] is None


def test_crossover():
  b = load(BENCH)
  assert b.total_time(10, 2, 500) == 11
  assert b.crossover(10, 2, 5, 3)['n_star'] == 5000
  assert b.crossover(10, 2, 5, 1)['n_star'] is None
  assert b.crossover(10, 2, 10, 2)['case'] == 'tie'
  row = dict(workload='llama_decode', dtype='bf16', valid=True, cold_compile_s=10, steady_ms_median=2)
  refs = [dict(row, regime=b.base.JEPA, cold_compile_s=105), dict(row, regime=b.base.STOCK, cold_compile_s=5, steady_ms_median=3),
          dict(row, regime=b.base.BEAM4, valid=False), dict(row, regime=b.base.PATCHED, workload='resnet18_train')]
  pairs = b.compare(row, refs)
  assert len(pairs) == 2 and pairs[1]['n_star'] == 5000
  assert row['cold_speedup_vs_v22_jepa'] == 10.5 and b.base.PATCHED in row['missing_v22']
  assert not b.compare(dict(row, valid=False), refs)


def test_winner_handoff(tmp_path, monkeypatch):
  b = load(BENCH)
  entries = [dict(kernel_hash=k, heuristic=[['SWAP', 1, 2]]) for k in ('a', 'b')]
  (tmp_path/'index.json').write_text(json.dumps(dict(kernels=entries)))
  def fake_search(cmd, **kwargs):
    assert cmd[1].name == 'zero_ast_search.py' and cmd[cmd.index('--device')+1] == 'cuda'
    rows = [dict(kernel_hash=k, valid=True, fallback_heuristic=k=='a', selected_replay=[] if k=='a' else [['PADTO', 0, 8]],
                 num_tol_atol=.01, num_tol_rtol=.01) for k in ('a', 'b')]
    cmd[cmd.index('--out-file')+1].write_text(json.dumps(dict(offline=False, device='cuda', kernels=rows)))
  monkeypatch.setattr(b.subprocess, 'run', fake_search)
  b.select(tmp_path, tmp_path/'model.pt')
  fallback, chosen = json.loads((tmp_path/'winners.json').read_text())
  assert fallback['winner'] == entries[0]['heuristic'] and fallback['fallback']
  assert chosen['winner'] == [['PADTO', 0, 8]] and not chosen['fallback']
