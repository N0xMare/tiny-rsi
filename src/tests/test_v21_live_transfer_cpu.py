"""CPU-only contract checks. No checkpoint loads, CUDA provisioning, or HF requests."""
import base64
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile

import pytest

JL = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(JL / 'scripts'))
import colab_v21_live_transfer_worker as w

SCRIPT = Path(w.__file__)
CAUSAL = ['b2_sigreg_s42_enc_k4_cal', 'jepa_noinvdyn_s42_enc_k4_cal', 'jepa_nosigreg_s42_enc_k4_cal']
BASE = ['jepa_ab2_encoder_k4_cal', 'supervised_ab2_encoder_k4_cal', 'v2b_ms_s42_latent_k4_cal']
SEL = 'jepa_ab2_enc_k4_sel_expk8_q90'


def plan(tag, suite, *args):
  env = dict(os.environ, CUDA_VISIBLE_DEVICES=''); env.pop('HF_TOKEN', None)
  r = subprocess.run([sys.executable, '-I', str(SCRIPT), '--plan-only', '--gpu-tag', tag, '--suite', suite, *args],
                     check=True, text=True, capture_output=True, env=env)
  return json.loads(r.stdout), r.stdout + r.stderr


@pytest.mark.parametrize('tag', ['l4', 'a100', 't4', 'h100'])
@pytest.mark.parametrize('suite', ['causal_only', 'full_transfer'])
@pytest.mark.parametrize('latent', [False, True])
def test_plan(tag, suite, latent):
  p, _ = plan(tag, suite, *(['--include-latent'] if latent else []))
  full = suite == 'full_transfer'; selective = full and tag == 'h100'
  expected = (BASE if full else []) + CAUSAL
  if latent: expected += ['jepa_noinvdyn_s42_latent_k4_cal', 'jepa_nosigreg_s42_latent_k4_cal']
  if selective: expected.append(SEL)
  assert [r['name'] for r in p['runs']] == expected
  assert p['upload_to'].endswith(f'/v21/live_transfer/{tag}/')
  assert p['bundle'].endswith('/v21/live_transfer_bundle/live_transfer_bundle.tar.gz')
  assert bool(p['val_lance_source']) == selective
  cache = f'beam4_cache_{tag}.json'
  assert (p['beam4_cache_source'] == 'live' if full and tag in ('h100', 't4') else p['beam4_cache_source'].endswith(f'/phase3/{tag}/{cache}'))
  assert set(p['outputs']) == {cache, f'colab_summary_v21_live_{tag}.json', *(f'search_bench_{n}.json' for n in expected)}
  for key, model in [('b2_sigreg', 'B2_AB2_SIGReg'), ('jepa_noinvdyn', 'JEPA_noInvDyn'), ('jepa_nosigreg', 'JEPA_noSIGReg')]:
    rel = f'v21/causal/h1_s42_43/{model}_f1_s42/best_{model}_f1_s42.pt'
    assert p['causal_checkpoints'][key] == f'{w.DEFAULT_BUCKET}/{rel}'
    assert all(r['checkpoint'].endswith('/'+rel) for r in p['runs'] if r['name'].startswith(key))
  for r in p['runs']:
    a = r['args']; val = lambda flag: a[a.index(flag)+1]
    assert val('--beam4-cache').endswith('/'+cache) and val('--kernels').endswith('/transfer_kernels_60.json')
    assert val('--mode') == ('latent_rollout' if 'latent' in r['name'] else 'encoder_score')
    assert val('--method') == r['name'] and val('--top-k') == '4' and '--calibrate' in a and '--no-nix' in a
    assert r['selective'] == (r['name'] == SEL)
    if r['selective']: assert (val('--selective-mode'), val('--selective-q-val'), val('--selective-expand-k')) == ('expand_k', '0.90', '8')
    if 'B2_AB2_SIGReg' in r['checkpoint']: assert r['mode'] == 'encoder_score'


def test_redact(monkeypatch):
  token = 'hf_TEST_private_42'; encoded = base64.b64encode(token.encode()).decode()
  p, text = plan('a100', 'causal_only', '--hf-token-b64', encoded)
  assert p['token_present'] and token not in text and encoded not in text
  monkeypatch.setenv('HF_TOKEN', token); monkeypatch.setattr(w, 'SECRETS', [])
  assert w.get_token(w.build_parser().parse_args([])) == token
  assert w.redact({'message': [token, encoded]}) == {'message': ['***', '***']}


@pytest.fixture
def bundle(tmp_path):
  jl = tmp_path / 'src'; ids = [f'{i:064x}' for i in range(61)]
  def put(rel, data):
    p = jl / rel; p.parent.mkdir(parents=True, exist_ok=True); p.write_text(data)
  for rel in w.BUNDLE_FILES + ['models/train.py', 'envs/tinygrad_rsi/jepa_search.py', 'configs/target_pin.toml']: put(rel, 'fixture')
  put(w.SPLITS_REL, json.dumps({"splits": {"test_ood": ids[:60], "val": [], "train": []}}))
  put(w.OOD_REL, json.dumps({'kernels': [{'kernel_hash': h} for h in ids[:60]]}))
  put(f'{w.CORPUS_REL}/index.json', json.dumps({'tinygrad_sha': w.TG_SHA, 'kernels': [
    {'kernel_hash': h, 'model_family': 'llama', 'ast_file': h+'.pkl'} for h in ids]}))
  for h in ids: put(f'{w.CORPUS_REL}/{h}.pkl', h)
  return w.make_bundle(jl, tmp_path/'bundle'), ids


def test_bundle_manifest_and_download(bundle, tmp_path, monkeypatch):
  info, ids = bundle; archive = Path(info['bundle']); manifest = json.loads((archive.parent/'bundle_manifest.json').read_text())
  assert manifest['tinygrad_sha'] == w.TG_SHA
  files = manifest['files']; assert set(w.CKPTS.values()) <= files.keys()
  assert {'pyproject.toml', 'uv.lock', 'data/splits.json', 'models/train.py', 'envs/tinygrad_rsi/jepa_search.py', 'configs/target_pin.toml'} <= files.keys()
  assert {f for f in files if f.endswith('.pkl')} == {f'{w.CORPUS_REL}/{h}.pkl' for h in ids[:60]}
  assert Path(str(archive)+'.sha256').read_text().split()[0] == info['sha256'] == w.sha256_file(archive)
  with tarfile.open(archive) as tf:
    for rel, digest in files.items(): assert hashlib.sha256(tf.extractfile('src/'+rel).read()).hexdigest() == digest
    idx = json.load(tf.extractfile(f'src/{w.CORPUS_REL}/index.json'))
    assert idx['count'] == 60 and [r['kernel_hash'] for r in idx['kernels']] == ids[:60]
  root = tmp_path/'vm'; root.mkdir()
  def cp(cmd, **kw): shutil.copyfile(archive.parent/Path(cmd[-2]).name, cmd[-1])
  monkeypatch.setattr(w, 'sh', cp)
  assert w.fetch_bundle('hf', 'bucket', root, {})['bundle_sha256'] == info['sha256']
  archive.write_bytes(archive.read_bytes()+b'bad')
  with pytest.raises(w.StepError, match='sha256 mismatch'): w.fetch_bundle('hf', 'bucket', root, {})


def test_beam_cache_interruption_and_resume(tmp_path):
  cache = tmp_path/'beam4_cache_t4.json'; calls = []; pushed = []
  class Backend:
    def load(self, kh): calls.append(kh); return {'heuristic_us': 1.0}
    def beam4(self, kh):
      if kh == 'bf16': raise RuntimeError('Compile Error sm_75')
      return {'valid': True, 'us': 0.9, 'wall_s': 1.2}
  def publish(p): pushed.append(p.read_bytes())
  ks = ['a', 'bf16', 'b']; backend = Backend()
  w.fill_cache(backend, cache, ks[:2], publish)
  cache.write_bytes(pushed[-1])  # fresh VM downloads last incremental upload
  w.fill_cache(backend, cache, ks, publish)
  assert calls == ks and [list(json.loads(buf)) for buf in pushed] == [ks[:1], ks[:2], ks]
  assert w.beam4_coverage(cache, ks)['valid'] == 2
  assert not json.loads(cache.read_text())['bf16']['valid']


def test_resume_requires_matching_artifact(tmp_path):
  p = tmp_path/'result.json'; spec = dict(name='method', top_k=4, mode='encoder_score'); ks = ['a','b']
  data = dict(method='method', calibrated=True, top_k=4, mode='encoder_score', checkpoint_sha256='digest',
              kernels=[dict(kernel_hash='a', valid=True)], errors=[dict(kernel_hash='b', error='unsupported')])
  p.write_text(json.dumps(data)); assert w.complete_result(p, spec, ks, 'digest')
  assert not w.complete_result(p, spec, ks, 'other')
  p.write_text(json.dumps({**data, 'errors': []})); assert not w.complete_result(p, spec, ks, 'digest')
