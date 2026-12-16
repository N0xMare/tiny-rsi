"""Offline contracts: no CUDA contexts, compiler calls, ledger or corpus writes."""
import base64
import hashlib
import json
import math
import os
from pathlib import Path
import pickle
import sys
from types import SimpleNamespace
from unittest.mock import patch
import zlib

import pytest
import torch

LAB = Path(__file__).resolve().parents[1]
if str(LAB) not in sys.path: sys.path.insert(0,str(LAB))
from envs.tinygrad_rsi import zero_ast_search as search

CORPUS = LAB/'data/phase1_corpus'
SPLITS = LAB/'data/splits.json'
CFG = dict(d_model=16,heads=2,d_action=8,layers=1,sig_num_slices=8)
GRAPH = dict(nodes=[dict(op='CONST',op_id=1),dict(op='RANGE',op_id=2,axis_type=2,is_reduce=False)],
             edges=dict(src=[0],dst=[1],slot=[0]),graph_features=dict(full_shape=[16],axis_types=[2],reduce_mask=[False]))
BLOB = zlib.compress(json.dumps(GRAPH).encode())


@pytest.fixture(scope='module',autouse=True)
def cpu_only():
  old = torch.get_num_threads()
  with patch.dict(os.environ,CUDA_VISIBLE_DEVICES=''), torch.random.fork_rng(devices=[]):
    torch.set_num_threads(1)
    yield
  torch.set_num_threads(old)


@pytest.fixture
def pair():
  torch.manual_seed(23)
  vocab = search.ActionVocab.load()
  return search.AxisGraphJEPA(vocab,**CFG).eval(), vocab


@pytest.mark.parametrize('seeded',[True,False])
@pytest.mark.parametrize('mode',['weighted','critic_only'])
def test_rollout(pair,seeded,mode):
  model,vocab = pair
  seed = [vocab.decode(i) for i in (2,5)] if seeded else None
  with patch.object(model,'encode',wraps=model.encode) as enc, \
       patch.object(model.policy,'forward',wraps=model.policy.forward) as policy, \
       patch.object(model.predictor,'step',wraps=model.predictor.step) as step, \
       patch.object(model.critic,'forward',wraps=model.critic.forward) as critic:
    pool = search.zero_ast_beam_rollout(model,GRAPH,vocab,root_legal=seed,beam_width=4,branch_factor=5,horizon=4,
                                        score_mode=mode,alpha_valid=.32,alpha_legal=.11,min_legal_prob=.15,
                                        dedup_commuting=False,grammar_mask=False)
  assert enc.call_count == 1
  assert policy.call_count == step.call_count == critic.call_count == 4
  sizes = [2,10,20,20] if seeded else [64,20,20,20]
  assert [len(c.args[0]) for c in step.call_args_list] == sizes
  assert len(pool) == sum(sizes) and pool.z.shape == (sum(sizes),17,16)
  ranked = pool.by_path
  assert {len(q) for q in ranked} == {1,2,3,4}
  if seeded: assert {q[0] for q in pool.by_path} == {2,5}
  scores = []
  for path,row in ranked.items():
    assert len(path)==len(set(path))
    assert row['min_p_legal']==pytest.approx(min(ranked[path[:i]]['p_legal'] for i in range(1,len(path)+1)),abs=1e-6)
    expected = row['y_hat']
    if mode=='weighted':
      expected += .32*math.log(row['p_valid'])+.11*row['cum_log_legal']
      if row['min_p_legal'] < .15: expected -= 20.
    assert row['score']==pytest.approx(expected,abs=1e-5)
    scores.append(row['score'])
  assert [pool.lookup(q)['score'] for q in pool.top(len(pool))] == sorted(scores,reverse=True)


def test_full_root_preserves_tc_and_dedup(pair):
  model,vocab = pair
  # Seed 20 legal root actions including TC (id 0), with branch_factor=4: TC must NEVER be truncated at h=0.
  seed_ids = [0] + list(range(10, 29))
  seed = [vocab.decode(i) for i in seed_ids]
  pool = search.zero_ast_beam_rollout(model,GRAPH,vocab,root_legal=seed,beam_width=8,branch_factor=4,horizon=2,
                                      min_legal_prob=.15,dedup_commuting=True)
  ranked = pool.by_path
  assert (0,) in ranked and ranked[(0,)]['p_legal'] == pytest.approx(1.0) and ranked[(0,)]['cum_log_legal'] == pytest.approx(0.0)
  assert all((i,) in ranked for i in seed_ids)
  # Commuting SPLIT permutations must be deduplicated by pool.top(..., dedup_commuting=True).
  top_dedup = pool.top(64, dedup_commuting=True)
  seen = set()
  for q in top_dedup:
    if not any(a[0] in ('TC', 'SWAP') for a in q):
      key = tuple(sorted(json.dumps(a, sort_keys=True) for a in q))
      assert key not in seen
      seen.add(key)


def test_small_vocab_exhaustion():
  vocab = search.ActionVocab(search.ActionVocab.load().state_dict()['actions'][:2])
  model = search.AxisGraphJEPA(vocab,**CFG).eval()
  assert len(search.zero_ast_beam_rollout(model,GRAPH,vocab,root_legal=[]))==0
  pool = search.zero_ast_beam_rollout(model,GRAPH,vocab,horizon=8,dedup_commuting=False,mask_tc_after_root=False,grammar_mask=False)
  assert set(pool.by_path)=={(0,),(1,),(0,1),(1,0)}
  # With mask_tc_after_root=True on an all-TC vocab, h>=1 stops cleanly at h=0 without -inf entries.
  pool_tc = search.zero_ast_beam_rollout(model,GRAPH,vocab,horizon=4,dedup_commuting=False,mask_tc_after_root=True,grammar_mask=False)
  assert set(pool_tc.by_path)=={(0,),(1,)}


@pytest.mark.skipif(
  not (CORPUS/'index.json').is_file() or not (LAB.parent/'tinygrad-target/.venv/bin/python').exists(),
  reason='phase1_corpus / tinygrad-target/.venv not present',
)
def test_real_replay_prefix_and_pure_mode(pair):
  kh = json.loads((CORPUS/'index.json').read_text())['kernels'][0]['kernel_hash']
  backend = search.SubprocessBackend(CORPUS,offline=True)
  try:
    backend.load(kh)
    first,second = backend.root_legal(kh)[:2]
    bad = ['SWAP',999,1000]
    result = backend.replay_and_filter(kh,[[bad],[first,bad],[first],[second]],2)
    assert result['replays']==[[first],[second]] and result['full_legal']==2
    assert result['graph']==backend.validate(kh,[[first]],with_graphs=True)[0]['graph']
    assert backend.replay_and_filter(kh,[[bad]],1)['graph'] is None
    assert backend.replay_and_filter(kh,[[first],[second]],1)['replays']==[[first]]
    with pytest.raises(RuntimeError,match='offline'): backend.parallel_compile_and_time(kh,[[first]])
    model,vocab = pair
    with patch.object(backend,'_call',wraps=backend._call) as rpc:
      search.ZeroAstBeamSearcher(model,None,backend,vocab,pure_zero_ast=True,horizon=4).search_kernel(kh)
      assert [c.args[0] for c in rpc.call_args_list]==['load','replay_and_filter']
  finally: backend.close()


@pytest.mark.skipif(
  not (CORPUS/'index.json').is_file() or not (LAB.parent/'tinygrad-target/.venv/bin/python').exists(),
  reason='phase1_corpus / tinygrad-target/.venv not present',
)
def test_cli_real_kernels(tmp_path,pair,monkeypatch):
  model,vocab = pair
  checkpoint = tmp_path/'random.pt'
  torch.save(dict(config=CFG,model=model.state_dict(),action_vocab=vocab.state_dict(),
                  splits_sha256=hashlib.sha256(SPLITS.read_bytes()).hexdigest(),
                  scaler=search.FeatureScaler(fit_split='train').state_dict()),checkpoint)
  keys = [k['kernel_hash'] for k in json.loads((CORPUS/'index.json').read_text())['kernels'][:2]]
  hashes = tmp_path/'keys.json'
  hashes.write_text(json.dumps(keys))
  cache = tmp_path/'baseline.json'
  cache.write_text(json.dumps({k:dict(valid=True,us=8.,wall_s=2.) for k in keys}))
  commands = []
  orig = search.SubprocessBackend._call
  def track(self,cmd,**kw):
    commands.append(cmd)
    return orig(self,cmd,**kw)
  monkeypatch.setattr(search.SubprocessBackend,'_call',track)
  args = ['--offline','--checkpoint',str(checkpoint),'--kernels',str(hashes),'--corpus',str(CORPUS),'--device','cpu',
          '--vocab',str(search.DEFAULT_VOCAB),'--splits',str(SPLITS),'--out-dir',str(tmp_path),'--out-file','offline.json',
          '--beam4-cache',str(cache),'--beam16-cache',str(cache),'--selective-mode','expand_k','--tau-val','0',
          '--selective-expand-k','6','--top-k','2','--seed-root-legal','--no-calibrate','--horizon','4']
  assert search.main(args)==0
  assert commands==['load','root_legal','replay_and_filter']*2
  doc = json.loads((tmp_path/'offline.json').read_text())
  assert doc['selective']['n_top1_div']==doc['selective']['n_escalated']==2
  assert [r['kernel_hash'] for r in doc['kernels']]==keys
  required = set('''kernel_hash model_family heuristic_us beam4_best_us beam16_best_us method_best_us method_wall_s
    speedup_vs_heuristic num_compiled timed valid top1_div escalated encode_root_s latent_beam_gpu_s leaf_replay_s
    compile_and_time_s total_search_s replay_legal_rate candidates_explored_latent div_check_s num_tol_atol num_tol_rtol
    selected_replay fallback_heuristic'''.split())
  for r in doc['kernels']:
    assert required <= r.keys() and set(doc['timing_breakdown_fields']) <= r.keys()
    assert r['beam4_best_us']==r['beam16_best_us']==8.
    assert 0 < r['num_verified'] <= r['num_replayed'] <= 64 < r['candidates_explored_latent']
    assert 0 <= r['replay_legal_rate'] <= 1 and r['top1_div'] > 0
    assert r['top1_H']==len(r['top1_replay']) and r['escalated'] and r['selective_k_used']==6
    assert not r['valid'] and r['method_best_us'] is None and r['speedup_vs_heuristic'] is None
    assert r['timed']==[] and r['num_compiled']==0 and r['compile_and_time_s']==0
    assert r['total_search_s']==r['method_wall_s']==pytest.approx(sum(r[k] for k in (
      'ast_materialize_s','model_infer_s','compile_and_time_s','other_s','beam4_call_s')))


@pytest.mark.parametrize('calibrate,tau,batches',[(False,0,[5]),(True,0,[1,4]),(False,1e6,[2])])
def test_selective_timing_contract(pair,calibrate,tau,batches):
  model,vocab = pair
  blob = base64.b64encode(BLOB).decode()
  calls = []
  class MockBackend:
    def load(self,kh):
      return dict(base_graph=blob,gpu_spec=[0.]*8,heuristic_us=10.,heur_opts=vocab.actions[:1],model_family='fake')
    def replay_and_filter(self,kh,seqs,n):
      return dict(replays=seqs,graph=blob,full_legal=len(seqs))
    def parallel_compile_and_time(self,kh,seqs,workers):
      calls.append(len(seqs))
      return [dict(replay=q,us=5.,valid=True,num_err=0.,tc_used=False,out_dtypes=['f32'],tol_atol=1e-4,tol_rtol=1e-3) for q in seqs]
  s = search.ZeroAstBeamSearcher(model,None,MockBackend(),vocab,pure_zero_ast=True,selective_mode='expand_k',
                                  tau_val=tau,selective_expand_k=5,calibrate=calibrate,horizon=2)
  with patch.object(model,'encode',wraps=model.encode) as enc:
    record = s.search_kernel('synthetic',beam4=False)
  assert enc.call_count==2 and calls==batches
  assert record['selected_replay']==record['top1_replay'] and record['speedup_vs_heuristic']==2.
  assert record['num_compiled']==sum(batches) and record['escalated']==(tau==0)


def test_compile_barrier_and_drift_rejection():
  events = []
  class Pool:
    def run(self,kh,blob,tasks):
      events.extend(('compile',i) for i,_ in tasks)
      return {i:(i,pickle.dumps(i),1.,1,'',None) for i,_ in tasks}
  class Window:
    def __init__(self,*args): self.samples = [(100,100,50)]*2
    def begin(self): events.append('begin')
    def end(self): events.append('end')
    def drift(self): return drift,0.,50.,100.
  def check(prg,tc):
    events.append(('check',prg))
    return dict(ok=prg==0,median=3.,iqr=.2,err=float(prg))
  helper = object.__new__(search._Helper)
  helper.pool,helper.offline,helper.timer = Pool(),False,SimpleNamespace(gate_timeouts=0)
  helper._kernel_marks = 0
  gpu = {'persistence_mode':'Enabled','clocks.current.graphics':100,'clocks.current.memory':100}
  helper.guard = SimpleNamespace(_marks=[dict(foreign_compute_apps=[],gpu=gpu)]*2)
  helper.W = SimpleNamespace(ClockWindow=Window,L2_SCRUB_BYTES=96*1024**2)
  helper._k = lambda kh: dict(kb=SimpleNamespace(sink='dummy',check_and_time=check))
  helper._tol_meta = lambda kb,tc: dict(tc_used=tc)
  drift = 0.
  out = helper.parallel_compile_and_time('mock',[[['TC',1,0]],[['SWAP',1,2]]])['results']
  assert events==[('compile',0),('compile',1),'begin',('check',0),('check',1),'end']
  assert out[0]['valid'] and out[0]['tc_used'] and out[0]['iqr']==.2
  assert not out[1]['valid'] and out[1]['reason']=='numerical_mismatch'
  drift = 3.1
  with pytest.raises(RuntimeError,match='window'): helper.parallel_compile_and_time('mock',[[['SWAP',1,2]]])
  # In unlocked container mode (require_persistence=False), >3% drift retries once and strictly invalidates candidates.
  helper.guard = SimpleNamespace(require_persistence=False, _marks=[dict(foreign_compute_apps=[],gpu=gpu)]*2)
  helper.timer = SimpleNamespace(gate_timeouts=0, load=lambda s: events.append(('load', s)))
  drifted = helper.parallel_compile_and_time('mock',[[['TC',1,0]],[['SWAP',1,2]]])['results']
  assert all(not r['valid'] and r['drift_rejected'] for r in drifted)
  assert drifted[0]['reason'] == 'clock_drift' and drifted[1]['reason'] == 'numerical_mismatch'


def test_val_only_lance(tmp_path,pair):
  import lance
  import pyarrow as pa
  model,vocab = pair
  splits = tmp_path/'fixture.json'
  splits.write_text(json.dumps(dict(version='splits-v1',splits=dict(train=['a'],val=['v'],test_ood=['t']))))
  rows = [dict(kernel_hash=kh,model_family='resnet',gpu_spec=[0.]*8,gpu_id=search.js.DEFAULT_5060TI_GPU_ID,
               backend_mode='cuda_nvrtc',transition_id=kh,step=0,uop_graph_t=BLOB if kh=='v' else b'poison',
               uop_graph_t1=BLOB,opt_action=vocab.actions[0],valid=True,log_speedup=0.,
               applied_opts_json=json.dumps([dict(replay=vocab.decode(0))])) for kh in 'avt']
  uri = tmp_path/'traces.lance'
  lance.write_dataset(pa.Table.from_pylist(rows),str(uri))
  tau,meta = search.calibrate_selective_tau(model,None,vocab,uri,splits,.9)
  assert math.isfinite(tau) and tau>0 and meta['n_val_rows']==meta['n_val_kernels_with_div']==1
  assert meta['test_ood_rows_read']==meta['train_rows_read']==0
