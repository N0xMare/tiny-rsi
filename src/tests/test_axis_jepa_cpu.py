"""Offline Stage 2 contracts; only write synthetic artifacts under tmp_path."""
import json
import os
from pathlib import Path
import subprocess
import sys
import zlib

import lance
import pyarrow as pa
import pytest
import torch

LAB = Path(__file__).resolve().parents[1]
if str(LAB) not in sys.path: sys.path.insert(0,str(LAB))
from models.axis_jepa import (ActionPolicyHead, AxisGraphJEPA, collate_axis_graphs, extract_axis_features, rollout_divergence, sig_features)
from models.train_v3 import fit_scaler, main, ssl_partition, fit_calibrator, GPU_5060TI
from models.v3_action_vocab import ActionVocab, canonical_replay_key


@pytest.fixture(scope='module',autouse=True)
def single_thread():
  threads = torch.get_num_threads()
  torch.set_num_threads(1)
  yield
  torch.set_num_threads(threads)


def graph(step=0):
  return dict(nodes=[dict(op='CONST',op_id=1),dict(op='RANGE',op_id=2,axis_type=6,is_reduce=True),
                     dict(op='RANGE',op_id=2,axis_type=2,is_reduce=False),dict(op='LOAD',op_id=3,access_kind=1),
                     dict(op='STORE',op_id=4,access_kind=2)],
              edges=dict(src=[0,0,1,2,3],dst=[1,2,3,3,4],slot=[0,0,0,1,0]),
              graph_features=dict(full_shape=[16,2**step,4],axis_types=[2,6,7],reduce_mask=[False,True,False],applied_opts_len=step))


def entries():
  return [([op,axis,i],dict(op_name=op,op_enum=i,axis_idx=axis,axis_type=2,is_reduce=False,
                            split_target_axis_type=3,split_top=False,log_arg=float(i)))
          for i,(op,axis) in enumerate([('TC',-1),('SPLIT',0),('PADTO',0),('SWAP',1)],1)]


def test_vocab(tmp_path):
  vocab = ActionVocab(entries()[::-1]+entries())
  assert len(vocab)==4 and vocab.keys==ActionVocab.from_entries(entries()).keys
  assert canonical_replay_key({'b':1,'a':2})==canonical_replay_key({'a':2,'b':1})
  for i in range(4): assert vocab.encode(vocab.decode(i))==i
  assert vocab.encode(['missing'])==-1
  with pytest.raises(IndexError): vocab.decode(-1)
  assert vocab.swap_dst.tolist()==[-1,-1,-1,4]
  assert vocab.legal_mask_from_replays([vocab.decode(3),['missing']]).tolist()==[False,False,False,True]
  path = tmp_path/'vocab.json'
  path.write_text(json.dumps(dict(actions=[dict(id=i,replay=r,sample_opt_action=a) for i,(r,a) in enumerate(entries())])))
  assert ActionVocab.load(path).state_dict()==vocab.state_dict()


def test_extract_and_offsets():
  ax = extract_axis_features(graph())
  assert ax['axis_node_idx'].tolist()==[2,1]+[-1]*14
  assert ax['axis_mask'].sum()==3 and ax['axis_log2_len'][0]==.25
  assert ax['axis_is_red'][1] and ax['axis_type'][0]==2
  batch = collate_axis_graphs([graph(),graph(2)],torch.zeros(2,8))
  assert batch.axis_node_idx[1].tolist()==[7,6]+[-1]*14
  assert not extract_axis_features({'nodes':[]})['axis_mask'].any()


def test_all_heads_and_open_loop():
  vocab = ActionVocab(entries())
  model = AxisGraphJEPA(vocab,d_model=32,heads=4,layers=4,d_action=16)
  graphs = collate_axis_graphs([graph(i) for i in range(4)],torch.zeros(4,8))
  a = {k:v[:,None].expand(-1,2) for k,v in vocab.tensors.items()}
  z,mask,pred,active = model(graphs,a)
  assert z.shape==(4,17,32) and active.shape==(4,2,16)
  assert torch.equal(z[0,4],model.encoder.empty_axis_tok)
  z1 = pred[:,-1]
  sig = model.sigreg(sig_features(z,mask))
  assert sig.requires_grad and torch.isfinite(sig)
  loss = sig+active.square().mean()+model.policy(z1).square().mean()
  loss += sum(x.square().mean() for x in model.invdyn(z,z1).values())
  loss += sum(x.square().mean() for x in model.critic(z1,z,mask))
  loss.backward()
  for head in (model.encoder,model.action_encoder,model.predictor,model.policy,model.critic,model.invdyn):
    grads = [p.grad for p in head.parameters()]
    assert all(g is not None and g.isfinite().all() for g in grads)
    assert sum(g.abs().sum() for g in grads)>0
  assert rollout_divergence(z,z,2,mask).eq(0).all()
  changed = z.clone(); changed[:,8:] += 1
  assert rollout_divergence(changed,z,2,mask).eq(0).all()
  model.eval()
  with torch.inference_mode():
    actions = {k:v.repeat(4)[:,None].expand(-1,8) for k,v in vocab.tensors.items()}
    emb = model.action_encoder(actions)
    # Verify batched throughput structurally: eight calls, not 8*16 serial beams.
    widths = []
    hook = model.predictor.blocks[0].register_forward_pre_hook(lambda mod,args: widths.append(len(args[0])))
    states,logits = model.predictor.rollout(z.repeat(4,1,1),emb,actions)
    hook.remove()
    assert widths==[16]*8
    assert states.shape==(16,8,17,32) and logits.shape==(16,8,16) and states.isfinite().all()
    single = model.predictor.step(z,emb[:4,0],{k:v[:4,0] for k,v in actions.items()})[0]
    torch.testing.assert_close(single,states[:4,0])


def test_policy_exact_slots():
  head = AxisGraphJEPA(ActionVocab(entries()),d_model=16,layers=1).policy
  z = torch.randn(1,17,16,requires_grad=True)
  for i,want in enumerate([[0],[0,1],[0,1],[0,2,5]]):
    grad = torch.autograd.grad(head(z)[0,i],z)[0]
    assert grad.abs().sum(-1)[0].nonzero().flatten().tolist()==want


def traces(kernel,length=8):
  prefix = []
  def blob(h): return zlib.compress(json.dumps(graph(h)).encode())
  for h in range(length):
    replay,action = entries()[h%4]
    prefix.append(dict(action,replay=replay))
    yield dict(kernel_hash=kernel,model_family='resnet',gpu_spec=[1.]*8,gpu_id=GPU_5060TI,backend_mode='cuda_nvrtc',
               transition_id=f'{kernel}-{h}',step=h,uop_graph_t=blob(h),uop_graph_t1=blob(h+1),opt_action=action,
               applied_opts_json=json.dumps(prefix),legal_replays_json=json.dumps([replay]),valid=h!=2,log_speedup=.1*h)


def write_table(path,rows): lance.write_dataset(pa.Table.from_pylist(list(rows)),str(path))


def test_training_and_eval(tmp_path):
  sp = tmp_path/'split_fixture.json'
  sp.write_text(json.dumps(dict(version='splits-v1',splits=dict(train=['a','b'],val=['v'],test_ood=['t']))))
  ssl,labeled,vocab = (tmp_path/k for k in ('ssl.lance','traces.lance','vocab.json'))
  vocab.write_text(json.dumps(ActionVocab(entries()).state_dict()))
  # Poison label columns: accidentally passing these through TraceStore fails.
  write_table(ssl,(dict(r,valid=True,log_speedup='not a number') for kh in 'ab' for r in traces(kh)))
  sidecar = tmp_path/'legal.lance'
  write_table(sidecar,(r for kh in 'vt' for r in traces(kh,4)))
  def legacy():
    for kh in 'abvt':
      for r in traces(kh,4):
        del r['legal_replays_json']
        if r['step']==2: r['uop_graph_t1'] = b''  # failed compilation; no encoder target
        yield r
  write_table(labeled,legacy())
  lock = tmp_path/'virgin_fixture.json'
  lock.write_text(json.dumps(dict(kernel_hashes=['private'])))
  common = ['--virgin-lock',str(lock),'--device','cpu','--splits',str(sp),'--vocab',str(vocab),'--ssl-lance',str(ssl),'--lance',str(labeled),
            '--d-model','16','--layers','1','--heads','2','--sig-num-slices','8','--d-action','8',
            '--epochs','1','--max-steps-per-epoch','2','--batch-size','4','--ssl-every','1']
  def run(mode,*args): return main([*common,'--mode',mode,'--out',str(tmp_path/mode),*args])
  pre = run('pretrain')
  assert pre['steps']==2 and pre['epochs'][0]['ssl_val']['token_mse']['8'] is not None
  bb = tmp_path/'pretrain'/pre['checkpoint']
  state = torch.load(bb,map_location='cpu',weights_only=True)
  assert state['scaler']['fit_split']=='train' and len(ActionVocab(state['action_vocab']))==4
  fine = run('finetune','--backbone',str(bb))
  assert fine['steps']==2
  assert fine['epochs'][0]['val']['policy_auroc'] is None
  assert fine['epochs'][0]['val']['observed_siblings_proxy']['policy_recall_at_16']==1.
  assert run('scratch','--all-gpus','--ssl-every','0')['steps']==2
  summary = run('eval','--legal-lance',str(sidecar),'--checkpoint',str(tmp_path/'finetune'/fine['checkpoint']))
  assert summary==json.loads((tmp_path/'eval/summary.json').read_text())
  preds = json.loads((tmp_path/'eval/eval_preds.json').read_text())
  for split in ('val','test_ood'):
    assert len(preds[split])==4 and summary[split]['policy_recall_at_24']==1.
    assert 0<=summary[split]['policy_auroc']<=1
    assert set(summary[split]['regret'])=={'encoder_score','latent_rollout','calibrated'}
    assert summary[split]['token_mse']['3'] is None and summary[split]['token_mse']['4'] is not None
    assert summary[split]['policy_source']=='enumerated' and summary[split]['policy_states']==4


@pytest.mark.parametrize('kh,family',[('v','resnet'),('t','resnet'),('x','llama'),('x','vit'),('private','resnet')])
def test_leakage(tmp_path,kh,family):
  path = tmp_path/'bad.lance'
  write_table(path,[dict(kernel_hash=h,model_family=family) for h in ('a','b',kh)])
  lock = tmp_path/'lock_fixture.json'
  lock.write_text(json.dumps({'kernel_hashes':['private']}))
  with pytest.raises(ValueError,match='leakage guard'):
    ssl_partition(lance.dataset(str(path)),{'_sets':{'val':{'v'},'test_ood':{'t'}}},.2,lock)
  with pytest.raises(ValueError,match='leakage guard'): fit_scaler(type('Store',(),dict(split='val'))())
  with pytest.raises(ValueError,match='leakage guard'): fit_calibrator([dict(split='test_ood')])


def test_colab(tmp_path):
  proc = subprocess.run([sys.executable,str(LAB/'scripts/colab_v3_train_worker.py'),'--root',str(tmp_path),
                         '--hf-token','secret_cli','--plan-only','--seeds','42,43','--scratch'],
                        capture_output=True,text=True,check=True,env=dict(os.environ,HF_TOKEN='secret_env',TINY_RSI_HF_BUCKET='hf://buckets/your-org/y'))
  assert 'secret' not in proc.stdout+proc.stderr
  plan = json.loads(proc.stdout)
  assert plan['n_runs']==7 and plan['bucket_dest'].startswith('hf://buckets/your-org/y/')
  assert not list(tmp_path.iterdir())


def test_production_policy_shape_and_manual_score():
  vocab = ActionVocab([(['SWAP',i,j],dict(op_enum=4,axis_idx=i,log_arg=j)) for i in range(16) for j in range(16)])
  head = ActionPolicyHead(vocab).eval()
  with torch.inference_mode():
    z = torch.randn(512,17,256)
    scores = head(z)
    assert scores.shape==(512,256) and scores.isfinite().all()
    i = vocab.encode(['SWAP',5,11])
    expected = head.global_score(z[:,0])[:,i]+head.role_score(z[:,6])[:,i]+head.role_score(z[:,12])[:,256+i]
    torch.testing.assert_close(scores[:,i],expected)
