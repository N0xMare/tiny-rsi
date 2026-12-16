"""Self-contained CPU LOGO tests: synthetic Lance fixture, no production data or credentials required."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import zlib

os.environ['CUDA_VISIBLE_DEVICES'] = ''
import numpy as np
import pytest
import torch

JL = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(JL))
from models import logo_multigpu as L
from models.dataset import TraceStore, make_loader, load_splits
from scripts.colab_v2_logo_worker import scrub

SPECS = [[36,32,448,115,29,100,16,12], [108,40,1555,156,39,164,40,8], [58,48,300,99,15,100,24,8.9]]


@pytest.fixture
def fixture(tmp_path):
  import lance
  import pyarrow as pa
  torch.set_num_threads(1)
  roles = {'train':['kt1','kt2'],'val':['kv'],'test_ood':['kh']}
  sp = tmp_path/'splits.json'; sp.write_text(json.dumps(dict(version='splits-v1',splits=roles)))
  blob = zlib.compress(json.dumps({'nodes':[{'op_id':1},{'op_id':4}],'edges':dict(src=[0],dst=[1],slot=[0])}).encode())
  rows = [dict(kernel_hash=kh, model_family='llama' if kh=='kh' else 'gpt2',gpu_spec=spec,gpu_id=str(g), backend_mode='cuda_nvrtc',
               transition_id=f'{g}-{kh}-{i}',step=0,applied_opts_json='[]',opt_action=dict(op_enum=2,axis_idx=1),uop_graph_t=blob,uop_graph_t1=blob,
               valid=True,heuristic_us=1.,exec_us_median=1.,num_err_max=0.,log_speedup=i*.1) for g,spec in enumerate(SPECS)
          for kernels in roles.values() for kh in kernels for i in range(4)]
  uri = tmp_path/'traces.lance'; lance.write_dataset(pa.Table.from_pylist(rows),str(uri)); return rows,uri,sp


def test_split_and_batch_isolation(fixture):
  rows,_,path = fixture; sp = load_splits(path)
  parts = L.partition(rows,sp,['sm_120','sm_80'],'sm_89'); assert len(parts)==6
  assert L.arch_tag([1]*7+[np.float32(8.9)])=='sm_89'
  with pytest.raises(ValueError): L.partition(rows,sp,['sm_89'],'sm_89')
  with pytest.raises(ValueError,match='empty'): L.partition(rows,sp,['sm_120'],'sm_90')
  train = []; val = []; held = []
  for (role,arch,gpu), raw in parts.items():
    store = TraceStore(raw,role); hashes = {r['kernel_hash'] for r in raw}
    if role in ('train','val'):
      assert arch != 'sm_89' and hashes==sp['_sets'][role]
      for batch in make_loader(store,None,8,True,max_h=4,root_only=True):
        assert all(m['kernel_hash'] in hashes and not m['transition_id'].startswith('2-') for m in batch['meta'])
    else:
      assert arch=='sm_89' and hashes == (sp['_sets']['test_ood'] if role==L.OOD else sp['_sets']['train']|sp['_sets']['val'])
    (train if role=='train' else val if role=='val' else held).append(store)
  with pytest.raises(ValueError,match='train stores'): L.fit_gpu_norm(train+val)
  norm = L.fit_gpu_norm(train); np.testing.assert_allclose(norm['mean'], np.log1p(SPECS[:2]).mean(0))
  L.apply_gpu_norm(held[0],norm); np.testing.assert_allclose(held[0].rows[0]['gpu'],(np.log1p(SPECS[2])-norm['mean'])/norm['scale'],rtol=1e-6)
  single = L.fit_gpu_norm(train[:1]); assert single['scale']==[1.]*8


@pytest.mark.parametrize('kind',['jepa','supervised'])
def test_critic_gradient_through_spec(fixture,kind):
  rows,_,_ = fixture; store = TraceStore(rows[:8], 'train'); L.apply_gpu_norm(store,L.fit_gpu_norm([store]))
  b = next(iter(make_loader(store,None,4,False,max_h=1)))
  gpu = b['g0'].gpu.requires_grad_(); m = L.T.build_model(dict(model=dict(kind=kind,params=tiny_params())))
  loss,_ = m.forward_losses(b); loss.backward()
  assert torch.all(gpu.grad.abs().sum(0)>0) and torch.isfinite(gpu.grad).all()
  assert m.encoder.ctx[0].weight.grad is not None


def test_balancing():
  counts = {('sm_120','b'):900,('sm_80','a1'):25,('sm_80','a2'):75}; loaders = {k:[k] for k in counts}
  for mode,w in [('none',.9),('sqrt',.75),('equal',.5)]:
    draws = list(L.mixed_epoch(loaders,counts,20000,mode,17)); p = draws.count(('sm_120','b'))/len(draws)
    assert abs(p-w)<.015 and abs(draws.count(('sm_80','a1'))/len(draws)-(1-w)/4)<.01


def test_plan_only():
  token = 'hf_testsecretNotReal'; cmd = [sys.executable,str(JL/'scripts/colab_v2_logo_worker.py'),'--plan-only','--parallel','3','--seeds','3','4']
  r = subprocess.run(cmd,capture_output=True,text=True,env={**os.environ,'HF_TOKEN':token},check=True)
  assert token not in r.stdout+r.stderr and token not in scrub('auth: '+token,token)
  plan = json.loads(r.stdout); assert plan['parallel']==3 and len({t['tag'] for t in plan['runs']})==24
  for t in plan['runs']:
    c = t['cmd']; src = c[c.index('--train-archs')+1].split(','); assert c[c.index('--eval-arch')+1] not in src
    assert ('--ssl-epochs' in c) == ('JEPA_SSL' in t['tag'])


def tiny_params():
  return dict(d_model=16,z_dim=16,layers=1,heads=2,ffn_mult=2,d_action=8,pred_hidden=16,head_hidden=16,sig_num_slices=8)


def test_cpu_pipeline(fixture,tmp_path,monkeypatch):
  _,uri,sp = fixture; orig = L.T.load_config
  def small(p):
    cfg = orig(p); cfg['model']['params'].update(tiny_params()); return cfg
  monkeypatch.setattr(L.T,'load_config',small)
  args=argparse.Namespace(train_archs='sm_120,sm_80',eval_arch='sm_89',device='cpu',epochs=1,batch_size=4,seed=42,lance=uri,splits=sp,
                          out_dir=tmp_path/'ssl',gpu_balance='sqrt',init_ssl=None,ssl_epochs=1,kind='jepa')
  left=L.run(args); ck_path=args.out_dir/'ssl_backbone.pt'; assert left['scores'][L.OOD]['rows']==4 and left['best_epoch']==0
  m,sc,_,ck=L.load_checkpoint(args.out_dir/'best.pt','cpu'); assert ck['logo']['gpu_norm'] and sc.fit_split=='train'
  adapted,_,_,_=L.load_logo_checkpoint(args.out_dir/'best.pt','cpu')
  held = TraceStore(fixture[0][-4:],'double_ood'); batch = next(iter(make_loader(held,sc,4,False,max_h=1)))
  L.apply_gpu_norm(held,ck['logo']['gpu_norm']); norm_batch = next(iter(make_loader(held,sc,4,False,max_h=1)))
  torch.testing.assert_close(adapted.predict_chain(batch)['y'],m.predict_chain(norm_batch)['y'],atol=1e-5,rtol=1e-5)
  L.checked_ssl(ck_path,m,['sm_120','sm_80'],{'kt1','kt2'},left['splits_sha256'])
  with pytest.raises(ValueError,match='provenance'): L.checked_ssl(ck_path,m,['sm_120'],{'kt1','kt2'},left['splits_sha256'])
  args.kind='supervised'; args.ssl_epochs=0; args.out_dir=tmp_path/'b2'; right=L.run(args)
  for role in ('val',L.OOD,L.SAME,'all'):
    p=L.paired([left['scores'][role]],[right['scores'][role]]); assert len(p['ci95'])==2 and 0<=p['wilcoxon_p']<=1
  with pytest.raises(ValueError,match='unmatched'): L.paired([left['scores'][L.OOD]],[right['scores'][L.SAME]])


def test_matrix_inference_units():
  reports=[]
  for src in (['sm_120','sm_80'],['sm_120']):
    for method in ('B2_AB2','JEPA_scratch','JEPA_SSL'):
      for seed in (42,43):
        value = (method != 'B2_AB2') + .25*len(src) + seed
        metric = dict(cohort_sha256='x',per_kernel={k:value for k in 'abcd'})
        reports.append(dict(eval_arch='sm_89',train_archs=src,method=method,seed=seed,scores={r:metric for r in ['val','all',L.SAME,L.OOD]}))
  contrasts = L.matrix_comparisons(reports); assert len(contrasts)==7
  for c in contrasts:
    d = c['delta_regret_h4'][L.OOD]; assert d['kernels']==4 and d['seeds']==2   # not 8 independent observations!
    expected = 1 if c['left'][0]==c['right'][0] else .25
    assert d['mean_delta']==expected and d['ci95']==[expected,expected]
