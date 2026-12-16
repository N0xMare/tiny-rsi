"""File-only Phase 1 integration tests. Never inspect live ledgers or import GPU stacks."""
import hashlib
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys

import pytest

EVAL = Path(__file__).resolve().parents[1]/'eval'
S = runpy.run_path(str(EVAL/'v3_summary.py'))


def write(path, data):
  path.parent.mkdir(parents=True,exist_ok=True)
  path.write_text(json.dumps(dict(data, checkpoint='/'+'home/someuser/private', timestamp='2098-12-07T00:00:00',
                                  bucket='gs://private_owner/bucket') if not path.name.startswith('beam')
                                  else data))


def search(speed, wall, n=7):
  rows = []
  for i in range(n):
    rows.append(dict(kernel_hash=str(i), valid=True, heuristic_us=12, method_best_us=12/(speed+i/10),
                     method_wall_s=wall, selective_k_used=2, latent_beam_gpu_s=.002, replay_legal_rate=.75,
                     model_infer_s=.1*wall, ast_materialize_s=.508*wall, compile_and_time_s=.25*wall,
                     timed=[dict(us=13),dict(us=11),dict(us=17,reason='numerical')]))
  return dict(kernels=rows[::-1],top_k=2)


@pytest.fixture
def complete(tmp_path):
  runs = tmp_path/'runs'
  v3 = runs/'v3'
  write(v3/'harvest_v3_ssl_summary.json', dict(dataset_rows=100,kernels_selected=8,vocab_size=42,
         leakage_guard=dict(n_val_test_overlap=0,owner='someuser')))
  for i,(key,path) in enumerate(S['REFERENCES'].items()):
    if key.startswith('beam'):
      rows = {str(k):dict(valid=True,heuristic_us=12,us=6 if key=='beam4' else 5,wall_s=10 if key=='beam4' else 40) for k in range(8)}
      rows['7' if key=='beam4' else '6'].update(valid=False,reason='per_kernel_timeout_60s')
      write(runs/path,rows)
    else: write(runs/path,search(1.45+i/10,1+i/10,5 if key=='v2b' else 8))
  def scores(x,h):
    return dict(token_mse={str(i):i*x for i in range(1,h+1)},invdyn_op_acc=.7, invdyn_axis_acc=.5,
                eff_rank=6,policy_auroc=.9-x,policy_recall_at_16=.8-x,policy_recall_at_24=.9-x,
                divergence_aurc=.12,regret={'latent_rollout':{'1':{'4':x}},'encoder_score':{'1':{'4':.3}}})
  for name,x in zip(S['SEEDS'],[.08,.1,.2,.3]):
    d = dict(best_epoch=1,epochs=[dict(epoch=1,ssl_val=scores(x,8))]) if name=='ssl' else dict(ssl_val=scores(x,8),test_ood=scores(x,4))
    write(v3/'stage2'/name/'summary.json',d)
  for name,s,w in [('v3-2',2.2,.3),('axis_zero_ast_sel_k2_k6',2.28,.5),('axis_pure_zero_ast_k2',1.6,.1)]:
    write(v3/'stage3_5060ti'/f'search_bench_{name}.json',search(s,w))
  write(v3/'stage3_5060ti/offline.json',dict(search(9,1),offline=True))
  for gpu in ('l4','a100'):
    folder = v3/'stage3_transfer'/gpu
    write(folder/'transfer_summary.json',dict(methods={'axis_zero_ast_k2':{'kernels':7,'pct_of_beam4':92}}))
    write(folder/'axis_zero_ast_k2.json',search(2.1,.25))
  def model(w,c,t):
    return dict(workload=w,dtype='bf16',regime='tinygrad_jepa_beam',valid=True,cold_compile_s=c,steady_ms_median=t)
  write(v3/'whole_model_v3.json',dict(rows=[model('llama_decode',16,3),model('resnet18_train',25,2)]))
  write(runs/'v22/whole_model_crossover.json',dict(rows=[model('llama_decode',128,2)]))
  triton = []
  for i,name in enumerate(('fused_rmsnorm_silu','fused_swiglu_mlp','gqa_causal_attn','fused_layernorm_residual_dropout',
                           'moe_router_topk_gemm','irregular_strided_softmax','int8_weight_only_dequant_gemv','depthwise_sep_conv_fused')):
    for dtype in ('bf16','fp32'):
      for mode,c,t in [('eager',1,6),('compile_default',3,3),('compile_max_autotune',10+i,2+i/4)]:
        triton.append(dict(kernel=name,dtype=dtype,status='ok',mode=mode,cold_s=c,steady_ms=dict(median=t,iqr=.01)))
  write(v3/'triton_autotune_pilot.json',dict(rows=triton,trace_file='/'+'home/someuser/trace'))
  write(v3/'triton_config_traces.json',dict(traces=[dict(dtype='bf16',config={'BLOCK_K':16},status='ok',compile_ms=30,
                                                        exec_us=dict(median=i,iqr=.2)) for i in range(1,33)]))
  return tmp_path


def cli(script,*args,ok=True):
  proc = subprocess.run([sys.executable,'-B',EVAL/script,*args],env=dict(os.environ,CUDA_VISIBLE_DEVICES=''),
                        capture_output=True,text=True)
  assert proc.returncode == (0 if ok else 1),proc.stdout+proc.stderr
  return proc.stdout


def test_card(complete):
  a,b = complete/'a.json',complete/'b.json'
  for dest in (a,b): cli('v3_summary.py','--root',complete,'--strict','--out',dest)
  assert a.read_bytes()==b.read_bytes()
  for bad in ('someuser','/home','private_owner','gs://','2098','timestamp','NaN','Infinity',str(complete)):
    assert bad not in a.read_text()
  data = json.loads(a.read_text())
  assert data['status']['missing_required']==[]
  oracle = data['stage1_beam16_oracle']
  assert (oracle['n_valid'],oracle['n_timeouts'],oracle['n_paired'],oracle['wins'])==(7,1,6,6)
  assert oracle['geomean_vs_beam4']==pytest.approx(1.2)
  axis = data['stage2_axis_jepa']
  assert axis['pretrain_ssl_val']['token_mse']['8']==.64
  assert axis['ssl_val']['token_mse']['8']==pytest.approx(dict(n=2,mean=1.2,std=.4,scratch=2.4,delta=-1.2))
  assert axis['test_ood']['regret']['latent_rollout']['1']['4']['delta']==pytest.approx(-.15)
  p = data['stage3_pareto_5060ti']
  assert p['n_paired']==5 and len(p['methods'])==9
  m = p['methods']['v3-2']
  assert m['mean_latent_beam_ms']==2 and m['bad_cand_rate']==.5
  assert m['wall_pct_beam4']==pytest.approx(3)
  assert m['total_wall_s']==1.5 and m['replay_legal_rate']==.75
  assert set(m['paired_vs'])=={'beam4','beam16','v22_jepa'}
  test = m['paired_vs']['beam4']
  assert 0<=test['wilcoxon_p']<=1 and test['bootstrap_ci95'][0]>1
  assert data['stage3_cross_gpu_transfer']['l4']['reported']['axis_zero_ast_k2']['pct_of_beam4']==92
  models = data['stage3_whole_model_coldstart']['rows']
  assert models[0]['cold_collapse_ratio']==8 and models[0]['n_star']==112000 and models[1]['n_star'] is None
  pilot = data['stage4_triton_pilot']
  assert pilot['direct_sweep']['bf16']['n_configs']==32
  assert next(r for r in pilot['rows'] if r['kernel']=='fused_rmsnorm_silu')['first_step']==7000
  assert any(r['first_step'] is None for r in pilot['rows'])


def test_partial_and_strict(complete):
  v3 = complete/'runs/v3'
  (v3/'stage2').rename(v3/'other')
  assert S['build_summary'](complete,'other')['stage2_axis_jepa']
  (v3/'other/scratch_s42_eval/summary.json').unlink()
  assert 'scratch_s42_eval' in cli('v3_summary.py','--root',complete,'--stage2-dir',v3/'other','--strict',ok=False)
  assert not (v3/'v3_consolidated_summary.json').exists()
  partial = S['build_summary'](complete)
  assert partial['stage2_axis_jepa'] is None
  assert all(v is None for k,v in S['build_summary'](complete/'empty').items() if k!='status')


def test_figures(complete):
  summary = complete/'summary.json'
  summary.write_text(S['dumps'](S['build_summary'](complete)))
  folder = complete/'figs'
  manifest = complete/'manifest.json'
  cli('make_v3_figures.py','--summary',summary,'--out-dir',folder,'--manifest-out',manifest)
  m = json.loads(manifest.read_text())
  assert m['text_overlaps']==0 and m['dpi']>=220
  checker = runpy.run_path(str(EVAL/'make_figures.py'))['svg_text_overlaps']
  assert [f['name'] for f in m['figures']]==['fig12_v3_asymptotic_pareto','fig13_v3_axis_ablation_and_triton']
  for f in m['figures']:
    assert f['text_overlaps']==0
    for ext in ('svg','png'):
      contents = (folder/(f['name']+'.'+ext)).read_bytes()
      assert f[ext+'_sha256']==hashlib.sha256(contents).hexdigest()
      if ext=='png': assert contents.startswith(b'\x89PNG')
      else:
        assert contents.count(b'<text ')>20
        assert checker(contents.decode(),tol=0)==[]


def test_missing_ancillary_artifacts(complete):
  v3 = complete/'runs/v3'
  (v3/'stage3_transfer/l4/axis_zero_ast_k2.json').unlink()
  (v3/'triton_config_traces.json').unlink()
  (complete/'runs'/S['REFERENCES']['v2b']).unlink()
  status = cli('v3_summary.py','--root',complete,'--strict',ok=False)
  for missing in ['transfer_l4','triton_config_traces','v2b']: assert missing in status
  data = S['build_summary'](complete)
  assert data['stage4_triton_pilot']['direct_sweep'] is None
  assert data['stage3_pareto_5060ti']['n_paired']==6


def test_invalid_measurements_and_proxy():
  doc = search(2,3)
  for row,change in zip(doc['kernels'],[dict(valid=False),dict(offline=True),dict(clock_drift_mem_pct=4),
                                     dict(method_wall_s=float('nan')),dict(method_best_us=-1)]):
    row.update(change)
  assert set(S['index'](doc))=={'0','1'}
  # Selected nested candidate marked reason='clock_drift' (even without drift_rejected bool) must be rejected.
  doc2 = search(2,3)
  k0, k1 = doc2['kernels'][0]['kernel_hash'], doc2['kernels'][1]['kernel_hash']
  doc2['kernels'][0].update(fallback_heuristic=False, selected_replay=[['SPLIT', 0, 2]],
                            timed=[dict(replay=[['SPLIT', 0, 2]], us=5.0, reason='clock_drift')])
  doc2['kernels'][1].update(reason='clock_drift')
  idx2 = S['index'](doc2)
  assert k0 not in idx2 and k1 not in idx2 and len(idx2) == len(doc2['kernels']) - 2
  metrics = S['metrics'](dict(observed_siblings_proxy=dict(policy_auroc=.97),policy_auroc=float('nan')),4)
  assert metrics['observed_siblings_proxy']['policy_auroc']==.97
  assert metrics['policy_auroc'] is None


def test_optional_finetune_seed(complete):
  def score():
    v = S['build_summary'](root=complete)
    assert not v['status']['missing_required']
    return v['stage2_axis_jepa']['test_ood']['regret']['latent_rollout']['1']['4']
  assert score()['n'] == 2
  folder = complete/'runs/v3/stage2'
  extra = json.loads((folder/'finetune_s42_eval/summary.json').read_text())
  extra['test_ood']['regret']['latent_rollout']['1']['4'] = .6
  write(folder/'finetune_s44_eval/summary.json', extra)
  assert score() == pytest.approx(dict(n=3,mean=.3,std=(.14/3)**.5,scratch=.3,delta=0))
  (folder/'finetune_s43_eval/summary.json').unlink()
  assert S['build_summary'](complete)['status']['missing_required'] == ['stage2_finetune_s43_eval']


def test_v3_final_card(complete):
  card = runpy.run_path(str(EVAL/'build_benchmarks.py'))
  collect, render, validate = (card[k] for k in ('collect_v3','render_v3','validate_v3'))
  assert collect(complete/'empty') is None and render(None) == validate(None) == []
  model_path = complete/'runs/v3/whole_model_v3.json'
  model = json.loads(model_path.read_text())
  model['rows'][1]['dtype'] = 'fp32'
  model['crossovers'] = [dict(workload='resnet18_train', dtype='fp32', source='live_stock', b='tinygrad_beam0_stock',
                              baseline_cold_s=5, baseline_step_ms=12, n_star=2000)]
  write(model_path, model)
  summary = collect(complete)
  assert validate(summary) == []
  md = '\n'.join(render(summary))
  assert md.encode() == '\n'.join(render(collect(complete))).encode()
  for text in ('## 8. v3 Phase 1', 'Recall@24', 'latent_rollout', 'encoder_score', 'Wilcoxon', '95% CI',
               'L4', 'A100', '`llama_decode` | `bf16`', '`resnet18_train` | `fp32`', '(live) | 5.00 | 12.000 | 2,000 | v3',
               '112,000', 'compile_max_autotune', '7,000', '32 / 32', 'load_s', '**Met**'):
    assert text in md
  assert not card['STRICT_BAD_TOKEN_RE'].search(md)
  for bad in ('/'+'home/', 'someuser', '2098', 'timestamp', 'gs://', str(complete)):
    assert bad not in md
  snapshot = complete/'runs/v3/v3_consolidated_summary.json'
  snapshot.write_text(S['dumps'](summary))
  export = complete/'export'
  dest = export/'runs/v3'/snapshot.name
  dest.parent.mkdir(parents=True)
  dest.write_bytes(snapshot.read_bytes())
  assert '\n'.join(render(collect(export))) == md
  (complete/'runs/v3/stage2/scratch_s42_eval/summary.json').unlink()
  assert 'stage2_scratch_s42_eval' in '\n'.join(validate(collect(complete)))
