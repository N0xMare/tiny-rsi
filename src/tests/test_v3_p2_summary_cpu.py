"""Phase 2 file-only integration, including both figure modes."""
import hashlib
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys

import pytest

EVAL = Path(__file__).resolve().parents[1]/'eval'
SUMMARY = EVAL/'v3_phase2_summary.py'
FIGURES = EVAL/'make_v3_p2_figures.py'
S = runpy.run_path(str(SUMMARY))
SHA = 'a'*64
PRIVATE = '/'+'home/'+'private_fixture'
BUCKET = 'hf:'+'//buckets/'+'private_fixture'


def write(path,data):
  path.parent.mkdir(exist_ok=True,parents=True)
  path.write_text(json.dumps(data))


def cli(*args,ok=True):
  proc = subprocess.run([sys.executable,'-B',*args],env=dict(os.environ,CUDA_VISIBLE_DEVICES=''),capture_output=True,text=True)
  assert (proc.returncode==0)==ok,proc.stderr+proc.stdout


def kernel(key):
  return dict(kernel_hash=key,valid=True,heuristic_us=10,method_best_us=5,method_wall_s=1,
    beam4_valid=True,beam4_best_us=4,beam4_wall_s=10,selected_replay=['x'],replay_legal_rate=.9,latent_beam_gpu_s=.03,
    timed=[dict(replay=['x'],valid=True,us=5),dict(replay=['y'],valid=True,us=11)])


def training(specs):
  rows = [dict(model=m,held_gpu=s,seed=i,split=split,aurc=.1,mae_2shot=.3,delta_2shot=-.2,
               **{'oracle_pct@4':90+(i-43)+(s or [0])[0]})
          for m in S['MODELS'] for i in range(42,45) for s in specs for split in ('val','test_ood')]
  return dict(results=rows,splits_sha256=SHA)


@pytest.fixture
def tree(tmp_path):
  folder = tmp_path/'runs/v3_p2'
  rows,refs = [],[]
  for mode in ('warm_daemon_cuda','cold_cpu_search'):
    for workload,dtype in [('llama_decode','bf16'),('resnet18_train','fp32')]:
      rows.append(dict(workload=workload,dtype=dtype,regime=mode,valid=True,allclose=True,
        warm_daemon_cold_s=19,end_to_end_cold_s=21,daemon_init_s=2,steady_ms_median=1,steady_ms_iqr=.02,
        stock=dict(steady_ms_median=2),selections=[kernel('foo')]))
      for name in ('tinygrad_beam0_stock','tinygrad_jepa_beam','tinygrad_beam4_stock','axis_zero_ast_k2','pytorch_compile_max_autotune'):
        refs.append(dict(a=mode,b=name,dtype=dtype,workload=workload,source='v3_phase1' if name.startswith('axis') else 'v22',
                         baseline_cold_s=38,baseline_step_ms=.5))
  write(folder/'whole_model_v3_fast.json',dict(rows=rows,crossovers=refs))
  write(folder/'whole_model_v3_fast_k1.json',dict(rows=rows[:1],crossovers=refs))
  write(folder/'cloud_receipt_vast_h100.json',dict(est_spend_usd=1.2,destroyed_verified=True,failure_detail=PRIVATE,api_key=BUCKET))
  write(folder/'cloud_receipt_runpod_amd_mi350x.json',dict(est_spend_usd=.1,smoke_ok=False,destroyed_verified=True))
  (folder/'runpod_supervisor.log').write_text('NoStock: requested GPU unavailable')
  doc = dict(kernels=[kernel('a')],checkpoint=PRIVATE)
  write(folder.parent/'v3/stage3_5060ti/search_bench_axis_zero_ast_k2.json',doc)
  for gpu in ('h100','nvidia_4090'):
    results = {p+'_smoke':dict(passed=True) for p in S['PATCHES']}
    write(folder/gpu/(gpu+'_p2_summary.json'),dict(complete=True,results=results))
    write(folder/gpu/'axis_zero_ast_k2.json',doc)
    write(folder/gpu/('beam4_cache_'+gpu+'.json'),dict(a=dict(valid=True,us=4,wall_s=10)))
    for p in ('stock',*S['PATCHES']): write(folder/gpu/(p+'.json'),dict(a=dict(valid=True,heuristic_us=2 if p=='stock' else 1)))
  for i,gpu in enumerate(('triton_5060ti','h100','nvidia_4090','colab_a100_triton','nvidia_a100','amd_mi350x')):
    spec = dict(kernel_hash='a',family='gemm')
    rows = [dict(spec=spec,gpu_spec=[i],valid=True,exec_us_median=t,max_temp_c=temp) for t,temp in [(1,80),(3,40),(9,81)]]
    write(folder/gpu/('triton/harvest.json' if i else 'harvest.json'),dict(rows=rows,splits_sha256=SHA))
    lines = []
    for n in range(4):
      results = {p:dict(valid=True,config={'x':1},wall_ms=1000 if p=='exhaustive' else 100+n,
                  oracle_pct=100 if p=='exhaustive' else 90+n if p.startswith('JEPA') else 80,
                  trials=[dict(config={'x':1},valid=True)]) for p in S['POLICIES']}
      if n==3: results['TritonLGBM.k4']['trials'][0]['clock_drift_mem_pct'] = 3.01
      lines.append(json.dumps(dict(spec=dict(spec,kernel_hash=str(n)),results=results)))
    (folder/(gpu+'/live.jsonl' if i else 'triton_5060ti_live.jsonl')).write_text('\n'.join(lines))
  write(folder/'triton_5060ti_models/train.json',training([None]))
  write(folder/'triton_logo/logo.json',training([[i] for i in range(6)]))
  return tmp_path


def scrub(text):
  for bad in ('/'+'home/', 'private_fixture','hf:'+'//','api_key','timestamp'):
    assert bad not in text
  if text.startswith(('{','<')): assert not S['BAD'].search(text)


def test_strict_and_scrub(tree):
  path = tree/'runs/v3_p2/v3_phase2_summary.json'
  cli(SUMMARY,'--root',tree,'--strict')
  cli(SUMMARY,'--root',tree,'--strict','--out',tree/'copy.json')
  assert path.read_bytes()==(tree/'copy.json').read_bytes()
  for file in (SUMMARY,FIGURES,path): scrub(file.read_text())
  d = json.loads(path.read_text())
  assert d['status']['splits_sha256_consistent'] and not d['status']['missing_required']
  rows = d['whole_model_coldstart_collapse']['rows']
  assert len(rows)==5 and rows[0]['below_20s'] and not rows[2]['below_20s']
  assert rows[0]['cold_speedup_vs_v3_p1']==rows[0]['speedup_vs_live_stock']==2
  assert rows[0]['crossovers']['tinygrad_jepa_beam']['n_star']==38000
  cloud = d['cloud_zero_ast_transfer']['h100']
  assert cloud['patches'][S['PATCHES'][0]]['geomean_speedup_vs_stock']==2
  assert cloud['methods']['axis_zero_ast_k2']['pct_of_beam4']==80
  audit = d['cloud_spend_audit']['runpod']
  assert audit['fail_fast_smoke'] and audit['out_of_stock'] and audit['all_destroyed_verified']
  corpus = d['triton_corpora']['colab_a100']
  assert corpus['n_valid']==2 and corpus['family_speed_spread']=={'gemm':3} and corpus['n_drift_rejected']==1
  assert d['triton_offline_5060ti']['val']['TritonJEPA']['oracle_pct@4']['mean']==90
  m = d['triton_logo']['macro']['test_ood']['TritonJEPA']['oracle_pct@4']
  assert m==pytest.approx(dict(mean=92.5,n=3,std=(2/3)**.5))
  live = d['triton_live_autotuner']['h100']
  assert live['policies']['TritonLGBM.k4']['wall_speedup_total']==pytest.approx(3000/303)
  pair = live['paired_vs']['JEPA.k4.0shot']['TritonLGBM.k4']
  assert pair['n_paired']==3 and pair['bootstrap_ci95']==[10,12] and pair['wilcoxon_p']==.25


def test_strict_errors(tree):
  cli(SUMMARY,'--root',tree/'absent','--strict',ok=False)
  folder = tree/'runs/v3_p2'
  p = folder/'triton_5060ti_models/train.json'
  write(p,dict(training([None]),splits_sha256='b'*64))
  cli(SUMMARY,'--root',tree,'--strict',ok=False)
  for value in (float('nan'),'tbd','pending'):
    write(p,dict(training([None]),unexpected=value))
    cli(SUMMARY,'--root',tree,'--strict',ok=False)
  assert not (folder/'v3_phase2_summary.json').exists()


def test_selected_and_top_level_rejections(tree):
  flags = [dict(reason='clock_drift'),dict(drift_rejected=True),dict(clock_drift_gfx_pct=3.1),
           dict(clock_drift_mem_pct=4),dict(max_temp_c=81),dict(valid=False)]
  rows = [kernel('good')]
  rows[0]['timed'][1].update(flags[2])
  for flag in flags:
    rows.append(dict(kernel(str(len(rows))),**flag))
    nested = kernel(str(len(rows)))
    nested['timed'][0].update(flag)
    rows.append(nested)
  rows.append(dict(kernel('invalid'),valid=False,drift_rejected=True))
  m = S['axis'](dict(kernels=rows),{})
  assert m['n_valid']==m['bad_cand_denominator']==m['total_wall_s']==1
  assert m['n_total']==14 and m['n_drift_rejected_timed']==6
  assert m['n_drift_rejected_selected']==10 and m['n_drift_rejected_invalidated']==1
  assert S['axis'](dict(kernels=rows),{'good':flags[2]})['pct_of_beam4'] is None
  folder = tree/'runs/v3_p2'
  doc = json.loads((folder/'whole_model_v3_fast.json').read_text())
  doc['rows'][0]['selections'][0]['timed'][0].update(flags[0])
  doc['rows'][1]['steady_clocks'] = dict(graphics_drift_pct=4)
  write(folder/'whole_model_v3_fast.json',doc)
  assert len(S['whole'](folder)['rows'])==3


def test_paired_hygiene(tree):
  path = tree/'runs/v3_p2/h100/live.jsonl'
  rows = [json.loads(line) for line in path.read_text().splitlines()]
  rows[0]['drift_rejected'] = True
  rows[1]['results']['exhaustive']['trials'][0]['reason'] = 'clock_drift'
  rows[2]['results']['JEPA.k4.0shot']['valid'] = False
  rows[3]['results']['JEPA.k4.0shot']['trials'].append(dict(config={'x':2},valid=False))
  path.write_text('\n'.join(map(json.dumps,rows)))
  report = S['live'](path)
  assert report['policies']['exhaustive']['n_valid']==2
  assert report['policies']['JEPA.k4.0shot']['n_valid']==1
  assert report['paired_vs']['JEPA.k4.0shot']['TritonLGBM.k4']['n_paired']==0
  assert not S['clean'](dict(clocks=[[1000,1000,60],[900,1000,65]]))
  assert not S['clean'](dict(clocks=[[1000,1000,81],[1000,1000,65]]))
  assert S['clean'](dict(clocks=[[1000,1000,80],[970,1000,65]]))


@pytest.mark.parametrize('logo',[False,True])
def test_figures(tree,logo):
  summary = tree/'summary.json'
  if not logo: (tree/'runs/v3_p2/triton_logo/logo.json').unlink()
  summary.write_text(S['dumps'](S['build_summary'](tree)))
  folder = tree/'figures'
  manifest = tree/'manifest.json'
  cli(FIGURES,'--summary',summary,'--out-dir',folder,'--manifest-out',manifest)
  m = json.loads(manifest.read_text())
  assert m['dpi']==240 and m['text_overlaps']==0
  checker = runpy.run_path(str(EVAL/'make_figures.py'))['svg_text_overlaps']
  assert [f['name'] for f in m['figures']]==['fig14_v3_p2_cross_gpu_and_coldstart','fig15_v3_p2_triton_jepa_transfer']
  for f in m['figures']:
    for ext in ('png','svg'):
      content = (folder/(f['name']+'.'+ext)).read_bytes()
      assert hashlib.sha256(content).hexdigest()==f[ext+'_sha256']
      if ext=='png': assert content.startswith(b'\x89PNG\r\n\x1a\n')
      else:
        svg = content.decode()
        scrub(svg)
        assert 'rotate(-90' in svg and svg.count('<text ')>20
        assert checker(svg,tol=0)==[]
