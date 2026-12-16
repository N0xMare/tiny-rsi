# /// script
# requires-python = ">=3.12"
# dependencies = ["matplotlib==3.11.2"]
# ///
"""Render Phase 2 publication figures from the sanitized summary alone."""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
from pathlib import Path
import sys

if __name__=='__main__' and not importlib.util.find_spec('matplotlib'):
  os.execvp('uv',['uv','run','--python',sys.executable,'--script',__file__,*sys.argv[1:]])

if __package__:
  from . import make_v3_figures as style, make_figures
else:
  import make_v3_figures as style, make_figures

from matplotlib.ticker import FuncFormatter, NullFormatter
import numpy as np

LAB = Path(__file__).resolve().parents[1]
INK, BLUE, TEAL, AMBER, GREY = style.INK, style.BLUE, style.TEAL, style.AMBER, style.GREY
COLORS = (BLUE,TEAL,AMBER,'#8945a2','#cb4261','#5a7515')
GPUS = {'rtx_5060ti':('RTX 5060 Ti','sm_120'),'h100':('H100 SXM5','sm_90'),'nvidia_4090':('RTX 4090','sm_89'),
        'colab_a100':('Colab A100','sm_80'),'nvidia_a100':('A100','sm_80'),'amd_mi350x':('MI350X','gfx950')}
MODELS = {'TritonJEPA':'Triton-JEPA','TritonSupervisedMLP':'Supervised MLP','TritonHeteroNLL':'HeteroNLL','TritonLGBM':'LightGBM'}
AXIS = {'axis_zero_ast_k1':'K=1','axis_zero_ast_k2':'K=2','axis_pure_zero_ast_k2':'Pure K=2',
        'axis_zero_ast_sel_k2_k6':'Selective 2→6','axis_zero_ast_k4_cal':'K=4 calibrated','axis_zero_ast_k8_cal':'K=8 calibrated'}
LIVE = {'JEPA.k2.0shot':'JEPA K=2','JEPA.k4.0shot':'JEPA K=4','JEPA.selective.2shot':'JEPA sel. 2-shot',
        'TritonHeteroNLL.k4':'HeteroNLL K=4','TritonSupervisedMLP.k4':'Supervised MLP','TritonLGBM.k4':'LightGBM',
        'torch.default':'torch.default','torch.max-autotune':'torch.max-autotune','exhaustive':'Exhaustive'}


def ordered(data):
  return sorted(data,key=lambda k:list(GPUS).index(k) if k in GPUS else len(GPUS))


def key(fig,x,y,name,color,marker='s'):
  fig.add_artist(style.plt.Line2D([x],[y],transform=fig.transFigure,color=color,marker=marker,ms=8))
  fig.text(x+.012,y,name,va='center',fontsize=9.4)


def pareto(fig,data,axis=False):
  labels = AXIS if axis else LIVE
  markers = ('o','s','D','^','v','P','X','h','*')
  ax = style.chart(fig,[.098,.364,.359,.431])
  ax.set_xscale('log')
  ax.set_xlabel('Wall time / BEAM=4 (%)  ·  log scale' if axis else 'Autotune wall speedup vs exhaustive (×)  ·  log scale')
  ax.set_ylabel('Speed / BEAM=4 (%)' if axis else 'Exhaustive Triton oracle (%)')
  ax.axhline(100,ls=':',color=GREY,lw=1)
  coords = []
  for i,gpu in enumerate(ordered(data)):
    name,arch = GPUS.get(gpu,(gpu[:13],''))
    color = COLORS[i%len(COLORS)]
    key(fig,.059+.141*(i%3),.23-.043*(i//3),name+'  '+arch,color)
    points = []
    for j,policy in enumerate(labels):
      m = data[gpu].get(policy,{})
      x = m.get('wall_pct_of_beam4' if axis else 'wall_speedup_total')
      y = m.get('pct_of_beam4' if axis else 'mean_oracle_pct')
      if not x or y is None: continue
      coords.append(x)
      points.append((x,y))
      ax.scatter(x,y,marker=markers[j],s=115,facecolor=color,edgecolor='white',lw=.85,zorder=3,alpha=.9)
    # Lower wall fraction wins in Fig. 14, higher speedup wins in Fig. 15.
    frontier = []
    for x,y in sorted(points,key=lambda p:(p[0] if axis else -p[0],-p[1])):
      if not frontier or y>frontier[-1][1]: frontier.append((x,y))
    if len(frontier)>1: ax.step(*zip(*frontier),where='post',color=color,alpha=.45,lw=1.2)
  # Fixed log-space tick count avoids dense decade labels for narrow ranges.
  lo,hi = (min(coords),max(coords)) if coords else (1,10)
  if hi/lo<1.5: lo,hi = lo/1.4,hi*1.4
  ax.set_xlim(lo/(hi/lo)**.08,hi*(hi/lo)**.08)
  ax.set_xticks(np.geomspace(lo,hi,5))
  ax.xaxis.set_major_formatter(FuncFormatter(lambda x,pos:f'{x:.3g}'))
  ax.xaxis.set_minor_formatter(NullFormatter())
  ax.tick_params(which='minor',length=0)
  for j,name in enumerate(labels.values()):
    key(fig,.059+.141*(j%3),.134-.042*(j//3),name,INK,markers[j])


def cold_panel(fig,rows):
  progression = [('tinygrad_beam4_stock','BEAM=4'),('tinygrad_jepa_beam','v2.2 JEPA'),('axis_zero_ast_k2','v3 P1'),
                 ('cold_cpu_search','v3 P2 · cold CPU'),('warm_daemon_cuda','v3 P2 · warm daemon'),
                 ('pytorch_compile_max_autotune','torch.compile · max')]
  for i,(workload,dtype) in enumerate([('llama_decode','bf16'),('resnet18_train','fp32')]):
    top = .797-.395*i
    fig.text(.53,top,f'{workload}   /   {dtype}',weight='bold',fontsize=12)
    fig.text(.809,top,'Cold (s)',color=GREY,fontsize=10)
    fig.text(.888,top,'Step (ms)',color=GREY,fontsize=10)
    values = {}
    for r in rows:
      if (r['workload'],r['dtype'],r['top_k'])!=(workload,dtype,2): continue
      values[r['regime']] = (r['cold_s'],r['steady_ms_median'])
      for k,v in r['crossovers'].items(): values[k] = (v['cold_s'],v['steady_ms'])
    limit = max([v[0] for v in values.values()] or [1])
    ax = fig.add_axes([.657,top-.315,.138,.29],xlim=(0,limit),ylim=(5.5,-.5))
    ax.set_axis_off()
    for j,(k,label) in enumerate(progression):
      y = top-.025-(j+.5)*.29/6
      col = TEAL if j in (3,4) else AMBER if j==5 else BLUE
      fig.text(.53,y,label,fontsize=10,va='center',color=col)
      if k in values:
        cold,step = values[k]
        ax.barh(j,cold,color=col,height=.59)
        fig.text(.809,y,f'{cold:,.2f}',va='center',fontsize=10)
        fig.text(.888,y,f'{step:.4f}',va='center',fontsize=10)
      else: fig.text(.809,y,'—',va='center',color=GREY)
  fig.text(.53,.033,'Dash: no matching dtype measurement.  Warm daemon excludes one-time initialization.',color=GREY,fontsize=9)


def fig14(d):
  fig = style.canvas(('A   |   AxisGraphJEPA Zero-AST transfer','Lower wall time and higher speed are better   /   Paired kernels'),
                     ('B   |   Whole-model cold start','Time to first step   /   Separate scales by workload   /   Phase 2 K=2'),9)
  data = {g:v['methods'] for g,v in d['cloud_zero_ast_transfer'].items()}
  if d.get('zero_ast_5060ti'): data['rtx_5060ti'] = d['zero_ast_5060ti']
  pareto(fig,data,True)
  cold_panel(fig,(d.get('whole_model_coldstart_collapse') or {}).get('rows',[]))
  return fig


def bars(fig,data,metric,rect,title):
  ax = style.chart(fig,rect)
  groups = ordered(data)
  for j,model in enumerate(MODELS):
    for i,gpu in enumerate(groups):
      m = data[gpu].get(model,{}).get(metric,{})
      if m.get('mean') is None: continue
      ax.bar(i+(j-1.5)*.205,m['mean'],width=.18,color=COLORS[j],yerr=m.get('std'),capsize=2,ecolor=INK)
  ax.set_ylabel(title)
  ax.set_xticks(range(len(groups)),[GPUS.get(k,(k[:12],))[0] for k in groups],fontsize=9 if len(groups)<6 else 8)
  ax.set_ylim(bottom=0)
  ax.margins(y=.12)


def fig15(d):
  logo = d.get('triton_logo')
  right = ('B   |   Leave-one-GPU-out transfer','Held-out architecture   /   OOD test   /   Three-seed mean ± SD') if logo else (
           'B   |   Live K=4 transfer','Mean oracle recovery by GPU   /   JEPA zero-shot and baselines')
  fig = style.canvas(('A   |   Live PyTorch / Triton autotuning','RTX 5060 Ti OOD   /   Other architectures: cross-GPU transfer'),right,9)
  live = {g:r['policies'] for g,r in d['triton_live_autotuner'].items()}
  pareto(fig,live)
  if logo:
    folds = {g:v['test_ood'] for g,v in logo.items() if g!='macro'}
    bars(fig,folds,'oracle_pct@4',[.592,.56,.362,.24],'Oracle @4 (%)  ↑')
    bars(fig,folds,'aurc',[.592,.204,.362,.24],'AURC  ↓')
  else:
    policies = ('JEPA.k4.0shot','TritonSupervisedMLP.k4','TritonHeteroNLL.k4','TritonLGBM.k4')
    groups = {g:{m:{'live':dict(mean=v.get(k,{}).get('mean_oracle_pct'))} for m,k in zip(MODELS,policies)} for g,v in live.items()}
    bars(fig,groups,'live',[.592,.204,.362,.596],'Live oracle (%)  ↑')
  for j,name in enumerate(MODELS.values()): key(fig,.61+.18*(j%2),.105-.045*(j//2),name,COLORS[j])
  return fig


def main(argv=None):
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument('--summary',type=Path,default=LAB/'runs/v3_p2/v3_phase2_summary.json')
  p.add_argument('--out-dir',type=Path,default=LAB.parent/'docs/figures')
  p.add_argument('--manifest-out',type=Path)
  a = p.parse_args(argv)
  data = json.loads(a.summary.read_text())
  a.out_dir.mkdir(parents=True,exist_ok=True)
  out = a.manifest_out or a.out_dir/'v3_p2_figures_manifest.json'
  with style.mpl.rc_context({'svg.fonttype':'none','svg.hashsalt':'tiny-rsi-v3-p2','font.family':'DejaVu Sans',
       'font.size':11,'text.color':INK,'axes.labelcolor':INK,'axes.labelpad':10,
       'xtick.color':GREY,'ytick.color':GREY,'xtick.major.size':0,'ytick.major.size':0,
       'xtick.major.pad':7,'ytick.major.pad':7,'legend.frameon':False,
       **{'axes.spines.'+s:False for s in ('top','right','bottom','left')}}):
    figures = [style.save(fig14(data),a.out_dir,'fig14_v3_p2_cross_gpu_and_coldstart'),
               style.save(fig15(data),a.out_dir,'fig15_v3_p2_triton_jepa_transfer')]
  for f in figures:
    svg = (a.out_dir/(f['name']+'.svg')).read_text()
    clashes = make_figures.svg_text_overlaps(svg,tol=0)
    if clashes or make_figures.svg_nonfinite(svg): raise ValueError(f'Invalid SVG: {clashes}')
  out.parent.mkdir(parents=True,exist_ok=True)
  out.write_text(json.dumps(dict(figures=figures,dpi=240,matplotlib=style.mpl.__version__,text_overlaps=0),
                            sort_keys=True,indent=2,allow_nan=False)+'\n')


if __name__=='__main__': main()
