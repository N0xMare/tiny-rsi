# /// script
# requires-python = ">=3.12"
# dependencies = ["matplotlib==3.11.2"]
# ///
"""Render v3 figures from the public summary only (uv run --script or lab Python)."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import itertools
import json
import math
import os
from pathlib import Path
import re
import sys
import xml.etree.ElementTree as ET

# Keep the optional plotting stack out of the lab lockfile and the target environment.
if __name__ == '__main__' and not importlib.util.find_spec('matplotlib'):
  os.execvp('uv', ['uv','run','--python',sys.executable,'--script',__file__,*sys.argv[1:]])

import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.textpath import TextToPath
from matplotlib.ticker import MaxNLocator, FuncFormatter
import numpy as np

LAB = Path(__file__).resolve().parents[1]
INK, BLUE, TEAL, AMBER, GREY, GRID = '#10243b','#2452b8','#007d72','#bf600f','#536782','#e1e8ef'
NAMES = {'beam16':'BEAM=16','beam4':'BEAM=4','b2_ens5':'B2 ensemble','b2_hetero':'B2 hetero',
         'v22_jepa':'v2.2 JEPA','v2b':'V2-B'}
SHORT = {'fused_rmsnorm_silu':'RMSNorm + SiLU','fused_swiglu_mlp':'SwiGLU MLP','gqa_causal_attn':'Causal GQA',
         'fused_layernorm_residual_dropout':'LayerNorm + residual','moe_router_topk_gemm':'MoE router GEMM',
         'irregular_strided_softmax':'Strided softmax','int8_weight_only_dequant_gemv':'INT8 GEMV',
         'depthwise_sep_conv_fused':'Depthwise conv.'}


def svg_text_overlaps(svg):
  """Check the emitted SVG's editable text nodes in viewBox coordinates, including rotated labels."""
  boxes = []
  metrics = TextToPath()
  root = ET.fromstring(svg)
  for node in root.iter('{http://www.w3.org/2000/svg}text'):
    text = node.text
    size = float(node.attrib['font-size'])
    weight = 'bold' if 'font-weight: 700' in node.get('style','') else 'normal'
    font = FontProperties(family='DejaVu Sans', size=size, weight=weight)
    width, height, descent = metrics.get_text_width_height_descent(text, font, False)
    x,y = (float(node.attrib[a]) for a in ('x','y'))
    left = x-width*{'start':0,'middle':.5,'end':1}[node.attrib['text-anchor']]
    xs,ys = [left,left+width],[y-max(.8*size,height-descent), y+max(.22*size,descent)]
    corners = np.array(list(itertools.product(xs,ys)))
    if tr := node.get('transform'):
      rotate = re.fullmatch(r'rotate\(([^)]+)\)', tr)
      if not rotate: raise ValueError('unhandled SVG transform: '+tr)
      angle,cx,cy = map(float,rotate[1].split())
      c,s = math.cos(math.radians(angle)),math.sin(math.radians(angle))
      corners = (corners-[cx,cy]) @ [[c,s],[-s,c]] + [cx,cy]
    boxes.append((corners.min(0),corners.max(0),text))
  if not boxes: raise ValueError('SVG has no editable text')
  return [(a,b) for (lo,hi,a),(p,q,b) in itertools.combinations(boxes,2) if np.all(np.minimum(hi,q)>np.maximum(lo,p))]


def attributes(match):
  # Mirror CSS in presentation attributes for the repo's standalone SVG checker too.
  tag = match[0]
  size = re.search(r'font-size: ([.\d]+)px',tag)[1]
  anchor = re.search(r'text-anchor: (\w+)',tag)[1]
  return f'<text font-size="{size}" text-anchor="{anchor}" '+tag[6:]


def save(fig, folder, name):
  result = {'name':name}
  for ext in ('svg','png'):
    path = folder/(name+'.'+ext)
    fig.savefig(path,dpi=240,metadata={'Date':None} if ext=='svg' else {})
    if ext=='svg':
      svg = re.sub(r'<text [^>]+>',attributes,path.read_text())
      clashes = svg_text_overlaps(svg)
      if clashes: raise AssertionError(f'{name}: overlapping SVG labels {clashes}')
      result['text_overlaps'] = len(clashes)
      path.write_text(svg)
    result[ext+'_sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
  plt.close(fig)
  return result


def canvas(left,right,height=8.4):
  fig = plt.figure(figsize=(17,height))
  for x,(title,sub) in zip((.045,.53),(left,right)):
    fig.text(x,.931,title,fontsize=16,weight='bold')
    fig.text(x,.888,sub,fontsize=11,color=GREY)
    fig.add_artist(plt.Line2D([x,x+.423],[.863,.863],transform=fig.transFigure,color=GRID))
  return fig


def chart(fig,rect,grid='y'):
  ax = fig.add_axes(rect)
  ax.grid(axis=grid,color=GRID,linewidth=.8)
  ax.set_axisbelow(True)
  axis = ax.yaxis if grid=='y' else ax.xaxis
  axis.set_major_locator(MaxNLocator(5))
  axis.set_major_formatter(FuncFormatter(lambda x,pos:f'{x:.5g}'))
  return ax


def method_name(name):
  if name in NAMES: return NAMES[name]
  compact = re.sub(r'_+', ' ', name.replace('axis_','').replace('zero_ast','').strip('_')).upper()
  return compact[:18] if compact.startswith('V3') else 'v3 '+compact[:15]


def fig12(summary):
  data = summary['stage3_pareto_5060ti']
  methods = data['methods']
  search = [k for k in methods if k in ('v22_jepa','v2b') or k not in NAMES]
  historical = data.get('v2b_full_run')
  subtitle = 'Paired seconds per kernel'
  if historical: subtitle += f"   /   Full V2-B (n={historical['n']}): {historical['ast_pct']:.1f}% Python AST"
  whole = (summary['stage3_whole_model_coldstart'] or {}).get('rows',[])
  fig = canvas(('A   |   AxisGraphJEPA Zero-AST frontier',
                f"RTX 5060 Ti   /   {data['n_paired']} paired kernels   /   Target: ≤5% of BEAM=4 time and ≥95% speed"),
               ('B   |   Where search time goes',subtitle),
               max(8.4,1.22*len(search)+2.4))
  ax = chart(fig,[.098,.32,.366,.485])
  xs = {k: math.log10(m['total_wall_s']) for k,m in methods.items()}
  ys = {k: m['pct_of_beam16_oracle'] for k,m in methods.items()}
  bound = xs['beam4']+math.log10(.05)
  left,right = min(bound-.25,min(xs.values())-.16),max(xs.values())+.16
  top = max(100,max(ys.values()))
  bottom = min(95,min(ys.values()))
  pad = (top-bottom)*.1
  ax.fill_between([left,bound],95,top+pad,color='#c6eee1')
  ax.axhline(95,ls=':',color=TEAL,lw=1)
  ax.axvline(bound,ls=':',color=TEAL,lw=1)
  ax.set(xlim=(left,right),ylim=(bottom-pad,top+pad),xlabel='log10(Wall-clock search time, s)',
         ylabel='% of asymptotic BEAM=16 oracle speed')
  front = data['frontier']
  ax.step([xs[k] for k in front],[ys[k] for k in front],where='post',color=INK,lw=1.6)
  for i,k in enumerate(methods):
    color = (GREY if k.startswith('beam') else AMBER if k.startswith('b2') else BLUE) if k in NAMES else TEAL
    marker = ('o','s','D','^','v','P','X','h','*','p','<','>')[i%12]
    ax.scatter(xs[k],ys[k],s=116,marker=marker,color=color,edgecolor='white',label=method_name(k),zorder=3)
  ax.legend(loc='upper center',bbox_to_anchor=(.49,-.28),ncols=3,fontsize=9.5,columnspacing=1.2,handletextpad=.3,labelspacing=1)
  ax = chart(fig,[.636,.59,.311,.202],'x')
  y = np.arange(len(search))
  base = np.zeros(len(y))
  total = np.array([methods[k]['total_wall_s']/data['n_paired'] for k in search])
  for field,title,col in [('mean_ast_s','Python AST',AMBER),('mean_infer_s','Inference',TEAL),
                          ('mean_compile_s','Compile + time',BLUE),(None,'Other','#b6c5d9')]:
    widths = np.array([methods[k][field] or 0 for k in search]) if field else np.maximum(0,total-base)
    ax.barh(y,widths,left=base,color=col,label=title,height=.55)
    base += widths
  ax.set_xlim(0,max(base)*1.4)
  ax.set_yticks(y,[method_name(k) for k in search],fontsize=9)
  ax.invert_yaxis()
  for i,k in enumerate(search):
    ast = methods[k]['mean_ast_s']
    if ast is not None: ax.text(base[i]+max(base)*.025,i,f'{100*ast/total[i]:.1f}% AST',va='center',fontsize=9)
  ax.legend(loc='upper center',bbox_to_anchor=(.38,-.23),ncols=4,fontsize=9.5,handlelength=1.3,columnspacing=1.5)
  fig.text(.53,.41,'Cold start   /   seconds to first step',weight='bold',fontsize=13)
  if whole:
    ax = chart(fig,[.636,.143,.311,.218],'x')
    old = [r['comparisons'].get('tinygrad_jepa_beam',{}).get('cold_s',np.nan) for r in whole]
    new = [r['cold_s'] for r in whole]
    y = np.arange(len(new))
    ax.barh(y-.17,old,height=.30,color=BLUE,label='v2.2 JEPA')
    ax.barh(y+.17,new,height=.30,color=TEAL,label='v3 AxisGraphJEPA')
    ax.axvline(20,color=AMBER,ls='--',label='20 s target')
    ax.set_yticks(y,[r['workload'].replace('_',' ')[:19] for r in whole],fontsize=10)
    finite_vals = [v for v in (*new, *old) if v is not None and math.isfinite(v)]
    limit = max(20, *finite_vals) if finite_vals else 20
    ax.set_xlim(0,limit*1.34)
    ax.invert_yaxis()
    for i,r in enumerate(whole):
      ratio = r['cold_collapse_ratio']
      note = f'  /  {ratio:.1f}×' if ratio else ''
      ax.text(new[i]+.02*limit,i+.17,f'{new[i]:.1f} s'+note,va='center',fontsize=9,
              bbox=dict(facecolor='white',edgecolor='none',pad=.6))
    ax.legend(loc='upper center',bbox_to_anchor=(.4,-.22),ncols=3,fontsize=10)
  else: fig.text(.53,.29,'Awaiting valid whole-model measurements',color=GREY)
  return fig


def fig13(summary):
  axis = summary['stage2_axis_jepa']
  rows = summary['stage4_triton_pilot']['rows']
  fig = canvas(('A   |   Open-loop fidelity and policy','AxisGraphJEPA   /   Fine-tuned SSL seed mean ± SD vs scratch'),
               ('B   |   PyTorch / Triton max-autotune','RTX 5060 Ti   /   Speedup and break-even vs compile default'),max(8.4,.38*len(rows)+2.7))
  ax = chart(fig,[.096,.536,.363,.259])
  for split,tag,n in [('ssl_val','SSL val',8),('test_ood','OOD',4)]:
    if not axis[split]: continue
    mse = axis[split]['token_mse']
    for key,title,color in [('mean','SSL',TEAL),('scratch','Scratch',BLUE)]:
      x = np.arange(1,n+1)
      y = np.array([mse[str(h)][key] for h in x],dtype=float)
      if not np.isfinite(y).any(): continue
      ax.plot(x,y,'o-' if n==8 else 's--',color=color,label=f'{title} · {tag}',lw=2)
      if key=='mean':
        sd = np.array([mse[str(h)]['std'] for h in x],dtype=float)
        ax.fill_between(x,y-sd,y+sd,color=color,alpha=.14)
  ax.set_xticks(range(1,9),[f'H={i}' for i in range(1,9)])
  ax.set_ylabel('Token MSE')
  ax.legend(loc='upper center',bbox_to_anchor=(.5,-.16),ncols=4,fontsize=9,columnspacing=1.1,handlelength=1.6)
  pol_split = 'test_ood' if any((axis.get('test_ood') or {}).get(k,{}).get('mean') is not None for k in ('policy_auroc','policy_recall_at_16','policy_recall_at_24')) else 'ssl_val'
  pol_label = 'OOD test' if pol_split == 'test_ood' else 'Held-out SSL val (237 kernels)'
  fig.text(.045,.365,f'Legal-action policy   /   {pol_label}',weight='bold',fontsize=13)
  ax = chart(fig,[.096,.122,.363,.198])
  policy = axis.get(pol_split) or {}
  metrics = [policy.get(k,dict(mean=None,scratch=None,n=0)) for k in ('policy_auroc','policy_recall_at_16','policy_recall_at_24')]
  for key,off,color in [('mean',-.17,TEAL),('scratch',.17,BLUE)]:
    for i,m in enumerate(metrics):
      value = m[key]
      if value is None: continue
      sd = m['std'] if key=='mean' else 0
      ax.bar(i+off,value,width=.3,color=color,yerr=sd,capsize=4,ecolor=INK)
      ax.text(i+off,value+sd+.055,f'{value:.3f}',ha='center',fontsize=9)
  ax.set(ylim=(0,1.35),xlim=(-.55,2.55),yticks=[0,.5,1])
  ax.set_xticks(range(3),['AUROC','Recall@16','Recall@24'])
  if not any(m['n'] or m['scratch'] is not None for m in metrics): fig.text(.095,.05,'Enumerated legal-action metrics unavailable',color=GREY)
  # Aligned horizontal charts keep both dtypes legible, even at equal speedups.
  y = np.arange(len(rows))
  for xpos,title in [(.53,'Workload'),(.708,'Cold (s)'),(.818,'Speedup'),(.928,'N*')]:
    fig.text(xpos,.798,title,weight='bold')
  for xpos,field,col in [(.708,'cold_s',BLUE),(.818,'speedup',TEAL)]:
    ax = fig.add_axes([xpos,.134,.095,.644])
    vals = [r['modes'].get('compile_max_autotune',{}).get(field) if field=='cold_s' else r.get(field) for r in rows]
    limit = max(1,*(v or 0 for v in vals))
    ax.set(xlim=(0,1.88*limit),ylim=(len(y)-.5,-.5))
    ax.set_axis_off()
    if field=='speedup': ax.axvline(1,ls=':',color=GREY,zorder=0)
    for i,v in enumerate(vals):
      if v is None: continue
      ax.barh(i,v,height=.47,color=col if field=='cold_s' or v>=1 else AMBER)
      ax.text(v+.05*limit,i,f'{v:.3g}'+('×' if field=='speedup' else ''),va='center',fontsize=9,
              bbox=dict(facecolor='white',edgecolor='none',pad=.6))
  for i,r in enumerate(rows):
    pos = .778-(i+.5)*.644/len(rows)
    text = SHORT.get(r['kernel'],r['kernel'].replace('_',' ')[:20])
    fig.text(.53,pos,text+'  ·  '+r['dtype'],va='center',fontsize=10)
    n = r.get('first_step')
    fig.text(.928,pos,'—' if n is None else f'{n:,}' if n<1000000 else f'{n:.2g}',va='center',fontsize=10)
  fig.text(.53,.062,'N* = first step to repay extra cold time.  Dash: no steady gain or incomplete pair.',color=GREY,fontsize=10)
  return fig


def main(argv=None):
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument('--summary',type=Path,default=LAB/'runs/v3/v3_consolidated_summary.json')
  p.add_argument('--out-dir',type=Path,default=LAB.parent/'docs/figures')
  p.add_argument('--manifest-out',type=Path)
  a = p.parse_args(argv)
  data = json.loads(a.summary.read_text())
  a.out_dir.mkdir(parents=True,exist_ok=True)
  out = a.manifest_out or a.out_dir/'v3_figures_manifest.json'
  with mpl.rc_context({'svg.fonttype':'none','svg.hashsalt':'tiny-rsi-v3','font.family':'DejaVu Sans',
                       'font.size':11,'text.color':INK,'axes.labelcolor':INK,'axes.labelpad':10,
                       'xtick.color':GREY,'ytick.color':GREY,'xtick.major.size':0,'ytick.major.size':0,
                       'xtick.major.pad':7,'ytick.major.pad':7,'legend.frameon':False,
                       **{'axes.spines.'+s:False for s in ('top','right','bottom','left')}}):
    figures = [save(fig12(data),a.out_dir,'fig12_v3_asymptotic_pareto'),
               save(fig13(data),a.out_dir,'fig13_v3_axis_ablation_and_triton')]
  out.parent.mkdir(parents=True,exist_ok=True)
  out.write_text(json.dumps(dict(figures=figures,dpi=240,matplotlib=mpl.__version__,
                 text_overlaps=sum(f['text_overlaps'] for f in figures)),indent=1,sort_keys=True)+'\n')


if __name__=='__main__': main()
