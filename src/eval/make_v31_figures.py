# /// script
# requires-python = ">=3.12"
# dependencies = ["matplotlib==3.11.2", "resvg-py==0.5.0"]
# ///
"""Render figure 16 from the public Phase A summary, without reading raw runs."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import sys

if __name__ == '__main__' and not all(importlib.util.find_spec(m) for m in ('matplotlib', 'resvg_py')):
  os.execvp('uv', ['uv', 'run', '--python', sys.executable, '--script', __file__, *sys.argv[1:]])

if __package__:
  from .make_v3_p2_figures import style, make_figures, key, LAB, INK, BLUE, TEAL, AMBER, GREY
else:
  from make_v3_p2_figures import style, make_figures, key, LAB, INK, BLUE, TEAL, AMBER, GREY

from matplotlib.ticker import NullLocator
import numpy as np
import resvg_py

NAME = 'fig16_v31_baselines_and_ssl'
DPI = 240
PURPLE = '#8945a2'


def tinygrad(fig, data):
  ax = style.chart(fig, [.098, .37, .36, .44])
  ax.set_xscale('log')
  ax.set_xlabel('Wall time / BEAM=4 (%)   ·   log scale')
  ax.set_ylabel('Speed / BEAM=4 (%)')
  ax.axhline(100, ls=':', color=GREY, lw=1)
  methods = data['tinygrad']['methods']
  xs = []
  for col, (prefix, label, color) in enumerate([('axis_zero_ast', 'AxisGraphJEPA', BLUE),
                                               ('random', 'Random', GREY), ('bo', 'BO', AMBER)]):
    for j, (k, marker) in enumerate([(2, 'o'), (4, 's'), (8, 'D')]):
      name = f'{prefix}_k{k}' + ('_cal' if col == 0 and k > 2 else '')
      row = methods.get(name, {})
      x, y = row.get('wall_pct_of_beam4'), row.get('pct_of_beam4')
      if not x or y is None: continue
      xs.append(x)
      ax.scatter(x, y, marker=marker, s=110, facecolor=color, edgecolor='white', zorder=3)
      key(fig, .055+.155*col, .225-.046*j, f'{label} K={k}', color, marker)
  for i, (arm, label, color, marker) in enumerate([('ssl', 'SSL', TEAL, 'P'), ('scratch', 'Scratch', PURPLE, 'X')]):
    group = data['ssl_vs_scratch']['live'][arm]
    stats = group['aggregate']
    if not all(stats.get(k) for k in ('wall_pct_of_beam4', 'pct_of_beam4')): continue
    x, y = stats['wall_pct_of_beam4'], stats['pct_of_beam4']
    xs.extend(v for v in (x['mean']-x['std'], x['mean'], x['mean']+x['std']) if v > 0)
    ax.errorbar(x['mean'], y['mean'], xerr=x['std'], yerr=y['std'], color=color, marker=marker,
                mec='white', ms=13, capsize=4, lw=1.6, zorder=4)
    n = y.get('n', len(group.get('per_seed', {})))
    key(fig, .055+.205*i, .058, f'{label} K=4 cal  ·  {n}-seed mean ± SD', color, marker)
  if not xs: raise ValueError('No tinygrad points')
  lo, hi = min(xs), max(xs)
  if hi/lo < 1.5: lo, hi = lo/1.4, hi*1.4
  ticks = np.geomspace(lo, hi, 5)
  ax.set_xticks(ticks, [f'{x:.3g}' for x in ticks])
  ax.xaxis.set_minor_locator(NullLocator())
  ax.set_xlim(lo/(hi/lo)**.09, hi*(hi/lo)**.09)
  ax.margins(y=.12)


def triton(fig, policies):
  rows = [('random.k2', 'Random K=2', GREY), ('random.k4', 'Random K=4', GREY), ('random.k8', 'Random K=8', GREY),
          ('bo.k4', 'BO K=4', AMBER), ('bo.k8', 'BO K=8', AMBER),
          ('JEPA.k4.0shot', 'JEPA K=4 zero-shot', BLUE), ('JEPA.k4.2shot', 'JEPA K=4 legacy', BLUE),
          ('JEPA.k4.adaptive2shot', 'Adaptive K=4', TEAL), ('JEPA.k8.adaptive2shot', 'Adaptive K=8', TEAL),
          ('JEPA.selective.adaptive2shot', 'Adaptive selective', TEAL)]
  for x, title in [(.53, 'Policy'), (.673, 'Mean oracle recovery'), (.839, 'Oracle'), (.906, 'Wall gain')]:
    fig.text(x, .81, title, color=GREY, fontsize=10, weight='bold')
  ax = fig.add_axes([.673, .14, .15, .64], xlim=(0, max(100, *(v['mean_oracle_pct'] for v in policies.values()))),
                    ylim=(len(rows)-.5, -.5))
  ax.set_axis_off()
  for i, (name, label, color) in enumerate(rows):
    row = policies.get(name)
    if not row: continue
    y = .78 - (i+.5)*.64/len(rows)
    pct = row['mean_oracle_pct']
    ax.barh(i, 100, color=style.GRID, height=.53)
    ax.barh(i, pct, color=color, height=.53)
    fig.text(.53, y, label, color=color, va='center')
    fig.text(.839, y, f'{pct:.1f}%', va='center')
    fig.text(.906, y, f"{row['wall_speedup_total']:.2f}×", va='center')
  fig.text(.53, .083, 'Wall gain = exhaustive wall time / policy wall time.', fontsize=10, color=GREY)
  fig.text(.53, .045, 'Adaptive JEPA re-ranks candidates after timing two anchors.', fontsize=10, color=TEAL)


def fig16(data):
  policies = data['triton']['policies']
  ex = policies['exhaustive']
  n = ex.get('n_total', ex['n_valid'])
  fig = style.canvas(('A   |   Tinygrad equal-budget search', 'OOD kernels   /   Higher speed and lower wall time are better'),
                     ('B   |   Triton autotuning', f'OOD kernels (n={n})   /   Higher recovery and wall gain are better'), 9)
  tinygrad(fig, data)
  triton(fig, policies)
  return fig


def save(fig, folder):
  path = folder / (NAME+'.svg')
  fig.savefig(path, dpi=DPI, metadata={'Date': None})
  style.plt.close(fig)
  svg = re.sub(r'<text [^>]+>', style.attributes, path.read_text())
  clashes = make_figures.svg_text_overlaps(svg, tol=0) + style.svg_text_overlaps(svg)
  if clashes or make_figures.svg_nonfinite(svg): raise ValueError(f'Invalid SVG: {clashes}')
  path.write_text(svg)
  fonts = Path(style.mpl.get_data_path())/'fonts/ttf'
  png = resvg_py.svg_to_bytes(svg_string=svg, dpi=DPI, skip_system_fonts=True, font_dirs=[str(fonts)])
  path.with_suffix('.png').write_bytes(png)
  return dict(name=NAME, svg_sha256=hashlib.sha256(path.read_bytes()).hexdigest(), png_sha256=hashlib.sha256(png).hexdigest(),
              text_overlaps=0, nonfinite=False)


def main(argv=None):
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument('--summary', type=Path, default=LAB/'runs/v31/v31_summary.json')
  p.add_argument('--out-dir', type=Path, default=LAB.parent/'docs/figures')
  p.add_argument('--manifest-out', type=Path)
  args = p.parse_args(argv)
  data = json.loads(args.summary.read_text())
  args.out_dir.mkdir(parents=True, exist_ok=True)
  out = args.manifest_out or args.out_dir/'v31_figures_manifest.json'
  with style.mpl.rc_context({'svg.fonttype':'none', 'svg.hashsalt':'tiny-rsi-v31', 'font.family':'DejaVu Sans',
       'font.size':11, 'text.color':INK, 'axes.labelcolor':INK, 'axes.labelpad':10,
       'xtick.color':GREY, 'ytick.color':GREY, 'xtick.major.size':0, 'ytick.major.size':0,
       'xtick.major.pad':7, 'ytick.major.pad':7,
       **{'axes.spines.'+s:False for s in ('top','right','bottom','left')}}):
    figure = save(fig16(data), args.out_dir)
  manifest = dict(figures=[figure], dpi=DPI, matplotlib=style.mpl.__version__, resvg_py=resvg_py.__version__,
                  text_overlaps=0, nonfinite=False)
  out.parent.mkdir(parents=True, exist_ok=True)
  out.write_text(json.dumps(manifest, sort_keys=True, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__': main()
