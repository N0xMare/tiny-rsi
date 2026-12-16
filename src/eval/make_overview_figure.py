# /// script
# requires-python = ">=3.12"
# dependencies = ["matplotlib==3.11.2", "resvg-py==0.5.0"]
# ///
"""Render plain-English front-door overview figure (fig0_overview.{svg,png}) from audited run artifacts."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import struct
import sys

if __name__ == '__main__' and not all(importlib.util.find_spec(m) for m in ('matplotlib', 'resvg_py')):
  os.execvp('uv', ['uv', 'run', '--python', sys.executable, '--script', __file__, *sys.argv[1:]])

if __package__:
  from . import make_figures, make_v3_figures as style
else:
  import make_figures
  import make_v3_figures as style

from matplotlib.ticker import NullLocator
import numpy as np
import resvg_py

NAME = 'fig0_overview'
DPI = 240
LAB = Path(__file__).resolve().parents[1]
REPO = LAB.parent

INK = '#10243b'
TEAL = '#007d72'
TEAL_LIGHT = '#d7f3ef'
BLUE = '#2452b8'
PURPLE = '#6d28d9'
AMBER = '#c25e0a'
SLATE = '#5c6f87'
DARK_SLATE = '#33465c'
GREY = '#536782'
GRID = '#e3eaf2'

INPUT_PATHS = {
    'v3_summary': 'src/runs/v3/v3_consolidated_summary.json',
    'v3_p2_summary': 'src/runs/v3_p2/v3_phase2_summary.json',
    'beam4_cache': 'src/runs/phase2/search/beam4_cache_60.json',
    'beam16_oracle': 'src/runs/v3/beam16_oracle_60.json',
    'axis_k1': 'src/runs/v3/stage3_5060ti/search_bench_axis_zero_ast_k1.json',
    'axis_k2': 'src/runs/v3/stage3_5060ti/search_bench_axis_zero_ast_k2.json',
    'axis_sel': 'src/runs/v3/stage3_5060ti/search_bench_axis_zero_ast_sel_k2_k6.json',
    'axis_k4': 'src/runs/v3/stage3_5060ti/search_bench_axis_zero_ast_k4_cal.json',
    'axis_k8': 'src/runs/v3/stage3_5060ti/search_bench_axis_zero_ast_k8_cal.json',
    'b2_ab2_k4': 'src/runs/phase2/search_ab2/search_bench_supervised_ab2_encoder_k4_cal.json',
    'random_k4': 'src/runs/v31/tinygrad/search_bench_random_k4.json',
    'bo_k4': 'src/runs/v31/tinygrad/search_bench_bo_k4.json',
}


def sha256_file(path: Path) -> str:
  return hashlib.sha256(path.read_bytes()).hexdigest()


def gmean(values: list[float]) -> float:
  if not values or any(v <= 0 or not math.isfinite(v) for v in values):
    raise ValueError(f'Invalid positive values for geometric mean: {values[:5]}')
  return math.exp(sum(math.log(v) for v in values) / len(values))


def load_data(repo: Path) -> tuple[dict, list[dict]]:
  """Load and cross-check every metric programmatically from verified on-disk artifacts."""
  inputs = []
  docs = {}
  for key, rel_path in sorted(INPUT_PATHS.items(), key=lambda kv: kv[1]):
    path = repo / rel_path
    if not path.is_file():
      raise FileNotFoundError(f'Missing audited input: {rel_path}')
    inputs.append({'path': rel_path, 'sha256': sha256_file(path)})
    docs[key] = json.loads(path.read_text())

  # Panel A: Exact paired n=55 OOD cohort where both BEAM-4 and BEAM-16 succeeded cleanly.
  b4 = docs['beam4_cache']
  b16 = docs['beam16_oracle']
  paired_ids = sorted(
      {h for h, r in b4.items() if r.get('valid') is True}
      & {h for h, r in b16.items() if r.get('valid') is True}
  )
  if len(paired_ids) != 55:
    raise ValueError(f'Expected 55 paired OOD kernels, got {len(paired_ids)}')

  b4_wall = sum(b4[h]['wall_s'] for h in paired_ids)
  b4_gm = gmean([b4[h]['heuristic_us'] / b4[h]['us'] for h in paired_ids])
  b16_wall = sum(b16[h]['wall_s'] for h in paired_ids)
  b16_gm = gmean([b16[h]['heuristic_us'] / b16[h]['us'] for h in paired_ids])

  v3_methods = docs['v3_summary']['stage3_pareto_5060ti']['methods']
  if abs(b4_gm - v3_methods['beam4']['geomean_vs_heuristic']) > 1e-9:
    raise ValueError('Recomputed BEAM-4 geomean disagrees with v3_consolidated_summary.json')
  if abs(b16_gm - v3_methods['beam16']['geomean_vs_heuristic']) > 1e-9:
    raise ValueError('Recomputed BEAM-16 geomean disagrees with v3_consolidated_summary.json')

  def eval_search(doc_key: str, v3_key: str | None = None) -> dict:
    km = {r['kernel_hash']: r for r in docs[doc_key]['kernels']}
    speeds, walls = [], []
    for h in paired_ids:
      r = km[h]
      if r.get('valid') is not True:
        raise ValueError(f'{doc_key} invalid on paired kernel {h}')
      if r.get('n_drift_rejected_selected', 0) != 0:
        raise ValueError(f'{doc_key} had clock-drift selected timing on {h}')
      speeds.append(float(r['speedup_vs_heuristic']))
      walls.append(float(r['method_wall_s']))
    gm = gmean(speeds)
    wall_s = sum(walls)
    wall_pct = 100.0 * wall_s / b4_wall
    if v3_key is not None:
      ref = v3_methods[v3_key]
      if abs(gm - ref['geomean_vs_heuristic']) > 1e-9 or abs(wall_pct - ref['wall_pct_beam4']) > 1e-9:
        raise ValueError(f'Cross-check mismatch for {v3_key}')
    return {
        'n': len(paired_ids),
        'geomean_speedup': gm,
        'pct_of_beam4': 100.0 * gm / b4_gm,
        'wall_s': wall_s,
        'wall_pct_beam4': wall_pct,
    }

  panel_a = {
      'n_paired': len(paired_ids),
      'methods': {
          'jepa_k1': eval_search('axis_k1', 'axis_zero_ast_k1'),
          'jepa_k2': eval_search('axis_k2', 'axis_zero_ast_k2'),
          'jepa_adaptive': eval_search('axis_sel', 'axis_zero_ast_sel_k2_k6'),
          'jepa_k4': eval_search('axis_k4', 'axis_zero_ast_k4_cal'),
          'jepa_k8': eval_search('axis_k8', 'axis_zero_ast_k8_cal'),
          'b2_ab2_k4': eval_search('b2_ab2_k4'),
          'random_k4': eval_search('random_k4'),
          'bo_k4': eval_search('bo_k4'),
          'beam4': {
              'n': len(paired_ids),
              'geomean_speedup': b4_gm,
              'pct_of_beam4': 100.0,
              'wall_s': b4_wall,
              'wall_pct_beam4': 100.0,
          },
          'beam16': {
              'n': len(paired_ids),
              'geomean_speedup': b16_gm,
              'pct_of_beam4': 100.0 * b16_gm / b4_gm,
              'wall_s': b16_wall,
              'wall_pct_beam4': 100.0 * b16_wall / b4_wall,
          },
      },
  }

  # Panel B: Consistent BEAM=4-valid cohort across all 3 GPUs (matches fig14 & benchmarks.md).
  # Recompute RTX 5060 Ti on all n=58 BEAM=4-valid kernels and cross-check against v3_phase2_summary.json.
  b4_valid_ids = sorted(h for h, r in b4.items() if r.get('valid') is True)
  if len(b4_valid_ids) != 58:
    raise ValueError(f'Expected 58 BEAM=4-valid OOD kernels on RTX 5060 Ti, got {len(b4_valid_ids)}')

  m5060 = docs['v3_p2_summary']['zero_ast_5060ti']

  def eval_5060_b4_valid(doc_key: str, ref_key: str) -> tuple[float, float]:
    km = {r['kernel_hash']: r for r in docs[doc_key]['kernels']}
    ratios = [float(b4[h]['us']) / float(km[h]['method_best_us']) for h in b4_valid_ids]
    pct = 100.0 * gmean(ratios)
    wall_pct = 100.0 * sum(float(km[h]['method_wall_s']) for h in b4_valid_ids) / sum(
        float(b4[h]['wall_s']) for h in b4_valid_ids
    )
    ref = m5060[ref_key]
    if abs(pct - ref['pct_of_beam4']) > 1e-9 or abs(wall_pct - ref['wall_pct_of_beam4']) > 1e-9:
      raise ValueError(f'RTX 5060 Ti n=58 cross-check mismatch for {ref_key}')
    return pct, wall_pct

  k4_5060_pct, k4_5060_wall = eval_5060_b4_valid('axis_k4', 'axis_zero_ast_k4_cal')
  sel_5060_pct, sel_5060_wall = eval_5060_b4_valid('axis_sel', 'axis_zero_ast_sel_k2_k6')

  m4090 = docs['v3_p2_summary']['cloud_zero_ast_transfer']['nvidia_4090']['methods']
  mh100 = docs['v3_p2_summary']['cloud_zero_ast_transfer']['h100']['methods']

  panel_b = [
      {
          'key': 'rtx_5060ti',
          'label': 'RTX 5060 Ti',
          'scope': f'trained GPU · sm_120 · n={len(b4_valid_ids)}',
          'n_beam4_valid': len(b4_valid_ids),
          'k4_pct_beam4': k4_5060_pct,
          'k4_wall_pct': k4_5060_wall,
          'sel_pct_beam4': sel_5060_pct,
          'sel_wall_pct': sel_5060_wall,
      },
      {
          'key': 'rtx_4090',
          'label': 'RTX 4090',
          'scope': f"zero-shot · sm_89 · n={int(m4090['axis_zero_ast_k4_cal']['n_beam4_valid'])}",
          'n_beam4_valid': int(m4090['axis_zero_ast_k4_cal']['n_beam4_valid']),
          'k4_pct_beam4': float(m4090['axis_zero_ast_k4_cal']['pct_of_beam4']),
          'k4_wall_pct': float(m4090['axis_zero_ast_k4_cal']['wall_pct_of_beam4']),
          'sel_pct_beam4': float(m4090['axis_zero_ast_sel_k2_k6']['pct_of_beam4']),
          'sel_wall_pct': float(m4090['axis_zero_ast_sel_k2_k6']['wall_pct_of_beam4']),
      },
      {
          'key': 'h100_sxm5',
          'label': 'H100 SXM5',
          'scope': f"zero-shot · sm_90 · n={int(mh100['axis_zero_ast_k4_cal']['n_beam4_valid'])}",
          'n_beam4_valid': int(mh100['axis_zero_ast_k4_cal']['n_beam4_valid']),
          'k4_pct_beam4': float(mh100['axis_zero_ast_k4_cal']['pct_of_beam4']),
          'k4_wall_pct': float(mh100['axis_zero_ast_k4_cal']['wall_pct_of_beam4']),
          'sel_pct_beam4': float(mh100['axis_zero_ast_sel_k2_k6']['pct_of_beam4']),
          'sel_wall_pct': float(mh100['axis_zero_ast_sel_k2_k6']['wall_pct_of_beam4']),
      },
  ]

  for row in panel_b:
    for field in ('k4_pct_beam4', 'k4_wall_pct', 'sel_pct_beam4', 'sel_wall_pct'):
      if not math.isfinite(row[field]) or row[field] <= 0:
        raise ValueError(f'Non-finite Panel B field {field}: {row}')

  return {'panel_a': panel_a, 'panel_b': panel_b}, inputs


def draw_panel_a(fig, panel_a: dict) -> None:
  m = panel_a['methods']
  ax = style.chart(fig, [0.064, 0.165, 0.432, 0.640], grid='y')
  ax.set_xscale('log')
  ax.grid(axis='x', color=GRID, linewidth=0.7, linestyle='-', zorder=0)

  ax.set_xlim(1.65, 360.0)
  ax.set_ylim(0.95, 3.98)

  ticks_x = [2, 5, 10, 25, 100, 250]
  ax.set_xticks(ticks_x, [f'{t}%' for t in ticks_x])
  ax.xaxis.set_minor_locator(NullLocator())
  ticks_y = [1.0, 1.5, 2.0, 2.5, 3.0, 3.5]
  ax.set_yticks(ticks_y, [f'{t:.1f}×' for t in ticks_y])
  ax.set_xlabel('Search Time (% of tinygrad BEAM=4)  ·  log scale', fontsize=10.6, labelpad=9)
  ax.set_ylabel('Geomean Speedup vs. Stock tinygrad', fontsize=10.6, labelpad=9)

  # Reference baselines
  b4_y = m['beam4']['geomean_speedup']
  ax.axhline(1.0, color='#94a3b8', lw=1.1, ls='-', zorder=1)
  ax.axhline(b4_y, color=DARK_SLATE, lw=1.0, ls=':', alpha=0.65, zorder=1)
  ax.text(1.80, 1.05, 'Stock tinygrad heuristic (1.00×)', fontsize=8.6, color=GREY, va='bottom', ha='left')
  ax.text(345.0, b4_y - 0.06, 'BEAM=4 parity (3.04×)', fontsize=8.4, color=DARK_SLATE, va='top', ha='right')

  # Schedule-JEPA Pareto frontier (non-dominated points)
  front_keys = ['jepa_k1', 'jepa_adaptive', 'jepa_k4', 'jepa_k8']
  fx = [m[k]['wall_pct_beam4'] for k in front_keys]
  fy = [m[k]['geomean_speedup'] for k in front_keys]
  ax.plot(fx, fy, color=TEAL, lw=2.3, ls='-', alpha=0.88, zorder=2)

  # Subtle shaded sweet-spot region highlighting Schedule-JEPA efficiency
  ax.axvspan(1.65, 8.8, ymin=(2.58 - 0.95) / (3.98 - 0.95), ymax=(3.60 - 0.95) / (3.98 - 0.95),
             color=TEAL_LIGHT, alpha=0.40, zorder=0)

  # Plot markers: (facecolor, edgecolor, marker, size, zorder)
  styles = {
      'jepa_k1': (TEAL, 'white', 'v', 135, 4),
      'jepa_k2': ('white', TEAL, 'o', 95, 4),
      'jepa_adaptive': (TEAL, 'white', '^', 160, 5),
      'jepa_k4': (TEAL, 'white', 'o', 160, 5),
      'jepa_k8': (TEAL, 'white', 'D', 150, 5),
      'b2_ab2_k4': (PURPLE, 'white', 's', 135, 4),
      'random_k4': (SLATE, 'white', 's', 115, 3),
      'bo_k4': (AMBER, 'white', 's', 115, 3),
      'beam4': (DARK_SLATE, 'white', 'P', 150, 3),
      'beam16': (INK, 'white', '*', 225, 3),
  }
  for k, (fc, ec, marker, size, z) in styles.items():
    ax.scatter(
        m[k]['wall_pct_beam4'],
        m[k]['geomean_speedup'],
        s=size,
        marker=marker,
        facecolor=fc,
        edgecolor=ec,
        linewidth=1.5 if fc == 'white' else 1.1,
        zorder=z,
    )

  # Direct plain-English annotations with crisp, non-overlapping positions
  def callout(key: str, title: str, tx: float, ty: float, ha: str, color: str,
              bold: bool = False, sub_dy: float = 0.13, connect: bool = True,
              conn_tx: float | None = None, conn_y_off: float = -0.02, fs: float = 9.0) -> None:
    px = m[key]['wall_pct_beam4']
    py = m[key]['geomean_speedup']
    detail = f"{py:.2f}×  ·  {px:.1f}% time" if px < 50 else f"{py:.2f}×  ·  {px:.0f}% time"
    if connect:
      cx = conn_tx if conn_tx is not None else tx * (0.94 if ha == 'left' else 1.06 if ha == 'right' else 1.0)
      ax.plot([px, cx], [py, ty + conn_y_off],
              color=color, lw=0.95, alpha=0.55, zorder=2)
    ax.text(tx, ty, title, fontsize=fs, weight='bold' if bold else 'normal',
            color=color, ha=ha, va='center', zorder=5)
    ax.text(tx, ty - sub_dy, detail, fontsize=fs - 0.8, color=GREY, ha=ha, va='center', zorder=5)

  callout('jepa_k8', 'Schedule-JEPA (K=8)', 10.2, 3.68, 'left', TEAL, bold=True)
  callout('jepa_k4', 'Schedule-JEPA (K=4)', 10.2, 3.33, 'left', TEAL, bold=True)
  callout('jepa_adaptive', 'Schedule-JEPA (adapt. 2–6)', 4.5, 2.54, 'left', TEAL, bold=True, conn_y_off=0.04)
  callout('jepa_k2', 'Schedule-JEPA (K=2)', 4.5, 2.24, 'left', TEAL, bold=False, conn_y_off=0.04, fs=8.5)
  callout('jepa_k1', 'Schedule-JEPA (K=1)', 1.76, 1.96, 'left', TEAL, bold=False, conn_tx=2.15, conn_y_off=0.09, fs=8.5)
  callout('b2_ab2_k4', 'Supervised B2_AB2 (K=4)*', 31.0, 2.84, 'center', PURPLE, bold=True, conn_tx=27.5, conn_y_off=0.08)
  callout('random_k4', 'Random (K=4)', 6.6, 1.40, 'center', SLATE, connect=False)
  callout('bo_k4', 'BO GP-EI (K=4)', 16.5, 1.82, 'left', AMBER, connect=False)
  callout('beam4', 'tinygrad BEAM=4', 100.0, 2.52, 'center', DARK_SLATE, bold=True, conn_tx=100.0, conn_y_off=0.09)
  callout('beam16', 'tinygrad BEAM=16 (16-beam ref.)', 225.0, 3.74, 'right', INK, bold=True)

  # Direction cue in top-left open space
  ax.text(1.80, 3.88, 'Better: faster kernels ↑, less search time ←',
          fontsize=8.8, weight='bold', color=TEAL, ha='left', va='center')

  fig.text(
      0.045,
      0.042,
      f"RTX 5060 Ti · n={panel_a['n_paired']} paired OOD (BEAM=4 ∩ BEAM=16 valid, 0 drift). *B2_AB2 uses v1 serial-compile / CPU harness.",
      fontsize=8.4,
      color=GREY,
  )


def draw_panel_b(fig, panel_b: list[dict]) -> None:
  ax = style.chart(fig, [0.652, 0.165, 0.305, 0.595], grid='x')
  max_x = 160.0

  ax.set_xlim(0.0, max_x)
  ax.set_ylim(len(panel_b) - 0.35, -0.60)
  ax.set_xticks([0, 25, 50, 75, 100], ['0%', '25%', '50%', '75%', '100%'])
  ax.set_yticks([])
  ax.set_xlabel('Kernel Speed Achieved (% of tinygrad BEAM=4)', fontsize=10.6, labelpad=9)

  # 100% BEAM=4 parity dashed reference line
  ax.axvline(100.0, color=DARK_SLATE, lw=1.1, ls='--', alpha=0.65, zorder=2)
  ax.text(101.8, -0.49, 'BEAM=4 (100%)', fontsize=8.5, color=DARK_SLATE, ha='left', va='center')

  # Clean inline legend above Panel B bars
  fig.text(0.652, 0.796, '■  Schedule-JEPA (K=4, cal.)', fontsize=9.1, weight='bold', color=TEAL, ha='left', va='center')
  fig.text(0.822, 0.796, '■  Schedule-JEPA (adapt. 2–6)', fontsize=9.1, weight='bold', color=BLUE, ha='left', va='center')

  bar_h = 0.28
  halo = {'facecolor': 'white', 'edgecolor': 'none', 'pad': 1.6}
  for i, row in enumerate(panel_b):
    y_k4 = i - 0.16
    y_sel = i + 0.16
    ax.barh(y_k4, row['k4_pct_beam4'], color=TEAL, height=bar_h, zorder=3)
    ax.barh(y_sel, row['sel_pct_beam4'], color=BLUE, height=bar_h, zorder=3)
    ax.text(
        row['k4_pct_beam4'] + 2.5,
        y_k4,
        f"{row['k4_pct_beam4']:.1f}% ({row['k4_wall_pct']:.1f}% time)",
        fontsize=8.9,
        weight='bold',
        color=TEAL,
        va='center',
        ha='left',
        bbox=halo,
        zorder=4,
    )
    ax.text(
        row['sel_pct_beam4'] + 2.5,
        y_sel,
        f"{row['sel_pct_beam4']:.1f}% ({row['sel_wall_pct']:.1f}% time)",
        fontsize=8.9,
        weight='bold',
        color=BLUE,
        va='center',
        ha='left',
        bbox=halo,
        zorder=4,
    )

  # Two-line crisp GPU labels on the left of Panel B in figure coordinates
  ax_pos = ax.get_position()
  ymin, ymax = ax.get_ylim()
  for i, row in enumerate(panel_b):
    frac = (i - ymin) / (ymax - ymin)
    fy = ax_pos.y0 + frac * ax_pos.height
    fig.text(0.642, fy + 0.017, row['label'], fontsize=9.8, weight='bold',
             color=INK, ha='right', va='center')
    fig.text(0.642, fy - 0.017, row['scope'], fontsize=8.3, color=GREY, ha='right', va='center')

  fig.text(
      0.530,
      0.042,
      'Consistent BEAM=4-valid cohort per GPU (matches fig14); adapt. 2–6 uncal., 0 target retraining, 0 drift.',
      fontsize=8.4,
      color=GREY,
  )


def build_figure(data: dict):
  fig = style.canvas(
      ('A   |   Kernel Speed vs. Search Time',
       'tinygrad OOD kernels (RTX 5060 Ti, n=55 paired)   ·   15×–37× faster search than BEAM=4'),
      ('B   |   Zero-Shot Cross-GPU Search Transfer',
       'Same sm_120 weights on unseen GPUs   ·   BEAM=4-valid cohort (n=58 / 55 / 58)'),
      height=7.5,
  )
  draw_panel_a(fig, data['panel_a'])
  draw_panel_b(fig, data['panel_b'])
  return fig


def save_outputs(fig, out_dir: Path) -> dict:
  svg_path = out_dir / f'{NAME}.svg'
  png_path = out_dir / f'{NAME}.png'
  fig.savefig(svg_path, dpi=DPI, metadata={'Date': None})
  style.plt.close(fig)

  svg = re.sub(r'<text [^>]+>', style.attributes, svg_path.read_text())
  clashes = make_figures.svg_text_overlaps(svg, tol=0) + style.svg_text_overlaps(svg)
  nonfinite = make_figures.svg_nonfinite(svg)
  if clashes or nonfinite:
    raise ValueError(f'{NAME} failed SVG validation: overlaps={clashes[:10]}, nonfinite={nonfinite}')
  svg_path.write_text(svg)

  fonts = Path(style.mpl.get_data_path()) / 'fonts/ttf'
  png_bytes = resvg_py.svg_to_bytes(svg_string=svg, dpi=DPI, skip_system_fonts=True, font_dirs=[str(fonts)])
  png_path.write_bytes(png_bytes)

  png_width, png_height = struct.unpack('>II', png_bytes[16:24])
  return {
      'svg_path': svg_path,
      'png_path': png_path,
      'svg_sha256': hashlib.sha256(svg_path.read_bytes()).hexdigest(),
      'png_sha256': hashlib.sha256(png_bytes).hexdigest(),
      'png_width': int(png_width),
      'png_height': int(png_height),
      'text_overlaps': 0,
      'nonfinite': False,
  }


def update_manifest(manifest_path: Path, entry: dict) -> None:
  manifest = json.loads(manifest_path.read_text())
  existing = [f for f in manifest['figures'] if f.get('figure') != entry['figure']]
  manifest['figures'] = [entry, *existing]
  manifest_path.write_text(json.dumps(manifest, indent=1, allow_nan=False) + '\n')


def main(argv=None) -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('--repo', type=Path, default=REPO)
  parser.add_argument('--out-dir', type=Path, default=REPO / 'docs/figures')
  parser.add_argument('--update-manifest', action='store_true',
                      help='Upsert fig0_overview entry at index 0 of docs/figures/figures_manifest.json')
  args = parser.parse_args(argv)

  data, inputs = load_data(args.repo)
  args.out_dir.mkdir(parents=True, exist_ok=True)
  with style.mpl.rc_context({
      'svg.fonttype': 'none',
      'svg.hashsalt': 'tiny-rsi-overview',
      'font.family': 'DejaVu Sans',
      'font.size': 10.5,
      'text.color': INK,
      'axes.labelcolor': INK,
      'axes.labelpad': 9,
      'xtick.color': GREY,
      'ytick.color': GREY,
      'xtick.major.size': 0,
      'ytick.major.size': 0,
      'xtick.major.pad': 7,
      'ytick.major.pad': 7,
      'axes.spines.top': False,
      'axes.spines.right': False,
      'axes.spines.bottom': False,
      'axes.spines.left': False,
  }):
    result = save_outputs(build_figure(data), args.out_dir)

  entry = {
      'figure': f'{NAME}.svg',
      'title': 'Overview: Schedule-JEPA search efficiency (RTX 5060 Ti, n=55 paired OOD) and zero-shot cross-GPU search transfer (BEAM=4-valid cohort: RTX 5060 Ti n=58, RTX 4090 n=55, H100 SXM5 n=58)',
      'path': f'docs/figures/{NAME}.svg',
      'status': 'generated',
      'svg_sha256': result['svg_sha256'],
      'inputs': inputs,
      'source': 'src/eval/make_overview_figure.py',
      'key_numbers': data,
      'optional_inputs_awaited': [],
      'text_overlaps': 0,
      'nonfinite': False,
      'png': {
          'status': 'generated',
          'path': f'docs/figures/{NAME}.png',
          'sha256': result['png_sha256'],
          'width': result['png_width'],
          'height': result['png_height'],
          'dpi': DPI,
          'renderer': f'resvg {resvg_py.__version__}',
      },
  }
  if args.update_manifest:
    update_manifest(args.out_dir / 'figures_manifest.json', entry)

  print(json.dumps({
      'figure': entry['figure'],
      'svg_sha256': result['svg_sha256'],
      'png_sha256': result['png_sha256'],
      'text_overlaps': 0,
      'nonfinite': False,
  }, indent=2))


if __name__ == '__main__':
  main()
