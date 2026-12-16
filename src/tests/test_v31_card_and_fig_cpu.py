"""Phase A report and publication figure, using only temporary CPU fixtures."""
import hashlib
import json
from pathlib import Path
import runpy
import struct
import subprocess
import sys

import pytest

EVAL = Path(__file__).resolve().parents[1]/'eval'


@pytest.fixture
def card(monkeypatch):
  monkeypatch.syspath_prepend(str(EVAL))
  import build_benchmarks
  return build_benchmarks


@pytest.fixture
def snapshot(tmp_path, card):
  # Exercise the actual summary schema, but publish just the sanitized snapshot.
  source = tmp_path/'source'
  summary = card.v31_summary
  runpy.run_path(str(Path(__file__).with_name('test_v31_summary_cpu.py')))['fixture'](source/'runs', summary)
  data = summary.build_summary(root=source)
  path = tmp_path/'runs/v31/v31_summary.json'
  path.parent.mkdir(parents=True)
  path.write_text(summary.dumps(data))
  return path


def test_v31_optional_and_live_precedence(tmp_path, card, monkeypatch):
  assert card.collect_v31(tmp_path) is None
  assert card.render_v31(None) == card.validate_v31(None) == []
  folder = tmp_path/'runs/v31/tinygrad'
  folder.mkdir(parents=True)
  assert card.collect_v31(tmp_path) is None
  (folder.parent/'v31_summary.json').write_text('{}')
  (folder/'search_bench_random_k2.json').touch()
  monkeypatch.setattr(card.v31_summary, 'build_summary', lambda root: {'root': root})
  assert card.collect_v31(tmp_path) == {'root': tmp_path}


def test_v31_card(tmp_path, snapshot, card):
  v = card.collect_v31(tmp_path)
  assert v == json.loads(snapshot.read_text())
  assert not card.validate_v31(v)
  md = '\n'.join(card.render_v31(v))
  assert md.encode() == '\n'.join(card.render_v31(card.collect_v31(tmp_path))).encode()
  assert not card.STRICT_BAD_TOKEN_RE.search(md)
  assert all(name in md for name in (*card.v31_summary.POLICIES, *card.v31_summary.BASELINES))
  for text in ('## 10. v3.1', 'AxisGraphJEPA K=4 vs `bo_k4`', 'SSL s42', 'Scratch s44', '3-seed mean ± SD',
               'SSL vs Scratch | 180', 'policy_auroc', 'H=8 token MSE', '18 (50.0%)', 'Wilcoxon p', '95% CI'):
    assert text in md
  assert md.count('`JEPA.k4.adaptive2shot` vs ') == 3
  v['status']['missing_required'].append('live.ssl_s42')
  v['ssl_vs_scratch']['live']['ssl']['per_seed']['42']['n_drift_rejected_selected'] = 1
  v['tinygrad']['methods']['random_k4']['n_drift_rejected_selected'] = 2
  assert len(card.validate_v31(v)) == 3


def test_fig16(tmp_path, snapshot):
  folder = tmp_path/'figures'
  manifest = tmp_path/'manifest.json'
  subprocess.run([sys.executable, str(EVAL/'make_v31_figures.py'), '--summary', str(snapshot), '--out-dir', str(folder),
                  '--manifest-out', str(manifest)], check=True)
  result = json.loads(manifest.read_text())
  assert result['dpi'] == 240 and result['text_overlaps'] == 0 and result['nonfinite'] is False
  figure, = result['figures']
  assert figure['name'] == 'fig16_v31_baselines_and_ssl'
  png = (folder/(figure['name']+'.png')).read_bytes()
  assert png.startswith(b'\x89PNG\r\n\x1a\n') and struct.unpack('>II', png[16:24]) == (17*240, 9*240)
  assert hashlib.sha256(png).hexdigest() == figure['png_sha256']
  svg = (folder/(figure['name']+'.svg')).read_text()
  assert hashlib.sha256(svg.encode()).hexdigest() == figure['svg_sha256']
  checker = runpy.run_path(str(EVAL/'make_figures.py'))
  assert checker['svg_text_overlaps'](svg, tol=0) == []
  assert not checker['svg_nonfinite'](svg)
  assert all(s in svg for s in ('SSL K=4', 'Scratch K=4', 'Adaptive selective', 'Wall gain', 'n=36'))
