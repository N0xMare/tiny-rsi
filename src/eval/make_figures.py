"""Data-driven publication SVG figures for tiny-rsi (stdlib + numpy only; no matplotlib/PIL).

Every bar, point, error bar, label and annotation is computed from verified JSON artifacts on disk; nothing numeric is
hard-coded. Optional (pending) v2 inputs are picked up automatically the moment they land; when absent the figure is
either rendered from the available verified data or skipped with status "pending_data" in figures_manifest.json.

  src/.venv/bin/python src/eval/make_figures.py [--out docs/figures]

Outputs (docs/figures/): fig1_cross_gpu_transfer.svg, fig2_track_c_sample_efficiency.svg, fig3_selective_jepa_pareto.svg,
fig4_multistep_and_logo.svg (pending until V2-B/V2-C summaries exist), fig5_tier2_rsi_compounding.svg,
v2.1: fig6_causal_ablation_2gpu.svg, fig7_uncertainty_ensemble_horizon.svg, fig8_real_model_e2e_and_rsi_closure.svg (data via eval/v21_summary.py),
v2.2: fig9_v22_h1_3seed_and_cheap_uncertainty.svg, fig10_v22_roofline_and_crossover.svg (data via eval/v22_summary.py),
*.png copies when `resvg` is on PATH, figures_manifest.json.
SVGs are byte-deterministic for fixed inputs (no timestamps inside the SVG).
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import math
import re
import statistics
import sys
import time
from pathlib import Path
from xml.sax.saxutils import escape

import numpy as np

REPO = Path(__file__).resolve().parents[2]
LAB = REPO / "src"
RUNS = LAB / "runs"
OUT_DEFAULT = REPO / "docs" / "figures"

# ------------------------------------------------------------------------------------------------ style (no data here)
FONT = "Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif"
C = {"jepa": "#1d4ed8", "sel": "#0f766e", "b2": "#d97706", "beam": "#64748b", "bad": "#dc2626", "grid": "#e5e7eb",
     "axis": "#9ca3af", "text": "#111827", "sub": "#4b5563", "muted": "#6b7280", "bg": "#ffffff",
     "ssl_ft": "#0f766e", "scratch": "#1d4ed8", "probe": "#7c3aed", "b2s": "#d97706", "sky": "#0ea5e9", "pink": "#db2777"}
BAD_THRESH = 0.90  # fig1 panel B definition: candidate < 0.90x heuristic or failed (invalid / no timing)
WORKLOAD_LABEL = {"llama_block_fwd": "Llama fwd", "llama_block_fwd_bwd": "Llama fwd+bwd", "whisper_block_fwd": "Whisper fwd",
                  "resnet_block_fwd": "ResNet fwd", "moe_block_fwd": "MoE fwd"}
WORKLOAD_ORDER = list(WORKLOAD_LABEL)


# ------------------------------------------------------------------------------------------------ provenance helpers
def sha256_file(p: Path) -> str:
  h = hashlib.sha256()
  with open(p, "rb") as f:
    for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
  return h.hexdigest()


def rel(p) -> str:
  p = Path(p).resolve()
  try: return str(p.relative_to(REPO))
  except ValueError: return str(p)


class Inputs:
  """Tracks every JSON a figure reads (path + sha256) so the manifest lets an auditor verify zero drift."""
  def __init__(self): self.files: dict[str, str] = {}
  def load(self, p: Path):
    p = Path(p); d = json.loads(p.read_text()); self.files[rel(p)] = sha256_file(p); return d
  def listing(self): return [{"path": k, "sha256": v} for k, v in sorted(self.files.items())]


def finite(x) -> bool:
  return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def gmean(xs):
  xs = [float(x) for x in xs if finite(x) and x > 0]
  return math.exp(sum(map(math.log, xs)) / len(xs)) if xs else None


def mean_std(xs):
  xs = [float(x) for x in xs if finite(x)]
  if not xs: return None, None
  return float(np.mean(xs)), (float(np.std(xs, ddof=1)) if len(xs) > 1 else 0.0)


def fmt_x(v, nd=2): return f"{v:.{nd}f}\u00d7"
def fmt_pct(v, nd=1): return f"{v:.{nd}f}%"


# ------------------------------------------------------------------------------------------------ minimal SVG toolkit
def _n(x) -> str:
  x = float(x)
  if not math.isfinite(x): raise ValueError("non-finite coordinate in SVG")
  s = f"{x:.2f}".rstrip("0").rstrip(".")
  return "0" if s in ("-0", "") else s


def text_w(s: str, size: float) -> float:
  """Conservative sans-serif width estimate (used only for layout / collision avoidance)."""
  w = 0.0
  for ch in s:
    w += 0.33 if ch in "il.,:;|!'1 ()[]" else (0.85 if ch in "MW@%m\u00d7" else (0.66 if ch.isupper() else 0.56))
  return w * size


class SVG:
  def __init__(self, w: int, h: int, title: str, desc: str = ""):
    self.w, self.h, self.el = w, h, []
    self.title, self.desc = title, desc
    self.defs: list[str] = []

  def rect(self, x, y, w, h, fill, stroke=None, sw=1.0, rx=0, opacity=None, dash=None):
    if w < 0: x, w = x + w, -w
    if h < 0: y, h = y + h, -h
    a = f'<rect x="{_n(x)}" y="{_n(y)}" width="{_n(w)}" height="{_n(h)}" fill="{fill}"'
    if rx: a += f' rx="{_n(rx)}"'
    if stroke: a += f' stroke="{stroke}" stroke-width="{_n(sw)}"'
    if opacity is not None: a += f' fill-opacity="{_n(opacity)}"'
    if dash: a += f' stroke-dasharray="{dash}"'
    self.el.append(a + "/>")

  def line(self, x1, y1, x2, y2, stroke, sw=1.0, dash=None, cap=None):
    a = f'<line x1="{_n(x1)}" y1="{_n(y1)}" x2="{_n(x2)}" y2="{_n(y2)}" stroke="{stroke}" stroke-width="{_n(sw)}"'
    if dash: a += f' stroke-dasharray="{dash}"'
    if cap: a += f' stroke-linecap="{cap}"'
    self.el.append(a + "/>")

  def path(self, pts, stroke, sw=1.8, fill="none", dash=None, close=False, opacity=None):
    if not pts: return
    d = "M" + " L".join(f"{_n(x)} {_n(y)}" for x, y in pts) + (" Z" if close else "")
    a = f'<path d="{d}" fill="{fill}" stroke="{stroke}" stroke-width="{_n(sw)}" stroke-linejoin="round"'
    if dash: a += f' stroke-dasharray="{dash}"'
    if opacity is not None: a += f' fill-opacity="{_n(opacity)}"'
    self.el.append(a + "/>")

  def marker(self, x, y, kind, color, r=6.0, stroke="#ffffff", sw=1.4):
    if kind == "circle":
      self.el.append(f'<circle cx="{_n(x)}" cy="{_n(y)}" r="{_n(r)}" fill="{color}" stroke="{stroke}" stroke-width="{_n(sw)}"/>')
      return
    if kind == "square": pts = [(x - r * .88, y - r * .88), (x + r * .88, y - r * .88), (x + r * .88, y + r * .88), (x - r * .88, y + r * .88)]
    elif kind == "diamond": pts = [(x, y - r * 1.2), (x + r * 1.2, y), (x, y + r * 1.2), (x - r * 1.2, y)]
    elif kind == "triangle": pts = [(x, y - r * 1.15), (x + r * 1.1, y + r * .8), (x - r * 1.1, y + r * .8)]
    elif kind == "star":
      pts = [(x + (r * 1.3 if i % 2 == 0 else r * .55) * math.sin(i * math.pi / 5), y - (r * 1.3 if i % 2 == 0 else r * .55) * math.cos(i * math.pi / 5)) for i in range(10)]
    else: raise ValueError(kind)
    self.path(pts, stroke, sw=sw, fill=color, close=True)

  def text(self, x, y, s, size=12, fill=None, anchor="start", weight=400, rotate=None, italic=False, family=None):
    a = f'<text x="{_n(x)}" y="{_n(y)}" font-size="{_n(size)}" fill="{fill or C["text"]}"'
    if anchor != "start": a += f' text-anchor="{anchor}"'
    if weight != 400: a += f' font-weight="{weight}"'
    if italic: a += ' font-style="italic"'
    if family: a += f' font-family="{family}"'
    if rotate is not None: a += f' transform="rotate({_n(rotate)} {_n(x)} {_n(y)})"'
    self.el.append(a + f">{escape(str(s))}</text>")

  def hatch(self, pid, color):
    self.defs.append(f'<pattern id="{pid}" patternUnits="userSpaceOnUse" width="6" height="6" patternTransform="rotate(45)">'
                     f'<rect width="6" height="6" fill="#ffffff"/><line x1="0" y1="0" x2="0" y2="6" stroke="{color}" stroke-width="3"/></pattern>')
    return f"url(#{pid})"

  def render(self) -> str:
    head = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.w}" height="{self.h}" viewBox="0 0 {self.w} {self.h}" '
            f'role="img" aria-labelledby="t d" font-family="{escape(FONT, {chr(34): "&quot;"})}">')
    parts = [head, f'<title id="t">{escape(self.title)}</title>', f'<desc id="d">{escape(self.desc)}</desc>']
    if self.defs: parts.append("<defs>" + "".join(self.defs) + "</defs>")
    parts.append(f'<rect x="0" y="0" width="{self.w}" height="{self.h}" fill="{C["bg"]}"/>')
    parts += self.el
    parts.append("</svg>")
    return "\n".join(parts) + "\n"


def nice_ticks(lo, hi, n=5):
  if not (finite(lo) and finite(hi)) or hi <= lo: hi = lo + 1.0
  raw = (hi - lo) / max(1, n)
  mag = 10 ** math.floor(math.log10(raw))
  step = next(m * mag for m in (1, 2, 2.5, 5, 10) if m * mag >= raw)
  t0 = math.floor(lo / step + 1e-9) * step
  ticks, t = [], t0
  while True:
    ticks.append(round(t, 10))
    if t >= hi - step * 1e-6: break
    t += step
  return ticks


def tick_fmt(ticks, suffix=""):
  """formatter with just enough decimals to keep every tick label distinct"""
  for nd in range(0, 5):
    labs = [f"{t:.{nd}f}" for t in ticks]
    if len(set(labs)) == len(labs) and all(abs(float(l) - t) < 1e-9 for l, t in zip(labs, ticks)): break
  return lambda t: f"{t:.{nd}f}{suffix}"


def log_ticks(lo, hi, maxn=9):
  cand = [0.05, 0.1, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.25, 1.5, 2, 2.5, 3, 4, 5, 7, 10, 15, 20, 30, 50, 100]
  t = [c for c in cand if lo <= c <= hi]
  gap = (math.log(hi) - math.log(lo)) / 13.0  # min log spacing so tick labels never collide
  keep = [1.0] if 1.0 in t else []
  for c in sorted(t, key=lambda c: abs(math.log(c))):
    if all(abs(math.log(c) - math.log(k)) >= gap for k in keep): keep.append(c)
  t = sorted(set(keep))
  while len(t) > maxn:
    keep = [c for i, c in enumerate(t) if i % 2 == 0 or c == 1.0]
    if len(keep) == len(t): break
    t = keep
  return t


class Axis:
  def __init__(self, svg: SVG, x, y, w, h, ylo, yhi, ylog=False, xlo=0.0, xhi=1.0, xlog=False):
    self.s, self.x, self.y, self.w, self.h = svg, x, y, w, h
    self.ylo, self.yhi, self.ylog, self.xlo, self.xhi, self.xlog = ylo, yhi, ylog, xlo, xhi, xlog

  def Y(self, v):
    if self.ylog: f = (math.log(v) - math.log(self.ylo)) / (math.log(self.yhi) - math.log(self.ylo))
    else: f = (v - self.ylo) / (self.yhi - self.ylo)
    return self.y + self.h * (1 - f)

  def X(self, v):
    if self.xlog: f = (math.log(v) - math.log(self.xlo)) / (math.log(self.xhi) - math.log(self.xlo))
    else: f = (v - self.xlo) / (self.xhi - self.xlo)
    return self.x + self.w * f

  def ygrid(self, ticks, fmt, label=None, size=11):
    for t in ticks:
      yy = self.Y(t)
      self.s.line(self.x, yy, self.x + self.w, yy, C["grid"], 1)
      self.s.text(self.x - 7, yy + 4, fmt(t), size=size, fill=C["sub"], anchor="end")
    if label: self.s.text(self.x - 48, self.y + self.h / 2, label, size=12, fill=C["sub"], anchor="middle", rotate=-90, weight=500)

  def xgrid(self, ticks, fmt, label=None, size=11):
    for t in ticks:
      xx = self.X(t)
      self.s.line(xx, self.y, xx, self.y + self.h, C["grid"], 1)
      self.s.text(xx, self.y + self.h + 16, fmt(t), size=size, fill=C["sub"], anchor="middle")
    if label: self.s.text(self.x + self.w / 2, self.y + self.h + 36, label, size=12, fill=C["sub"], anchor="middle", weight=500)

  def frame(self):
    self.s.line(self.x, self.y + self.h, self.x + self.w, self.y + self.h, C["axis"], 1.2)
    self.s.line(self.x, self.y, self.x, self.y + self.h, C["axis"], 1.2)


def header(s: SVG, title: str, subtitle_lines: list[str], x=28, y=36):
  s.text(x, y, title, size=20, weight=700)
  for i, ln in enumerate(subtitle_lines): s.text(x, y + 22 + 17 * i, ln, size=12.5, fill=C["sub"])
  return y + 22 + 17 * len(subtitle_lines)


def panel_title(s: SVG, x, y, letter, title, sub=None):
  s.text(x, y, f"{letter}", size=15, weight=800, fill=C["text"])
  s.text(x + 20, y, title, size=14.5, weight=650)
  if sub: s.text(x + 20, y + 17, sub, size=11.5, fill=C["muted"])


def legend(s: SVG, x, y, items, size=12, max_w=None, gap=22):
  """items: (label, color, kind) kind in bar|line|dash|circle|square|diamond|triangle|star|hatch:<fill>. Wraps at max_w."""
  cx, cy = x, y
  for label, color, kind in items:
    w = 22 + text_w(label, size) + gap
    if max_w and cx > x and cx + w - x > max_w: cx, cy = x, cy + size + 9
    if kind == "bar": s.rect(cx, cy - size + 2, 14, size - 1, color, rx=2)
    elif kind.startswith("hatch:"): s.rect(cx, cy - size + 2, 14, size - 1, kind.split(":", 1)[1], stroke=color, sw=1.2, rx=2)
    elif kind in ("line", "dash"): s.line(cx, cy - size / 2 + 2, cx + 16, cy - size / 2 + 2, color, 2.4, dash="5 3" if kind == "dash" else None)
    elif kind == "outline": s.rect(cx, cy - size + 2, 14, size - 1, "#ffffff", stroke=color, sw=2, rx=2)
    else: s.marker(cx + 7, cy - size / 2 + 2, kind, color, r=5)
    s.text(cx + 21, cy, label, size=size, fill=C["text"])
    cx += w
  return cy


def write_svg(svg: SVG, path: Path) -> str:
  txt = svg.render()
  path.parent.mkdir(parents=True, exist_ok=True)
  path.write_text(txt)
  return hashlib.sha256(txt.encode()).hexdigest()


# ================================================================================================ FIG 1 cross-GPU transfer
HW_TARGETS = [  # (key, search dir, gate/audit json (optional for CUDA; REQUIRED for Metal), fallback label)
  ("rtx5060ti", RUNS / "phase2" / "search_ab2", None, "GeForce RTX 5060 Ti", "sm_120"),
  ("l4", RUNS / "phase3" / "l4", RUNS / "phase3" / "l4_gate3_audit.json", "NVIDIA L4", "sm_89"),
  ("a100", RUNS / "phase3" / "a100", RUNS / "phase3" / "a100_gate3_audit.json", "NVIDIA A100", "sm_80"),
  ("apple_m1_max_metal", RUNS / "v2" / "metal_transfer", RUNS / "v2" / "metal_transfer" / "metal_transfer_audit.json", "Apple M1 Max", "METAL"),
]
J_TAG, B_TAG = "jepa_ab2_encoder_k4_cal", "supervised_ab2_encoder_k4_cal"


def search_by_kernel(inp: Inputs, p: Path) -> dict:
  return {k["kernel_hash"]: k for k in inp.load(p).get("kernels", []) if k.get("heuristic_us")}


def method_stats(recs: list[dict], thresh=BAD_THRESH) -> dict:
  cands = [(r, c) for r in recs for c in (r.get("timed") or [])]
  def bad(r, c, t): return (not c.get("valid")) or (not c.get("us")) or r["heuristic_us"] / c["us"] < t
  b4 = [r for r in recs if r.get("beam4_valid") and r.get("beam4_best_us")]
  sw = sum(r.get("method_wall_s") or 0.0 for r in recs); bw = sum(r.get("beam4_wall_s") or 0.0 for r in recs)
  return {"n": len(recs), "gmean_speedup_vs_heuristic": gmean([r["speedup_vs_heuristic"] for r in recs]),
          "n_beam4_valid": len(b4), "beam4_gmean_speedup_vs_heuristic": gmean([r["heuristic_us"] / r["beam4_best_us"] for r in b4]),
          "wall_s_total": sw, "beam4_wall_s_total": bw, "wall_pct_of_beam4": 100.0 * sw / bw if bw else None,
          "n_timed_candidates": len(cands), "n_bad_lt090_or_failed": sum(bad(r, c, thresh) for r, c in cands),
          "n_bad_lt100_or_failed": sum(bad(r, c, 1.0) for r, c in cands),
          "bad_rate_lt090": (sum(bad(r, c, thresh) for r, c in cands) / len(cands)) if cands else None,
          "bad_rate_lt100": (sum(bad(r, c, 1.0) for r, c in cands) / len(cands)) if cands else None,
          "fallback_heuristic": sum(bool(r.get("fallback_heuristic")) for r in recs)}


def fig1_data(inp: Inputs) -> dict:
  out = []
  for key, d, gate, label, arch in HW_TARGETS:
    jp, bp = d / f"search_bench_{J_TAG}.json", d / f"search_bench_{B_TAG}.json"
    if key == "apple_m1_max_metal" and not (gate and gate.exists()): continue  # only once the audited transfer run is complete
    if not (jp.exists() and bp.exists()): continue
    J, B = search_by_kernel(inp, jp), search_by_kernel(inp, bp)
    keys = sorted(set(J) & set(B))
    if not keys: continue
    name, xcheck = label, None
    if gate and gate.exists():
      g = inp.load(gate)
      env = g.get("gpu_environment") or {}
      if env.get("name"): name = env["name"].replace("NVIDIA ", "NVIDIA ")
      hw = g.get("hardware") or {}
      if hw.get("gpu_id"): name = label
      cc = (g.get("cross_check_vs_colab_summary") or {}).get(J_TAG) or {}
      if cc: xcheck = {"geomean_n60_audit": cc.get("geomean_n60_mine")}
    js, bs = method_stats([J[k] for k in keys]), method_stats([B[k] for k in keys])
    if xcheck and finite(xcheck.get("geomean_n60_audit")):
      xcheck["abs_diff_vs_recomputed"] = abs(xcheck["geomean_n60_audit"] - js["gmean_speedup_vs_heuristic"])
    out.append({"key": key, "name": name, "arch": arch, "n": len(keys), "jepa": js, "b2": bs, "audit_cross_check": xcheck,
                "beam4": {"gmean_speedup_vs_heuristic": js["beam4_gmean_speedup_vs_heuristic"], "n_valid": js["n_beam4_valid"]}})
  return {"targets": out}


def fig1_render(data: dict, path: Path) -> str:
  T = data["targets"]
  W, H = 1360, 650
  s = SVG(W, H, "Cross-GPU and cross-vendor zero-shot transfer of Graph-JEPA schedule search",
          "Geomean speedup vs tinygrad heuristic and bad-candidate rate per hardware target, computed from search_bench JSONs.")
  ns = sorted({t["n"] for t in T})
  top = header(s, "Cross-GPU & cross-vendor transfer of a single Graph-JEPA world model (trained on RTX 5060 Ti only)", [
    f"Same {'/'.join(map(str, ns))} frozen OOD kernels per target \u00b7 top-K=4 calibrated encoder scoring \u00b7 restricted OptOps {{TC, SPLIT, PADTO, SWAP}} \u00b7 "
    f"geomean speedup vs tinygrad heuristic.py over n kernels",
    "BEAM=4 bar = geomean over its own clock-drift-valid kernels only (count under each target; A100 BEAM=4 lost most runs to Colab clock drift > 3 %).",
    "Wall-time badge = total search wall-time as % of BEAM=4 wall-time on the same kernels; L2 flushed (96 MiB) and clock-drift > 3 % rejected per timed candidate."])
  legend(s, 28, top + 22, [("Graph-JEPA (jepa_ab2 encoder K=4)", C["jepa"], "bar"), ("B2_AB2 supervised (K=4)", C["b2"], "bar"),
                           ("BEAM=4 (tinygrad stock search)", C["beam"], "bar")])
  # ---------------- panel A
  pa_x, pa_y, pa_w, pa_h = 92, top + 90, 610, 330
  panel_title(s, 28, top + 62, "A", "Geomean speedup vs heuristic.py", None)
  vals = [v for t in T for v in (t["jepa"]["gmean_speedup_vs_heuristic"], t["b2"]["gmean_speedup_vs_heuristic"], t["beam4"]["gmean_speedup_vs_heuristic"]) if finite(v)]
  ymax = max(vals) * 1.18 if vals else 1.0
  ax = Axis(s, pa_x, pa_y, pa_w, pa_h, 0.0, nice_ticks(0, ymax)[-1])
  ax.ygrid(nice_ticks(0, ymax), lambda t: f"{t:g}\u00d7", "geomean speedup vs heuristic (\u00d7)")
  s.line(pa_x, ax.Y(1.0), pa_x + pa_w, ax.Y(1.0), C["muted"], 1.2, dash="4 3")
  s.text(pa_x + pa_w + 5, ax.Y(1.0) + 4, "heuristic", size=10.5, fill=C["muted"])
  gw = pa_w / max(1, len(T)); bw = min(46, gw / 4.2)
  for i, t in enumerate(T):
    cx = pa_x + gw * (i + 0.5)
    bars = [("jepa", t["jepa"]["gmean_speedup_vs_heuristic"], C["jepa"], t["jepa"]["wall_pct_of_beam4"]),
            ("b2", t["b2"]["gmean_speedup_vs_heuristic"], C["b2"], t["b2"]["wall_pct_of_beam4"]),
            ("beam", t["beam4"]["gmean_speedup_vs_heuristic"], C["beam"], 100.0 if t["beam4"]["n_valid"] else None)]
    for j, (_, v, col, wp) in enumerate(bars):
      bx = cx + (j - 1) * (bw + 6) - bw / 2
      if finite(v):
        s.rect(bx, ax.Y(v), bw, ax.Y(0) - ax.Y(v), col, rx=2)
        s.text(bx + bw / 2, ax.Y(v) - 6, fmt_x(v), size=11.5, weight=650, anchor="middle")
      if finite(wp):
        s.rect(bx - 2, pa_y + pa_h + 8, bw + 4, 18, "#f3f4f6", stroke=C["grid"], rx=9)
        s.text(bx + bw / 2, pa_y + pa_h + 21, f"{wp:.0f}%", size=10.5, fill=C["sub"], anchor="middle", weight=600)
    s.text(cx, pa_y + pa_h + 46, t["name"], size=12, weight=650, anchor="middle")
    s.text(cx, pa_y + pa_h + 62, f"{t['arch']} \u00b7 n={t['n']}", size=10.5, fill=C["muted"], anchor="middle")
    s.text(cx, pa_y + pa_h + 76, f"BEAM=4 valid {t['beam4']['n_valid']}/{t['n']}", size=10.5, fill=C["muted"], anchor="middle")
  s.text(pa_x - 8, pa_y + pa_h + 21, "wall %", size=10.5, fill=C["muted"], anchor="end", weight=600)
  ax.frame()
  # ---------------- panel B
  pb_x, pb_y, pb_w, pb_h = 880, top + 90, 450, 330
  panel_title(s, 818, top + 62, "B", "Bad-candidate rate", f"timed candidate < {BAD_THRESH:.2f}\u00d7 heuristic, invalid, or untimed")
  rates = [100 * t[m]["bad_rate_lt090"] for t in T for m in ("jepa", "b2") if finite(t[m]["bad_rate_lt090"])]
  ymaxb = nice_ticks(0, max(rates) * 1.22 if rates else 10)[-1]
  bx_ = Axis(s, pb_x, pb_y, pb_w, pb_h, 0.0, ymaxb)
  bx_.ygrid(nice_ticks(0, ymaxb), lambda t: f"{t:g}%", "n_bad / n_timed  (%)")
  gw = pb_w / max(1, len(T)); bw2 = min(40, gw / 3.2)
  for i, t in enumerate(T):
    cx = pb_x + gw * (i + 0.5)
    for j, m in enumerate(("jepa", "b2")):
      st = t[m]; v = st["bad_rate_lt090"]
      if not finite(v): continue
      v *= 100; x0 = cx + (j - 0.5) * (bw2 + 8) - bw2 / 2
      s.rect(x0, bx_.Y(v), bw2, bx_.Y(0) - bx_.Y(v), C["jepa"] if m == "jepa" else C["b2"], rx=2)
      s.text(x0 + bw2 / 2, bx_.Y(v) - 19, f"{v:.1f}%", size=11, weight=650, anchor="middle")
      s.text(x0 + bw2 / 2, bx_.Y(v) - 6, f"{st['n_bad_lt090_or_failed']}/{st['n_timed_candidates']}", size=9.5, fill=C["muted"], anchor="middle")
    s.text(cx, pb_y + pb_h + 18, t["name"].replace("NVIDIA ", ""), size=11.5, weight=650, anchor="middle")
    s.text(cx, pb_y + pb_h + 33, t["arch"], size=10.5, fill=C["muted"], anchor="middle")
  bx_.frame()
  # data-driven takeaway line
  lines = []
  for t in T:
    jr, br = t["jepa"]["bad_rate_lt090"], t["b2"]["bad_rate_lt090"]
    if finite(jr) and finite(br): lines.append(f"{t['name'].replace('NVIDIA ', '')}: {100 * jr:.1f}% vs {100 * br:.1f}%")
  if False:
    s.text(772, pb_y + pb_h + 64, "Graph-JEPA vs B2_AB2 bad-candidate rate \u2014 " + " \u00b7 ".join(lines), size=11, fill=C["sub"])
  s.text(28, H - 16, "Source: src/runs/{phase2/search_ab2, phase3/l4, phase3/a100, v2/metal_transfer}/search_bench_*.json (recomputed; "
         "audit cross-checks + SHA-256 in docs/figures/figures_manifest.json)", size=10, fill=C["muted"])
  return write_svg(s, path)


# ================================================================================================ FIG 2 Track C
TC_METHODS = [("JEPA_SSL_finetune", "JEPA SSL\u2192finetune", C["ssl_ft"], "circle"), ("JEPA_scratch", "JEPA scratch", C["scratch"], "square"),
              ("B2_AB2_scratch", "B2_AB2 scratch (supervised)", C["b2s"], "diamond"), ("JEPA_SSL_probe", "JEPA SSL frozen + linear probe", C["probe"], "triangle")]


def _find_n_kernels(pc: dict, frac: str, split_hint: str):
  for pair in (pc.get(frac) or {}).values():
    for split, v in pair.items():
      if split_hint in split and isinstance(v, dict) and isinstance(v.get("per_kernel"), dict) and finite(v["per_kernel"].get("n_kernels")):
        return int(v["per_kernel"]["n_kernels"])
  return None


def fig2_data(inp: Inputs) -> dict | None:
  p = RUNS / "track_c" / "consolidated" / "track_c_summary.json"
  if not p.exists(): return None
  d = inp.load(p)
  fracs = sorted({c["label_frac"] for c in d["cells"].values()})
  fkey = lambda f: f"{f:g}"
  cells = {}
  for m, *_ in TC_METHODS:
    for f in fracs:
      c = d["cells"].get(f"{m}@{fkey(f)}")
      if not c: continue
      cells[f"{m}@{fkey(f)}"] = {k: {"mean": c[k]["mean"], "std": c[k]["std"], "n": c[k]["n"]} for k in
                                ("dev_ood_regret", "dev_ood_spearman", "virgin_regret", "virgin_spearman") if isinstance(c.get(k), dict)}
  se = d.get("sample_efficiency_table", {})
  probe = {}
  for f in fracs:
    for m in ("JEPA_SSL_probe", "B2_AB2_scratch"):
      row = (se.get(fkey(f)) or {}).get(m) or {}
      for split in ("test_ood", "virgin_ood"):
        for met in ("valid_auroc", "spearman"):
          v = (row.get(split) or {}).get(met)
          if isinstance(v, dict) and finite(v.get("mean")): probe[f"{m}@{fkey(f)}:{split}:{met}"] = {"mean": v["mean"], "std": v["std"], "n": v["n"]}
  pc = d.get("paired_comparisons", {})
  n_dev = next((x for f in map(fkey, fracs) if (x := _find_n_kernels(pc, f, "test_ood"))), None)
  n_vir = next((x for f in map(fkey, fracs) if (x := _find_n_kernels(pc, f, "virgin"))), None)
  ssl = d.get("ssl_stage1", {})
  seeds = sorted({s for c in d["cells"].values() for s in c.get("seeds", [])})
  prm = ((se.get(fkey(fracs[0])) or {}).get("JEPA_SSL_probe") or {}).get("trainable_params")
  return {"fracs": fracs, "cells": cells, "probe": probe, "n_dev_ood_kernels": n_dev, "n_virgin_kernels": n_vir, "seeds": seeds,
          "dev_ood_desc": d.get("dev_ood"), "virgin_desc": d.get("virgin_ood"), "probe_trainable_params": prm,
          "ssl_stage1": {k: ssl.get(k) for k in ("unlabeled_transitions", "unlabeled_kernels", "effective_rank", "invdyn_op_acc", "best_epoch", "families")},
          "virgin_one_shot_compliant": (d.get("virgin_ledger_audit") or {}).get("one_shot_compliant"),
          "complete": (d.get("completeness") or {}).get("complete")}


def fig2_render(D: dict, path: Path) -> str:
  W, H = 1400, 860
  s = SVG(W, H, "Track C: 3-seed label-efficiency and SSL representation structure",
          "Top-1 rollout regret and Spearman vs label budget on dev OOD and one-shot virgin OOD; frozen SSL probe validity AUROC / Spearman.")
  fr = D["fracs"]; nseed = len(D["seeds"])
  top = header(s, "Track C \u2014 label efficiency of SSL-pretrained Graph-JEPA vs supervised B2_AB2 (mean \u00b1 std over "
               f"{nseed} seeds)", [
    f"dev OOD = {D['dev_ood_desc']} (n={D['n_dev_ood_kernels']} kernels) \u00b7 virgin OOD = {D['virgin_desc']} (n={D['n_virgin_kernels']} kernels, "
    f"one-shot ledger compliant: {D['virgin_one_shot_compliant']})",
    f"label budget = fraction of labelled training kernels ({', '.join(f'{100 * f:g}%' for f in fr)}) \u00b7 seeds {', '.join(map(str, D['seeds']))} \u00b7 "
    "regret = top-1 latent-rollout regret (lower is better) \u00b7 Spearman = predicted vs measured speedup rank correlation"])
  legend(s, 28, top + 22, [(lab, col, mk) for _, lab, col, mk in TC_METHODS])
  panel_title(s, 28, top + 60, "A", "Sample efficiency: regret & ranking quality vs label budget")
  grid = [("dev_ood_regret", "dev OOD \u00b7 top-1 regret \u2193"), ("virgin_regret", "virgin OOD \u00b7 top-1 regret \u2193"),
          ("dev_ood_spearman", "dev OOD \u00b7 Spearman \u03c1 \u2191"), ("virgin_spearman", "virgin OOD \u00b7 Spearman \u03c1 \u2191")]
  pw, ph = 330, 230; x0s = [96, 96 + pw + 86]; y0s = [top + 110, top + 110 + ph + 92]
  for gi, (metric, title) in enumerate(grid):
    x0, y0 = x0s[gi % 2], y0s[gi // 2]
    pts = [(c[metric]["mean"], c[metric]["std"]) for c in D["cells"].values() if metric in c]
    lo = min(m - sd for m, sd in pts); hi = max(m + sd for m, sd in pts); pad = (hi - lo) * 0.12 or 0.05
    ticks = nice_ticks(lo - pad, hi + pad, 5)
    ax = Axis(s, x0, y0, pw, ph, ticks[0], ticks[-1], xlo=-0.5, xhi=len(fr) - 0.5)
    ax.ygrid(ticks, tick_fmt(ticks))
    s.text(x0 + pw / 2, y0 - 10, title, size=12.5, weight=650, anchor="middle")
    for i, f in enumerate(fr):
      s.text(ax.X(i), y0 + ph + 17, f"{100 * f:g}%", size=11, fill=C["sub"], anchor="middle")
    s.text(x0 + pw / 2, y0 + ph + 35, "label budget (fraction of labelled train kernels)", size=11, fill=C["muted"], anchor="middle")
    off = {m: (k - 1.5) * 9 for k, (m, *_) in enumerate(TC_METHODS)}
    for m, lab, col, mk in TC_METHODS:
      seq = [(i, D["cells"].get(f"{m}@{f:g}", {}).get(metric)) for i, f in enumerate(fr)]
      seq = [(i, v) for i, v in seq if v]
      line = [(ax.X(i) + off[m], ax.Y(v["mean"])) for i, v in seq]
      s.path(line, col, sw=2.0)
      for (i, v), (px, py) in zip(seq, line):
        lo_, hi_ = ax.Y(v["mean"] - v["std"]), ax.Y(v["mean"] + v["std"])
        s.line(px, lo_, px, hi_, col, 1.4); s.line(px - 3.5, lo_, px + 3.5, lo_, col, 1.4); s.line(px - 3.5, hi_, px + 3.5, hi_, col, 1.4)
        s.marker(px, py, mk, col, r=4.6)
    ax.frame()
  # ---------------- panel B
  bx0 = 96 + 2 * pw + 86 + 96
  panel_title(s, bx0 - 50, top + 60, "B", "Frozen SSL encoder + linear probe", "SSL backbone saw zero timing labels")
  P = D["probe"]
  bw_ = W - bx0 - 40
  for row, (met, title, ylab) in enumerate([("valid_auroc", "schedule-validity AUROC \u2191", "AUROC"), ("spearman", "speedup-rank Spearman \u03c1 \u2191", "Spearman \u03c1")]):
    y0 = y0s[row]
    vals = [v["mean"] + v["std"] for k, v in P.items() if k.endswith(":" + met)] + [1.0 if met == "valid_auroc" else 0.0]
    lo_cand = [v["mean"] - v["std"] for k, v in P.items() if k.endswith(":" + met)]
    lo = min(0.5 if met == "valid_auroc" else 0.0, min(lo_cand) - 0.05) if lo_cand else 0
    ticks = nice_ticks(max(0.0, lo), min(1.0, max(vals) + 0.04), 5)
    ax = Axis(s, bx0, y0, bw_, ph, ticks[0], ticks[-1])
    ax.ygrid(ticks, lambda t: f"{t:.2f}", ylab)
    s.text(bx0 + bw_ / 2, y0 - 10, title, size=12.5, weight=650, anchor="middle")
    gw = bw_ / len(fr); bwid = min(30, gw / 3.4)
    for i, f in enumerate(fr):
      cx = bx0 + gw * (i + 0.5)
      for j, (split, col) in enumerate((("test_ood", C["probe"]), ("virgin_ood", C["sky"]))):
        v = P.get(f"JEPA_SSL_probe@{f:g}:{split}:{met}")
        x = cx + (j - 0.5) * (bwid + 6) - bwid / 2
        if v:
          s.rect(x, ax.Y(v["mean"]), bwid, ax.Y(ticks[0]) - ax.Y(v["mean"]), col, rx=2)
          s.line(x + bwid / 2, ax.Y(v["mean"] - v["std"]), x + bwid / 2, ax.Y(v["mean"] + v["std"]), C["text"], 1.1)
          s.text(x + bwid / 2, ax.Y(ticks[0]) - 7, f"{v['mean']:.2f}", size=9.5, weight=700, anchor="middle", fill="#ffffff")
        r = P.get(f"B2_AB2_scratch@{f:g}:{split}:{met}")
        if r: s.marker(x + bwid / 2, ax.Y(r["mean"]), "diamond", C["b2s"], r=4.2, stroke="#ffffff", sw=1.2)
      s.text(cx, y0 + ph + 17, f"{100 * f:g}%", size=11, fill=C["sub"], anchor="middle")
    s.text(bx0 + bw_ / 2, y0 + ph + 35, "label budget", size=11, fill=C["muted"], anchor="middle")
    ax.frame()
  legend(s, bx0, y0s[1] + ph + 60, [("SSL probe \u00b7 dev OOD", C["probe"], "bar"), ("SSL probe \u00b7 virgin OOD", C["sky"], "bar"),
                                    ("B2_AB2 scratch (same split)", C["b2s"], "diamond")], size=11, max_w=bw_ + 40, gap=14)
  ss = D["ssl_stage1"]
  if finite(ss.get("unlabeled_transitions")):
    fams = ss.get("families") or []
    note = (f"SSL stage 1: {int(ss['unlabeled_transitions']):,} unlabeled transitions \u00b7 {int(ss['unlabeled_kernels']):,} kernels \u00b7 {len(fams)} disjoint families \u00b7 "
            f"effective rank {ss['effective_rank']:.1f} \u00b7 InvDyn op acc {ss['invdyn_op_acc']:.3f}"
            + (f" \u00b7 probe trainable params {int(D['probe_trainable_params']):,}" if finite(D.get("probe_trainable_params")) else ""))
    s.text(28, H - 36, note, size=11, fill=C["sub"])
  s.text(28, H - 16, "Source: src/runs/track_c/consolidated/track_c_summary.json (cells, sample_efficiency_table, ssl_stage1); SHA-256 in figures_manifest.json",
         size=10, fill=C["muted"])
  return write_svg(s, path)


# ================================================================================================ FIG 3 selective JEPA
SEL_DIR = RUNS / "v2" / "selective_5060ti"


def sel_label(method: str):
  """method tag -> (label, color, marker, family). Pure string parsing of the JSON 'method' field."""
  ssl = method.startswith("jepa_ssl"); sup = method.startswith("supervised")
  k = re.search(r"_k(\d+)", method); k = k.group(1) if k else "?"
  q = re.search(r"_q(\d+)", method); q = q.group(1) if q else None
  lat = "_lat" in method
  base = "B2_AB2" if sup else ("JEPA_SSL_ft" if ssl else "Graph-JEPA" + (" lat." if lat else ""))
  if "_sel_expk" in method: lab, fam = f"{base} K={k} + Sel. expand_k q{q}", "sel"
  elif "_sel_beam" in method: lab, fam = f"{base} K={k} + Sel. escalate-BEAM q{q}", "sel"
  else: lab, fam = f"{base} K={k}", ("b2" if sup else ("ssl" if ssl else "jepa"))
  col = {"b2": C["b2"], "jepa": C["jepa"], "sel": C["sel"], "ssl": C["sky"]}[fam]
  if ssl and fam == "sel": col = C["pink"]
  mk = {"b2": "square", "jepa": "circle", "sel": "diamond", "ssl": "triangle"}[fam]
  return lab, col, mk, fam


def fig3_abstention(inp: Inputs) -> dict:
  out: dict = {"abstention": None, "pareto": None}
  ap = RUNS / "track_c" / "abstention_analysis.json"
  if not ap.exists():
    cand = sorted(glob.glob(str(RUNS / "v2" / "**" / "abstention*.json"), recursive=True))
    ap = Path(cand[0]) if cand else None
  if ap and ap.exists():
    a = inp.load(ap)
    series = []
    ck = a.get("checkpoints", {})
    def curve(mode_d):
      ab = (mode_d or {}).get("abstention") or {}
      cv = ab.get("rank_matched_ood_curve") or []
      pts = [(c["actual_ood_coverage"], c["covered_mean_regret"]) for c in cv if finite(c.get("actual_ood_coverage")) and finite(c.get("covered_mean_regret"))]
      return pts, ab
    for ckn, mode, lab, col, mk in (("best_jepa_ab2", "latent", "Graph-JEPA latent-rollout divergence", C["jepa"], "circle"),
                                    ("best_jepa_ab2", "encoder", "Graph-JEPA encoder-mode divergence", C["sky"], "square")):
      pts, ab = curve((ck.get(ckn) or {}).get("modes", {}).get(mode))
      if pts:
        series.append({"label": lab, "color": col, "marker": mk, "points": sorted(pts), "aurc_regret": ab.get("aurc_regret"),
                       "n_ood_kernels": (ab.get("correlations") or {}).get("n_ood_kernels"), "baseline": ab.get("baseline_full_ood")})
    # 3-seed SSL finetune family at the largest label fraction that has >= 2 seeds
    fam: dict = {}
    for name, v in ck.items():
      m = re.match(r"(JEPA_SSL_finetune)_f([0-9.]+)_s(\d+)$", name)
      if m:
        pts, ab = curve(v.get("modes", {}).get("latent"))
        if pts: fam.setdefault(m.group(2), []).append(dict(pts))
    multi = {f: L for f, L in fam.items() if len(L) >= 2}
    if multi:
      f = max(multi, key=lambda x: (len(multi[x]), float(x)))
      covs = sorted(set.intersection(*[set(dd) for dd in multi[f]]))
      pts = [(cv, *mean_std([dd[cv] for dd in multi[f]])) for cv in covs]
      series.append({"label": f"JEPA_SSL_finetune f={float(f):g} (mean \u00b1 std, {len(multi[f])} seeds)", "color": C["sel"], "marker": "triangle",
                     "points": [(c, m) for c, m, _ in pts], "std": [sd for *_, sd in pts], "n_seeds": len(multi[f])})
    base = next((sr["baseline"] for sr in series if sr.get("baseline")), None)
    out["abstention"] = {"source": rel(ap), "series": series, "random_mean_regret": (base or {}).get("mean_regret"),
                         "n_ood_kernels": next((sr["n_ood_kernels"] for sr in series if sr.get("n_ood_kernels")), None),
                         "coverages": a.get("coverages")}
  return out


# ---------------------------------------------------------------- v2 ingestion (single source of truth = build_benchmarks.collect_v2)
_V2_CACHE: dict = {}


def load_v2(inp: Inputs) -> dict:
  """All v2 numbers come from build_benchmarks.collect_v2 (same code that writes docs/benchmarks.md)."""
  if "v2" not in _V2_CACHE:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import build_benchmarks as B
    tr = B.ArtifactTracker(LAB)
    _V2_CACHE["v2"] = B.collect_v2(LAB, tr, B.collect_phase2(LAB, tr))
    _V2_CACHE["loaded"] = list(tr.loaded)
  for it in _V2_CACHE["loaded"]: inp.files[rel(LAB / it["path"])] = it["sha256"]
  return _V2_CACHE["v2"]


def wrap(s: str, max_w: float, size: float) -> list[str]:
  out, cur = [], ""
  for w in s.split(" "):
    t = (cur + " " + w).strip()
    if cur and text_w(t, size) > max_w: out.append(cur); cur = w
    else: cur = t
  return out + ([cur] if cur else [])


def svg_text_boxes(svg_text: str) -> list[tuple]:
  """(x0, y0, x1, y1, text) for every <text> (including rotated transforms), using the same conservative width model as the layout code."""
  import xml.etree.ElementTree as ET
  root = ET.fromstring(svg_text); boxes = []
  for el in root.iter("{http://www.w3.org/2000/svg}text"):
    x, y, sz = float(el.get("x")), float(el.get("y")), float(el.get("font-size") or 12)
    w = text_w(el.text or "", sz); a = el.get("text-anchor") or "start"
    x0 = x - w / 2 if a == "middle" else (x - w if a == "end" else x)
    bx0, by0, bx1, by1 = x0, y - 0.78 * sz, x0 + w, y + 0.22 * sz
    tr = el.get("transform")
    if tr:
      m = re.search(r"rotate\(\s*([-+0-9.]+)(?:[\s,]+([-+0-9.]+)[\s,]+([-+0-9.]+))?\s*\)", tr)
      if m:
        ang = math.radians(float(m.group(1)))
        cx = float(m.group(2)) if m.group(2) is not None else 0.0
        cy = float(m.group(3)) if m.group(3) is not None else 0.0
        ca, sa = math.cos(ang), math.sin(ang)
        pts = [(cx + ca * (px - cx) - sa * (py - cy), cy + sa * (px - cx) + ca * (py - cy))
               for px, py in ((bx0, by0), (bx1, by0), (bx1, by1), (bx0, by1))]
        bx0, by0 = min(p[0] for p in pts), min(p[1] for p in pts)
        bx1, by1 = max(p[0] for p in pts), max(p[1] for p in pts)
    boxes.append((bx0, by0, bx1, by1, el.text or ""))
  return boxes


def svg_text_overlaps(svg_text: str, tol: float = 1.5) -> list[tuple[str, str]]:
  b = svg_text_boxes(svg_text); out = []
  for i in range(len(b)):
    for j in range(i + 1, len(b)):
      p, q = b[i], b[j]
      if min(p[2], q[2]) - max(p[0], q[0]) > tol and min(p[3], q[3]) - max(p[1], q[1]) > tol: out.append((p[4], q[4]))
  return out


def svg_nonfinite(svg_text: str) -> bool:
  return bool(re.search(r"(?<![A-Za-z])(nan|NaN|inf|Infinity)(?![A-Za-z])", svg_text))


SEL_FAM_ORDER = {"jepa": 0, "ssl": 1, "v2b": 2, "b2": 3, "sel": 4, "beam": 9}


def sel_label2(tag: str):
  if tag.startswith("v2b_"):
    k = re.search(r"_k(\d+)", tag); lat = "_latent_" in tag
    return (f"V2-B MultiStep {'latent_rollout' if lat else 'encoder_score'} K={k.group(1) if k else '?'}", C["pink"] if lat else C["probe"], "triangle", "v2b")
  return sel_label(tag)


def fig3_pareto(v2: dict) -> dict | None:
  tg = [t for t in v2["selective"] if t["present"]]
  if not tg: return None
  tags = sorted({tag for t in tg for tag in t["runs"]}, key=lambda x: (SEL_FAM_ORDER.get(sel_label2(x)[3], 5), x))
  ids = {tag: i + 1 for i, tag in enumerate(tags)}
  def dom(a, b): return a["speedup"] >= b["speedup"] and a["wall_pct"] <= b["wall_pct"] and (a["speedup"] > b["speedup"] or a["wall_pct"] < b["wall_pct"])
  targets = []
  for t in tg:
    pts = []
    for tag, r in t["runs"].items():
      if not (finite(r["gmean"]) and finite(r["wall_pct"])): continue
      lab, col, mk, fam = sel_label2(tag)
      pts.append({"id": ids[tag], "tag": tag, "label": lab, "color": col, "marker": mk, "family": fam, "speedup": r["gmean"], "wall_pct": r["wall_pct"],
                  "partial": r["partial"], "n": r["n"], "pct_valid_beam4": r["pct_valid_beam4"]})
    if finite(t["beam4"]["gmean"]):
      pts.append({"id": 0, "tag": "beam4", "label": "BEAM=4", "color": C["beam"], "marker": "star", "family": "beam", "speedup": t["beam4"]["gmean"],
                  "wall_pct": 100.0, "partial": False, "n": t["beam4"]["n_valid"], "pct_valid_beam4": 100.0})
    comp = [p for p in pts if not p["partial"]]
    front = [p["tag"] for p in sorted(comp, key=lambda p: p["wall_pct"]) if not any(dom(q, p) for q in comp if q is not p)]
    targets.append({"key": t["key"], "name": t["name"], "n_kernels": t["n_ref_kernels"], "beam4_n_valid": t["beam4"]["n_valid"], "points": pts,
                    "front": front, "highlights": t["highlights"], "n_dominance": len(t["dominance"])})
  return {"targets": targets, "ids": ids, "labels": {tag: sel_label2(tag)[0] for tag in tags},
          "awaiting": [t["name"] for t in v2["selective"] if not t["present"]]}


def fig3_data(inp: Inputs) -> dict:
  out = fig3_abstention(inp)
  out["pareto"] = fig3_pareto(load_v2(inp))
  return out


def _place(placed: list, box) -> bool:
  for b in placed:
    if min(b[2], box[2]) - max(b[0], box[0]) > 0 and min(b[3], box[3]) - max(b[1], box[1]) > 0: return False
  placed.append(box); return True


def fig3_render(D: dict, path: Path) -> str:
  W = 1500
  A, P = D["abstention"], D["pareto"]
  T = (P or {}).get("targets") or []
  ntag = len((P or {}).get("ids") or {}) + 1
  s = SVG(W, 100, "Epistemic uncertainty and the live Selective-JEPA Pareto frontier across GPUs",
          "Offline risk-coverage abstention curves from latent divergence, and live speedup vs wall-time per GPU target.")
  top = header(s, "Epistemic uncertainty \u2192 selective compute: latent divergence flags risky picks; Selective-JEPA spends search only where needed", [
    (f"A: offline, n={A['n_ood_kernels']} test-OOD kernels, abstain on the highest-divergence kernels (rank-matched coverage). " if A else "") +
    (f"B\u2013{chr(ord('C') + len(T) - 1)}" if T else "B") + ": live geomean speedup vs heuristic.py vs total search wall-time as % of BEAM=4 on the same kernels, per GPU (recomputed per kernel).",
    "Selective = calibrated threshold on top-1 latent divergence (q90/q95 of validation divergence): expand_k widens top-K, escalate-BEAM hands the kernel to BEAM=4."])
  ax0, ay0, aw, ah = 96, top + 90, 430, 330
  panel_title(s, 28, top + 52, "A", "Risk\u2013coverage: residual regret on covered kernels")
  ly = ay0 + ah + 56
  if A and A["series"]:
    allv = [y for sr in A["series"] for _, y in sr["points"]] + ([A["random_mean_regret"]] if finite(A["random_mean_regret"]) else [])
    allv += [y + sd for sr in A["series"] if sr.get("std") for (_, y), sd in zip(sr["points"], sr["std"])]
    covs = [c for sr in A["series"] for c, _ in sr["points"]]
    yt = nice_ticks(0, max(allv) * 1.1, 5); xlo = math.floor(min(covs) * 10) / 10 - 0.05
    ax = Axis(s, ax0, ay0, aw, ah, 0.0, yt[-1], xlo=xlo, xhi=1.02)
    ax.ygrid(yt, lambda t: f"{t:.2f}", "mean top-1 regret on covered kernels \u2193")
    ax.xgrid([c / 10 for c in range(int(math.ceil(xlo * 10)), 11)], lambda t: f"{100 * t:.0f}%", "coverage (fraction of OOD kernels the model answers)")
    if finite(A["random_mean_regret"]):
      s.line(ax0, ax.Y(A["random_mean_regret"]), ax0 + aw, ax.Y(A["random_mean_regret"]), C["beam"], 2, dash="6 4")
    for sr in A["series"]:
      pts = [(ax.X(c), ax.Y(y)) for c, y in sr["points"]]
      s.path(pts, sr["color"], sw=2.2)
      for k, (px, py) in enumerate(pts):
        if sr.get("std"):
          sd = sr["std"][k]; c, y = sr["points"][k]
          s.line(px, ax.Y(y - sd), px, ax.Y(y + sd), sr["color"], 1.3)
        s.marker(px, py, sr["marker"], sr["color"], r=4.8)
    ax.frame()
    items = [(sr["label"], sr["color"], sr["marker"]) for sr in A["series"]]
    if finite(A["random_mean_regret"]): items.append((f"random abstention (= full-coverage mean {A['random_mean_regret']:.3f})", C["beam"], "dash"))
    for it in items: legend(s, ax0 - 50, ly, [it], size=10.5); ly += 16
    best = next((sr for sr in A["series"] if sr.get("aurc_regret")), None)
    if best:
      ar = best["aurc_regret"]; ci = ar.get("gain_ci95") or [None, None]
      box = [f"AURC {ar['aurc']:.4f} vs random {ar['aurc_random']:.4f} (oracle {ar['aurc_oracle']:.4f})",
             f"rel. gain {100 * ar['rel_gain_vs_random']:.1f}% \u00b7 95% CI [{ci[0]:.4f}, {ci[1]:.4f}] \u00b7 p={ar['p_boot_two_sided']:.1g}"]
      bx, by = ax0 + aw - 8, ay0 + 10
      bwid = max(text_w(t, 10) for t in box) + 16
      s.rect(bx - bwid, by, bwid, 15 * len(box) + 8, "#ffffff", stroke=C["grid"], rx=6, opacity=0.95)
      for i, t in enumerate(box): s.text(bx - bwid + 8, by + 16 + 15 * i, t, size=10, fill=C["sub"])
  # ---------------- B: cross-GPU table
  tx, ty = 640, top + 52
  if P:
    panel_title(s, tx - 20, ty, "B", "Live search configs per GPU: geomean speedup \u00b7 wall % of BEAM=4")
    ty += 30
    colw = 150; cols = [W - 30 - colw * (len(T) - 1 - j) for j in range(len(T))]
    s.text(tx, ty, "#", size=11, weight=700, fill=C["sub"]); s.text(tx + 24, ty, "search config (tag from search_bench JSON)", size=11, weight=700, fill=C["sub"])
    for j, t in enumerate(T): s.text(cols[j], ty, f"{t['name']} (n={t['n_kernels']})", size=11, weight=700, fill=C["sub"], anchor="end")
    s.line(tx, ty + 6, W - 26, ty + 6, C["grid"], 1)
    rows = sorted(P["ids"].items(), key=lambda kv: kv[1]) + [("beam4", 0)]
    rh = 19
    for i, (tag, idn) in enumerate(rows):
      yy = ty + 22 + rh * i
      lab, col, mk, _ = sel_label2(tag) if tag != "beam4" else ("BEAM=4 (tinygrad stock search, valid kernels)", C["beam"], "star", "beam")
      s.marker(tx + 7, yy - 4, mk, col, r=6.5)
      s.text(tx + 24, yy, lab, size=10.5)
      for j, t in enumerate(T):
        p = next((p for p in t["points"] if p["tag"] == tag), None)
        if not p: s.text(cols[j], yy, "\u2013", size=10.5, anchor="end", fill=C["muted"]); continue
        on = p["tag"] in t["front"]
        s.text(cols[j], yy, f"{p['speedup']:.3f}\u00d7 \u00b7 {p['wall_pct']:.1f}%" + (" *" if p["partial"] else ""), size=10.5, anchor="end",
               weight=700 if on else 400, fill=C["sel"] if on else C["text"])
    ny = ty + 22 + rh * len(rows) + 4
    s.text(tx, ny, "bold teal = on that GPU's Pareto front (nothing both faster and cheaper); marker ids in the scatter panels = row order above"
           + (f"; awaiting: {', '.join(P['awaiting'])}" if P.get("awaiting") else ""), size=10, fill=C["muted"], italic=True)
    ly = max(ly, ny + 40)
  # ---------------- C..: per-GPU Pareto scatter
  y0 = ly + 30; ph = 300
  if T:
    n = len(T); gap = 90; pw = (W - 96 - 40 - gap * (n - 1)) / n
    for j, t in enumerate(T):
      x0 = 96 + j * (pw + gap)
      panel_title(s, x0 - 60, y0 - 26, chr(ord("C") + j), f"{t['name']} \u00b7 n={t['n_kernels']} \u00b7 BEAM=4 valid {t['beam4_n_valid']}")
      pts = t["points"]
      xs = [p["wall_pct"] for p in pts]; ys = [p["speedup"] for p in pts]
      xt = nice_ticks(0, max(xs) * 1.04, 5); span = max(ys) - min(ys) or 0.5
      yt = nice_ticks(max(0.0, min(ys) - 0.12 * span), max(ys) + 0.12 * span, 5)
      ax = Axis(s, x0, y0, pw, ph, yt[0], yt[-1], xlo=0.0, xhi=xt[-1])
      ax.ygrid(yt, tick_fmt(yt, "\u00d7"), "geomean speedup \u2191" if j == 0 else None)
      ax.xgrid(xt, lambda v: f"{v:g}%", "wall-time, % of BEAM=4 \u2190")
      fr = [next(p for p in pts if p["tag"] == tg) for tg in t["front"]]
      if fr:
        step = []
        for i, p in enumerate(fr):
          if i: step.append((ax.X(p["wall_pct"]), ax.Y(fr[i - 1]["speedup"])))
          step.append((ax.X(p["wall_pct"]), ax.Y(p["speedup"])))
        s.path(step, C["sel"], sw=1.6, dash="5 4")
      placed: list = []
      order = sorted(pts, key=lambda p: (p["tag"] not in t["front"], -p["speedup"]))
      for p in sorted(pts, key=lambda p: p["speedup"]):
        px, py = ax.X(p["wall_pct"]), ax.Y(p["speedup"])
        if p["tag"] in t["front"]: s.marker(px, py, "circle", "#ffffff", r=11, stroke=C["sel"], sw=1.6)
        s.marker(px, py, p["marker"], p["color"], r=7.2)
      for p in order:
        px, py = ax.X(p["wall_pct"]), ax.Y(p["speedup"]); lab = str(p["id"]) if p["id"] else "B4"
        w = text_w(lab, 10)
        for dx, dy, anc in ((12, 4, "start"), (-12, 4, "end"), (0, -13, "middle"), (0, 20, "middle")):
          bx0 = px + dx - (w if anc == "end" else (w / 2 if anc == "middle" else 0))
          if _place(placed, (bx0 - 1, py + dy - 9, bx0 + w + 1, py + dy + 3)):
            s.text(px + dx, py + dy, lab, size=10, anchor=anc, weight=700, fill=p["color"]); break
      ax.frame()
    y0 += ph + 60
  # ---------------- data-driven takeaways
  notes = []
  for t in T:
    hl = t["highlights"]
    for pr in hl.get("expand_vs_escalate") or []:
      if pr["dominates"]:
        notes.append(f"{t['name']}: expand_k {pr['expand_gmean']:.3f}\u00d7 @ {pr['expand_wall_pct']:.1f}% strictly dominates escalate-BEAM {pr['escalate_gmean']:.3f}\u00d7 @ "
                     f"{pr['escalate_wall_pct']:.1f}% (escalated {pr['n_escalated']}/{pr['n']} test kernels vs {100 * pr['val_abstain_rate']:.0f}% on val \u2192 over-escalation)")
    db = hl.get("dominates_b2_k8")
    if db:
      notes.append(f"{t['name']}: {sel_label2(db['tag'])[0]} {db['gmean']:.3f}\u00d7 @ {db['wall_pct']:.1f}% strictly dominates B2_AB2 K=8 {db['b2_gmean']:.3f}\u00d7 @ "
                   f"{db['b2_wall_pct']:.1f}% ({100 * db['speed_gain']:+.1f}% geomean, {100 * db['wall_reduction']:.1f}% less wall)")
    v = hl.get("v2b_live")
    if v and v.get("b2_k8_tag"):
      notes.append(f"{t['name']}: V2-B open-loop latent_rollout {v['latent_gmean']:.3f}\u00d7 @ {v['latent_wall_pct']:.1f}% ({v['latent_wall_s']:.0f} s) vs B2_AB2 K=8 "
                   f"{v['b2_k8_gmean']:.3f}\u00d7 @ {v['b2_k8_wall_pct']:.1f}% \u2192 {v['b2_k8_wallclock_ratio']:.2f}\u00d7 less wall-clock")
  for nt in notes:
    for ln in wrap("\u2022 " + nt, W - 60, 11): s.text(28, y0, ln, size=11, fill=C["sub"]); y0 += 16
  s.h = int(y0 + 30)
  s.text(28, s.h - 12, "Source: runs/track_c/abstention_analysis.json; runs/v2/selective_{5060ti,l4,a100}/search_bench_*.json + v1 K=4 refs (via build_benchmarks.collect_v2); "
         "SHA-256 in figures_manifest.json", size=10, fill=C["muted"])
  return write_svg(s, path)


# ================================================================================================ FIG 4 multistep + LOGO
MULTISTEP_DIR = RUNS / "v2" / "multistep"
LOGO_DIR = RUNS / "v2" / "logo"


def fig4_data(inp: Inputs, multistep_dir: Path = MULTISTEP_DIR, logo_dir: Path = LOGO_DIR) -> dict:
  """V2-B: models/multistep_jepa.py writes <out-dir>/summary.json {name, arch, best_epoch, modes:{latent_rollout|encoder_score|...:
  {val|test_ood: {regret:{H1..H4, mean_H1_4, n_kernels}, spearman, valid_auroc, n_rows}}}, latent_drift, ...}.
  V2-C: models/logo_multigpu.py writes <out-dir>/report.json {train_archs, eval_arch, seed, method, best_epoch,
  scores:{val|train_val_kernels|double_ood|all: {regret_h4, kernels, rows, ...}}} (+ optional comparisons.json)."""
  ms = []
  for p in sorted(Path(multistep_dir).glob("**/summary.json")) if Path(multistep_dir).exists() else []:
    try: d = json.loads(p.read_text())
    except Exception: continue
    modes = d.get("modes") or {}
    lr = modes.get("latent_rollout") or {}
    ood = (lr.get("test_ood") or {}).get("regret") or {}
    hs = [(int(k[1:]), ood[k]) for k in sorted(ood) if re.fullmatch(r"H\d+", k) and finite(ood[k])]
    if not hs: continue
    inp.load(p)
    val = ((lr.get("val") or {}).get("regret") or {})
    ms.append({"name": d.get("name") or p.parent.name, "arch": d.get("arch"), "file": rel(p), "test_ood": hs,
               "val": [(int(k[1:]), val[k]) for k in sorted(val) if re.fullmatch(r"H\d+", k) and finite(val[k])],
               "mean_H1_4_test_ood": ood.get("mean_H1_4"), "n_kernels_test_ood": ood.get("n_kernels"),
               "spearman_test_ood": (lr.get("test_ood") or {}).get("spearman"), "init": (d.get("init") or {}).get("init")})
  reps = []
  for p in sorted(Path(logo_dir).glob("**/report.json")) if Path(logo_dir).exists() else []:
    try: d = json.loads(p.read_text())
    except Exception: continue
    sc = d.get("scores") or {}
    if not (d.get("eval_arch") and d.get("method") and sc): continue
    inp.load(p)
    reps.append({"file": rel(p), "method": d["method"], "eval_arch": d["eval_arch"], "train_archs": d.get("train_archs"), "seed": d.get("seed"),
                 "same_kernel_new_gpu": (sc.get("train_val_kernels") or {}).get("regret_h4"), "double_ood": (sc.get("double_ood") or {}).get("regret_h4"),
                 "n_same": (sc.get("train_val_kernels") or {}).get("kernels"), "n_double": (sc.get("double_ood") or {}).get("kernels")})
  agg = {}
  for r in reps:
    for cohort in ("same_kernel_new_gpu", "double_ood"):
      if finite(r[cohort]): agg.setdefault(("+".join(r["train_archs"] or []) + " \u2192 " + r["eval_arch"], cohort, r["method"]), []).append((r["seed"], r[cohort], r["n_same" if cohort.startswith("same") else "n_double"]))
  logo = [{"fold": a, "eval_arch": a.split(" ")[-1], "cohort": c, "method": m, "mean": mean_std([v for _, v, _ in L])[0], "std": mean_std([v for _, v, _ in L])[1],
           "n_seeds": len(L), "n_kernels": max((n or 0) for *_, n in L)} for (a, c, m), L in sorted(agg.items())]
  folds = {}
  for r in reps: folds.setdefault(("+".join(r["train_archs"] or []), r["eval_arch"]), set()).add((r["method"], r["seed"]))
  sys.path.insert(0, str(Path(__file__).resolve().parent))
  import build_benchmarks as B
  per_fold = len(B.LOGO_METHODS) * len(B.LOGO_SEEDS)
  return {"multistep": ms, "logo": logo, "logo_reports": len(reps), "logo_expected": len(B.LOGO_FOLDS) * per_fold,
          "logo_folds_complete": sum(len(v) >= per_fold for v in folds.values())}


LOGO_COL = {"JEPA_SSL": C["sel"], "JEPA_scratch": C["jepa"], "B2_AB2": C["b2"]}


def fig4_render(D: dict, path: Path) -> str:
  W = 1500
  s = SVG(W, 100, "V2-B multi-step open-loop latent planning and V2-C multi-GPU LOGO transfer",
          "Per-horizon open-loop regret, offline ranking/validity vs v1, live Colab L4 search, and leave-one-GPU-architecture-out regret@H4 per fold.")
  Lv = D.get("live")
  live_sub = f"C: live search on {Lv['name']} (same {Lv['n']} OOD kernels)" if Lv else "C: live search"
  top = header(s, "Multi-step open-loop latent planning (V2-B) & leave-one-GPU-architecture-out transfer (V2-C)", [
    "A: test-OOD top-1 latent-rollout regret vs planning horizon (solid = test OOD, dashed = val). B: offline test-OOD row Spearman / validity AUROC vs v1 (mean \u00b1 std over seeds).",
    f"{live_sub} \u2014 bars = geomean speedup, badge = wall % of BEAM=4. D: LOGO regret@H4 on the held-out architecture, per fold & cohort."])
  palette = [C["jepa"], C["sel"], C["b2"], C["probe"], C["sky"], C["pink"], C["beam"]]
  ry = top + 80; ph = 290
  ax0, aw = 90, 390
  panel_title(s, 28, ry - 34, "A", "Open-loop regret vs planning horizon")
  ms = D["multistep"]; ly = ry + ph + 56
  if ms:
    allv = [v for m in ms for _, v in m["test_ood"] + m["val"]]
    Hs = sorted({h for m in ms for h, _ in m["test_ood"] + m["val"]})
    yt = nice_ticks(0, max(allv) * 1.15, 5)
    ax = Axis(s, ax0, ry, aw, ph, 0.0, yt[-1], xlo=min(Hs) - 0.4, xhi=max(Hs) + 0.4)
    ax.ygrid(yt, lambda t: f"{t:.2f}", "top-1 regret \u2193")
    ax.xgrid(Hs, lambda t: f"H{t:g}", "planning horizon (open-loop latent steps)")
    for i, m in enumerate(ms):
      col = palette[i % len(palette)]
      s.path([(ax.X(h), ax.Y(v)) for h, v in m["test_ood"]], col, sw=2.2)
      if m["val"]: s.path([(ax.X(h), ax.Y(v)) for h, v in m["val"]], col, sw=1.5, dash="5 4")
      for h, v in m["test_ood"]: s.marker(ax.X(h), ax.Y(v), "circle", col, r=4.2)
      tail = f" (OOD H1\u20134 {m['mean_H1_4_test_ood']:.4f})" if finite(m.get("mean_H1_4_test_ood")) else ""
      legend(s, ax0 - 50, ly, [(m["name"] + tail, col, "line")], size=10.5); ly += 16
    ax.frame()
  else:
    s.text(ax0 + aw / 2, ry + ph / 2, "V2-B multistep summary.json not on disk yet", size=13, fill=C["muted"], anchor="middle", italic=True)
  # ---------------- B offline headline
  O = D.get("offline")
  bx = 600; bw = 170
  panel_title(s, bx - 60, ry - 34, "B", "Offline test-OOD ranking & validity")
  ly2 = ry + ph + 56
  if O:
    for k, (met, title) in enumerate((("spearman", "row Spearman \u03c1 \u2191"), ("valid_auroc", "validity AUROC \u2191"))):
      x0 = bx + k * (bw + 70)
      bars = [b for b in O if finite(b.get(met))]
      lo = min(b[met] - (b.get(met + "_std") or 0) for b in bars); hi = max(b[met] + (b.get(met + "_std") or 0) for b in bars)
      yt = nice_ticks(lo - (hi - lo) * 0.6, hi + (hi - lo) * 0.5, 4)
      ax = Axis(s, x0, ry, bw, ph, yt[0], yt[-1])
      ax.ygrid(yt, tick_fmt(yt))
      s.text(x0 + bw / 2, ry - 8, title, size=11.5, weight=650, anchor="middle")
      gw = bw / len(bars); bwid = gw * 0.68
      for i, b in enumerate(bars):
        x = x0 + gw * i + (gw - bwid) / 2
        s.rect(x, ax.Y(b[met]), bwid, ax.Y(yt[0]) - ax.Y(b[met]), b["color"], rx=2)
        sd = b.get(met + "_std")
        if sd: s.line(x + bwid / 2, ax.Y(b[met] - sd), x + bwid / 2, ax.Y(b[met] + sd), C["text"], 1.1)
        s.text(x + bwid / 2 + 3.5, ax.Y(b[met] + (sd or 0)) - 4, f"{b[met]:.4f}", size=9.5, anchor="start", rotate=-90, weight=600)
      ax.frame()
    for b in O:
      legend(s, bx - 40, ly2, [(b["label"], b["color"], "bar")], size=10.5); ly2 += 16
  # ---------------- C live L4
  Lv = D.get("live")
  cx0, cw = 1110, 360
  panel_title(s, cx0 - 60, ry - 34, "C", f"Live search \u00b7 {Lv['name']} \u00b7 n={Lv['n']}" if Lv else "Live search")
  ly3 = ry + ph + 56
  if Lv:
    bars = Lv["bars"]
    yt = nice_ticks(0, max(b["speedup"] for b in bars) * 1.25, 5)
    ax = Axis(s, cx0, ry, cw, ph, 0.0, yt[-1])
    ax.ygrid(yt, lambda t: f"{t:g}\u00d7")
    s.line(cx0, ax.Y(1.0), cx0 + cw, ax.Y(1.0), C["muted"], 1.1, dash="4 3")
    gw = cw / len(bars); bwid = gw * 0.6
    for i, b in enumerate(bars):
      x = cx0 + gw * i + (gw - bwid) / 2
      s.rect(x, ax.Y(b["speedup"]), bwid, ax.Y(0) - ax.Y(b["speedup"]), b["color"], rx=2)
      s.text(x + bwid / 2 + 3.5, ax.Y(b["speedup"]) - 4, f"{b['speedup']:.3f}\u00d7", size=10, anchor="start", rotate=-90, weight=650)
      s.rect(x - 4, ry + ph + 6, bwid + 8, 17, "#f3f4f6", stroke=C["grid"], rx=8)
      s.text(x + bwid / 2, ry + ph + 18, f"{b['wall_pct']:.1f}%", size=9.5, anchor="middle", fill=C["sub"], weight=600)
    ax.frame()
    ly3 += 4
    for b in bars:
      legend(s, cx0 - 40, ly3, [(b["label"], b["color"], "bar")], size=10.5); ly3 += 16
  # ---------------- D LOGO
  Lg = D["logo"]
  y0 = max(ly, ly2, ly3) + 60; dh = 250
  panel_title(s, 28, y0 - 34, "D", "LOGO: regret@H4 on the held-out GPU architecture (mean \u00b1 std over seeds)"
              + (f" \u00b7 {D['logo_reports']}/{D['logo_expected']} runs, {D['logo_folds_complete']} complete fold(s)" if D.get("logo_expected") else ""))
  if Lg:
    groups = []
    for r in Lg:
      g = (r["fold"], r["cohort"])
      if g not in groups: groups.append(g)
    methods = [m for m in ("JEPA_SSL", "JEPA_scratch", "B2_AB2") if any(r["method"] == m for r in Lg)] + sorted({r["method"] for r in Lg} - set(LOGO_COL))
    hi = max(r["mean"] + (r["std"] or 0) for r in Lg)
    yt = nice_ticks(0, hi * 1.3, 5)
    dw = W - 90 - 40
    ax = Axis(s, 90, y0, dw, dh, 0.0, yt[-1])
    ax.ygrid(yt, lambda t: f"{t:.3f}", "regret@H4 \u2193")
    gw = dw / len(groups); bwid = min(30, gw / (len(methods) + 1.4))
    for gi, (fold, coh) in enumerate(groups):
      cx = 90 + gw * (gi + 0.5)
      if gi: s.line(90 + gw * gi, y0 + dh, 90 + gw * gi, y0 + dh + 44, C["grid"], 1)
      for mi, m in enumerate(methods):
        r = next((r for r in Lg if r["fold"] == fold and r["cohort"] == coh and r["method"] == m), None)
        if not r: continue
        x = cx + (mi - (len(methods) - 1) / 2) * (bwid + 4) - bwid / 2
        col = LOGO_COL.get(m, palette[(mi + 3) % len(palette)])
        s.rect(x, ax.Y(r["mean"]), bwid, ax.Y(0) - ax.Y(r["mean"]), col, rx=2)
        if r["std"]: s.line(x + bwid / 2, ax.Y(r["mean"] - r["std"]), x + bwid / 2, ax.Y(r["mean"] + r["std"]), C["text"], 1.1)
        s.text(x + bwid / 2 + 3.5, ax.Y(r["mean"] + (r["std"] or 0)) - 4, f"{r['mean']:.4f} (s={r['n_seeds']})", size=9, anchor="start", rotate=-90, weight=600)
      nk = max((r["n_kernels"] for r in Lg if r["fold"] == fold and r["cohort"] == coh), default=0)
      s.text(cx, y0 + dh + 16, fold, size=10.5, weight=650, anchor="middle")
      s.text(cx, y0 + dh + 30, ("same kernels, new GPU" if coh.startswith("same") else "double OOD") + f" \u00b7 k={nk}", size=9.5, fill=C["muted"], anchor="middle")
    ax.frame()
    legend(s, 90, y0 + dh + 64, [(m, LOGO_COL.get(m, palette[(i + 3) % len(palette)]), "bar") for i, m in enumerate(methods)], size=11)
    y0 += dh + 64
  else:
    s.text(W / 2, y0 + dh / 2, "V2-C LOGO report.json not on disk yet", size=13, fill=C["muted"], anchor="middle", italic=True); y0 += dh
  s.h = int(y0 + 40)
  s.text(28, s.h - 12, "Source: runs/v2/multistep/**/summary.json (+ v2_multistep_summary.json), runs/phase2 offline rows, runs/v2/selective_{5060ti,l4,a100}/search_bench_*.json, "
         "runs/v2/logo/results/*/report.json; SHA-256 in figures_manifest.json", size=10, fill=C["muted"])
  return write_svg(s, path)


def fig4_extras(inp: Inputs) -> dict:
  v2 = load_v2(inp); out: dict = {"offline": None, "live": None}
  ms = v2.get("multistep")
  if ms:
    main = ((ms["groups"].get("main") or {}).get("cells") or {}); scr = ((ms["groups"].get("ablation_init_scratch") or {}).get("cells") or {})
    bars = []
    for k, lab, col in (("C_AB2_lat", "v1 Graph-JEPA latent_rollout", C["sky"]), ("C_AB2_enc", "v1 Graph-JEPA encoder_score", C["jepa"])):
      r = ms["v1_ref"].get(k)
      if r: bars.append({"label": lab, "color": col, "spearman": r["spearman"], "valid_auroc": r["valid_auroc"]})
    for cells, lab, col in ((main, "V2-MultiStep SSL latent_rollout", C["sel"]), (scr, "V2-MultiStep scratch latent_rollout", C["b2"])):
      sp, au = cells.get("latent_rollout@test_ood:spearman"), cells.get("latent_rollout@test_ood:valid_auroc")
      if sp and au:
        bars.append({"label": f"{lab} ({sp['n']} seed{'s' if sp['n'] > 1 else ''})", "color": col, "spearman": sp["mean"], "spearman_std": sp["std"] if sp["n"] > 1 else None,
                     "valid_auroc": au["mean"], "valid_auroc_std": au["std"] if au["n"] > 1 else None})
    out["offline"] = bars or None
  pref = {"a100": 0, "l4": 1, "rtx5060ti": 2}
  for t in sorted(v2["selective"], key=lambda x: pref.get(x["key"], 9)):
    v = (t.get("highlights") or {}).get("v2b_live")
    if not v: continue
    R = t["runs"]
    spec = [(v["latent_tag"], "V2-B latent_rollout K=4 (open loop)", C["pink"]), (v.get("encoder_tag"), "V2-B encoder_score K=4 (same ckpt)", C["probe"]),
            ("jepa_ab2_encoder_k4_cal", "v1 Graph-JEPA encoder K=4", C["jepa"]), (v.get("b2_k4_tag"), "B2_AB2 K=4", C["b2"]), (v.get("b2_k8_tag"), "B2_AB2 K=8", "#92400e")]
    bars = [{"tag": tg, "label": lab, "color": col, "speedup": R[tg]["gmean"], "wall_pct": R[tg]["wall_pct"]} for tg, lab, col in spec if tg in R]
    out["live"] = {"name": t["name"], "n": t["n_ref_kernels"], "bars": bars, "highlight": v}
    break
  return out


# ================================================================================================ FIG 5 Tier-2 E2E
def _rows(d) -> list[dict]:
  return [r for r in (d.get("rows") or []) if isinstance(r, dict) and finite(r.get("speedup_x")) and r.get("workload")]


def _item_key(r): return (r["workload"], r["dtype"])


def fig5_data(inp: Inputs) -> dict:
  T2 = RUNS / "tier2"; R3 = RUNS / "v2" / "round3"
  out: dict = {"cuda": [], "metal": None, "colab": []}
  def series_from(p: Path, label, color, kind="bar", note=None):
    d = inp.load(p); rows = _rows(d)
    return {"label": label, "color": color, "kind": kind, "file": rel(p), "dev": d.get("dev", "CUDA"),
            "base": d.get("base_repo"), "patch": d.get("patch_repo"), "note": note,
            "rows": {f"{r['workload']}:{r['dtype']}": {"speedup": r["speedup_x"], "valid": bool(r.get("valid")), "allclose": r.get("allclose"),
                                                     "dtype_match": r.get("dtype_match")} for r in rows}}
  r2c, r2p = T2 / "e2e_combined-v2-coalesced.json", T2 / "e2e_combined-v2-coalesced_ptx.json"
  if r2c.exists(): out["cuda"].append(series_from(r2c, "Round 2 combined-v2-coalesced \u00b7 CUDA (NVRTC)", C["jepa"]))
  if r2p.exists(): out["cuda"].append(series_from(r2p, "Round 2 combined-v2-coalesced \u00b7 CUDA:PTX", C["sky"]))
  direct = sorted(R3.glob("e2e_vs_stock_*_cuda.json")) if R3.exists() else []
  direct = sorted(direct, key=lambda p: ("metal-safe" not in p.name, p.name))
  if direct:
    tag = direct[0].name[len("e2e_vs_stock_"):-len("_cuda.json")]
    out["cuda"].append(series_from(direct[0], f"Round 3 {tag} \u00b7 CUDA (vs stock)", C["sel"]))
    ptx = direct[0].with_name(direct[0].name.replace("_cuda.json", "_ptx.json"))
    if ptx.exists(): out["cuda"].append(series_from(ptx, f"Round 3 {tag} \u00b7 CUDA:PTX (vs stock)", C["probe"]))
  elif r2c.exists():
    # no direct R3-vs-stock file yet: chain the measured R3-vs-R2 ratio onto the measured R2-vs-stock ratio (clearly labelled)
    cands = sorted(R3.glob("e2e_vs_cv2_*.json")) if R3.exists() else []
    cands = sorted(cands, key=lambda p: ("combined" not in p.name, p.name))
    if cands:
      base = out["cuda"][0]; rr = series_from(cands[0], "", C["sel"])
      tag = cands[0].stem[len("e2e_vs_cv2_"):]
      ch = {k: {"speedup": base["rows"][k]["speedup"] * v["speedup"], "valid": v["valid"] and base["rows"][k]["valid"], "allclose": v["allclose"],
                "r3_vs_r2": v["speedup"]} for k, v in rr["rows"].items() if k in base["rows"]}
      out["cuda"].append({**rr, "label": f"Round 3 candidate {tag} \u00b7 CUDA (chained: R2/stock \u00d7 R3/R2)", "kind": "hatch", "rows": ch,
                          "note": "chained estimate from two separate ABA-free measurements; replaced automatically by e2e_vs_stock_*_cuda.json"})
  # Metal
  mp, mb = RUNS / "v2" / "metal" / "metal_e2e.json", RUNS / "v2" / "metal" / "metal_e2e_bf16_supplementary.json"
  alt = RUNS / "v2" / "metal_e2e" / "metal_e2e.json"
  if not mp.exists() and alt.exists(): mp = alt
  if mp.exists():
    rows, meta, perp = [], None, {}
    for p in (mp, mb):
      if not p.exists(): continue
      d = inp.load(p); meta = meta or d
      for r in _rows(d): rows.append({**{k: r.get(k) for k in ("workload", "dtype", "patch", "speedup_x", "significance", "valid", "allclose", "step_ms_base", "step_ms_patch")}, "file": rel(p)})
      for k, v in (d.get("per_patch") or {}).items(): perp.setdefault(k, {})[p.name] = {kk: v.get(kk) for kk in ("geomean_speedup_valid", "total_step_speedup_valid", "faster", "slower", "valid", "rows")}
    out["metal"] = {"device": meta.get("device"), "tinygrad_sha": meta.get("tinygrad_sha"), "patches": meta.get("patches"),
                    "repeats": (meta.get("hygiene") or {}).get("repeats"), "seeds": (meta.get("hygiene") or {}).get("seeds"), "rows": rows, "per_patch": perp}
  # Colab L4 / A100 / G4 (pending V2-D)
  cdir = RUNS / "v2" / "tier2_e2e"
  if cdir.exists():
    for p in sorted(cdir.glob("**/*.json")):
      try: d = json.loads(p.read_text())
      except Exception: continue
      rows = _rows(d)
      if not rows: continue
      inp.load(p)
      gpu = d.get("gpu_name") or d.get("gpu") or d.get("device_name") or (d.get("gpu_environment") or {}).get("name") or p.stem
      out["colab"].append({"label": f"{gpu} \u00b7 {d.get('dev', 'CUDA')} \u00b7 {Path(str(d.get('patch_repo', ''))).name or p.stem}", "file": rel(p),
                           "rows": {f"{r['workload']}:{r['dtype']}": {"speedup": r["speedup_x"], "valid": bool(r.get("valid"))} for r in rows}})
  out["arch4"], out["metal_guard"] = fig5_v2(inp)
  return out


def _items_sorted(keys):
  dorder = {"bf16": 0, "fp16": 1, "fp32": 2}
  return sorted(keys, key=lambda k: (WORKLOAD_ORDER.index(k.split(":")[0]) if k.split(":")[0] in WORKLOAD_ORDER else 99, dorder.get(k.split(":")[1], 9)))


def _item_label(k):
  w, dt = k.split(":"); return WORKLOAD_LABEL.get(w, w), dt


def _bar_panel(s: SVG, x0, y0, w, h, items, series, title_letter, title, sub, label_min=0.0):
  """series: [{label,color,kind,rows:{item:{speedup, ...}}, fills:{item:color}}]; log-y bars anchored at 1.0x."""
  vals = [v["speedup"] for sr in series for it, v in sr["rows"].items() if it in items and finite(v.get("speedup"))]
  lo, hi = min(vals + [1.0]), max(vals + [1.0])
  ylo, yhi = lo / (1.45 if lo < 0.8 else 1.15), hi * 1.25
  ax = Axis(s, x0, y0, w, h, ylo, yhi, ylog=True)
  panel_title(s, x0 - 68, y0 - 34, title_letter, title, sub)
  ax.ygrid(log_ticks(ylo, yhi), lambda t: f"{t:g}\u00d7", "whole-block step speedup vs stock (log)")
  s.line(x0, ax.Y(1.0), x0 + w, ax.Y(1.0), C["text"], 1.3)
  s.text(x0 + w + 4, ax.Y(1.0) + 4, "stock 1.0\u00d7", size=10, fill=C["muted"])
  gw = w / max(1, len(items)); nb = len(series); bw = min(30, gw / (nb + 0.9))
  for i, it in enumerate(items):
    cx = x0 + gw * (i + 0.5)
    if i: s.line(x0 + gw * i, y0 + h, x0 + gw * i, y0 + h + 30, C["grid"], 1)
    for j, sr in enumerate(series):
      v = sr["rows"].get(it)
      if not v or not finite(v.get("speedup")): continue
      sp = v["speedup"]; x = cx + (j - (nb - 1) / 2) * (bw + 2) - bw / 2
      fill = (sr.get("fills") or {}).get(it) or (sr.get("pattern") if sr.get("kind") == "hatch" else sr["color"])
      stroke = sr["color"] if sr.get("kind") == "hatch" else None
      if not v.get("valid", True): fill, stroke = "#ffffff", sr["color"]
      y1, y2 = ax.Y(max(sp, 1.0)), ax.Y(min(sp, 1.0))
      s.rect(x, y1, bw, max(0.8, y2 - y1), fill, stroke=stroke, sw=1.1, rx=1.5)
      if abs(math.log(sp)) >= math.log(1 + label_min):
        lbl = f"{sp:.2f}\u00d7" if abs(sp - 1) >= 0.005 else f"{sp:.3f}\u00d7"
        lh = text_w(lbl, 9.5) + 4
        # Place below bar only when it fits cleanly inside the plot frame above the x-axis labels; otherwise place above the 1.0x baseline
        put_below = (sp < 1.0) and (y2 + 4 + lh < y0 + h - 2)
        ty = (y2 + 4) if put_below else (y1 - 4)
        s.text(x + bw / 2 + 3.4, ty, lbl, size=9.5, anchor="end" if put_below else "start",
               rotate=-90, fill=C["bad"] if sp < 1 and (sr.get("fills") or {}).get(it) == C["bad"] else C["text"], weight=600)
    wl, dt = _item_label(it)
    s.text(cx, y0 + h + 15, wl, size=10.5, weight=650, anchor="middle")
    s.text(cx, y0 + h + 28, dt, size=10, fill=C["muted"], anchor="middle")
  ax.frame()
  return ax


def fig5_v2(inp: Inputs):
  v2 = load_v2(inp); T = v2["tier2"]["targets"]; P = "v2-r3-metal-safe"
  pal = {"rtx5060ti": C["sel"], "l4": C["jepa"], "a100": C["b2"], "apple_m1_max_metal": C["pink"]}
  def rowmap(rows): return {f"{r['workload']}:{r['dtype']}": {"speedup": r["speedup_x"], "valid": bool(r.get("valid"))} for r in rows if finite(r.get("speedup_x"))}
  arch4 = []
  for t in T:
    e = t["e2e"].get(P) or {}
    if not e: continue
    rows = [r for x in e.values() for r in x["rows"]] if t["vendor"] == "Apple" else e.get("CUDA (NVRTC)", next(iter(e.values())))["rows"]
    rr = rowmap(rows); g = gmean([v["speedup"] for v in rr.values() if v["valid"]]); nv = sum(v["valid"] for v in rr.values())
    sm = f", {int(t['sms'])} SMs" if finite(t.get("sms")) else ""
    arch4.append({"key": t["key"], "label": f"{t['name']} ({t['arch']}{sm}) \u00b7 geomean {g:.3f}\u00d7 over {nv}/{len(rr)} valid rows", "color": pal.get(t["key"], C["probe"]),
                  "rows": rr, "geomean_valid": g, "n_valid": nv, "n": len(rr)})
  guard = []
  metal = next((t for t in T if t["vendor"] == "Apple"), None)
  if metal:
    pc = {"p1-tc-multi-reduce": C["jepa"], "p2-p4-coalesced": C["sky"], "combined-v2-coalesced": C["b2"], P: C["sel"]}
    for patch, files in metal["e2e"].items():
      rr = rowmap([r for x in files.values() for r in x["rows"]])
      slow = {x["item"] for f in files.values() for x in f["slower_rows"]}
      g = gmean([v["speedup"] for v in rr.values() if v["valid"]])
      guard.append({"patch": patch, "label": f"{patch} \u00b7 geomean {g:.3f}\u00d7 \u00b7 {len(slow)} significant regression(s) over {len(rr)} rows",
                    "color": pc.get(patch, C["probe"]), "rows": rr, "fills": {k: C["bad"] for k in rr if k in slow}, "n_slower": len(slow), "geomean_valid": g})
  return arch4, guard


def fig5_render(D: dict, path: Path) -> str:
  W = 1480; ph = 250
  s = SVG(W, 100, "Closed-loop compiler-code RSI: whole-block TinyJit end-to-end speedups across 4 architectures",
          "Grouped bars of whole-block @TinyJit step-time speedup vs stock tinygrad per architecture, Metal guard panel, and local Round 2 to Round 3.")
  top = header(s, "Tier 2 closed-loop compiler-code RSI \u2014 whole-block @TinyJit end-to-end speedups vs stock tinygrad", [
    "Median step time over 15 timed repeats (3 warmup) per block, 96 MiB L2 scrub, Device.synchronize around every step, BEAM=0, outputs allclose + dtype-matched vs stock.",
    "Log-scale bars anchored at stock = 1.0\u00d7. Outline-only bar = drift-rejected / invalid row (excluded from geomeans, never clamped). Crimson = statistically separated regression."])
  y = top + 30
  panels = []
  if D.get("arch4"): panels.append(("arch4", D["arch4"], "Round 3 v2-r3-metal-safe vs stock across 4 architectures / 2 vendors", None, 0.005))
  if D.get("metal_guard"): panels.append(("guard", D["metal_guard"], "Apple M1 Max Metal: p1 regressions vs v2-r3-metal-safe guard (ABA-bracketed)", None, 0.03))
  if D.get("cuda"): panels.append(("cuda", D["cuda"], "Local RTX 5060 Ti (sm_120): Round 2 \u2192 Round 3, CUDA (NVRTC) and CUDA:PTX", None, 0.005))
  for i, (kind, series, title, sub, lm) in enumerate(panels):
    for sr in series:
      if sr.get("kind") == "hatch": sr["pattern"] = s.hatch(f"h{i}", sr["color"])
    items = _items_sorted({k for sr in series for k in sr["rows"]})
    _bar_panel(s, 100, y + 40, W - 200, ph, items, series, chr(ord("A") + i), title, sub, label_min=lm)
    ly = y + 40 + ph + 56
    for sr in series:
      g = gmean([v["speedup"] for v in sr["rows"].values() if v["valid"]])
      lab = sr["label"] if kind != "cuda" else f"{sr['label']} \u00b7 geomean {g:.3f}\u00d7 (valid rows)"
      legend(s, 100, ly, [(lab, sr["color"], ("hatch:" + sr["pattern"]) if sr.get("kind") == "hatch" else "bar")], size=11); ly += 17
    y = ly + 34
  s.h = int(y + 10)
  s.text(28, s.h - 12, "Source: runs/v2/round3/e2e_vs_stock_*.json, runs/v2/tier2_e2e/{l4,a100}/e2e_*.json, runs/v2/metal/metal_e2e*.json, runs/tier2/e2e_*.json; "
         "SHA-256 in figures_manifest.json", size=10, fill=C["muted"])
  return write_svg(s, path)



# ================================================================================================ v2.1 FIGS 6-8 (data: eval/v21_summary.py)
V21_WL = {"llama_decode": "Llama decode", "llama_prefill": "Llama prefill", "resnet18_train": "ResNet-18 train", "mnist_convnet_train": "MNIST convnet train"}
V21_WL_ORDER = list(V21_WL)
_V21_CACHE: dict = {}


def load_v21(inp: Inputs) -> dict:
  """Single cached call into the CPU-only aggregator; every input file + SHA-256 is attached to the figure's manifest entry."""
  if "v" not in _V21_CACHE:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import v21_summary
    _V21_CACHE["v"] = v21_summary.build_summary(LAB)
  v = _V21_CACHE["v"]
  for it in v["inputs"]: inp.files[rel(LAB / it["path"])] = it["sha256"]
  return v


def _v21_items(keys) -> list[str]:
  dorder = {"bf16": 0, "fp16": 1, "fp32": 2}
  return sorted(set(keys), key=lambda k: (V21_WL_ORDER.index(k.split(":")[0]) if k.split(":")[0] in V21_WL_ORDER else 99, k.split(":")[0], dorder.get(k.split(":")[1], 9), k))


def _vbar_axis(s: SVG, x0, y0, w, h, cats, series, ylo, yhi, ylab, fmtv, tickfmt, ylog=False, ref=None, ref_label=None, stars=None):
  """Grouped vertical bars; series: [{label,color,vals:{cat:v}, outline:{cat:bool}}]. Value labels rotated (never collide)."""
  ax = Axis(s, x0, y0, w, h, ylo, yhi, ylog=ylog)
  ticks = log_ticks(ylo, yhi) if ylog else nice_ticks(ylo, yhi, 5)
  ticks = [t for t in ticks if ylo - 1e-9 <= t <= yhi + 1e-9]
  ax.ygrid(ticks, tickfmt, ylab)
  if ref is not None:
    s.line(x0, ax.Y(ref), x0 + w, ax.Y(ref), C["text"], 1.2, dash="4 3")
    if ref_label: s.text(x0 + w + 4, ax.Y(ref) + 4, ref_label, size=10, fill=C["muted"])
  gw = w / max(1, len(cats)); nb = len(series); bw = min(34, gw / (nb + 0.8))
  base = ref if (ref is not None and ylog) else ylo
  for i, (ck, clab) in enumerate(cats):
    cx = x0 + gw * (i + 0.5)
    for j, sr in enumerate(series):
      v = sr["vals"].get(ck)
      if not finite(v): continue
      x = cx + (j - (nb - 1) / 2) * (bw + 3) - bw / 2
      y1, y2 = ax.Y(max(v, base)), ax.Y(min(v, base))
      out = (sr.get("outline") or {}).get(ck)
      s.rect(x, y1, bw, max(0.8, y2 - y1), "#ffffff" if out else sr["color"], stroke=sr["color"] if out else None, sw=1.4, rx=1.5)
      up = v >= base
      s.text(x + bw / 2 + 3.4, (y1 - 4) if up else (y2 + 4), fmtv(v), size=9.5, anchor="start" if up else "end", rotate=-90, weight=600)
      st = (stars or {}).get((sr["label"], ck))
      if st: s.text(x + bw / 2, y0 + h - 6, st, size=11, anchor="middle", weight=800, fill="#ffffff" if not out else sr["color"])
    lines = clab.split("\n")
    for li, ln in enumerate(lines):
      s.text(cx, y0 + h + 16 + 13 * li, ln, size=10.5 if li == 0 else 10, weight=650 if li == 0 else 400, fill=C["text"] if li == 0 else C["muted"], anchor="middle")
  ax.frame()
  return ax


# ---------------------------------------------------------------- fig6
def fig6_data(inp: Inputs) -> dict | None:
  v = load_v21(inp)
  live, off = v["h1"]["live"], v["h1"]["offline"]
  gpus = {g: G for g, G in live["gpus"].items() if G["n_present"]}
  if not gpus: return None
  return {"gpus": gpus, "offline": off, "t4": live.get("t4"), "h100": live.get("h100")}


def fig6_render(D: dict, path: Path) -> str:
  W = 1480
  s = SVG(W, 100, "v2.1-H1 causal isolation: SIGReg x world model x InvDyn, live cross-GPU transfer on L4 and A100",
          "Grouped bars of live geomean speedup and bad-candidate rate per causal cell on Colab L4 and A100, plus offline test_ood / virgin regret per cell.")
  gl = [G["name"] for G in D["gpus"].values()]
  top = header(s, "v2.1-H1 \u2014 Causal isolation of SIGReg \u00d7 world model \u00d7 InvDyn (weights trained on sm_120 only, zero target-GPU training)", [
    f"Live: n=60 held-out OOD kernels per cell on {' and '.join(gl)}, encoder_score K=4 calibrated, BEAM=4 reference; geomean of speedup vs tinygrad heuristic.",
    "\u2605 inside a bar = full JEPA_AB2 is faster than that ablation by paired Wilcoxon (p<0.05) on the same kernels. Offline: median [IQR] over seeds, regret@H4 (lower is better)."])
  cells = list(next(iter(D["gpus"].values()))["cells"])
  labs = {k: next(iter(D["gpus"].values()))["cells"][k]["label"] for k in cells}
  sub = {k: ("SIGReg " + ("\u2713" if c.get("sigreg") else "\u2717") + " \u00b7 WM " + ("\u2713" if c.get("world_model") else "\u2717"))
         for k, c in next(iter(D["gpus"].values()))["cells"].items()}
  cats = [(k, f"{labs[k]}\n{sub[k]}") for k in cells]
  gcol = {"l4": C["jepa"], "a100": C["b2"]}
  series = [{"label": G["name"], "color": gcol.get(g, C["probe"]), "vals": {k: c.get("gmean_speedup") for k, c in G["cells"].items() if c.get("present")}} for g, G in D["gpus"].items()]
  stars = {}
  for g, G in D["gpus"].items():
    for k, p in G["paired_full_vs"].items():
      if p and finite(p["speedup"]["wilcoxon"].get("p")) and p["speedup"]["wilcoxon"]["p"] < 0.05 and p["speedup"]["ratio"] > 1: stars[(G["name"], k)] = "\u2605"
  y = top + 70; pw = 640; ph = 260
  vals = [v for sr in series for v in sr["vals"].values() if finite(v)]
  panel_title(s, 40, y - 30, "A", "Live geomean speedup vs heuristic (n=60)")
  _vbar_axis(s, 110, y, pw, ph, cats, series, 1.0, max(vals) * 1.18, "geomean speedup vs heuristic", lambda v: f"{v:.2f}\u00d7", lambda t: f"{t:g}\u00d7", stars=stars)
  bseries = [{"label": G["name"], "color": gcol.get(g, C["probe"]), "vals": {k: 100 * c["bad_rate"] for k, c in G["cells"].items() if c.get("present") and finite(c.get("bad_rate"))}} for g, G in D["gpus"].items()]
  bv = [v for sr in bseries for v in sr["vals"].values()]
  panel_title(s, 800, y - 30, "B", "Live bad-candidate rate (timed, num-ok, slower than heuristic)")
  _vbar_axis(s, 860, y, 560, ph, cats, bseries, 0.0, max(bv) * 1.25, "bad candidates (% of num-ok timed)", lambda v: f"{v:.1f}%", lambda t: f"{t:g}%")
  ly = y + ph + 52
  legend(s, 110, ly, [(f"{G['name']} ({G['sm']})", gcol.get(g, C["probe"]), "bar") for g, G in D["gpus"].items()], size=11.5)
  fx = []
  for g, G in D["gpus"].items():
    f = G.get("factorial_2x2") or {}
    if f: fx.append(f"{G['name']}: SIGReg effect within JEPA {f['sigreg_effect_within_jepa']:.3f}\u00d7 vs within B2 {f['sigreg_effect_within_b2']:.3f}\u00d7; "
                    f"world-model effect with SIGReg {f['world_model_effect_with_sigreg']:.3f}\u00d7 vs without {f['world_model_effect_without_sigreg']:.3f}\u00d7")
  for i, t in enumerate(fx): s.text(420, ly + 17 * i, t, size=11, fill=C["sub"])
  # panel C offline
  y2 = ly + 17 * max(1, len(fx)) + 70
  off = D["offline"]["cells"]
  okeys = list(off)
  panel_title(s, 40, y2 - 30, "C", "Offline regret@H4 per causal cell (sm_120 checkpoints; median [IQR] over available seeds)")
  allv = [x for c in off.values() for sp in ("test_ood", "virgin_ood") for q in [c["aggregate"][sp]["rollout_regret"]] if q for x in (q["q1"], q["q3"])]
  lo, hi = min(allv), max(allv); pad = (hi - lo) * 0.25
  ax = Axis(s, 110, y2, 1240, 200, max(0.0, lo - pad), hi + pad)
  _yt = [t for t in nice_ticks(max(0.0, lo - pad), hi + pad, 4) if max(0.0, lo - pad) - 1e-9 <= t <= hi + pad + 1e-9]
  ax.ygrid(_yt, tick_fmt(_yt), "regret@H4 (\u2193)")
  gw = 1240 / len(okeys)
  scol = {"test_ood": C["jepa"], "virgin_ood": C["sel"]}
  for i, k in enumerate(okeys):
    cx = 110 + gw * (i + 0.5)
    for j, sp in enumerate(("test_ood", "virgin_ood")):
      q = off[k]["aggregate"][sp]["rollout_regret"]
      if not q: continue
      xx = cx + (j - 0.5) * 46
      s.line(xx, ax.Y(q["q1"]), xx, ax.Y(q["q3"]), scol[sp], 2.2)
      s.marker(xx, ax.Y(q["median"]), "circle" if sp == "test_ood" else "diamond", scol[sp], r=5.5)
      s.text(xx + 9, ax.Y(q["median"]) + 4, f"{q['median']:.3f}", size=9.5, fill=C["sub"])
    s.text(cx, y2 + 200 + 16, k, size=10.5, weight=650, anchor="middle")
    s.text(cx, y2 + 200 + 29, f"n_seeds={off[k]['n_seeds']} \u00b7 eff. rank {off[k]['aggregate']['effective_rank']['median']:.1f}" if off[k]["aggregate"]["effective_rank"] else f"n_seeds={off[k]['n_seeds']}", size=10, fill=C["muted"], anchor="middle")
  ax.frame()
  ly2 = y2 + 200 + 58
  legend(s, 110, ly2, [("test_ood (n=881) median, IQR whisker", scol["test_ood"], "circle"), ("one-shot virgin OOD (n=240) median, IQR whisker", scol["virgin_ood"], "diamond")], size=11.5)
  notes = []
  t4, h100 = D.get("t4"), D.get("h100") or {}
  if t4: notes.append(f"Not shown: Colab T4 (sm_75) BEAM=4 reference stopped at {t4['beam4_reference_entries']}/{t4['expected']} kernels with {t4['n_clock_drift_gt3pct']}/{t4['beam4_reference_entries']} rejected for clock drift >3%; "
                      f"H100 allocation failed with HTTP 503 on {h100.get('n_http_503', 0)}/{h100.get('n_attempt_logs', 0)} attempts. No claims for either.")
  notes.append("Full JEPA_AB2 / B2_scratch live cells reuse the Phase-3 checkpoints; ablation cells are v2.1 retrains with identical recipe. One training run per live cell.")
  for i, t in enumerate(notes): s.text(28, ly2 + 30 + 16 * i, t, size=10.5, fill=C["sub"])
  s.h = int(ly2 + 30 + 16 * len(notes) + 26)
  s.text(28, s.h - 12, "Source: runs/phase3/{l4,a100}/search_bench_*.json, runs/v21/live_transfer/{l4,a100,t4}/, runs/v21/causal/results/, runs/track_c/g4_f100/; SHA-256 in figures_manifest.json",
         size=10, fill=C["muted"])
  return write_svg(s, path)


def _fig6_keys(D):
  return {"live": {g: {k: {f: c.get(f) for f in ("gmean_speedup", "pct_of_beam4", "wall_pct", "n_bad", "n_numok", "n_fallback")} for k, c in G["cells"].items() if c.get("present")}
                   | {"paired_wilcoxon_p": {k: p["speedup"]["wilcoxon"].get("p") for k, p in G["paired_full_vs"].items() if p}} for g, G in D["gpus"].items()},
          "offline_regret_median": {k: {sp: (c["aggregate"][sp]["rollout_regret"] or {}).get("median") for sp in ("test_ood", "virgin_ood")} | {"n_seeds": c["n_seeds"]}
                                    for k, c in D["offline"]["cells"].items()}}


# ---------------------------------------------------------------- fig7
def fig7_data(inp: Inputs) -> dict | None:
  v = load_v21(inp)
  h2 = v["h2"]
  if not h2.get("offline") and not h2["live"]["runs"]: return None
  return h2


def fig7_render(D: dict, path: Path) -> str:
  W = 1480
  s = SVG(W, 100, "v2.1-H2 uncertainty: 5-seed deep ensemble vs 1x JEPA divergence, and matched-horizon calibration of selective escalation",
          "Offline AURC per uncertainty signal on test_ood and virgin OOD; live escalation-rate and wall-time sweep over divergence normalisations; live speedup vs wall-time scatter.")
  top = header(s, "v2.1-H2 \u2014 5\u00d7 deep ensemble vs 1\u00d7 JEPA divergence, and fixing the selective-escalation horizon mismatch", [
    "A: area under the risk-coverage curve (regret, lower is better); \u03c4 / normalisation calibrated on val only. Cost = forward passes relative to one model.",
    "B, C: live RTX 5060 Ti (sm_120), same 60 OOD kernels; wall time as % of the BEAM=4 search wall time on the same kernels."])
  y = top + 70
  off = D.get("offline")
  if off:
    sp = [x for x in ("test_ood", "virgin_ood") if x in off["splits"]]
    keys = off["splits"][sp[0]]["key_signals"]
    rows_h = 24; ph = rows_h * len(keys)
    x0, pw = 330, 470
    panel_title(s, 40, y - 30, "A", "Offline selective-prediction AURC by signal")
    vals = [off["splits"][x]["signals"][k]["aurc"] for x in sp for k in keys if finite(off["splits"][x]["signals"][k].get("aurc"))]
    ax = Axis(s, x0, y, pw, ph, 0, 1, xlo=0.0, xhi=max(vals) * 1.22)
    ticks = [t for t in nice_ticks(0.0, max(vals) * 1.15, 4) if t <= max(vals) * 1.22 + 1e-12]
    ax.xgrid(ticks, tick_fmt(ticks), "AURC (regret, \u2193)")
    scol = {"test_ood": C["jepa"], "virgin_ood": C["sel"]}
    for i, k in enumerate(keys):
      yc = y + rows_h * (i + 0.5)
      cost = off["splits"][sp[0]]["signals"][k].get("cost_multiplier")
      s.text(x0 - 10, yc + 4, f"{k}  [{cost}\u00d7]", size=10.5, anchor="end", family="ui-monospace, SFMono-Regular, Menlo, monospace")
      for j, x in enumerate(sp):
        a = off["splits"][x]["signals"][k].get("aurc")
        if not finite(a): continue
        yy = yc - 5 + 10 * j
        s.rect(x0, yy - 4, ax.X(a) - x0, 8.5, scol[x], rx=1.5)
        s.text(ax.X(a) + 4, yy + 3.5, f"{a:.4f}", size=9, fill=C["sub"])
    ax.frame()
    legend(s, x0, y + ph + 52, [(f"{x} (n={off['splits'][x]['n_kernels']})", scol[x], "bar") for x in sp], size=11)
    rr = off["splits"][sp[0]].get("orthogonality_rho_range"); rv = off["splits"].get("virgin_ood", {}).get("orthogonality_rho_range")
    if rr: s.text(x0 - 290, y + ph + 74, f"JEPA divergence vs ensemble std Spearman \u03c1: test_ood {rr[0]:.2f}\u2013{rr[1]:.2f}" + (f", virgin {rv[0]:.2f}\u2013{rv[1]:.2f}" if rv else ""), size=10.5, fill=C["sub"])
    ybot_a = y + ph + 84
  else:
    ybot_a = y
  lv = D["live"]
  esc = lv["escalation_sweep"]
  if esc:
    cats = [(str(i), {"none": "raw div (v2)", "matched_h": f"matched-H {e['h_scaling']}", "per_step": "per-step div/H"}.get(e["norm"], e["norm"]) + f"\n{e['gmean_speedup']:.3f}\u00d7 GM")
            for i, e in enumerate(esc)]
    sr = [{"label": "escalation rate", "color": C["probe"], "vals": {str(i): 100 * e["escalation_rate"] for i, e in enumerate(esc)}},
          {"label": "wall % of BEAM=4", "color": C["b2"], "vals": {str(i): e["wall_pct"] for i, e in enumerate(esc)}}]
    panel_title(s, 900, y - 30, "B", "Live escalate_beam4 (q0.90): divergence normalisation sweep")
    _vbar_axis(s, 960, y, 460, 200, cats, sr, 0.0, 100.0, "% (kernels escalated / wall)", lambda v: f"{v:.1f}%", lambda t: f"{t:g}%")
    legend(s, 960, y + 200 + 52, [("kernels escalated to BEAM=4 (%)", C["probe"], "bar"), ("wall time, % of BEAM=4", C["b2"], "bar")], size=11)
    ybot_b = y + 200 + 64
  else:
    ybot_b = y
  # panel C scatter
  y3 = max(ybot_a, ybot_b) + 70
  runs = [r for r in lv["runs"] if finite(r.get("wall_pct")) and finite(r.get("gmean_speedup"))]
  if runs:
    panel_title(s, 40, y3 - 30, "C", "Live speedup vs search wall time (RTX 5060 Ti, n=60)")
    xs = [r["wall_pct"] for r in runs]; ys = [r["gmean_speedup"] for r in runs]
    xlo, xhi = 0.0, max(xs) * 1.08; ylo, yhi = min(ys) - 0.08, max(ys) + 0.06
    ax = Axis(s, 110, y3, 760, 300, ylo, yhi, xlo=xlo, xhi=xhi)
    yt = nice_ticks(ylo, yhi, 8); yt = [t for t in yt if ylo <= t <= yhi]
    ax.ygrid(yt, lambda t: f"{t:.2f}\u00d7", "geomean speedup vs heuristic")
    xt = nice_ticks(xlo, xhi, 6); xt = [t for t in xt if t <= xhi]
    ax.xgrid(xt, lambda t: f"{t:g}%", "search wall time, % of BEAM=4")
    def style(r):
      se = r["selective"]
      if se.get("ensemble_m"): return C["b2"], ("square" if se.get("mode") in (None, "none") else ("triangle" if abs((se.get("q_val") or 0) - 0.9) < 1e-9 else "diamond"))
      if se.get("mode") == "escalate_beam4": return C["probe"], {"none": "circle" if abs((se.get("q_val") or 0) - 0.9) < 1e-9 else "square", "matched_h": "triangle" if se.get("h_scaling") == "sqrt" else "diamond", "per_step": "star"}.get(se.get("norm") or "none", "circle")
      if se.get("mode") == "expand_k": return C["sel"], "triangle" if abs((se.get("q_val") or 0) - 0.9) < 1e-9 else "diamond"
      return (C["jepa"] if "JEPA" in r["label"] else C["beam"]), ("circle" if "K=4" in r["label"] else "square")
    items = []
    for r in runs:
      col, kind = style(r)
      s.marker(ax.X(r["wall_pct"]), ax.Y(r["gmean_speedup"]), kind, col, r=6.5)
      items.append((f"{r['label']} \u2014 {r['gmean_speedup']:.3f}\u00d7 @ {r['wall_pct']:.1f}%", col, kind))
    ax.frame()
    lx, lyy = 940, y3 + 4
    for it in items:
      legend(s, lx, lyy, [it], size=10.5); lyy += 19
    s.h = int(max(y3 + 300 + 60, lyy + 10) + 40)
  else:
    s.h = int(max(ybot_a, ybot_b) + 60)
  s.text(28, s.h - 12, "Source: runs/v21/h2_ensemble/ensemble_uncertainty.json, runs/v21/h2_live/search_bench_*.json, runs/v2/selective_5060ti/, runs/phase2/search_ab2/; SHA-256 in figures_manifest.json",
         size=10, fill=C["muted"])
  return write_svg(s, path)


def _fig7_keys(D):
  off = D.get("offline") or {}
  return {"offline_aurc": {sp: {k: S["signals"][k].get("aurc") for k in S["key_signals"]} for sp, S in (off.get("splits") or {}).items() if sp != "val"},
          "escalation_sweep": D["live"]["escalation_sweep"],
          "live": {r["label"]: {"gmean_speedup": r["gmean_speedup"], "wall_pct": r["wall_pct"], "n_escalated": r["n_escalated"], "ens_score_s": r["ens_score_s"]} for r in D["live"]["runs"]}}


# ---------------------------------------------------------------- fig8
def fig8_data(inp: Inputs) -> dict | None:
  v = load_v21(inp)
  h3, h4 = v["h3"], v["h4"]
  if not h4.get("real_model_5060ti") and not h3.get("rsi_closure"): return None
  return {"h3": h3, "h4": h4}


def fig8_render(D: dict, path: Path) -> str:
  W = 1480
  s = SVG(W, 100, "v2.1-H3/H4: real-model end-to-end speedups of the atomic tinygrad PRs and 2nd-order RSI closure",
          "Grouped log bars of whole-model @TinyJit step speedups per branch on RTX 5060 Ti and Tesla T4, and horizontal bars of the RSI closure ladder vs stock heuristic.")
  top = header(s, "v2.1-H3/H4 \u2014 Atomic tinygrad PRs on real models, and 2nd-order RSI closure on top of the Round-3 heuristic", [
    "A, B: median whole-model @TinyJit step time over timed repeats, 96 MiB L2 scrub, BEAM=0, vs unmodified tinygrad master. Outline bar = excluded row (allclose or clock-drift fail).",
    "C: geomean over the same 60 held-out OOD kernels on RTX 5060 Ti; every number is a measured run, compounded bars are measured directly against the stock heuristic."])
  y = top + 70
  h4, h3 = D["h4"], D["h3"]
  e2e = h4.get("real_model_5060ti") or {}
  pcol = {"pr1-coalesced-group-reduce": C["jepa"], "pr2-tc-multi-reduce": C["sky"], "pr3-tc-padded-fallback": C["probe"], "v21-r3-cap-guarded": C["sel"]}
  if e2e:
    items = _v21_items(k for v in e2e.values() for k in v["rows"])
    series = [{"label": f"{n} \u00b7 geomean {v['gmean_valid']:.3f}\u00d7 ({v['n_valid']}/{v['n_rows']} valid)", "color": pcol.get(n, C["beam"]),
               "rows": {k: {"speedup": r["speedup"], "valid": r["valid"]} for k, r in v["rows"].items()}} for n, v in e2e.items()]
    for k in list(WORKLOAD_LABEL): pass
    _wl_backup = dict(WORKLOAD_LABEL); WORKLOAD_LABEL.update(V21_WL)
    try:
      _bar_panel(s, 100, y + 10, W - 200, 240, items, series, "A", "RTX 5060 Ti (sm_120, DEV=CUDA): 3 atomic PRs + combined v21-r3-cap-guarded, bf16 and fp32", None, label_min=0.005)
    finally:
      WORKLOAD_LABEL.clear(); WORKLOAD_LABEL.update(_wl_backup)
    ly = y + 10 + 240 + 56
    legend(s, 100, ly, [(sr["label"], sr["color"], "bar") for sr in series[:2]], size=11); ly += 18
    legend(s, 100, ly, [(sr["label"], sr["color"], "bar") for sr in series[2:]], size=11); ly += 18
    syn = h4.get("synergy") or {}
    big = max(syn.items(), key=lambda kv: kv[1]["combined_over_product"], default=None)
    if big and big[1]["combined_over_product"] > 1.05:
      k, b = big
      s.text(100, ly + 4, f"Non-additive: {k} combined {b['combined']:.3f}\u00d7 vs product of atomic PRs {b['atomic_product']:.3f}\u00d7 (PR1 {b['pr1']:.3f}\u00d7 \u00b7 PR2 {b['pr2']:.3f}\u00d7 \u00b7 PR3 {b['pr3']:.3f}\u00d7).",
             size=11, fill=C["sub"]); ly += 18
    nn = [(n, it, r["numerics_note"]) for n, v in e2e.items() for it, r in v["rows"].items() if r.get("numerics_note") and r["numerics_note"].get("f32_outputs_failing_rel_err_range")]
    if nn:
      lo = min(x[2]["f32_outputs_failing_rel_err_range"][0] for x in nn); hi = max(x[2]["f32_outputs_failing_rel_err_range"][1] for x in nn)
      tol = (nn[0][2].get("f32_tolerance") or [None, None])[1]
      s.text(100, ly + 4, f"Outline bf16 training rows: all bf16 weight outputs pass allclose; the f32 loss differs by {100 * lo:.2f}\u2013{100 * hi:.2f}% vs the strict {100 * tol:.1f}% f32 rtol, so they are excluded.",
             size=11, fill=C["sub"]); ly += 18
    y = ly + 60
  t4 = ((h4.get("t4") or {}).get("t4_final") or {}).get("real_model") or {}
  t4pre = ((h4.get("t4") or {}).get("t4") or {}).get("real_model") or {}
  if t4:
    series, items = [], set()
    spec = [(t4pre, "v21-r3-cap-guarded", "fp32", "pre-fix combined fp32", C["bad"], True), (t4, "v21-r3-cap-guarded", "fp32", "post-fix combined fp32", C["sel"], False),
            (t4, "v21-r3-cap-guarded", "fp16", "post-fix combined fp16", C["b2"], False), (t4, "pr1-coalesced-group-reduce", "fp16", "post-fix PR1 alone fp16", C["jepa"], False)]
    for src, br, dt, lab, col, hatch in spec:
      blk = (src.get(br) or {}).get(dt)
      if not blk: continue
      rows = {f"{r['workload']}:sm_75": {"speedup": r["speedup"], "valid": r["valid"]} for r in blk["rows"].values() if finite(r.get("speedup"))}
      items |= set(rows)
      g = blk.get("gmean_valid")
      series.append({"label": f"{lab} \u00b7 geomean {g:.3f}\u00d7 ({blk['n_valid']}/{blk['n_rows']} valid)" if finite(g) else lab, "color": col, "rows": rows,
                     "kind": "hatch" if hatch else "bar"})
    for i, sr in enumerate(series):
      if sr.get("kind") == "hatch": sr["pattern"] = s.hatch(f"t4h{i}", sr["color"])
    its = sorted(items, key=lambda k: V21_WL_ORDER.index(k.split(":")[0]) if k.split(":")[0] in V21_WL_ORDER else 99)
    _wl_backup = dict(WORKLOAD_LABEL); WORKLOAD_LABEL.update(V21_WL)
    try:
      _bar_panel(s, 100, y + 10, 760, 220, its, series, "B", "Tesla T4 (sm_75, Colab): before vs after the PR1 outer-product guard", None, label_min=0.005)
    finally:
      WORKLOAD_LABEL.clear(); WORKLOAD_LABEL.update(_wl_backup)
    ly = y + 10 + 220 + 56
    for sr in series:
      legend(s, 100, ly, [(sr["label"], sr["color"], ("hatch:" + sr["pattern"]) if sr.get("kind") == "hatch" else "bar")], size=11); ly += 17
    up = (h4.get("t4") or {}).get("t4_final", {}).get("upstream") or {}
    nf = (h4.get("t4") or {}).get("t4_final", {}).get("new_failures_vs_master")
    if up:
      u = up.get("v21-r3-cap-guarded") or next(iter(up.values()))
      s.text(100, ly + 4, f"T4 upstream tinygrad tests: {u['passed']}/{u['tests']} passed, {len(nf or [])} new failures vs master.", size=11, fill=C["sub"]); ly += 18
    m = h4.get("metal") or {}
    mp = (m.get("per_patch") or {}).get("v21-r3-cap-guarded")
    if mp:
      s.text(100, ly + 4, f"Apple M1 Max (DEV=METAL): {mp['valid']}/{mp['rows']} valid rows, geomean {mp['geomean_speedup_valid']:.4f}\u00d7, {mp['n_slower']} significant regressions; capability predicate keeps Metal on master's path.",
             size=11, fill=C["sub"]); ly += 18
    yb_end = ly
  else:
    yb_end = y
  c = h3.get("rsi_closure")
  if c:
    xC = 960 if t4 else 100
    yC = y + 10
    bars = [("stock tinygrad heuristic", 1.0, None, C["beam"], False)]
    bars.append(("Round-3 heuristic (zero search)", c["r3_heuristic_gmean_vs_stock"], 0.0, C["sel"], False))
    for b in h3.get("b1_live") or []:
      if "nocal" not in b["label"]: bars.append((f"B1 LightGBM K=4 cal (stock)", b["gmean_speedup"], b["wall_pct"], C["beam"], False))
    sv = c["stock_beam4"]["valid_only"]
    bars.append((f"stock BEAM=4 (numerics-valid n={sv['n']})", sv["gmean"], 100.0, C["beam"], True))
    for r in c.get("stock_references") or []:
      if "JEPA" in r["label"]: bars.append(("JEPA_AB2 K=4 on stock", r["gmean_speedup"], r["wall_pct"], C["jepa"], False))
    lab = {"jepa_ab2_r3_enc_k4_cal": "R3 + JEPA_AB2 K=4", "jepa_ab2_r3_enc_k4_sel_expk8_q90": "R3 + Selective-JEPA q0.90", "supervised_ab2_r3_enc_k4_cal": "R3 + B2_AB2 K=4"}
    for r in sorted(c.get("search_runs") or [], key=lambda r: r["compounded_vs_stock_direct"] or 0):
      bars.append((lab.get(r["label"], r["label"]), r["compounded_vs_stock_direct"], r["wall_pct"], C["b2"] if "supervised" in r["label"] else C["sel"], False))
    bh = 25; ph = bh * len(bars)
    pw = W - xC - 300
    panel_title(s, xC - 20 if t4 else 40, yC - 34, "C", "2nd-order RSI closure (60 OOD kernels)")
    xmax = max(b[1] for b in bars) * 1.35
    ax = Axis(s, xC + 190, yC + 6, pw, ph, 0, 1, xlo=1.0, xhi=xmax, xlog=True)
    xt = [t for t in (1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0) if t <= xmax]
    ax.xgrid(xt, lambda t: f"{t:g}\u00d7", "geomean speedup vs stock heuristic (log)")
    for i, (name, val, wall, col, hollow) in enumerate(bars):
      yc = yC + 6 + bh * (i + 0.5)
      s.text(xC + 182, yc + 4, name, size=10.5, anchor="end", weight=600 if name.startswith("R3 +") else 400)
      x1 = ax.X(max(1.0, val))
      s.rect(ax.X(1.0), yc - 7, max(0.8, x1 - ax.X(1.0)), 14, "#ffffff" if hollow else col, stroke=col if hollow else None, sw=1.4, rx=1.5)
      s.text(x1 + 5, yc + 4, f"{val:.3f}\u00d7" + (f" \u00b7 {wall:.1f}% wall" if finite(wall) and wall > 0 else ""), size=10, fill=C["sub"])
    ax.frame()
    ab = c["absorbed_log_fraction"]["valid_only"]
    rh = c["r3_beam4_headroom"]["valid_only"]
    s.text(xC - 20 if t4 else 40, yC + 6 + ph + 66, f"Round-3 code absorbs {100 * ab:.1f}% of stock BEAM=4's log-speedup; remaining BEAM=4 headroom {rh['gmean']:.3f}\u00d7.", size=11, fill=C["sub"])  # noqa
    s.text(xC - 20 if t4 else 40, yC + 6 + ph + 84, "Search models were not retrained for the new heuristic. Wall % is relative to BEAM=4 on the same kernels.", size=11, fill=C["sub"])
    yc_end = yC + 6 + ph + 96
  else:
    yc_end = y
  s.h = int(max(yb_end, yc_end) + 46)
  s.text(28, s.h - 12, "Source: runs/v21/real_model_e2e/, runs/v21/tier2_e2e/{t4,t4_final}/, runs/v21/metal/, runs/v21/h3_rsi_closure/, runs/v21/b1_live/, runs/phase2/search/beam4_cache_60.json; SHA-256 in figures_manifest.json",
         size=10, fill=C["muted"])
  return write_svg(s, path)


def _fig8_keys(D):
  h3, h4 = D["h3"], D["h4"]
  c = h3.get("rsi_closure") or {}
  return {"real_model_5060ti": {n: {"gmean_valid": v["gmean_valid"], "n_valid": v["n_valid"], "rows": {k: r["speedup"] for k, r in v["rows"].items()}} for n, v in (h4.get("real_model_5060ti") or {}).items()},
          "synergy": h4.get("synergy"), "t4_prefix_vs_postfix_fp32": h4.get("t4_prefix_vs_postfix_fp32"),
          "rsi_closure": {"r3_heuristic": c.get("r3_heuristic_gmean_vs_stock"), "absorbed": c.get("absorbed_log_fraction"),
                          "headroom": {k: v["gmean"] for k, v in (c.get("r3_beam4_headroom") or {}).items() if isinstance(v, dict) and "gmean" in v},
                          "search": {r["label"]: {"vs_r3": r["gmean_speedup"], "vs_stock_direct": r["compounded_vs_stock_direct"], "wall_pct": r["wall_pct"]} for r in c.get("search_runs") or []}}}



# ================================================================================================ v2.2 (data via eval/v22_summary.py)
_V22_CACHE: dict = {}
V22_CELL_SHORT = {"b2_scratch": "B2", "b2_sigreg": "B2+SIGReg", "jepa_noinvdyn": "JEPA\u2212InvDyn", "jepa_nosigreg": "JEPA\u2212SIGReg", "jepa_scratch": "Full JEPA"}
V22_FAMILY = (("jepa_div", "JEPA div"), ("hetero_sigma", "HeteroNLL"), ("mahalanobis", "Mahalanobis"), ("mc_dropout_std", "MC-Dropout"),
              ("valid_entropy", "Entropy"), ("b2_ensemble_std", "Ensemble"), ("random", "Random"))
V22_SPLIT_COL = {"val": C["sel"], "test_ood": C["jepa"], "virgin_ood": C["b2"]}
V22_REGIME = {"pytorch_eager": ("PyTorch eager", C["probe"]), "pytorch_compile_default": ("torch.compile default", C["pink"]),
              "pytorch_compile_max_autotune": ("torch.compile max-autotune", C["sky"]), "tinygrad_stock": ("tinygrad stock", C["beam"]),
              "tinygrad_patched": ("tinygrad patched (v21-r3)", C["sel"]),
              "tinygrad_beam0_stock": ("tinygrad BEAM=0 stock", C["beam"]), "tinygrad_beam0_patched": ("tinygrad BEAM=0 patched", C["sel"]),
              "tinygrad_jepa_beam": ("tinygrad JEPA_BEAM (K=4)", C["jepa"]), "tinygrad_beam4_stock": ("tinygrad BEAM=4 stock", C["b2"])}
V22_WL_SHORT = {"llama_decode": "Llama decode", "llama_prefill": "Llama prefill", "resnet18_train": "ResNet-18 train", "mnist_convnet_train": "MNIST train"}


def load_v22(inp: Inputs) -> dict:
  if "v" not in _V22_CACHE:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import v22_summary
    _V22_CACHE["v"] = v22_summary.build_summary(LAB)
  v = _V22_CACHE["v"]
  for it in v["inputs"]: inp.files[rel(LAB / it["path"])] = it["sha256"]
  return v


def _ebar_axis(s: SVG, x0, y0, w, h, cats, series, ylo, yhi, ylab, fmtv, tickfmt, ylog=False, marks=None, lab_size=9.5):
  """Grouped vertical bars with +-std whiskers; series: [{label,color,vals:{cat:(mean,std|None)},outline:{cat:bool}}].
  Rotated value labels sit above the whisker (never on it); marks {(series label, cat): str} are drawn inside the bar foot."""
  ax = Axis(s, x0, y0, w, h, ylo, yhi, ylog=ylog)
  ticks = log_ticks(ylo, yhi) if ylog else nice_ticks(ylo, yhi, 5)
  ticks = [t for t in ticks if ylo - 1e-9 <= t <= yhi + 1e-9]
  ax.ygrid(ticks, tickfmt, ylab)
  gw = w / max(1, len(cats)); nb = len(series); gap = 3 if nb <= 3 else 2
  bw = min(30, (gw * 0.84 - gap * (nb - 1)) / max(1, nb))
  for i, (ck, clab) in enumerate(cats):
    cx = x0 + gw * (i + 0.5)
    for j, sr in enumerate(series):
      mv = sr["vals"].get(ck)
      if not mv or not finite(mv[0]): continue
      m, sd = mv[0], (mv[1] if finite(mv[1]) else 0.0)
      x = cx + (j - (nb - 1) / 2) * (bw + gap) - bw / 2
      y1, y2 = ax.Y(max(m, ylo)), ax.Y(ylo)
      out = (sr.get("outline") or {}).get(ck)
      s.rect(x, y1, bw, max(0.8, y2 - y1), "#ffffff" if out else sr["color"], stroke=sr["color"] if out else None, sw=1.4, rx=1.5)
      top = y1
      if sd > 0:
        ya, yb = ax.Y(min(yhi, m + sd)), ax.Y(max(ylo, m - sd))
        s.line(x + bw / 2, ya, x + bw / 2, yb, C["text"], 1.1)
        s.line(x + bw / 2 - 3, ya, x + bw / 2 + 3, ya, C["text"], 1.1); s.line(x + bw / 2 - 3, yb, x + bw / 2 + 3, yb, C["text"], 1.1)
        top = min(top, ya)
      s.text(x + bw / 2 + 3.4, top - 4, fmtv(m), size=lab_size, anchor="start", rotate=-90, weight=600)
      mk = (marks or {}).get((sr["label"], ck))
      if mk: s.text(x + bw / 2, y0 + h - 6, mk, size=11, anchor="middle", weight=800, fill="#ffffff" if not out else sr["color"])
    for li, ln in enumerate(clab.split("\n")):
      s.text(cx, y0 + h + 16 + 13 * li, ln, size=10.5 if li == 0 else 10, weight=650 if li == 0 else 400, fill=C["text"] if li == 0 else C["muted"], anchor="middle")
  ax.frame()
  return ax


def _ptitle(s: SVG, x, y, letter, title):
  """panel_title variant whose title offset follows the width of a multi-character panel letter (A1, B2, ...)"""
  s.text(x, y, letter, size=15, weight=800, fill=C["text"])
  s.text(x + text_w(letter, 15) + 8, y, title, size=14.5, weight=650)


def _ylim_room(vmax, ylo, h, room=52.0):
  """upper limit so that the tallest bar (+whisker) leaves `room` px for its rotated label"""
  return ylo + (vmax - ylo) * h / max(1.0, h - room)


# ---------------------------------------------------------------- fig9
def fig9_data(inp: Inputs) -> dict | None:
  v = load_v22(inp)
  h1, u = v["v22_1_h1_3seed"], v["v22_2_uncertainty"]
  if not h1.get("gpus") or not u.get("offline"): return None
  return {"h1": h1, "off": u["offline"], "live": u.get("live")}


def fig9_render(D: dict, path: Path) -> str:
  W = 1480
  s = SVG(W, 100, "v2.2 same-session 3-seed H1 causal replication and 1x cheap uncertainty baselines",
          "Left: live geomean speedup and bad-candidate rate (3-seed mean +- std) for 5 causal cells on Colab L4 and A100. Right: AURC of 1x / 5x / 10x uncertainty signals on val, test_ood and one-shot virgin OOD, and the live RTX 5060 Ti selective-search Pareto plane.")
  h1, off, live = D["h1"], D["off"], D["live"]
  gl = [G["name"] for G in h1["gpus"].values()]
  top = header(s, "v2.2 \u2014 Same-session 3-seed H1 replication (left) and 1\u00d7 cheap uncertainty baselines (right)", [
    f"Left: 5 cells \u00d7 3 seeds inside one Colab session per GPU ({', '.join(gl)}); n=60 OOD kernels per run, bars = 3-seed mean, whiskers = \u00b1 sample std. Cell key under bars: SIGReg \u00b7 P\u03c6 (latent dynamics) \u00b7 InvDyn.",
    "\u2605 = significantly better than B2 on 180 matched (seed, kernel) pairs (two-sided Wilcoxon p<0.05: log speedup in A1, per-pair bad fraction in A2). Right: AURC of regret vs signal (\u2193 better)."])
  G0 = next(iter(h1["gpus"].values()))
  ck = lambda b: "\u2713" if b else "\u2717"
  cats = [(k, f"{V22_CELL_SHORT.get(k, k)}\n{ck(c['sigreg'])} \u00b7 {ck(c['latent_dynamics'])} \u00b7 {ck(c['invdyn'])}") for k, c in G0["cells"].items()]
  gcol = {"l4": C["jepa"], "a100": C["b2"]}
  cmp_of = {"jepa_scratch": "full_jepa_vs_b2", "jepa_noinvdyn": "noinvdyn_vs_b2", "jepa_nosigreg": "nosigreg_vs_b2", "b2_sigreg": "sigreg_without_wm"}
  sp_series, bad_series, sp_marks, bad_marks = [], [], {}, {}
  for g, G in h1["gpus"].items():
    sp_series.append({"label": G["name"], "color": gcol.get(g, C["probe"]), "vals": {k: (c["geomean_speedup"]["mean"], c["geomean_speedup"]["std"]) for k, c in G["cells"].items() if c.get("geomean_speedup")}})
    bad_series.append({"label": G["name"], "color": gcol.get(g, C["probe"]), "vals": {k: (100 * c["bad_rate"]["mean"], 100 * c["bad_rate"]["std"]) for k, c in G["cells"].items() if c.get("bad_rate")}})
    for k, cn in cmp_of.items():
      x = G["contrasts"].get(cn) or {}
      if x.get("speedup_significant") and (x.get("speedup_ratio_a_over_b") or 0) > 1: sp_marks[(G["name"], k)] = "\u2605"
      if x.get("bad_rate_significant") and (x.get("bad_rate_diff_pp") or 0) < 0: bad_marks[(G["name"], k)] = "\u2605"
  pw, ph, x0 = 600, 200, 100
  ya = top + 64
  _ptitle(s, 40, ya - 30, "A1", "Live geomean speedup vs heuristic (3-seed mean \u00b1 std)")
  vmax = max(m + (sd or 0) for sr in sp_series for (m, sd) in sr["vals"].values())
  _ebar_axis(s, x0, ya, pw, ph, cats, sp_series, 1.0, _ylim_room(vmax, 1.0, ph), "geomean speedup", lambda v: f"{v:.3f}\u00d7", lambda t: f"{t:g}\u00d7", marks=sp_marks)
  yb = ya + ph + 98
  _ptitle(s, 40, yb - 30, "A2", "Live bad-candidate rate (num-ok timed, slower than heuristic)")
  vmax = max(m + (sd or 0) for sr in bad_series for (m, sd) in sr["vals"].values())
  _ebar_axis(s, x0, yb, pw, ph, cats, bad_series, 0.0, _ylim_room(vmax, 0.0, ph), "bad candidates (%)", lambda v: f"{v:.1f}%", lambda t: f"{t:g}%", marks=bad_marks)
  ly = yb + ph + 52
  legend(s, x0, ly, [(f"{G['name']} ({G['gpu_name']})", gcol.get(g, C["probe"]), "bar") for g, G in h1["gpus"].items()], size=11.5)
  rev = []
  for g, G in h1["gpus"].items():
    x = G["contrasts"].get("sigreg_within_jepa") or {}; y = G["contrasts"].get("sigreg_without_wm") or {}
    if x: rev.append(f"{G['name']}: JEPA\u2212SIGReg vs Full {x['speedup_ratio_a_over_b']:.3f}\u00d7 (p={x['p_wilcoxon_log_speedup']:.3f}); B2+SIGReg vs B2 {y.get('speedup_ratio_a_over_b', 0):.3f}\u00d7 (p={y.get('p_wilcoxon_log_speedup', 1):.3f})")
  for i, t in enumerate(rev): s.text(x0, ly + 20 + 15 * i, t, size=10.5, fill=C["sub"])
  # ---- right column
  rx, rw = 860, 560
  sp = off["splits"]
  fams = [(f, lab) for f, lab in V22_FAMILY if f in next(iter(sp.values()))["families"]]
  fcost = {f: next(iter(sp.values()))["families"][f].get("cost") for f, _ in fams}
  fc = [(f, f"{lab}\n{fcost[f] if fcost[f] is not None else '?'}\u00d7") for f, lab in fams]
  aseries = [{"label": k, "color": V22_SPLIT_COL.get(k, C["probe"]), "vals": {f: (x["families"][f]["aurc_mean"], x["families"][f]["aurc_std"] if (x["families"][f].get("n") or 0) > 1 else None)
                                                                         for f, _ in fams if f in x["families"]}} for k, x in sp.items()]
  _ptitle(s, rx - 50, ya - 30, "B1", "Offline AURC by signal family (3-seed mean \u00b1 std; \u2193 better)")
  vmax = max(m + (sd or 0) for sr in aseries for (m, sd) in sr["vals"].values())
  _ebar_axis(s, rx, ya, rw, ph, fc, aseries, 0.0, _ylim_room(vmax, 0.0, ph), "AURC (regret)", lambda v: f"{v:.4f}", tick_fmt(nice_ticks(0.0, vmax, 5)), lab_size=9)
  legend(s, rx, ya + ph + 52, [(f"{k} (n={x['n_kernels']})", V22_SPLIT_COL.get(k, C["probe"]), "bar") for k, x in sp.items()], size=11)
  if live:
    runs = live["runs"]
    xs = [r["wall_pct"] for r in runs.values()]; ys = [r["gmean_speedup"] for r in runs.values()]
    xlo, xhi = min(xs) * 0.75, max(xs) * 1.2
    ylo_, yhi_ = min(ys) - (max(ys) - min(ys)) * 0.35, max(ys) + (max(ys) - min(ys)) * 0.35
    _ptitle(s, rx - 50, yb - 30, "B2", "Live 1\u00d7 selective search, RTX 5060 Ti (expand_k=8, q0.90, n=60)")
    ax = Axis(s, rx, yb, rw, ph, ylo_, yhi_, xlo=xlo, xhi=xhi)
    yt = [t for t in nice_ticks(ylo_, yhi_, 4) if ylo_ - 1e-9 <= t <= yhi_ + 1e-9]
    xt = [t for t in nice_ticks(xlo, xhi, 5) if xlo - 1e-9 <= t <= xhi + 1e-9]
    ax.ygrid(yt, lambda t: f"{t:.2f}\u00d7", "geomean speedup")
    ax.xgrid(xt, lambda t: f"{t:g}%", "wall-clock as % of BEAM=4 (\u2190 cheaper)")
    pcol = {"jepa_div": C["jepa"], "hetero_nll": C["b2"], "mahalanobis": C["probe"]}
    pmk = {"jepa_div": "star", "hetero_nll": "square", "mahalanobis": "diamond"}
    placed = []
    for k, r in runs.items():
      px, py = ax.X(r["wall_pct"]), ax.Y(r["gmean_speedup"])
      s.marker(px, py, pmk.get(k, "circle"), pcol.get(k, C["muted"]), r=7)
      placed.append((px - 9, py - 9, px + 9, py + 9))
    for k, r in runs.items():
      px, py = ax.X(r["wall_pct"]), ax.Y(r["gmean_speedup"])
      l1 = r["label"].split(" (")[0]
      l2 = f"{r['gmean_speedup']:.3f}\u00d7 \u00b7 {r['wall_s']:.1f} s \u00b7 esc {r['n_escalated']}/{r['n']}"
      wmax = max(text_w(l1, 10.5), text_w(l2, 10))
      for dx, dy, anc in ((12, -4, "start"), (-12, -4, "end"), (12, 22, "start"), (-12, 22, "end"), (12, -30, "start"), (-12, -30, "end")):
        bx0 = px + dx if anc == "start" else px + dx - wmax
        box = (bx0, py + dy - 10, bx0 + wmax, py + dy + 16)
        if box[0] >= rx and box[2] <= rx + rw and box[1] >= yb and box[3] <= yb + ph and _place(placed, box):
          s.text(px + dx, py + dy, l1, size=10.5, weight=650, anchor=anc, fill=pcol.get(k, C["text"]))
          s.text(px + dx, py + dy + 13, l2, size=10, anchor=anc, fill=C["sub"])
          break
    ax.frame()
    dom = live["jepa_strictly_pareto_dominates"]
    s.text(rx, yb + ph + 52, "JEPA strictly dominates: " + ", ".join(f"{k} {'yes' if d else 'no (cheaper wall)'}" for k, d in dom.items()), size=10.5, fill=C["sub"])
  # ---- notes
  ny = ly + 20 + 15 * len(rev) + 26
  notes = []
  for k, x in sp.items():
    notes.append(f"{k}: JEPA div {x['jepa_aurc']:.4f} vs best 1\u00d7/10\u00d7 family {x['best_1x_10x_family']} {x['families'][x['best_1x_10x_family']]['aurc_mean']:.4f}; "
                 f"5\u00d7 ensemble {x['ensemble_5x_aurc']:.4f}; {len(x['individual_members_beating_jepa'])} individual seeds below JEPA; {x['n_paired_significant_p05']}/{len(x['paired_vs_jepa'])} paired \u0394AURC p<0.05")
  lat = off["latency"]
  jl = next((x for k, x in lat.items() if k.startswith("jepa_div")), None)
  if jl: notes.append("CPU latency per 100 graphs (median): " + ", ".join(f"{k.split('[')[0]} {x['ms_per_100_graphs_median']:.1f} ms" for k, x in lat.items()))
  for i, t in enumerate(notes): s.text(28, ny + 16 * i, t, size=10.5, fill=C["sub"])
  s.h = int(ny + 16 * len(notes) + 26)
  s.text(28, s.h - 12, "Source: runs/v22/h1_3seed_live/{l4,a100}/, runs/v22/cheap_uncertainty/cheap_uncertainty.json, runs/v22/live_cheap_uncert/, runs/v2/selective_5060ti/; SHA-256 in figures_manifest.json",
         size=10, fill=C["muted"])
  return write_svg(s, path)


def _fig9_keys(D):
  return {"h1": {g: {"cells": {k: {"gmean_mean": c["geomean_speedup"]["mean"], "gmean_std": c["geomean_speedup"]["std"], "bad_mean": c["bad_rate"]["mean"], "bad_std": c["bad_rate"]["std"]}
                               for k, c in G["cells"].items()},
                     "contrasts": {n: {"ratio": x["speedup_ratio_a_over_b"], "p_speedup": x["p_wilcoxon_log_speedup"], "bad_pp": x["bad_rate_diff_pp"], "p_bad_pair": x["p_wilcoxon_pair_bad_frac"]}
                                   for n, x in G["contrasts"].items() if x}} for g, G in D["h1"]["gpus"].items()},
          "aurc": {k: {f: x["families"][f]["aurc_mean"] for f in x["families"]} for k, x in D["off"]["splits"].items()},
          "live": None if not D["live"] else {k: {"gmean": r["gmean_speedup"], "wall_s": r["wall_s"], "wall_pct": r["wall_pct"]} for k, r in D["live"]["runs"].items()}}


# ---------------------------------------------------------------- fig10
def fig10_data(inp: Inputs) -> dict | None:
  v = load_v22(inp)
  r = v["v22_3_roofline"]
  if not r.get("pytorch") or not (r.get("whole_model") or {}).get("items"): return None
  return {"pt": r["pytorch"], "wm": r["whole_model"], "dh": v["v22_2_uncertainty"].get("deep_horizon")}


def fig10_render(D: dict, path: Path) -> str:
  W = 1480
  s = SVG(W, 100, "v2.2 PyTorch vs tinygrad hardware roofline and whole-model cold-start crossover",
          "Left: percent of attainable roofline per workload, dtype and regime on RTX 5060 Ti. Right: cumulative wall-clock T(N) = T_cold + N * t_step for llama_decode bf16, plus a callout of the beam=16, H=8 open-loop planning crossover.")
  pt, wm, dh = D["pt"], D["wm"], D["dh"]
  top = header(s, "v2.2 \u2014 PyTorch eager / torch.compile vs tinygrad roofline (left) and whole-model cold-start crossover (right)", [
    f"{pt['device']}: {pt['mem_bw_gbs']:g} GB/s, {pt['sm_count']} SMs; roofline % = achieved / min(peak FLOPS, BW \u00d7 OI) at boost clock; TF32 off; median of {pt['hygiene'].get('repeats')} runs, 96 MiB L2 flush.",
    "Outlined bars fail the strict output-parity check (tinygrad vs stock, torch.compile vs eager) and are not claimed. T(N) uses measured T_cold (first execution + capture + any search) and median step time."])
  rows = pt["rows"]
  regs = ["pytorch_eager", "pytorch_compile_default", "pytorch_compile_max_autotune", "tinygrad_stock", "tinygrad_patched"]
  items = [(it["workload"], it["dtype"]) for it in pt["items"]]
  cats = [(f"{w}:{d}", f"{V22_WL_SHORT.get(w, w)}\n{d}") for w, d in items]
  by = {(r["workload"], r["dtype"], r["regime"]): r for r in rows}
  series = [{"label": V22_REGIME[g][0], "color": V22_REGIME[g][1],
             "vals": {f"{w}:{d}": (by[(w, d, g)]["roofline_pct_boost"], None) for w, d in items if (w, d, g) in by and finite(by[(w, d, g)]["roofline_pct_boost"])},
             "outline": {f"{w}:{d}": not by[(w, d, g)]["valid"] for w, d in items if (w, d, g) in by}} for g in regs]
  vals = [m for sr in series for (m, _) in sr["vals"].values() if m > 0]
  ylo = 10 ** math.floor(math.log10(min(vals)))
  ph = 300; pw = 700; x0 = 100
  ya = top + 64
  yhi = math.exp(math.log(ylo) + (math.log(max(vals)) - math.log(ylo)) * ph / (ph - 44))
  _ptitle(s, 40, ya - 30, "A", "Attainable-roofline % per regime (log scale; bf16 = TC HMMA peak, fp32 = FMA peak)")
  _ebar_axis(s, x0, ya, pw, ph, cats, series, ylo, yhi, "% of attainable roofline (log)", lambda v: f"{v:.1f}", lambda t: f"{t:g}%", ylog=True, lab_size=8.5)
  ly = ya + ph + 52
  legend(s, x0, ly, [(V22_REGIME[g][0], V22_REGIME[g][1], "bar") for g in regs] + [("fails parity (outline)", C["muted"], "outline")], size=11, max_w=pw)
  # ---- panel B
  key = next((k for k in wm["items"] if k.startswith("llama_decode")), next(iter(wm["items"])))
  B = wm["items"][key]
  bx, bw_ = 900, 520
  steps = B["steps"]
  nlo, nhi = min(steps), max(steps)
  regsB = [g for g in ("tinygrad_beam0_stock", "tinygrad_beam0_patched", "tinygrad_jepa_beam", "tinygrad_beam4_stock", "pytorch_eager", "pytorch_compile_default", "pytorch_compile_max_autotune")
           if g in B["rows"] and finite(B["rows"][g].get("cold_s")) and finite(B["rows"][g].get("steady_ms"))]
  T = lambda g, n: B["rows"][g]["cold_s"] + n * B["rows"][g]["steady_ms"] / 1000.0
  tv = [T(g, n) for g in regsB for n in (nlo, nhi)]
  tlo, thi = 10 ** math.floor(math.log10(min(tv))), 10 ** math.ceil(math.log10(max(tv)))
  _ptitle(s, bx - 60, ya - 30, "B", f"Cumulative wall-clock T(N) = T_cold + N\u00b7t_step, {key.replace(':', ' ')}")
  ax = Axis(s, bx, ya, bw_, ph, tlo, thi, ylog=True, xlo=nlo, xhi=nhi, xlog=True)
  dec = lambda a, b: [10.0 ** e for e in range(int(round(math.log10(a))), int(round(math.log10(b))) + 1)]
  ax.ygrid(dec(tlo, thi), lambda t: f"{t:g} s", "T(N) seconds (log)")
  ax.xgrid(dec(nlo, nhi), lambda t: f"10^{int(round(math.log10(t)))}", "decode tokens N (log)")
  for g in regsB:
    lab, col = V22_REGIME[g]
    pts = [(ax.X(n), ax.Y(T(g, n))) for n in np.logspace(math.log10(nlo), math.log10(nhi), 41)]
    s.path(pts, col, sw=2.2, dash="6 4" if g.startswith("pytorch") else None)
  for c in B["crossovers"]:
    if c["a"] == "tinygrad_beam0_stock" and c["b"] == "tinygrad_jepa_beam" and c["case"] == "finite" and finite(c["n_star"]) and nlo <= c["n_star"] <= nhi:
      px, py = ax.X(c["n_star"]), ax.Y(T("tinygrad_jepa_beam", c["n_star"]))
      s.marker(px, py, "circle", C["jepa"], r=5.5)
      s.text(px - 8, py - 12, f"JEPA_BEAM breaks even vs BEAM=0 at N*={c['n_star']:.3g}", size=10, anchor="end", fill=C["jepa"], weight=600)
  ax.frame()
  legend(s, bx, ly, [(V22_REGIME[g][0] if not g.startswith("pytorch") else V22_REGIME[g][0], V22_REGIME[g][1], "dash" if g.startswith("pytorch") else "line") for g in regsB], size=10.5, max_w=bw_ + 40)
  # ---- callout: beam=16, H=8 open-loop planning crossover
  cy = ly + 62
  notes_y = cy
  if dh and dh.get("runs"):
    rr = [dh["runs"][k] for k in ("v2b_b4_latent", "v2b_b4_encoder", "v2b_b16_latent", "v2b_b16_encoder") if k in dh["runs"]]
    if rr:
      bh = 22 * len(rr) + 78
      s.rect(bx - 60, cy, bw_ + 80, bh, "#f8fafc", stroke=C["grid"], sw=1.2, rx=6)
      s.text(bx - 46, cy + 22, f"Callout \u2014 open-loop planning crossover (V2-B multi-step, n={dh['n_kernels']} OOD kernels, RTX 5060 Ti)", size=11.5, weight=650)
      wmax = max(r["wall_pct"] for r in rr)
      gx, gw2 = bx + 120, 200
      for i, r in enumerate(rr):
        yy = cy + 48 + 22 * i
        col = C["jepa"] if r["mode"] == "latent_rollout" else C["b2"]
        s.text(bx - 46, yy + 4, f"beam={r['beam']} H={r['horizon']} {r['mode']}", size=10, fill=C["text"])
        s.rect(gx, yy - 7, gw2 * r["wall_pct"] / wmax, 12, col, rx=2)
        s.text(gx + gw2 + 10, yy + 4, f"{r['gmean_speedup']:.3f}\u00d7 at {r['wall_pct']:.1f}% BEAM=4 wall" + (f", infer {r['model_infer_s']:.1f} s" if r["n_model_infer_recorded"] else ""), size=10, fill=C["sub"])
      xo = (dh.get("crossover") or {}).get("v2b") or {}
      p16 = ((xo.get("paired_latent_vs_encoder_b16") or {}).get("speedup") or {}).get("wilcoxon", {}).get("p")
      s.text(bx - 46, cy + bh - 12, f"bar = wall % of BEAM=4; latent overtakes encoder only at beam=16 (point estimate, paired p={p16:.2f}, n={dh['n_kernels']})" if finite(p16) else "bar = wall % of BEAM=4",
             size=10, fill=C["muted"])
      notes_y = cy + bh + 26
  # ---- notes
  notes = []
  for k, b in wm["items"].items():
    j, b4 = b["rows"].get("tinygrad_jepa_beam") or {}, b["rows"].get("tinygrad_beam4_stock") or {}
    if j:
      notes.append(f"{k}: JEPA_BEAM step {j['step_speedup_vs_beam0_stock']:.2f}\u00d7 vs BEAM=0 stock ({j['n_jepa_hits_in_jit']}/{j['n_unique_kernels']} JEPA cache hits, valid={j['valid']}); "
                   f"BEAM=4 {b4.get('step_speedup_vs_beam0_stock', 0):.2f}\u00d7 (valid={b4.get('valid')}), T_cold {j['cold_s']:.0f} s vs {b4.get('cold_s', 0):.0f} s")
  for k, x in (pt.get("parity_failures") or {}).items():
    notes.append(f"{k}: torch.compile fp32 output drifts max |\u0394| {x['max_abs_diff']:.4f} vs eager after the 4-step check (fails strict f32 tolerance)")
  ny = ly + 62
  lines = [ln for t in notes for ln in wrap(t, 760, 10.5)]
  for i, t in enumerate(lines): s.text(40, ny + 16 * i, t, size=10.5, fill=C["sub"])
  s.h = int(max(ny + 16 * len(lines), notes_y) + 30)
  s.text(28, s.h - 12, "Source: runs/v22/pytorch_roofline.json, runs/v22/whole_model_crossover*.json, runs/v22/deep_horizon/, runs/v2/selective_5060ti/; SHA-256 in figures_manifest.json",
         size=10, fill=C["muted"])
  return write_svg(s, path)


def _fig10_keys(D):
  return {"roofline_pct": {f"{r['workload']}:{r['dtype']}:{r['regime']}": r["roofline_pct_boost"] for r in D["pt"]["rows"]},
          "invalid_rows": D["pt"]["invalid_rows"],
          "whole_model": {k: {g: {"cold_s": x["cold_s"], "steady_ms": x["steady_ms"], "valid": x["valid"]} for g, x in b["rows"].items()} for k, b in D["wm"]["items"].items()},
          "deep_horizon": None if not D["dh"] else {k: {"gmean": r["gmean_speedup"], "wall_pct": r["wall_pct"]} for k, r in D["dh"]["runs"].items()}}


def _v21_awaited() -> list[str]:
  v = load_v21(Inputs())
  out = [f"src/runs/v21/causal/results/{c}_f1_s{sd}/ (in flight)" for c, ss in sorted((v["status"].get("h1_offline_missing_seeds") or {}).items()) for sd in ss]
  out += [f"src/runs/v21/verify_final/verify_{n}_full881.json (in flight)" for n in v["status"].get("h4_full881_missing") or []]
  return out


def _resvg_fonts() -> tuple[list[str], list[str]]:
  """Pin explicit font files (Arial-metric Liberation Sans + DejaVu Sans Mono via fontconfig) so PNGs do not depend on
  resvg's system-font discovery (which finds nothing on NixOS). Returns (resvg args, font basenames)."""
  import shutil, subprocess
  fcm = shutil.which("fc-match")
  if not fcm: return [], []
  files = []
  for pat in ("Liberation Sans:style=Regular", "Liberation Sans:style=Bold", "Liberation Sans:style=Italic", "DejaVu Sans:style=Book", "DejaVu Sans:style=Bold", "DejaVu Sans Mono:style=Book"):
    f = subprocess.run([fcm, "-f", "%{file}", pat], capture_output=True, text=True).stdout.strip()
    if f and Path(f).is_file() and f not in files: files.append(f)
  args = ["--skip-system-fonts"] + [a for f in files for a in ("--use-font-file", f)]
  fam = [Path(f).name for f in files]
  if any(n.startswith("LiberationSans") for n in fam): args += ["--sans-serif-family", "Liberation Sans", "--font-family", "Liberation Sans"]
  elif any(n.startswith("DejaVuSans.") for n in fam): args += ["--sans-serif-family", "DejaVu Sans", "--font-family", "DejaVu Sans"]
  if any(n.startswith("DejaVuSansMono") for n in fam): args += ["--monospace-family", "DejaVu Sans Mono"]
  return (args if files else []), fam


def _png_all(out_dir: Path, figs: list[dict], zoom: float = 2.0) -> None:
  """Rasterise every generated SVG to PNG with resvg when it is on PATH (e.g. `nix shell nixpkgs#resvg --command ...`).
  PNG is a convenience copy; the SVG is the canonical, audited artifact. Stale PNGs are removed when the SVG is not generated."""
  import shutil, subprocess
  exe = shutil.which("resvg")
  font_args, fonts_used = _resvg_fonts()
  for f in figs:
    svg = out_dir / f["figure"]; png = svg.with_suffix(".png")
    if f.get("status") != "generated":
      if png.exists(): png.unlink()
      continue
    if not exe:
      f["png"] = {"status": "skipped", "reason": "resvg not on PATH", "path": rel(png) if png.exists() else None}
      continue
    r = subprocess.run([exe, "--zoom", str(zoom), "--background", "white", *font_args, str(svg), str(png)], capture_output=True, text=True)
    if r.returncode != 0 or not png.exists():
      f["png"] = {"status": "error", "stderr": r.stderr[-400:]}
      continue
    f["png"] = {"status": "generated", "path": rel(png), "sha256": sha256_file(png), "zoom": zoom, "fonts": fonts_used, "renderer": (subprocess.run([exe, "--version"], capture_output=True, text=True).stdout.strip() or "resvg")}


# ================================================================================================ driver
def _key_numbers_fig1(d):
  return {t["key"]: {"name": t["name"], "n": t["n"], "jepa_gmean": t["jepa"]["gmean_speedup_vs_heuristic"], "b2_gmean": t["b2"]["gmean_speedup_vs_heuristic"],
                     "beam4_gmean": t["beam4"]["gmean_speedup_vs_heuristic"], "beam4_n_valid": t["beam4"]["n_valid"],
                     "jepa_wall_pct_of_beam4": t["jepa"]["wall_pct_of_beam4"], "b2_wall_pct_of_beam4": t["b2"]["wall_pct_of_beam4"],
                     "jepa_bad_lt090": [t["jepa"]["n_bad_lt090_or_failed"], t["jepa"]["n_timed_candidates"]],
                     "b2_bad_lt090": [t["b2"]["n_bad_lt090_or_failed"], t["b2"]["n_timed_candidates"]],
                     "jepa_bad_lt100": [t["jepa"]["n_bad_lt100_or_failed"], t["jepa"]["n_timed_candidates"]],
                     "b2_bad_lt100": [t["b2"]["n_bad_lt100_or_failed"], t["b2"]["n_timed_candidates"]],
                     "audit_cross_check": t["audit_cross_check"]} for t in d["targets"]}


def build_all(out_dir: Path, multistep_dir: Path = MULTISTEP_DIR, logo_dir: Path = LOGO_DIR) -> dict:
  out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
  figs = []
  def record(name, title, fn_data, fn_render, keyfn, pending_reason=None, optional_inputs=()):
    inp = Inputs(); path = out_dir / name
    rec = {"figure": name, "title": title, "path": rel(path)}
    try:
      d = fn_data(inp)
      if d is None or (pending_reason and pending_reason(d)):
        if path.exists(): path.unlink()  # never leave a stale figure behind when its data is not on disk
        rec.update(status="pending_data", inputs=inp.listing(), awaiting=list(map(str, optional_inputs)))
      else:
        sha = fn_render(d, path)
        txt = path.read_text()
        rec.update(status="generated", svg_sha256=sha, inputs=inp.listing(), key_numbers=keyfn(d), optional_inputs_awaited=list(map(str, optional_inputs)),
                   text_overlaps=len(svg_text_overlaps(txt)), nonfinite=svg_nonfinite(txt))
    except Exception as e:  # fail loudly in the manifest; never fabricate
      rec.update(status="error", error=f"{type(e).__name__}: {e}", inputs=inp.listing())
    figs.append(rec); return rec

  record("fig1_cross_gpu_transfer.svg", "Cross-GPU & cross-vendor transfer (speedup, wall-time, bad-candidate rate)", fig1_data, fig1_render, _key_numbers_fig1,
         pending_reason=lambda d: not d["targets"],
         optional_inputs=[] if (RUNS / "v2/metal_transfer/metal_transfer_audit.json").exists() else ["src/runs/v2/metal_transfer/metal_transfer_audit.json (+ search_bench_jepa_ab2_encoder_k4_cal.json)"])
  record("fig2_track_c_sample_efficiency.svg", "Track C 3-seed sample efficiency & SSL representation structure", fig2_data, fig2_render,
         lambda d: {"n_dev_ood_kernels": d["n_dev_ood_kernels"], "n_virgin_kernels": d["n_virgin_kernels"], "seeds": d["seeds"], "cells": d["cells"],
                    "probe": d["probe"], "ssl_stage1": d["ssl_stage1"]})
  record("fig3_selective_jepa_pareto.svg", "Epistemic uncertainty & live Selective-JEPA Pareto frontier", fig3_data, fig3_render,
         lambda d: {"abstention": None if not d["abstention"] else {"source": d["abstention"]["source"], "random_mean_regret": d["abstention"]["random_mean_regret"],
                                                                     "series": [{k: v for k, v in sr.items() if k in ("label", "points", "std", "aurc_regret")} for sr in d["abstention"]["series"]]},
                    "pareto": None if not d["pareto"] else {"awaiting": d["pareto"]["awaiting"], "targets": {t["key"]: {
                        "name": t["name"], "n_kernels": t["n_kernels"], "front": t["front"], "n_dominance_pairs": t["n_dominance"], "highlights": t["highlights"],
                        "points": [{k: p.get(k) for k in ("id", "tag", "label", "speedup", "wall_pct", "pct_valid_beam4", "n", "partial")} for p in t["points"]]} for t in d["pareto"]["targets"]}}},
         pending_reason=lambda d: not (d["abstention"] or d["pareto"]))
  f4_await = ([] if list(Path(multistep_dir).glob("**/summary.json")) else [f"{rel(multistep_dir)}/**/summary.json (models/multistep_jepa.py)"]) + \
             ([] if len(list(Path(logo_dir).glob("**/report.json"))) >= 36 else [f"{rel(logo_dir)}/**/report.json (models/logo_multigpu.py)"])
  record("fig4_multistep_and_logo.svg", "V2-B multi-step latent planning & V2-C multi-GPU LOGO transfer", lambda inp: {**fig4_data(inp, multistep_dir, logo_dir), **fig4_extras(inp)}, fig4_render,
         lambda d: {"multistep": d["multistep"], "logo": d["logo"], "logo_reports": d["logo_reports"], "logo_expected": d.get("logo_expected"),
                    "logo_folds_complete": d.get("logo_folds_complete"), "offline": d.get("offline"),
                    "live": None if not d.get("live") else {"name": d["live"]["name"], "n": d["live"]["n"], "bars": d["live"]["bars"]}},
         pending_reason=lambda d: not (d["multistep"] or d["logo"]),
         optional_inputs=f4_await)
  r3_direct = sorted((RUNS / "v2/round3").glob("e2e_vs_stock_*_cuda.json")) if (RUNS / "v2/round3").exists() else []
  record("fig5_tier2_rsi_compounding.svg", "Closed-loop compiler-code RSI whole-block @TinyJit E2E speedups", fig5_data, fig5_render,
         lambda d: {"cuda": [{"label": sr["label"], "file": sr["file"], "note": sr.get("note"),
                              "rows": {k: v["speedup"] for k, v in sr["rows"].items()},
                              "geomean_valid": gmean([v["speedup"] for v in sr["rows"].values() if v["valid"]])} for sr in d["cuda"]],
                    "metal": None if not d["metal"] else {"device": d["metal"]["device"], "per_patch": d["metal"]["per_patch"],
                                                          "rows": [{k: r[k] for k in ("workload", "dtype", "patch", "speedup_x", "significance")} for r in d["metal"]["rows"]]},
                    "colab": [{"label": c["label"], "file": c["file"], "rows": {k: v["speedup"] for k, v in c["rows"].items()}} for c in d["colab"]],
                    "arch4": {sr["key"]: {k: sr[k] for k in ("label", "geomean_valid", "n_valid", "n")} | {"rows": {k: v for k, v in sr["rows"].items()}} for sr in d["arch4"]},
                    "metal_guard": {sr["patch"]: {k: sr[k] for k in ("label", "geomean_valid", "n_slower")} for sr in d["metal_guard"]}},
         pending_reason=lambda d: not (d["cuda"] or d["metal"]),
         optional_inputs=([] if r3_direct else ["src/runs/v2/round3/e2e_vs_stock_v2-r3-metal-safe_cuda.json"])
                         + ([] if list((RUNS / "v2/tier2_e2e").glob("**/*.json")) else ["src/runs/v2/tier2_e2e/*.json (Colab L4/A100/G4)"]))
  record("fig6_causal_ablation_2gpu.svg", "v2.1-H1 causal isolation: live L4/A100 2x2 + offline regret per cell", fig6_data, fig6_render, _fig6_keys,
         optional_inputs=_v21_awaited())
  record("fig7_uncertainty_ensemble_horizon.svg", "v2.1-H2 deep ensemble vs JEPA divergence & matched-horizon escalation", fig7_data, fig7_render, _fig7_keys)
  record("fig8_real_model_e2e_and_rsi_closure.svg", "v2.1-H3/H4 real-model E2E of atomic PRs & 2nd-order RSI closure", fig8_data, fig8_render, _fig8_keys,
         optional_inputs=[x for x in _v21_awaited() if "verify_final" in x])
  record("fig9_v22_h1_3seed_and_cheap_uncertainty.svg", "v2.2 same-session 3-seed H1 replication & 1x cheap uncertainty baselines", fig9_data, fig9_render, _fig9_keys)
  record("fig10_v22_roofline_and_crossover.svg", "v2.2 PyTorch/tinygrad roofline & whole-model cold-start crossover", fig10_data, fig10_render, _fig10_keys)
  _png_all(out_dir, figs)
  man = {"schema": "tiny_rsi_figures_manifest_v1", "generator": rel(Path(__file__)), "generator_sha256": sha256_file(Path(__file__)),
         "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "python": sys.version.split()[0], "numpy": np.__version__,
         "definitions": {"bad_candidate": f"timed candidate invalid, untimed, or heuristic_us/us < {BAD_THRESH} (also reported for < 1.0 as *_lt100)",
                         "geomean_speedup": "exp(mean(log(speedup_vs_heuristic))) over the per-target kernel intersection of the compared methods",
                         "wall_pct_of_beam4": "100 * sum(method_wall_s) / sum(beam4_wall_s) over the same kernels",
                         "beam4_gmean": "geomean(heuristic_us / beam4_best_us) over beam4_valid kernels only"},
         "figures": figs}
  (out_dir / "figures_manifest.json").write_text(json.dumps(man, indent=1, allow_nan=False) + "\n")
  return man


def main(argv=None):
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument("--out", default=str(OUT_DEFAULT))
  ap.add_argument("--multistep-dir", default=str(MULTISTEP_DIR)); ap.add_argument("--logo-dir", default=str(LOGO_DIR))
  a = ap.parse_args(argv)
  man = build_all(Path(a.out), Path(a.multistep_dir), Path(a.logo_dir))
  for f in man["figures"]: print(f"{f['status']:>13}  {f['figure']}" + (f"  ({f['error']})" if f.get("error") else "") + (f"  overlaps={f.get('text_overlaps')}" if "text_overlaps" in f else ""))
  return 0 if all(f["status"] != "error" for f in man["figures"]) else 1


if __name__ == "__main__":
  sys.exit(main())
