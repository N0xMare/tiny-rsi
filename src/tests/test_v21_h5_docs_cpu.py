"""v2.1 H5: consolidated summary schema, byte-identical benchmark card, figure hygiene and zero PII in public docs (CPU-only)."""
from __future__ import annotations

import getpass
import hashlib
import json
import os
import re
import shutil
import socket
import subprocess
import sys
from pathlib import Path

import pytest

LAB = Path(__file__).resolve().parents[1]
REPO = LAB.parent
sys.path.insert(0, str(LAB / "eval"))
import v21_summary as V  # noqa: E402

CARD = REPO / "docs" / "benchmarks.md"
FIG_DIR = REPO / "docs" / "figures"
V21_FIGS = ("fig6_causal_ablation_2gpu.svg", "fig7_uncertainty_ensemble_horizon.svg", "fig8_real_model_e2e_and_rsi_closure.svg")
HAVE_V21 = (LAB / "runs/v21/h2_ensemble/ensemble_uncertainty.json").is_file()
ENV = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}


@pytest.fixture(scope="module")
def summary():
  if not HAVE_V21: pytest.skip("v2.1 artifacts not on disk")
  return V.build_summary(LAB)


# ---------------------------------------------------------------- v21_summary.py
def test_summary_schema(summary):
  s = summary
  assert s["schema"] == V.SCHEMA and set(s) >= {"status", "h1", "h2", "h3", "h4", "inputs", "missing_optional"}
  assert all(len(i["sha256"]) == 64 and not i["path"].startswith("/") for i in s["inputs"])
  assert [i["path"] for i in s["inputs"]] == sorted(i["path"] for i in s["inputs"])
  off = s["h1"]["offline"]
  assert set(off["cells"]) == {c[0] for c in V.H1_CELLS}
  for c in off["cells"].values():
    assert c["n_seeds"] == len(c["seeds"]) and set(c["missing_seeds"]).isdisjoint(c["seeds"])
  assert off["parity"]["ok"] and off["parity"]["epochs"] == [40]
  assert off["parity"]["lambda_sig_jepa_with_sigreg"] == [0.015] and off["parity"]["lambda_inv_jepa_with_invdyn"] == [0.15]
  assert off["parity"]["rows_reported"] == [89986]
  for g in ("l4", "a100"):
    G = s["h1"]["live"]["gpus"][g]
    assert G["n_present"] == 5
    for k, p in G["paired_full_vs"].items():
      assert p["speedup"]["n"] == 60 and 0 <= p["speedup"]["wilcoxon"]["p"] <= 1
  assert s["h1"]["live"]["t4"]["n_clock_drift_gt3pct"] >= 1 and s["h1"]["live"]["h100"]["n_http_503"] >= 1
  assert s["h2"]["live"]["escalation_sweep"][-1]["norm"] == "per_step"
  c = s["h3"]["rsi_closure"]
  assert 0 < c["absorbed_log_fraction"]["valid_only"] < 1 and c["r3_heuristic_gmean_vs_stock"] > 1
  v = s["h4"]["verify_881"]
  assert v["source_used"] in ("full881", "fallback_v2_r3")
  if v["source_used"] == "fallback_v2_r3":
    inv = v["fallback_v2_r3"]["ood_perf"]["invalid"]
    assert inv["n"] == inv["patch_tc_numerics"] + inv["stock_baseline_numerics"] + inv["other"]


def test_summary_matches_raw_json(summary):
  """spot-check: L4 full-JEPA geomean recomputed directly from the raw search_bench file"""
  import math
  d = json.loads((LAB / "runs/phase3/l4/search_bench_jepa_ab2_encoder_k4_cal.json").read_text())
  g = math.exp(sum(math.log(k["speedup_vs_heuristic"]) for k in d["kernels"]) / len(d["kernels"]))
  assert abs(g - summary["h1"]["live"]["gpus"]["l4"]["cells"]["JEPA_AB2"]["gmean_speedup"]) < 1e-12


def test_summary_byte_deterministic(summary):
  a = V.dumps(summary)
  b = V.dumps(V.build_summary(LAB))
  assert a == b
  assert "NaN" not in a and "Infinity" not in a and str(REPO) not in a


def test_summary_graceful_on_empty_root(tmp_path):
  s = V.build_summary(tmp_path)
  assert s["status"]["h4_verify_source"] == "fallback_v2_r3"
  assert all(v == 0 for v in s["status"]["h1_offline_seeds"].values())
  assert s["h2"]["offline"] is None and s["h3"]["rsi_closure"] is None
  V.dumps(s)  # serialisable, allow_nan=False


def test_full881_picked_up_automatically(tmp_path):
  """the instant verify_final/*_full881.json lands it replaces the fallback, with zero code changes"""
  src = LAB / V.VERIFY_FALLBACK
  if not src.is_file(): pytest.skip("no verify json on disk")
  dst = tmp_path / "runs/v21/verify_final/verify_v21-r3-cap-guarded_full881.json"
  dst.parent.mkdir(parents=True)
  shutil.copy(src, dst)
  s = V.build_summary(tmp_path)
  assert s["h4"]["verify_881"]["source_used"] == "full881"
  assert s["status"]["h4_full881_missing"] == ["pr1-coalesced-group-reduce"]


def test_missing_seed_picked_up_automatically(tmp_path):
  if not HAVE_V21: pytest.skip("v2.1 artifacts not on disk")
  base = LAB / "runs/v21/causal/results"
  src = base / "JEPA_noSIGReg_f1_s42"
  dst = tmp_path / "runs/v21/causal/results/JEPA_noSIGReg_f1_s42"
  dst.mkdir(parents=True)
  for f in ("summary.json", "virgin_eval.json", "eval_preds_JEPA_noSIGReg_f1_s42.json"):
    if (src / f).is_file(): shutil.copy(src / f, dst / f)
  s = V.build_summary(tmp_path)
  assert s["h1"]["offline"]["cells"]["JEPA_noSIGReg"]["seeds"] == [42]
  assert s["h1"]["offline"]["cells"]["JEPA_noSIGReg"]["missing_seeds"] == [43, 44]


def test_paired_stats_basic():
  r = V.paired([0.1] * 20 + [0.0] * 5)
  assert r["n"] == 25 and r["ci95"][0] > 0 and r["p_bootstrap"] < 0.01 and r["n_tie"] == 5
  q = V.qstat([1.0, 2.0, 3.0, 4.0])
  assert q["median"] == 2.5 and q["iqr"] == 1.5


# ---------------------------------------------------------------- benchmark card
def _build_card(out: Path) -> str:
  subprocess.run([sys.executable, str(LAB / "eval/build_benchmarks.py"), "--out", str(out), "--strict"], check=True, env=ENV,
                 cwd=str(REPO), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
  return hashlib.sha256(out.read_bytes()).hexdigest()


def _changed_inputs(card_txt: str) -> list[str]:
  """appendix rows `| `<lab-relative path>` | `<sha256[:12]>` |` whose file changed (or vanished) since the card was built"""
  out = []
  for path, sha12 in re.findall(r"^\| `([A-Za-z0-9_./{},+-]+)` \| `([0-9a-f]{12})` \|$", card_txt, re.M):
    f = LAB / path
    if not f.is_file() or hashlib.sha256(f.read_bytes()).hexdigest()[:12] != sha12: out.append(path)
  return out


def test_card_byte_identical_and_current(tmp_path):
  if not HAVE_V21: pytest.skip("v2.1 artifacts not on disk")
  for _ in range(3):  # an in-flight job may rewrite an input between the two builds; identical inputs must give identical bytes
    h1 = _build_card(tmp_path / "a.md")
    h2 = _build_card(tmp_path / "b.md")
    if h1 == h2 or _changed_inputs((tmp_path / "a.md").read_text()): break
  assert h1 == h2, "two consecutive builds over identical inputs differ"
  committed = CARD.read_text()
  changed = _changed_inputs(committed)
  if changed: pytest.skip(f"{len(changed)} input(s) changed since docs/benchmarks.md was built (e.g. {changed[0]}); rebuild it")
  assert h1 == hashlib.sha256(CARD.read_bytes()).hexdigest(), "docs/benchmarks.md is stale: re-run build_benchmarks.py"


def test_card_has_v21_sections():
  txt = CARD.read_text()
  for s in ("# tiny-rsi v2.1 Results", "## V2.1-H1", "## V2.1-H2", "## V2.1-H3", "## V2.1-H4", "### H4.5 Full 881-kernel", "V2.1 honest limitations",
            "| **v2.1-H1** |", "| **v2.1-H4** |", "# tiny-rsi v2 Results"):
    assert s in txt, s
  import build_benchmarks as B
  assert B.STRICT_BAD_TOKEN_RE.search(txt) is None


# ---------------------------------------------------------------- figures
def test_figures_manifest_clean():
  man = json.loads((FIG_DIR / "figures_manifest.json").read_text())
  figs = {f["figure"]: f for f in man["figures"]}
  for name in V21_FIGS: assert name in figs, name
  for f in man["figures"]:
    if f["status"] != "generated": continue
    assert f["text_overlaps"] == 0 and f["nonfinite"] is False, f["figure"]
    svg = FIG_DIR / f["figure"]
    assert hashlib.sha256(svg.read_bytes()).hexdigest() == f["svg_sha256"], f["figure"]
    png = f.get("png") or {}
    if png.get("status") == "generated":
      p = REPO / png["path"]
      assert p.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n" and hashlib.sha256(p.read_bytes()).hexdigest() == png["sha256"]


def test_v21_svgs_have_no_overlaps_recomputed():
  import make_figures as MF
  for name in V21_FIGS:
    p = FIG_DIR / name
    if not p.is_file(): pytest.skip("figures not generated")
    txt = p.read_text()
    assert MF.svg_text_overlaps(txt) == [] and not MF.svg_nonfinite(txt)


# ---------------------------------------------------------------- zero PII / secrets
PUBLIC = [REPO / "README.md", REPO / "docs/research.md", REPO / "docs/reproducibility.md", CARD,
          LAB / "eval/v21_summary.py", LAB / "eval/build_benchmarks.py",
          LAB / "eval/make_figures.py", Path(__file__)] + sorted(FIG_DIR.glob("*.svg")) + [FIG_DIR / "figures_manifest.json"]


_GENERIC_IDS = {
  "root", "user", "runner", "ubuntu", "debian", "linux", "host", "localhost", "node", "worker",
  "build", "test", "admin", "guest", "docker", "codespace", "vscode", "default", "data", "eval",
  "cuda", "tiny", "jepa", "main", "docs", "github", "actions", "nixos", "macbook",
}


def _pii_patterns() -> list[re.Pattern]:
  pats = [r"/(?:home|Users)/[A-Za-z0-9_.-]+", r"\bhf_[A-Za-z0-9]{20,}", r"\bgh[pousr]_[A-Za-z0-9]{20,}", r"\bsk-[A-Za-z0-9]{20,}",
          r"[A-Za-z0-9._%+-]+@(?!users\.noreply)[A-Za-z0-9.-]+\.(?:com|org|net|io|edu|dev)\b", r"hf://buckets/(?!<|your-org/)[A-Za-z0-9_-]+/"]
  user, host = getpass.getuser(), socket.gethostname().split(".")[0]
  for name in {user, host}:
    if not name or name.lower() in _GENERIC_IDS: continue
    if len(name) >= 5: pats.append(rf"\b{re.escape(name)}\b")
    elif len(name) >= 2: pats += [rf"/{re.escape(name)}/", rf"\b{re.escape(name)}@"]
  return [re.compile(p) for p in pats]


@pytest.mark.parametrize("path", PUBLIC, ids=lambda p: p.name)
def test_zero_pii_or_secrets(path):
  if not path.is_file(): pytest.skip("not generated")
  txt = path.read_text(errors="replace")
  hits = [(p.pattern, m.group(0)) for p in _pii_patterns() for m in p.finditer(txt)]
  assert not hits, hits[:5]


V21_PARTS = ["runs/v21/causal", "runs/v21/live_transfer", "runs/v21/h2_ensemble", "runs/v21/h2_live", "runs/v21/b1_live", "runs/v21/h3_rsi_closure",
             "runs/v21/tier2_patches", "runs/v21/real_model_e2e", "runs/v21/tier2_e2e", "runs/v21/metal", "runs/v21/verify_final"]


@pytest.mark.parametrize("part", V21_PARTS)
def test_card_v21_section_clean_with_partial_artifacts(tmp_path, part):
  """any single v2.1 artifact family on its own renders a v2.1 section with no None/NaN/pending tokens"""
  if not (LAB / part).exists(): pytest.skip("not on disk")
  import build_benchmarks as B
  (tmp_path / part).parent.mkdir(parents=True, exist_ok=True)
  os.symlink(LAB / part, tmp_path / part)
  md = B.render_benchmark_card(B.build_report(tmp_path), allow_partial=True)
  i = md.find("# tiny-rsi v2.1 Results")
  assert i >= 0
  j = md.find("## Cross-Version Mechanistic Summary", i)
  assert j > i
  v21 = md[i:j] + "\n".join(l for l in md.splitlines() if l.startswith("| **v2.1-"))
  assert B.STRICT_BAD_TOKEN_RE.search(v21) is None, B.STRICT_BAD_TOKEN_RE.search(v21)


def test_card_without_v21_has_no_v21_section(tmp_path):
  import build_benchmarks as B
  rep = B.build_report(tmp_path)
  assert "v2.1" not in B.render_benchmark_card(rep, allow_partial=True) and B.validate_v21(rep["v21"]) == []
