"""CPU-only unit & integration tests for upgraded build_benchmarks.py (--strict & --allow-partial).

Run:
  CUDA_VISIBLE_DEVICES="" src/.venv/bin/pytest -q src/tests/test_benchmark_card_cpu.py

Never touches GPUs, never imports torch/tinygrad, never modifies splits.json or docs/benchmarks.md.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

os.environ["CUDA_VISIBLE_DEVICES"] = ""

JEPA_LAB = Path(__file__).resolve().parents[1]
EVAL_DIR = JEPA_LAB / "eval"
SCRIPTS_DIR = JEPA_LAB / "scripts"
TESTS_DIR = JEPA_LAB / "tests"
SCRIPT = EVAL_DIR / "build_benchmarks.py"
PY = sys.executable
ENV = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "2"}

for p in (EVAL_DIR, SCRIPTS_DIR, TESTS_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import build_benchmarks as B  # noqa: E402
import consolidate_track_c as C  # noqa: E402
from test_consolidate_track_c_cpu import _build_three_shard_fixture  # noqa: E402

NON_PENDING_BAD_RE = re.compile(r"(?:—×|\bnan\b|\bNaN\b|\binf\b|-inf|\bNone\b|\{\`|\bTBD\b)")

HAVE_RUNS = (
    (JEPA_LAB / "runs/phase2/audit/final_gate2_stats.json").is_file()
    and (JEPA_LAB / "runs/phase3/a100_gate3_audit.json").is_file()
    and (JEPA_LAB / "runs/tier2/outer_loop_rebaseline.json").is_file()
)
requires_runs = pytest.mark.skipif(not HAVE_RUNS, reason="measured src/runs/ artifacts not present (unpack optional release bundle)")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2), encoding="utf-8")


def _build_complete_hybrid_root(tmp_path: Path) -> Path:
    """Build a complete temp src root combining real Gate 0/1/2/3-audit/Tier-2 JSONs
    with a synthetic non-dry-run merge_summary.json and real consolidated Track C output."""
    root = tmp_path / "hybrid_src"
    root.mkdir(parents=True, exist_ok=True)

    # Copy lightweight real JSON artifacts so mutations never touch the real repo
    for rel in (
        "configs/target_pin.toml",
        "data/splits.json",
        "runs/phase0/gate0_manifest.json",
        "runs/phase1/gate1_manifest.json",
        "runs/phase1/harvest_chunk_01.json",
        "runs/phase2/gate2_manifest.json",
        "runs/phase2/gate2_manifest_vs_b2_r0.json",
        "runs/phase2/audit/final_gate2_stats.json",
        "runs/phase2/audit/phase2_n58_sensitivity.json",
        "runs/phase3/a100_gate3_audit.json",
        "runs/track_c/harvest_unlabeled_summary.json",
        "runs/track_c/virgin_capture_summary.json",
        "runs/track_c/virgin_harvest_summary.json",
        "runs/track_c/abstention_analysis.json",
    ):
        src = JEPA_LAB / rel
        if src.exists():
            dst = root / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)

    # Copy runs/phase3/a100/*.json and runs/tier2/*.json + bug report
    for subdir in ("runs/phase3/a100", "runs/tier2", "runs/v2/selective_5060ti", "runs/v2/multistep/a100_v2b", "runs/v2/metal_transfer", "runs/v2/round3"):
        src_dir = JEPA_LAB / subdir
        if src_dir.is_dir():
            dst_dir = root / subdir
            dst_dir.mkdir(parents=True, exist_ok=True)
            for f in src_dir.iterdir():
                if f.is_file() and f.suffix in (".json", ".md"):
                    shutil.copy2(f, dst_dir / f.name)
    m3_src = JEPA_LAB / "runs/v2/merge_summary_3gpu.json"
    if m3_src.exists():
        (root / "runs/v2").mkdir(parents=True, exist_ok=True)
        shutil.copy2(m3_src, root / "runs/v2/merge_summary_3gpu.json")
    sim_src = JEPA_LAB / "runs/tier2/tc_pad_bug/sim.json"
    if sim_src.exists():
        (root / "runs/tier2/tc_pad_bug").mkdir(parents=True, exist_ok=True)
        shutil.copy2(sim_src, root / "runs/tier2/tc_pad_bug/sim.json")

    # Add non-dry-run multi-GPU merge_summary.json
    _write_json(
        root / "runs/phase3/merge_summary.json",
        {
            "tool": "src/scripts/merge_multi_gpu_traces.py",
            "base_rows": 89986,
            "merged_rows": 109186,
            "rows_added": 19200,
            "dry_run": False,
            "written": True,
            "splits": {"before": "53b74012", "after": "53b74012", "unchanged": True},
            "warnings": [],
            "gpu_spec": {
                "GPU-09046acc-1f65-978a-ea60-bcc39589ef07": [36.0, 32.0, 448.032, 115.016, 28.754, 100.0, 15.53, 12.0],
                "GPU-a100-colab-0001": [108.0, 40.0, 1555.2, 312.0, 19.5, 164.0, 40.0, 8.0],
                "GPU-l4-colab-0002": [58.0, 48.0, 300.0, 121.0, 30.3, 100.0, 22.5, 8.9],
            },
            "per_gpu": {
                "GPU-09046acc-1f65-978a-ea60-bcc39589ef07": {
                    "rows": 89986, "kernels": 2201, "valid_rate": 0.9918,
                    "median_log_speedup_valid": 0.21, "median_speedup_valid": 1.2337, "rows_added_this_merge": 0,
                },
                "GPU-a100-colab-0001": {
                    "rows": 14400, "kernels": 360, "valid_rate": 0.9810,
                    "median_log_speedup_valid": 0.34, "median_speedup_valid": 1.4049, "rows_added_this_merge": 14400,
                },
                "GPU-l4-colab-0002": {
                    "rows": 4800, "kernels": 120, "valid_rate": 0.9850,
                    "median_log_speedup_valid": 0.19, "median_speedup_valid": 1.2092, "rows_added_this_merge": 4800,
                },
            },
        },
    )

    # Generate real consolidated Track C output using consolidate_track_c.py
    shard_stage = tmp_path / "tc_shards"
    shards, lock_path, _ = _build_three_shard_fixture(shard_stage, include_eval_preds=True)
    C.consolidate_track_c(
        shards=shards,
        out_dir=root / "runs/track_c/consolidated",
        virgin_lock=lock_path,
        n_boot=250,
    )
    return root


@requires_runs
def test_real_repo_allow_partial_dry_run_and_all_new_sections(tmp_path: Path) -> None:
    splits_path = JEPA_LAB / "data/splits.json"
    t1_card = JEPA_LAB.parent / "docs/benchmarks.md"
    splits_sha = _sha256(splits_path)
    t1_sha = _sha256(t1_card) if t1_card.exists() else None

    out_md = tmp_path / "partial_card.md"
    out_json = tmp_path / "partial_card.json"
    r = subprocess.run(
        [PY, str(SCRIPT), "--allow-partial", "--out", str(out_md), "--json-out", str(out_json)],
        capture_output=True, text=True, env=ENV, timeout=60,
    )
    assert r.returncode == 0, f"stderr={r.stderr}\nstdout={r.stdout}"
    assert out_md.is_file() and out_json.is_file()

    # Never touch splits.json or docs/benchmarks.md
    assert _sha256(splits_path) == splits_sha
    if t1_sha is not None:
        assert _sha256(t1_card) == t1_sha

    md = out_md.read_text(encoding="utf-8")
    m = NON_PENDING_BAD_RE.search(md)
    assert m is None, f"Forbidden token {m.group(0)!r} near {md[max(0, m.start()-40):m.end()+40]!r}"

    # Executive Gate Summary: all 6 rows
    for g in ("**Gate 0**", "**Gate 1**", "**Gate 2 (Phase 2)**", "**Gate 3 (Phase 3)**", "**Track C**", "**Tier 2**"):
        assert g in md

    # Dataset provenance + Gate 1 ncu + 0% overlap
    assert "53b74012fae2164a" in md
    assert "3,863 / 89,245 (**4.33%**" in md
    assert "**0.0%**" in md

    # Phase 2 n=60 & n=58
    assert "3.438×" in md and "117.5%" in md
    assert "3.202×" in md and "105.4%" in md

    # Phase 3 A100 Gate 3 audit: strict n=60, n=21, drift-stripped n=60 & n=59, slot-0, mechanistic & DVFS disclosure
    assert "2.764× [2.122, 3.666]" in md
    assert "2.983× [1.879, 5.068]" in md
    assert "3.200× [2.408, 4.354]" in md
    assert "3.095× [2.334, 4.179]" in md
    assert "100.9% [88.9%, 114.9%]" in md
    assert "**1.239× [1.090, 1.423]**" in md
    assert "**1.114× [1.015, 1.229]**" in md
    assert "**1.358× [1.139, 1.744]**" in md
    assert "**1.302×**" in md  # slot-0 1-shot unclamped ratio
    assert "**14.7% → 14.7%**" in md and "**16.8% → 27.7%**" in md
    assert "persistence_mode = Disabled" in md and "**38/60**" in md

    # Tier 2 Round 1 -> Round 2, 25/25 fp64 oracle, 10/10 E2E, outer-loop absorbed fraction
    assert "`combined-v2-coalesced`" in md and "**1.1043× [1.0786, 1.1330]**" in md
    assert "`p3-elemwise-upcast`" in md and "`p5-tc-padded`" in md
    assert "**25/25**" in md and "**4 oracle JSONs**" in md
    assert "**1.9024×**" in md and "**1.8501×**" in md
    assert "10/10 | ✅" in md
    assert "**42.17%**" in md and "**37.31%**" in md
    assert "554 → 505" in md

    # Tier 2 DEV=CUDA:PTX Whole-Block E2E verification (cleanly separated from NVRTC matrix)
    assert "5.3a `DEV=CUDA:PTX` Backend Verification" in md
    assert "**1.0029×**" in md and "**1.0016×**" in md
    assert "`0.9992×–1.0112×`" in md
    assert "`-45.7%` to `-10.7%`" in md
    assert "**93.38 ms** on `DEV=CUDA:PTX` vs **17.94 ms** on `DEV=CUDA` NVRTC — **5.21×**" in md
    assert "`combined-v2-coalesced_ptx`" not in md

    # Track C operational selective-abstention & pessimistic reranking
    assert "### 4.5 Operational Selective-Abstention & Pessimistic Reranking" in md
    assert "**46.2%** (0.0004)" in md and "**42.2%** (0.0004)" in md and "**74.7%** (0.0004)" in md
    assert "**2.89×** (6.4e-10)" in md
    assert "[100% frozen SSL]" in md and "**25.8%** (0.0004)" in md
    assert "Part 2 — Per-Candidate Pessimistic Reranking" in md
    assert "spearman_div_oracle_best ρ=0.359" in md
    assert "Pooled `auroc_div_bad_lt1x_or_inv = 0.483`" in md
    assert "`llama` AUROC **0.620**" in md and "`whisper` AUROC **0.526**" in md and "`moe_synth` AUROC **0.587**" in md
    assert "Selective-BEAM escalation" in md

    # Cross-version mechanistic summary & open limitations
    assert "## Cross-Version Mechanistic Summary & Open Limitations" in md
    assert "cross-GPU-invariant representation regularizer" in md
    assert "### Open Limitations" in md
    assert "Offline vs live divergence" in md


@requires_runs
def test_strict_mode_fails_on_missing_required_artifacts(tmp_path: Path) -> None:
    root = _build_complete_hybrid_root(tmp_path)
    (root / "runs/phase3/merge_summary.json").unlink()
    (root / "runs/track_c/consolidated/track_c_summary.json").unlink()
    out_md = tmp_path / "strict_should_fail.md"
    r = subprocess.run([PY, str(SCRIPT), "--root", str(root), "--out", str(out_md)], capture_output=True, text=True, env=ENV, timeout=60)
    assert r.returncode != 0
    assert not out_md.exists()
    err = json.loads(r.stderr)
    assert err["strict_failed"] is True
    joined = " | ".join(err["errors"])
    assert "merge_summary.json" in joined
    assert "consolidated/track_c_summary.json" in joined


@requires_runs
def test_strict_mode_passes_end_to_end_with_consolidated_track_c_and_merge(tmp_path: Path) -> None:
    root = _build_complete_hybrid_root(tmp_path)
    out_md = tmp_path / "FINAL_STRICT_CARD.md"
    out_json = tmp_path / "FINAL_STRICT_CARD.json"

    r = subprocess.run(
        [PY, str(SCRIPT), "--root", str(root), "--out", str(out_md), "--json-out", str(out_json)],
        capture_output=True, text=True, env=ENV, timeout=60,
    )
    assert r.returncode == 0, f"Strict mode failed unexpectedly:\nstderr={r.stderr}\nstdout={r.stdout}"
    assert out_md.is_file() and out_json.is_file()

    md = out_md.read_text(encoding="utf-8")
    m = B.STRICT_BAD_TOKEN_RE.search(md)
    assert m is None, f"Forbidden token {m.group(0)!r} found in strict card!"

    # Multi-GPU merge table
    assert "109,186" in md and "+19,200" in md and "14,400" in md and "4,800" in md
    assert "`sm_120`" in md and "`sm_80`" in md and "`sm_89`" in md

    # Consolidated Track C tables: Stage 1 SSL, 3-seed sample efficiency, paired comparisons, one-shot ledger, 27-run uncertainty
    assert "368,600" in md and "140.50" in md and "0.9771" in md
    assert "Stage 2 `36/36`, Virgin OOD `36/36`, Latent Uncertainty `27/27`" in md
    for meth in ("`JEPA_SSL_probe`", "`JEPA_SSL_finetune`", "`JEPA_scratch`", "`B2_AB2_scratch`"):
        assert meth in md
    assert "`vit`" in md and "`mamba_ssm`" in md
    assert "Paired Comparisons vs. `B2_AB2_scratch`" in md
    assert "**One-Shot Compliant:** ✅" in md
    assert "**Merged Entries:** 63 (`evaluate`: 36, `uncertainty`: 27)" in md
    assert "Latent-Uncertainty Diagnostic" in md
    assert "1.50× / 1.80×" in md  # OOD/Val and Virgin/Val divergence shift ratios


@requires_runs
def test_strict_mode_rejects_dry_run_merge_and_bad_tokens(tmp_path: Path) -> None:
    root = _build_complete_hybrid_root(tmp_path)

    # Case 1: dry_run=True in merge_summary.json -> strict fails
    mp = root / "runs/phase3/merge_summary.json"
    md_obj = json.loads(mp.read_text())
    md_obj["dry_run"] = True
    _write_json(mp, md_obj)
    r = subprocess.run([PY, str(SCRIPT), "--root", str(root), "--out", str(tmp_path / "fail1.md")], capture_output=True, text=True, env=ENV, timeout=60)
    assert r.returncode != 0
    assert "merge_summary.json" in r.stderr

    # Case 2: validate_strict catches TBD / NaN / PENDING directly
    md_obj["dry_run"] = False
    _write_json(mp, md_obj)
    rep = B.build_report(root)
    clean_md = B.render_benchmark_card(rep, allow_partial=False)
    assert B.validate_strict(rep, clean_md) == []
    for bad in ("Result is TBD here", "Value is NaN", "Status: PENDING"):
        errs = B.validate_strict(rep, clean_md + f"\n{bad}\n")
        assert any("Forbidden token" in e for e in errs), f"Expected forbidden token error for {bad!r}"


@requires_runs
def test_zero_hand_typed_numbers_mutation_sensitivity(tmp_path: Path) -> None:
    root = _build_complete_hybrid_root(tmp_path)

    # Mutate Tier 2 outer_loop_rebaseline.json and A100 a100_gate3_audit.json
    olr_p = root / "runs/tier2/outer_loop_rebaseline.json"
    olr = json.loads(olr_p.read_text())
    olr["outer_loop_rebaseline"]["view_b_all_866_valid_ood_vs_traces_lance"]["per_family"]["llama"]["pct_log_speedup_absorbed"] = 77.77
    _write_json(olr_p, olr)

    a100_p = root / "runs/phase3/a100_gate3_audit.json"
    a100 = json.loads(a100_p.read_text())
    a100["variants"]["n60_strict"]["pairs"]["jepa_ab2_encoder_k4_cal__vs__supervised_ab2_encoder_k4_cal"]["geomean_ratio_A_over_B"] = 1.8888
    _write_json(a100_p, a100)

    out_md = tmp_path / "mutated.md"
    r = subprocess.run([PY, str(SCRIPT), "--root", str(root), "--out", str(out_md)], capture_output=True, text=True, env=ENV, timeout=60)
    assert r.returncode == 0, r.stderr
    md = out_md.read_text(encoding="utf-8")
    assert "**77.77%**" in md and "**42.17%**" not in md
    assert "**1.889×" in md and "**1.239×" not in md


@requires_runs
def test_optional_l4_third_architecture_replication_both_schemas(tmp_path: Path) -> None:
    """Optional 3rd-arch L4 (sm_89) section: absent does not break --strict; renders cleanly from l4_gate3_audit.json or raw search_bench."""
    # Case 1: L4 absent -> --strict still passes cleanly and omits 3.3 L4 block
    root = _build_complete_hybrid_root(tmp_path / "case1")
    out1 = tmp_path / "case1_card.md"
    r1 = subprocess.run([PY, str(SCRIPT), "--root", str(root), "--out", str(out1)], capture_output=True, text=True, env=ENV, timeout=60)
    assert r1.returncode == 0, r1.stderr
    md1 = out1.read_text(encoding="utf-8")
    assert B.STRICT_BAD_TOKEN_RE.search(md1) is None
    assert "3rd-Architecture Replication" not in md1

    # Case 2: l4_gate3_audit.json present (matching a100_gate3_audit.json schema) -> renders cleanly & passes --strict
    a100_doc = json.loads((root / "runs/phase3/a100_gate3_audit.json").read_text())
    l4_doc = json.loads(json.dumps(a100_doc))
    l4_doc["gpu_environment"] = {
        "name": "NVIDIA L4", "compute_cap": "8.9", "sm_count": 58,
        "persistence_mode": "Disabled", "max_graphics_mhz": "2040", "max_memory_mhz": "6251",
    }
    l4_doc["variants"]["n60_strict"]["pairs"]["jepa_ab2_encoder_k4_cal__vs__supervised_ab2_encoder_k4_cal"]["geomean_ratio_A_over_B"] = 1.195
    l4_doc["mechanistic_diagnosis_jepa_vs_b2"]["op_profiles_l4"] = {
        "jepa_ab2_encoder_k4_cal": {"all_timed_slower_than_heur_frac": 0.151, "fallback_heuristic": 8},
        "supervised_ab2_encoder_k4_cal": {"all_timed_slower_than_heur_frac": 0.264, "fallback_heuristic": 15},
    }
    _write_json(root / "runs/phase3/l4_gate3_audit.json", l4_doc)

    out2 = tmp_path / "case2_card.md"
    r2 = subprocess.run([PY, str(SCRIPT), "--root", str(root), "--out", str(out2)], capture_output=True, text=True, env=ENV, timeout=60)
    assert r2.returncode == 0, r2.stderr
    md2 = out2.read_text(encoding="utf-8")
    assert B.STRICT_BAD_TOKEN_RE.search(md2) is None
    assert "### 3.3 3rd-Architecture Replication (`sm_120 → NVIDIA L4 Ada sm_89`)" in md2
    assert "NVIDIA L4" in md2 and "`sm_89`" in md2 and "**1.195×" in md2
    assert "**15.1%**" in md2 and "**26.4%**" in md2

    # Case 3: No l4_gate3_audit.json, but raw runs/phase3/l4/search_bench_*.json exist -> renders fallback table cleanly
    (root / "runs/phase3/l4_gate3_audit.json").unlink()
    l4_dir = root / "runs/phase3/l4"
    _write_json(
        l4_dir / "colab_summary_l4.json",
        {
            "gpu_tag": "l4",
            "gpu": {"name": "NVIDIA L4", "uuid": "GPU-l4-test", "compute_cap": "8.9", "sm_count": 58, "driver_version": "550.54"},
            "tinygrad_gpu_info": {"info": {"name": "NVIDIA L4", "uuid": "GPU-l4-test", "cc": "8.9", "sm_count": 58}},
        },
    )
    for fname, meth, role, sp in (
        ("search_bench_jepa_ab2_encoder_k4_cal.json", "jepa_ab2_encoder_k4", "C", 2.60),
        ("search_bench_supervised_ab2_encoder_k4_cal.json", "supervised_ab2_encoder_k4", "B2", 2.00),
    ):
        _write_json(
            l4_dir / fname,
            {
                "method": meth, "role": role, "mode": "encoder_score", "top_k": 4, "calibrated": True,
                "kernels": [
                    {
                        "kernel_hash": f"k{i}", "model_family": "llama",
                        "heuristic_us": 100.0, "method_best_us": 100.0 / sp, "beam4_best_us": 40.0,
                        "beam4_valid": True, "method_wall_s": 2.0, "beam4_wall_s": 12.0,
                        "valid": True, "num_err_max": 0.0, "fallback_heuristic": False,
                    }
                    for i in range(6)
                ],
            },
        )
    out3 = tmp_path / "case3_card.md"
    r3 = subprocess.run([PY, str(SCRIPT), "--root", str(root), "--out", str(out3)], capture_output=True, text=True, env=ENV, timeout=60)
    assert r3.returncode == 0, r3.stderr
    md3 = out3.read_text(encoding="utf-8")
    assert B.STRICT_BAD_TOKEN_RE.search(md3) is None
    assert "### 3.3 3rd-Architecture Replication (`sm_120 → NVIDIA L4 Ada sm_89`)" in md3
    assert "**1.300×**" in md3  # 2.60 / 2.00

