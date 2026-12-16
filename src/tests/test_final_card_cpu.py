"""CPU-only unit & integration tests for src/eval/build_benchmarks.py.

Run:
  CUDA_VISIBLE_DEVICES="" src/.venv/bin/pytest -q src/tests/test_final_card_cpu.py

Never touches the GPU, never imports torch/tinygrad, never modifies splits.json or docs/benchmarks.md.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

os.environ["CUDA_VISIBLE_DEVICES"] = ""

JEPA_LAB = Path(__file__).resolve().parents[1]
SCRIPT = JEPA_LAB / "eval" / "build_benchmarks.py"
PY = sys.executable
ENV = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "2"}

BAD_TOKEN_RE = re.compile(r"(?:—×|\bnan\b|\bNaN\b|\binf\b|-inf|\bNone\b|\{\`)")


def _load_module():
  spec = importlib.util.spec_from_file_location("build_benchmarks", SCRIPT)
  mod = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(mod)
  return mod


MOD = _load_module()


def _sha256(p: Path) -> str:
  return hashlib.sha256(p.read_bytes()).hexdigest()


def _write_json(p: Path, obj) -> Path:
  p.parent.mkdir(parents=True, exist_ok=True)
  p.write_text(json.dumps(obj, indent=1), encoding="utf-8")
  return p


def _assert_clean_markdown(md: str) -> None:
  m = BAD_TOKEN_RE.search(md)
  assert m is None, f"Found forbidden token {m.group(0)!r} around: {md[max(0, m.start()-40):m.end()+40]!r}"
  assert md.startswith("# tiny-rsi")


# ====================================================================================================== synthetic builders
def _make_search_bench(method: str, role: str, mode: str, calibrated: bool, speedups: list[float], beam4_speedups: list[float],
                       wall_frac: float = 0.12, b4_invalid_idx: set[int] | None = None, meth_invalid_idx: set[int] | None = None) -> dict:
  b4_invalid_idx = b4_invalid_idx or set()
  meth_invalid_idx = meth_invalid_idx or set()
  fams = ("llama", "whisper", "moe_synth")
  kernels = []
  for i, (sm, sb) in enumerate(zip(speedups, beam4_speedups)):
    kh = hashlib.sha256(f"p3-kernel-{i}".encode()).hexdigest()
    heur_us = 100.0 + 10.0 * i
    b4_valid = i not in b4_invalid_idx
    b4_us = heur_us / sb if b4_valid else heur_us
    m_valid = i not in meth_invalid_idx
    m_us = heur_us / sm if m_valid else heur_us
    bw = 20.0 + i
    mw = bw * wall_frac
    kernels.append({
        "kernel_hash": kh,
        "model_family": fams[i % 3],
        "heuristic_us": heur_us,
        "beam4_best_us": b4_us,
        "beam4_valid": b4_valid,
        "beam4_reason": "" if b4_valid else "numerical_mismatch",
        "beam4_wall_s": bw,
        "method_best_us": m_us,
        "method_wall_s": mw,
        "speedup_vs_heuristic": heur_us / m_us,
        "beam4_speedup_fraction": None,
        "wall_time_fraction": mw / bw,
        "num_compiled": 4,
        "num_err_max": 0.001 if m_valid else None,
        "valid": m_valid,
        "fallback_heuristic": not m_valid,
        "tc_used": (i % 4 == 0),
        "num_tol_atol": 1e-4,
        "num_tol_rtol": 1e-3,
        "out_dtypes": ["bf16"],
    })
  return {
      "method": method,
      "role": role,
      "mode": mode,
      "top_k": 4,
      "calibrated": calibrated,
      "horizon": 6,
      "beam_width": 4,
      "kernels": kernels,
  }


def _populate_synthetic_phase3(root: Path) -> None:
  # Local GPU spec
  _write_json(root / "runs/phase1/harvest_chunk_01.json", {
      "gpu_spec": [36.0, 32.0, 448.032, 115.016, 28.754, 100.0, 15.53, 12.0],
      "gpu_info": {"name": "NVIDIA GeForce RTX 5060 Ti", "uuid": "GPU-local-5060", "sm_count": 36, "l2_bytes": 33554432, "vram_bytes": 16673865728, "cc": "12.0"},
  })

  # A100 complete (3A + 3B with cal and nocal search_bench_*.json)
  a100 = root / "runs/phase3/a100"
  _write_json(a100 / "colab_summary_a100.json", {
      "worker": "colab_phase3_worker",
      "gpu_tag": "a100",
      "ok": True,
      "errors": [],
      "gpu": {"name": "NVIDIA A100-SXM4-40GB", "uuid": "GPU-a100-uuid", "memory.total": "40960", "compute_cap": "8.0", "driver_version": "550.54.15", "sm_count": 108},
      "tinygrad_gpu_info": {
          "gpu_spec": [108.0, 40.0, 1555.2, 312.0, 19.5, 164.0, 40.0, 8.0],
          "info": {"name": "NVIDIA A100-SXM4-40GB", "uuid": "GPU-a100-uuid", "sm_count": 108, "l2_bytes": 40 * 1024**2, "vram_bytes": 40 * 1024**3, "cc": "8.0"},
      },
      "steps": {"phase3a_harvest": {"lance": {"exists": True, "rows": 14400, "kernels": 360, "valid": 14256, "tc_used": 180}}},
  })
  b4_sp = [2.0, 3.0, 1.5, 4.0, 2.5, 1.8, 3.2, 2.2, 1.6, 2.8, 3.5, 1.9]
  cal_sp = [2.1, 3.1, 1.55, 4.2, 2.6, 1.85, 3.3, 2.3, 1.65, 2.9, 3.7, 2.0]
  nocal_sp = [1.7, 2.5, 1.3, 3.4, 2.0, 1.5, 2.6, 1.8, 1.4, 2.3, 2.9, 1.5]
  _write_json(a100 / "search_bench_jepa_ab2_encoder_k4_cal.json", _make_search_bench("jepa_ab2_encoder_k4", "C", "encoder_score", True, cal_sp, b4_sp, 0.11, b4_invalid_idx={11}))
  _write_json(a100 / "search_bench_jepa_ab2_encoder_k4_nocal.json", _make_search_bench("jepa_ab2_encoder_k4", "C", "encoder_score", False, nocal_sp, b4_sp, 0.10, b4_invalid_idx={11}, meth_invalid_idx={10}))
  _write_json(a100 / "search_bench_supervised_ab2_encoder_k4_cal.json", _make_search_bench("supervised_ab2_encoder_k4", "B2", "encoder_score", True, [x * 0.95 for x in cal_sp], b4_sp, 0.15, b4_invalid_idx={11}))
  _write_json(a100 / "harvest_summary_a100.json", {
      "kernels_done": 360, "rows_written": 14400, "transitions": 14400, "valid_rate": 0.99,
      "tc_used_rows": 180, "throughput_transitions_per_s": 8.5, "clock_drift_rejections": 0, "wall_s": 1694.1,
      "guard": {"ok": True, "problems": []},
      "gpu_spec": [108.0, 40.0, 1555.2, 312.0, 19.5, 164.0, 40.0, 8.0],
      "gpu_info": {"name": "NVIDIA A100-SXM4-40GB", "uuid": "GPU-a100-uuid", "sm_count": 108, "cc": "8.0"},
  })

  # L4 summary-fallback only (colab_summary_l4.json without individual search_bench_*.json)
  l4 = root / "runs/phase3/l4"
  _write_json(l4 / "colab_summary_l4.json", {
      "worker": "colab_phase3_worker",
      "gpu_tag": "l4",
      "ok": True,
      "errors": [],
      "gpu": {"name": "NVIDIA L4", "uuid": "GPU-l4-uuid", "memory.total": "23034", "compute_cap": "8.9", "driver_version": "550.54.15", "sm_count": 58},
      "tinygrad_gpu_info": {
          "gpu_spec": [58.0, 48.0, 300.0, 121.0, 30.3, 100.0, 22.5, 8.9],
          "info": {"name": "NVIDIA L4", "uuid": "GPU-l4-uuid", "sm_count": 58, "l2_bytes": 48 * 1024**2, "vram_bytes": int(22.5 * 1024**3), "cc": "8.9"},
      },
      "steps": {
          "phase3b_transfer": {
              "runs": [{
                  "file": "search_bench_jepa_ab2_latent_k4_cal.json", "returncode": 0, "wall_s": 120.0, "timed_out": False,
                  "summary": {
                      "method": "jepa_ab2_latent_k4", "role": "C", "mode": "latent_rollout", "calibrated": True,
                      "kernels": 60, "errors": 0, "valid": 60,
                      "geomean_speedup_vs_heuristic": 2.85, "geomean_speedup_vs_beam4": 0.99, "median_wall_time_fraction": 0.14, "fallback_heuristic": 2,
                  },
              }]
          },
          "phase3a_harvest": {
              "harvest_summary": {"kernels_done": 120, "rows_written": 4800, "valid_rate": 0.985, "tc_used_rows": 40, "throughput_transitions_per_s": 3.2, "clock_drift_rejections": 0, "wall_s": 1500.0, "guard": {"ok": True}},
              "lance": {"exists": True, "rows": 4800, "kernels": 120, "valid": 4728, "tc_used": 40},
          },
      },
  })

  # Empty g4 dir -> must stay Pending; h100 absent -> must stay Pending
  (root / "runs/phase3/g4").mkdir(parents=True, exist_ok=True)

  # merge_summary.json matching merge_multi_gpu_traces.py
  _write_json(root / "runs/phase3/merge_summary.json", {
      "tool": "src/scripts/merge_multi_gpu_traces.py",
      "base_rows": 89986,
      "merged_rows": 109186,
      "rows_added": 19200,
      "dry_run": False,
      "splits": {"unchanged": True},
      "warnings": [],
      "gpu_spec": {
          "GPU-local-5060": [36.0, 32.0, 448.032, 115.016, 28.754, 100.0, 15.53, 12.0],
          "GPU-a100-uuid": [108.0, 40.0, 1555.2, 312.0, 19.5, 164.0, 40.0, 8.0],
          "GPU-l4-uuid": [58.0, 48.0, 300.0, 121.0, 30.3, 100.0, 22.5, 8.9],
      },
      "per_gpu": {
          "GPU-local-5060": {"rows": 89986, "kernels": 2201, "valid_rate": 0.9918, "median_log_speedup_valid": 0.21, "median_speedup_valid": 1.2337, "rows_added_this_merge": 0},
          "GPU-a100-uuid": {"rows": 14400, "kernels": 360, "valid_rate": 0.9900, "median_log_speedup_valid": 0.35, "median_speedup_valid": 1.4191, "rows_added_this_merge": 14400},
          "GPU-l4-uuid": {"rows": 4800, "kernels": 120, "valid_rate": 0.9850, "median_log_speedup_valid": 0.18, "median_speedup_valid": 1.1972, "rows_added_this_merge": 4800},
      },
  })


def _populate_synthetic_track_c(root: Path, run_tag: str = "h100_v1", virgin_base_regret: float = 0.0610) -> None:
  tc = root / "runs/track_c"
  _write_json(tc / "harvest_unlabeled_summary.json", {
      "dataset_rows": 368600, "kernels_done": 2372, "kernel_errors": 0, "wall_s": 112.3,
      "selection": {"per_family": {"resnet": 374, "convnext": 250}},
      "worker_summary": {"cuda_device_opened": False},
  })
  _write_json(tc / "virgin_capture_summary.json", {
      "pretrain_count": 1250, "virgin_count": 240, "families": {"vit": 120, "mamba_ssm": 120},
      "phase1_overlap": 0, "pretrain_virgin_overlap": 0, "virgin_lock_sha256": "001c25cd6ed0f172", "cuda_device_opened": False,
  })
  _write_json(tc / "virgin_harvest_summary.json", {
      "kernels_done": 240, "rows_written": 9636, "valid_rate": 0.9976, "tc_used_rows": 390,
      "clock_drift_rejections": 0, "wall_s": 3129.3, "guard": {"ok": True},
      "gpu_info": {"name": "NVIDIA GeForce RTX 5060 Ti", "cc": "12.0"},
  })

  rdir = tc / run_tag
  _write_json(rdir / "ssl/ssl_pretrain_summary.json", {
      "mode": "pretrain", "checkpoint": "/tmp/ssl_backbone.pt", "checkpoint_sha256": "abcdef1234567890",
      "best_epoch": 27, "best_sslval_loss": 0.3412,
      "final_sslval": {"loss": 0.3490, "effective_rank": 58.42, "l_pred": 0.1123, "l_sig": 0.7210, "l_inv": 0.3850, "invdyn_op_acc": 0.9985},
      "rows": 368600, "rows_with_labels_ignored": 0, "kernels": 2372,
      "families": ["convnext", "depthwise_mobilenet", "dit", "gpt2", "gqa_mla", "qwen", "resnet", "unet"],
  })

  cells = {}
  ledger_entries = []
  base_reg = {"JEPA_SSL_finetune": virgin_base_regret, "JEPA_SSL_probe": 0.0890, "JEPA_scratch": 0.1150, "B2_AB2_scratch": 0.1080}
  frac_mult = {0.1: 1.35, 0.25: 1.15, 1.0: 1.0}
  for meth in ("JEPA_SSL_probe", "JEPA_SSL_finetune", "JEPA_scratch", "B2_AB2_scratch"):
    is_jepa = meth != "B2_AB2_scratch"
    for frac in (0.1, 0.25, 1.0):
      vr = base_reg[meth] * frac_mult[frac]
      cells[f"{meth}@{frac:g}"] = {
          "method": meth, "label_frac": frac, "seeds": [42, 43, 44],
          "val_regret": {"median": vr * 0.7, "iqr": 0.0031, "n": 3, "values": [vr * 0.68, vr * 0.7, vr * 0.72]},
          "val_spearman": {"median": 0.912, "iqr": 0.008, "n": 3, "values": [0.908, 0.912, 0.916]},
          "dev_ood_regret": {"median": vr * 1.1, "iqr": 0.0052, "n": 3, "values": [vr * 1.05, vr * 1.1, vr * 1.15]},
          "dev_ood_spearman": {"median": 0.745, "iqr": 0.014, "n": 3, "values": [0.738, 0.745, 0.752]},
          "virgin_regret": {"median": vr, "iqr": 0.0044, "n": 3, "values": [vr - 0.004, vr, vr + 0.004]},
          "virgin_spearman": {"median": 0.781, "iqr": 0.011, "n": 3, "values": [0.775, 0.781, 0.786]},
          "unc_spearman_val": {"median": 0.421, "iqr": 0.025, "n": 3, "values": [0.40, 0.421, 0.44]} if is_jepa else None,
          "unc_spearman_dev_ood": {"median": 0.512, "iqr": 0.031, "n": 3, "values": [0.49, 0.512, 0.53]} if is_jepa else None,
          "unc_auroc_dev_ood": {"median": 0.742, "iqr": 0.018, "n": 3, "values": [0.73, 0.742, 0.75]} if is_jepa else None,
          "unc_spearman_virgin": {"median": 0.488, "iqr": 0.029, "n": 3, "values": [0.47, 0.488, 0.50]} if is_jepa else None,
      }
      for seed in (42, 43, 44):
        tag = f"{meth}_f{frac:g}_s{seed}"
        ck_sha = hashlib.sha256(tag.encode()).hexdigest()
        ledger_entries.append({"checkpoint": f"/tmp/{tag}.pt", "checkpoint_sha256": ck_sha, "what": "evaluate", "time": "2026-12-12T20:00:00Z", "forced": False})
        fe = rdir / "final_eval" / tag
        _write_json(fe / f"virgin_eval_{tag}.json", {
            "mode": "evaluate", "model": tag, "virgin_ood": {
                "rollout_regret": vr, "spearman": 0.781,
                "per_family": {
                    "vit": {"rollout_regret": vr * 0.9, "spearman": 0.805},
                    "mamba_ssm": {"rollout_regret": vr * 1.1, "spearman": 0.755},
                },
            },
        })
        if is_jepa:
          ledger_entries.append({"checkpoint": f"/tmp/{tag}.pt", "checkpoint_sha256": ck_sha, "what": "uncertainty", "time": "2026-12-12T20:01:00Z", "forced": False})
          _write_json(fe / f"uncertainty_{tag}.json", {
              "mode": "uncertainty", "model": tag, "splits": {
                  "val": {"spearman_div_err": 0.421, "auroc_div_err_gt_median": 0.690, "spearman_within_horizon_mean": 0.31},
                  "test_ood": {"spearman_div_err": 0.512, "auroc_div_err_gt_median": 0.742, "auroc_div_err_top_quartile": 0.791, "spearman_within_horizon_mean": 0.39},
                  "virgin_ood": {"spearman_div_err": 0.488, "auroc_div_err_gt_median": 0.728, "spearman_within_horizon_mean": 0.36},
              },
          })

  _write_json(rdir / "track_c_summary.json", {
      "cells": cells,
      "statistic": "median + IQR over seeds (42, 43, 44)",
      "dev_ood": "llama/whisper/moe_synth (test_ood)",
      "virgin_ood": "vit + mamba_ssm (one-shot, ledgered)",
  })
  _write_json(rdir / "virgin_eval_ledger.json", {"entries": ledger_entries})


def _populate_synthetic_tier2_full_ood(root: Path, llama_patch_scale: float = 0.75) -> None:
  t2 = root / "runs/tier2"
  per_kernel = []
  # 881 kernels: 304 llama, 273 whisper, 304 moe_synth
  counts = [("llama", 304, llama_patch_scale), ("whisper", 273, 0.95), ("moe_synth", 304, 0.98)]
  idx = 0
  for fam, cnt, pscale in counts:
    for j in range(cnt):
      base_us = 100.0 + (j % 50) * 20.0
      patch_us = base_us * (pscale if j % 5 == 0 else 1.0)
      per_kernel.append({
          "kernel_hash": hashlib.sha256(f"full-{idx}".encode()).hexdigest(),
          "model_family": fam, "base_us": base_us, "patch_us": patch_us, "valid": True, "speedup": base_us / patch_us,
      })
      idx += 1

  gm = math.exp(sum(math.log(r["speedup"]) for r in per_kernel) / len(per_kernel))
  pf = {}
  for fam, cnt, _ in counts:
    fs = [r["speedup"] for r in per_kernel if r["model_family"] == fam]
    fgm = math.exp(sum(math.log(s) for s in fs) / len(fs))
    pf[fam] = {
        "n": cnt, "geomean_speedup": fgm, "ci95": [fgm * 0.99, fgm * 1.01],
        "frac_improved": sum(s > 1.05 for s in fs) / cnt, "frac_regressed": 0.0, "worst_speedup": min(fs),
    }

  _write_json(t2 / "verify_full_ood_combined-p1-p2-p4.json", {
      "tool": "src/eval/verify_patch.py",
      "stage": "full_ood",
      "branch": "rsi/combined-p1-p2-p4",
      "n_stage_kernels": 881,
      "patch_accepted": True,
      "fail_reasons": [],
      "commands": [
          {"tag": "replay_base", "wall_s": 50.0},
          {"tag": "replay_patch", "wall_s": 51.5},
      ],
      "gates": {
          "diff": {"passed": True, "lines_added": 18, "lines_deleted": 9},
          "unit_tests": {"passed": True, "tinygrad_unit_tests": {"n_ok_patch": 32, "n_ok_base": 32}, "process_replay": {"n_kernels": 2201, "n_changed_schedules": 176, "n_changed_schedules_all": 410}},
          "numerical_5seed": {"passed": True, "failures": [], "n_tc_used": 62},
          "ood_perf": {
              "passed": True, "stage": "full_ood", "n_kernels": 881, "n_expected": 881,
              "geomean_speedup": gm, "ci95": [gm * 0.992, gm * 1.008],
              "wilcoxon": {"statistic": 1200.0, "p": 1.2e-15},
              "fast_1.05": 0.20, "fast_1.25": 0.07, "fast_1.5": 0.03,
              "frac_improved": 0.20, "frac_regressed": 0.0, "n_changed_schedules": 176,
              "per_family": pf, "per_kernel": per_kernel,
          },
      },
  })


# ====================================================================================================== tests
HAVE_PHASE2_RUNS = (
  (JEPA_LAB / "runs/phase2/audit/final_gate2_stats.json").is_file()
  and (JEPA_LAB / "runs/tier2/tc_fp64_phase2.json").is_file()
)
requires_phase2_runs = pytest.mark.skipif(not HAVE_PHASE2_RUNS, reason="measured src/runs/ artifacts not present (unpack optional release bundle)")


@requires_phase2_runs
def test_real_repo_artifacts_cli_and_numbers(tmp_path):
  """Run the CLI on the real src/ artifacts writing to a temp path; verify exact numbers & zero mutations."""
  splits_path = JEPA_LAB / "data/splits.json"
  t1_card = JEPA_LAB.parent / "docs/benchmarks.md"
  splits_sha_before = _sha256(splits_path)
  t1_sha_before = _sha256(t1_card) if t1_card.exists() else None

  out_md = tmp_path / "FINAL_BENCHMARK_CARD.md"
  out_json = tmp_path / "card_summary.json"
  r = subprocess.run([PY, str(SCRIPT), "--allow-partial", "--out", str(out_md), "--json-out", str(out_json)], capture_output=True, text=True, env=ENV, timeout=60)
  assert r.returncode == 0, f"CLI failed:\nstdout={r.stdout}\nstderr={r.stderr}"
  assert out_md.is_file() and out_json.is_file()

  # Guardrails: splits.json and docs/benchmarks.md must NOT be modified
  assert _sha256(splits_path) == splits_sha_before
  if t1_sha_before is not None:
    assert _sha256(t1_card) == t1_sha_before

  md = out_md.read_text(encoding="utf-8")
  _assert_clean_markdown(md)

  # Verify Phase 2 exact values against real JSONs
  fg = json.loads((JEPA_LAB / "runs/phase2/audit/final_gate2_stats.json").read_text())
  n58 = json.loads((JEPA_LAB / "runs/phase2/audit/phase2_n58_sensitivity.json").read_text())
  tc_p2 = json.loads((JEPA_LAB / "runs/tier2/tc_fp64_phase2.json").read_text())
  tc_p1 = json.loads((JEPA_LAB / "runs/tier2/tc_fp64_p1.json").read_text())

  # Offline regret & Spearman
  assert f"{fg['stat_tests']['means']['B1']['mean_regret_H1_4']:.4f}" in md
  assert f"{fg['stat_tests']['means']['B2_AB2']['mean_regret_H1_4']:.4f}" in md
  assert f"{fg['stat_tests']['means']['C_AB2_enc']['mean_regret_H1_4']:.4f}" in md
  assert f"{fg['stat_tests']['means']['C_AB2_hyb']['mean_regret_H1_4']:.4f}" in md
  assert f"{fg['stat_tests']['means']['C_AB2_lat']['mean_regret_H1_4']:.4f}" in md
  assert "0.725" in md and "0.719" in md  # OOD Spearman rows from gate2_manifest

  # Live n=60 and n=58
  enc60 = n58["variants"]["n60_all"]["methods"]["C_AB2_enc"]
  enc58 = n58["variants"]["n58_excl_beam4_invalid"]["methods"]["C_AB2_enc"]
  assert f"{enc60['geomean_speedup_vs_heur']:.3f}×" in md
  assert f"{enc60['pct_of_beam4']:.1f}%" in md
  assert f"{enc58['geomean_speedup_vs_heur']:.3f}×" in md
  assert f"{enc58['pct_of_beam4']:.1f}%" in md
  assert "941cb5031cea" in md and "b7c42757f380" in md

  # tc_fp64 proofs: Phase 2 (8/8) and Tier 2 p1 (6/6)
  assert f"**{tc_p2['summary']['n_tc_closer_to_fp64']}/{tc_p2['summary']['n_selected']}**" in md
  assert f"**{tc_p1['summary']['n_tc_closer_to_fp64']}/{tc_p1['summary']['n_selected']}**" in md

  # Phase 3 local hardware spec + Pending remote GPUs
  assert "sm_120" in md and "NVIDIA GeForce RTX 5060 Ti" in md
  assert "**[Pending]**" in md

  # Track C local corpora
  assert "368,600" in md and "2,372" in md and "9,636" in md

  # Tier 2 screen60 patches + E2E workloads + bug diagnosis
  for pname in ("p1-tc-multi-reduce", "p2-group-reduce", "p3-elemwise-upcast", "p4-group-reduce-warp", "p5-tc-padded", "combined-p1-p2-p4"):
    assert pname in md
  for wl in ("llama_block_fwd", "llama_block_fwd_bwd", "whisper_block_fwd", "resnet_block_fwd", "moe_block_fwd"):
    assert wl in md
  assert "no upstream tinygrad codegen bug was found" in md


def test_empty_root_graceful_pending_no_crash(tmp_path):
  """When no artifacts exist at all, generator exits 0 and renders clean [Pending] blocks without NaN/None/crash."""
  empty_root = tmp_path / "empty_src"
  empty_root.mkdir()
  out_md = tmp_path / "empty_card.md"
  r = subprocess.run([PY, str(SCRIPT), "--allow-partial", "--root", str(empty_root), "--out", str(out_md)], capture_output=True, text=True, env=ENV, timeout=60)
  assert r.returncode == 0, r.stderr
  md = out_md.read_text(encoding="utf-8")
  _assert_clean_markdown(md)
  assert md.count("[Pending]") >= 6
  summary = json.loads(r.stdout)
  assert all(v == "Pending" for v in summary["statuses"].values())


def test_synthetic_phase3_cross_gpu_transfer_and_merge(tmp_path):
  root = tmp_path / "p3_root"
  _populate_synthetic_phase3(root)
  rep = MOD.build_report(root)
  md = MOD.render_benchmark_card(rep)
  _assert_clean_markdown(md)

  assert rep["phase3"]["status"] == "Complete"
  assert "sm_120" in md and "sm_80" in md and "sm_89" in md
  assert "NVIDIA A100-SXM4-40GB" in md and "NVIDIA L4" in md
  # Pending GPUs rendered cleanly alongside completed GPUs
  assert "| `h100` | [Pending] |" in md
  assert "| `g4` | [Pending] |" in md
  # Cal vs NoCal paired delta present with positive gain
  assert len(rep["phase3"]["cal_vs_nocal"]) == 1
  pair = rep["phase3"]["cal_vs_nocal"][0]
  assert pair["gpu_tag"] == "a100" and pair["geomean_gain_pct"] > 0 and pair["p_boot"] is not None and pair["p_wilcoxon"] is not None
  assert "Paired 2-Shot Calibration Delta" in md
  # Multi-GPU merge summary
  assert "109,186" in md and "+19,200" in md
  assert "14,400" in md and "4,800" in md


def test_synthetic_track_c_ssl_sweep_virgin_and_uncertainty(tmp_path):
  root = tmp_path / "tc_root"
  _populate_synthetic_track_c(root)
  rep = MOD.build_report(root)
  md = MOD.render_benchmark_card(rep)
  _assert_clean_markdown(md)

  assert rep["track_c"]["status"] == "Complete"
  assert len(rep["track_c"]["runs"]) == 1
  run = rep["track_c"]["runs"][0]
  assert run["ssl"]["rows_with_labels_ignored"] == 0
  assert run["ledger"]["one_shot_clean"] is True
  assert run["ledger"]["n_evaluate"] == 36
  assert run["ledger"]["n_uncertainty"] == 27

  # Methods, fractions, seeds, virgin per-family, and LeCun latent uncertainty tables all rendered
  for meth in ("JEPA_SSL_probe", "JEPA_SSL_finetune", "JEPA_scratch", "B2_AB2_scratch"):
    assert meth in md
  assert "10%" in md and "25%" in md and "100%" in md
  assert "42,43,44" in md
  assert "0.0610 ± 0.0044" in md
  assert "One-Shot Virgin OOD Per-Family Breakdown" in md
  assert "Latent-Uncertainty Diagnostic" in md
  assert "0.512 ± 0.031" in md and "0.742 ± 0.018" in md
  # Within-horizon enrichment from uncertainty_*.json present
  assert "Dev-OOD Within-H ρ" in md


def test_track_c_stage1_only_top_level_ssl_dir(tmp_path):
  """Stage 1 ssl/ssl_pretrain_summary.json alone (before Stage 2 lands) renders cleanly without creating a bogus 'ssl' run tag."""
  root = tmp_path / "tc_s1"
  _write_json(root / "runs/track_c/ssl/ssl_pretrain_summary.json", {
      "mode": "pretrain", "checkpoint_sha256": "112233445566", "best_epoch": 15, "best_sslval_loss": 0.55,
      "final_sslval": {"loss": 0.55, "effective_rank": 41.2, "l_pred": 0.2, "l_sig": 0.8, "l_inv": 0.4, "invdyn_op_acc": 0.99},
      "rows": 10000, "rows_with_labels_ignored": 0, "kernels": 200,
  })
  rep = MOD.build_report(root)
  md = MOD.render_benchmark_card(rep)
  _assert_clean_markdown(md)
  assert len(rep["track_c"]["runs"]) == 1
  assert rep["track_c"]["runs"][0]["run_tag"] == "default"
  assert "41.20" in md and "[Pending]" in md


def test_synthetic_tier2_full_ood_time_weighted_and_families(tmp_path):
  root = tmp_path / "t2_root"
  _populate_synthetic_tier2_full_ood(root)
  rep = MOD.build_report(root)
  md = MOD.render_benchmark_card(rep)
  _assert_clean_markdown(md)

  assert len(rep["tier2"]["full_ood"]) == 1
  fo = rep["tier2"]["full_ood"][0]
  assert fo["n_perf"] == 881 and fo["patch_accepted"] is True
  # Independently recompute time-weighted speedup = sum(base_us) / sum(patch_us) from JSON
  raw = json.loads((root / "runs/tier2/verify_full_ood_combined-p1-p2-p4.json").read_text())
  pk = raw["gates"]["ood_perf"]["per_kernel"]
  exp_tw = sum(r["base_us"] for r in pk) / sum(r["patch_us"] for r in pk)
  exp_llama_tw = sum(r["base_us"] for r in pk if r["model_family"] == "llama") / sum(r["patch_us"] for r in pk if r["model_family"] == "llama")
  assert fo["time_weighted_speedup"] == pytest.approx(exp_tw, rel=1e-9)
  assert fo["per_family"]["llama"]["time_weighted_speedup"] == pytest.approx(exp_llama_tw, rel=1e-9)
  assert fo["replay_compile_delta_pct"] == pytest.approx(3.0, abs=1e-6)
  assert "Full 881-Kernel OOD Verification" in md
  assert f"{fo['time_weighted_speedup']:.4f}×" in md
  assert f"{fo['geomean_speedup']:.4f}×" in md
  assert "+3.0%" in md


def test_track_c_ledger_flags_forced_or_duplicate(tmp_path):
  root = tmp_path / "tc_led"
  _populate_synthetic_track_c(root)
  led_p = root / "runs/track_c/h100_v1/virgin_eval_ledger.json"
  led = json.loads(led_p.read_text())
  led["entries"].append({**led["entries"][0], "forced": True})
  led_p.write_text(json.dumps(led, indent=1))
  rep = MOD.build_report(root)
  aud = rep["track_c"]["runs"][0]["ledger"]
  assert aud["n_forced_reeval"] == 1 and aud["n_duplicates"] == 1 and aud["one_shot_clean"] is False
  md = MOD.render_benchmark_card(rep)
  _assert_clean_markdown(md)
  assert "one-shot clean: ❌" in md


@requires_phase2_runs
def test_full_combined_all_four_sections_complete(tmp_path):
  """Simulate all 4 tracks landed (real Phase 2 + real Tier 2 screen60/e2e/tc_fp64 + synthetic Phase 3/Track C/full_ood)."""
  import shutil
  root = tmp_path / "full_all"
  for rel in (
      "configs/target_pin.toml",
      "data/splits.json",
      "runs/phase1/gate1_manifest.json",
      "runs/phase1/harvest_chunk_01.json",
      "runs/phase2/gate2_manifest.json",
      "runs/phase2/gate2_manifest_vs_b2_r0.json",
      "runs/phase2/audit/final_gate2_stats.json",
      "runs/phase2/audit/phase2_n58_sensitivity.json",
      "runs/tier2/tc_fp64_phase2.json",
      "runs/tier2/tc_fp64_p1.json",
      "runs/tier2/verify_screen60_combined-p1-p2-p4.json",
      "runs/tier2/verify_screen60_p1-tc-multi-reduce.json",
      "runs/tier2/e2e_combined-p1-p2-p4.json",
      "runs/tier2/tinygrad_tc_pad_bug_report.md",
      "runs/tier2/tc_pad_bug/sim.json",
  ):
    src = JEPA_LAB / rel
    dst = root / rel
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
  _populate_synthetic_phase3(root)
  _populate_synthetic_track_c(root)
  _populate_synthetic_tier2_full_ood(root)

  out_md = tmp_path / "ALL_COMPLETE_CARD.md"
  r = subprocess.run([PY, str(SCRIPT), "--allow-partial", "--root", str(root), "--out", str(out_md)], capture_output=True, text=True, env=ENV, timeout=60)
  assert r.returncode == 0, r.stderr
  summary = json.loads(r.stdout)
  assert summary["statuses"] == {"phase2": "Complete", "phase3": "Complete", "track_c": "Complete", "tier2": "Complete", "v2": "Pending"}
  md = out_md.read_text(encoding="utf-8")
  _assert_clean_markdown(md)
  assert "Full 881-Kernel OOD Verification" in md
  assert "Paired 2-Shot Calibration Delta" in md
  assert "Latent-Uncertainty Diagnostic" in md
  assert "**8/8** TC schedules closer to `fp64`" in md
  assert "**6/6** TC schedules closer to `fp64`" in md


def test_adversarial_nan_null_zero_values_never_leak(tmp_path):
  """Adversarial JSONs containing nulls, zeros, NaNs, and empty lists must never crash or leak nan/inf/None."""
  root = tmp_path / "adv_root"
  _write_json(root / "runs/phase3/a100/search_bench_broken_cal.json", {
      "method": "broken", "role": "C", "mode": "encoder_score", "calibrated": True,
      "kernels": [
          {"kernel_hash": "abc", "model_family": "llama", "heuristic_us": 0.0, "method_best_us": None, "beam4_best_us": -5.0,
           "beam4_valid": False, "method_wall_s": None, "beam4_wall_s": 0.0, "valid": False, "num_err_max": None},
      ],
  })
  _write_json(root / "runs/tier2/verify_screen60_broken.json", {
      "stage": "screen60", "branch": "rsi/broken", "n_stage_kernels": 60, "patch_accepted": False,
      "fail_reasons": ["diff: empty_diff"],
      "gates": {
          "diff": {"passed": False, "lines_added": 0, "lines_deleted": 0},
          "unit_tests": {"passed": False},
          "numerical_5seed": {"passed": False},
          "ood_perf": {"passed": False, "geomean_speedup": float("nan"), "ci95": [float("nan"), float("inf")], "per_kernel": []},
      },
  })
  _write_json(root / "runs/tier2/e2e_broken.json", {
      "mode": "e2e_bench", "rows": [{
          "workload": "llama_block_fwd", "family": "llama", "ood": True, "dtype": "bf16",
          "step_ms_base": None, "step_ms_patch": None, "step_iqr_base": None, "step_iqr_patch": None,
          "compile_s_base": 0.0, "compile_s_patch": None, "speedup_x": None, "compile_overhead_pct": None,
          "max_output_err": None, "allclose": False, "dtype_match": False, "jit_bitexact": False, "drift_rejected": True, "errors": ["err"], "valid": False,
      }],
  })
  rep = MOD.build_report(root)
  md = MOD.render_benchmark_card(rep)
  _assert_clean_markdown(md)


def test_short_circuited_full_ood_renders_cleanly(tmp_path):
  """A full_ood run that short-circuits on Gate C (ood_perf not run) renders cleanly without empty 0-kernel family rows."""
  root = tmp_path / "sc_full"
  _write_json(root / "runs/tier2/verify_full_ood_p1-tc-multi-reduce.json", {
      "stage": "full_ood", "branch": "rsi/p1-tc-multi-reduce", "n_stage_kernels": 881, "patch_accepted": False,
      "fail_reasons": ["numerical_5seed: 1 kernel(s) failed", "ood_perf: prior gate failed (short-circuit)"],
      "commands": [{"tag": "replay_base", "wall_s": 40.0}, {"tag": "replay_patch", "wall_s": 41.0}],
      "gates": {
          "diff": {"passed": True, "lines_added": 7, "lines_deleted": 4},
          "unit_tests": {"passed": True, "process_replay": {"n_kernels": 2201, "n_changed_schedules": 80}},
          "numerical_5seed": {"passed": False, "failures": [{"kernel_hash": "abc"}]},
          "ood_perf": {"passed": False, "status": "not_run", "fail_reasons": ["prior gate failed (short-circuit)"]},
      },
  })
  rep = MOD.build_report(root)
  md = MOD.render_benchmark_card(rep)
  _assert_clean_markdown(md)
  assert "Gate D not reached / short-circuited" in md
  assert "short-circuited by an earlier gate failure" in md
  assert "Full OOD Per-Family Breakdown" not in md


def test_zero_hand_typed_numbers_mutation_sensitivity(tmp_path):
  """Mutating synthetic input JSONs changes the rendered Markdown to exact new numbers (no hardcoded values)."""
  r1, r2 = tmp_path / "m1", tmp_path / "m2"
  _populate_synthetic_track_c(r1, virgin_base_regret=0.0512)
  _populate_synthetic_tier2_full_ood(r1, llama_patch_scale=0.80)
  _populate_synthetic_track_c(r2, virgin_base_regret=0.0777)
  _populate_synthetic_tier2_full_ood(r2, llama_patch_scale=0.60)

  md1 = MOD.render_benchmark_card(MOD.build_report(r1))
  md2 = MOD.render_benchmark_card(MOD.build_report(r2))
  _assert_clean_markdown(md1)
  _assert_clean_markdown(md2)

  assert "0.0512 ± 0.0044" in md1 and "0.0512 ± 0.0044" not in md2
  assert "0.0777 ± 0.0044" in md2 and "0.0777 ± 0.0044" not in md1
  assert md1 != md2
