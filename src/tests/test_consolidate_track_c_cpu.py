"""CPU-only unit tests for src/scripts/consolidate_track_c.py."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

JEPA_LAB = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = JEPA_LAB / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import consolidate_track_c as C  # noqa: E402


METHODS = ("JEPA_SSL_probe", "JEPA_SSL_finetune", "JEPA_scratch", "B2_AB2_scratch")
FRACS = (0.1, 0.25, 1.0)
SEEDS = (42, 43, 44)


def _sha_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _write_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1), encoding="utf-8")


def _make_virgin_lock(path: Path) -> dict:
    hashes = [f"vkernel_{i:03d}" for i in range(12)]
    digest = hashlib.sha256("\n".join(sorted(hashes)).encode("utf-8")).hexdigest()
    doc = {
        "locked": True,
        "families": ["vit", "mamba_ssm"],
        "count": len(hashes),
        "kernel_hash_sha256": digest,
        "kernel_hashes": hashes,
    }
    _write_json(path, doc)
    return doc


def _make_eval_preds(split_names: tuple[str, ...], families: tuple[str, ...], base_regret: float, base_rho: float, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    splits = {}
    for sp in split_names:
        rollout = []
        for i in range(12):
            kh = f"{sp}_k{i:03d}"
            fam = families[i % len(families)]
            reg = max(0.0, base_regret + float(rng.normal(0.0, 0.02)))
            true_best = 1.2 + 0.05 * (i % 4)
            sel = max(0.0, true_best - reg)
            rho = float(np.clip(base_rho + float(rng.normal(0.0, 0.03)), -0.99, 0.99))
            for h in (1, 2, 3, 4):
                # hmax is h=4
                h_reg = reg if h == 4 else reg + 0.05 * (4 - h)
                rollout.append(
                    {
                        "kernel_hash": kh,
                        "model_family": fam,
                        "horizon": h,
                        "true_best_log_speedup": true_best,
                        "pred_selected_log_speedup": max(0.0, true_best - h_reg),
                        "regret": h_reg,
                        "spearman": rho,
                    }
                )
        splits[sp] = {"rows": [], "rollout": rollout}
    return {"model": "synth", "config": {}, "diagnostics": {}, "splits": splits}


def _build_three_shard_fixture(
    tmp_path: Path,
    *,
    include_eval_preds: bool = True,
    flat_layout_shard3: bool = False,
) -> tuple[list[Path], Path, str]:
    """Create a realistic 3-shard Track C fixture (36 runs, 36 virgin, 27 uncertainty)."""
    bb_bytes = b"fake-ssl-backbone-weights-epoch-21"
    bb_sha = _sha_bytes(bb_bytes)

    lock_path = tmp_path / "virgin_ood_lock.json"
    _make_virgin_lock(lock_path)

    shard_map = {
        0.1: tmp_path / "l4_v1",
        0.25: tmp_path / "local_f025",
        1.0: tmp_path / "a100_f100",
    }

    # Write SSL Stage 1 in shard 1 (l4_v1) and mirrored backbone in shard 2 (local_f025)
    ssl_summary = {
        "mode": "pretrain",
        "checkpoint": str(shard_map[0.1] / "ssl" / "ssl_backbone.pt"),
        "checkpoint_sha256": bb_sha,
        "best_epoch": 21,
        "best_sslval_loss": 0.705113,
        "final_sslval": {
            "loss": 0.7204,
            "effective_rank": 140.5,
            "l_pred": 0.0742,
            "l_sig": 2.9113,
            "l_inv": 0.9718,
            "invdyn_op_acc": 0.9771,
        },
        "rows": 368600,
        "rows_with_labels_ignored": 0,
        "kernels": 2372,
        "families": ["convnext", "dit", "gpt2", "gqa_mla", "qwen", "resnet", "unet", "depthwise_mobilenet"],
    }
    for f_idx, sd in enumerate((shard_map[0.1], shard_map[0.25])):
        (sd / "ssl").mkdir(parents=True, exist_ok=True)
        (sd / "ssl" / "ssl_backbone.pt").write_bytes(bb_bytes)
        fname = "ssl_pretrain_summary.json" if f_idx == 0 else "ssl_summary.json"
        _write_json(sd / "ssl" / fname, ssl_summary)

    # Distinct realistic base regret/spearman per method so JEPA_SSL_finetune beats B2_AB2_scratch cleanly
    method_base = {
        "JEPA_SSL_finetune": (0.14, 0.84, "finetune", "jepa"),
        "JEPA_SSL_probe": (0.20, 0.78, "probe", "jepa"),
        "JEPA_scratch": (0.22, 0.76, "scratch", "jepa"),
        "B2_AB2_scratch": (0.32, 0.66, "scratch", "supervised"),
    }

    for frac, sd in shard_map.items():
        ledger_entries = []
        frac_bonus = {0.1: 0.06, 0.25: 0.03, 1.0: 0.0}[frac]
        train_k = {0.1: 114, 0.25: 282, 1.0: 1122}[frac]

        for seed in SEEDS:
            seed_delta = {42: -0.01, 43: 0.0, 44: 0.02}[seed]
            for method in METHODS:
                base_reg, base_rho, mode, kind = method_base[method]
                tag = f"{method}_f{frac:g}_s{seed}"
                ck_sha = _sha_bytes(f"ckpt:{tag}".encode())
                ck_path = f"/remote/tmp/sweep/{tag}/best_{tag}.pt" if frac != 0.25 else str(sd / "sweep" / tag / f"best_{tag}.pt")

                ood_reg = round(base_reg + frac_bonus + seed_delta, 6)
                ood_rho = round(base_rho - frac_bonus * 0.5 - seed_delta * 0.5, 6)
                val_reg = round(ood_reg * 0.8, 6)
                val_rho = round(min(0.95, ood_rho + 0.05), 6)
                vir_reg = round(ood_reg + 0.02, 6)
                vir_rho = round(ood_rho - 0.03, 6)

                if include_eval_preds:
                    ep_s2 = _make_eval_preds(
                        ("val", "test_ood"), ("llama", "whisper", "moe_synth"),
                        base_regret=ood_reg, base_rho=ood_rho, seed=seed * 100 + int(frac * 100) + len(method),
                    )
                    # Override rollout regrets so kernel-mean matches summary closely
                    _write_json(sd / "sweep" / tag / f"eval_preds_{tag}.json", ep_s2)

                init = (
                    {
                        "loaded": str(shard_map[0.25] / "ssl" / "ssl_backbone.pt") if frac == 0.25 else "/tmp/tiny-rsi/ssl/ssl_backbone.pt",
                        "missing": [],
                        "unexpected": [],
                        "backbone_epoch": 21,
                    }
                    if mode in ("probe", "finetune")
                    else {"loaded": None}
                )
                summ = {
                    "method": method,
                    "mode": mode,
                    "kind": kind,
                    "label_frac": frac,
                    "seed": seed,
                    "tag": tag,
                    "train_kernels": train_k,
                    "trainable_params": 66562 if mode == "probe" else 5624135,
                    "init": init,
                    "checkpoint": ck_path,
                    "eval_preds": f"/remote/nonexistent/eval_preds_{tag}.json",
                    "diagnostics": {
                        "effective_rank": 120.0 + seed * 0.1,
                        "invdyn_op_acc": 0.96 if kind == "jepa" else None,
                        "valid_auroc": 0.93,
                        "best_epoch": 18,
                    },
                    "val": {
                        "valid_auroc": 0.94,
                        "spearman": val_rho,
                        "rollout_regret": val_reg,
                        "mae": 0.25,
                        "per_family": {
                            fam: {"valid_auroc": 0.94, "spearman": val_rho, "rollout_regret": val_reg, "mae": 0.25}
                            for fam in ("gpt2", "qwen", "resnet")
                        },
                    },
                    "test_ood": {
                        "valid_auroc": 0.91,
                        "spearman": ood_rho,
                        "rollout_regret": ood_reg,
                        "mae": 0.35,
                        "per_family": {
                            fam: {
                                "valid_auroc": 0.90,
                                "spearman": round(ood_rho + idx * 0.01, 6),
                                "rollout_regret": round(ood_reg + idx * 0.01, 6),
                                "mae": 0.35,
                            }
                            for idx, fam in enumerate(("llama", "whisper", "moe_synth"))
                        },
                    },
                }
                _write_json(sd / "sweep" / tag / "summary.json", summ)

                # Stage 3 virgin eval + optional eval_preds_virgin
                v_dir = (sd / "virgin") if (flat_layout_shard3 and frac == 1.0) else (sd / "final_eval" / tag)
                u_dir = (sd / "uncertainty") if (flat_layout_shard3 and frac == 1.0) else (sd / "final_eval" / tag)

                v_doc = {
                    "mode": "evaluate",
                    "checkpoint": ck_path,
                    "checkpoint_sha256": ck_sha,
                    "model": tag,
                    "virgin_ood": {
                        "valid_auroc": 0.89,
                        "spearman": vir_rho,
                        "rollout_regret": vir_reg,
                        "mae": 0.40,
                        "n_rows": 4800,
                        "per_family": {
                            "vit": {"valid_auroc": 0.90, "spearman": vir_rho + 0.02, "rollout_regret": vir_reg - 0.01, "mae": 0.38},
                            "mamba_ssm": {"valid_auroc": 0.88, "spearman": vir_rho - 0.02, "rollout_regret": vir_reg + 0.01, "mae": 0.42},
                        },
                    },
                }
                _write_json(v_dir / f"virgin_eval_{tag}.json", v_doc)
                if include_eval_preds:
                    ep_v = _make_eval_preds(
                        ("virgin_ood",), ("vit", "mamba_ssm"),
                        base_regret=vir_reg, base_rho=vir_rho, seed=seed * 1000 + int(frac * 100) + len(method),
                    )
                    _write_json(v_dir / f"eval_preds_virgin_{tag}.json", ep_v)

                ledger_entries.append(
                    {
                        "checkpoint": ck_path,
                        "checkpoint_sha256": ck_sha,
                        "what": "evaluate",
                        "time": f"2026-12-12T20:00:{seed:02d}Z",
                        "forced": False,
                    }
                )

                if kind == "jepa":
                    u_doc = {
                        "mode": "uncertainty",
                        "checkpoint": ck_path,
                        "model": tag,
                        "splits": {
                            "val": {
                                "n": 1500,
                                "spearman_div_err": 0.35 + seed_delta,
                                "spearman_reldiv_err": 0.33 + seed_delta,
                                "spearman_within_horizon_mean": 0.28 + seed_delta,
                                "auroc_div_err_gt_median": 0.67 + seed_delta,
                                "auroc_div_err_top_quartile": 0.71 + seed_delta,
                                "div_median": 1.20,
                                "err_median": 0.18,
                            },
                            "test_ood": {
                                "n": 4000,
                                "spearman_div_err": 0.42 + seed_delta,
                                "spearman_reldiv_err": 0.40 + seed_delta,
                                "spearman_within_horizon_mean": 0.36 + seed_delta,
                                "auroc_div_err_gt_median": 0.72 + seed_delta,
                                "auroc_div_err_top_quartile": 0.76 + seed_delta,
                                "div_median": 1.80,
                                "err_median": 0.26,
                            },
                            "virgin_ood": {
                                "n": 2400,
                                "spearman_div_err": 0.39 + seed_delta,
                                "spearman_reldiv_err": 0.37 + seed_delta,
                                "spearman_within_horizon_mean": 0.32 + seed_delta,
                                "auroc_div_err_gt_median": 0.70 + seed_delta,
                                "auroc_div_err_top_quartile": 0.74 + seed_delta,
                                "div_median": 2.16,
                                "err_median": 0.30,
                            },
                        },
                    }
                    _write_json(u_dir / f"uncertainty_{tag}.json", u_doc)
                    ledger_entries.append(
                        {
                            "checkpoint": ck_path,
                            "checkpoint_sha256": ck_sha,
                            "what": "uncertainty",
                            "time": f"2026-12-12T20:01:{seed:02d}Z",
                            "forced": False,
                        }
                    )

        _write_json(sd / "virgin_eval_ledger.json", {"entries": ledger_entries})

    return [shard_map[0.1], shard_map[0.25], shard_map[1.0]], lock_path, bb_sha


def test_full_three_shard_consolidation_and_math(tmp_path: Path) -> None:
    shards, lock_path, bb_sha = _build_three_shard_fixture(tmp_path, include_eval_preds=True, flat_layout_shard3=True)
    out = tmp_path / "consolidated"

    rc = C.main(
        [
            "--shards", *(str(s) for s in shards),
            "--out", str(out),
            "--virgin-lock", str(lock_path),
            "--n-boot", "500",
        ]
    )
    assert rc == 0
    summ_path = out / "track_c_summary.json"
    led_path = out / "virgin_eval_ledger.json"
    assert summ_path.exists() and led_path.exists()

    summary = json.loads(summ_path.read_text())
    ledger = json.loads(led_path.read_text())

    # Completeness
    comp = summary["completeness"]
    assert comp["complete"] is True
    assert comp["found_stage2"] == 36 and comp["expected_stage2"] == 36
    assert comp["found_virgin"] == 36 and comp["expected_virgin"] == 36
    assert comp["found_uncertainty"] == 27 and comp["expected_uncertainty"] == 27
    assert comp["eval_preds_stage2_found"] == 36
    assert comp["eval_preds_virgin_found"] == 36

    # Stage 1 SSL provenance
    ssl = summary["ssl_stage1"]
    assert ssl["best_epoch"] == 21
    assert ssl["ssl_backbone_sha256"] == bb_sha
    assert ssl["effective_rank"] == pytest.approx(140.5)
    assert ssl["invdyn_op_acc"] == pytest.approx(0.9771)
    assert summary["backbone_provenance"]["verified"] is True
    assert summary["backbone_provenance"]["n_ssl_runs_checked"] == 18
    assert summary["backbone_provenance"]["n_scratch_runs_checked"] == 18

    # Exact median + IQR + mean + std math on JEPA_SSL_finetune @ f=0.1
    # Seed values: s42 = 0.14 + 0.06 - 0.01 = 0.19, s43 = 0.20, s44 = 0.22
    cell = summary["sample_efficiency_table"]["0.1"]["JEPA_SSL_finetune"]
    assert cell["n_seeds"] == 3
    reg_stat = cell["test_ood"]["rollout_regret"]
    expected = np.array([0.19, 0.20, 0.22])
    assert reg_stat["median"] == pytest.approx(float(np.quantile(expected, 0.50)))
    assert reg_stat["q25"] == pytest.approx(float(np.quantile(expected, 0.25)))
    assert reg_stat["q75"] == pytest.approx(float(np.quantile(expected, 0.75)))
    assert reg_stat["iqr"] == pytest.approx(float(np.quantile(expected, 0.75) - np.quantile(expected, 0.25)))
    assert reg_stat["mean"] == pytest.approx(float(np.mean(expected)))
    assert reg_stat["std"] == pytest.approx(float(np.std(expected, ddof=1)))
    assert set(cell["test_ood"]["per_family"].keys()) == {"llama", "whisper", "moe_synth"}
    assert set(cell["virgin_ood"]["per_family"].keys()) == {"vit", "mamba_ssm"}
    assert cell["virgin_ood"]["top1_speedup_vs_heur"]["median"] > 1.0

    # Paired comparisons vs B2_AB2_scratch
    pc = summary["paired_comparisons"]["0.1"]["JEPA_SSL_finetune__vs__B2_AB2_scratch"]["test_ood"]
    assert pc["n_paired_seeds"] == 3
    # JEPA_SSL_finetune (0.14) - B2_AB2_scratch (0.32) = -0.18
    assert pc["seed_level"]["delta_regret_A_minus_B"]["median"] == pytest.approx(-0.18)
    assert pc["seed_level"]["pct_regret_reduction"]["median"] > 40.0
    assert pc["per_kernel"] is not None
    assert pc["per_kernel"]["n_kernels"] == 12
    assert pc["per_kernel"]["delta_regret"] < -0.10
    assert pc["per_kernel"]["ci95_delta_regret"][1] < 0.0
    assert pc["per_kernel"]["wilcoxon_regret"]["p"] < 0.01
    assert pc["per_kernel"]["kernel_spearman"]["mean_delta_kernel_spearman"] > 0.05

    # Virgin OOD paired comparison also present
    pc_v = summary["paired_comparisons"]["0.1"]["JEPA_SSL_finetune__vs__B2_AB2_scratch"]["virgin_ood"]
    assert pc_v["per_kernel"]["n_kernels"] == 12
    assert pc_v["per_kernel"]["delta_regret"] < -0.10

    # Uncertainty table for 27 JEPA runs (no B2_AB2_scratch)
    for fk in ("0.1", "0.25", "1"):
        assert set(summary["uncertainty_table"][fk].keys()) == {"JEPA_SSL_probe", "JEPA_SSL_finetune", "JEPA_scratch"}
    u01 = summary["uncertainty_table"]["0.1"]["JEPA_SSL_finetune"]
    assert u01["splits"]["test_ood"]["spearman_div_err"]["median"] == pytest.approx(0.42)
    assert u01["splits"]["virgin_ood"]["auroc_div_err_gt_median"]["median"] == pytest.approx(0.70)
    assert u01["div_shift_dev_ood_over_val"]["median"] == pytest.approx(1.80 / 1.20)
    assert u01["div_shift_virgin_over_val"]["median"] == pytest.approx(2.16 / 1.20)

    # Merged virgin ledger & dataset consistency
    assert ledger["one_shot_compliant"] is True
    assert len(ledger["entries"]) == 63  # 36 evaluate + 27 uncertainty
    assert summary["virgin_ledger_audit"]["n_evaluate_entries"] == 36
    assert summary["virgin_ledger_audit"]["n_uncertainty_entries"] == 27
    assert summary["virgin_ledger_audit"]["virgin_lock"]["digest_verified"] is True
    dc = summary["dataset_consistency"]
    assert dc["consistent"] is True
    assert dc["virgin_n_rows"] == 4800
    assert dc["virgin_families_complete"] is True
    assert dc["uncertainty_split_n"] == {"val": 1500, "test_ood": 4000, "virgin_ood": 2400}
    assert dc["warnings"] == []


def test_deduplication_identical_and_conflict_rejection(tmp_path: Path) -> None:
    shards, lock_path, _ = _build_three_shard_fixture(tmp_path, include_eval_preds=False)

    # Copy one identical Stage 2 summary from shard 0 into shard 1 -> should deduplicate cleanly
    src = shards[0] / "sweep" / "JEPA_SSL_finetune_f0.1_s42" / "summary.json"
    dup = shards[1] / "sweep" / "JEPA_SSL_finetune_f0.1_s42" / "summary.json"
    dup.parent.mkdir(parents=True, exist_ok=True)
    dup.write_text(src.read_text(), encoding="utf-8")

    out1 = tmp_path / "out_ident"
    summ, _ = C.consolidate_track_c(shards, out1, virgin_lock=lock_path, n_boot=100)
    assert len(summ["provenance"]["duplicates_identical"]) == 1
    assert len(summ["provenance"]["conflicts_resolved"]) == 0

    # Now mutate the duplicate so it conflicts!
    bad = json.loads(dup.read_text())
    bad["test_ood"]["rollout_regret"] = 0.9999
    _write_json(dup, bad)

    # Without prefer_shard_order -> must fail!
    out2 = tmp_path / "out_conflict_fail"
    with pytest.raises(C.ConsolidationError, match="Conflicting stage2_summary"):
        C.consolidate_track_c(shards, out2, virgin_lock=lock_path, n_boot=100)

    # With prefer_shard_order -> keeps shard[0] (not 0.9999) and logs conflict
    out3 = tmp_path / "out_conflict_ok"
    summ3, _ = C.consolidate_track_c(shards, out3, virgin_lock=lock_path, prefer_shard_order=True, n_boot=100)
    assert len(summ3["provenance"]["conflicts_resolved"]) == 1
    assert summ3["sample_efficiency_table"]["0.1"]["JEPA_SSL_finetune"]["test_ood"]["rollout_regret"]["min"] < 0.5


def test_backbone_provenance_rejection(tmp_path: Path) -> None:
    shards, lock_path, _ = _build_three_shard_fixture(tmp_path, include_eval_preds=False)

    # Case 1: Tamper ssl_backbone.pt in shard 1 so SHA-256 differs from shard 0
    (shards[1] / "ssl" / "ssl_backbone.pt").write_bytes(b"different-backbone-weights")
    with pytest.raises(C.ConsolidationError, match="SSL backbone SHA-256 mismatch"):
        C.consolidate_track_c(shards, tmp_path / "out_sha", virgin_lock=lock_path, n_boot=100)

    # Restore valid backbone, then tamper init.backbone_epoch on an SSL run
    (shards[1] / "ssl" / "ssl_backbone.pt").write_bytes(b"fake-ssl-backbone-weights-epoch-21")
    sp = shards[2] / "sweep" / "JEPA_SSL_probe_f1_s42" / "summary.json"
    d = json.loads(sp.read_text())
    d["init"]["backbone_epoch"] = 9
    _write_json(sp, d)
    with pytest.raises(C.ConsolidationError, match="backbone_epoch=9"):
        C.consolidate_track_c(shards, tmp_path / "out_ep", virgin_lock=lock_path, n_boot=100)


def test_virgin_ledger_one_shot_violations(tmp_path: Path) -> None:
    shards, lock_path, _ = _build_three_shard_fixture(tmp_path, include_eval_preds=False)

    # Case 1: forced == True in ledger -> rejected
    lp = shards[0] / "virgin_eval_ledger.json"
    orig_ledger = lp.read_text()
    led = json.loads(orig_ledger)
    led["entries"][0]["forced"] = True
    _write_json(lp, led)
    with pytest.raises(C.ConsolidationError, match="forced re-evaluation"):
        C.consolidate_track_c(shards, tmp_path / "out_forced", virgin_lock=lock_path, n_boot=100)

    # Case 2: duplicate evaluation with different timestamp -> rejected
    led = json.loads(orig_ledger)
    dup_e = dict(led["entries"][0])
    dup_e["time"] = "2026-12-12T23:59:59Z"
    led["entries"].append(dup_e)
    _write_json(lp, led)
    with pytest.raises(C.ConsolidationError, match="duplicate"):
        C.consolidate_track_c(shards, tmp_path / "out_dup_led", virgin_lock=lock_path, n_boot=100)

    # Case 3: tampered virgin_ood_lock.json digest -> rejected
    lp.write_text(orig_ledger, encoding="utf-8")
    bad_lock = json.loads(lock_path.read_text())
    bad_lock["kernel_hash_sha256"] = "0" * 64
    bad_lock_path = tmp_path / "bad_lock.json"
    _write_json(bad_lock_path, bad_lock)
    with pytest.raises(C.ConsolidationError, match="Virgin OOD lock verification failed"):
        C.consolidate_track_c(shards, tmp_path / "out_lock", virgin_lock=bad_lock_path, n_boot=100)

    # Case 4: duplicate (method, frac, seed) evaluated with a different checkpoint across shards -> rejected
    led = json.loads(orig_ledger)
    dup_tag_e = dict(led["entries"][0])
    dup_tag_e["checkpoint_sha256"] = "f" * 64
    dup_tag_e["time"] = "2026-12-12T23:59:58Z"
    led["entries"].append(dup_tag_e)
    _write_json(lp, led)
    with pytest.raises(C.ConsolidationError, match="duplicate"):
        C.consolidate_track_c(shards, tmp_path / "out_dup_tag", virgin_lock=lock_path, n_boot=100)

    # Case 5: unledgered virgin_eval output -> rejected
    led = json.loads(orig_ledger)
    led["entries"] = [e for e in led["entries"] if e["what"] != "evaluate"]
    _write_json(lp, led)
    with pytest.raises(C.ConsolidationError, match="unledgered virgin_eval"):
        C.consolidate_track_c(shards, tmp_path / "out_unled", virgin_lock=lock_path, n_boot=100)


def test_completeness_strict_vs_allow_partial(tmp_path: Path) -> None:
    shards, lock_path, _ = _build_three_shard_fixture(tmp_path, include_eval_preds=False)

    # Delete shard 2's f=1.0 seed 44 JEPA_SSL_finetune run + virgin + uncertainty
    tag = "JEPA_SSL_finetune_f1_s44"
    (shards[2] / "sweep" / tag / "summary.json").unlink()
    (shards[2] / "final_eval" / tag / f"virgin_eval_{tag}.json").unlink()
    (shards[2] / "final_eval" / tag / f"uncertainty_{tag}.json").unlink()

    out_strict = tmp_path / "out_strict"
    rc_strict = C.main(["--shards", *(str(s) for s in shards), "--out", str(out_strict), "--virgin-lock", str(lock_path)])
    assert rc_strict != 0
    assert not (out_strict / "track_c_summary.json").exists()

    out_partial = tmp_path / "out_partial"
    rc_part = C.main(
        [
            "--shards", *(str(s) for s in shards),
            "--out", str(out_partial),
            "--virgin-lock", str(lock_path),
            "--allow-partial",
            "--n-boot", "100",
        ]
    )
    assert rc_part == 0
    s = json.loads((out_partial / "track_c_summary.json").read_text())
    assert s["completeness"]["complete"] is False
    assert s["completeness"]["found_stage2"] == 35
    assert tag in s["completeness"]["missing_stage2"]
    assert tag in s["completeness"]["missing_virgin"]
    assert tag in s["completeness"]["missing_uncertainty"]


def test_real_local_f025_partial_smoke(tmp_path: Path) -> None:
    local_shard = JEPA_LAB / "runs" / "track_c" / "local_f025"
    lock_path = JEPA_LAB / "data" / "track_c_virgin_corpus" / "virgin_ood_lock.json"
    if not local_shard.exists() or not lock_path.exists():
        pytest.skip("local_f025 partial shard or virgin lock not present")
    out = tmp_path / "real_partial"
    rc = C.main(
        [
            "--shards", str(local_shard),
            "--out", str(out),
            "--virgin-lock", str(lock_path),
            "--allow-partial",
            "--n-boot", "100",
        ]
    )
    assert rc == 0
    s = json.loads((out / "track_c_summary.json").read_text())
    assert s["ssl_stage1"]["best_epoch"] == 21
    assert s["ssl_stage1"]["ssl_backbone_sha256"] == "371c3dba63c670f78d5fcc316b81e5bc5af0b859cc0acd9bcf1db2020050f227"
    assert s["backbone_provenance"]["verified"] is True
    assert s["virgin_ledger_audit"]["one_shot_compliant"] is True
    assert s["completeness"]["found_stage2"] >= 1


def test_virgin_n_rows_mamba_null_and_uncertainty_n_consistency(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Regression test for stale 408-row vit-only virgin shard vs full 9636-row shards."""
    shards, lock_path, _ = _build_three_shard_fixture(tmp_path, include_eval_preds=False)

    # Simulate exact stale g4_f100 bug on shard[2]: virgin_ood n_rows=408, mamba_ssm=None, uncertainty virgin_ood.n=393
    s2 = shards[2]
    for vp in sorted(s2.glob("final_eval/*/virgin_eval_*.json")):
        d = json.loads(vp.read_text())
        d["virgin_ood"]["n_rows"] = 408
        d["virgin_ood"]["per_family"]["mamba_ssm"] = {
            "valid_auroc": None, "spearman": None, "rollout_regret": None, "mae": None,
        }
        _write_json(vp, d)
    for up in sorted(s2.glob("final_eval/*/uncertainty_*.json")):
        d = json.loads(up.read_text())
        d["splits"]["virgin_ood"]["n"] = 393
        _write_json(up, d)

    # Strict mode MUST abort with clear errors for all 3 discrepancies
    with pytest.raises(C.ConsolidationError) as exc_info:
        C.consolidate_track_c(shards, tmp_path / "out_stale_strict", virgin_lock=lock_path, n_boot=100)
    err_msg = str(exc_info.value)
    assert "n_rows mismatch across shards" in err_msg and "408" in err_msg and "4800" in err_msg
    assert "mamba_ssm" in err_msg
    assert "splits.virgin_ood.n mismatch across shards" in err_msg and "393" in err_msg and "2400" in err_msg

    # --allow-partial succeeds, emits loud warnings to stderr, and records consistent=False
    capsys.readouterr()
    out_partial = tmp_path / "out_stale_partial"
    rc = C.main(
        [
            "--shards", *(str(s) for s in shards),
            "--out", str(out_partial),
            "--virgin-lock", str(lock_path),
            "--allow-partial",
            "--n-boot", "100",
        ]
    )
    assert rc == 0
    captured = capsys.readouterr()
    assert "WARNING [dataset_consistency]" in captured.err
    assert "n_rows=408" in captured.err and "n_rows=4800" in captured.err
    assert "splits.virgin_ood.n mismatch" in captured.err
    s = json.loads((out_partial / "track_c_summary.json").read_text())
    assert s["dataset_consistency"]["consistent"] is False
    assert s["dataset_consistency"]["virgin_n_rows_consistent"] is False
    assert s["dataset_consistency"]["virgin_families_complete"] is False
    assert s["dataset_consistency"]["uncertainty_consistent"] is False
    assert len(s["dataset_consistency"]["warnings"]) >= 3

    # Also verify isolated uncertainty val/test_ood split n mismatch fails strict mode
    shards2, lock2, _ = _build_three_shard_fixture(tmp_path / "iso", include_eval_preds=False)
    up0 = next(shards2[0].glob("final_eval/*/uncertainty_*.json"))
    ud = json.loads(up0.read_text())
    ud["splits"]["val"]["n"] = 777
    ud["splits"]["test_ood"]["n"] = 1234
    _write_json(up0, ud)
    with pytest.raises(C.ConsolidationError) as exc2:
        C.consolidate_track_c(shards2, tmp_path / "out_unc_iso", virgin_lock=lock2, n_boot=100)
    assert "splits.val.n mismatch" in str(exc2.value)
    assert "splits.test_ood.n mismatch" in str(exc2.value)

