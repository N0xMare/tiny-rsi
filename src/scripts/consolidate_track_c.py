#!/usr/bin/env python3
"""Consolidate sharded Track C Stage 1+2+3 artifacts across GPUs (CPU-only).

Merges Stage 2 sweep summaries, Stage 3 one-shot virgin OOD evaluations,
Stage 3 LeCun latent-uncertainty diagnostics, and virgin evaluation ledgers
from multiple shard directories (e.g., Colab L4 f=0.1, local RTX 5060 Ti
f=0.25, Colab A100 f=1.0) that share the exact pretrained Stage 1 SSL
backbone.

Outputs:
  <out>/track_c_summary.json
  <out>/virgin_eval_ledger.json

Anti-cheat & integrity guarantees:
  - Pure CPU (never imports torch or tinygrad; safe with CUDA_VISIBLE_DEVICES="").
  - Strict (method, label_frac, seed) deduplication with conflict rejection
    (unless --prefer-shard-order is explicitly supplied and logged).
  - Verifies every SSL-initialized run (JEPA_SSL_probe, JEPA_SSL_finetune)
    loaded the exact same Stage 1 SSL backbone (SHA-256 + best_epoch + zero
    missing/unexpected state_dict keys) and scratch runs loaded no backbone.
  - Merges and audits virgin_eval_ledger.json for strict one-shot compliance
    (forced == False, zero duplicate checkpoint/tag virgin evaluations,
    every virgin_eval_*.json ledgered, virgin_ood_lock.json digest verified).
  - Exits non-zero without --allow-partial if any of the 36 Stage-2 runs,
    36 virgin OOD evals, or 27 JEPA uncertainty evals are missing.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

try:
    from scipy.stats import spearmanr as _scipy_spearmanr
    from scipy.stats import wilcoxon as _scipy_wilcoxon
except Exception:  # pragma: no cover - scipy is installed in src/.venv
    _scipy_spearmanr = None
    _scipy_wilcoxon = None

JEPA_LAB = Path(__file__).resolve().parents[1]

EXPECTED_METHODS: tuple[str, ...] = (
    "JEPA_SSL_probe",
    "JEPA_SSL_finetune",
    "JEPA_scratch",
    "B2_AB2_scratch",
)
SSL_METHODS: frozenset[str] = frozenset(
    {"JEPA_SSL_probe", "JEPA_SSL_finetune", "JEPA_SSL_finetune_frozenenc"}
)
JEPA_METHODS: frozenset[str] = frozenset(
    {"JEPA_SSL_probe", "JEPA_SSL_finetune", "JEPA_SSL_finetune_frozenenc", "JEPA_scratch"}
)
EXPECTED_FRACS: tuple[float, ...] = (0.1, 0.25, 1.0)
EXPECTED_SEEDS: tuple[int, ...] = (42, 43, 44)
VAL_FAMILIES: tuple[str, ...] = ("gpt2", "qwen", "resnet")
DEV_OOD_FAMILIES: tuple[str, ...] = ("llama", "whisper", "moe_synth")
VIRGIN_FAMILIES: tuple[str, ...] = ("vit", "mamba_ssm")
BASELINE_METHOD = "B2_AB2_scratch"

TAG_RE = re.compile(r"^(?P<method>.+)_f(?P<frac>[0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?)_s(?P<seed>\d+)$")


class ConsolidationError(RuntimeError):
    """Raised when shard integrity, provenance, or one-shot compliance fails."""


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _clean_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _clean_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean_json(v) for v in obj]
    if isinstance(obj, (np.floating, np.integer)):
        obj = obj.item()
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj


def _norm_frac(val: float | str) -> float:
    return round(float(val), 6)


def _frac_key(val: float) -> str:
    return f"{_norm_frac(val):g}"


def _make_tag(method: str, frac: float, seed: int) -> str:
    return f"{method}_f{_frac_key(frac)}_s{int(seed)}"


def parse_tag(tag: str) -> tuple[str, float, int] | None:
    m = TAG_RE.match(tag.strip())
    if not m:
        return None
    return m.group("method"), _norm_frac(m.group("frac")), int(m.group("seed"))


def _parse_tag_from_path_or_field(name_field: str | None, path: Path, prefix: str) -> tuple[str, float, int] | None:
    if name_field:
        parsed = parse_tag(name_field)
        if parsed is not None:
            return parsed
    stem = path.stem
    if stem.startswith(prefix):
        parsed = parse_tag(stem[len(prefix):])
        if parsed is not None:
            return parsed
    # Try parent directory name (e.g., final_eval/<tag>/virgin_eval_...)
    parsed = parse_tag(path.parent.name)
    if parsed is not None:
        return parsed
    return None


def _is_finite_num(x: Any) -> bool:
    if isinstance(x, bool) or x is None:
        return False
    try:
        return math.isfinite(float(x))
    except (TypeError, ValueError):
        return False


def _deep_equal_tol(a: Any, b: Any, rtol: float = 1e-7, atol: float = 1e-9) -> bool:
    if type(a) is bool or type(b) is bool:
        return a is b
    if _is_finite_num(a) and _is_finite_num(b):
        return math.isclose(float(a), float(b), rel_tol=rtol, abs_tol=atol)
    if isinstance(a, dict) and isinstance(b, dict):
        if set(a.keys()) != set(b.keys()):
            return False
        return all(_deep_equal_tol(a[k], b[k], rtol=rtol, atol=atol) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return False
        return all(_deep_equal_tol(x, y, rtol=rtol, atol=atol) for x, y in zip(a, b))
    return a == b


def _normalize_stage2_for_compare(d: dict[str, Any]) -> dict[str, Any]:
    init = d.get("init") or {}
    return {
        "method": d.get("method"),
        "mode": d.get("mode"),
        "kind": d.get("kind"),
        "label_frac": _norm_frac(d["label_frac"]) if d.get("label_frac") is not None else None,
        "seed": int(d["seed"]) if d.get("seed") is not None else None,
        "train_kernels": d.get("train_kernels"),
        "trainable_params": d.get("trainable_params"),
        "init_loaded_is_none": init.get("loaded") is None,
        "init_backbone_epoch": init.get("backbone_epoch"),
        "init_missing": init.get("missing"),
        "init_unexpected": init.get("unexpected"),
        "val": d.get("val"),
        "test_ood": d.get("test_ood"),
    }


def _normalize_virgin_for_compare(d: dict[str, Any]) -> dict[str, Any]:
    return {
        "mode": d.get("mode"),
        "model": d.get("model"),
        "checkpoint_sha256": d.get("checkpoint_sha256"),
        "virgin_ood": d.get("virgin_ood"),
    }


def _normalize_uncertainty_for_compare(d: dict[str, Any]) -> dict[str, Any]:
    return {
        "mode": d.get("mode"),
        "model": d.get("model"),
        "splits": d.get("splits"),
    }


def summarize_values(xs: list[float | None]) -> dict[str, Any] | None:
    vals = [float(x) for x in xs if _is_finite_num(x)]
    if not vals:
        return None
    arr = np.asarray(vals, dtype=np.float64)
    q25 = float(np.quantile(arr, 0.25))
    q50 = float(np.quantile(arr, 0.50))
    q75 = float(np.quantile(arr, 0.75))
    std = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
    return {
        "n": int(len(arr)),
        "median": q50,
        "q25": q25,
        "q75": q75,
        "iqr": float(q75 - q25),
        "mean": float(np.mean(arr)),
        "std": std,
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "values": [float(v) for v in vals],
    }


def _spearman_safe(x: np.ndarray, y: np.ndarray) -> float | None:
    if len(x) < 3 or np.std(x) == 0.0 or np.std(y) == 0.0:
        return None
    if _scipy_spearmanr is not None:
        r = _scipy_spearmanr(x, y).statistic
        return float(r) if np.isfinite(r) else None
    # Pure-numpy rank fallback
    rx = np.argsort(np.argsort(x)).astype(np.float64)
    ry = np.argsort(np.argsort(y)).astype(np.float64)
    c = np.corrcoef(rx, ry)[0, 1]
    return float(c) if np.isfinite(c) else None


def _wilcoxon_safe(diffs: np.ndarray) -> dict[str, Any]:
    arr = np.asarray(diffs, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    nz = arr[np.abs(arr) > 1e-12]
    n_pos = int(np.sum(arr > 1e-12))
    n_neg = int(np.sum(arr < -1e-12))
    n_tie = int(len(arr) - n_pos - n_neg)
    if len(nz) == 0:
        return {"statistic": 0.0, "p": 1.0, "n_nonzero": 0, "n_pos": n_pos, "n_neg": n_neg, "n_tie": n_tie}
    if _scipy_wilcoxon is None:
        return {"statistic": None, "p": None, "n_nonzero": int(len(nz)), "n_pos": n_pos, "n_neg": n_neg, "n_tie": n_tie}
    try:
        res = _scipy_wilcoxon(nz, zero_method="wilcox", alternative="two-sided")
        return {
            "statistic": float(res.statistic),
            "p": float(res.pvalue) if math.isfinite(float(res.pvalue)) else None,
            "n_nonzero": int(len(nz)),
            "n_pos": n_pos,
            "n_neg": n_neg,
            "n_tie": n_tie,
        }
    except Exception:
        return {"statistic": None, "p": None, "n_nonzero": int(len(nz)), "n_pos": n_pos, "n_neg": n_neg, "n_tie": n_tie}


def _bootstrap_paired_mean_ci(
    a: np.ndarray,
    b: np.ndarray,
    n_boot: int = 10000,
    seed: int = 42,
    compute_pct_reduction: bool = False,
) -> dict[str, Any]:
    """Paired bootstrap over units (kernels): delta = mean(a - b)."""
    n = len(a)
    diff = a - b
    mean_a = float(np.mean(a))
    mean_b = float(np.mean(b))
    mean_diff = float(np.mean(diff))
    out: dict[str, Any] = {
        "n": int(n),
        "mean_A": mean_a,
        "mean_B": mean_b,
        "mean_delta": mean_diff,
        "median_delta": float(np.median(diff)),
        "ci95_delta": [mean_diff, mean_diff],
        "p_bootstrap_two_sided": 1.0,
    }
    if compute_pct_reduction:
        out["pct_reduction"] = float((mean_b - mean_a) / mean_b * 100.0) if abs(mean_b) > 1e-12 else None
        out["ci95_pct_reduction"] = None
    if n < 2 or n_boot <= 0:
        return out

    rng = np.random.default_rng(seed)
    # Chunked vectorized bootstrap to keep memory tiny even for n_boot=10000
    chunk = 2000
    boot_diffs = np.empty(n_boot, dtype=np.float64)
    boot_pcts = np.empty(n_boot, dtype=np.float64) if compute_pct_reduction else None
    done = 0
    while done < n_boot:
        k = min(chunk, n_boot - done)
        idx = rng.integers(0, n, size=(k, n))
        sa = a[idx]
        sb = b[idx]
        bd = np.mean(sa - sb, axis=1)
        boot_diffs[done : done + k] = bd
        if boot_pcts is not None:
            mb = np.mean(sb, axis=1)
            ma = np.mean(sa, axis=1)
            with np.errstate(divide="ignore", invalid="ignore"):
                bp = np.where(np.abs(mb) > 1e-12, (mb - ma) / mb * 100.0, np.nan)
            boot_pcts[done : done + k] = bp
        done += k

    lo, hi = np.quantile(boot_diffs, [0.025, 0.975])
    out["ci95_delta"] = [float(lo), float(hi)]
    p_le = (np.sum(boot_diffs <= 0.0) + 1) / (n_boot + 1)
    p_ge = (np.sum(boot_diffs >= 0.0) + 1) / (n_boot + 1)
    out["p_bootstrap_two_sided"] = float(min(1.0, 2.0 * min(p_le, p_ge)))
    if boot_pcts is not None:
        fin = boot_pcts[np.isfinite(boot_pcts)]
        if len(fin) >= 2:
            plo, phi = np.quantile(fin, [0.025, 0.975])
            out["ci95_pct_reduction"] = [float(plo), float(phi)]
    return out


# ---------------------------------------------------------------------------------------------------- eval_preds extraction
def _extract_hmax_from_eval_preds(path: Path, split: str) -> dict[str, dict[str, Any]]:
    """Return {kernel_hash: hmax_rollout_entry} matching models.train.row_metrics."""
    d = _load_json(path)
    sp = (d.get("splits") or {}).get(split) or {}
    ro = sp.get("rollout") or []
    hmax: dict[str, dict[str, Any]] = {}
    for e in ro:
        kh = e.get("kernel_hash")
        if not kh:
            continue
        cur = hmax.get(kh)
        if cur is None or int(e.get("horizon", 0)) >= int(cur.get("horizon", 0)):
            hmax[kh] = e
    return hmax


def _eval_preds_speedup_stats(hmax: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Compute geomean top-1 selected speedup vs heuristic (exp(pred_selected_log_speedup)) and oracle."""
    if not hmax:
        return {"n_kernels": 0, "top1_speedup_vs_heur": None, "oracle_speedup_vs_heur": None, "per_family": {}}
    sels = [float(e["pred_selected_log_speedup"]) for e in hmax.values() if _is_finite_num(e.get("pred_selected_log_speedup"))]
    oracles = [float(e["true_best_log_speedup"]) for e in hmax.values() if _is_finite_num(e.get("true_best_log_speedup"))]
    by_fam: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for e in hmax.values():
        fam = e.get("model_family") or "unknown"
        by_fam[fam].append(e)
    per_fam = {}
    for fam, es in sorted(by_fam.items()):
        fs = [float(e["pred_selected_log_speedup"]) for e in es if _is_finite_num(e.get("pred_selected_log_speedup"))]
        fo = [float(e["true_best_log_speedup"]) for e in es if _is_finite_num(e.get("true_best_log_speedup"))]
        per_fam[fam] = {
            "n_kernels": len(es),
            "top1_speedup_vs_heur": float(math.exp(float(np.mean(fs)))) if fs else None,
            "oracle_speedup_vs_heur": float(math.exp(float(np.mean(fo)))) if fo else None,
        }
    return {
        "n_kernels": len(hmax),
        "top1_speedup_vs_heur": float(math.exp(float(np.mean(sels)))) if sels else None,
        "oracle_speedup_vs_heur": float(math.exp(float(np.mean(oracles)))) if oracles else None,
        "per_family": per_fam,
    }


def _resolve_stage2_eval_preds(summary_path: Path, summary: dict[str, Any], tag: str) -> Path | None:
    parent = summary_path.parent
    cand = parent / f"eval_preds_{tag}.json"
    if cand.exists():
        return cand
    globs = sorted(parent.glob("eval_preds_*.json"))
    if globs:
        return globs[0]
    raw = summary.get("eval_preds")
    if raw:
        p = Path(raw)
        if p.exists():
            return p
    return None


def _resolve_virgin_eval_preds(virgin_path: Path, tag: str) -> Path | None:
    parent = virgin_path.parent
    cand = parent / f"eval_preds_virgin_{tag}.json"
    if cand.exists():
        return cand
    globs = sorted(parent.glob("eval_preds_virgin_*.json"))
    if globs:
        return globs[0]
    return None


# ---------------------------------------------------------------------------------------------------- SSL Stage 1 discovery
def discover_ssl_stage1(shards: list[Path], ssl_dir: Path | None) -> tuple[dict[str, Any] | None, dict[str, str]]:
    """Discover SSL Stage 1 summaries & backbone checkpoints across shards + optional --ssl-dir.

    Returns (ssl_stage1_dict_or_none, shard_ssl_sha_map).
    Raises ConsolidationError if two shards disagree on the SSL backbone SHA-256 or best_epoch.
    """
    search_roots: list[tuple[str, Path]] = []
    if ssl_dir is not None:
        search_roots.append(("ssl_dir", ssl_dir))
    for sd in shards:
        search_roots.append((str(sd), sd))

    summaries: list[tuple[str, Path, dict[str, Any]]] = []
    backbone_shas: list[tuple[str, Path, str]] = []
    shard_ssl_sha: dict[str, str] = {}

    seen_summary_paths: set[Path] = set()
    seen_backbone_paths: set[Path] = set()

    for label, base in search_roots:
        if not base.exists():
            continue
        for rel in (
            "ssl/ssl_pretrain_summary.json",
            "ssl/ssl_summary.json",
            "ssl_pretrain_summary.json",
            "ssl_summary.json",
        ):
            p = (base / rel).resolve()
            if p.exists() and p not in seen_summary_paths:
                seen_summary_paths.add(p)
                d = _load_json(p)
                summaries.append((label, p, d))
                if d.get("checkpoint_sha256"):
                    shard_ssl_sha[label] = str(d["checkpoint_sha256"])

        for rel in ("ssl/ssl_backbone.pt", "ssl_backbone.pt"):
            p = (base / rel).resolve()
            if p.exists() and p not in seen_backbone_paths:
                seen_backbone_paths.add(p)
                sha = _sha256_file(p)
                backbone_shas.append((label, p, sha))
                shard_ssl_sha[label] = sha

    if not summaries and not backbone_shas:
        return None, shard_ssl_sha

    shas = {str(d["checkpoint_sha256"]) for _, _, d in summaries if d.get("checkpoint_sha256")}
    shas |= {sha for _, _, sha in backbone_shas}
    if len(shas) > 1:
        details = [(str(p), d.get("checkpoint_sha256")) for _, p, d in summaries] + [
            (str(p), sha) for _, p, sha in backbone_shas
        ]
        raise ConsolidationError(f"SSL backbone SHA-256 mismatch across shards: {details}")

    epochs = {int(d["best_epoch"]) for _, _, d in summaries if d.get("best_epoch") is not None}
    if len(epochs) > 1:
        details = [(str(p), d.get("best_epoch")) for _, p, d in summaries]
        raise ConsolidationError(f"SSL Stage 1 best_epoch mismatch across shards: {details}")

    canonical_sha = next(iter(shas)) if shas else None
    if summaries:
        _, primary_path, d = summaries[0]
        final_sv = d.get("final_sslval") or {}
        ssl_stage1 = {
            "source_summary": str(primary_path),
            "all_summary_sources": [str(p) for _, p, _ in summaries],
            "backbone_files_verified": [{"path": str(p), "sha256": sha} for _, p, sha in backbone_shas],
            "ssl_backbone_sha256": canonical_sha,
            "best_epoch": int(d["best_epoch"]) if d.get("best_epoch") is not None else None,
            "best_sslval_loss": float(d["best_sslval_loss"]) if _is_finite_num(d.get("best_sslval_loss")) else None,
            "sslval_loss": float(final_sv["loss"])
            if _is_finite_num(final_sv.get("loss"))
            else (float(d["best_sslval_loss"]) if _is_finite_num(d.get("best_sslval_loss")) else None),
            "effective_rank": float(final_sv["effective_rank"]) if _is_finite_num(final_sv.get("effective_rank")) else None,
            "l_pred": float(final_sv["l_pred"]) if _is_finite_num(final_sv.get("l_pred")) else None,
            "l_sig": float(final_sv["l_sig"]) if _is_finite_num(final_sv.get("l_sig")) else None,
            "l_inv": float(final_sv["l_inv"]) if _is_finite_num(final_sv.get("l_inv")) else None,
            "invdyn_op_acc": float(final_sv["invdyn_op_acc"]) if _is_finite_num(final_sv.get("invdyn_op_acc")) else None,
            "unlabeled_transitions": int(d["rows"]) if d.get("rows") is not None else None,
            "rows_with_labels_ignored": int(d["rows_with_labels_ignored"]) if d.get("rows_with_labels_ignored") is not None else None,
            "unlabeled_kernels": int(d["kernels"]) if d.get("kernels") is not None else None,
            "families": list(d.get("families") or []),
        }
    else:
        ssl_stage1 = {
            "source_summary": None,
            "all_summary_sources": [],
            "backbone_files_verified": [{"path": str(p), "sha256": sha} for _, p, sha in backbone_shas],
            "ssl_backbone_sha256": canonical_sha,
            "best_epoch": None,
            "best_sslval_loss": None,
            "sslval_loss": None,
            "effective_rank": None,
            "l_pred": None,
            "l_sig": None,
            "l_inv": None,
            "invdyn_op_acc": None,
            "unlabeled_transitions": None,
            "rows_with_labels_ignored": None,
            "unlabeled_kernels": None,
            "families": [],
        }

    return ssl_stage1, shard_ssl_sha


# ---------------------------------------------------------------------------------------------------- Artifact discovery
def _insert_dedup(
    store: dict[tuple[str, float, int], dict[str, Any]],
    key: tuple[str, float, int],
    record: dict[str, Any],
    norm_fn,
    kind_label: str,
    prefer_shard_order: bool,
    duplicates_identical: list[dict[str, Any]],
    conflicts_resolved: list[dict[str, Any]],
) -> None:
    if key not in store:
        store[key] = record
        return
    prev = store[key]
    same = _deep_equal_tol(norm_fn(prev["data"]), norm_fn(record["data"]))
    tag = _make_tag(*key)
    if same:
        duplicates_identical.append(
            {
                "kind": kind_label,
                "tag": tag,
                "kept_path": str(prev["path"]),
                "duplicate_path": str(record["path"]),
                "kept_shard": prev["shard"],
                "duplicate_shard": record["shard"],
            }
        )
        # Preserve eval_preds if the duplicate has one and the kept one did not
        if prev.get("eval_preds_path") is None and record.get("eval_preds_path") is not None:
            prev["eval_preds_path"] = record["eval_preds_path"]
        return
    if prefer_shard_order:
        conflicts_resolved.append(
            {
                "kind": kind_label,
                "tag": tag,
                "policy": "prefer_shard_order",
                "kept_shard": prev["shard"],
                "kept_path": str(prev["path"]),
                "dropped_shard": record["shard"],
                "dropped_path": str(record["path"]),
            }
        )
        return
    raise ConsolidationError(
        f"Conflicting {kind_label} for {tag}: "
        f"{prev['path']} (shard {prev['shard']}) vs {record['path']} (shard {record['shard']}). "
        f"Pass --prefer-shard-order to resolve by --shards priority."
    )


def discover_shards(
    shards: list[Path],
    prefer_shard_order: bool,
) -> dict[str, Any]:
    stage2: dict[tuple[str, float, int], dict[str, Any]] = {}
    virgin: dict[tuple[str, float, int], dict[str, Any]] = {}
    uncertainty: dict[tuple[str, float, int], dict[str, Any]] = {}
    ledgers: list[tuple[str, Path, dict[str, Any]]] = []
    duplicates_identical: list[dict[str, Any]] = []
    conflicts_resolved: list[dict[str, Any]] = []

    for sd in shards:
        if not sd.exists():
            raise ConsolidationError(f"Shard directory does not exist: {sd}")
        shard_label = str(sd)

        # 1. Stage 2 sweep/*/summary.json (also support direct <sd>/*/summary.json if passed a sweep dir)
        s2_candidates: list[Path] = []
        sweep_dir = sd / "sweep"
        if sweep_dir.is_dir():
            s2_candidates.extend(sorted(sweep_dir.glob("*/summary.json")))
        else:
            s2_candidates.extend(sorted(sd.glob("*/summary.json")))

        seen_s2: set[Path] = set()
        for sp in s2_candidates:
            rp = sp.resolve()
            if rp in seen_s2:
                continue
            seen_s2.add(rp)
            d = _load_json(rp)
            if not ("method" in d and "label_frac" in d and "seed" in d):
                continue
            method = str(d["method"])
            frac = _norm_frac(d["label_frac"])
            seed = int(d["seed"])
            tag = str(d.get("tag") or _make_tag(method, frac, seed))
            key = (method, frac, seed)
            ep_path = _resolve_stage2_eval_preds(rp, d, tag)
            rec = {
                "key": key,
                "tag": tag,
                "shard": shard_label,
                "path": rp,
                "eval_preds_path": ep_path.resolve() if ep_path else None,
                "data": d,
            }
            _insert_dedup(
                stage2, key, rec, _normalize_stage2_for_compare, "stage2_summary",
                prefer_shard_order, duplicates_identical, conflicts_resolved,
            )

        # 2. Stage 3 virgin_eval_*.json across final_eval/*/, virgin/, or shard root
        v_candidates: list[Path] = []
        for pattern in ("final_eval/*/virgin_eval_*.json", "virgin/virgin_eval_*.json", "virgin_eval_*.json"):
            v_candidates.extend(sorted(sd.glob(pattern)))
        seen_v: set[Path] = set()
        for vp in v_candidates:
            rp = vp.resolve()
            if rp in seen_v:
                continue
            seen_v.add(rp)
            d = _load_json(rp)
            if "virgin_ood" not in d:
                continue
            parsed = _parse_tag_from_path_or_field(d.get("model"), rp, "virgin_eval_")
            if parsed is None:
                raise ConsolidationError(f"Could not parse (method, frac, seed) from virgin eval {rp}")
            key = parsed
            tag = _make_tag(*key)
            ep_v = _resolve_virgin_eval_preds(rp, tag)
            rec = {
                "key": key,
                "tag": tag,
                "shard": shard_label,
                "path": rp,
                "eval_preds_path": ep_v.resolve() if ep_v else None,
                "data": d,
            }
            _insert_dedup(
                virgin, key, rec, _normalize_virgin_for_compare, "virgin_eval",
                prefer_shard_order, duplicates_identical, conflicts_resolved,
            )

        # 3. Stage 3 uncertainty_*.json across final_eval/*/, uncertainty/, or shard root
        u_candidates: list[Path] = []
        for pattern in ("final_eval/*/uncertainty_*.json", "uncertainty/uncertainty_*.json", "uncertainty_*.json"):
            u_candidates.extend(sorted(sd.glob(pattern)))
        seen_u: set[Path] = set()
        for up in u_candidates:
            rp = up.resolve()
            if rp in seen_u:
                continue
            seen_u.add(rp)
            d = _load_json(rp)
            if "splits" not in d:
                continue
            parsed = _parse_tag_from_path_or_field(d.get("model"), rp, "uncertainty_")
            if parsed is None:
                raise ConsolidationError(f"Could not parse (method, frac, seed) from uncertainty eval {rp}")
            key = parsed
            tag = _make_tag(*key)
            rec = {
                "key": key,
                "tag": tag,
                "shard": shard_label,
                "path": rp,
                "data": d,
            }
            _insert_dedup(
                uncertainty, key, rec, _normalize_uncertainty_for_compare, "uncertainty",
                prefer_shard_order, duplicates_identical, conflicts_resolved,
            )

        # 4. Virgin ledgers
        for rel in ("virgin_eval_ledger.json", "final_eval/virgin_eval_ledger.json"):
            lp = sd / rel
            if lp.exists():
                ledgers.append((shard_label, lp.resolve(), _load_json(lp)))

    return {
        "stage2": stage2,
        "virgin": virgin,
        "uncertainty": uncertainty,
        "ledgers": ledgers,
        "duplicates_identical": duplicates_identical,
        "conflicts_resolved": conflicts_resolved,
    }


# ---------------------------------------------------------------------------------------------------- Provenance & Ledger Audits
def verify_backbone_provenance(
    stage2: dict[tuple[str, float, int], dict[str, Any]],
    ssl_stage1: dict[str, Any] | None,
    shard_ssl_sha: dict[str, str],
) -> dict[str, Any]:
    """Verify all SSL-initialized runs came from the single canonical Stage 1 SSL backbone."""
    canonical_sha = ssl_stage1.get("ssl_backbone_sha256") if ssl_stage1 else None
    canonical_epoch = ssl_stage1.get("best_epoch") if ssl_stage1 else None
    failures: list[str] = []
    n_ssl = 0
    n_scratch = 0
    checked_local_shas: dict[str, str] = {}

    for key, rec in sorted(stage2.items()):
        method, _, _ = key
        tag = rec["tag"]
        d = rec["data"]
        init = d.get("init") or {}
        loaded = init.get("loaded")
        if method in SSL_METHODS:
            n_ssl += 1
            if not loaded:
                failures.append(f"{tag}: SSL method has empty init.loaded")
                continue
            missing = init.get("missing") or []
            unexpected = init.get("unexpected") or []
            if missing or unexpected:
                failures.append(f"{tag}: non-clean backbone load missing={missing} unexpected={unexpected}")
            bb_ep = init.get("backbone_epoch")
            if canonical_epoch is not None and bb_ep is not None and int(bb_ep) != int(canonical_epoch):
                failures.append(f"{tag}: backbone_epoch={bb_ep} != ssl_stage1.best_epoch={canonical_epoch}")
            # Explicit sha in summary if recorded
            rec_bb_sha = init.get("backbone_sha256") or d.get("ssl_backbone_sha256")
            if rec_bb_sha and canonical_sha and str(rec_bb_sha) != str(canonical_sha):
                failures.append(f"{tag}: recorded backbone_sha256={rec_bb_sha} != canonical {canonical_sha}")
            # Local file hash if accessible
            loaded_path = Path(str(loaded))
            if loaded_path.exists() and loaded_path.is_file():
                resolved_str = str(loaded_path.resolve())
                if resolved_str not in checked_local_shas:
                    checked_local_shas[resolved_str] = _sha256_file(loaded_path)
                file_sha = checked_local_shas[resolved_str]
                if canonical_sha and file_sha != canonical_sha:
                    failures.append(f"{tag}: local backbone {loaded_path} sha256={file_sha} != canonical {canonical_sha}")
                elif canonical_sha is None:
                    canonical_sha = file_sha
            # Shard's own ssl_backbone sha check
            sd_sha = shard_ssl_sha.get(rec["shard"])
            if sd_sha and canonical_sha and sd_sha != canonical_sha:
                failures.append(f"{tag}: shard SSL sha256={sd_sha} != canonical {canonical_sha}")
        else:
            n_scratch += 1
            if loaded is not None:
                failures.append(f"{tag}: scratch method unexpectedly loaded backbone {loaded!r}")

    if failures:
        raise ConsolidationError("SSL backbone provenance verification failed:\n  - " + "\n  - ".join(failures))

    return {
        "verified": True,
        "canonical_sha256": canonical_sha,
        "canonical_best_epoch": canonical_epoch,
        "n_ssl_runs_checked": n_ssl,
        "n_scratch_runs_checked": n_scratch,
        "local_backbone_files_hashed": checked_local_shas,
        "failures": [],
    }


def _infer_tag_from_checkpoint_str(ckpt: str | None) -> tuple[str, float, int] | None:
    if not ckpt:
        return None
    name = Path(str(ckpt)).name
    if name.startswith("best_") and name.endswith(".pt"):
        parsed = parse_tag(name[len("best_") : -len(".pt")])
        if parsed is not None:
            return parsed
    parent = Path(str(ckpt)).parent.name
    return parse_tag(parent)


def audit_and_merge_virgin_ledgers(
    ledgers: list[tuple[str, Path, dict[str, Any]]],
    virgin: dict[tuple[str, float, int], dict[str, Any]],
    virgin_lock_path: Path | None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Merge virgin_eval_ledger.json across shards and verify strict one-shot compliance."""
    lock_info: dict[str, Any] = {"path": str(virgin_lock_path) if virgin_lock_path else None, "present": False}
    if virgin_lock_path is not None:
        if not virgin_lock_path.exists():
            raise ConsolidationError(f"Virgin OOD lock file not found: {virgin_lock_path}")
        lock = _load_json(virgin_lock_path)
        hashes = list(lock.get("kernel_hashes") or [])
        recomputed = hashlib.sha256("\n".join(sorted(set(hashes))).encode("utf-8")).hexdigest()
        expected = str(lock.get("kernel_hash_sha256") or "")
        digest_ok = recomputed == expected and bool(expected)
        fams = list(lock.get("families") or [])
        count_ok = int(lock.get("count", -1)) == len(set(hashes))
        lock_info = {
            "path": str(virgin_lock_path),
            "present": True,
            "locked": bool(lock.get("locked")),
            "families": fams,
            "count": int(lock.get("count", len(hashes))),
            "kernel_hash_sha256": expected,
            "digest_verified": bool(digest_ok and lock.get("locked") and count_ok and set(fams) <= set(VIRGIN_FAMILIES)),
        }
        if not lock_info["digest_verified"]:
            raise ConsolidationError(
                f"Virgin OOD lock verification failed for {virgin_lock_path}: "
                f"locked={lock.get('locked')}, count_ok={count_ok}, digest_ok={digest_ok}, families={fams}"
            )

    # Map checkpoint_sha256 -> (method, frac, seed) from virgin_eval_*.json
    sha_to_tag: dict[str, tuple[str, float, int]] = {}
    for key, rec in virgin.items():
        sha = rec["data"].get("checkpoint_sha256")
        if sha:
            sha_to_tag[str(sha)] = key

    # Merge entries, deduplicating exact identical copies across mirrored ledgers
    seen_exact: set[tuple[str, str, str, bool]] = set()
    merged_entries: list[dict[str, Any]] = []
    source_paths: list[str] = []

    for shard_label, lp, ld in ledgers:
        source_paths.append(str(lp))
        for raw_e in ld.get("entries") or []:
            ck_sha = str(raw_e.get("checkpoint_sha256") or "")
            what = str(raw_e.get("what") or "")
            ts = str(raw_e.get("time") or "")
            forced = bool(raw_e.get("forced", False))
            exact_sig = (ck_sha, what, ts, forced)
            if exact_sig in seen_exact:
                continue
            seen_exact.add(exact_sig)
            tag_key = sha_to_tag.get(ck_sha) or _infer_tag_from_checkpoint_str(raw_e.get("checkpoint"))
            entry = {
                "checkpoint": raw_e.get("checkpoint"),
                "checkpoint_sha256": ck_sha,
                "what": what,
                "time": ts,
                "forced": forced,
                "tag": _make_tag(*tag_key) if tag_key else None,
                "source_shard": shard_label,
            }
            merged_entries.append(entry)

    merged_entries.sort(key=lambda e: (e["time"], e["checkpoint_sha256"], e["what"]))

    forced_entries = [e for e in merged_entries if e["forced"]]
    by_sha_what: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    by_tag_what: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for e in merged_entries:
        by_sha_what[(e["checkpoint_sha256"], e["what"])].append(e)
        if e["tag"]:
            by_tag_what[(e["tag"], e["what"])].append(e)

    dup_ckpt = [
        {"checkpoint_sha256": k[0], "what": k[1], "count": len(v)}
        for k, v in sorted(by_sha_what.items())
        if len(v) > 1
    ]
    dup_tag = [
        {"tag": k[0], "what": k[1], "count": len(v)}
        for k, v in sorted(by_tag_what.items())
        if len(v) > 1
    ]

    # Check every virgin_eval_*.json has an "evaluate" ledger entry
    ledger_eval_shas = {e["checkpoint_sha256"] for e in merged_entries if e["what"] == "evaluate"}
    ledger_eval_tags = {e["tag"] for e in merged_entries if e["what"] == "evaluate" and e["tag"]}
    unledgered: list[str] = []
    for key, rec in sorted(virgin.items()):
        sha = str(rec["data"].get("checkpoint_sha256") or "")
        tag = rec["tag"]
        if (sha and sha in ledger_eval_shas) or (tag in ledger_eval_tags):
            continue
        unledgered.append(tag)

    violations: list[str] = []
    if forced_entries:
        violations.append(f"{len(forced_entries)} forced re-evaluation(s) in virgin_eval_ledger")
    if dup_ckpt:
        violations.append(f"duplicate (checkpoint_sha256, what) entries: {dup_ckpt}")
    if dup_tag:
        violations.append(f"duplicate (method, frac, seed, what) entries: {dup_tag}")
    if unledgered:
        violations.append(f"unledgered virgin_eval outputs: {unledgered}")

    if violations:
        raise ConsolidationError("One-shot virgin OOD ledger audit failed:\n  - " + "\n  - ".join(violations))

    audit = {
        "one_shot_compliant": True,
        "source_ledgers": source_paths,
        "n_entries_merged": len(merged_entries),
        "n_evaluate_entries": sum(1 for e in merged_entries if e["what"] == "evaluate"),
        "n_uncertainty_entries": sum(1 for e in merged_entries if e["what"] == "uncertainty"),
        "forced_entries": [],
        "duplicate_checkpoint_evals": [],
        "duplicate_tag_evals": [],
        "unledgered_virgin_evals": [],
        "virgin_lock": lock_info,
    }
    merged_ledger_doc = {
        "schema": "track_c_virgin_ledger_consolidated_v1",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "merged_from": source_paths,
        "virgin_lock_sha256": lock_info.get("kernel_hash_sha256"),
        "one_shot_compliant": True,
        "entries": merged_entries,
    }
    return audit, merged_ledger_doc


def verify_dataset_consistency(
    virgin: dict[tuple[str, float, int], dict[str, Any]],
    uncertainty: dict[tuple[str, float, int], dict[str, Any]],
    allow_partial: bool = False,
) -> dict[str, Any]:
    """Verify all virgin_eval_*.json and uncertainty_*.json were evaluated on the exact same datasets.

    Checks:
      1. All virgin_eval_*.json have identical positive virgin_ood.n_rows (catches stale partial bundles e.g. 408 vs 9636).
      2. All virgin_eval_*.json have non-null finite rollout_regret & spearman for BOTH vit and mamba_ssm.
      3. All uncertainty_*.json have identical positive splits.{val, test_ood, virgin_ood}.n across shards.

    Aborts with ConsolidationError unless allow_partial=True, in which case loud warnings are emitted to stderr
    and recorded in the returned audit dictionary.
    """
    violations: list[str] = []
    warnings: list[str] = []

    # 1. Virgin OOD n_rows consistency + vit & mamba_ssm completeness
    n_rows_groups: dict[int | None, list[str]] = defaultdict(list)
    missing_fam_metrics: list[dict[str, Any]] = []
    for _, rec in sorted(virgin.items()):
        tag = rec["tag"]
        shard = rec["shard"]
        v_ood = rec["data"].get("virgin_ood") or {}
        raw_n = v_ood.get("n_rows")
        n_val = int(raw_n) if _is_finite_num(raw_n) and int(raw_n) > 0 else None
        n_rows_groups[n_val].append(f"{tag} ({Path(shard).name})")

        pf = v_ood.get("per_family") or {}
        for fam in VIRGIN_FAMILIES:
            fd = pf.get(fam) or {}
            bad_m = [m for m in ("rollout_regret", "spearman") if not _is_finite_num(fd.get(m))]
            if bad_m:
                missing_fam_metrics.append({"tag": tag, "shard": shard, "family": fam, "missing_or_null": bad_m})

    virgin_n_rows_counts = {("missing" if k is None else str(k)): len(v) for k, v in sorted(n_rows_groups.items(), key=lambda kv: (-1 if kv[0] is None else kv[0]))}
    valid_n_rows_keys = [k for k in n_rows_groups if k is not None]
    n_rows_consistent = True
    canonical_virgin_n_rows: int | None = None
    if virgin:
        if None in n_rows_groups:
            n_rows_consistent = False
            msg = f"virgin_eval_*.json missing/non-positive n_rows in {len(n_rows_groups[None])} file(s): {n_rows_groups[None][:4]}"
            violations.append(msg)
            warnings.append(msg)
        if len(valid_n_rows_keys) > 1:
            n_rows_consistent = False
            detail = ", ".join(f"n_rows={k} ({len(n_rows_groups[k])} run(s), e.g. {n_rows_groups[k][0]})" for k in sorted(valid_n_rows_keys))
            msg = f"virgin_eval_*.json n_rows mismatch across shards: {detail}"
            violations.append(msg)
            warnings.append(msg)
        elif len(valid_n_rows_keys) == 1 and None not in n_rows_groups:
            canonical_virgin_n_rows = valid_n_rows_keys[0]

    families_complete = len(missing_fam_metrics) == 0
    if not families_complete:
        ex = [f"{x['tag']}:{x['family']}({','.join(x['missing_or_null'])})" for x in missing_fam_metrics[:6]]
        msg = (
            f"virgin_eval_*.json missing/null vit or mamba_ssm rollout_regret/spearman in "
            f"{len(missing_fam_metrics)} family check(s): {ex}"
        )
        violations.append(msg)
        warnings.append(msg)

    # 2. Uncertainty splits.{val, test_ood, virgin_ood}.n consistency
    unc_split_n: dict[str, int | None] = {}
    unc_split_n_counts: dict[str, dict[str, int]] = {}
    unc_consistent = True
    for sp in ("val", "test_ood", "virgin_ood"):
        groups: dict[int | None, list[str]] = defaultdict(list)
        for _, rec in sorted(uncertainty.items()):
            tag = rec["tag"]
            shard = rec["shard"]
            sp_d = (rec["data"].get("splits") or {}).get(sp) or {}
            raw_n = sp_d.get("n")
            n_val = int(raw_n) if _is_finite_num(raw_n) and int(raw_n) > 0 else None
            groups[n_val].append(f"{tag} ({Path(shard).name})")
        unc_split_n_counts[sp] = {("missing" if k is None else str(k)): len(v) for k, v in sorted(groups.items(), key=lambda kv: (-1 if kv[0] is None else kv[0]))}
        valid_keys = [k for k in groups if k is not None]
        if not uncertainty:
            unc_split_n[sp] = None
            continue
        if None in groups:
            unc_consistent = False
            msg = f"uncertainty_*.json missing/non-positive splits.{sp}.n in {len(groups[None])} file(s): {groups[None][:4]}"
            violations.append(msg)
            warnings.append(msg)
        if len(valid_keys) > 1:
            unc_consistent = False
            detail = ", ".join(f"n={k} ({len(groups[k])} run(s), e.g. {groups[k][0]})" for k in sorted(valid_keys))
            msg = f"uncertainty_*.json splits.{sp}.n mismatch across shards: {detail}"
            violations.append(msg)
            warnings.append(msg)
        elif len(valid_keys) == 1 and None not in groups:
            unc_split_n[sp] = valid_keys[0]
        else:
            unc_split_n[sp] = None

    consistent = n_rows_consistent and families_complete and unc_consistent
    if violations:
        if not allow_partial:
            raise ConsolidationError(
                "Cross-shard dataset consistency audit failed:\n  - " + "\n  - ".join(violations)
            )
        for w in warnings:
            print(f"WARNING [dataset_consistency]: {w}", file=sys.stderr)

    return {
        "consistent": consistent,
        "virgin_n_rows": canonical_virgin_n_rows,
        "virgin_n_rows_counts": virgin_n_rows_counts,
        "virgin_n_rows_consistent": n_rows_consistent,
        "virgin_families_complete": families_complete,
        "virgin_missing_family_metrics": missing_fam_metrics,
        "uncertainty_split_n": unc_split_n,
        "uncertainty_split_n_counts": unc_split_n_counts,
        "uncertainty_consistent": unc_consistent,
        "warnings": warnings,
    }


# ---------------------------------------------------------------------------------------------------- Aggregations
def _aggregate_split_metrics(
    split_dicts: list[dict[str, Any]],
    families: tuple[str, ...],
    extra_speedup_stats: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    out: dict[str, Any] = {
        "n_seeds": len(split_dicts),
        "rollout_regret": summarize_values([d.get("rollout_regret") for d in split_dicts]),
        "spearman": summarize_values([d.get("spearman") for d in split_dicts]),
        "valid_auroc": summarize_values([d.get("valid_auroc") for d in split_dicts]),
        "mae": summarize_values([d.get("mae") for d in split_dicts]),
    }
    if extra_speedup_stats:
        out["top1_speedup_vs_heur"] = summarize_values([s.get("top1_speedup_vs_heur") for s in extra_speedup_stats])
        out["oracle_speedup_vs_heur"] = summarize_values([s.get("oracle_speedup_vs_heur") for s in extra_speedup_stats])
    per_fam: dict[str, Any] = {}
    all_fams = list(families)
    for d in split_dicts:
        for f in sorted((d.get("per_family") or {}).keys()):
            if f not in all_fams:
                all_fams.append(f)
    for fam in all_fams:
        fdicts = [(d.get("per_family") or {}).get(fam) for d in split_dicts]
        fdicts = [x for x in fdicts if isinstance(x, dict)]
        if not fdicts:
            continue
        fentry: dict[str, Any] = {
            "n_seeds": len(fdicts),
            "rollout_regret": summarize_values([x.get("rollout_regret") for x in fdicts]),
            "spearman": summarize_values([x.get("spearman") for x in fdicts]),
            "valid_auroc": summarize_values([x.get("valid_auroc") for x in fdicts]),
            "mae": summarize_values([x.get("mae") for x in fdicts]),
        }
        if extra_speedup_stats:
            fsp = [(s.get("per_family") or {}).get(fam) for s in extra_speedup_stats]
            fsp = [x for x in fsp if isinstance(x, dict)]
            if fsp:
                fentry["top1_speedup_vs_heur"] = summarize_values([x.get("top1_speedup_vs_heur") for x in fsp])
        per_fam[fam] = fentry
    out["per_family"] = per_fam
    return out


def build_sample_efficiency_table(
    stage2: dict[tuple[str, float, int], dict[str, Any]],
    virgin: dict[tuple[str, float, int], dict[str, Any]],
    hmax_cache: dict[tuple[str, float, int, str], dict[str, dict[str, Any]]],
    methods_order: tuple[str, ...],
    fracs_order: tuple[float, ...],
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Build nested sample_efficiency_table[frac_key][method] AND flat cells[method@frac]."""
    all_fracs = sorted({_norm_frac(f) for f in fracs_order} | {k[1] for k in stage2} | {k[1] for k in virgin})
    all_methods = list(methods_order) + sorted(
        ({k[0] for k in stage2} | {k[0] for k in virgin}) - set(methods_order)
    )

    table: dict[str, dict[str, Any]] = {}
    flat_cells: dict[str, Any] = {}

    for frac in all_fracs:
        fk = _frac_key(frac)
        table[fk] = {}
        for method in all_methods:
            s2_recs = sorted(
                [r for k, r in stage2.items() if k[0] == method and k[1] == frac],
                key=lambda r: r["key"][2],
            )
            v_recs = sorted(
                [r for k, r in virgin.items() if k[0] == method and k[1] == frac],
                key=lambda r: r["key"][2],
            )
            if not s2_recs and not v_recs:
                continue

            seeds_s2 = [r["key"][2] for r in s2_recs]
            val_dicts = [r["data"].get("val") for r in s2_recs if isinstance(r["data"].get("val"), dict)]
            ood_dicts = [r["data"].get("test_ood") for r in s2_recs if isinstance(r["data"].get("test_ood"), dict)]
            v_dicts = [r["data"].get("virgin_ood") for r in v_recs if isinstance(r["data"].get("virgin_ood"), dict)]

            val_sp = [
                _eval_preds_speedup_stats(hmax_cache[(method, frac, r["key"][2], "val")])
                for r in s2_recs
                if (method, frac, r["key"][2], "val") in hmax_cache
            ]
            ood_sp = [
                _eval_preds_speedup_stats(hmax_cache[(method, frac, r["key"][2], "test_ood")])
                for r in s2_recs
                if (method, frac, r["key"][2], "test_ood") in hmax_cache
            ]
            v_sp = [
                _eval_preds_speedup_stats(hmax_cache[(method, frac, r["key"][2], "virgin_ood")])
                for r in v_recs
                if (method, frac, r["key"][2], "virgin_ood") in hmax_cache
            ]

            tk_vals = [r["data"].get("train_kernels") for r in s2_recs if r["data"].get("train_kernels") is not None]
            tp_vals = [r["data"].get("trainable_params") for r in s2_recs if r["data"].get("trainable_params") is not None]
            er_vals = [(r["data"].get("diagnostics") or {}).get("effective_rank") for r in s2_recs]
            inv_vals = [(r["data"].get("diagnostics") or {}).get("invdyn_op_acc") for r in s2_recs]

            entry = {
                "method": method,
                "label_frac": frac,
                "n_seeds": len(s2_recs),
                "seeds": seeds_s2,
                "train_kernels": summarize_values(tk_vals),
                "trainable_params": int(tp_vals[0]) if tp_vals else None,
                "effective_rank": summarize_values(er_vals),
                "invdyn_op_acc": summarize_values(inv_vals),
                "val": _aggregate_split_metrics(val_dicts, VAL_FAMILIES, val_sp or None) if val_dicts else None,
                "test_ood": _aggregate_split_metrics(ood_dicts, DEV_OOD_FAMILIES, ood_sp or None) if ood_dicts else None,
                "virgin_ood": _aggregate_split_metrics(v_dicts, VIRGIN_FAMILIES, v_sp or None) if v_dicts else None,
            }
            table[fk][method] = entry

            # Backwards-compatible flat cell format (mirrors colab_track_c_worker.py)
            flat_cells[f"{method}@{fk}"] = {
                "method": method,
                "label_frac": frac,
                "seeds": seeds_s2,
                "val_regret": entry["val"]["rollout_regret"] if entry["val"] else None,
                "val_spearman": entry["val"]["spearman"] if entry["val"] else None,
                "dev_ood_regret": entry["test_ood"]["rollout_regret"] if entry["test_ood"] else None,
                "dev_ood_spearman": entry["test_ood"]["spearman"] if entry["test_ood"] else None,
                "virgin_regret": entry["virgin_ood"]["rollout_regret"] if entry["virgin_ood"] else None,
                "virgin_spearman": entry["virgin_ood"]["spearman"] if entry["virgin_ood"] else None,
            }

    return table, flat_cells


def _paired_comparison_block(
    method_a: str,
    method_b: str,
    frac: float,
    split: str,
    stage2: dict[tuple[str, float, int], dict[str, Any]],
    virgin: dict[tuple[str, float, int], dict[str, Any]],
    hmax_cache: dict[tuple[str, float, int, str], dict[str, dict[str, Any]]],
    n_boot: int,
    boot_seed: int,
) -> dict[str, Any] | None:
    src = virgin if split == "virgin_ood" else stage2
    seeds_a = {k[2] for k in src if k[0] == method_a and k[1] == frac}
    seeds_b = {k[2] for k in src if k[0] == method_b and k[1] == frac}
    common_seeds = sorted(seeds_a & seeds_b)
    if not common_seeds:
        return None

    reg_a_seeds: list[float] = []
    reg_b_seeds: list[float] = []
    dreg_seeds: list[float] = []
    pct_seeds: list[float] = []
    rho_a_seeds: list[float] = []
    rho_b_seeds: list[float] = []
    drho_seeds: list[float] = []

    for s in common_seeds:
        da = src[(method_a, frac, s)]["data"].get(split) or {}
        db = src[(method_b, frac, s)]["data"].get(split) or {}
        ra, rb = da.get("rollout_regret"), db.get("rollout_regret")
        if _is_finite_num(ra) and _is_finite_num(rb):
            ra_f, rb_f = float(ra), float(rb)
            reg_a_seeds.append(ra_f)
            reg_b_seeds.append(rb_f)
            dreg_seeds.append(ra_f - rb_f)
            if abs(rb_f) > 1e-12:
                pct_seeds.append((rb_f - ra_f) / rb_f * 100.0)
        sa, sb = da.get("spearman"), db.get("spearman")
        if _is_finite_num(sa) and _is_finite_num(sb):
            sa_f, sb_f = float(sa), float(sb)
            rho_a_seeds.append(sa_f)
            rho_b_seeds.append(sb_f)
            drho_seeds.append(sa_f - sb_f)

    block: dict[str, Any] = {
        "method_A": method_a,
        "method_B": method_b,
        "label_frac": frac,
        "split": split,
        "n_paired_seeds": len(common_seeds),
        "seeds": common_seeds,
        "seed_level": {
            "regret_A": summarize_values(reg_a_seeds),
            "regret_B": summarize_values(reg_b_seeds),
            "delta_regret_A_minus_B": summarize_values(dreg_seeds),
            "pct_regret_reduction": summarize_values(pct_seeds),
            "spearman_A": summarize_values(rho_a_seeds),
            "spearman_B": summarize_values(rho_b_seeds),
            "delta_spearman_A_minus_B": summarize_values(drho_seeds),
        },
        "per_kernel": None,
    }

    # Per-kernel paired bootstrap & Wilcoxon across common kernels (seed-averaged per kernel to prevent pseudo-replication)
    pred_seeds = [
        s for s in common_seeds
        if (method_a, frac, s, split) in hmax_cache and (method_b, frac, s, split) in hmax_cache
    ]
    if pred_seeds:
        per_k_reg_a: dict[str, list[float]] = defaultdict(list)
        per_k_reg_b: dict[str, list[float]] = defaultdict(list)
        per_k_rho_a: dict[str, list[float]] = defaultdict(list)
        per_k_rho_b: dict[str, list[float]] = defaultdict(list)
        per_seed_tests: dict[str, Any] = {}

        for s in pred_seeds:
            ha = hmax_cache[(method_a, frac, s, split)]
            hb = hmax_cache[(method_b, frac, s, split)]
            common_k = sorted(set(ha.keys()) & set(hb.keys()))
            if not common_k:
                continue
            va = np.asarray([float(ha[kh]["regret"]) for kh in common_k], dtype=np.float64)
            vb = np.asarray([float(hb[kh]["regret"]) for kh in common_k], dtype=np.float64)
            seed_boot = _bootstrap_paired_mean_ci(va, vb, n_boot=min(n_boot, 2000), seed=boot_seed + s, compute_pct_reduction=True)
            seed_wil = _wilcoxon_safe(va - vb)
            per_seed_tests[str(s)] = {
                "n_kernels": len(common_k),
                "mean_delta_regret": seed_boot["mean_delta"],
                "pct_regret_reduction": seed_boot["pct_reduction"],
                "ci95_delta_regret": seed_boot["ci95_delta"],
                "wilcoxon_p": seed_wil["p"],
            }
            for kh in common_k:
                per_k_reg_a[kh].append(float(ha[kh]["regret"]))
                per_k_reg_b[kh].append(float(hb[kh]["regret"]))
                ra_sp = ha[kh].get("spearman")
                rb_sp = hb[kh].get("spearman")
                if _is_finite_num(ra_sp) and _is_finite_num(rb_sp):
                    per_k_rho_a[kh].append(float(ra_sp))
                    per_k_rho_b[kh].append(float(rb_sp))

        shared_k = sorted(
            kh for kh in per_k_reg_a
            if len(per_k_reg_a[kh]) == len(pred_seeds) and len(per_k_reg_b[kh]) == len(pred_seeds)
        )
        if shared_k:
            arr_a = np.asarray([float(np.mean(per_k_reg_a[kh])) for kh in shared_k], dtype=np.float64)
            arr_b = np.asarray([float(np.mean(per_k_reg_b[kh])) for kh in shared_k], dtype=np.float64)
            reg_boot = _bootstrap_paired_mean_ci(arr_a, arr_b, n_boot=n_boot, seed=boot_seed, compute_pct_reduction=True)
            reg_wil = _wilcoxon_safe(arr_a - arr_b)

            rho_block = None
            shared_rho_k = sorted(set(per_k_rho_a.keys()) & set(per_k_rho_b.keys()))
            if shared_rho_k:
                sa_arr = np.asarray([float(np.mean(per_k_rho_a[kh])) for kh in shared_rho_k], dtype=np.float64)
                sb_arr = np.asarray([float(np.mean(per_k_rho_b[kh])) for kh in shared_rho_k], dtype=np.float64)
                rho_boot = _bootstrap_paired_mean_ci(sa_arr, sb_arr, n_boot=n_boot, seed=boot_seed + 101, compute_pct_reduction=False)
                rho_wil = _wilcoxon_safe(sa_arr - sb_arr)
                rho_block = {
                    "n_kernels": len(shared_rho_k),
                    "mean_kernel_spearman_A": rho_boot["mean_A"],
                    "mean_kernel_spearman_B": rho_boot["mean_B"],
                    "mean_delta_kernel_spearman": rho_boot["mean_delta"],
                    "ci95_delta_kernel_spearman": rho_boot["ci95_delta"],
                    "p_bootstrap_two_sided": rho_boot["p_bootstrap_two_sided"],
                    "wilcoxon": rho_wil,
                }

            block["per_kernel"] = {
                "aggregation": "seed-averaged per kernel across paired seeds",
                "n_seeds_used": len(pred_seeds),
                "n_kernels": len(shared_k),
                "mean_regret_A": reg_boot["mean_A"],
                "mean_regret_B": reg_boot["mean_B"],
                "delta_regret": reg_boot["mean_delta"],
                "median_delta_regret": reg_boot["median_delta"],
                "ci95_delta_regret": reg_boot["ci95_delta"],
                "pct_regret_reduction": reg_boot["pct_reduction"],
                "ci95_pct_regret_reduction": reg_boot["ci95_pct_reduction"],
                "p_bootstrap_two_sided": reg_boot["p_bootstrap_two_sided"],
                "wilcoxon_regret": {
                    **reg_wil,
                    "n_A_better": reg_wil["n_neg"],  # lower regret is better
                    "n_B_better": reg_wil["n_pos"],
                },
                "kernel_spearman": rho_block,
                "per_seed": per_seed_tests,
            }

    return block


def build_paired_comparisons(
    stage2: dict[tuple[str, float, int], dict[str, Any]],
    virgin: dict[tuple[str, float, int], dict[str, Any]],
    hmax_cache: dict[tuple[str, float, int, str], dict[str, dict[str, Any]]],
    fracs_order: tuple[float, ...],
    n_boot: int,
    boot_seed: int,
) -> dict[str, Any]:
    all_fracs = sorted({_norm_frac(f) for f in fracs_order} | {k[1] for k in stage2} | {k[1] for k in virgin})
    pairs = [
        ("JEPA_SSL_probe", BASELINE_METHOD),
        ("JEPA_SSL_finetune", BASELINE_METHOD),
        ("JEPA_scratch", BASELINE_METHOD),
        ("JEPA_SSL_finetune", "JEPA_scratch"),
        ("JEPA_SSL_probe", "JEPA_scratch"),
    ]
    out: dict[str, Any] = {}
    for frac in all_fracs:
        fk = _frac_key(frac)
        out[fk] = {}
        for ma, mb in pairs:
            pkey = f"{ma}__vs__{mb}"
            splits_out: dict[str, Any] = {}
            for sp in ("val", "test_ood", "virgin_ood"):
                blk = _paired_comparison_block(ma, mb, frac, sp, stage2, virgin, hmax_cache, n_boot, boot_seed)
                if blk is not None:
                    splits_out[sp] = blk
            if splits_out:
                out[fk][pkey] = splits_out
    return out


def build_uncertainty_table(
    uncertainty: dict[tuple[str, float, int], dict[str, Any]],
    flat_cells: dict[str, Any],
    methods_order: tuple[str, ...],
    fracs_order: tuple[float, ...],
) -> dict[str, dict[str, Any]]:
    all_fracs = sorted({_norm_frac(f) for f in fracs_order} | {k[1] for k in uncertainty})
    jepa_order = [m for m in methods_order if m in JEPA_METHODS] + sorted(
        {k[0] for k in uncertainty} - set(methods_order)
    )
    metrics = (
        "spearman_div_err",
        "spearman_reldiv_err",
        "spearman_within_horizon_mean",
        "auroc_div_err_gt_median",
        "auroc_div_err_top_quartile",
        "auroc_ood_vs_id",
        "div_median",
        "err_median",
    )

    out: dict[str, dict[str, Any]] = {}
    for frac in all_fracs:
        fk = _frac_key(frac)
        out[fk] = {}
        for method in jepa_order:
            recs = sorted(
                [r for k, r in uncertainty.items() if k[0] == method and k[1] == frac],
                key=lambda r: r["key"][2],
            )
            if not recs:
                continue
            seeds = [r["key"][2] for r in recs]
            splits_agg: dict[str, Any] = {}
            for sp in ("val", "test_ood", "virgin_ood"):
                sdicts = [(r["data"].get("splits") or {}).get(sp) for r in recs]
                sdicts = [x for x in sdicts if isinstance(x, dict) and int(x.get("n", 0)) > 0]
                if not sdicts:
                    continue
                sp_entry: dict[str, Any] = {
                    "n_seeds": len(sdicts),
                    "n_chains": summarize_values([x.get("n") for x in sdicts]),
                }
                for m in metrics:
                    sv = summarize_values([x.get(m) for x in sdicts])
                    if sv is not None:
                        sp_entry[m] = sv
                splits_agg[sp] = sp_entry

            # OOD-vs-ID latent divergence shift ratios (div_median_ood / div_median_val) per seed
            ood_ratios: list[float] = []
            vir_ratios: list[float] = []
            for r in recs:
                sps = r["data"].get("splits") or {}
                dv = (sps.get("val") or {}).get("div_median")
                do = (sps.get("test_ood") or {}).get("div_median")
                dg = (sps.get("virgin_ood") or {}).get("div_median")
                if _is_finite_num(dv) and float(dv) > 1e-12:
                    if _is_finite_num(do):
                        ood_ratios.append(float(do) / float(dv))
                    if _is_finite_num(dg):
                        vir_ratios.append(float(dg) / float(dv))

            out[fk][method] = {
                "method": method,
                "label_frac": frac,
                "n_seeds": len(recs),
                "seeds": seeds,
                "splits": splits_agg,
                "div_shift_dev_ood_over_val": summarize_values(ood_ratios),
                "div_shift_virgin_over_val": summarize_values(vir_ratios),
            }

            # Mirror into flat_cells for legacy card compatibility
            ckey = f"{method}@{fk}"
            if ckey in flat_cells:
                flat_cells[ckey]["unc_spearman_val"] = (splits_agg.get("val") or {}).get("spearman_div_err")
                flat_cells[ckey]["unc_spearman_dev_ood"] = (splits_agg.get("test_ood") or {}).get("spearman_div_err")
                flat_cells[ckey]["unc_auroc_dev_ood"] = (splits_agg.get("test_ood") or {}).get("auroc_div_err_gt_median")
                flat_cells[ckey]["unc_spearman_virgin"] = (splits_agg.get("virgin_ood") or {}).get("spearman_div_err")

    return out


# ---------------------------------------------------------------------------------------------------- Completeness & Main
def compute_completeness(
    stage2: dict[tuple[str, float, int], dict[str, Any]],
    virgin: dict[tuple[str, float, int], dict[str, Any]],
    uncertainty: dict[tuple[str, float, int], dict[str, Any]],
    ssl_stage1: dict[str, Any] | None,
    methods: tuple[str, ...],
    fracs: tuple[float, ...],
    seeds: tuple[int, ...],
) -> dict[str, Any]:
    exp_s2 = [(m, _norm_frac(f), int(s)) for f in fracs for m in methods for s in seeds]
    exp_u = [(m, _norm_frac(f), int(s)) for f in fracs for m in methods if m in JEPA_METHODS for s in seeds]

    miss_s2 = [_make_tag(*k) for k in exp_s2 if k not in stage2]
    miss_v = [_make_tag(*k) for k in exp_s2 if k not in virgin]
    miss_u = [_make_tag(*k) for k in exp_u if k not in uncertainty]
    ssl_ok = ssl_stage1 is not None and ssl_stage1.get("ssl_backbone_sha256") is not None

    complete = ssl_ok and not miss_s2 and not miss_v and not miss_u
    return {
        "complete": complete,
        "ssl_stage1_present": ssl_ok,
        "expected_stage2": len(exp_s2),
        "found_stage2": sum(1 for k in exp_s2 if k in stage2),
        "total_stage2_discovered": len(stage2),
        "missing_stage2": miss_s2,
        "expected_virgin": len(exp_s2),
        "found_virgin": sum(1 for k in exp_s2 if k in virgin),
        "total_virgin_discovered": len(virgin),
        "missing_virgin": miss_v,
        "expected_uncertainty": len(exp_u),
        "found_uncertainty": sum(1 for k in exp_u if k in uncertainty),
        "total_uncertainty_discovered": len(uncertainty),
        "missing_uncertainty": miss_u,
        "eval_preds_stage2_found": sum(1 for r in stage2.values() if r.get("eval_preds_path") is not None),
        "eval_preds_virgin_found": sum(1 for r in virgin.values() if r.get("eval_preds_path") is not None),
    }


def consolidate_track_c(
    shards: list[Path],
    out_dir: Path,
    ssl_dir: Path | None = None,
    virgin_lock: Path | None = None,
    allow_partial: bool = False,
    prefer_shard_order: bool = False,
    expected_methods: tuple[str, ...] = EXPECTED_METHODS,
    expected_fracs: tuple[float, ...] = EXPECTED_FRACS,
    expected_seeds: tuple[int, ...] = EXPECTED_SEEDS,
    n_boot: int = 10000,
    boot_seed: int = 42,
    unlabeled_summary: Path | None = None,
    virgin_harvest_summary: Path | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    ssl_stage1, shard_ssl_sha = discover_ssl_stage1(shards, ssl_dir)
    disc = discover_shards(shards, prefer_shard_order=prefer_shard_order)
    stage2 = disc["stage2"]
    virgin = disc["virgin"]
    uncertainty = disc["uncertainty"]

    backbone_prov = verify_backbone_provenance(stage2, ssl_stage1, shard_ssl_sha)
    ledger_audit, merged_ledger = audit_and_merge_virgin_ledgers(disc["ledgers"], virgin, virgin_lock)
    dataset_consistency = verify_dataset_consistency(virgin, uncertainty, allow_partial=allow_partial)
    completeness = compute_completeness(
        stage2, virgin, uncertainty, ssl_stage1, expected_methods, expected_fracs, expected_seeds
    )

    if not allow_partial and not completeness["complete"]:
        raise ConsolidationError(
            "Incomplete Track C grid (pass --allow-partial to emit a partial summary): "
            f"ssl_stage1_present={completeness['ssl_stage1_present']}, "
            f"stage2={completeness['found_stage2']}/{completeness['expected_stage2']} "
            f"(missing {len(completeness['missing_stage2'])}), "
            f"virgin={completeness['found_virgin']}/{completeness['expected_virgin']} "
            f"(missing {len(completeness['missing_virgin'])}), "
            f"uncertainty={completeness['found_uncertainty']}/{completeness['expected_uncertainty']} "
            f"(missing {len(completeness['missing_uncertainty'])})"
        )

    # Load per-kernel hmax cache from discovered eval_preds JSONs (only once per file)
    hmax_cache: dict[tuple[str, float, int, str], dict[str, dict[str, Any]]] = {}
    for key, rec in stage2.items():
        ep = rec.get("eval_preds_path")
        if ep is not None and ep.exists():
            for sp in ("val", "test_ood"):
                hm = _extract_hmax_from_eval_preds(ep, sp)
                if hm:
                    hmax_cache[(*key, sp)] = hm
    for key, rec in virgin.items():
        ep = rec.get("eval_preds_path")
        if ep is not None and ep.exists():
            hm = _extract_hmax_from_eval_preds(ep, "virgin_ood")
            if hm:
                hmax_cache[(*key, "virgin_ood")] = hm

    sample_eff, flat_cells = build_sample_efficiency_table(
        stage2, virgin, hmax_cache, expected_methods, expected_fracs
    )
    paired = build_paired_comparisons(
        stage2, virgin, hmax_cache, expected_fracs, n_boot=n_boot, boot_seed=boot_seed
    )
    unc_table = build_uncertainty_table(
        uncertainty, flat_cells, expected_methods, expected_fracs
    )

    # Compact per-run inventory
    all_keys = sorted(set(stage2.keys()) | set(virgin.keys()) | set(uncertainty.keys()), key=lambda k: (k[1], k[0], k[2]))
    runs_inventory: list[dict[str, Any]] = []
    for k in all_keys:
        s2r = stage2.get(k)
        vr = virgin.get(k)
        ur = uncertainty.get(k)
        runs_inventory.append(
            {
                "tag": _make_tag(*k),
                "method": k[0],
                "label_frac": k[1],
                "seed": k[2],
                "stage2_shard": s2r["shard"] if s2r else None,
                "virgin_shard": vr["shard"] if vr else None,
                "uncertainty_shard": ur["shard"] if ur else None,
                "eval_preds_stage2": str(s2r["eval_preds_path"]) if s2r and s2r.get("eval_preds_path") else None,
                "eval_preds_virgin": str(vr["eval_preds_path"]) if vr and vr.get("eval_preds_path") else None,
                "checkpoint_sha256": vr["data"].get("checkpoint_sha256") if vr else None,
                "val_rollout_regret": (s2r["data"].get("val") or {}).get("rollout_regret") if s2r else None,
                "test_ood_rollout_regret": (s2r["data"].get("test_ood") or {}).get("rollout_regret") if s2r else None,
                "test_ood_spearman": (s2r["data"].get("test_ood") or {}).get("spearman") if s2r else None,
                "virgin_ood_rollout_regret": (vr["data"].get("virgin_ood") or {}).get("rollout_regret") if vr else None,
                "virgin_ood_spearman": (vr["data"].get("virgin_ood") or {}).get("spearman") if vr else None,
            }
        )

    unlabeled_meta = _load_json(unlabeled_summary) if unlabeled_summary and unlabeled_summary.exists() else None
    virgin_harvest_meta = _load_json(virgin_harvest_summary) if virgin_harvest_summary and virgin_harvest_summary.exists() else None

    summary = _clean_json(
        {
            "schema": "track_c_consolidated_v1",
            "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "statistic": "median + IQR (q25, q75) and mean + std across seeds",
            "dev_ood": "llama/whisper/moe_synth (test_ood)",
            "virgin_ood": "vit + mamba_ssm (one-shot, ledgered)",
            "expected_grid": {
                "methods": list(expected_methods),
                "label_fracs": [_norm_frac(f) for f in expected_fracs],
                "seeds": [int(s) for s in expected_seeds],
                "n_runs_expected": len(expected_methods) * len(expected_fracs) * len(expected_seeds),
                "n_virgin_expected": len(expected_methods) * len(expected_fracs) * len(expected_seeds),
                "n_uncertainty_expected": sum(1 for m in expected_methods if m in JEPA_METHODS)
                * len(expected_fracs)
                * len(expected_seeds),
            },
            "ssl_stage1": ssl_stage1,
            "backbone_provenance": backbone_prov,
            "virgin_ledger_audit": ledger_audit,
            "dataset_consistency": dataset_consistency,
            "completeness": completeness,
            "sample_efficiency_table": sample_eff,
            "paired_comparisons": paired,
            "uncertainty_table": unc_table,
            "cells": flat_cells,
            "runs": runs_inventory,
            "provenance": {
                "shards": [str(p) for p in shards],
                "ssl_dir": str(ssl_dir) if ssl_dir else None,
                "allow_partial": bool(allow_partial),
                "prefer_shard_order": bool(prefer_shard_order),
                "n_boot": int(n_boot),
                "boot_seed": int(boot_seed),
                "duplicates_identical": disc["duplicates_identical"],
                "conflicts_resolved": disc["conflicts_resolved"],
                "unlabeled_corpus": {
                    "rows": unlabeled_meta.get("dataset_rows") or unlabeled_meta.get("rows_written"),
                    "kernels": unlabeled_meta.get("kernels_done") or unlabeled_meta.get("kernels_selected"),
                    "per_family": (unlabeled_meta.get("selection") or {}).get("per_family"),
                    "rejected": (unlabeled_meta.get("selection") or {}).get("rejected"),
                }
                if unlabeled_meta
                else None,
                "virgin_corpus": {
                    "rows": virgin_harvest_meta.get("dataset_rows") or virgin_harvest_meta.get("rows_written"),
                    "kernels": virgin_harvest_meta.get("kernels_done") or virgin_harvest_meta.get("kernels_selected"),
                    "valid_rows": virgin_harvest_meta.get("valid_rows"),
                    "per_family": virgin_harvest_meta.get("per_family")
                    or (virgin_harvest_meta.get("selection") or {}).get("per_family"),
                }
                if virgin_harvest_meta
                else None,
            },
        }
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "track_c_summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    (out_dir / "virgin_eval_ledger.json").write_text(
        json.dumps(_clean_json(merged_ledger), indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return summary, merged_ledger


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--shards", nargs="+", type=Path, required=True, help="Track C shard directories to merge")
    ap.add_argument("--out", type=Path, required=True, help="Output directory for track_c_summary.json and virgin_eval_ledger.json")
    ap.add_argument("--ssl-dir", type=Path, default=None, help="Optional explicit Stage 1 SSL directory")
    ap.add_argument(
        "--virgin-lock",
        type=Path,
        default=JEPA_LAB / "data" / "track_c_virgin_corpus" / "virgin_ood_lock.json",
        help="Path to virgin_ood_lock.json",
    )
    ap.add_argument("--allow-partial", action="store_true", help="Allow incomplete grid (default exits non-zero if <36/36/27)")
    ap.add_argument(
        "--prefer-shard-order",
        action="store_true",
        help="Resolve non-identical duplicate (method, frac, seed) by keeping the earliest --shards entry (logged)",
    )
    ap.add_argument("--expected-fracs", default="0.1,0.25,1.0", help="Comma-separated expected label fractions")
    ap.add_argument("--expected-seeds", default="42,43,44", help="Comma-separated expected seeds")
    ap.add_argument("--expected-methods", default=",".join(EXPECTED_METHODS), help="Comma-separated expected methods")
    ap.add_argument("--n-boot", type=int, default=10000, help="Paired bootstrap resamples over kernels")
    ap.add_argument("--boot-seed", type=int, default=42, help="Bootstrap RNG seed")
    ap.add_argument(
        "--unlabeled-summary",
        type=Path,
        default=JEPA_LAB / "runs" / "track_c" / "harvest_unlabeled_summary.json",
    )
    ap.add_argument(
        "--virgin-harvest-summary",
        type=Path,
        default=JEPA_LAB / "runs" / "track_c" / "virgin_harvest_summary.json",
    )
    args = ap.parse_args(argv)

    exp_fracs = tuple(_norm_frac(x) for x in args.expected_fracs.split(",") if x.strip())
    exp_seeds = tuple(int(x) for x in args.expected_seeds.split(",") if x.strip())
    exp_methods = tuple(x.strip() for x in args.expected_methods.split(",") if x.strip())

    try:
        summary, _ = consolidate_track_c(
            shards=args.shards,
            out_dir=args.out,
            ssl_dir=args.ssl_dir,
            virgin_lock=args.virgin_lock,
            allow_partial=args.allow_partial,
            prefer_shard_order=args.prefer_shard_order,
            expected_methods=exp_methods,
            expected_fracs=exp_fracs,
            expected_seeds=exp_seeds,
            n_boot=args.n_boot,
            boot_seed=args.boot_seed,
            unlabeled_summary=args.unlabeled_summary,
            virgin_harvest_summary=args.virgin_harvest_summary,
        )
    except ConsolidationError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    comp = summary["completeness"]
    print(
        json.dumps(
            {
                "status": "ok",
                "out": str(args.out),
                "complete": comp["complete"],
                "stage2": f"{comp['found_stage2']}/{comp['expected_stage2']}",
                "virgin": f"{comp['found_virgin']}/{comp['expected_virgin']}",
                "uncertainty": f"{comp['found_uncertainty']}/{comp['expected_uncertainty']}",
                "ssl_backbone_sha256": (summary.get("ssl_stage1") or {}).get("ssl_backbone_sha256"),
                "one_shot_compliant": summary["virgin_ledger_audit"]["one_shot_compliant"],
                "dataset_consistent": summary["dataset_consistency"]["consistent"],
                "virgin_n_rows": summary["dataset_consistency"]["virgin_n_rows"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
