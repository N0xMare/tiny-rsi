"""Cold-cache policy comparison; model loading, inputs and common oracles are outside the tuning wall."""

import json
import math
import os
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from scipy.special import ndtr
from scipy.spatial.distance import cdist

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from models import triton_jepa as M

from envs.triton_jepa import harvester as H
from envs.triton_jepa import kernels as K

POLICIES = {
    "exhaustive": (None, 36, 0),
    "TritonHeteroNLL.selective": ("TritonHeteroNLL", 3, 0),
    "torch.default": (None, 1, 0),
    "torch.max-autotune": (None, 1, 0),
    **{f"{name}.k4": (name, 4, 0) for name in M.MODELS if name != "TritonJEPA"},
    **{
        f"JEPA.{label}.{shots}shot": ("TritonJEPA", budget, shots)
        for label, budget in [("k2", 2), ("k4", 4), ("selective", 3)]
        for shots in [0, 2]
    },
}


LEGACY = tuple(POLICIES)
NEW = {
    **{f"random.k{k}": (None, k, 0) for k in (2, 4, 8)},
    **{f"bo.k{k}": (None, k, 0) for k in (4, 8)},
    **{
        f"JEPA.{label}.adaptive2shot": ("TritonJEPA", k, 2)
        for label, k in (("k4", 4), ("k8", 8), ("selective", 4))
    },
}
POLICIES.update(NEW)
PAIRED = ("exhaustive", "JEPA.k4.0shot", "JEPA.k4.2shot", *NEW)


def crossover(method, other):
    """First integer step at which the lower steady-state latency pays for its tuning cost."""
    faster, slower = (
        (method, other)
        if method["exec_us_median"] < other["exec_us_median"]
        else (other, method)
    )
    delta = slower["exec_us_median"] - faster["exec_us_median"]
    if not delta:
        return None
    return {
        "winner": faster["policy"],
        "steps": max(
            0, math.ceil(1000 * (faster["wall_ms"] - slower["wall_ms"]) / delta)
        ),
    }


@contextmanager
def cold_cache():
    # JIT object caches outlive a change of TRITON_CACHE_DIR. Reset both layers.
    with (
        tempfile.TemporaryDirectory() as root,
        patch.dict(
            os.environ,
            TRITON_CACHE_DIR=root + "/triton",
            TORCHINDUCTOR_CACHE_DIR=root + "/inductor",
            TORCHINDUCTOR_FORCE_DISABLE_CACHES="1",
        ),
    ):
        torch.compiler.reset()
        for fn in (K._mm, K._rows, K._attention, K._decode):
            for attr in ("device_caches", "cache"):
                cache = getattr(fn, attr, None)
                if isinstance(cache, dict):
                    cache.clear()
        yield


def choose(scores, uncertainty, k, shots, threshold):
    ids = np.argsort(-np.asarray(scores), kind="stable").tolist()
    if k == 3 and np.max(np.asarray(uncertainty)[ids[:3]]) > threshold:
        k = 8
    if shots:
        ids = [0] + [i for i in ids if i]
    return ids[:k]


def random_indices(s, n, k, seed):
    rng = np.random.default_rng(int(K.digest([seed, s["kernel_hash"]]), 16))
    return rng.permutation(n)[:k].tolist()


def rewards(rows):
    # If default failed, rebase valid trials to the first valid observation.
    times = [r["exec_us_median"] if r["valid"] else None for r in rows]
    base = next((t for t in times if t and 0 < t < math.inf), 1.)
    return np.array([
        math.log(base / t) if t and 0 < t < math.inf else -5. for t in times
    ])


def rbf(x):
    # Median pairwise length scale, independent of timings and invariant to units.
    d2 = cdist(x, x, metric="sqeuclidean")
    nonzero = d2[d2 > 0]
    return np.exp(-0.5 * d2 / (np.median(nonzero) if nonzero.size else 1.))


def condition(kernel, ids, y, ridge):
    cross = kernel[:, ids]
    weights = np.linalg.solve(cross[ids] + ridge * np.eye(len(ids)), cross.T).T
    return weights @ y, np.maximum(0., 1 - (weights * cross).sum(axis=1))


def bo_next(kernel, ids, measured):
    """Unit-variance RBF GP, refit after each new trial; maximize latent EI."""
    if not ids:
        return 0
    remaining = np.setdiff1d(np.arange(len(kernel)), ids)
    if len(ids) == 1:
        return int(remaining[np.argmin(kernel[0, remaining])])
    y = rewards(measured)
    mu, var = condition(kernel, ids, y, 1e-3)
    std = np.sqrt(var)
    gain = mu - y.max()
    z = gain / np.maximum(std, 1e-12)
    ei = gain * ndtr(z) + std * np.exp(-.5 * z**2) / math.sqrt(2 * math.pi)
    return int(remaining[np.argmax(ei[remaining])])


@torch.inference_mode()
def adaptive_prior(bundle, rows):
    # M.predict exposes the target latent, not the predictor's z_hat.
    model, scale = bundle
    x = M.tensors(rows, scale, next(model.parameters()).device)
    out = model(*x[:4])
    score = out["mu"] + torch.nn.functional.logsigmoid(out["valid"])
    return tuple(t.cpu().numpy() for t in (score, out["pred"], out["divergence"]))


def adaptive_threshold(bundle, gpu):
    """Fixed q90 of per-kernel mean uncertainty, no labels or OOD rows."""
    means = []
    for s in K.make_catalog():
        if s["split"] == "val":
            rows = [H.blank(s, c, gpu) for c in K.configs(s)]
            means.append(adaptive_prior(bundle, rows)[2].mean())
    return float(np.quantile(means, 0.90))


def rerank(scores, latent, anchors, measured, k):
    y = rewards(measured)
    delta, _ = condition(rbf(latent), anchors, y - scores[anchors], .05)
    remaining = np.setdiff1d(np.arange(len(scores)), anchors)

    def top(values):
        order = np.argsort(-values[remaining], kind="stable")
        return remaining[order[:k - 2]].tolist()

    before, after = top(scores), top(scores + delta)
    return after, dict(anchors=anchors.copy(), observations=y.tolist(),
                       prior_indices=before, prior_scores=scores.tolist(),
                       residual=delta.tolist(), order_changed=before != after)


def tune(timer, s, args, ref, policy, bundle=None, quick=False, seed=42, tau=None):
    """Returns best verified schedule plus a time breakdown, under the caller's exclusive lock."""
    if s["split"] != "test_ood":
        raise ValueError("live benchmark is OOD only")
    name, k, shots = POLICIES[policy]
    configs = K.configs(s)[: 8 if quick else None]
    adaptive = policy.endswith(".adaptive2shot")
    bo = policy.startswith("bo.")
    calibration = None
    measured = []
    timing = 0.0
    start = H.sync_time()
    if adaptive:
        scores, latent, uncertainty = adaptive_prior(
            bundle, [H.blank(s, c, timer.gpu) for c in configs]
        )
        if ".selective." in policy:
            if tau is None:
                raise ValueError("adaptive selective policy needs a validation threshold")
            k = 8 if uncertainty.mean() > tau else 4
        # Only these anchors are committed before timing: default and best non-default.
        ids = [0, 1 + int(np.argmax(scores[1:]))]
    elif name:
        pred = M.predict(
            bundle, [H.blank(s, c, timer.gpu) for c in configs], ranking_only=True
        )
        ids = choose(
            pred["score"], pred["uncertainty"], k, shots,
            bundle[1].get("threshold", math.inf),
        )
    elif bo:
        x = np.array([H.encode_config_action(c, s, timer.gpu)[0] for c in configs], dtype=float)
        kernel = rbf((x - x.mean(0)) / np.maximum(x.std(0), 1e-12))
        ids = []
    elif policy.startswith("random."):
        ids = random_indices(s, len(configs), k, seed)
    elif policy.startswith("torch."):
        configs = [policy.split(".")[1]]
        ids = [0]
    else:
        ids = list(range(len(configs)))
    inference = (H.sync_time() - start) * 1000 if name or bo else 0.
    for step in range(k if adaptive or bo else len(ids)):
        if bo:
            tick = H.sync_time()
            ids.append(bo_next(kernel, ids, measured))
            inference += (H.sync_time() - tick) * 1000
        row = timer.measure(s, configs[ids[step]], args, ref)
        measured.append(row)
        timing += row.get("timing_ms", 0.0)
        if adaptive and step == 1:
            tick = H.sync_time()
            tail, calibration = rerank(scores, latent, ids, measured, k)
            ids.extend(tail)
            calibration.update(mean_uncertainty=float(uncertainty.mean()))
            if ".selective." in policy:
                calibration.update(tau=float(tau), tau_source="val_mean_uncertainty_q90")
            inference += (H.sync_time() - tick) * 1000
        elif shots and step == 1 and all(r["valid"] for r in measured):
            shifted = M.calibrate(pred["mu"], ids[:2], rewards(measured).tolist())
            calibration = {
                "anchors": ids[:2],
                "residual": float(shifted[0] - pred["mu"][0]),
                "remaining": {
                    i: float(shifted[i])
                    for i in range(len(configs))
                    if i not in ids[:2]
                },
            }
    best = min(
        (r for r in measured if r["valid"]),
        key=lambda r: r["exec_us_median"],
        default=None,
    )
    wall = (H.sync_time() - start) * 1000
    result = {
        "policy": policy,
        "k": len(ids),
        "wall_ms": wall,
        "inference_ms": inference,
        "compile_ms": sum(r["compile_ms"] or 0 for r in measured),
        "timing_ms": timing,
        "calibration": calibration,
        "valid": bool(best),
        "trials": measured,
    }
    if policy in NEW:
        result.update(selected_indices=ids, seed=seed, reranked=adaptive,
                      order_changed=adaptive and calibration["order_changed"])
    if best:
        result.update(
            {key: best[key] for key in ("config", "exec_us_median", "exec_us_iqr")}
        )
    return result


def benchmark(timer, s, bundles, quick, policies=LEGACY, seed=42, tau=None):
    args = K.inputs(s)
    ref = K.reference(s, *args)
    results = {}
    for policy in policies:
        name = POLICIES[policy][0]
        with cold_cache():
            results[policy] = tune(
                timer, s, args, ref, policy, bundles.get(name), quick, seed, tau
            )
    exhaustive = results["exhaustive"]
    for r in results.values():
        if not r["valid"]:
            continue
        if exhaustive["valid"]:
            r.update(
                oracle_pct=100 * exhaustive["exec_us_median"] / r["exec_us_median"],
                wall_speedup=exhaustive["wall_ms"] / r["wall_ms"],
            )
        r["crossovers"] = {
            k: crossover(r, results[k])
            for k in ("exhaustive", "torch.default", "torch.max-autotune")
            if k in results and results[k]["valid"]
        }
    return {"spec": s, "results": results, "quick": quick}


def main(argv=None):
    p = H.parser()
    p.add_argument("--models", type=Path, default=Path("runs/triton_models"))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", type=Path, default=Path("runs/triton_live.jsonl"))
    p.add_argument(
        "--v31-baselines", action="store_true",
        help="fresh paired exhaustive + legacy JEPA k4 + v3.1, no torch.compile",
    )
    opts = p.parse_args(argv)
    policies = PAIRED if opts.v31_baselines else LEGACY
    cat = H.select(opts.quick, opts.max_kernels, True)
    if opts.dry_run:
        plan = H.dry_run(cat, H.detect_gpu_spec(opts.gpu_name))
        # Exercise both sides of the escalation gate without creating any labels.
        budgets = {}
        for policy in policies:
            name, k, shots = POLICIES[policy]
            n = 8 if opts.quick else 36
            if policy == "JEPA.selective.adaptive2shot":
                budgets[policy] = [4, 8]
            elif name:
                paths = [
                    choose(np.arange(n), np.full(n, u), k, shots, 0.5)
                    for u in (0.0, 1.0)
                ]
                if any(
                    len(set(ids)) != len(ids) or (shots and ids[0] != 0)
                    for ids in paths
                ):
                    raise ValueError("invalid policy plan")
                budgets[policy] = sorted(set(map(len, paths)))
            else:
                budgets[policy] = [min(n, k)]
        return print(json.dumps(dict(plan, policies=list(policies), budgets=budgets)))
    if opts.v31_baselines and (
        os.getenv("GPU_GUARD_ALLOW_NO_PERSIST") == "1" or os.getenv("GPU_GUARD_ALLOW_NAMES")
    ):
        p.error("strict GPU guard required for v3.1")
    with H.guarded(opts.device) as guard:
        timer = H.Timer(guard, H.detect_gpu_spec(), opts.repeats)
        bundles = {
            n: M.load(opts.models / f"{n}_{opts.seed}.pt", "cuda") for n in M.MODELS
            if not opts.v31_baselines or n == "TritonJEPA"
        }
        tau = adaptive_threshold(bundles["TritonJEPA"], timer.gpu) if opts.v31_baselines else None
        opts.out.parent.mkdir(exist_ok=True, parents=True)
        with opts.out.open("w") as fp:
            for s in cat:
                print(
                    json.dumps(
                        benchmark(timer, s, bundles, opts.quick, policies, opts.seed, tau),
                        allow_nan=False
                    ),
                    file=fp,
                    flush=True,
                )


if __name__ == "__main__":
    main()
