"""Train/evaluate with python -m models.triton_jepa --inputs GPU*/harvest.json --mode logo.
All features are static. Timing fields enter only as supervision, never as encoder inputs.
"""

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from lejepa.multivariate import SlicingUnivariateTest
from lejepa.univariate import EppsPulley
from torch import nn

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from envs.triton_jepa import kernels as K
from envs.triton_jepa.featurize import (
    ACTION_KEYS,
    FACTORS,
    TOKEN_DIM,
    encode_config_action,
    extract_kernel_tokens,
)
from envs.triton_jepa.harvester import validate

A = len(ACTION_KEYS)
WIDTHS = tuple(map(len, FACTORS.values()))


class Encoder(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.token = nn.Linear(TOKEN_DIM, d)
        self.context = nn.Linear(A + 8, d)
        self.blocks = nn.ModuleList(
            nn.TransformerEncoderLayer(
                d,
                6,
                4 * d,
                dropout=0,
                batch_first=True,
                norm_first=True,
                activation="gelu",
            )
            for _ in range(4)
        )
        self.norm = nn.LayerNorm(d)

    def forward(self, t, c, g):
        x = torch.cat([self.context(torch.cat([c, g], -1))[:, None], self.token(t)], 1)
        padding = F.pad(t[:, :, :3].sum(-1) == 0, (1, 0), value=False)
        for block in self.blocks:
            x = block(x, src_key_padding_mask=padding)
        return self.norm(x[:, 0])


def mlp(x, d, out):
    return nn.Sequential(nn.Linear(x, d), nn.GELU(), nn.Linear(d, out))


class TritonJEPA(nn.Module):
    def __init__(self, d=192):
        super().__init__()
        self.encoder = Encoder(d)
        self.predictor = mlp(d + A, 2 * d, d)
        self.inverse = mlp(d * 2, d, sum(WIDTHS))
        self.critic = mlp(d, d, 2)
        self.sigreg = SlicingUnivariateTest(EppsPulley(n_points=17), num_slices=64)

    def forward(self, t, c0, c, g):
        # Encode both endpoints together, without EMA or detached targets.
        z, target = self.encoder(
            torch.cat([t, t]), torch.cat([c0, c]), torch.cat([g, g])
        ).chunk(2)
        pred = z + self.predictor(torch.cat([z, c - c0], -1))
        mu, valid = self.critic(pred).unbind(-1)
        inv = self.inverse(torch.cat([z, target], -1)).split(WIDTHS, -1)
        return {
            "mu": mu,
            "valid": valid,
            "divergence": (pred - target).norm(dim=-1),
            "latent": target,
            "pred": pred,
            "inv": inv,
            "base": z,
        }


class TritonSupervisedMLP(nn.Module):
    outputs = 2

    def __init__(self, d=192):
        super().__init__()
        self.encoder = Encoder(d)
        self.critic = mlp(d, d, self.outputs)

    def forward(self, t, c0, c, g):
        z = self.encoder(t, c, g)
        mu, valid, *lv = self.critic(z).unbind(-1)
        out = {"mu": mu, "valid": valid, "latent": z}
        if lv:
            out["log_var"] = lv[0].clamp(-8, 6)
        return out


class TritonHeteroNLL(TritonSupervisedMLP):
    outputs = 3


def loss(model, out, y, v, factors):
    err = (out["mu"] - y).square()
    if "log_var" in out:
        lv = out["log_var"]
        err = 0.5 * (lv + err * (-lv).exp())
    total = (err * v).sum() / v.sum().clamp_min(1) + F.binary_cross_entropy_with_logits(
        out["valid"], v
    )
    if "inv" in out:
        inv = sum(
            F.cross_entropy(x, factors[:, i]) for i, x in enumerate(out["inv"])
        ) / len(WIDTHS)
        total = (
            total
            + F.mse_loss(out["pred"], out["latent"])
            + 0.1 * inv
            + 0.02 * model.sigreg(torch.cat([out["base"], out["latent"]]))
        )
    return total


class TritonLGBM:
    def fit(self, x, y, v, seed):
        import lightgbm as lgb

        opts = {"verbosity": -1, "num_threads": 1, "min_data_in_leaf": 2, "seed": seed}
        self.reg = lgb.train(
            dict(opts, objective="regression"), lgb.Dataset(x[v > 0], label=y[v > 0])
        )
        self.cls = lgb.train(dict(opts, objective="binary"), lgb.Dataset(x, label=v))
        return self

    def predict(self, x):
        return self.reg.predict(x, num_threads=1), self.cls.predict(
            x, num_threads=1, raw_score=True
        )


MODELS = {
    m.__name__: m
    for m in (TritonJEPA, TritonSupervisedMLP, TritonHeteroNLL, TritonLGBM)
}


def features(rows):
    data = []
    shared = {}
    for r in rows:
        s = r["spec"]
        g = np.asarray(r["gpu_spec"], np.float32)
        c, idx = encode_config_action(r["config"], s, g)
        key = (s["kernel_hash"], tuple(r["gpu_spec"]))
        if key not in shared:
            base, _ = encode_config_action(K.default_config(s), s, g)
            shared[key] = (extract_kernel_tokens(s), base)
        data.append((*shared[key], c, g, list(idx.values())))
    t, b, c, g, f = map(np.asarray, zip(*data))
    return t, np.log1p(b), np.log1p(c), np.log1p(g), f


def fit_scaler(rows):
    if not rows or any(r["spec"]["split"] != "train" for r in rows):
        raise ValueError("train-only fit required")
    _, _, c, g, _ = features(rows)
    x = np.column_stack([c, g])
    return {
        "fit_split": "train",
        "mean": x.mean(0).tolist(),
        "std": x.std(0).clip(0.1).tolist(),
    }


def tensors(rows, scale, device):
    if scale["fit_split"] != "train":
        raise ValueError("unsafe scaler")
    t, b, c, g, f = features(rows)
    mu, std = (np.array(scale[k], np.float32) for k in ("mean", "std"))
    return tuple(
        torch.as_tensor(x, device=device)
        for x in (
            t,
            (b - mu[:A]) / std[:A],
            (c - mu[:A]) / std[:A],
            (g - mu[A:]) / std[A:],
            f,
        )
    )


def table(x):
    return torch.cat([z.flatten(1) for z in x[:4]], -1).cpu().numpy()


def train(name, rows, seed=42, epochs=10, device="cpu"):
    scale = fit_scaler(rows)
    torch.manual_seed(seed)
    model = MODELS[name]()
    x = tensors(rows, scale, device)
    y = torch.tensor(
        [r["log_speedup"] if r["valid"] else 0 for r in rows],
        dtype=torch.float32,
        device=device,
    )
    v = torch.tensor([r["valid"] for r in rows], dtype=torch.float32, device=device)
    if not v.any():
        raise ValueError("no valid training labels")
    if isinstance(model, TritonLGBM):
        model.fit(table(x), y.cpu().numpy(), v.cpu().numpy(), seed)
    else:
        model.to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
        for _ in range(epochs):
            for i in torch.randperm(len(rows), device=device).split(128):
                t, b, c, g, f = (a[i] for a in x)
                opt.zero_grad()
                objective = loss(model, model(t, b, c, g), y[i], v[i], f)
                objective.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
        model.eval()
        if isinstance(model, (TritonJEPA, TritonHeteroNLL)):
            divergence = np.concatenate(
                [
                    predict((model, scale), rows[i : i + 256])["uncertainty"]
                    for i in range(0, len(rows), 256)
                ]
            )
            scale["threshold"] = float(np.quantile(divergence, 0.90))
    return model, scale


@torch.inference_mode()
def predict(bundle, rows, *, ranking_only=False):
    model, scale = bundle
    device = "cpu" if isinstance(model, TritonLGBM) else next(model.parameters()).device
    x = tensors(rows, scale, device)
    if isinstance(model, TritonLGBM):
        mu, logit = model.predict(table(x))
        o = {"mu": torch.tensor(mu), "valid": torch.tensor(logit)}
    else:
        o = model(*x[:4])
    result = {k: o[k] for k in ("mu", "latent", "divergence") if k in o}
    result["score"] = o["mu"] + F.logsigmoid(o["valid"])
    result["valid_prob"] = o["valid"].sigmoid()
    if "inv" in o and not ranking_only:
        result["inv_acc"] = torch.stack(
            [(v.argmax(1) == x[4][:, j]).float() for j, v in enumerate(o["inv"])], 1
        ).mean(1)
    result["uncertainty"] = (
        o["divergence"]
        if "divergence" in o
        else (0.5 * o["log_var"]).exp()
        if "log_var" in o
        else 1 - result["valid_prob"]
    )
    if ranking_only:
        keys = ("score", "mu", "uncertainty")
        packed = torch.stack([result[k] for k in keys]).cpu().numpy()
        return dict(zip(keys, packed, strict=True))
    return {k: v.cpu().numpy() for k, v in result.items()}


def calibrate(pred, indices, observations):
    """Mean residual is an intercept: changes absolute forecasts, not within-kernel order."""
    y = np.asarray(pred)
    return y + (
        np.mean(np.asarray(observations) - y[list(indices)]) if len(indices) else 0.0
    )


def aurc(uncertainty, error):
    order = np.argsort(uncertainty, kind="stable")
    return float(
        np.mean(np.cumsum(np.asarray(error)[order]) / np.arange(1, len(order) + 1))
    )


def effective_rank(z):
    sv = np.linalg.svd(z - z.mean(0), compute_uv=False)
    p = sv[sv > 1e-7]
    p = p / max(p.sum(), 1e-12)
    return float(np.exp(-(p * np.log(p)).sum())) if len(p) else 0.0


def evaluate(bundle, rows):
    pieces = [predict(bundle, rows[i : i + 256]) for i in range(0, len(rows), 256)]
    out = {k: np.concatenate([p[k] for p in pieces]) for k in pieces[0]}
    groups = defaultdict(list)
    metrics = defaultdict(list)
    errors = []
    unc = []
    for i, r in enumerate(rows):
        groups[(tuple(r["gpu_spec"]), r["spec"]["kernel_hash"])].append(i)
    for ids in groups.values():
        ranked = sorted(ids, key=lambda i: -out["score"][i])
        valid = [i for i in ids if rows[i]["valid"]]
        if not valid:
            continue
        truth = {i: rows[i]["log_speedup"] for i in valid}
        best = max(truth.values())
        for k in (1, 2, 4, 8):
            chosen = ranked[:k]
            hits = [truth[i] for i in chosen if i in truth]
            ratio = math.exp(max(hits) - best) if hits else 0.0
            metrics[f"oracle_pct@{k}"].append(100 * ratio)
            metrics[f"regret@{k}"].append(1 - ratio)
            metrics[f"bad_cand_rate@{k}"].append(1 - len(hits) / len(chosen))
        for i in valid:
            errors.append(abs(truth[i] - out["mu"][i]))
            unc.append(out["uncertainty"][i])
        base = next(
            (
                i
                for i in valid
                if rows[i]["config"] == K.default_config(rows[i]["spec"])
            ),
            None,
        )
        top = next((i for i in ranked if i != base), None)
        if base is None or top not in truth:
            continue
        held = [i for i in valid if i not in (base, top)]
        if not held:
            continue
        for shot in range(3):
            anchors = [base, top][:shot]
            y = calibrate(out["mu"], anchors, [truth[i] for i in anchors])
            metrics[f"mae_{shot}shot"].append(
                np.mean([abs(y[i] - truth[i]) for i in held])
            )
    report = {k: float(np.mean(v)) for k, v in metrics.items()}
    report["groups"] = len(groups)
    report["complete_sweeps"] = sum(
        len(ids) == len(K.configs(rows[ids[0]]["spec"])) for ids in groups.values()
    )
    report["calibrated_groups"] = len(metrics.get("mae_2shot", []))
    report["aurc"] = aurc(unc, errors) if errors else None
    if "mae_0shot" in report:
        for shot in (1, 2):
            report[f"delta_{shot}shot"] = (
                report[f"mae_{shot}shot"] - report["mae_0shot"]
            )
    if "inv_acc" in out:
        report["invdyn_accuracy"] = float(out["inv_acc"].mean())
    if "latent" in out:
        report["effective_rank"] = effective_rank(out["latent"])
    return report


def split_hash():
    return K.make_splits(K.make_catalog(), None)["splits_sha256"]


def load_rows(paths):
    catalog = {s["kernel_hash"]: s for s in K.make_catalog()}
    rows = []
    seen = set()
    sha = split_hash()
    for path in paths:
        data = json.loads(path.read_text())
        frozen = json.loads(path.with_name("triton_splits.json").read_text())
        if (
            frozen != K.make_splits(K.make_catalog(), None)
            or data["splits_sha256"] != sha
        ):
            raise ValueError("split mismatch")
        for r in data["rows"]:
            validate(r)
            s = r["spec"]
            h = s["kernel_hash"]
            c = r["config"]
            if catalog.get(h) != s or r["splits_sha256"] != sha:
                raise ValueError("invalid kernel/split")
            if isinstance(c, str):
                continue
            key = (tuple(r["gpu_spec"]), h, K.digest(c))
            if key in seen or c not in K.configs(s):
                raise ValueError("duplicate/unknown transition")
            seen.add(key)
            if r["valid"] and not math.isclose(
                r["log_speedup"],
                math.log(r["default_us"] / r["exec_us_median"]),
                abs_tol=1e-6,
            ):
                raise ValueError("invalid label")
            if not r["drift_rejected"] and r["default_us"]:
                rows.append(r)
    return rows


def save(path, bundle):
    model, scale = bundle
    state = (
        [m.model_to_string() for m in (model.reg, model.cls)]
        if isinstance(model, TritonLGBM)
        else model.state_dict()
    )
    torch.save(
        {
            "name": type(model).__name__,
            "state": state,
            "scale": scale,
            "splits_sha256": split_hash(),
        },
        path,
    )


def load(path, device="cpu"):
    d = torch.load(path, map_location=device, weights_only=True)
    if d["splits_sha256"] != split_hash():
        raise ValueError("checkpoint split mismatch")
    model = MODELS[d["name"]]()
    if isinstance(model, TritonLGBM):
        import lightgbm as lgb

        model.reg, model.cls = (lgb.Booster(model_str=s) for s in d["state"])
    else:
        model.load_state_dict(d["state"])
        model.to(device).eval()
    return model, d["scale"]


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--inputs", nargs="+", type=Path, required=True)
    p.add_argument("--mode", choices=["train", "eval", "logo"], default="train")
    p.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--device", default="cpu")
    p.add_argument("--out", type=Path, default=Path("runs/triton_models"))
    opts = p.parse_args(argv)
    rows = load_rows(opts.inputs)
    opts.out.mkdir(parents=True, exist_ok=True)
    results = []
    devices = sorted({tuple(r["gpu_spec"]) for r in rows})
    if opts.mode == "logo" and len(devices) < 2:
        raise ValueError("LOGO requires distinct GPUs")
    for held in devices if opts.mode == "logo" else [None]:
        fit = [
            r
            for r in rows
            if r["spec"]["split"] == "train" and tuple(r["gpu_spec"]) != held
        ]
        for seed in opts.seeds:
            for name in MODELS:
                path = (
                    opts.out
                    / f"{name}_{seed}{'_' + K.digest(held)[:10] if held else ''}.pt"
                )
                if opts.mode == "eval":
                    bundle = load(path, opts.device)
                else:
                    bundle = train(name, fit, seed, opts.epochs, opts.device)
                    save(path, bundle)
                for split in ("val", "test_ood"):
                    test = [
                        r
                        for r in rows
                        if r["spec"]["split"] == split
                        and (not held or tuple(r["gpu_spec"]) == held)
                    ]
                    if test:
                        results.append(
                            dict(
                                model=name,
                                seed=seed,
                                held_gpu=held,
                                split=split,
                                **evaluate(bundle, test),
                            )
                        )
    text = json.dumps(
        {"splits_sha256": split_hash(), "results": results}, allow_nan=False
    )
    (opts.out / f"{opts.mode}.json").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
