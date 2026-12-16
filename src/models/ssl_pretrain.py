#!/usr/bin/env python3
"""Track C (Worker 6C): pure self-supervised LeJEPA pretraining + label-efficiency fine-tune/probe + latent-uncertainty diagnostic.

  Stage 1  --mode pretrain     L = lambda_pred * L_pred + lambda_sig * SIGReg + lambda_inv * InvDyn        (ZERO critic, ZERO y)
           on unlabeled_traces.lance (harvest_unlabeled_cpu.py; no runtime labels exist in that table). Reuses JepaWorldModel,
           TraceStore, ChainDataset(root_only=True) and KernelGroupBatchSampler; z_0 deduplicated per kernel for SIGReg,
           invdyn_label_smoothing = 0.05. Model selection on a hash-held-out slice of the PRETRAINING kernels (never splits.json
           val/test). Saves <out>/ssl_backbone.pt (+ the graph-summary scaler fit on the SSL-train graphs only).
  Stage 2  --mode probe        frozen SSL encoder + predictor (+ action encoder), trained AB2 critic only      (JEPA_SSL_probe)
           --mode finetune     SSL-initialized E_theta + P_phi fine-tuned with the full AB2 loss (optional --freeze-encoder)
           --mode scratch      --kind jepa: AB2 JEPA from scratch (JEPA_scratch) | --kind supervised: matched B2_AB2 (B2_AB2_scratch)
           all on traces.lance TRAIN split only, subsampled to --label-frac of the train KERNELS (family-stratified, seeded; the
           same subset for every method at a given (frac, seed)); selection on VAL only via models.train.train_torch.
  Stage 3  --mode uncertainty  LeCun latent-uncertainty diagnostic: Spearman / AUROC between ||z_hat_H - E(G_H)||_2 (latent rollout
           divergence) and the critic error |y_hat - y_true| on val / test_ood (/ virgin OOD with --final-virgin-eval).
           --mode evaluate     one-shot virgin-OOD evaluation of a checkpoint (vit + mamba_ssm), guarded by the virgin lock file and
           an append-only ledger (each checkpoint may be evaluated on virgin OOD exactly once).

Leakage guards: unlabeled rows of splits val/test_ood kernels or of families llama/whisper/moe_synth/vit/mamba_ssm abort the run;
the SSL loss never reads `y`/`valid`; label subsets are drawn from the train split only; test_ood / virgin are never used for
selection.  CPU usage: CUDA_VISIBLE_DEVICES="" ... --device cpu.
"""
from __future__ import annotations

import argparse, copy, hashlib, json, math, os, random, sys, time, tomllib, types
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

JEPA_LAB = Path(__file__).resolve().parents[1]
if str(JEPA_LAB) not in sys.path: sys.path.insert(0, str(JEPA_LAB))

from models.dataset import (FeatureScaler, TraceStore, batch_to, load_split_stores, load_splits, make_loader,  # noqa: E402
                            read_lance_rows)
from models.jepa_world_model import JepaConfig, JepaWorldModel, effective_rank, invdyn_loss  # noqa: E402
from models.baselines import auroc, _spearman, write_eval_preds  # noqa: E402
import models.train as T  # noqa: E402

EXCLUDED_FAMILIES = ("llama", "whisper", "moe_synth", "vit", "mamba_ssm")
DEV_OOD_FAMILIES = ("llama", "whisper", "moe_synth")
VIRGIN_FAMILIES = ("vit", "mamba_ssm")
ARCH_KEYS = ("d_model", "z_dim", "layers", "heads", "ffn_mult", "dropout", "d_action", "pred_hidden", "pred_blocks", "head_hidden",
             "sig_num_slices", "sig_n_points")
CONFIGS = {"jepa": JEPA_LAB / "configs" / "phase2_jepa_ablation2.toml", "supervised": JEPA_LAB / "configs" / "phase2_supervised_ab2.toml"}
SSL_DEFAULTS = {"lambda_pred": 1.0, "lambda_sig": 0.05, "lambda_inv": 0.5, "invdyn_label_smoothing": 0.05, "dropout": 0.1}
# v2.1 LeCun causal ablation (2x2 around B2_AB2_scratch / JEPA_scratch; --mode scratch --variant V). Each variant = the matched AB2
# config of its `kind` (CONFIGS) + exactly these param overrides; lambda_sig = 0.015 / sig 1024 slices x EppsPulley(n_points=17) are
# phase2_jepa_ablation2.toml's (= JEPA_scratch / best_jepa_ab2.pt), lambda_inv = 0.15 likewise.
CAUSAL_VARIANTS = {
  "B2_AB2_SIGReg": {"kind": "supervised", "params": {"lambda_sig": 0.015, "sig_num_slices": 1024, "sig_n_points": 17}},
  "JEPA_noInvDyn": {"kind": "jepa", "params": {"lambda_inv": 0.0}},
  "JEPA_noSIGReg": {"kind": "jepa", "params": {"lambda_sig": 0.0}},
}
SM120_GPU_ID = "GPU-09046acc-1f65-978a-ea60-bcc39589ef07"    # the RTX 5060 Ti (sm_120) that produced the 89,986-row AB2 table
SM120_ROWS = 89986


def assert_single_gpu_table(uri, gpu_id: str = SM120_GPU_ID, expect_rows: int | None = SM120_ROWS) -> dict:
  """Cross-GPU leakage guard: the labeled table must hold rows of exactly one gpu_id (== gpu_id) and, if given, exactly expect_rows."""
  import lance, pyarrow.compute as pc
  ds = lance.dataset(str(uri)); n = ds.count_rows()
  if "gpu_id" not in ds.schema.names: raise RuntimeError(f"{uri}: no gpu_id column; cannot prove single-GPU provenance")
  ids = sorted(str(x) for x in pc.unique(ds.to_table(columns=["gpu_id"])["gpu_id"]).to_pylist())
  if ids != [gpu_id]: raise RuntimeError(f"cross-GPU leakage guard: {uri} gpu_ids={ids}, required exactly [{gpu_id}]")
  if expect_rows is not None and n != int(expect_rows): raise RuntimeError(f"cross-GPU leakage guard: {uri} has {n} rows != {expect_rows}")
  return {"lance": str(uri), "rows": n, "gpu_ids": ids}


def _sha_file(p: Path) -> str:
  h = hashlib.sha256()
  with open(p, "rb") as f:
    for ch in iter(lambda: f.read(1 << 20), b""): h.update(ch)
  return h.hexdigest()


def _hash_frac(h: str, salt: str = "ssl-val") -> float:
  return int(hashlib.sha256(f"{salt}:{h}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF


def _jsonl(path: Path):
  f = open(path, "a")
  def log(rec):
    f.write(json.dumps(rec, default=lambda x: None) + "\n"); f.flush(); print(json.dumps(rec, default=lambda x: None), flush=True)
  return log, f


# ================================================================================================================ SSL loss
def ssl_forward_losses(model: JepaWorldModel, batch: dict) -> tuple[torch.Tensor, dict]:
  """Pure SSL LeJEPA objective: lambda_pred * L_pred + lambda_sig * SIGReg(z) + lambda_inv * InvDyn. Never touches y/valid/y_mask
  and never calls the critic head."""
  cfg = model.cfg
  a = batch["actions"]; B, Hm = a["op"].shape
  z0 = model.encoder(batch["g0"])
  zh = torch.stack(model.predictor.rollout(z0, model.action_enc(a)), 1)
  step, nm, pos = batch["step_mask"], batch["next_mask"].view(-1), batch["next_pos"]
  zh_flat = zh.reshape(B * Hm, -1)
  logs: dict = {}
  if batch["gnext"] is not None and pos.numel():
    zt = model.encoder(batch["gnext"])
    zs_true = torch.zeros_like(zh_flat).index_copy(0, pos, zt.to(zh_flat.dtype))
    l_pred = F.mse_loss(zh_flat[pos].float(), zt.float())
    prev = torch.cat([z0[:, None, :], zs_true.view(B, Hm, -1)[:, :-1]], 1).reshape(B * Hm, -1)
    prev_ok = torch.cat([torch.ones(B, 1, dtype=torch.bool, device=nm.device), batch["next_mask"][:, :-1]], 1).reshape(-1)
    sel = nm & prev_ok & step.view(-1)
    fa = {k: v.reshape(-1)[sel] for k, v in a.items()}
    if sel.any(): l_inv, inv_logs = invdyn_loss(model.invdyn(prev[sel], zs_true[sel]), fa, cfg.invdyn_label_smoothing)
    else: l_inv, inv_logs = zh.sum() * 0, {}
    logs.update(inv_logs)
    Zsig = torch.cat([model._z0_sig(z0, batch), zt], 0)
  else:
    l_pred = l_inv = zh.sum() * 0; Zsig = model._z0_sig(z0, batch)
  l_sig = model.sigreg(Zsig.float())
  loss = cfg.lambda_pred * l_pred + cfg.lambda_sig * l_sig + cfg.lambda_inv * l_inv
  f = lambda t: float(t.detach())
  logs.update(loss=f(loss), l_pred=f(l_pred), l_sig=f(l_sig), l_inv=f(l_inv), _z=Zsig.detach())
  return loss, logs


def load_unlabeled_store(uri, splits_path, limit=None) -> tuple[list, dict]:
  """Unlabeled rows -> (ssl_train, ssl_val) stores split by kernel hash. Aborts on any held-out / excluded-family row."""
  sp = load_splits(splits_path)
  heldout = sp["_sets"].get("val", set()) | sp["_sets"].get("test_ood", set())
  rows = read_lance_rows(uri, limit=limit)
  bad_h = sorted({r["kernel_hash"] for r in rows if r["kernel_hash"] in heldout})
  bad_f = sorted({r["model_family"] for r in rows if r.get("model_family") in EXCLUDED_FAMILIES})
  if bad_h or bad_f: raise RuntimeError(f"leakage guard: unlabeled table contains held-out kernels ({len(bad_h)}) / families {bad_f}")
  labeled = sum(1 for r in rows if r.get("valid") or (r.get("log_speedup") is not None and math.isfinite(float(r["log_speedup"]))))
  return rows, {"rows": len(rows), "rows_with_labels_ignored": labeled, "kernels": len({r["kernel_hash"] for r in rows}),
                "families": sorted({r.get("model_family") or "" for r in rows})}


def _split_unlabeled(rows, val_frac: float):
  tr = [r for r in rows if _hash_frac(r["kernel_hash"]) >= val_frac]
  va = [r for r in rows if _hash_frac(r["kernel_hash"]) < val_frac]
  for r in tr + va: r["valid"] = False; r["log_speedup"] = None        # SSL: strip anything label-like (defensive)
  return TraceStore(tr, "ssl_train"), TraceStore(va, "ssl_val")


@torch.no_grad()
def ssl_evaluate(model, store, scaler, device, bs, max_h=4, kgs=4) -> dict:
  model.eval()
  if not store.rows: return {"loss": float("nan")}
  L, comps, Z = [], {"l_pred": [], "l_sig": [], "l_inv": [], "invdyn_op_acc": []}, []
  for b in make_loader(store, scaler, bs, True, max_h=max_h, seed=0, root_only=True, kernel_group_size=kgs):
    b = batch_to(b, device)
    with T._autocast(device): loss, logs = ssl_forward_losses(model, b)
    L.append(float(loss)); Z.append(logs["_z"].float().cpu())
    for k in comps:
      if k in logs and np.isfinite(logs[k]): comps[k].append(float(logs[k]))
  return {"loss": float(np.mean(L)), "effective_rank": effective_rank(torch.cat(Z)[:4096]),
          **{k: (float(np.mean(v)) if v else None) for k, v in comps.items()}}


def mode_pretrain(args) -> dict:
  out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
  torch.manual_seed(args.seed); np.random.seed(args.seed); random.seed(args.seed)
  device = T.pick_device(args.device)
  rows, ustats = load_unlabeled_store(args.unlabeled, args.splits, args.limit)
  st_tr, st_va = _split_unlabeled(rows, args.ssl_val_frac); del rows
  # SSL-train = splits.json TRAIN kernels + unlabeled pretraining families only (val/test/OOD aborted above) -> a train-role fit
  scaler = FeatureScaler.fit(st_tr.train_gsums(), "train")
  params = {**SSL_DEFAULTS, "lambda_val": 0.0, "lambda_critic_true": 0.0, **(args.model_overrides or {})}
  for k in ("lambda_sig", "lambda_inv"):
    if getattr(args, k) is not None: params[k] = getattr(args, k)
  cfg = JepaConfig.from_dict(params)
  model = JepaWorldModel(cfg).to(device)
  kgs = args.kernel_group_size
  loader = make_loader(st_tr, scaler, args.batch_size, True, max_h=4, seed=args.seed, root_only=True, kernel_group_size=kgs)
  decay, no_decay = [], []
  for n, p in model.named_parameters():
    if n.startswith("critic."): p.requires_grad_(False); continue        # critic untouched in SSL (no labels)
    (no_decay if p.ndim < 2 or "emb" in n or "norm" in n or ".ln" in n else decay).append(p)
  opt = torch.optim.AdamW([{"params": decay, "weight_decay": args.weight_decay}, {"params": no_decay, "weight_decay": 0.0}],
                          lr=args.lr, betas=(0.9, 0.95))
  spe = min(len(loader), args.max_steps_per_epoch) if args.max_steps_per_epoch else len(loader)
  total = max(1, args.epochs * spe); warm = int(0.05 * total)
  sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: T.lr_lambda(s, total, warm))
  log, fh = _jsonl(out / "metrics_ssl_pretrain.jsonl")
  log({"event": "start", "mode": "pretrain", "unlabeled": str(args.unlabeled), **ustats, "ssl_train_rows": len(st_tr.rows),
       "ssl_val_rows": len(st_va.rows), "ssl_train_kernels": len({r["kernel_hash"] for r in st_tr.rows}),
       "ssl_val_kernels": len({r["kernel_hash"] for r in st_va.rows}), "cfg": cfg.__dict__, "device": str(device),
       "steps_per_epoch": spe, "param_counts": model.param_counts()})
  best, best_ep, step = float("inf"), -1, 0
  ck = out / "ssl_backbone.pt"
  ssl_meta = {"objective": "lambda_pred*L_pred + lambda_sig*SIGReg + lambda_inv*InvDyn (no critic, no labels)",
              "unlabeled": str(args.unlabeled), "scaler_fit_split": "train (ssl_pretrain_train rows: splits.json train kernels + unlabeled pretrain families)", "ssl_val_frac": args.ssl_val_frac,
              "kernel_group_size": kgs, "seed": args.seed, **ustats}
  for ep in range(args.epochs):
    model.train(); t0 = time.time(); tl = []
    for i, b in enumerate(loader):
      if args.max_steps_per_epoch and i >= args.max_steps_per_epoch: break
      b = batch_to(b, device)
      with T._autocast(device): loss, logs = ssl_forward_losses(model, b)
      opt.zero_grad(set_to_none=True); loss.backward()
      gn = torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
      if torch.isfinite(gn): opt.step()
      sched.step(); step += 1; tl.append(float(loss.detach()))
    va = ssl_evaluate(model, st_va, scaler, device, args.batch_size, kgs=kgs) if st_va.rows else {"loss": float("nan")}
    sel = va["loss"] if np.isfinite(va["loss"]) else float(np.mean(tl))
    log({"epoch": ep, "step": step, "train_loss": float(np.mean(tl)) if tl else None, **{f"sslval_{k}": v for k, v in va.items()},
         "select_value": sel, "epoch_s": round(time.time() - t0, 2)})
    if sel < best:
      best, best_ep = sel, ep
      torch.save({"model": model.state_dict(), "jepa_cfg": cfg.__dict__, "scaler": scaler.state_dict(), "epoch": ep,
                  "ssl": {**ssl_meta, "best_epoch": ep, "best_sslval_loss": sel}}, ck)
  fh.close()
  res = {"mode": "pretrain", "checkpoint": str(ck), "checkpoint_sha256": _sha_file(ck), "best_epoch": best_ep,
         "best_sslval_loss": best, "final_sslval": va, **ustats}
  (out / "ssl_pretrain_summary.json").write_text(json.dumps(res, indent=1, default=str))
  return res


# ================================================================================================================ stage 2
def label_subset(train_hashes: set[str], k2f: dict, frac: float, seed: int) -> set[str]:
  """Family-stratified, seeded subset of TRAIN kernels (ceil(frac * n_family) per family, >= 1)."""
  if frac >= 1.0: return set(train_hashes)
  by: dict[str, list[str]] = {}
  for h in sorted(train_hashes): by.setdefault(k2f.get(h, ""), []).append(h)
  rng = random.Random(f"label-frac:{frac}:{seed}"); out = set()
  for fam in sorted(by):
    hs = by[fam][:]; rng.shuffle(hs); out |= set(hs[:max(1, math.ceil(frac * len(hs)))])
  return out


def _freeze(mod: torch.nn.Module):
  for p in mod.parameters(): p.requires_grad_(False)
  mod.eval(); mod.train = types.MethodType(lambda self, mode=True: self, mod)   # keep frozen parts in eval mode (no dropout)


def method_name(mode: str, kind: str, freeze_encoder: bool = False, variant: str | None = None) -> str:
  if variant: return variant
  if mode == "probe": return "JEPA_SSL_probe"
  if mode == "finetune": return "JEPA_SSL_finetune_frozenenc" if freeze_encoder else "JEPA_SSL_finetune"
  return "JEPA_scratch" if kind == "jepa" else "B2_AB2_scratch"


def mode_labeled(args) -> dict:
  variant = getattr(args, "variant", None)
  if variant and args.mode != "scratch": raise SystemExit("--variant (v2.1 causal ablation) requires --mode scratch")
  kind = "jepa" if args.mode in ("probe", "finetune") else (CAUSAL_VARIANTS[variant]["kind"] if variant else args.kind)
  name = method_name(args.mode, kind, args.freeze_encoder, variant)
  provenance = (assert_single_gpu_table(args.lance, args.require_gpu_id, args.expect_rows)
                if getattr(args, "require_gpu_id", None) else None)
  tag = f"{name}_f{args.label_frac:g}_s{args.seed}"
  out = Path(args.out_dir) / tag; out.mkdir(parents=True, exist_ok=True)
  cfg = T.load_config(args.config or CONFIGS[kind]); cfg = copy.deepcopy(cfg)
  cfg["model"]["name"] = tag
  tc = cfg.setdefault("train", {})
  tc.update(seed=args.seed, monitor_ood=False, gpu_guard=False)
  if args.epochs is not None: tc["epochs"] = args.epochs
  if args.batch_size_override: tc["batch_size"] = args.batch_size_override
  if args.max_steps_per_epoch: tc["max_steps_per_epoch"] = args.max_steps_per_epoch
  params = cfg["model"].setdefault("params", {})
  if variant: params.update(CAUSAL_VARIANTS[variant]["params"]); cfg["model"]["causal_variant"] = variant
  bb = None
  if args.mode in ("probe", "finetune"):
    bb = torch.load(args.backbone, map_location="cpu", weights_only=False)
    for k in ARCH_KEYS:
      if k in bb["jepa_cfg"]: params[k] = bb["jepa_cfg"][k]
    if args.mode == "probe": params["dropout"] = bb["jepa_cfg"].get("dropout", params.get("dropout", 0.0))
  params.update(args.model_overrides or {})
  if bb is not None:   # architecture must equal the backbone's even if overrides were passed
    for k in ARCH_KEYS:
      if k in bb["jepa_cfg"]: params[k] = bb["jepa_cfg"][k]
  dcfg = cfg.get("data", {})
  stores, scaler_full, sp = load_split_stores(args.lance, args.splits, backend_mode=dcfg.get("backend_mode"), limit=args.limit)
  k2f = sp.get("kernel_to_family", {})
  train_hashes = {r["kernel_hash"] for r in stores["train"].rows}
  keep = label_subset(train_hashes, k2f, args.label_frac, args.seed)
  assert keep <= sp["_sets"]["train"], "label subset must come from the train split"
  stores["train"] = TraceStore([r for r in read_lance_rows(args.lance, limit=args.limit, backend_mode=dcfg.get("backend_mode"))
                                if r["kernel_hash"] in keep], "train", k2f) if args.label_frac < 1.0 else stores["train"]
  if bb is not None: scaler = FeatureScaler.from_state(bb["scaler"])          # the backbone's normalization (fit on SSL-train only)
  else: scaler = FeatureScaler.fit(stores["train"].train_gsums(), "train")     # scratch: fit on the labeled train subset only
  device = T.pick_device(args.device)
  torch.manual_seed(args.seed)
  model = T.build_model(cfg)
  init = {"loaded": None}
  if bb is not None:
    missing, unexpected = model.load_state_dict(bb["model"], strict=False)
    init = {"loaded": str(args.backbone), "missing": list(missing), "unexpected": list(unexpected), "backbone_epoch": bb.get("epoch")}
    if args.mode == "probe":
      for m in (model.encoder, model.action_enc, model.predictor, model.invdyn): _freeze(m)
    elif args.freeze_encoder: _freeze(model.encoder)
  ntrain = sum(p.numel() for p in model.parameters() if p.requires_grad)
  orig_build = T.build_model
  T.build_model = lambda _cfg: model                    # reuse train_torch's loop/eval/selection verbatim with our init
  log, fh = _jsonl(out / f"metrics_{tag}.jsonl")
  log({"event": "start", "mode": args.mode, "method": name, "label_frac": args.label_frac, "seed": args.seed,
       "train_kernels": len(keep), "train_kernels_full": len(train_hashes), "rows": {s: len(st.rows) for s, st in stores.items()},
       "scaler_fit_split": scaler.fit_split, "init": init, "trainable_params": ntrain, "device": str(device),
       "variant": variant, "provenance": provenance, "params": params})
  try: res = T.train_torch(cfg, stores, scaler, out, device, log)
  finally: T.build_model = orig_build; fh.close()
  ep = json.loads(Path(res["eval_preds"]).read_text())
  summ = {"method": name, "mode": args.mode, "kind": kind, "label_frac": args.label_frac, "seed": args.seed, "tag": tag,
          "train_kernels": len(keep), "trainable_params": ntrain, "init": init, "checkpoint": res["checkpoint"],
          "eval_preds": res["eval_preds"], "diagnostics": res["diagnostics"]}
  if variant: summ.update(variant=variant, provenance=provenance, params=params)
  for s in ("val", "test_ood"):
    rows = ep["splits"].get(s, {}).get("rows", [])
    summ[s] = {**T.row_metrics(rows), "n_rows": len(rows), "n_kernels": len({r["kernel_hash"] for r in rows}), "per_family": {f: T.row_metrics([r for r in rows if r["model_family"] == f])
                                                    for f in sorted({r["model_family"] for r in rows})}}
  (out / "summary.json").write_text(json.dumps(summ, indent=1, default=str))
  return summ


# ================================================================================================================ stage 3
def load_ckpt_model(path: Path, device):
  ck = torch.load(path, map_location="cpu", weights_only=False)
  if "cfg" in ck: model, cfg = T.build_model(ck["cfg"]), ck["cfg"]
  else: model, cfg = JepaWorldModel(JepaConfig.from_dict(ck["jepa_cfg"])), {"model": {"kind": "jepa", "name": "ssl_backbone"}, "train": {}}
  model.load_state_dict(ck["model"]); model.to(device).eval()
  return model, FeatureScaler.from_state(ck["scaler"]), cfg


@torch.no_grad()
def latent_uncertainty(model, store: TraceStore, scaler, device, bs: int = 64) -> dict:
  """Per root-anchored chain (terminal step h = H-1 with observed G_H and a valid label): divergence ||z_hat_H - E(G_H)||_2 vs critic
  error |y_hat(z_hat_H, z_0) - y_true|. Spearman + AUROC (divergence as a detector of above-median / top-quartile error), plus
  the within-horizon mean Spearman (controls for the trivial 'longer rollout -> larger divergence and error' confound)."""
  model.eval()
  if not isinstance(model, JepaWorldModel) or not store.rows: return {"n": 0}
  D, R, E, H, FAM = [], [], [], [], []
  for b in make_loader(store, scaler, bs, False, max_h=4, root_only=True):
    meta = b["meta"]; b = batch_to(b, device)
    a = b["actions"]; Bn, Hm = a["op"].shape
    z0 = model.encoder(b["g0"]); zh = torch.stack(model.predictor.rollout(z0, model.action_enc(a)), 1).reshape(Bn * Hm, -1)
    if b["gnext"] is None or not b["next_pos"].numel(): continue
    zt = torch.zeros_like(zh).index_copy(0, b["next_pos"], model.encoder(b["gnext"]).to(zh.dtype))
    tp = b["term_pos"]
    ok = b["next_mask"].view(-1)[tp] & b["y_mask"].view(-1)[tp]
    yp, _ = model.critic(zh[tp], z0)
    div = (zh[tp] - zt[tp]).float().norm(dim=-1); rel = div / zt[tp].float().norm(dim=-1).clamp_min(1e-6)
    err = (yp.float() - b["y"].view(-1)[tp].float()).abs()
    for i in torch.nonzero(ok).flatten().tolist():
      D.append(float(div[i])); R.append(float(rel[i])); E.append(float(err[i])); H.append(int(b["H"][i])); FAM.append(meta[i]["model_family"])
  if len(D) < 3: return {"n": len(D)}
  D, R, E, H = map(np.asarray, (D, R, E, H))
  med, q75 = np.median(E), np.quantile(E, 0.75)
  within = [s for h in sorted(set(H.tolist())) if (H == h).sum() >= 3 for s in [_spearman(D[H == h].tolist(), E[H == h].tolist())] if s is not None]
  return {"n": int(len(D)), "spearman_div_err": _spearman(D.tolist(), E.tolist()), "spearman_reldiv_err": _spearman(R.tolist(), E.tolist()),
          "auroc_div_err_gt_median": auroc((E > med).astype(int), D), "auroc_div_err_top_quartile": auroc((E > q75).astype(int), D),
          "spearman_within_horizon_mean": float(np.mean(within)) if within else None,
          "per_horizon": {int(h): {"n": int((H == h).sum()), "div_median": float(np.median(D[H == h])), "err_median": float(np.median(E[H == h])),
                                   "spearman": _spearman(D[H == h].tolist(), E[H == h].tolist())} for h in sorted(set(H.tolist()))},
          "per_family": {f: {"n": int(sum(1 for x in FAM if x == f)),
                             "spearman": _spearman([d for d, x in zip(D, FAM) if x == f], [e for e, x in zip(E, FAM) if x == f])}
                         for f in sorted(set(FAM))},
          "div_median": float(np.median(D)), "err_median": float(med)}


def load_virgin_store(virgin_lance, lock_path) -> TraceStore:
  lock = json.loads(Path(lock_path).read_text())
  allowed = set(lock["kernel_hashes"])
  assert hashlib.sha256("\n".join(sorted(allowed)).encode()).hexdigest() == lock["kernel_hash_sha256"], "virgin lock digest mismatch"
  rows = [r for r in read_lance_rows(virgin_lance) if r["kernel_hash"] in allowed]
  fams = {r.get("model_family") for r in rows}
  assert fams <= set(VIRGIN_FAMILIES), f"virgin store contains non-virgin families {fams}"
  return TraceStore(rows, "virgin_ood")


def _ledger_check(ledger: Path, ck_sha: str, what: str, force: bool):
  led = json.loads(ledger.read_text()) if ledger.exists() else {"entries": []}
  if any(e["checkpoint_sha256"] == ck_sha and e["what"] == what for e in led["entries"]) and not force:
    raise RuntimeError(f"virgin OOD already evaluated for checkpoint {ck_sha[:12]} ({what}); one-shot policy (use --force-reeval to override, logged)")
  return led


def _ledger_add(ledger: Path, led: dict, entry: dict):
  led["entries"].append(entry); ledger.parent.mkdir(parents=True, exist_ok=True); ledger.write_text(json.dumps(led, indent=1))


def mode_uncertainty(args) -> dict:
  device = T.pick_device(args.device)
  model, scaler, cfg = load_ckpt_model(Path(args.checkpoint), device)
  out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
  dcfg = cfg.get("data", {})
  stores, _, _ = load_split_stores(args.lance, args.splits, backend_mode=dcfg.get("backend_mode"), limit=args.limit,
                                   splits_wanted=("train", "val", "test_ood"))
  res = {"mode": "uncertainty", "checkpoint": str(args.checkpoint), "model": cfg["model"].get("name"), "splits": {}}
  for s in [x for x in args.eval_splits.split(",") if x]:
    st = stores[s]
    res["splits"][s] = latent_uncertainty(model, st, scaler, device, args.batch_size)
  if args.final_virgin_eval and args.virgin_lance:
    ck_sha = _sha_file(Path(args.checkpoint)); ledger = Path(args.ledger or (out / "virgin_eval_ledger.json"))
    led = _ledger_check(ledger, ck_sha, "uncertainty", args.force_reeval)
    res["splits"]["virgin_ood"] = latent_uncertainty(model, load_virgin_store(args.virgin_lance, args.virgin_lock), scaler, device, args.batch_size)
    _ledger_add(ledger, led, {"checkpoint": str(args.checkpoint), "checkpoint_sha256": ck_sha, "what": "uncertainty",
                              "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "forced": bool(args.force_reeval)})
  name = cfg["model"].get("name", "model")
  (out / f"uncertainty_{name}.json").write_text(json.dumps(res, indent=1, default=str))
  return res


def mode_evaluate(args) -> dict:
  if not args.final_virgin_eval: raise SystemExit("--mode evaluate on virgin OOD requires --final-virgin-eval (one-shot, ledgered)")
  device = T.pick_device(args.device)
  model, scaler, cfg = load_ckpt_model(Path(args.checkpoint), device)
  out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
  ck_sha = _sha_file(Path(args.checkpoint)); ledger = Path(args.ledger or (out / "virgin_eval_ledger.json"))
  led = _ledger_check(ledger, ck_sha, "evaluate", args.force_reeval)
  st = load_virgin_store(args.virgin_lance, args.virgin_lock)
  tc = cfg.get("train", {}); kind = cfg["model"]["kind"]
  max_h = int(tc.get("max_h", 4)) if kind == "jepa" else 1
  eval_mode = cfg["model"].get("eval_mode", "latent" if kind == "jepa" else "encoder")
  ev = T.evaluate(model, st, scaler, device, args.batch_size, max_h, eval_mode, bool(tc.get("root_only", False)),
                  kernel_group_size=int(tc.get("kernel_group_size", 1)), root_g0_for_h1=bool(tc.get("root_g0_for_h1", False)))
  name = cfg["model"].get("name", "model")
  write_eval_preds(out / f"eval_preds_virgin_{name}.json", name, cfg, {k: ev.get(k) for k in ("effective_rank", "invdyn_op_acc", "invdyn_axis_acc", "valid_auroc")},
                   {"virgin_ood": ev["rows"]})
  res = {"mode": "evaluate", "checkpoint": str(args.checkpoint), "checkpoint_sha256": ck_sha, "model": name,
         "virgin_ood": {**T.row_metrics(ev["rows"]), "per_family": {f: T.row_metrics([r for r in ev["rows"] if r["model_family"] == f])
                                                                   for f in VIRGIN_FAMILIES}, "n_rows": len(ev["rows"]),
                       "n_kernels": len({r["kernel_hash"] for r in ev["rows"]})}}
  _ledger_add(ledger, led, {"checkpoint": str(args.checkpoint), "checkpoint_sha256": ck_sha, "what": "evaluate",
                            "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "forced": bool(args.force_reeval)})
  (out / f"virgin_eval_{name}.json").write_text(json.dumps(res, indent=1, default=str))
  return res


# ================================================================================================================ CLI
def main(argv=None) -> dict:
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument("--mode", required=True, choices=("pretrain", "finetune", "probe", "scratch", "uncertainty", "evaluate"))
  ap.add_argument("--unlabeled", default=str(JEPA_LAB / "data" / "unlabeled_traces.lance"))
  ap.add_argument("--lance", default=str(JEPA_LAB / "data" / "traces.lance"))
  ap.add_argument("--splits", default=str(JEPA_LAB / "data" / "splits.json"))
  ap.add_argument("--out-dir", default=str(JEPA_LAB / "runs" / "track_c"))
  ap.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
  ap.add_argument("--seed", type=int, default=42); ap.add_argument("--limit", type=int, default=None)
  ap.add_argument("--epochs", type=int, default=None); ap.add_argument("--max-steps-per-epoch", type=int, default=0)
  ap.add_argument("--batch-size", type=int, default=64)
  ap.add_argument("--model-overrides", type=json.loads, default=None, help='JSON dict of JepaConfig overrides, e.g. {"d_model":64}')
  # pretrain
  ap.add_argument("--lr", type=float, default=3e-4); ap.add_argument("--weight-decay", type=float, default=0.05)
  ap.add_argument("--lambda-sig", type=float, default=None); ap.add_argument("--lambda-inv", type=float, default=None)
  ap.add_argument("--ssl-val-frac", type=float, default=0.05); ap.add_argument("--kernel-group-size", type=int, default=4)
  # stage 2
  ap.add_argument("--backbone", default=str(JEPA_LAB / "runs" / "track_c" / "ssl_backbone.pt"))
  ap.add_argument("--kind", choices=("jepa", "supervised"), default="jepa"); ap.add_argument("--config", default=None)
  ap.add_argument("--label-frac", type=float, default=1.0); ap.add_argument("--freeze-encoder", action="store_true")
  ap.add_argument("--batch-size-override", type=int, default=0)
  ap.add_argument("--variant", choices=sorted(CAUSAL_VARIANTS), default=None, help="v2.1 causal ablation (with --mode scratch)")
  ap.add_argument("--require-gpu-id", default=None, help=f"abort unless the --lance table holds only this gpu_id (e.g. {SM120_GPU_ID})")
  ap.add_argument("--expect-rows", type=int, default=None, help="with --require-gpu-id: exact row count (sm_120 AB2 table: 89986)")
  # stage 3
  ap.add_argument("--checkpoint", default=None); ap.add_argument("--eval-splits", default="val,test_ood")
  ap.add_argument("--virgin-lance", default=None)
  ap.add_argument("--virgin-lock", default=str(JEPA_LAB / "data" / "track_c_virgin_corpus" / "virgin_ood_lock.json"))
  ap.add_argument("--final-virgin-eval", action="store_true"); ap.add_argument("--force-reeval", action="store_true")
  ap.add_argument("--ledger", default=None)
  args = ap.parse_args(argv)
  if args.epochs is None and args.mode == "pretrain": args.epochs = 30
  if not (0.0 < args.label_frac <= 1.0): raise SystemExit("--label-frac must be in (0, 1]")
  torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
  fn = {"pretrain": mode_pretrain, "finetune": mode_labeled, "probe": mode_labeled, "scratch": mode_labeled,
        "uncertainty": mode_uncertainty, "evaluate": mode_evaluate}[args.mode]
  res = fn(args)
  print(json.dumps({"track_c_result": {k: v for k, v in res.items() if k not in ("splits",)} if isinstance(res, dict) else res}, default=str)[:4000])
  return res


if __name__ == "__main__":
  main()
