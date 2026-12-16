"""v2.1 H1-Causal CPU-only tests: 2x2 LeCun causal ablation (B2_AB2_SIGReg / JEPA_noInvDyn / JEPA_noSIGReg) + Colab worker.
GPU-free by construction (CUDA_VISIBLE_DEVICES="" here and in every child, --device cpu). Synthetic graphs/rows only (no traces).

  CUDA_VISIBLE_DEVICES="" src/.venv/bin/pytest -q src/tests/test_v21_causal_cpu.py
"""
from __future__ import annotations

import base64, copy, re, hashlib, importlib.util, json, math, os, random, subprocess, sys, tarfile, zlib
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
import pytest
import torch

JL = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(JL)); sys.path.insert(0, str(JL / "envs" / "tinygrad_rsi"))
torch.set_num_threads(2)
PY = sys.executable
ENV = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="2")
WORKER = JL / "scripts" / "colab_v21_causal_worker.py"
GPU = "GPU-09046acc-1f65-978a-ea60-bcc39589ef07"
BUCKET = os.environ.get("TINY_RSI_HF_BUCKET", "hf://buckets/your-org/tiny-rsi-traces")   # same resolution as the worker

from models import train as T  # noqa: E402
from models import ssl_pretrain as SP  # noqa: E402
from models.baselines import SupervisedGraphBaseline, validate_eval_preds  # noqa: E402
from models.dataset import FeatureScaler, TraceStore, batch_to, make_loader  # noqa: E402
from models.jepa_world_model import JepaWorldModel  # noqa: E402

_spec = importlib.util.spec_from_file_location("colab_v21_causal_worker", WORKER)
W = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(W)

SMALL = {"d_model": 32, "z_dim": 32, "layers": 4, "heads": 2, "ffn_mult": 2, "d_action": 16, "pred_hidden": 64, "head_hidden": 32,
         "dropout": 0.0}
TINY_CLI = json.dumps({**SMALL, "layers": 1, "sig_num_slices": 64})
VARIANTS = ("B2_AB2_SIGReg", "JEPA_noInvDyn", "JEPA_noSIGReg")


# ================================================================================================================ synthetic data
OPS = [("TC", 1), ("SPLIT", 2), ("PADTO", 3), ("SWAP", 4)]


def _graph(rng: random.Random, n: int, applied_len: int) -> bytes:
  names = ["LOAD", "ADD", "MUL", "STORE", "RANGE", "REDUCE", "CONST", "WMMA"]
  nodes = [{"op_id": rng.randint(7, 72), "op": rng.choice(names), "dtype": rng.choice(["f32", "f16", "i32", "bf16"]),
            "access_kind": rng.randint(0, 3), "axis_type": rng.randint(0, 8), "itemsize": rng.choice([2, 4]), "is_reduce": rng.random() < 0.2,
            "log2_axis_len": rng.uniform(0, 10), "stride_contiguous": rng.random() < 0.5, "stride_pow2": rng.random() < 0.5,
            "stride_coalesced": rng.random() < 0.5} for _ in range(n)]
  src = list(range(n - 1)) + [rng.randrange(n) for _ in range(n // 2)]
  dst = list(range(1, n)) + [rng.randrange(n) for _ in range(n // 2)]
  shape = [rng.choice([16, 32, 64, 128]) for _ in range(3)]
  gf = {"full_shape": shape, "axis_types": [rng.choice([2, 3, 6, 7]) for _ in shape], "reduce_mask": [False, False, True],
        "num_uops": n, "num_bufs": 3, "num_reduce_ops": 1, "est_reg_pressure": rng.uniform(1, 64), "applied_opts_len": applied_len}
  g = {"nodes": nodes, "edges": {"src": src, "dst": dst, "slot": [rng.randint(0, 3) for _ in src]}, "graph_features": gf}
  return zlib.compress(json.dumps(g).encode())


def _action(rng, op):
  name, enum = op
  return {"op_enum": enum, "op_name": name, "axis_idx": rng.randint(0, 3), "axis_type": rng.randint(0, 8), "is_reduce": rng.random() < 0.3,
          "split_target_axis_type": rng.randint(-1, 8) if enum == 2 else -1, "split_top": enum == 2 and rng.random() < 0.5,
          "log_arg": float(rng.choice([1, 2, 3]))}


def synth_rows(n_kernels=8, seed=0, family="resnet", gpu_ids=(GPU,), prefix="k"):
  """Per kernel: root G_0, 4 step-0 children, 3 step-1 grandchildren under child 0 and 2 step-2 under its first grandchild
  (chains up to H=3; kernel groups of >= 4 siblings). Some rows invalid. Pure synthetic canonical graph blobs."""
  rng = random.Random(seed); rows = []
  for k in range(n_kernels):
    kh = hashlib.sha256(f"{prefix}{seed}:{k}".encode()).hexdigest()
    heur = rng.uniform(10, 100); gpu_id = gpu_ids[k % len(gpu_ids)]
    def add(step, applied, gt, gt1):
      valid = rng.random() > 0.15
      rows.append({"transition_id": f"{kh[:8]}-{len(rows)}", "kernel_hash": kh, "model_family": family, "backend_mode": "cuda_nvrtc",
                   "gpu_id": gpu_id, "step": step, "gpu_spec": [12.0, 8.0, 36.0, 448.0, 2.6, 16.0, 32.0, 99.0],
                   "uop_graph_t": gt, "uop_graph_t1": gt1, "opt_action": applied[-1][0],
                   "applied_opts_json": json.dumps([{"replay": rp} for _, rp in applied]), "valid": valid,
                   "log_speedup": rng.uniform(-1, 1) if valid else None, "heuristic_us": heur,
                   "exec_us_median": heur / math.exp(0.1) if valid else None, "num_err_max": 0.0})
    g0 = _graph(rng, rng.randint(6, 14), 0)
    kids = []
    for i in range(4):
      a = _action(rng, OPS[i]); rp = [a["op_name"], a["axis_idx"], i]
      g1 = _graph(rng, rng.randint(6, 14), 1); add(0, [(a, rp)], g0, g1); kids.append(((a, rp), g1))
    (a0, g1) = kids[0]; grand = []
    for j in range(3):
      b = _action(rng, OPS[(j + 1) % 4]); rp = [b["op_name"], b["axis_idx"], 10 + j]
      g2 = _graph(rng, rng.randint(6, 14), 2); add(1, [a0, (b, rp)], g1, g2); grand.append(((b, rp), g2))
    (b0, g2) = grand[0]
    for m in range(2):
      c = _action(rng, OPS[m]); rp = [c["op_name"], c["axis_idx"], 20 + m]
      add(2, [a0, b0, (c, rp)], g2, _graph(rng, rng.randint(6, 14), 3))
  return rows


def write_lance(rows, path):
  import lance, pyarrow as pa
  lance.write_dataset(pa.Table.from_pylist(rows), str(path), mode="overwrite")
  return path


def write_splits(rows_by_split: dict, path):
  sp = {s: sorted({r["kernel_hash"] for r in rs}) for s, rs in rows_by_split.items()}
  k2f = {r["kernel_hash"]: r["model_family"] for rs in rows_by_split.values() for r in rs}
  Path(path).write_text(json.dumps({"version": "splits-v1", "seed": 0, "family_roles": {}, "splits": sp,
                                    "counts": {s: len(v) for s, v in sp.items()}, "kernel_to_family": k2f}))
  return path


def variant_cfg(variant: str, small: bool = True, **train) -> dict:
  """Exactly mode_labeled's config construction for --mode scratch --variant V (+ optional small-arch test override)."""
  v = SP.CAUSAL_VARIANTS[variant]
  cfg = copy.deepcopy(T.load_config(SP.CONFIGS[v["kind"]]))
  cfg["model"]["name"] = variant
  p = cfg["model"]["params"]; p.update(v["params"])
  if small: p.update({k: x for k, x in SMALL.items() if v["kind"] == "jepa" or k not in ("d_action", "pred_hidden")})
  cfg["train"].update(monitor_ood=False, gpu_guard=False, **train)
  return cfg


@pytest.fixture(scope="module")
def stores():
  tr, va, te = synth_rows(8, 1), synth_rows(4, 2), synth_rows(4, 3, family="llama")
  st = {"train": TraceStore(tr, "train"), "val": TraceStore(va, "val"), "test_ood": TraceStore(te, "test_ood")}
  return st, FeatureScaler.fit(st["train"].train_gsums(), "train")


def _batch(variant, stores_, cfg):
  st, sc = stores_
  tc = cfg["train"]; kind = cfg["model"]["kind"]
  ld = make_loader(st["train"], sc, 32, True, max_h=int(tc["max_h"]) if kind == "jepa" else 1, horizons=None if kind == "jepa" else [1],
                   seed=0, root_only=bool(tc.get("root_only", False)), kernel_group_size=int(tc["kernel_group_size"]),
                   root_g0_for_h1=bool(tc.get("root_g0_for_h1", False)))
  return batch_to(next(iter(ld)), torch.device("cpu"))


def _loss_and_grads(model, batch, step=0):
  model.zero_grad(set_to_none=True)
  model.sigreg.global_step.fill_(step)                     # identical random slices across compared forwards
  loss, logs = model.forward_losses(batch); loss.backward()
  g = {n: (p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p)) for n, p in model.named_parameters()}
  return loss.detach(), logs, g


# ================================================================================================================ configs
def test_variant_configs_match_ab2_exactly():
  jab2 = T.load_config(JL / "configs" / "phase2_jepa_ablation2.toml"); sab2 = T.load_config(JL / "configs" / "phase2_supervised_ab2.toml")
  jp, spp = jab2["model"]["params"], sab2["model"]["params"]
  assert (jp["lambda_sig"], jp["lambda_inv"], jp["sig_num_slices"], jp["sig_n_points"]) == (0.015, 0.15, 1024, 17)
  for v in VARIANTS:
    cfg = variant_cfg(v, small=False); p, tc = cfg["model"]["params"], cfg["train"]
    base = jab2 if SP.CAUSAL_VARIANTS[v]["kind"] == "jepa" else sab2
    assert cfg["model"]["kind"] == base["model"]["kind"]
    for k in ("layers", "d_model", "z_dim", "heads", "ffn_mult", "dropout", "head_hidden"): assert p[k] == jp[k] == spp[k]
    assert p["layers"] == 4 and p["d_model"] == 256
    for k in ("epochs", "batch_size", "lr", "weight_decay", "warmup_frac", "grad_clip", "kernel_group_size", "seed", "select_metric"):
      assert tc[k] == base["train"][k]
    assert (tc["epochs"], tc["batch_size"], tc["lr"], tc["select_metric"]) == (40, 64, 3e-4, "val_critic_rank")
    changed = {k for k in p if base["model"]["params"].get(k) != p[k]}
    assert changed and changed <= set(SP.CAUSAL_VARIANTS[v]["params"])            # exactly one causal factor differs from AB2
  b = variant_cfg("B2_AB2_SIGReg", small=False)["model"]["params"]
  assert (b["lambda_sig"], b["sig_num_slices"], b["sig_n_points"]) == (jp["lambda_sig"], 1024, 17)
  assert b["lambda_rank"] == spp["lambda_rank"] and b["valid_neg_weight"] == spp["valid_neg_weight"]
  ni, ns = variant_cfg("JEPA_noInvDyn", small=False)["model"]["params"], variant_cfg("JEPA_noSIGReg", small=False)["model"]["params"]
  assert (ni["lambda_inv"], ni["lambda_sig"]) == (0.0, jp["lambda_sig"]) and (ns["lambda_sig"], ns["lambda_inv"]) == (0.0, jp["lambda_inv"])
  # worker plan + manifest constants agree with the trainer's
  assert W.AB2["jepa"]["lambda_sig"] == jp["lambda_sig"] and W.AB2["jepa"]["lambda_inv"] == jp["lambda_inv"]
  assert W.SM120_GPU_ID == SP.SM120_GPU_ID and W.SM120_ROWS == SP.SM120_ROWS == 89986


def test_full_size_models_architecture():
  from lejepa.univariate import EppsPulley
  m = T.build_model(variant_cfg("B2_AB2_SIGReg", small=False))
  ref = T.build_model(T.load_config(JL / "configs" / "phase2_supervised_ab2.toml"))
  assert isinstance(m, T.SupervisedSigRegBaseline) and isinstance(m, SupervisedGraphBaseline) and type(ref) is SupervisedGraphBaseline
  assert not any(hasattr(m, a) for a in ("predictor", "invdyn", "action_enc"))
  assert m.param_counts()["encoder"] == ref.param_counts()["encoder"] and m.param_counts()["critic"] == ref.param_counts()["critic"]
  assert m.lambda_sig == 0.015 and m.sigreg.num_slices == 1024 and isinstance(m.sigreg.univariate_test, EppsPulley)
  assert m.sigreg.univariate_test.n_points == 17 and len(m.encoder.layers) == 4
  for v in ("JEPA_noInvDyn", "JEPA_noSIGReg"):
    j = T.build_model(variant_cfg(v, small=False))
    assert type(j) is JepaWorldModel and j.param_counts()["total"] == 6918819     # == JEPA_scratch_f1 (runs/track_c/g4_f100)


# ================================================================================================================ forward / loss / backward
def test_b2_sigreg_forward_loss_backward(stores):
  cfg = variant_cfg("B2_AB2_SIGReg"); torch.manual_seed(0)
  m = T.build_model(cfg); b = _batch("B2_AB2_SIGReg", stores, cfg)
  assert b["step_mask"].shape[1] == 1 and int(b["kernel_group_size"]) == 4
  loss, logs, g = _loss_and_grads(m, b)
  assert logs["l_sig"] > 0 and m.lambda_sig * logs["l_sig"] > 0 and "l_inv" not in logs and "l_pred" not in logs
  assert torch.isfinite(loss) and logs["l_rank"] >= 0
  # loss == B2_AB2 loss (same weights, same batch) + lambda_sig * SIGReg
  ref = SupervisedGraphBaseline(**{k: cfg["model"]["params"][k] for k in ("d_model", "z_dim", "layers", "heads", "ffn_mult", "dropout",
                                                                           "head_hidden", "huber_delta", "valid_neg_weight", "lambda_rank")})
  ref.load_state_dict({k: v for k, v in m.state_dict().items() if not k.startswith("sigreg.")})
  l_ref, _ = ref.forward_losses(b)
  assert math.isclose(float(loss), float(l_ref.detach()) + 0.015 * logs["l_sig"], rel_tol=1e-5, abs_tol=1e-6)
  enc = sum(float(x.abs().sum()) for n, x in g.items() if n.startswith("encoder."))
  assert enc > 0 and all(torch.isfinite(x).all() for x in g.values())
  # Z for SIGReg = per-kernel-deduped E(G_0) + E(G_{t+1}); the SIGReg gradient reaches the encoder
  _, _, g2 = _loss_and_grads(m, b, step=0)
  m.lambda_sig = 0.0; _, _, g3 = _loss_and_grads(m, b, step=0); m.lambda_sig = 0.015
  assert any(not torch.allclose(g2[n], g3[n]) for n in g2 if n.startswith("encoder."))
  assert logs["_z"].shape[0] == int(b["root_g0_first_idx"].numel()) + int(b["next_pos"].numel())
  opt = torch.optim.AdamW(m.parameters(), lr=1e-3); before = {k: v.clone() for k, v in m.state_dict().items()}
  _loss_and_grads(m, b); opt.step()
  assert any(not torch.equal(before[k], v) for k, v in m.state_dict().items() if k.startswith("encoder."))


def test_jepa_noinvdyn_invdyn_contributes_exactly_zero(stores):
  cfg = variant_cfg("JEPA_noInvDyn"); torch.manual_seed(0)
  m = T.build_model(cfg); b = _batch("JEPA_noInvDyn", stores, cfg)
  assert m.cfg.lambda_inv == 0.0 and m.cfg.lambda_sig == 0.015
  l1, logs, g1 = _loss_and_grads(m, b)
  assert torch.isfinite(l1) and m.cfg.lambda_inv * logs["l_inv"] == 0.0 and logs["l_sig"] > 0
  assert all(float(x.abs().sum()) == 0.0 for n, x in g1.items() if n.startswith("invdyn."))       # head receives no signal
  with torch.no_grad():                                                                           # perturb InvDyn: nothing moves
    for p in m.invdyn.parameters(): p.add_(torch.randn_like(p))
  l2, _, g2 = _loss_and_grads(m, b)
  assert torch.equal(l1, l2) and all(torch.allclose(g1[n], g2[n], atol=1e-7) for n in g1 if not n.startswith("invdyn."))
  l3, _, _ = _loss_and_grads(m, b, step=7)                                                        # SIGReg still active
  assert not torch.equal(l1, l3)
  assert sum(float(x.abs().sum()) for n, x in g1.items() if n.startswith(("encoder.", "predictor."))) > 0


def test_jepa_nosigreg_sigreg_contributes_exactly_zero(stores):
  cfg = variant_cfg("JEPA_noSIGReg"); torch.manual_seed(0)
  m = T.build_model(cfg); b = _batch("JEPA_noSIGReg", stores, cfg)
  assert m.cfg.lambda_sig == 0.0 and m.cfg.lambda_inv == 0.15
  l1, logs, g1 = _loss_and_grads(m, b, step=0)
  assert m.cfg.lambda_sig * logs["l_sig"] == 0.0 and math.isfinite(logs["l_sig"])                  # raw stat logged as diagnostic
  assert logs["l_inv"] > 0 and m.cfg.lambda_inv * logs["l_inv"] > 0
  assert sum(float(x.abs().sum()) for n, x in g1.items() if n.startswith("invdyn.")) > 0          # InvDyn active
  l2, _, g2 = _loss_and_grads(m, b, step=12345)                                                   # different SIGReg slices
  assert torch.equal(l1, l2) and all(torch.allclose(g1[n], g2[n], atol=1e-7) for n in g1)
  # control: the full AB2 JEPA (lambda_sig = 0.015) does depend on the SIGReg slices
  full = T.build_model(variant_cfg("JEPA_noInvDyn") | {"model": {**cfg["model"], "params": {**cfg["model"]["params"], "lambda_sig": 0.015}}})
  full.load_state_dict(m.state_dict())
  a, _, _ = _loss_and_grads(full, b, step=0); c, _, _ = _loss_and_grads(full, b, step=12345)
  assert not torch.equal(a, c)
  # collapse-safety: a non-finite raw SIGReg statistic cannot poison the loss of the no-SIGReg variant
  m.sigreg.univariate_test.register_forward_hook(lambda mod, args, out: out * float("nan"))
  l4, logs4, _ = _loss_and_grads(m, b)
  assert torch.isfinite(l4)


def test_effective_rank_logged_in_training_diagnostics(stores, tmp_path):
  st, sc = stores; recs = []
  for v in VARIANTS:
    cfg = variant_cfg(v, epochs=1, max_steps_per_epoch=2)
    (tmp_path / v).mkdir()
    res = T.train_torch(cfg, st, sc, tmp_path / v, torch.device("cpu"), recs.append)
    d = json.loads(Path(res["eval_preds"]).read_text()); validate_eval_preds(d)
    assert d["diagnostics"]["effective_rank"] > 0 and d["diagnostics"]["select_metric"] == "val_critic_rank"
    ep = [r for r in recs if "epoch" in r][-1]
    assert ep["effective_rank"] > 0 and ep["val_l_sig"] is not None and ep["val_l_sig"] > 0
    if v == "B2_AB2_SIGReg": assert ep["val_l_inv"] is None and ep["val_l_pred"] is None and d["diagnostics"]["invdyn_op_acc"] is None
    else: assert ep["val_l_pred"] is not None and ep["val_l_inv"] is not None


# ================================================================================================================ checkpoints + jepa_search
class MockBackend:
  """CPU stand-in for the tinygrad helper (same protocol as test_models_cpu.MockBackend), over synthetic rows of one kernel."""
  def __init__(self, rows, kh):
    self.rows = [r for r in rows if r["kernel_hash"] == kh]; self.kh = kh; self.timed = []; self.heur = self.rows[0]["heuristic_us"]
    self.by_seq = {json.dumps([a["replay"] for a in json.loads(r["applied_opts_json"])]): ([a["replay"] for a in json.loads(r["applied_opts_json"])], r)
                   for r in self.rows}
  def load(self, kh):
    base = next(r for r in self.rows if r["step"] == 0); b64 = base64.b64encode(base["uop_graph_t"]).decode()
    return {"kernel_hash": kh, "model_family": base["model_family"], "gpu_spec": base["gpu_spec"], "heuristic_us": self.heur,
            "base_graph": b64, "heur_graph": b64, "heur_opts": []}
  def expand(self, kh, prefix, with_graphs=True):
    return [{"replay": rep, "action": r["opt_action"], "graph": base64.b64encode(r["uop_graph_t1"]).decode() if with_graphs else None}
            for rep, r in self.by_seq.values() if len(rep) == len(prefix) + 1 and json.dumps(rep[:-1]) == json.dumps(prefix)]
  def validate(self, kh, seqs, with_graphs=False): return [{"ok": json.dumps(q) in self.by_seq} for q in seqs]
  def time(self, kh, seqs):
    out = []
    for q in seqs:
      self.timed.append(q); r = self.by_seq[json.dumps(q)][1]; ok = bool(r["valid"])
      out.append({"replay": q, "valid": ok, "us": self.heur / math.exp(r["log_speedup"]) if ok else None, "num_err": 0.0, "reason": ""})
    return out
  def beam4(self, kh):
    ok = [self.heur / math.exp(r["log_speedup"]) for _, r in self.by_seq.values() if r["valid"]]
    return {"wall_s": 10.0, "us": min(ok), "valid": True, "num_err": 0.0, "reason": ""}


@pytest.mark.parametrize("variant", VARIANTS)
def test_checkpoint_roundtrip_and_jepa_search_modes(variant, stores, tmp_path):
  import jepa_search as JS
  st, sc = stores
  cfg = variant_cfg(variant, epochs=1, max_steps_per_epoch=2)
  res = T.train_torch(cfg, st, sc, tmp_path, torch.device("cpu"), lambda r: None)
  ck = Path(res["checkpoint"]); assert ck.name == f"best_{variant}.pt"
  raw = torch.load(ck, map_location="cpu", weights_only=False)
  assert set(raw) == {"model", "cfg", "scaler", "epoch"} and raw["cfg"]["model"]["kind"] == SP.CAUSAL_VARIANTS[variant]["kind"]
  m, scaler, cfg2 = JS.load_checkpoint(ck)                                   # strict state_dict load (jepa_search's own loader)
  m2, _, _ = SP.load_ckpt_model(ck, torch.device("cpu"))
  for k, v in raw["model"].items(): assert torch.equal(m.state_dict()[k], v) and torch.equal(m2.state_dict()[k], v)
  rows = synth_rows(1, 9); kh = rows[0]["kernel_hash"]
  modes = ["encoder_score"] + (["latent_rollout"] if SP.CAUSAL_VARIANTS[variant]["kind"] == "jepa" else [])
  if variant == "B2_AB2_SIGReg":
    assert isinstance(m, T.SupervisedSigRegBaseline) and not hasattr(m, "predictor")
    with pytest.raises(ValueError): JS.JepaBeamSearcher(m, scaler, MockBackend(rows, kh), mode="latent_rollout")
  else: assert type(m) is JepaWorldModel and m.cfg.lambda_sig == cfg["model"]["params"]["lambda_sig"]
  for mode in modes:
    be = MockBackend(rows, kh)
    s = JS.JepaBeamSearcher(m, scaler, be, mode=mode, top_k=2, horizon=2, beam_width=2, calibrate=False)
    out = JS.run_search(s, [kh], JS.default_method(m, mode, 2, False), tmp_path / f"search_{mode}.json")
    assert not out.get("errors"), out.get("errors")
    kr = out["kernels"][0]; assert 1 <= kr["num_compiled"] <= 2 and kr["num_compiled"] == len(be.timed)


# ================================================================================================================ CLI: ssl_pretrain --variant + guards
@pytest.fixture(scope="module")
def cli_data(tmp_path_factory):
  d = tmp_path_factory.mktemp("cli")
  tr, va, te = synth_rows(6, 11), synth_rows(2, 12), synth_rows(2, 13, family="llama")
  allrows = tr + va + te
  good = write_lance(allrows, d / "sm120.lance")
  bad_rows = [dict(r, gpu_id="GPU-a88f4406-331e-47b1-85b3-5d4b68780265") if i % 7 == 0 else r for i, r in enumerate(allrows)]
  bad = write_lance(bad_rows, d / "mixed.lance")
  splits = write_splits({"train": tr, "val": va, "test_ood": te}, d / "splits.json")
  vrows = synth_rows(2, 14, family="vit", prefix="v") + synth_rows(1, 15, family="mamba_ssm", prefix="v")
  vl = write_lance(vrows, d / "virgin.lance")
  hs = sorted({r["kernel_hash"] for r in vrows})
  lock = d / "lock.json"
  lock.write_text(json.dumps({"locked": True, "count": len(hs), "kernel_hashes": hs, "kernel_hash_sha256": hashlib.sha256("\n".join(hs).encode()).hexdigest()}))
  return {"dir": d, "good": good, "bad": bad, "splits": splits, "n": len(allrows), "virgin": vl, "lock": lock, "n_ood": 2,
          "n_virgin": len(hs), "rows": allrows}


def _ssl(*args):
  return subprocess.run([PY, "-m", "models.ssl_pretrain", "--device", "cpu", *args], cwd=JL, env=ENV, capture_output=True, text=True, timeout=900)


def test_sm120_guard_in_trainer(cli_data):
  assert SP.assert_single_gpu_table(cli_data["good"], GPU, cli_data["n"])["gpu_ids"] == [GPU]
  with pytest.raises(RuntimeError, match="cross-GPU leakage"): SP.assert_single_gpu_table(cli_data["bad"], GPU, None)
  with pytest.raises(RuntimeError, match="rows"): SP.assert_single_gpu_table(cli_data["good"], GPU, cli_data["n"] + 1)
  r = _ssl("--mode", "scratch", "--variant", "JEPA_noSIGReg", "--lance", str(cli_data["bad"]), "--splits", str(cli_data["splits"]),
           "--out-dir", str(cli_data["dir"] / "badrun"), "--epochs", "1", "--max-steps-per-epoch", "1", "--model-overrides", TINY_CLI,
           "--require-gpu-id", GPU)
  assert r.returncode != 0 and "cross-GPU leakage guard" in r.stderr
  assert not list((cli_data["dir"] / "badrun").glob("*/best_*.pt"))


@pytest.mark.parametrize("variant", VARIANTS)
def test_cli_scratch_variant_and_one_shot_virgin(variant, cli_data):
  out = cli_data["dir"] / "results"
  r = _ssl("--mode", "scratch", "--variant", variant, "--lance", str(cli_data["good"]), "--splits", str(cli_data["splits"]),
           "--out-dir", str(out), "--label-frac", "1.0", "--seed", "42", "--epochs", "1", "--max-steps-per-epoch", "2",
           "--model-overrides", TINY_CLI, "--require-gpu-id", GPU, "--expect-rows", str(cli_data["n"]))
  assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
  name = W.run_name(variant, 42); d = out / name
  s = json.loads((d / "summary.json").read_text())
  assert s["method"] == s["variant"] == variant and s["kind"] == SP.CAUSAL_VARIANTS[variant]["kind"]
  assert s["provenance"] == {"lance": str(cli_data["good"]), "rows": cli_data["n"], "gpu_ids": [GPU]}
  assert s["test_ood"]["n_kernels"] == cli_data["n_ood"] and s["diagnostics"]["effective_rank"] > 0
  for k, v in SP.CAUSAL_VARIANTS[variant]["params"].items():
    if k != "sig_num_slices": assert s["params"][k] == v                   # (sig_num_slices shrunk by the CPU test override only)
  ck = d / f"best_{name}.pt"; assert ck.exists()
  ledger = out / W.LEDGER
  ev = ["--mode", "evaluate", "--checkpoint", str(ck), "--out-dir", str(d), "--virgin-lance", str(cli_data["virgin"]),
        "--virgin-lock", str(cli_data["lock"]), "--final-virgin-eval", "--ledger", str(ledger)]
  r = _ssl(*ev); assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
  v = json.loads((d / f"virgin_eval_{name}.json").read_text())
  assert v["virgin_ood"]["n_kernels"] == cli_data["n_virgin"] and v["model"] == name
  r2 = _ssl(*ev); assert r2.returncode != 0 and "one-shot" in r2.stderr                  # strictly one-shot
  led = json.loads(ledger.read_text())
  assert sum(e["checkpoint_sha256"] == v["checkpoint_sha256"] for e in led["entries"]) == 1


# ================================================================================================================ worker
def test_worker_plan_only_offline_no_torch():
  code = ("import json, sys, runpy; sys.argv = ['w', '--plan-only']; "
          f"runpy.run_path({str(WORKER)!r}, run_name='__main__'); assert 'torch' not in sys.modules and 'lance' not in sys.modules")
  r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=ENV, timeout=60)
  assert r.returncode == 0, r.stderr
  j = json.loads(r.stdout)
  assert j["n_runs"] == 9 and len(j["runs"]) == 9 and j["parallel"] == 3 and j["epochs_match_ab2"]
  assert {(x["variant"], x["seed"]) for x in j["runs"]} == {(v, s) for v in VARIANTS for s in (42, 43, 44)}
  assert [x["variant"] for x in j["runs"][:3]] == list(VARIANTS)                    # each parallel wave = one run per variant
  assert j["destination"] == f"{BUCKET}/v21/causal/v21h1"
  for x in j["runs"]:
    c = x["train_cmd"]
    assert c[c.index("--variant") + 1] == x["variant"] and c[c.index("--lance") + 1] == "data/traces_sm120.lance"
    assert c[c.index("--require-gpu-id") + 1] == GPU and c[c.index("--expect-rows") + 1] == "89986" and c[c.index("--epochs") + 1] == "40"
    assert "--model-overrides" not in c and "--batch-size-override" not in c and c[c.index("--label-frac") + 1] == "1.0"
    vc = x["virgin_cmd"]; assert "--final-virgin-eval" in vc and vc[vc.index("--ledger") + 1] == "results/virgin_eval_ledger_v21_h1.json"
    assert x["run_name"] == f"{x['variant']}_f1_s{x['seed']}"
  # filters
  j2 = W.plan(W.parse(["--plan-only", "--variants", "JEPA_noSIGReg", "B2_AB2_SIGReg", "--seeds", "43", "--run-tag", "t1"]))
  assert [x["run_name"] for x in j2["runs"]] == ["JEPA_noSIGReg_f1_s43", "B2_AB2_SIGReg_f1_s43"] and j2["destination"].endswith("/v21/causal/t1")
  with pytest.raises(SystemExit): W.parse(["--plan-only", "--run-tag", "bad/tag"])
  with pytest.raises(SystemExit): W.parse(["--plan-only", "--variants", "JEPA_scratch"])
  with pytest.raises(SystemExit): W.parse(["--plan-only", "--seeds", "42", "42"])


def test_worker_variants_comma_and_resume_cli():
  a = W.parse(["--plan-only"]); assert a.variants == list(VARIANTS) and a.resume is False and a.heartbeat_s == 60.0
  a = W.parse(["--plan-only", "--variants", "JEPA_noInvDyn,JEPA_noSIGReg", "--resume", "--run-tag", "task3391"])
  assert a.variants == ["JEPA_noInvDyn", "JEPA_noSIGReg"] and a.resume is True
  assert W.parse(["--plan-only", "--variants", "B2_AB2_SIGReg,", "JEPA_noSIGReg"]).variants == ["B2_AB2_SIGReg", "JEPA_noSIGReg"]   # mixed comma/space
  j = W.plan(a)
  assert [x["run_name"] for x in j["runs"][:2]] == ["JEPA_noInvDyn_f1_s42", "JEPA_noSIGReg_f1_s42"] and j["n_runs"] == 6 and j["resume"]
  assert j["resume_checks"][0] == f"{BUCKET}/v21/causal/task3391/JEPA_noInvDyn_f1_s42/summary.json"
  assert len(j["resume_checks"]) == 6 and W.plan(W.parse(["--plan-only"]))["resume_checks"] == []
  for bad in (["--variants", "JEPA_noInvDyn,JEPA_scratch"], ["--variants", "JEPA_noInvDyn,JEPA_noInvDyn"], ["--variants", ","], ["--heartbeat-s", "0"]):
    with pytest.raises(SystemExit): W.parse(["--plan-only", *bad])
  r = subprocess.run([sys.executable, str(WORKER), "--plan-only", "--variants", "JEPA_noInvDyn,JEPA_noSIGReg", "--seeds", "42", "--resume"],
                     capture_output=True, text=True, env=ENV, timeout=60)
  assert r.returncode == 0, r.stderr
  assert json.loads(r.stdout)["variants"] == ["JEPA_noInvDyn", "JEPA_noSIGReg"]


def test_worker_resume_filter_skips_uploaded():
  job = W.plan(W.parse(["--plan-only", "--run-tag", "t9"])); dest = job["destination"]
  done = {f"{dest}/B2_AB2_SIGReg_f1_s42/summary.json", f"{dest}/JEPA_noInvDyn_f1_s43/summary.json"}; asked = []
  todo, skipped = W.resume_filter(job["runs"], dest, lambda uri: asked.append(uri) or uri in done)
  assert [r["run_name"] for r in skipped] == ["B2_AB2_SIGReg_f1_s42", "JEPA_noInvDyn_f1_s43"] and len(todo) == 7
  assert len(asked) == 9 and all(u.startswith(dest + "/") and u.endswith("/summary.json") for u in asked)
  assert [r["run_name"] for r in todo][:2] == ["JEPA_noInvDyn_f1_s42", "JEPA_noSIGReg_f1_s42"]     # order preserved
  assert W.resume_filter(job["runs"], dest, lambda uri: False) == (job["runs"], [])


def test_worker_heartbeat_thread():
  import threading, time
  out, active, lock = [], {"JEPA_noInvDyn_f1_s42"}, threading.Lock()
  stop = W.start_heartbeat(active, 0.05, out.append, t0=time.time() - 120, lock=lock)
  time.sleep(0.25)
  with lock: active.add("JEPA_noSIGReg_f1_s42")
  time.sleep(0.2); stop.set(); n = len(out); time.sleep(0.15)
  assert len(out) == n >= 3                                                           # stops cleanly
  assert re.fullmatch(r"\[v21-causal 12\ds\] heartbeat active=\['JEPA_noInvDyn_f1_s42'\]", out[0]), out[0]
  assert out[-1].endswith("active=['JEPA_noInvDyn_f1_s42', 'JEPA_noSIGReg_f1_s42']")
  src = WORKER.read_text()
  assert "start_heartbeat(active, a.heartbeat_s, say, lock=alock)" in src and "flush=True" in src


def test_worker_token_redaction(tmp_path):
  tok = "hf_" + "SuperSecretToken" + "1234567890"  # concatenated synthetic dummy
  assert W.scrub(f"Authorization: Bearer {tok}\n", tok) == "Authorization: Bearer [REDACTED]\n"
  assert "hf_" not in W.scrub("leaked hf_abcdefghijklmnop elsewhere", None)
  assert W.scrub("checkpoint best_hf_x.pt ok", None) == "checkpoint best_hf_x.pt ok"            # short tokens untouched
  code = "import os; print('child_token=' + str(os.environ.get('HF_TOKEN'))); print('echo ' + os.environ.get('LEAK', ''))"
  env = dict(ENV, HF_TOKEN=tok, LEAK=tok)
  lines = []
  W.run_cmd([sys.executable, "-c", code], cwd=tmp_path, base_env=env, secret=tok, auth=False, say=lines.append)
  assert lines[0] == "child_token=None" and tok not in "\n".join(lines) and "[REDACTED]" in lines[1]
  log = tmp_path / "train.log"
  with log.open("w") as f: W.run_cmd([sys.executable, "-c", code], cwd=tmp_path, base_env=env, secret=tok, auth=True, log=f)
  txt = log.read_text(); assert tok not in txt and "child_token=[REDACTED]" in txt
  with pytest.raises(RuntimeError) as e:
    W.run_cmd([sys.executable, "-c", f"import sys; print('{tok}'); sys.exit(3)"], cwd=tmp_path, base_env=env, secret=tok, say=lines.append)
  assert tok not in str(e.value) and tok not in "\n".join(lines)


def test_worker_sm120_guard_and_bundle(cli_data, tmp_path):
  py = sys.executable
  info = W.lance_info(cli_data["good"], py)
  assert W.validate_sm120(info, cli_data["n"])["gpu_ids"] == [GPU]
  with pytest.raises(ValueError, match="sm_120-only"): W.validate_sm120(W.lance_info(cli_data["bad"], py), cli_data["n"])
  with pytest.raises(ValueError, match="rows"): W.validate_sm120(info, W.SM120_ROWS)
  with pytest.raises(ValueError): W.validate_sm120({"rows": 89986, "gpu_ids": [GPU, "GPU-a100"]})
  with pytest.raises(ValueError): W.validate_sm120({"rows": 89986, "gpu_ids": None})
  W.validate_sm120({"rows": 89986, "gpu_ids": [GPU]})
  assert W.validate_test_ood(info, cli_data["splits"], cli_data["n_ood"]) == cli_data["n_ood"]
  assert W.validate_virgin(W.lance_info(cli_data["virgin"], py), cli_data["lock"], cli_data["n_virgin"]) == cli_data["n_virgin"]
  with pytest.raises(ValueError): W.validate_virgin(W.lance_info(cli_data["virgin"], py), cli_data["lock"], 240)
  # fake src tree -> bundle layout, sm_120 lance renamed, sha256 sidecar
  import shutil
  fj = tmp_path / "jl"
  for sub in ("models", "configs", "envs/tinygrad_rsi", "data/track_c_virgin_corpus", Path(W.SM120_SRC).parent): (fj / sub).mkdir(parents=True, exist_ok=True)
  for f in ("models/train.py", "models/ssl_pretrain.py", "configs/phase2_jepa_ablation2.toml", "envs/tinygrad_rsi/canonicalize.py",
            "pyproject.toml", "uv.lock"): shutil.copy(JL / f, fj / f)
  shutil.copy(cli_data["splits"], fj / "data/splits.json"); shutil.copy(cli_data["lock"], fj / W.VIRGIN_LOCK)
  shutil.copytree(cli_data["virgin"], fj / W.VIRGIN_LANCE)
  shutil.copytree(cli_data["bad"], fj / W.SM120_SRC)
  with pytest.raises(ValueError, match="sm_120-only"):
    W.bundle(tmp_path / "b.tar.gz", jl=fj, python=py, expect_rows=cli_data["n"], virgin_kernels=cli_data["n_virgin"], test_ood_kernels=2)
  assert not (tmp_path / "b.tar.gz").exists()
  shutil.rmtree(fj / W.SM120_SRC); shutil.copytree(cli_data["good"], fj / W.SM120_SRC)
  meta = W.bundle(tmp_path / "b.tar.gz", jl=fj, python=py, expect_rows=cli_data["n"], virgin_kernels=cli_data["n_virgin"], test_ood_kernels=2)
  sha = (tmp_path / "b.tar.gz.sha256").read_text().split()[0]
  assert sha == meta["sha256"] == hashlib.sha256((tmp_path / "b.tar.gz").read_bytes()).hexdigest()
  with tarfile.open(tmp_path / "b.tar.gz") as tf:
    names = tf.getnames(); tf.extractall(tmp_path / "x", filter="data")
  for want in ("models/train.py", "configs/phase2_jepa_ablation2.toml", "envs/tinygrad_rsi/canonicalize.py", "pyproject.toml", "uv.lock",
               "data/splits.json", W.VIRGIN_LOCK): assert want in names
  assert any(n.startswith("data/traces_sm120.lance/") for n in names) and any(n.startswith("data/virgin_ood_traces.lance/") for n in names)
  assert not any("traces.lance.bak" in n or n.startswith("runs/") for n in names)
  assert W.validate_sm120(W.lance_info(tmp_path / "x" / W.SM120_DST, py), cli_data["n"])["rows"] == cli_data["n"]


def test_worker_summary_median_iqr(tmp_path):
  job = W.plan(W.parse(["--plan-only"]))
  for i, r in enumerate(job["runs"][:6]):
    d = tmp_path / r["run_name"]; d.mkdir()
    (d / "summary.json").write_text(json.dumps({"test_ood": {"spearman": 0.1 * (i % 3), "rollout_regret": 0.2, "n_kernels": 881},
                                                "val": {}, "diagnostics": {"effective_rank": 10.0 + i}, "params": {}}))
    (d / "virgin_eval.json").write_text(json.dumps({"virgin_ood": {"spearman": 0.5, "n_kernels": 240}, "checkpoint_sha256": "x"}))
  s = W.summarize(tmp_path, dict(job, variants=list(VARIANTS)), failures=[{"run": "y", "error": "boom"}])
  on = json.loads((tmp_path / "causal_ablation_summary.json").read_text())
  assert on["aggregate"]["B2_AB2_SIGReg"]["n_seeds"] == 2 and on["failures"][0]["run"] == "y"
  a = s["aggregate"]["B2_AB2_SIGReg"]["effective_rank"]
  assert a["median"] == 11.5 and a["iqr"] == pytest.approx(1.5) and a["values"] == [10.0, 13.0]
  assert s["aggregate"]["JEPA_noSIGReg"]["virgin_ood"]["spearman"]["median"] == 0.5
  assert s["runs"]["JEPA_noInvDyn_f1_s42"]["test_ood"]["n_kernels"] == 881
