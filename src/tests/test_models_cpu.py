"""CPU-only tests for the Phase 2 models (Worker 4A). NEVER touches the GPU.

  CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 src/.venv/bin/python -m pytest -q src/tests/test_models_cpu.py
"""
from __future__ import annotations

import base64, json, math, os, shutil, subprocess, sys, time
from collections import Counter
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""          # belt and braces: torch must not see a GPU in this process
import numpy as np
import pytest
import torch

JEPA_LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(JEPA_LAB)); sys.path.insert(0, str(JEPA_LAB / "envs" / "tinygrad_rsi"))
PHASE0 = JEPA_LAB / "data" / "phase0_traces.lance"
torch.set_num_threads(2)

from models.dataset import (TraceStore, FeatureScaler, read_lance_rows, collate_chains, collate_graphs, graph_to_tensors,  # noqa: E402
                            extract_tabular_features, load_splits, GPU_SPEC_DIM, GSUM_DIM)
from models.graph_encoder import GraphEncoder, count_params  # noqa: E402
from models.jepa_world_model import JepaWorldModel, JepaConfig, effective_rank, make_sigreg  # noqa: E402
from models.baselines import SupervisedGraphBaseline, validate_eval_preds  # noqa: E402
from models.counterfactual import CounterfactualCalibrator, evaluate_topk_regret  # noqa: E402
import jepa_search as JS  # noqa: E402

pytestmark = pytest.mark.skipif(not PHASE0.exists(), reason="phase0_traces.lance not available")

@pytest.fixture(scope="module")
def rows():
  return read_lance_rows(PHASE0, limit=600)            # read-only

@pytest.fixture(scope="module")
def store(rows):
  return TraceStore(rows, "train")

@pytest.fixture(scope="module")
def scaler(store):
  return FeatureScaler.fit(store.train_gsums(), "train")

def test_cuda_hidden():
  assert not torch.cuda.is_available()

# ---------------------------------------------------------------------------------------------------------------- dataset
def test_schema_roundtrip_64(rows):
  st = TraceStore(rows[:64], "train")
  assert len(st.rows) == 64 and st.graphs
  r = st.rows[0]
  assert set(rows[0]["opt_action"]) >= {"op_enum", "op_name", "axis_idx", "axis_type", "is_reduce", "split_target_axis_type", "split_top", "log_arg"}
  assert 1 <= r["action"]["op_enum"] <= 4 and len(rows[0]["gpu_spec"]) == GPU_SPEC_DIM
  g = st.graphs[r["g_t"]]
  assert g["x_cat"].shape[1] == 4 and g["edge_index"].shape[0] == 2 and g["edge_slot"].shape[0] == g["edge_index"].shape[1]
  assert int(g["edge_index"].max()) < g["num_nodes"] and g["gsum"].shape == (GSUM_DIM,)
  sc = FeatureScaler.fit(st.train_gsums(), "train")
  with pytest.raises(ValueError): FeatureScaler.fit(st.train_gsums(), "val")
  b = collate_chains(st, st.build_chains()[:16], sc)
  g0 = b["g0"]
  assert g0.num_graphs == 16 and g0.batch.max() == 15 and g0.gpu.shape == (16, GPU_SPEC_DIM)
  assert int(g0.edge_index.max()) < g0.x_cat.shape[0]
  assert b["actions"]["op"].shape == b["y"].shape == b["step_mask"].shape
  assert ((b["actions"]["op"] >= 1) | ~b["step_mask"]).all()

def test_multistep_chains(store, scaler):
  ch = store.build_chains(max_h=4)
  hs = Counter(c["H"] for c in ch)
  assert hs[1] == len(store.rows) and hs[2] > 0           # phase0 = 2-step beams
  c2 = next(c for c in ch if c["H"] == 2)
  r1, r2 = (store.rows[i] for i in c2["rows"])
  assert r1["kernel_hash"] == r2["kernel_hash"] and r2["step"] == r1["step"] + 1
  assert r2["g_t"] == r1["g_t1"]                            # G_1 of the chain is shared (prefix linkage is consistent)
  assert JS.json.dumps(r2["applied"][:-1][0]["replay"]) == JS.json.dumps(r1["applied"][0]["replay"])
  b = collate_chains(store, [c for c in ch if c["H"] == 2][:8], scaler)
  assert b["actions"]["op"].shape == (8, 2) and b["next_mask"].all() and b["gnext"].num_graphs == 16

def test_tabular_features(store):
  r = store.rows[0]
  f = extract_tabular_features(store.raw_graphs[r["g_t1"]], r["action"], r["gpu_raw"], graph_prev=store.raw_graphs[r["g_t"]])
  f2 = extract_tabular_features(None, None, r["gpu_raw"])
  assert f.dtype == np.float32 and f.shape == f2.shape and np.isfinite(f).all()

def test_splits_leakage_guard(tmp_path):
  p = tmp_path / "s.json"
  p.write_text(json.dumps({"version": "splits-v1", "seed": 42, "family_roles": {}, "splits": {"train": ["a"], "val": ["a"], "test_ood": []},
                           "counts": {}, "kernel_to_family": {}}))
  with pytest.raises(ValueError): load_splits(p)

# ---------------------------------------------------------------------------------------------------------------- encoder / JEPA
def test_graph_encoder_params_shapes_timing(store, scaler):
  torch.manual_seed(0)
  enc = GraphEncoder().eval()
  n = count_params(enc)
  assert 2_000_000 <= n <= 5_000_000, n
  keys = list(store.graphs)[:32]
  gb = collate_graphs([store.graphs[k] for k in keys], torch.zeros(len(keys), GPU_SPEC_DIM), scaler)
  with torch.no_grad():
    z = enc(gb); t0 = time.perf_counter(); z = enc(gb); dt = time.perf_counter() - t0
  assert z.shape == (32, 256) and torch.isfinite(z).all()
  assert dt < 5.0, f"batched CPU inference too slow: {dt:.2f}s"
  with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):   # bf16 autocast safety
    zb = enc(gb)
  assert torch.isfinite(zb.float()).all()

def test_jepa_full_loss_backward(store, scaler):
  torch.manual_seed(0)
  m = JepaWorldModel(JepaConfig())
  ch = store.build_chains()
  b = collate_chains(store, [c for c in ch if c["H"] == 2][:12] + [c for c in ch if c["H"] == 1][:12], scaler)
  loss, logs = m.forward_losses(b)
  loss.backward()
  assert torch.isfinite(loss) and logs["l_sig"] > 0 and logs["l_pred"] > 0 and logs["l_inv"] > 0
  for name, mod in [("encoder", m.encoder), ("action_enc", m.action_enc), ("predictor", m.predictor), ("invdyn", m.invdyn), ("critic", m.critic)]:
    gs = [p.grad for p in mod.parameters() if p.grad is not None]
    assert gs, name
    assert all(torch.isfinite(g).all() for g in gs), name
    assert sum(float(g.abs().sum()) for g in gs) > 0, name
  assert effective_rank(logs["_z"]) > 1.0
  # rollout API
  with torch.no_grad():
    z0 = torch.randn(3, 256); a = m.action_enc(b["actions"])[:3]
    zs = m.predictor.rollout(z0, a)
  assert len(zs) == b["actions"]["op"].shape[1] and zs[0].shape == (3, 256)

def test_sigreg_and_effective_rank():
  torch.manual_seed(0)
  sig = make_sigreg()
  g = torch.randn(512, 64); c = torch.randn(512, 1) @ torch.randn(1, 64)
  assert float(sig(g)) < float(sig(c))                  # isotropic Gaussian scores lower than a collapsed embedding
  assert effective_rank(g) > 40 and effective_rank(c) < 2

# ---------------------------------------------------------------------------------------------------------------- baselines
@pytest.fixture(scope="module")
def synth_splits(tmp_path_factory, rows):
  d = tmp_path_factory.mktemp("splits")
  fam = {r["kernel_hash"]: r["model_family"] for r in rows}
  ks = sorted(fam)
  ood = [k for k in ks if fam[k] == "qwen_block"] or ks[-2:]
  rest = [k for k in ks if k not in ood]
  val = rest[::4]; tr = [k for k in rest if k not in val]
  p = d / "splits.json"
  p.write_text(json.dumps({"version": "splits-v1", "seed": 42, "family_roles": {}, "splits": {"train": tr, "val": val, "test_ood": ood},
                           "counts": {"train": len(tr), "val": len(val), "test_ood": len(ood)}, "kernel_to_family": fam}))
  return p

def _cfg(kind, **train):
  base = {"model": {"kind": kind, "name": kind, "params": {}}, "data": {}, "train": {"epochs": 1, "batch_size": 32, "max_steps_per_epoch": 3, **train}}
  if kind == "lgbm": base["model"]["params"] = {"n_estimators": 30, "num_leaves": 15, "min_child_samples": 5}
  return base

@pytest.mark.parametrize("kind", ["lgbm", "supervised", "jepa"])
def test_baselines_eval_preds(kind, tmp_path, synth_splits):
  from models import train as T
  from models.dataset import load_split_stores
  stores, scaler, _ = load_split_stores(PHASE0, synth_splits, limit=600)
  log = lambda rec: None
  if kind == "lgbm":
    res = T.train_lgbm(_cfg(kind), stores, tmp_path, log)
    from models.baselines import LightGBMBaseline
    m2 = LightGBMBaseline.load(tmp_path / "lgbm")
    from models.dataset import tabular_matrix
    X, *_ = tabular_matrix(stores["val"]); y, p = m2.predict(X[:5])
    assert y.shape == (5,) and ((p >= 0) & (p <= 1)).all()
  else:
    # shrink the stores so one CPU epoch is fast
    for s in stores: stores[s].rows = stores[s].rows[:96]
    res = T.train_torch(_cfg(kind, max_h=2), stores, scaler, tmp_path, torch.device("cpu"), log)
  d = json.loads(Path(res["eval_preds"]).read_text())
  validate_eval_preds(d)
  assert d["model"] == kind and d["splits"]["val"]["rows"]
  if kind == "jepa": assert d["diagnostics"]["effective_rank"] > 0 and d["diagnostics"]["invdyn_op_acc"] is not None

def test_supervised_param_count():
  m = SupervisedGraphBaseline()
  assert 2_000_000 <= m.param_counts()["encoder"] <= 5_000_000

# ---------------------------------------------------------------------------------------------------------------- counterfactual
def _synthetic_kernels(n=60, m=24, seed=0):
  rng = np.random.default_rng(seed); ks = []
  for _ in range(n):
    grp = rng.integers(0, 2, m)                        # two candidate families (e.g. LOCAL vs UPCAST splits)
    feats = np.stack([grp * 3.0 + rng.normal(0, 0.2, m), rng.normal(0, 0.2, m)], 1)
    true = rng.normal(0, 0.3, m)
    bias = np.where(grp == 1, rng.uniform(0.8, 1.5), rng.uniform(-0.3, 0.0))   # kernel-specific, family-dependent shift
    pred = true + bias + rng.normal(0, 0.05, m)
    true[rng.random(m) < 0.05] = np.nan
    h_feat = np.array([0.0, 0.0]); h_hat = rng.uniform(-0.3, 0.0)                # heuristic anchor (y_obs = 0) in family 0
    ks.append({"true": true, "pred": pred, "feats": feats, "anchors": [{"y_obs": 0.0, "y_hat": h_hat, "feat": h_feat}]})
  return ks

def test_counterfactual_reduces_regret():
  res = evaluate_topk_regret(_synthetic_kernels(), ks=(2, 3, 4), mode="similarity", sequential=True)
  for k in (2, 3, 4):
    assert res[k]["calibrated"] < res[k]["uncalibrated"], (k, res[k]["calibrated"], res[k]["uncalibrated"])
  assert res[2]["calibrated"] < 0.75 * res[2]["uncalibrated"]

def test_calibrator_modes():
  c = CounterfactualCalibrator("median").add_anchor(0.0, 0.5).add_anchor(0.2, 0.3)
  assert np.allclose(c.calibrate([1.0, 2.0]), [1.0 - 0.3, 2.0 - 0.3])
  c = CounterfactualCalibrator("precision").add_anchor(0.0, 1.0, weight=3.0).add_anchor(0.0, 0.0, weight=1.0)
  assert math.isclose(c.global_residual(), -0.75)
  c = CounterfactualCalibrator("similarity", latent_alpha=1.0).add_anchor(0, 1, feat=[0, 0], dz=[1, 1]).add_anchor(0, -1, feat=[10, 0])
  r = c.residual(np.array([[0.0, 0.0], [10.0, 0.0]]))
  assert r[0] < -0.9 and r[1] > 0.9
  assert np.allclose(c.shift_latent(np.zeros(2)), [1, 1])

# ---------------------------------------------------------------------------------------------------------------- jepa_search (mock)
class MockBackend:
  """CPU-only stand-in for the tinygrad helper, built from real phase0 rows of one kernel (no compiler, no GPU)."""
  def __init__(self, rows, kh):
    self.rows = [r for r in rows if r["kernel_hash"] == kh]
    self.kh = kh; self.timed = []; self.heur = self.rows[0]["heuristic_us"]
    self.by_seq = {}
    for r in self.rows:
      rep = [a["replay"] for a in json.loads(r["applied_opts_json"])]
      self.by_seq[json.dumps(rep)] = (rep, r)
  def load(self, kh):
    base = next(r for r in self.rows if r["step"] == 0)
    b64 = base64.b64encode(base["uop_graph_t"]).decode()
    return {"kernel_hash": kh, "model_family": base["model_family"], "gpu_spec": base["gpu_spec"], "heuristic_us": self.heur,
            "base_graph": b64, "heur_graph": b64, "heur_opts": []}
  def expand(self, kh, prefix, with_graphs=True):
    out = []
    for rep, r in self.by_seq.values():
      if len(rep) == len(prefix) + 1 and json.dumps(rep[:-1]) == json.dumps(prefix) and r["uop_graph_t1"]:
        out.append({"replay": rep, "action": r["opt_action"], "graph": base64.b64encode(r["uop_graph_t1"]).decode() if with_graphs else None})
    return out
  def validate(self, kh, seqs, with_graphs=False):
    return [{"ok": json.dumps(q) in self.by_seq} for q in seqs]
  def time(self, kh, seqs):
    res = []
    for q in seqs:
      self.timed.append(q); r = self.by_seq[json.dumps(q)][1]
      ok = bool(r["valid"])
      res.append({"replay": q, "valid": ok, "us": self.heur / math.exp(r["log_speedup"]) if ok else None, "num_err": r["num_err_max"], "reason": ""})
    return res
  def beam4(self, kh):
    ok = [self.heur / math.exp(r["log_speedup"]) for _, r in self.by_seq.values() if r["valid"]]
    return {"wall_s": 10.0, "us": min(ok), "valid": True, "num_err": 0.0, "reason": ""}

@pytest.fixture(scope="module")
def jepa_model(store, scaler):
  torch.manual_seed(0)
  return JepaWorldModel(JepaConfig(sig_num_slices=64)).eval()

KERNEL_FIELDS = {"kernel_hash", "model_family", "heuristic_us", "beam4_best_us", "beam4_wall_s", "method_best_us", "method_wall_s",
                 "speedup_vs_heuristic", "beam4_speedup_fraction", "wall_time_fraction", "num_compiled", "num_err_max", "valid"}

@pytest.mark.parametrize("mode", ["latent_rollout", "encoder_score", "hybrid"])
@pytest.mark.parametrize("calibrate", [True, False])
@pytest.mark.parametrize("k", [2, 4])
def test_jepa_search_mock(mode, calibrate, k, rows, jepa_model, scaler, tmp_path):
  cnt = Counter(r["kernel_hash"] for r in rows if r["step"] == 1)
  kh = cnt.most_common(1)[0][0]
  be = MockBackend(rows, kh)
  s = JS.JepaBeamSearcher(jepa_model, scaler, be, mode=mode, top_k=k, horizon=2, beam_width=2, calibrate=calibrate)
  res = JS.run_search(s, [kh], f"jepa_{mode}", tmp_path / f"search_bench_{mode}.json")
  assert not res.get("errors"), res.get("errors")
  kr = res["kernels"][0]
  assert set(kr) >= KERNEL_FIELDS and res["top_k"] == k and res["calibrated"] == calibrate and res["mode"] == mode
  assert kr["num_compiled"] == len(be.timed) and 1 <= kr["num_compiled"] <= k
  assert kr["method_best_us"] <= kr["heuristic_us"] and kr["speedup_vs_heuristic"] >= 1.0
  assert all(json.dumps(q) in be.by_seq for q in be.timed)           # only valid (existing) schedules were "compiled"
  json.loads((tmp_path / f"search_bench_{mode}.json").read_text())
  if not calibrate:   # uncalibrated: the timed set is exactly the model's top-K among checked candidates
    assert len({json.dumps(q) for q in be.timed}) == len(be.timed)

def test_latent_rollout_scores_match_predictor(rows, jepa_model, scaler):
  """latent tree expansion must equal explicit P_phi rollouts of the same action sequence."""
  kh = Counter(r["kernel_hash"] for r in rows if r["step"] == 1).most_common(1)[0][0]
  be = MockBackend(rows, kh)
  s = JS.JepaBeamSearcher(jepa_model, scaler, be, mode="latent_rollout", top_k=2, horizon=2, beam_width=12, calibrate=False)
  info = be.load(kh)
  from models.dataset import gpu_spec_features
  gpu = gpu_spec_features(info["gpu_spec"])
  z0 = s._encode([JS._decode(info["base_graph"])], gpu)
  cands = s._candidates_latent(kh, z0, None)
  d2 = next(c for c in cands if c["depth"] == 2)
  a0 = {json.dumps(c["replay"][-1]): c["action"] for c in be.expand(kh, [], with_graphs=False)}[json.dumps(d2["replay"][0])]
  a1 = {json.dumps(c["replay"][-1]): c["action"] for c in be.expand(kh, d2["replay"][:1], with_graphs=False)}[json.dumps(d2["replay"][1])]
  with torch.no_grad():
    zs = jepa_model.predictor.rollout(z0, [s._act([a0]), s._act([a1])])
  assert torch.allclose(zs[-1][0], d2["z"], atol=1e-5)

@pytest.mark.skipif(shutil.which("nix") is None or not JS.TG_PY.exists(), reason="nix / tinygrad-target venv unavailable")
def test_helper_offline_expand_cpu():
  """Real tinygrad helper in tinygrad-target/.venv, --offline (renderer from a Target, CUDA_VISIBLE_DEVICES='': no GPU)."""
  corpus = JEPA_LAB / "data" / "phase0_corpus"
  kh = json.loads((corpus / "index.json").read_text())["kernels"][0]["kernel_hash"]
  be = JS.SubprocessBackend(corpus, offline=True, use_nix=True)
  try:
    info = be.load(kh)
    kids = be.expand(kh, [], with_graphs=True)
    assert info["heuristic_us"] is None and kids and all(1 <= c["action"]["op_enum"] <= 4 for c in kids)
    g = JS._decode(kids[0]["graph"]); assert g["nodes"] and g["graph_features"]["applied_opts_len"] == 1
    v = be.validate(kh, [kids[0]["replay"], [["SWAP", 9, 3]]])
    assert v[0]["ok"] and not v[1]["ok"]
    with pytest.raises(RuntimeError): be.time(kh, [kids[0]["replay"]])
  finally: be.close()

# ======================================================================================================== Worker 4C: eval_modes
import importlib.util  # noqa: E402
from models import eval_modes as EM  # noqa: E402

def _bench_card():
  spec = importlib.util.spec_from_file_location("w4c_benchmark_card", JEPA_LAB / "eval" / "benchmark_card.py")
  m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m

def _toy_ckpt(kind, path, synth_splits):
  from models.train import build_model
  from models.dataset import load_split_stores
  stores, sc, _ = load_split_stores(PHASE0, synth_splits, limit=600, splits_wanted=("train",))
  cfg = {"model": {"kind": kind, "name": kind, "params": {"sig_num_slices": 64} if kind == "jepa" else {}}, "data": {}, "train": {}}
  torch.manual_seed(0); m = build_model(cfg)
  torch.save({"model": m.state_dict(), "cfg": cfg, "scaler": sc.state_dict(), "epoch": 2}, path)
  return path

@pytest.fixture(scope="module")
def eval_modes_out(tmp_path_factory, synth_splits):
  d = tmp_path_factory.mktemp("eval_modes"); out = {}
  for kind in ("jepa", "supervised"):
    ck = _toy_ckpt(kind, d / f"best_{kind}.pt", synth_splits)
    res = EM.main(["--checkpoint", str(ck), "--lance", str(PHASE0), "--splits", str(synth_splits), "--out-dir", str(d / kind),
                   "--device", "cpu", "--limit", "600"])
    out[kind] = (d / kind, res, ck)
  return out

EXPECTED_FILES = {"jepa": {"eval_preds_jepa_encoder.json", "eval_preds_jepa_latent_root.json", "eval_preds_jepa_latent_1step.json",
                           "eval_preds_jepa_encoder_cal.json", "eval_preds_jepa_latent_root_cal.json",
                           "counterfactual_offline_jepa_encoder.json", "counterfactual_offline_jepa_latent_root.json",
                           # Worker 4E (Ablation 2): JEPA dual-consistency hybrid from the same checkpoint
                           "eval_preds_jepa_hybrid.json", "eval_preds_jepa_hybrid_cal.json", "counterfactual_offline_jepa_hybrid.json"},
                  "supervised": {"eval_preds_supervised.json", "eval_preds_supervised_cal.json", "counterfactual_offline_supervised.json"}}

def test_eval_modes_contract_and_benchmark_card(eval_modes_out, synth_splits):
  BC = _bench_card(); sp = json.loads(synth_splits.read_text()); sidx = BC.SplitIndex(sp)
  docs = []
  for kind, (d, res, _) in eval_modes_out.items():
    assert {Path(f).name for f in res["files"]} == EXPECTED_FILES[kind]
    for p in sorted(d.glob("eval_preds_*.json")):
      doc = json.loads(p.read_text()); validate_eval_preds(doc); docs.append((str(p), doc))
      e = BC.eval_preds(doc, sidx, str(p))
      assert e["violations"] == [] and e["regret_mismatches"] == 0, (p, e["violations"][:3])
      assert e["calibrated"] == p.name.endswith("_cal.json")
      assert e["role"] == ("C" if kind == "jepa" else "B2")
      assert e["splits"]["val"]["all_horizons_present"] and e["splits"]["test_ood"]["all_horizons_present"]
      for k in ("effective_rank", "invdyn_op_acc", "invdyn_axis_acc", "valid_auroc", "param_counts", "best_epoch"): assert k in doc["diagnostics"]
  modes = {doc["model"]: BC.eval_preds(doc, sidx, "")["mode"] for _, doc in docs}
  assert modes == {"jepa_encoder": "encoder_score", "jepa_latent_root": "latent_rollout", "jepa_latent_1step": "latent_1step",
                   "jepa_hybrid": "hybrid", "supervised": "encoder_score"}
  card = BC.build_card(docs, [], sp)
  assert {(c["model"], c["mode"]) for c in card["calibration"]} == {("jepa_encoder", "encoder_score"), ("jepa_latent_root", "latent_rollout"),
                                                                    ("jepa_hybrid", "hybrid"), ("supervised", "encoder_score")}
  assert card["n_violations"] == 0 and card["n_mismatches"] == 0
  # diagnostics are computed once and shared by every JEPA variant
  jd = [json.loads(p.read_text())["diagnostics"] for p in eval_modes_out["jepa"][0].glob("eval_preds_*.json")]
  assert len({(x["effective_rank"], x["invdyn_op_acc"], x["best_epoch"]) for x in jd}) == 1 and jd[0]["best_epoch"] == 2

def test_eval_modes_calibration_accounting(eval_modes_out):
  for kind, name in (("jepa", "jepa_latent_root"), ("jepa", "jepa_encoder"), ("supervised", "supervised")):
    d = eval_modes_out[kind][0]
    u, c = (json.loads((d / f"eval_preds_{name}{x}.json").read_text()) for x in ("", "_cal"))
    assert u["model"] == c["model"] == name and u["config"]["mode"] == c["config"]["mode"] and c["config"]["calibrated"] and not u["config"]["calibrated"]
    for s in ("val", "test_ood"):
      ur, cr = u["splits"][s]["rows"], c["splits"][s]["rows"]
      assert [r["transition_id"] for r in ur] == [r["transition_id"] for r in cr]
      for a, b in zip(ur, cr):                                   # step-0 rows untouched (anchor source) -> no H=1 leakage
        if a["step"] == 0: assert a == b
        else: assert {k: v for k, v in a.items() if k != "pred_log_speedup"} == {k: v for k, v in b.items() if k != "pred_log_speedup"}
      h1u = [e for e in u["splits"][s]["rollout"] if e["horizon"] == 1]; h1c = [e for e in c["splits"][s]["rollout"] if e["horizon"] == 1]
      assert h1u == h1c
    cf = json.loads((d / f"counterfactual_offline_{name}.json").read_text())
    assert set(cf["splits"]) == {"val", "test_ood"} and cf["ks"] == [2, 3, 4]
    for s, v in cf["splits"].items():
      assert set(v["charged"]["overall"]) == {"2", "3", "4"} and v["charged"]["per_family"]
      assert set(v["library_reference_anchor_not_charged"]["overall"]) == {"2", "3", "4"}
      for pk in v["per_kernel"]:
        for k, kk in pk["K"].items():
          assert kk["n_timed_cal"] == kk["n_timed_uncal"] == min(int(k), pk["n_candidates"])   # budget-matched
          assert kk["calibrated"] >= -1e-12 and kk["uncalibrated"] >= -1e-12

def test_offline_counterfactual_charged_budget():
  """anchor slot is charged: with K=2 the calibrated arm = anchor + calibrated top-1 of the rest."""
  def r(i, step, t, p): return {"transition_id": str(i), "kernel_hash": "k", "model_family": "f", "step": step, "true_log_speedup": t,
                                "pred_log_speedup": p, "true_valid": t is not None, "pred_valid_prob": 0.9}
  rows = [r(0, 0, 0.1, 0.5), r(1, 0, 0.0, 0.2), r(2, 1, 0.9, 0.4), r(3, 1, 0.2, 0.45)]
  Z = np.eye(4, dtype=np.float32)
  res = EM.offline_counterfactual(rows, Z, ks=(2,))
  pk = res["per_kernel"][0]
  assert pk["anchor_step"] == 0 and pk["anchor_true"] == 0.1 and pk["best"] == 0.9
  assert math.isclose(pk["K"]["2"]["uncalibrated"], 0.9 - 0.2)   # top-2 by pred: rows 0 (0.1) and 3 (0.2)
  assert math.isclose(pk["K"]["2"]["calibrated"], 0.9 - 0.2)     # anchor (row 0) + constant-shift top-1 of rest (row 3)
  cal, info = EM.calibrate_rows(rows, Z)
  assert [x["pred_log_speedup"] for x in cal[:2]] == [0.5, 0.2] and info["n_kernels_calibrated"] == 1
  assert np.allclose([x["pred_log_speedup"] - y["pred_log_speedup"] for x, y in zip(cal[2:], rows[2:])], 0.1 - 0.5)

def test_latent_root_rollout_from_g0_without_peeking(eval_modes_out, synth_splits):
  import copy
  model, scaler, cfg, ck = EM.load_checkpoint(eval_modes_out["jepa"][2], torch.device("cpu"))
  stores, _ = EM.load_eval_stores(PHASE0, synth_splits, limit=600)
  st = stores["val"]
  chains = EM.root_chains(st)
  assert sorted(c[-1] for c in chains) == list(range(len(st.rows)))                  # every row exactly once
  assert all(1 <= len(c) <= 4 and st.rows[c[0]]["step"] == 0 for c in chains)           # rooted at G_0 (phase0 has full ancestry)
  assert any(len(c) == 2 for c in chains)
  # spy: the encoder only ever sees G_0 graphs, one per row
  seen = []
  orig = model.encoder.forward
  def spy(g): seen.append(g.num_graphs); return orig(g)
  model.encoder.forward = spy
  rows, Z, stats = EM.predict_latent_root(model, st, scaler, torch.device("cpu"), 16)
  model.encoder.forward = orig
  assert sum(seen) == len(st.rows) == stats["n_graphs_encoded"] and stats["root_step_hist"] == {"0": len(st.rows)}
  # poison every intermediate state G_1..G_H that is not also some G_0: predictions must be bit-identical
  g0 = {st.rows[c[0]]["g_t"] for c in chains}
  st2 = copy.copy(st); st2.graphs = dict(st.graphs)
  inter = {st.rows[j]["g_t1"] for c in chains for j in c if st.rows[j]["g_t1"]} | {st.rows[j]["g_t"] for c in chains for j in c[1:]}
  for k in inter - g0: st2.graphs[k] = {**st.graphs[k], "x_cont": torch.full_like(st.graphs[k]["x_cont"], float("nan"))}
  assert inter - g0
  rows2, _, _ = EM.predict_latent_root(model, st2, scaler, torch.device("cpu"), 16)
  assert rows2 == rows and all(math.isfinite(r["pred_log_speedup"]) for r in rows2)
  # explicit H-step rollout check for one H=2 row
  i = next(n for n, c in enumerate(chains) if len(c) == 2); c = chains[i]
  from models.dataset import collate_graphs as cg, collate_actions as ca
  with torch.no_grad():
    z0 = model.encoder(cg([st.graphs[st.rows[c[0]]["g_t"]]], [st.rows[c[0]]["gpu"]], scaler))
    zs = model.predictor.rollout(z0, [model.action_enc(ca([st.rows[j]["action"]])) for j in c])
    y, _ = model.critic(zs[-1], z0)
  assert len(zs) == 2 and math.isclose(rows[i]["pred_log_speedup"], float(y[0]), rel_tol=1e-4, abs_tol=1e-5)

# ======================================================================================================== Worker 4C: jepa_search
class CountingBackend(MockBackend):
  def __init__(self, rows, kh): super().__init__(rows, kh); self.n_beam4 = 0
  def beam4(self, kh): self.n_beam4 += 1; return super().beam4(kh)
  def close(self): self.closed = True

def _search_splits(kh, fam):
  return {"version": "splits-v1", "splits": {"train": [], "val": [], "test_ood": [kh]}, "kernel_to_family": {kh: fam}}

def _kh(rows): return Counter(r["kernel_hash"] for r in rows if r["step"] == 1).most_common(1)[0][0]

def test_jepa_search_beam4_cache(rows, jepa_model, scaler, tmp_path, monkeypatch):
  BC = _bench_card(); kh = _kh(rows); cache = tmp_path / "b4" / "beam4_cache.json"
  replaced = []
  real_replace = JS.os.replace
  monkeypatch.setattr(JS.os, "replace", lambda a, b: (replaced.append((str(a), str(b))), real_replace(a, b))[1])
  be = CountingBackend(rows, kh)
  s = JS.JepaBeamSearcher(jepa_model, scaler, be, mode="latent_rollout", top_k=2, horizon=2, beam_width=2, beam4_cache=cache)
  r1 = JS.run_search(s, [kh], "jepa_latent_k2", tmp_path / "a.json")
  assert be.n_beam4 == 1 and not r1["kernels"][0]["beam4_cached"]
  assert len(replaced) == 1 and replaced[0][1] == str(cache) and not list(cache.parent.glob("*.tmp"))   # tmp + os.replace
  c = json.loads(cache.read_text())
  assert set(c[kh]) >= {"wall_s", "us", "valid", "num_err", "reason", "replay"} and c[kh]["heuristic_us"] == be.heur
  be2 = CountingBackend(rows, kh)
  s2 = JS.JepaBeamSearcher(jepa_model, scaler, be2, mode="latent_rollout", top_k=2, horizon=2, beam_width=2, beam4_cache=cache)
  r2 = JS.run_search(s2, [kh], "jepa_latent_k2", tmp_path / "b.json")
  k1, k2 = r1["kernels"][0], r2["kernels"][0]
  assert be2.n_beam4 == 0 and k2["beam4_cached"] and len(replaced) == 1                 # hit: no beam4, no rewrite
  assert k2["beam4_best_us"] == k1["beam4_best_us"] and k2["beam4_wall_s"] == k1["beam4_wall_s"] == 10.0
  assert k2["heuristic_us"] == be2.heur and math.isclose(k2["beam4_heuristic_us_ratio"], 1.0)
  sp = _search_splits(kh, k2["model_family"])
  for r in (r1, r2):
    e = BC.eval_search(r, BC.SplitIndex(sp), "x", 0.95, 0.2)
    assert e["violations"] == [] and e["field_mismatches"] == [] and e["n_ood_kernels"] == 1 and e["role"] == "C"
    assert math.isfinite(r["kernels"][0]["num_err_max"])

def test_jepa_search_out_file_cli_pairs(rows, scaler, tmp_path, monkeypatch, synth_splits):
  BC = _bench_card(); kh = _kh(rows)
  ck = _toy_ckpt("jepa", tmp_path / "best_jepa.pt", synth_splits)
  calls = []
  def fake_backend(corpus, offline=False, use_nix=True, extra_args=None, **kw):
    calls.append(extra_args); return CountingBackend(rows, kh)
  monkeypatch.setattr(JS, "SubprocessBackend", fake_backend)
  monkeypatch.setenv("CUDA_VISIBLE_DEVICES", ""); monkeypatch.delenv("_JEPA_SEARCH_ORIG_CVD", raising=False)
  (tmp_path / "k.json").write_text(json.dumps([kh]))
  out = tmp_path / "out"
  for cal in ("cal", "nocal"):
    assert JS.main(["--checkpoint", str(ck), "--kernels", str(tmp_path / "k.json"), "--mode", "latent_rollout", "--top-k", "2",
                    "--calibrate" if cal == "cal" else "--no-calibrate", "--method", "jepa_latent_k4", "--out-dir", str(out),
                    "--out-file", f"search_bench_jepa_latent_k4_{cal}.json", "--beam4-cache", str(tmp_path / "b4.json"),
                    "--beam4-parallel", "3"]) == 0
  assert sorted(p.name for p in out.iterdir()) == ["search_bench_jepa_latent_k4_cal.json", "search_bench_jepa_latent_k4_nocal.json"]
  assert all(c[-2:] == ["--beam4-parallel", "3"] for c in calls)
  docs = [(str(p), json.loads(p.read_text())) for p in sorted(out.iterdir())]
  assert {d["method"] for _, d in docs} == {"jepa_latent_k4"} and {d["calibrated"] for _, d in docs} == {True, False}
  fam = docs[0][1]["kernels"][0]["model_family"]
  card = BC.build_card([], docs, _search_splits(kh, fam))
  assert any(c.get("search_method") == "jepa_latent_k4" for c in card["calibration"]) and card["n_mismatches"] == 0
  assert docs[1][1]["kernels"][0]["beam4_cached"]                         # second run reused the cache written by the first

@pytest.mark.parametrize("calibrate", [True, False])
def test_jepa_search_supervised_encoder_score(calibrate, rows, scaler, tmp_path):
  BC = _bench_card(); kh = _kh(rows)
  torch.manual_seed(0); sup = SupervisedGraphBaseline().eval()
  with pytest.raises(ValueError): JS.JepaBeamSearcher(sup, scaler, MockBackend(rows, kh), mode="latent_rollout")
  be = MockBackend(rows, kh)
  s = JS.JepaBeamSearcher(sup, scaler, be, mode="encoder_score", top_k=3, horizon=2, beam_width=2, calibrate=calibrate)
  method = JS.default_method(sup, "encoder_score", 3, calibrate)
  assert method.startswith("supervised_") and s.role == "B2"
  res = JS.run_search(s, [kh], method, tmp_path / f"search_bench_{method}.json")
  assert not res.get("errors"), res.get("errors")
  kr = res["kernels"][0]
  assert set(kr) >= KERNEL_FIELDS and 1 <= kr["num_compiled"] <= 3 and res["role"] == "B2"
  e = BC.eval_search(res, BC.SplitIndex(_search_splits(kh, kr["model_family"])), "x", 0.95, 0.2)
  assert e["role"] == "B2" and e["mode"] == "encoder_score" and e["field_mismatches"] == []

@pytest.mark.skipif(not JS.TG_PY.exists(), reason="tinygrad-target venv unavailable")
def test_tinygrad_parallel_is_contextvar():
  """Documents the BEAM=4 fairness finding: PARALLEL is a ContextVar (stock default = CPU count) so Context(PARALLEL=n) works."""
  code = ("import os; os.environ['PARALLEL']='0'\nfrom tinygrad.helpers import PARALLEL, ContextVar, Context, CPU_COUNT\n"
          "assert isinstance(PARALLEL, ContextVar) and PARALLEL.value == 0\n"
          "with Context(PARALLEL=3): assert PARALLEL.value == 3\nassert PARALLEL.value == 0\nprint(CPU_COUNT)")
  r = subprocess.run([str(JS.TG_PY), "-c", code], capture_output=True, text=True, env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
                     cwd=str(JEPA_LAB.parent / "tinygrad-target"), timeout=120)
  assert r.returncode == 0, r.stderr[-2000:]
  assert int(r.stdout.strip()) >= 1

# ======================================================================================================== Worker 4D: Ablation Round 1
import tomllib  # noqa: E402
from models.dataset import ChainDataset, make_loader  # noqa: E402
ABL1 = JEPA_LAB / "configs" / "phase2_jepa_ablation1.toml"

def _abl1_cfg(**train):
  cfg = tomllib.loads(ABL1.read_text())
  cfg["model"]["params"]["sig_num_slices"] = 64
  cfg["train"].update({"gpu_guard": False, **train})
  return cfg

def test_root_only_chains_one_per_row(store, scaler):
  ch = store.build_chains(max_h=4, root_only=True)
  assert len(ch) == len(store.rows) == len(ChainDataset(store, max_h=4, root_only=True))
  assert sorted(c["rows"][-1] for c in ch) == list(range(len(store.rows)))           # every row terminal exactly once
  assert all(1 <= c["H"] == len(c["rows"]) <= 4 for c in ch) and any(c["H"] == 2 for c in ch)
  assert all(store.rows[c["rows"][0]]["step"] == 0 for c in ch)                       # phase0: full ancestry -> rooted at step 0
  # every chain is the LONGEST suffix of the overlapping (Round 0) windows ending at that row
  longest = {}
  for c in store.build_chains(max_h=4): longest[c["rows"][-1]] = max(longest.get(c["rows"][-1], 0), c["H"])
  assert all(c["H"] == longest[c["rows"][-1]] for c in ch)
  assert len(store.build_chains(max_h=4)) > len(ch)                                   # default behavior unchanged (overlapping)
  # term_pos covers every row exactly once across a full epoch
  seen = []
  for b in make_loader(store, scaler, 37, True, max_h=4, seed=0, root_only=True):
    Hm = b["actions"]["op"].shape[1]
    assert b["term_pos"].numel() == len(b["meta"]) and b["step_mask"].view(-1)[b["term_pos"]].all()
    assert (b["prev_term_pos"] - b["prev_pos"] == 1).all() and b["prev_pos"].numel() == int((b["H"] >= 2).sum())
    assert (b["term_pos"] // Hm == torch.arange(len(b["meta"]))).all()
    seen += [m["transition_id"] for m in b["meta"]]
  assert sorted(seen) == sorted(r["transition_id"] for r in store.rows)

def test_jepa_ablation1_losses_backward(store, scaler):
  torch.manual_seed(0)
  m = JepaWorldModel(JepaConfig(terminal_critic_only=True, lambda_step_delta=1.0, invdyn_label_smoothing=0.05, sig_num_slices=64))
  ch = store.build_chains(max_h=4, root_only=True)
  b = collate_chains(store, [c for c in ch if c["H"] == 2][:12] + [c for c in ch if c["H"] == 1][:12], scaler)
  loss, logs = m.forward_losses(b)
  loss.backward()
  assert torch.isfinite(loss) and "l_delta" in logs and logs["l_delta"] > 0 and math.isfinite(logs["l_delta"])
  assert logs["l_y"] > 0 and logs["l_inv"] > 0 and logs["l_crit_true"] > 0
  assert int(logs["_pred"]["sm"].sum()) == 24                                          # critic only on terminal steps
  for name, mod in [("encoder", m.encoder), ("action_enc", m.action_enc), ("predictor", m.predictor), ("invdyn", m.invdyn), ("critic", m.critic)]:
    gs = [p.grad for p in mod.parameters() if p.grad is not None]
    assert gs and all(torch.isfinite(g).all() for g in gs) and sum(float(g.abs().sum()) for g in gs) > 0, name
  # defaults reproduce Round 0 exactly (no l_delta key, identical loss with/without the new batch keys)
  torch.manual_seed(0); m0 = JepaWorldModel(JepaConfig(sig_num_slices=64)).eval()
  b2 = {k: v for k, v in b.items() if k not in ("term_pos", "prev_pos", "prev_term_pos")}
  m0.sigreg.global_step.zero_(); l1, g1 = m0.forward_losses(b)            # SIGReg slices are seeded by its global_step
  m0.sigreg.global_step.zero_(); l2, g2 = m0.forward_losses(b2)
  assert "l_delta" not in g1 and float(l1.detach()) == float(l2.detach())
  # label smoothing reaches invdyn_loss
  from models.jepa_world_model import invdyn_loss
  pred = {"op": torch.tensor([[20.0, 0, 0, 0]]), "axis": torch.zeros(1, 16), "split_tgt": torch.zeros(1, 10),
          "split_top": torch.zeros(1), "log_arg": torch.zeros(1)}
  a = {"op": torch.tensor([1]), "axis": torch.tensor([-1]), "split_tgt": torch.tensor([0]), "split_top": torch.zeros(1), "log_arg": torch.zeros(1)}
  assert float(invdyn_loss(pred, a, 0.1)[0]) > float(invdyn_loss(pred, a)[0])

def test_train_ablation1_val_critic_pred_selection(tmp_path, synth_splits):
  from models import train as T
  from models.dataset import load_split_stores
  stores, scaler, _ = load_split_stores(PHASE0, synth_splits, limit=600)
  for s in stores: stores[s].rows = stores[s].rows[:96]
  recs = []
  cfg = _abl1_cfg(epochs=2, batch_size=32, max_steps_per_epoch=3)
  assert cfg["train"]["root_only"] and cfg["train"]["select_metric"] == "val_critic_pred" and cfg["model"]["params"]["terminal_critic_only"]
  res = T.train_torch(cfg, stores, scaler, tmp_path, torch.device("cpu"), recs.append)
  eps = [r for r in recs if "epoch" in r]
  assert len(eps) == 2 and all(r["select_metric"] == "val_critic_pred" for r in eps)
  for r in eps:
    assert math.isfinite(r["val_l_delta"])
    assert math.isclose(r["select_value"], r["val_l_y"] + r["val_l_valid"] + r["val_l_pred"] + 0.5 * r["val_l_delta"], rel_tol=1e-9)
  best = min(range(2), key=lambda i: eps[i]["select_value"])
  d = json.loads(Path(res["eval_preds"]).read_text()); validate_eval_preds(d)
  assert d["model"] == "jepa_ab1" and d["diagnostics"]["best_epoch"] == best and d["diagnostics"]["select_metric"] == "val_critic_pred"
  assert torch.load(res["checkpoint"], weights_only=False)["epoch"] == best
  assert {r["transition_id"] for r in d["splits"]["val"]["rows"]} == {r["transition_id"] for r in stores["val"].rows}
  assert len(d["splits"]["val"]["rows"]) == len(stores["val"].rows)
  # selector falls back to val loss when components are missing
  assert T.critic_pred_select({"l_y": None, "l_valid": 1.0, "l_pred": 1.0}, 7.0) == 7.0

@pytest.fixture(scope="module")
def eval_modes_ab1(tmp_path_factory, synth_splits):
  from models.train import build_model
  from models.dataset import load_split_stores
  d = tmp_path_factory.mktemp("eval_ab1")
  _, sc, _ = load_split_stores(PHASE0, synth_splits, limit=600, splits_wanted=("train",))
  cfg = _abl1_cfg(); torch.manual_seed(0); m = build_model(cfg)
  ck = d / "best_jepa_ab1.pt"
  torch.save({"model": m.state_dict(), "cfg": cfg, "scaler": sc.state_dict(), "epoch": 1}, ck)
  res = EM.main(["--checkpoint", str(ck), "--lance", str(PHASE0), "--splits", str(synth_splits), "--out-dir", str(d / "out"),
                 "--device", "cpu", "--limit", "600"])
  return d / "out", res, ck

def test_eval_modes_round0_and_ablation1(eval_modes_out, eval_modes_ab1, synth_splits):
  BC = _bench_card(); sp = json.loads(synth_splits.read_text()); sidx = BC.SplitIndex(sp)
  for tag, (d, res) in (("round0", eval_modes_out["jepa"][:2]), ("ab1", eval_modes_ab1[:2])):
    assert {Path(f).name for f in res["files"]} == EXPECTED_FILES["jepa"], tag
    for p in sorted(d.glob("eval_preds_*.json")):
      doc = json.loads(p.read_text()); validate_eval_preds(doc)
      e = BC.eval_preds(doc, sidx, str(p))
      assert e["violations"] == [] and e["regret_mismatches"] == 0, (tag, p, e["violations"][:3])
    for name in ("jepa_encoder", "jepa_latent_root", "jepa_hybrid"):
      cf = json.loads((d / f"counterfactual_offline_{name}.json").read_text())
      for s, v in cf["splits"].items():
        sq = v["sequential_top1_charged"]
        assert set(sq["overall"]) == {"2", "3", "4"} and sq["per_family"], (tag, name, s)
        for pk in v["per_kernel"]:
          for k, kk in pk["seq_top1"]["K"].items():
            assert kk["n_timed_cal"] == min(int(k), pk["n_candidates"]) and kk["calibrated"] >= -1e-12
    enc = json.loads((d / "eval_preds_jepa_encoder.json").read_text())
    assert enc["diagnostics"]["encoder_context"] == ("E(G_0) root of longest chain" if tag == "ab1" else "E(G_t)")

def test_encoder_root_context(eval_modes_ab1, synth_splits):
  """root_only checkpoints: jepa_encoder uses z0 = E(G_0); step-0 rows (H=1 chains) are identical to the E(G_t) variant."""
  model, scaler, cfg, _ = EM.load_checkpoint(eval_modes_ab1[2], torch.device("cpu"))
  st = EM.load_eval_stores(PHASE0, synth_splits, limit=600)[0]["val"]
  ra, za = EM.predict_h1(model, st, scaler, torch.device("cpu"), 16, "encoder", root_only=True, max_h=4)
  rb, zb = EM.predict_h1(model, st, scaler, torch.device("cpu"), 16, "encoder")
  assert [r["transition_id"] for r in ra] == [r["transition_id"] for r in rb] and za.shape == zb.shape
  s0 = [i for i, r in enumerate(ra) if r["step"] == 0]; s1 = [i for i, r in enumerate(ra) if r["step"] >= 1]
  assert s0 and s1
  assert all(math.isclose(ra[i]["pred_log_speedup"], rb[i]["pred_log_speedup"], rel_tol=1e-5, abs_tol=1e-6) for i in s0)
  assert any(abs(ra[i]["pred_log_speedup"] - rb[i]["pred_log_speedup"]) > 1e-6 for i in s1)

def test_sequential_top1_charged_protocol():
  def r(i, step, t, p, pv=0.9): return {"transition_id": str(i), "kernel_hash": "k", "model_family": "f", "step": step, "true_log_speedup": t,
                                        "pred_log_speedup": p, "true_valid": t is not None, "pred_valid_prob": pv}
  # top-1 overall predicted-valid is a step-1 row (row 4 has higher pred but is predicted invalid)
  rows = [r(0, 0, 0.1, 0.3), r(1, 0, 0.0, 0.2), r(2, 1, 0.9, 0.1), r(3, 1, 0.2, 0.6), r(4, 1, None, 0.9, 0.1)]
  res = EM.offline_counterfactual(rows, np.eye(5, dtype=np.float32), ks=(2, 3))
  pk = res["per_kernel"][0]
  assert pk["seq_top1"]["step"] == 1 and pk["seq_top1"]["observed"]
  assert math.isclose(pk["seq_top1"]["K"]["2"]["calibrated"], 0.9 - 0.2)        # slot 1 = row 3 (0.2) + top-1 of rest (row 0, 0.1)
  assert math.isclose(pk["seq_top1"]["K"]["2"]["uncalibrated"], 0.9 - 0.2)      # top-2 by pred: rows 4 (invalid), 3
  assert res["sequential_top1_charged"]["overall"]["3"]["n_kernels"] == 1

# ======================================================================================================== Worker 4E: Ablation Round 2
import torch.nn.functional as F  # noqa: E402
from models.dataset import KernelGroupBatchSampler  # noqa: E402
from models.jepa_world_model import critic_loss, pairwise_rank_loss  # noqa: E402
ABL2_C = JEPA_LAB / "configs" / "phase2_jepa_ablation2.toml"
ABL2_B2 = JEPA_LAB / "configs" / "phase2_supervised_ab2.toml"

def _abl2_cfg(path, **train):
  cfg = tomllib.loads(path.read_text())
  if cfg["model"]["kind"] == "jepa": cfg["model"]["params"]["sig_num_slices"] = 64
  cfg["train"].update({"gpu_guard": False, **train})
  return cfg

def test_ab2_configs_symmetric():
  c, b = tomllib.loads(ABL2_C.read_text()), tomllib.loads(ABL2_B2.read_text())
  assert (c["model"]["kind"], c["model"]["name"], b["model"]["kind"], b["model"]["name"]) == ("jepa", "jepa_ab2", "supervised", "supervised_ab2")
  assert b["model"]["eval_mode"] == "encoder"
  shared = ("d_model", "z_dim", "layers", "heads", "ffn_mult", "dropout", "head_hidden", "huber_delta", "valid_neg_weight", "lambda_rank")
  assert {k: c["model"]["params"][k] for k in shared} == {k: b["model"]["params"][k] for k in shared}
  assert b["model"]["params"]["dropout"] == 0.1 and b["model"]["params"]["valid_neg_weight"] == 5.0 and b["model"]["params"]["lambda_rank"] == 1.0
  for k, v in dict(lambda_sig=0.015, lambda_inv=0.15, invdyn_label_smoothing=0.05, lambda_pred=1.0, lambda_val=2.0, lambda_critic_true=1.0,
                   lambda_step_delta=0.5, terminal_critic_only=True).items(): assert c["model"]["params"][k] == v, k
  tk = ("seed", "epochs", "batch_size", "kernel_group_size", "lr", "weight_decay", "warmup_frac", "grad_clip", "select_metric", "monitor_ood", "gpu_guard")
  assert {k: c["train"][k] for k in tk} == {k: b["train"][k] for k in tk}
  assert c["train"]["monitor_ood"] is False and c["train"]["kernel_group_size"] == 4 and c["train"]["select_metric"] == "val_critic_rank"
  assert c["train"]["root_only"] and c["train"]["max_h"] == 4 and b["train"]["root_g0_for_h1"] and b["train"]["max_h"] == 1

@pytest.mark.parametrize("root_only,max_h", [(True, 4), (False, 1)])
def test_kernel_group_sampler_epoch_coverage(store, scaler, root_only, max_h):
  ds = ChainDataset(store, max_h=max_h, horizons=None if root_only else [1], root_only=root_only)
  want = sorted(tuple(c["rows"]) for c in ds.chains)
  ldr = make_loader(store, scaler, 32, True, max_h=max_h, horizons=None if root_only else [1], seed=7, root_only=root_only, kernel_group_size=4)
  assert isinstance(ldr.batch_sampler, KernelGroupBatchSampler)
  epochs = []
  for _ in range(2):
    n_b, n_pairs = 0, 0
    for b in ldr:
      n_b += 1; B = len(b["meta"])
      khs = [m["kernel_hash"] for m in b["meta"]]
      kid, first = b["kernel_ids"], b["root_g0_first_idx"]
      assert B <= 32 and b["kernel_group_size"] == 4 and kid.shape == (B,)
      assert len(first) == len(set(khs)) == int(kid.max()) + 1                          # one root per unique kernel
      assert (kid[first] == torch.arange(len(first))).all() and sorted(set(first.tolist())) == first.tolist()
      for i in range(B):
        for j in range(B): assert (khs[i] == khs[j]) == bool(kid[i] == kid[j])
      assert all(khs.index(khs[f]) == f for f in first.tolist())                         # FIRST occurrence
      n_pairs += sum(1 for i in range(B) for j in range(i + 1, B) if khs[i] == khs[j])
    epochs.append((n_b, n_pairs))
    assert n_b == len(ldr) and n_pairs > 0
  # exact once-per-epoch coverage straight from the sampler (2 epochs, different but deterministic orders)
  smp = KernelGroupBatchSampler(ds.chains, store, 32, 4, shuffle=True, seed=7)
  e0, e1 = list(smp), list(smp)
  for ep in (e0, e1):
    flat = [i for b in ep for i in b]
    assert sorted(tuple(ds.chains[i]["rows"]) for i in flat) == want and len(flat) == len(set(flat)) == len(ds)
    assert len(ep) == len(smp) and all(len(b) <= 32 for b in ep)
  assert e0 != e1 and KernelGroupBatchSampler(ds.chains, store, 32, 4, shuffle=True, seed=7).__iter__().__next__() == e0[0]
  # chunks: every batch is a concatenation of <= 8 same-kernel runs of <= 4 chains
  kh = lambda i: store.rows[ds.chains[i]["rows"][0]]["kernel_hash"]
  for b in e0:
    runs = [1]
    for x, y in zip(b, b[1:]): runs[-1:] = [runs[-1] + 1] if kh(x) == kh(y) and runs[-1] < 4 else [runs[-1], 1]
    assert len(runs) <= 8
  # shuffle=False is order-deterministic and still covers everything once
  ns = list(KernelGroupBatchSampler(ds.chains, store, 32, 4, shuffle=False))
  assert ns == list(KernelGroupBatchSampler(ds.chains, store, 32, 4, shuffle=False)) and sorted(i for b in ns for i in b) == list(range(len(ds)))

def test_root_g0_for_h1_context(store, scaler):
  ch = store.build_chains(max_h=1)
  assert len(ch) == len(store.rows) and all(c["H"] == 1 for c in ch)
  step0 = {}
  for r in store.rows:
    if len(r["applied"]) == 1: step0.setdefault(r["kernel_hash"], set()).add(r["g_t"])
  assert all(len(v) == 1 for v in step0.values())                                        # all step-0 rows share G_0
  deep = [c for c in ch if store.rows[c["rows"][0]]["step"] >= 1][:20]; s0 = [c for c in ch if store.rows[c["rows"][0]]["step"] == 0][:12]
  assert deep and s0
  for c in deep + s0:
    i = c["rows"][0]; assert store.root_graph_key(i) == next(iter(step0[store.rows[i]["kernel_hash"]]))
  assert any(store.root_graph_key(c["rows"][0]) != store.rows[c["rows"][0]]["g_t"] for c in deep)
  b = collate_chains(store, deep + s0, scaler, root_g0_for_h1=True)
  ref = collate_graphs([store.graphs[store.root_graph_key(c["rows"][0])] for c in deep + s0], [store.rows[c["rows"][0]]["gpu"] for c in deep + s0], scaler)
  assert torch.equal(b["g0"].x_cat, ref.x_cat) and torch.equal(b["g0"].x_cont, ref.x_cont) and torch.equal(b["g0"].edge_index, ref.edge_index)
  b0 = collate_chains(store, deep + s0, scaler)
  assert torch.equal(b["gnext"].x_cat, b0["gnext"].x_cat) and torch.equal(b["next_pos"], b0["next_pos"])   # G_{t+1} unchanged
  with pytest.raises(ValueError): collate_chains(store, [c for c in store.build_chains(max_h=4) if c["H"] == 2][:2], scaler, root_g0_for_h1=True)

def test_pairwise_rank_and_valid_neg_weight_units():
  yp = torch.tensor([0.0, 1.0, 5.0, 2.0], requires_grad=True); y = torch.tensor([1.0, 0.0, 3.0, 9.0])
  m = torch.tensor([True, True, True, False]); kid = torch.tensor([0, 0, 1, 1])
  l = pairwise_rank_loss(yp, y, m, kid, 1.0)                     # only (0, 1): (0-1) vs (1-0) -> |d| = 2 -> huber = 1.5
  assert math.isclose(float(l.detach()), 1.5); l.backward(); assert yp.grad.abs().sum() > 0 and yp.grad[2] == 0 and yp.grad[3] == 0
  # constant per-kernel bias cancels exactly
  y2 = torch.tensor([0.3, -0.2, 1.0, 0.4]); kk = torch.tensor([0, 0, 1, 1]); mm = torch.ones(4, dtype=torch.bool)
  assert float(pairwise_rank_loss(y2 + torch.tensor([0.9, 0.9, -2.0, -2.0]), y2, mm, kk)) < 1e-12
  z = pairwise_rank_loss(yp, y, m, torch.tensor([0, 1, 2, 3])); assert float(z.detach()) == 0.0 and z.requires_grad
  # valid_neg_weight: == 1 bit-identical to plain BCE mean; != 1 weights invalid rows per element
  v = torch.tensor([1.0, 0.0, 0.0, 1.0]); vl = torch.tensor([0.3, -0.4, 1.2, -2.0]); ym = v > 0.5
  _, _, a = critic_loss(yp.detach(), vl, y, v, ym); _, _, b = critic_loss(yp.detach(), vl, y, v, ym, 1.0, 1.0)
  assert torch.equal(a, F.binary_cross_entropy_with_logits(vl, v)) and torch.equal(a, b)
  _, _, c = critic_loss(yp.detach(), vl, y, v, ym, 1.0, 5.0)
  e = F.binary_cross_entropy_with_logits(vl, v, reduction="none") * torch.tensor([1.0, 5.0, 5.0, 1.0])
  assert torch.allclose(c, e.mean()) and float(c) > float(a)

def _first_batch(store, scaler, **kw):
  return next(iter(make_loader(store, scaler, 32, True, seed=0, **kw)))

def _grads_ok(mods):
  for name, mod in mods:
    gs = [p.grad for p in mod.parameters() if p.grad is not None]
    assert gs and all(torch.isfinite(g).all() for g in gs) and sum(float(g.abs().sum()) for g in gs) > 0, name

def test_ab2_losses_backward_jepa(store, scaler):
  from models.train import build_model
  torch.manual_seed(0); m = build_model(_abl2_cfg(ABL2_C))
  assert m.cfg.lambda_rank == 1.0 and m.cfg.valid_neg_weight == 5.0
  b = _first_batch(store, scaler, max_h=4, root_only=True, kernel_group_size=4)
  loss, logs = m.forward_losses(b); loss.backward()
  assert torch.isfinite(loss) and logs["l_rank"] > 0 and math.isfinite(logs["l_rank"]) and "l_delta" in logs
  K, M = len(b["root_g0_first_idx"]), b["gnext"].num_graphs
  assert K < len(b["meta"]) and logs["_z"].shape[0] == K + M                             # one z_0 per kernel in SIGReg
  _grads_ok([("encoder", m.encoder), ("action_enc", m.action_enc), ("predictor", m.predictor), ("invdyn", m.invdyn), ("critic", m.critic)])
  # backward compatibility: default config (lambda_rank=0, valid_neg_weight=1) ignores every new batch key bit-identically
  for cfgd in ({"sig_num_slices": 64}, {"sig_num_slices": 64, "terminal_critic_only": True, "lambda_step_delta": 1.0, "invdyn_label_smoothing": 0.05}):
    torch.manual_seed(0); m0 = JepaWorldModel(JepaConfig(**cfgd)).eval()
    torch.manual_seed(0); m1 = JepaWorldModel(JepaConfig(**cfgd, valid_neg_weight=1.0, lambda_rank=0.0)).eval()
    b1 = _first_batch(store, scaler, max_h=4, root_only=bool(cfgd.get("terminal_critic_only")))
    b2 = {k: v for k, v in b1.items() if k not in ("kernel_ids", "root_g0_first_idx", "kernel_group_size")}
    m0.sigreg.global_step.zero_(); l0, g0 = m0.forward_losses(b1)
    m1.sigreg.global_step.zero_(); l1, g1 = m1.forward_losses(b2)
    assert "l_rank" not in g0 and float(l0.detach()) == float(l1.detach()) and torch.equal(g0["_z"], g1["_z"])
    l0.backward(); l1.backward()
    # (CPU backward of threaded scatter/index_add is not bitwise-reproducible even run-to-run -> allclose for grads)
    assert all(torch.allclose(p.grad, q.grad, atol=1e-6) for p, q in zip(m0.parameters(), m1.parameters()) if p.grad is not None)

def test_ab2_losses_backward_supervised(store, scaler):
  from models.train import build_model
  torch.manual_seed(0); m = build_model(_abl2_cfg(ABL2_B2))
  assert m.lambda_rank == 1.0 and m.valid_neg_weight == 5.0
  b = _first_batch(store, scaler, max_h=1, horizons=[1], kernel_group_size=4, root_g0_for_h1=True)
  loss, logs = m.forward_losses(b); loss.backward()
  assert torch.isfinite(loss) and logs["l_rank"] > 0 and math.isfinite(logs["l_rank"])
  _grads_ok([("encoder", m.encoder), ("critic", m.critic)])
  # rank-only gradient is non-zero too
  m.zero_grad(); l_r = pairwise_rank_loss(m.critic(*m._z(b)[::-1])[0], b["y"][:, 0], b["y_mask"][:, 0], b["kernel_ids"]); l_r.backward()
  _grads_ok([("critic", m.critic)])
  # Round 0 B2 defaults: bit-identical with / without the new batch keys and with explicit defaults
  torch.manual_seed(0); s0 = SupervisedGraphBaseline().eval()
  torch.manual_seed(0); s1 = SupervisedGraphBaseline(valid_neg_weight=1.0, lambda_rank=0.0).eval()
  b1 = _first_batch(store, scaler, max_h=1, horizons=[1])
  b2 = {k: v for k, v in b1.items() if k not in ("kernel_ids", "root_g0_first_idx", "kernel_group_size")}
  l0, g0 = s0.forward_losses(b1); l1, g1 = s1.forward_losses(b2)
  assert "l_rank" not in g0 and float(l0.detach()) == float(l1.detach())

@pytest.mark.parametrize("cfg_path", [ABL2_C, ABL2_B2], ids=["jepa_ab2", "supervised_ab2"])
def test_train_ab2_smoke(cfg_path, tmp_path, synth_splits, monkeypatch):
  from models import train as T
  from models.dataset import load_split_stores
  stores, scaler, _ = load_split_stores(PHASE0, synth_splits, limit=600)
  for s in stores: stores[s].rows = stores[s].rows[:96]
  cfg = _abl2_cfg(cfg_path, epochs=2, batch_size=32, max_steps_per_epoch=3)
  assert cfg["train"]["monitor_ood"] is False and cfg["train"]["select_metric"] == "val_critic_rank" and cfg["train"]["kernel_group_size"] == 4
  calls, loaders = [], []
  real_eval, real_ml = T.evaluate, T.make_loader
  monkeypatch.setattr(T, "evaluate", lambda model, store, *a, **k: (calls.append((store.split, k)), real_eval(model, store, *a, **k))[1])
  monkeypatch.setattr(T, "make_loader", lambda *a, **k: (loaders.append(k), real_ml(*a, **k))[1])
  recs = []
  res = T.train_torch(cfg, stores, scaler, tmp_path, torch.device("cpu"), recs.append)
  kind = cfg["model"]["kind"]
  assert [c[0] for c in calls] == ["val", "val", "val", "test_ood"]                      # test_ood never touched during training
  assert all(c[1] == {"kernel_group_size": 4, "root_g0_for_h1": kind == "supervised"} for c in calls)
  assert loaders[0]["kernel_group_size"] == 4 and loaders[0]["root_g0_for_h1"] == (kind == "supervised")
  eps = [r for r in recs if "epoch" in r]
  assert len(eps) == 2 and all(r["ood_rollout_regret"] is None and r["ood_spearman"] is None for r in eps)
  for r in eps:
    assert r["select_metric"] == "val_critic_rank" and math.isfinite(r["val_l_rank"])
    want = r["val_l_y"] + r["val_l_valid"] + r["val_l_rank"] + ((r["val_l_pred"] + 0.5 * r["val_l_delta"]) if kind == "jepa" else 0.0)
    assert math.isclose(r["select_value"], want, rel_tol=1e-9)
  best = min(range(2), key=lambda i: eps[i]["select_value"])
  d = json.loads(Path(res["eval_preds"]).read_text()); validate_eval_preds(d)
  assert d["model"] == cfg["model"]["name"] and d["diagnostics"]["best_epoch"] == best and d["diagnostics"]["monitor_ood"] is False
  assert d["diagnostics"]["kernel_group_size"] == 4 and torch.load(res["checkpoint"], weights_only=False)["epoch"] == best
  assert len(d["splits"]["val"]["rows"]) == len(stores["val"].rows)
  assert T.critic_rank_select({"l_y": 1.0, "l_valid": 2.0, "l_rank": 0.5}, 9.0, "supervised") == 3.5
  assert T.critic_rank_select({"l_y": 1.0, "l_valid": 2.0, "l_rank": 0.5}, 9.0, "jepa") == 9.0                  # l_pred missing
  assert T.critic_rank_select({"l_y": 1.0, "l_valid": 2.0, "l_pred": 1.0, "l_delta": 2.0, "l_rank": 0.5}, 9.0) == 5.5

@pytest.fixture(scope="module")
def eval_modes_ab2(tmp_path_factory, synth_splits):
  from models.train import build_model
  from models.dataset import load_split_stores
  d = tmp_path_factory.mktemp("eval_ab2")
  _, sc, _ = load_split_stores(PHASE0, synth_splits, limit=600, splits_wanted=("train",))
  out = {}
  for tag, path in (("jepa", ABL2_C), ("supervised", ABL2_B2)):
    cfg = _abl2_cfg(path); torch.manual_seed(0); m = build_model(cfg)
    ck = d / f"best_{cfg['model']['name']}.pt"
    torch.save({"model": m.state_dict(), "cfg": cfg, "scaler": sc.state_dict(), "epoch": 3}, ck)
    res = EM.main(["--checkpoint", str(ck), "--lance", str(PHASE0), "--splits", str(synth_splits), "--out-dir", str(d / tag),
                   "--device", "cpu", "--limit", "600"])
    out[tag] = (d / tag, res, ck)
  return out

def test_eval_modes_ab2_hybrid_and_supervised_root(eval_modes_ab2, synth_splits):
  BC = _bench_card(); sp = json.loads(synth_splits.read_text()); sidx = BC.SplitIndex(sp)
  jd, jres, _ = eval_modes_ab2["jepa"]; sd, sres, sck = eval_modes_ab2["supervised"]
  assert {Path(f).name for f in jres["files"]} == EXPECTED_FILES["jepa"]
  assert {Path(f).name for f in sres["files"]} == {"eval_preds_supervised_ab2.json", "eval_preds_supervised_ab2_cal.json",
                                                   "counterfactual_offline_supervised_ab2.json"}
  docs = []
  for d in (jd, sd):
    for p in sorted(d.glob("eval_preds_*.json")):
      doc = json.loads(p.read_text()); validate_eval_preds(doc); docs.append((str(p), doc))
      e = BC.eval_preds(doc, sidx, str(p))
      assert e["violations"] == [] and e["regret_mismatches"] == 0, (p, e["violations"][:3])
      assert e["role"] == ("B2" if "supervised" in p.name else "C") and e["calibrated"] == p.name.endswith("_cal.json")
  card = BC.build_card(docs, [], sp)
  assert card["n_violations"] == 0 and card["n_mismatches"] == 0
  assert ("jepa_hybrid", "hybrid") in {(c["model"], c["mode"]) for c in card["calibration"]}
  # hybrid == 0.5 * (encoder + latent_root), row-aligned, from the single checkpoint
  h, e, r = (json.loads((jd / f"eval_preds_jepa_{n}.json").read_text()) for n in ("hybrid", "encoder", "latent_root"))
  assert h["model"] == "jepa_hybrid" and h["config"]["mode"] == "hybrid" and h["config"]["role"] == "C" and h["config"]["calibrated"] is False
  assert h["diagnostics"]["hybrid"]["of"] == ["jepa_encoder", "jepa_latent_root"]
  for s in ("val", "test_ood"):
    for a, b, c in zip(h["splits"][s]["rows"], e["splits"][s]["rows"], r["splits"][s]["rows"]):
      assert a["transition_id"] == b["transition_id"] == c["transition_id"]
      assert math.isclose(a["pred_log_speedup"], 0.5 * (b["pred_log_speedup"] + c["pred_log_speedup"]), rel_tol=1e-9, abs_tol=1e-12)
      assert math.isclose(a["pred_valid_prob"], 0.5 * (b["pred_valid_prob"] + c["pred_valid_prob"]), rel_tol=1e-9, abs_tol=1e-12)
  hc = json.loads((jd / "eval_preds_jepa_hybrid_cal.json").read_text()); assert hc["config"]["calibrated"] and hc["config"]["mode"] == "hybrid"
  cf = json.loads((jd / "counterfactual_offline_jepa_hybrid.json").read_text()); assert cf["mode"] == "hybrid" and set(cf["splits"]) == {"val", "test_ood"}
  # supervised_ab2: z0 = E(G_0) (step-0 root); step-0 rows identical to the E(G_t) context, deeper rows differ
  sdoc = json.loads((sd / "eval_preds_supervised_ab2.json").read_text())
  assert sdoc["diagnostics"]["encoder_context"] == "E(G_0) step-0 root" and sdoc["config"]["role"] == "B2"
  model, scaler, cfg, _ = EM.load_checkpoint(sck, torch.device("cpu"))
  st = EM.load_eval_stores(PHASE0, synth_splits, limit=600)[0]["val"]
  ra, _ = EM.predict_h1(model, st, scaler, torch.device("cpu"), 16, "encoder", root_g0_for_h1=True)
  rb, _ = EM.predict_h1(model, st, scaler, torch.device("cpu"), 16, "encoder")
  assert all(math.isclose(x["pred_log_speedup"], y["pred_log_speedup"], rel_tol=1e-5, abs_tol=1e-6) and x["transition_id"] == y["transition_id"]
             for x, y in zip(ra, sdoc["splits"]["val"]["rows"])) and len(ra) == len(sdoc["splits"]["val"]["rows"])
  s0 = [i for i, x in enumerate(ra) if x["step"] == 0]; s1 = [i for i, x in enumerate(ra) if x["step"] >= 1]
  assert s0 and s1 and all(math.isclose(ra[i]["pred_log_speedup"], rb[i]["pred_log_speedup"], rel_tol=1e-5, abs_tol=1e-6) for i in s0)
  assert any(abs(ra[i]["pred_log_speedup"] - rb[i]["pred_log_speedup"]) > 1e-6 for i in s1)

class TolBackend(MockBackend):
  """MockBackend + the helper's tolerance metadata (f32 outputs: TOL['f32'], no TC)."""
  def load(self, kh):
    return {**super().load(kh), "heuristic_tc_used": False, "heuristic_tol_atol": 1e-4, "heuristic_tol_rtol": 1e-3, "out_dtypes": ["f32"]}
  def time(self, kh, seqs):
    return [{**r, "tc_used": False, "tol_atol": 1e-4, "tol_rtol": 1e-3, "out_dtypes": ["f32"]} for r in super().time(kh, seqs)]

@pytest.mark.parametrize("calibrate", [True, False])
def test_jepa_search_hybrid_and_tolerances(calibrate, rows, jepa_model, scaler, tmp_path):
  BC = _bench_card(); kh = _kh(rows)
  torch.manual_seed(0); sup = SupervisedGraphBaseline().eval()
  with pytest.raises(ValueError): JS.JepaBeamSearcher(sup, scaler, MockBackend(rows, kh), mode="hybrid")
  with pytest.raises(ValueError): JS.JepaBeamSearcher(jepa_model, scaler, MockBackend(rows, kh), mode="bogus")
  be = TolBackend(rows, kh)
  s = JS.JepaBeamSearcher(jepa_model, scaler, be, mode="hybrid", top_k=4, horizon=2, beam_width=2, calibrate=calibrate)
  method = JS.default_method(jepa_model, "hybrid", 4, calibrate)
  assert method == f"jepa_hybrid_k4_{'cal' if calibrate else 'nocal'}" and s.role == "C"
  res = JS.run_search(s, [kh], method, tmp_path / f"search_bench_{method}.json")
  assert not res.get("errors"), res.get("errors")
  kr = res["kernels"][0]
  assert set(kr) >= KERNEL_FIELDS | {"num_tol_atol", "num_tol_rtol", "tc_used", "out_dtypes", "timed"} and res["mode"] == "hybrid"
  assert (kr["num_tol_atol"], kr["num_tol_rtol"], kr["tc_used"], kr["out_dtypes"]) == (1e-4, 1e-3, False, ["f32"])
  assert len(kr["timed"]) == kr["num_compiled"] == len(be.timed) and all(t["tol_atol"] == 1e-4 and t["out_dtypes"] == ["f32"] for t in kr["timed"])
  e = BC.eval_search(res, BC.SplitIndex(_search_splits(kh, kr["model_family"])), "x", 0.95, 0.2)
  assert e["mode"] == "hybrid" and e["role"] == "C" and e["field_mismatches"] == [] and e["violations"] == []
  # every hybrid candidate = 0.5 * (encoder view + latent view)
  info = be.load(kh)
  from models.dataset import gpu_spec_features
  gpu = gpu_spec_features(info["gpu_spec"]); z0 = s._encode([JS._decode(info["base_graph"])], gpu)
  s.beam_width = 12; cands = s._candidates_hybrid(kh, z0, gpu, None)
  d1 = [c for c in cands if c["depth"] == 1]; d2 = [c for c in cands if c["depth"] == 2]
  assert d1 and d2
  kids = {json.dumps(c["replay"]): c for c in be.expand(kh, [], with_graphs=True)}
  for c in d1:
    k = kids[json.dumps(c["replay"])]
    ze = s._encode([JS._decode(k["graph"])], gpu)
    with torch.no_grad(): zl = jepa_model.predictor(z0, s._act([k["action"]]))
    ye, _ = s._critic(ze, z0); yl, _ = s._critic(zl, z0)
    assert math.isclose(c["y"], 0.5 * (ye[0] + yl[0]), rel_tol=1e-5, abs_tol=1e-6)
    assert torch.allclose(c["z"], 0.5 * (ze[0] + zl[0]), atol=1e-5)
  c = d2[0]; a0 = kids[json.dumps(c["replay"][:1])]["action"]
  a1 = {json.dumps(k["replay"]): k for k in be.expand(kh, c["replay"][:1], with_graphs=True)}[json.dumps(c["replay"])]["action"]
  with torch.no_grad(): zl2 = jepa_model.predictor.rollout(z0, [s._act([a0]), s._act([a1])])[-1]
  assert math.isclose(c["y_lat"], float(s._critic(zl2, z0)[0][0]), rel_tol=1e-5, abs_tol=1e-6)   # latent view rolls from z0
  # fallback to the heuristic reports the heuristic's tolerances; plain MockBackend (no metadata) -> None, never a guess
  be2 = MockBackend(rows, kh); be2.heur = 1e-9
  kr2 = JS.run_search(JS.JepaBeamSearcher(jepa_model, scaler, be2, mode="encoder_score", top_k=2, calibrate=False), [kh], "jepa_x")["kernels"][0]
  assert kr2["fallback_heuristic"] and kr2["num_tol_atol"] is None and kr2["tc_used"] is None

@pytest.mark.skipif(not JS.TG_PY.exists(), reason="tinygrad-target venv unavailable")
def test_helper_tol_meta_matches_kernelbench():
  """_Helper._tol_meta reads the tolerance tg_worker.KernelBench.check_and_time enforces (W._tol + KernelBench.tc_tol), no GPU."""
  code = r'''
import sys, json
sys.path.insert(0, sys.argv[1]); sys.path.insert(0, sys.argv[2])
import tg_worker as W, jepa_search as JS
from tinygrad import dtypes
class KB:
  def __init__(self, outs, half): self.outs = list(outs); self.half_kind = half
  def _dt(self, i): return self.outs_dt[i]
  tc_tol = W.KernelBench.tc_tol
class H: W = W
def meta(dts, half, tc):
  kb = KB(range(len(dts)), half); kb.outs_dt = dts
  return JS._Helper._tol_meta(H(), kb, tc)
print(json.dumps({"f32": meta([dtypes.float32], None, False), "f32_tc_noh": meta([dtypes.float32], None, True),
                  "bf16_tc": meta([dtypes.float32], "bf16", True), "f16_tc": meta([dtypes.half], "f16", True),
                  "half_notc": meta([dtypes.half, dtypes.float32], "f16", False), "int": meta([dtypes.int32], None, False),
                  "none": JS._Helper._tol_meta(H(), None, True)}))
'''
  r = subprocess.run([str(JS.TG_PY), "-c", code, str(JEPA_LAB / "envs" / "tinygrad_rsi"), str(JEPA_LAB)], capture_output=True, text=True,
                     env={**os.environ, "CUDA_VISIBLE_DEVICES": ""}, cwd=str(JEPA_LAB.parent / "tinygrad-target"), timeout=120)
  assert r.returncode == 0, r.stderr[-2000:]
  d = json.loads(r.stdout.strip().splitlines()[-1])
  assert (d["f32"]["tol_atol"], d["f32"]["tol_rtol"], d["f32"]["tc_used"], d["f32"]["out_dtypes"], d["f32"]["tc_tol"]) == (1e-4, 1e-3, False, ["f32"], None)
  assert (d["f32_tc_noh"]["tol_atol"], d["f32_tc_noh"]["tc_tol"]) == (1e-4, None)            # TC on f32 operands: strict TOL
  assert (d["bf16_tc"]["tol_atol"], d["bf16_tc"]["tol_rtol"], d["bf16_tc"]["tc_tol"]) == (0.25, 0.05, [0.25, 0.05])
  assert (d["f16_tc"]["tol_atol"], d["f16_tc"]["tol_rtol"], d["f16_tc"]["out_dtypes"]) == (0.05, 0.02, ["f16"])
  assert (d["half_notc"]["tol_atol"], d["half_notc"]["tol_rtol"], d["half_notc"]["out_dtypes"]) == (1e-2, 1e-2, ["f16", "f32"])
  assert d["int"]["tol_atol"] is None and d["int"]["tol_rtol"] is None and d["int"]["out_dtypes"] == ["i32"]   # bit-exact
  assert d["none"] == {"tc_used": True, "tol_atol": None, "tol_rtol": None, "out_dtypes": [], "tc_tol": None}
