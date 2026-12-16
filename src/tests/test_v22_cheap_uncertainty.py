"""CPU-only tests for v2.2-2: B2_AB2_HeteroNLL (models/baselines.py + models/train.py), the cheap-uncertainty evaluator
(eval/eval_cheap_uncertainty.py) and the jepa_search.py cheap selective signals + deep-horizon timing breakdown.
NEVER touches the GPU (CUDA_VISIBLE_DEVICES="" before torch; mock helper backends; no tinygrad / CUDA in this process).

  CUDA_VISIBLE_DEVICES="" src/.venv/bin/pytest -q src/tests/test_v22_cheap_uncertainty.py
"""
from __future__ import annotations

import base64, hashlib, json, math, os, sys, time
from collections import Counter
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np
import pytest
import torch

JEPA_LAB = Path(__file__).resolve().parents[1]
for p in (JEPA_LAB, JEPA_LAB / "envs" / "tinygrad_rsi", JEPA_LAB / "tests"):
  if str(p) not in sys.path: sys.path.insert(0, str(p))
torch.set_num_threads(2)

from models.dataset import TraceStore, FeatureScaler, read_lance_rows, make_loader, load_split_stores, load_splits  # noqa: E402
from models.baselines import (SupervisedGraphBaseline, SupervisedHeteroNLLBaseline, HeteroCriticHead, hetero_gaussian_nll,  # noqa: E402
                              binary_entropy, is_hetero, validate_eval_preds, HETERO_MODEL_TYPE, LOG_VAR_MIN, LOG_VAR_MAX)
from models.jepa_world_model import JepaWorldModel, JepaConfig  # noqa: E402
import models.train as T  # noqa: E402
import eval.eval_abstention_curve as AC  # noqa: E402
import eval.eval_ensemble_uncertainty as EU  # noqa: E402
import eval.eval_cheap_uncertainty as CU  # noqa: E402
import jepa_search as JS  # noqa: E402
from test_selective_search_cpu import MockBackend, _synthetic_val_lance  # noqa: E402
from test_v21_ensemble_cpu import _split_lance, _virgin  # noqa: E402

PHASE0 = JEPA_LAB / "data" / "phase0_traces.lance"
pytestmark = pytest.mark.skipif(not PHASE0.exists(), reason="phase0_traces.lance not available")
SMALL = dict(d_model=32, z_dim=32, layers=1, heads=2, head_hidden=32)
JSMALL = dict(SMALL, d_action=16, pred_hidden=32, sig_num_slices=16)
TB_KEYS = {"load_s", "ast_materialize_s", "model_infer_s", "compile_and_time_s", "beam4_call_s", "other_s", "total_search_s"}


# ------------------------------------------------------------------------------------------------------------------ fixtures
@pytest.fixture(scope="module")
def rows():
  return read_lance_rows(PHASE0, limit=None)

@pytest.fixture(scope="module")
def scaler(rows):
  return FeatureScaler.fit(TraceStore(rows[:400], "train").train_gsums(), "train")

@pytest.fixture(scope="module")
def store(rows):
  return TraceStore(rows[:600], "train")

@pytest.fixture(scope="module")
def kh(rows):
  return Counter(r["kernel_hash"] for r in rows if r["step"] == 1).most_common(1)[0][0]

def _b2(seed, dropout=0.1):
  torch.manual_seed(seed); return SupervisedGraphBaseline(**SMALL, dropout=dropout).eval()

def _het(seed, dropout=0.1):
  torch.manual_seed(seed); return SupervisedHeteroNLLBaseline(**SMALL, dropout=dropout).eval()

def _jepa(seed):
  torch.manual_seed(seed); return JepaWorldModel(JepaConfig.from_dict({**JSMALL, "dropout": 0.1})).eval()

def _save(tmp, name, m, sc, kind, hetero=False, dropout=0.1):
  p = Path(tmp) / f"best_{name}.pt"
  params = {**(SMALL if kind == "supervised" else JSMALL), "dropout": dropout, **({"hetero_nll": True} if hetero else {})}
  ck = {"model": m.state_dict(), "scaler": sc.state_dict(), "epoch": 0,
        "cfg": {"model": {"kind": kind, "name": name, "params": params, **({"model_type": HETERO_MODEL_TYPE} if hetero else {})}, "train": {}}}
  if hetero: ck.update(model_type=HETERO_MODEL_TYPE, hetero_nll=True)
  torch.save(ck, p)
  return p

def _batch(store, scaler):
  return next(iter(make_loader(store, scaler, 32, True, seed=0, max_h=1, horizons=[1], kernel_group_size=4, root_g0_for_h1=True)))


# =========================================================================================================== HeteroNLL model
def test_hetero_forward_loss_and_grads(store, scaler):
  m = _het(0).train()
  b = _batch(store, scaler)
  loss, logs = m.forward_losses(b)
  assert torch.isfinite(loss) and all(math.isfinite(logs[k]) for k in ("l_nll", "l_huber", "l_valid", "l_y", "mean_log_var"))
  assert logs["l_y"] == logs["l_nll"] and "log_var" in logs["_pred"]
  loss.backward()
  for mod in (m.encoder, m.critic):
    gs = [p.grad for p in mod.parameters() if p.grad is not None]
    assert gs and all(torch.isfinite(g).all() for g in gs)
  # identical backbone / trunk to B2_AB2; only the last critic layer widens 2 -> 3
  b2 = _b2(0)
  assert {k: v.shape for k, v in b2.encoder.state_dict().items()} == {k: v.shape for k, v in m.encoder.state_dict().items()}
  assert m.critic.net[-1].out_features == 3 and b2.critic.net[-1].out_features == 2
  # log_var starts at exactly 0 (sigma = 1) and CriticHead contract (mu, logit) is preserved
  m.eval(); p = m.predict_chain(b)
  assert set(p) >= {"y", "valid_prob", "log_var", "pred_std"} and torch.allclose(p["pred_std"], torch.exp(0.5 * p["log_var"]))
  out = m.critic(torch.zeros(3, 32), torch.zeros(3, 32))
  assert isinstance(out, tuple) and len(out) == 2

def test_hetero_nll_formula_and_logvar_clamp():
  mu, y = torch.tensor([0.0, 1.0, 2.0]), torch.tensor([0.5, 1.0, -1.0]); lv = torch.tensor([0.0, -1.0, 2.0])
  mask = torch.tensor([True, True, False])
  ref = (0.5 * (torch.exp(-lv) * (y - mu) ** 2 + lv))[:2].mean()
  assert float(hetero_gaussian_nll(mu, lv, y, mask)) == pytest.approx(float(ref))
  tg = torch.nn.functional.gaussian_nll_loss(mu[:2], y[:2], torch.exp(lv[:2]), full=False)
  assert float(hetero_gaussian_nll(mu, lv, y, mask)) == pytest.approx(float(tg), rel=1e-5)
  z = hetero_gaussian_nll(mu, lv, y, torch.zeros(3, dtype=torch.bool))
  assert float(z) == 0.0
  h = HeteroCriticHead(8, 16)
  with torch.no_grad():
    h.net[-1].bias[2] = 1e4; assert float(h.forward_full(torch.randn(4, 8))[2].max()) == LOG_VAR_MAX
    h.net[-1].bias[2] = -1e4; assert float(h.forward_full(torch.randn(4, 8))[2].min()) == LOG_VAR_MIN
  assert (LOG_VAR_MIN, LOG_VAR_MAX) == (-6.0, 4.0)

def test_build_model_dispatch_and_exclusivity():
  cfg = {"model": {"kind": "supervised", "params": {**SMALL, "hetero_nll": True}}}
  m = T.build_model(cfg); assert is_hetero(m) and type(m).__name__ == "SupervisedHeteroNLLBaseline"
  assert type(T.build_model({"model": {"kind": "supervised", "params": dict(SMALL)}})).__name__ == "SupervisedGraphBaseline"
  assert is_hetero(T.build_model({"model": {"kind": "supervised", "model_type": HETERO_MODEL_TYPE, "params": dict(SMALL)}}))
  with pytest.raises(ValueError): T.build_model({"model": {"kind": "supervised", "params": {**SMALL, "hetero_nll": True, "lambda_sig": 0.01}}})
  c = T.variant_config(HETERO_MODEL_TYPE, seed=43)
  ab2 = T.load_config(T.AB2_SUPERVISED_CONFIG)
  assert c["model"]["name"] == "B2_AB2_HeteroNLL_f1_s43" and c["model"]["model_type"] == HETERO_MODEL_TYPE
  assert {k: v for k, v in c["model"]["params"].items() if k != "hetero_nll"} == ab2["model"]["params"] and c["model"]["params"]["hetero_nll"]
  assert {k: v for k, v in c["train"].items() if k not in ("seed", "monitor_ood")} == {k: v for k, v in ab2["train"].items() if k not in ("seed", "monitor_ood")}
  assert c["train"]["seed"] == 43 and c["train"]["monitor_ood"] is False

def test_hetero_train_checkpoint_roundtrip(tmp_path, rows):
  uri, sp, val, ood = _split_lance(tmp_path, rows)
  stores, scaler, _ = load_split_stores(uri, sp, limit=900)
  for s in stores: stores[s].rows = stores[s].rows[:120]
  cfg = {"model": {"kind": "supervised", "name": "het", "eval_mode": "encoder", "model_type": HETERO_MODEL_TYPE,
                   "params": {**SMALL, "dropout": 0.1, "hetero_nll": True, "valid_neg_weight": 5.0, "lambda_rank": 1.0}},
         "train": {"epochs": 2, "batch_size": 32, "max_steps_per_epoch": 2, "max_h": 1, "kernel_group_size": 4, "root_g0_for_h1": True,
                   "select_metric": "val_critic_rank", "monitor_ood": False, "seed": 42}}
  recs = []
  res = T.train_torch(cfg, stores, scaler, tmp_path, torch.device("cpu"), recs.append)
  eps = [r for r in recs if "epoch" in r]
  assert all(math.isfinite(r["val_l_nll"]) and r["val_l_y"] == pytest.approx(r["val_l_nll"]) for r in eps)
  ck = torch.load(res["checkpoint"], weights_only=False)
  assert ck["model_type"] == HETERO_MODEL_TYPE and ck["hetero_nll"] and ck["cfg"]["model"]["model_type"] == HETERO_MODEL_TYPE
  d = json.loads(Path(res["eval_preds"]).read_text()); validate_eval_preds(d)
  r0 = d["splits"]["val"]["rows"]
  assert r0 and all(r["pred_std"] == pytest.approx(math.exp(0.5 * r["pred_log_var"])) for r in r0)
  assert all(math.exp(0.5 * LOG_VAR_MIN) - 1e-9 <= r["pred_std"] <= math.exp(0.5 * LOG_VAR_MAX) + 1e-9 for r in r0)
  assert d["diagnostics"]["model_type"] == HETERO_MODEL_TYPE and "hetero_coverage_1sigma" in T.row_metrics(r0)
  # auto-detect + exact reload through every loader
  m1, sc1, cfg1 = JS.load_checkpoint(Path(res["checkpoint"]))
  from models.ssl_pretrain import load_ckpt_model
  m2, _, _ = load_ckpt_model(Path(res["checkpoint"]), torch.device("cpu"))
  assert is_hetero(m1) and is_hetero(m2) and JS.default_role(m1) == "B2" and JS.default_method(m1, "encoder_score", 4, True).startswith("supervised_")
  o1, o2 = CU.b2_outputs(m1, stores["val"], sc1), CU.b2_outputs(m2, stores["val"], sc1)
  assert np.allclose(o1["sigma"], o2["sigma"]) and np.allclose(o1["y"], o2["y"])
  ev = {r["transition_id"]: r for r in r0}
  for i, r in enumerate(stores["val"].rows[:20]):
    assert o1["sigma"][i] == pytest.approx(ev[r["transition_id"]]["pred_std"], rel=1e-4, abs=1e-5)
  # non-hetero eval_preds keep the exact 8-key schema
  base = T.row_metrics([{k: v for k, v in r.items() if k not in ("pred_std", "pred_log_var")} for r in r0])
  assert not any(k.startswith("hetero_") for k in base)

def test_train_cli_variant_and_sm120_guard(tmp_path, rows):
  uri, sp, *_ = _split_lance(tmp_path, rows)
  with pytest.raises(SystemExit): T.main(["--variant", HETERO_MODEL_TYPE, "--lance", str(uri), "--splits", str(sp), "--out-dir", str(tmp_path)])
  with pytest.raises(RuntimeError, match="gpu_ids"):
    T.main(["--variant", HETERO_MODEL_TYPE, "--lance", str(uri), "--splits", str(sp), "--out-dir", str(tmp_path), "--require-gpu-id", "GPU-other"])
  n = sum(1 for _ in read_lance_rows(uri))
  with pytest.raises(RuntimeError, match="rows"):
    T.main(["--variant", HETERO_MODEL_TYPE, "--lance", str(uri), "--splits", str(sp), "--out-dir", str(tmp_path),
            "--require-gpu-id", T.SM120_GPU_ID, "--expected-rows", str(n + 1)])
  res = T.main(["--variant", HETERO_MODEL_TYPE, "--lance", str(uri), "--splits", str(sp), "--out-dir", str(tmp_path), "--device", "cpu",
                "--require-gpu-id", T.SM120_GPU_ID, "--expect-rows", str(n), "--epochs", "1", "--max-steps-per-epoch", "1",
                "--limit", "300", "--seed", "44", "--no-gpu-guard"])
  summ = json.loads(Path(res["summary"]).read_text())
  assert summ["tag"] == "B2_AB2_HeteroNLL_f1_s44" and summ["provenance"]["rows"] == n and summ["model_type"] == HETERO_MODEL_TYPE
  assert Path(res["checkpoint"]).parent.name == "B2_AB2_HeteroNLL_f1_s44"
  ck = torch.load(res["checkpoint"], weights_only=False)
  assert ck["model_type"] == HETERO_MODEL_TYPE and ck["cfg"]["model"]["params"]["d_model"] == 256 and ck["cfg"]["train"]["epochs"] == 1


# ======================================================================================================= cheap signals: units
def test_valid_entropy_exact_values():
  assert float(binary_entropy(np.array([0.5]))[0]) == pytest.approx(math.log(2))
  for p in (0.0, 1e-15, 1.0, 1 - 1e-15):
    assert float(binary_entropy(np.array([p]))[0]) < 1e-9
  assert float(binary_entropy(np.array([1e-6]))[0]) < 2e-5
  ps = np.linspace(0.01, 0.99, 25)
  assert np.allclose(binary_entropy(ps), binary_entropy(1 - ps)) and np.all(binary_entropy(ps) <= math.log(2) + 1e-12)
  assert np.allclose(binary_entropy(torch.tensor(ps)).numpy(), binary_entropy(ps), atol=1e-6)

def test_mahalanobis_math_and_train_only_guard(rows, scaler, monkeypatch):
  rng = np.random.default_rng(0); Z = rng.normal(size=(500, 4)) * [1, 2, 3, 4] + 5
  st = CU.fit_mahalanobis(Z, "ridge", 0.0)
  from scipy.spatial.distance import mahalanobis
  x = rng.normal(size=(3, 4))
  assert np.allclose(CU.mahalanobis_distance(x, st), [mahalanobis(a, st["mu"], st["precision"]) for a in x])
  assert CU.mahalanobis_distance(st["mu"][None], st)[0] == pytest.approx(0.0, abs=1e-9)
  lw = CU.fit_mahalanobis(Z, "ledoit_wolf"); assert 0 <= lw["shrinkage"] <= 1
  # strict train-only: val / test / virgin hashes never enter the fit
  ks = sorted({r["kernel_hash"] for r in rows}); tr, va, te = set(ks[:10]), set(ks[10:20]), set(ks[20:30])
  sets = {"train": tr, "val": va, "test_ood": te}
  assert CU.assert_train_only(tr, sets)["n_fit_kernels"] == 10
  with pytest.raises(RuntimeError, match="non-train"): CU.assert_train_only(tr | {ks[12]}, sets)
  with pytest.raises(AssertionError): CU.assert_train_only(tr, sets, virgin_hashes={ks[0]})
  with pytest.raises(AssertionError): CU.assert_train_only(tr, {"train": tr, "val": va | {ks[0]}, "test_ood": te})
  st_val = TraceStore([r for r in rows if r["kernel_hash"] in va], "val")
  with pytest.raises(RuntimeError, match="not 'train'"): CU.fit_mahalanobis_train(_b2(0), st_val, scaler, sets)
  seen = {}
  orig = CU.fit_mahalanobis
  def spy(Zt, *a, **k):
    seen["n"] = len(Zt); return orig(Zt, *a, **k)
  monkeypatch.setattr(CU, "fit_mahalanobis", spy)
  st_tr = TraceStore([r for r in rows if r["kernel_hash"] in tr], "train")
  out = CU.fit_mahalanobis_train(_b2(0), st_tr, scaler, sets, method="ridge")
  uniq = {(r["g_t1"] if r["g_t1"] is not None else st_tr.root_graph_key(i), tuple(r["gpu_raw"])) for i, r in enumerate(st_tr.rows)}
  assert seen["n"] == len(uniq) == out["n_fit"] and out["fit_split"] == "train"
  assert out["fit_kernel_hashes_sha256"] == hashlib.sha256("\n".join(sorted(tr)).encode()).hexdigest()

def test_mc_dropout_determinism_and_variance(store, scaler):
  m = _b2(3, dropout=0.2)
  a = CU.mc_dropout_outputs(m, store, scaler, T=10, seed=7)
  b = CU.mc_dropout_outputs(m, store, scaler, T=10, seed=7)
  c = CU.mc_dropout_outputs(m, store, scaler, T=10, seed=8)
  assert a["Y"].shape == (10, len(store.rows)) and np.array_equal(a["Y"], b["Y"]) and not np.array_equal(a["Y"], c["Y"])
  assert (a["std_y"] > 0).mean() > 0.95 and a["n_forward_passes"] == 10
  assert all(not mod.training for mod in m.modules())                     # fully restored to eval
  with CU.mc_dropout_mode(m) as drops:                                     # ONLY nn.Dropout modules in train mode
    assert drops and all(mod.training == isinstance(mod, torch.nn.Dropout) for mod in m.modules())
  det = CU.b2_outputs(m, store, scaler)
  assert np.allclose(det["y"], EU.b2_row_predictions(m, store, scaler)["y"])          # exact AB2 root view
  with pytest.raises(ValueError): CU.mc_dropout_outputs(_b2(3, dropout=0.0), store, scaler, T=3)


# ==================================================================================================== evaluator integration
@pytest.fixture(scope="module")
def cheap_env(tmp_path_factory, rows):
  tmp = tmp_path_factory.mktemp("cheap")
  ks = sorted({r["kernel_hash"] for r in rows})
  vk = set(ks[-6:])
  base_rows = [r for r in rows if r["kernel_hash"] not in vk]
  uri, sp, val, ood = _split_lance(tmp, base_rows)
  vuri, vlock, vhs = _virgin(tmp, [r for r in rows if r["kernel_hash"] in vk], n_k=6)
  sc = FeatureScaler.fit(TraceStore(base_rows[:400], "train").train_gsums(), "train")
  cks = {"jepa": [_save(tmp, "jepa_a", _jepa(10), sc, "jepa")],
         "het": [_save(tmp, f"het_s{s}", _het(s), sc, "supervised", hetero=True) for s in (42, 43)],
         "b2": [_save(tmp, f"b2_s{s}", _b2(s), sc, "supervised") for s in (42, 43, 44)]}
  return dict(tmp=tmp, uri=uri, sp=sp, vuri=vuri, vlock=vlock, cks=cks, n=sum(1 for _ in read_lance_rows(uri)))

def _run(env, **kw):
  c = env["cks"]
  return CU.run(jepa_ckpts=c["jepa"], hetero_ckpts=c["het"], b2_ckpts=c["b2"], lance_uri=env["uri"], splits_path=env["sp"],
                n_boot=200, mc_samples=3, latency_repeats=1, latency_rows=60, multi_seed_max=2, **kw)

def test_cheap_uncertainty_end_to_end_and_virgin_ledger(cheap_env):
  env = cheap_env; tmp = env["tmp"]
  stats = tmp / "maha_stats.json"; ledger = tmp / "v22_virgin_ledger.json"
  res = _run(env, expected_rows=env["n"], save_maha_stats=stats, virgin_lance=env["vuri"], virgin_lock=env["vlock"], virgin_ledger=ledger)
  json.dumps(res, allow_nan=False)
  assert set(res["splits"]) == {"val", "test_ood", "virgin_ood"} and res["data"]["provenance"]["rows"] == env["n"]
  te = res["splits"]["test_ood"]; sig = te["signals"]
  want = {"jepa_div[jepa_a]", "hetero_sigma[het_s42]", "hetero_sigma[het_s43]", "valid_entropy[b2_s42]", "valid_entropy[b2_s43]",
          "mahalanobis[b2_s42]", "mahalanobis[b2_s43]", "mc_dropout_std[b2_s42]", "mc_dropout_std[b2_s42]@mc_mean",
          "mc_dropout_std[b2_s43]", "mc_dropout_std[b2_s43]@mc_mean", "b2_ensemble_std", "random"}
  assert want == set(sig)
  cost = {k: v["cost_multiplier"] for k, v in sig.items()}
  assert cost["jepa_div[jepa_a]"] == cost["hetero_sigma[het_s42]"] == cost["valid_entropy[b2_s42]"] == cost["mahalanobis[b2_s42]"] == 1
  assert cost["mc_dropout_std[b2_s42]"] == 3 and cost["b2_ensemble_std"] == 3
  for k, v in sig.items():
    assert set(v["risk_at_coverage"]) == {"1.0", "0.9", "0.8", "0.7", "0.5"} and v["aurc"] is not None
    assert {"regret_gt_0.15", "regret_gt_0.25", "selected_invalid", "selected_lt1x_or_invalid"} <= set(v["flags"])
    if k != "random": assert {"aurc_mse", "aurc_mae", "flag_invalid_transition"} <= set(v["transition"])
  assert set(te["multi_seed"]["hetero_sigma"]["members"]) == {"het_s42", "het_s43"} and te["multi_seed"]["hetero_sigma"]["aurc"]["n"] == 2
  assert any(k.startswith("valid_entropy[b2_s42] vs jepa_div[jepa_a]") for k in te["paired_vs_reference"])
  c = te["paired_vs_reference"]["b2_ensemble_std vs jepa_div[jepa_a]"]
  assert len(c["delta_aurc_ci95"]) == 2 and c["delta_aurc"] == pytest.approx(c["aurc_A"] - c["aurc_B"])
  lat = res["latency"]
  assert lat["mc_dropout_std[b2_s42]"]["forward_multiplier"] == 3 and lat["b2_ensemble_std"]["forward_multiplier"] == 3
  assert all(v["ms_per_100_graphs_median"] > 0 and len(v["ms_per_100_graphs_iqr"]) == 2 for v in lat.values())
  # leakage audit: calibration VAL-only, Mahalanobis train-only
  assert res["leakage_audit"]["test_ood_kernels_in_calibration"] == 0 and res["leakage_audit"]["mahalanobis_train_disjoint"]
  sets = load_splits(env["sp"])["_sets"]
  assert res["mahalanobis"]["fits"]["b2_s42"]["fit_kernel_hashes_sha256"] == hashlib.sha256("\n".join(sorted(sets["train"])).encode()).hexdigest()
  st = CU.load_mahalanobis_stats(stats)
  assert st["checkpoint_sha256"] == CU._sha_file(env["cks"]["b2"][0]) and st["precision"].shape == (32, 32)
  # dedicated one-shot ledger: every (method, checkpoint_sha256) pair recorded; a re-run is refused
  led = json.loads(ledger.read_text())
  pairs = {(e["method"], e["checkpoint_sha256"]) for e in led["entries"]}
  assert ("jepa_div", CU._sha_file(env["cks"]["jepa"][0])) in pairs and ("mc_dropout", CU._sha_file(env["cks"]["b2"][0])) in pairs
  assert ("b2_ensemble_std", CU._sha_file(env["cks"]["b2"][2])) in pairs and ("mahalanobis", CU._sha_file(env["cks"]["b2"][2])) not in pairs
  with pytest.raises(RuntimeError, match="already evaluated"):
    _run(env, virgin_lance=env["vuri"], virgin_lock=env["vlock"], virgin_ledger=ledger)
  assert json.loads(ledger.read_text()) == led                              # refused run wrote nothing
  md = CU.markdown_summary(res); assert "virgin_ood" in md and "b2_ensemble_std" in md

def test_v22_ledger_unit_and_path_guards(tmp_path):
  for bad in (tmp_path / "runs/track_c/x/v22_ledger.json", tmp_path / "virgin_eval_ledger.json", tmp_path / "v21_virgin_ledger.json"):
    with pytest.raises(RuntimeError, match="LEDGER GUARD"): CU.check_v22_ledger_path(bad)
  led_p = CU.check_v22_ledger_path(tmp_path / "v22_virgin_ledger.json")
  pairs = [("valid_entropy", "a" * 64), ("mahalanobis", "a" * 64)]
  led = CU.v22_ledger_check(led_p, pairs, False); CU.v22_ledger_add(led_p, led, pairs, {"tool": "t"})
  with pytest.raises(RuntimeError): CU.v22_ledger_check(led_p, [("valid_entropy", "a" * 64)], False)
  CU.v22_ledger_check(led_p, [("valid_entropy", "b" * 64), ("mc_dropout", "a" * 64)], False)       # new pairs OK
  assert CU.v22_ledger_check(led_p, pairs, True)["entries"]                                         # forced (logged by caller)
  with pytest.raises(RuntimeError, match="v22"):
    CU.run(jepa_ckpts=[], hetero_ckpts=[], b2_ckpts=[Path("x.pt")], lance_uri=Path("l"), splits_path=Path("s"),
           virgin_lance=Path("v"), virgin_lock=Path("k"), virgin_ledger=tmp_path / "runs/track_c/virgin_eval_ledger.json")
  assert not (tmp_path / "runs/track_c/virgin_eval_ledger.json").exists()

def test_virgin_guard_refuses_virgin_as_main_lance(tmp_path):
  with pytest.raises(RuntimeError, match="VIRGIN GUARD"): CU.load_stores(tmp_path / "virgin_ood_traces.lance", tmp_path / "s.json")


# =================================================================================================== jepa_search: CLI wiring
def test_cli_parsing_new_flags_and_defaults(monkeypatch, tmp_path):
  got = []
  monkeypatch.setattr(JS, "controller_main", lambda a: got.append(a) or 0)
  JS.main(["--checkpoint", "x.pt", "--kernels", "k.json"])
  a = got[-1]
  assert a.selective_signal == "divergence" and a.mc_samples == 10 and a.mc_seed == 0 and a.mahalanobis_stats is None
  assert a.timing_breakdown is True and a.max_latent_nodes == 4096 and a.beam_width == 4 and a.horizon == 2
  for s in ("jepa_div", "b2_ensemble_std", "hetero_nll", "mahalanobis", "valid_entropy", "mc_dropout"):
    JS.main(["--checkpoint", "x.pt", "--kernels", "k.json", "--selective-signal", s, "--mahalanobis-stats", "m.json", "--mc-samples", "10",
             "--beam-width", "16", "--horizon", "8", "--no-timing-breakdown", "--max-latent-nodes", "20000"])
    assert got[-1].selective_signal == s and got[-1].beam_width == 16 and got[-1].horizon == 8 and not got[-1].timing_breakdown
  with pytest.raises(SystemExit): JS.main(["--checkpoint", "x.pt", "--kernels", "k.json", "--selective-signal", "bogus"])

def _searcher(model, sc, backend, **kw):
  kw.setdefault("calibrate", False)
  mode = kw.pop("mode", "encoder_score")
  return JS.JepaBeamSearcher(model, sc, backend, mode, kw.pop("top_k", 2), kw.pop("horizon", 2), kw.pop("beam_width", 4), **kw)

def test_selective_signal_wiring_and_values(rows, kh, scaler):
  b2 = _b2(0); het = _het(1)
  # default: v2.1 record schema + additive timing fields only
  r0 = _searcher(b2, scaler, MockBackend(rows, kh)).search_kernel(kh, beam4=False)
  assert TB_KEYS <= set(r0) and "selective_signal" not in r0 and "top1_signal_s" not in r0
  assert r0["total_search_s"] == r0["method_wall_s"] and r0["model_infer_s"] > 0 and r0["ast_materialize_s"] > 0
  assert r0["ast_materialize_s"] + r0["model_infer_s"] + r0["compile_and_time_s"] <= r0["total_search_s"] + 1e-6
  r_off = _searcher(b2, scaler, MockBackend(rows, kh), timing_breakdown=False).search_kernel(kh, beam4=False)
  assert not (TB_KEYS & set(r_off)) and {k: v for k, v in r_off.items() if "_s" not in k and k != "timed"} == \
         {k: v for k, v in r0.items() if k not in TB_KEYS and "_s" not in k and k != "timed"}
  # aliases map onto the v2.1 canonical signals
  s = _searcher(_jepa(5), scaler, MockBackend(rows, kh), mode="latent_rollout", selective_signal="jepa_div")
  assert s.selective_signal == "divergence" and not s._v21
  # cheap signals: value at s* equals the direct definition; escalation (expand_k) at tau = 0
  def run_sig(model, sig, **kw):
    be = MockBackend(rows, kh)
    s = _searcher(model, scaler, be, selective_mode="expand_k", selective_tau=0.0, selective_expand_k=3, selective_signal=sig, **kw)
    return s, s.search_kernel(kh, beam4=False), be
  s, r, _ = run_sig(b2, "valid_entropy")
  assert r["selective_signal"] == "valid_entropy" and r["escalated"] and r["selective_k_used"] == 3 and r["top1_signal_s"] >= 0
  z0, z1, p1 = _top1_view(s, b2, rows, kh, scaler, r)
  assert r["signal_value"] == pytest.approx(float(binary_entropy(np.array([p1]))[0]), rel=1e-5)
  s, r, _ = run_sig(het, "hetero_nll")
  z0, z1, _ = _top1_view(s, het, rows, kh, scaler, r)
  with torch.no_grad(): lv = het.critic.forward_full(z1, z0)[2]
  assert r["signal_value"] == pytest.approx(float(torch.exp(0.5 * lv)[0]), rel=1e-5) and r["escalation_reason"] == "hetero_nll > tau"
  rng = np.random.default_rng(0)
  st = {"mu": rng.normal(size=32), "precision": np.eye(32), "fit_split": "train", "checkpoint_sha256": "x"}
  s, r, _ = run_sig(b2, "mahalanobis", mahalanobis_stats=st)
  z0, z1, _ = _top1_view(s, b2, rows, kh, scaler, r)
  assert r["signal_value"] == pytest.approx(float(np.linalg.norm(z1[0].numpy() - st["mu"])), rel=1e-5)
  _, ra, _ = run_sig(b2, "mc_dropout", mc_samples=5, mc_seed=3)
  _, rb, _ = run_sig(b2, "mc_dropout", mc_samples=5, mc_seed=3)
  assert ra["signal_value"] > 0 and ra["signal_value"] == pytest.approx(rb["signal_value"]) and all(not m.training for m in b2.modules())
  # JEPA latent_rollout supports valid_entropy / mahalanobis / mc_dropout
  for sig, kw in (("valid_entropy", {}), ("mahalanobis", {"mahalanobis_stats": st}), ("mc_dropout", {"mc_samples": 3})):
    _, r, _ = run_sig(_jepa(6), sig, mode="latent_rollout", **kw)
    assert r["signal_value"] is not None and math.isfinite(r["signal_value"]) and TB_KEYS <= set(r)
  # fail-closed wiring
  with pytest.raises(ValueError): _searcher(b2, scaler, MockBackend(rows, kh), selective_signal="hetero_nll", selective_mode="expand_k", selective_tau=1.0)
  with pytest.raises(ValueError): _searcher(b2, scaler, MockBackend(rows, kh), selective_signal="mahalanobis", selective_mode="expand_k", selective_tau=1.0)
  with pytest.raises(ValueError): _searcher(_b2(0, 0.0), scaler, MockBackend(rows, kh), selective_signal="mc_dropout", selective_mode="expand_k", selective_tau=1.0)
  with pytest.raises(ValueError): _searcher(b2, scaler, MockBackend(rows, kh), selective_signal="valid_entropy", ensemble_models=[(b2, scaler), (_b2(1), scaler)])
  # selective_mode none: diagnostic value, no escalation, no routing cost in method_wall
  r = _searcher(b2, scaler, MockBackend(rows, kh), selective_signal="valid_entropy").search_kernel(kh, beam4=False)
  assert r["signal_value"] is not None and not r["escalated"] and r["selective_signal"] == "valid_entropy"

def _top1_view(s, model, rows, kh, scaler, rec):
  """Recompute z0 = E(G_0), z1 = E(G_s*) and p(s*) for the pre-timing top-1 candidate s* (= first timed schedule; sequential off)."""
  be = MockBackend(rows, kh)
  info = be.load(kh)
  from models.dataset import gpu_spec_features
  gpu = gpu_spec_features(info["gpu_spec"])
  rep = rec["timed"][0]["replay"]
  g = JS._decode(be.validate(kh, [rep], with_graphs=True)[0]["graph"])
  s.model = model
  z = s._encode([JS._decode(info["base_graph"]), g], gpu)
  with torch.no_grad(): y, v = model.critic(z[1:], z[:1])
  return z[:1], z[1:], float(torch.sigmoid(v)[0])

def test_val_calibration_new_signals(tmp_path, rows, scaler):
  uri, sp, val, ood = _synthetic_val_lance(tmp_path, rows)        # test_ood graphs are undecodable: any read would crash
  st = {"mu": np.zeros(32), "precision": np.eye(32), "fit_split": "train", "checkpoint_sha256": "abc"}
  cases = [(_b2(0), "encoder_score", "valid_entropy", {}), (_het(1), "encoder_score", "hetero_nll", {}),
           (_b2(0), "encoder_score", "mahalanobis", {"mahalanobis_stats": st}), (_b2(0), "encoder_score", "mc_dropout", {"mc_samples": 3}),
           (_jepa(2), "latent_rollout", "valid_entropy", {}), (_jepa(2), "latent_rollout", "mahalanobis", {"mahalanobis_stats": st}),
           (_jepa(2), "latent_rollout", "mc_dropout", {"mc_samples": 3})]
  for m, mode, sig, kw in cases:
    tau, meta = JS.calibrate_selective_tau(m, scaler, 0.9, val_lance=uri, splits_path=sp, search_mode=mode, max_h=2, signal=sig, **kw)
    assert math.isfinite(tau) and meta["signal"] == sig and meta["q"] == 0.9 and meta["test_ood_rows_read"] == 0
    assert meta["train_rows_read"] == 0 and meta["n_val_kernels_with_signal"] >= 1 and meta["gpu_ids_seen"] == [JS.DEFAULT_5060TI_GPU_ID]
    assert all(not mod.training for mod in m.modules()) and "eval" not in m.__dict__
  t1, _ = JS.calibrate_selective_tau(_b2(0), scaler, 0.9, val_lance=uri, splits_path=sp, search_mode="encoder_score", signal="mc_dropout", mc_samples=3)
  t2, _ = JS.calibrate_selective_tau(_b2(0), scaler, 0.9, val_lance=uri, splits_path=sp, search_mode="encoder_score", signal="mc_dropout", mc_samples=3)
  assert t1 == t2                                                           # deterministic MC seeds
  with pytest.raises(ValueError): JS.calibrate_selective_tau(_b2(0), scaler, 0.9, val_lance=uri, splits_path=sp, search_mode="encoder_score", signal="hetero_nll")

def test_cli_calibrate_only_valid_entropy(tmp_path, rows, scaler):
  uri, sp, *_ = _synthetic_val_lance(tmp_path, rows)
  ck = _save(tmp_path, "b2cli", _b2(0), scaler, "supervised")
  rc = JS.main(["--checkpoint", str(ck), "--mode", "encoder_score", "--selective-calibrate-only", "--selective-signal", "valid_entropy",
                "--selective-q-val", "0.9", "--val-lance", str(uri), "--splits", str(sp), "--out-dir", str(tmp_path), "--out-file", "cal.json"])
  d = json.loads((tmp_path / "cal.json").read_text())
  assert rc == 0 and d["selective_calibration"]["signal"] == "valid_entropy" and d["selective_calibration"]["source"] == "val_quantile"
  with pytest.raises(SystemExit):
    JS.main(["--checkpoint", str(ck), "--mode", "encoder_score", "--selective-calibrate-only", "--selective-signal", "mahalanobis",
             "--selective-q-val", "0.9", "--val-lance", str(uri), "--splits", str(sp), "--out-dir", str(tmp_path)])
  bad = tmp_path / "m.json"
  CU.save_mahalanobis_stats(bad, {"mu": np.zeros(32), "precision": np.eye(32), "fit_split": "train"}, checkpoint=_save(tmp_path, "other", _b2(9), scaler, "supervised"))
  with pytest.raises(SystemExit, match="fit for checkpoint"):
    JS.main(["--checkpoint", str(ck), "--mode", "encoder_score", "--selective-calibrate-only", "--selective-signal", "mahalanobis",
             "--mahalanobis-stats", str(bad), "--selective-q-val", "0.9", "--val-lance", str(uri), "--splits", str(sp), "--out-dir", str(tmp_path)])


# ======================================================================================== deep-horizon (beam=16, H=8) dry run
class DeepMockBackend:
  """Synthetic unbounded schedule tree: every prefix has `fanout` legal children with UNIQUE real G_{t+1} graphs (phase0 blobs) and
  real opt_action dicts, so encoder_score dedup never prunes; time() sleeps to emulate compile + timing."""
  def __init__(self, rows, fanout=3, sleep_s=0.002):
    self.base = next(r for r in rows if r["step"] == 0)
    self.blobs = [b for b in dict.fromkeys(bytes(r["uop_graph_t1"]) for r in rows if r["uop_graph_t1"]) if b != bytes(self.base["uop_graph_t"])]
    self.acts = [r["opt_action"] for r in rows if r["opt_action"]][:64]
    self.fanout, self.sleep_s, self.assigned, self.expanded_depths, self.timed = fanout, sleep_s, {}, [], []
  def _blob(self, rep):
    k = json.dumps(rep)
    if k not in self.assigned: self.assigned[k] = self.blobs[len(self.assigned) % len(self.blobs)]
    return self.assigned[k]
  def load(self, kh):
    b64 = base64.b64encode(bytes(self.base["uop_graph_t"])).decode()
    return {"kernel_hash": kh, "model_family": "synthetic", "gpu_spec": self.base["gpu_spec"], "heuristic_us": 100.0, "base_graph": b64,
            "heur_graph": b64, "heur_opts": []}
  def expand(self, kh, prefix, with_graphs=True):
    self.expanded_depths.append(len(prefix)); out = []
    for j in range(self.fanout):
      rep = list(prefix) + [["UPCAST", len(prefix), j]]
      out.append({"replay": rep, "action": self.acts[(len(prefix) * self.fanout + j) % len(self.acts)],
                  "graph": base64.b64encode(self._blob(rep)).decode() if with_graphs else None})
    return out
  def validate(self, kh, seqs, with_graphs=False):
    return [{"ok": True, "graph": base64.b64encode(self._blob(q)).decode() if with_graphs else None} for q in seqs]
  def time(self, kh, seqs):
    res = []
    for q in seqs:
      time.sleep(self.sleep_s); self.timed.append(q)
      us = 100.0 / (1.0 + 0.01 * (int(hashlib.sha256(json.dumps(q).encode()).hexdigest()[:4], 16) % 50))
      res.append({"replay": q, "valid": True, "us": us, "num_err": 0.0, "reason": ""})
    return res
  def beam4(self, kh): raise AssertionError("beam4 must not be called in the dry run")

@pytest.mark.parametrize("mode", ["encoder_score", "latent_rollout"])
def test_deep_horizon_beam16_h8_dry_run(mode, rows, scaler, tmp_path):
  be = DeepMockBackend(rows)
  assert len(be.blobs) >= 16 * 3 * 8 + 3
  model = _b2(0) if mode == "encoder_score" else _jepa(1)
  s = JS.JepaBeamSearcher(model, scaler, be, mode, 4, 8, 16, True)
  res = JS.run_search(s, ["deadbeef"], "dry", tmp_path / "out.json", beam4=False)
  assert not res.get("errors") and res["horizon"] == 8 and res["beam_width"] == 16
  r = res["kernels"][0]
  assert max(be.expanded_depths) == 7                                       # depth-8 children were generated
  assert r["num_candidates_scored"] == 3 + 3 * sum(min(16, 3 ** d) for d in range(1, 8))
  assert r["num_compiled"] == 4 and len(be.timed) == 4 and TB_KEYS <= set(r) and res["timing_breakdown_fields"]
  assert r["compile_and_time_s"] >= 4 * be.sleep_s and r["model_infer_s"] > 0 and r["ast_materialize_s"] > 0
  assert r["ast_materialize_s"] + r["model_infer_s"] + r["compile_and_time_s"] <= r["total_search_s"] + 1e-6
  assert r["total_search_s"] == pytest.approx(r["method_wall_s"]) and r["other_s"] >= 0
  if mode == "latent_rollout": assert r["graph_decode_s"] < r["ast_materialize_s"] + 1e-9
  json.loads((tmp_path / "out.json").read_text())
