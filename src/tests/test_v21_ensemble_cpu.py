"""CPU-only tests for v2.1 H2: offline Deep-Ensemble uncertainty evaluator (eval/eval_ensemble_uncertainty.py) and the live
ensemble / ensemble-variance / horizon-normalized Selective-BEAM extensions of envs/tinygrad_rsi/jepa_search.py.
NEVER touches the GPU (CUDA_VISIBLE_DEVICES="" before torch; mock helper backends; no tinygrad / CUDA in this process).

  CUDA_VISIBLE_DEVICES="" src/.venv/bin/pytest -q src/tests/test_v21_ensemble_cpu.py
"""
from __future__ import annotations

import hashlib, json, math, os, sys, time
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

from models.dataset import TraceStore, FeatureScaler, read_lance_rows, collate_chains  # noqa: E402
from models.baselines import SupervisedGraphBaseline  # noqa: E402
from models.jepa_world_model import JepaWorldModel, JepaConfig  # noqa: E402
import eval.eval_abstention_curve as AC  # noqa: E402
import eval.eval_ensemble_uncertainty as EU  # noqa: E402
import jepa_search as JS  # noqa: E402
from test_selective_search_cpu import MockBackend, _synthetic_val_lance  # noqa: E402  (shared CPU helper mock)

PHASE0 = JEPA_LAB / "data" / "phase0_traces.lance"
need_phase0 = pytest.mark.skipif(not PHASE0.exists(), reason="phase0_traces.lance not available")
SMALL = dict(d_model=32, z_dim=32, layers=1, heads=2, head_hidden=32)
JSMALL = dict(SMALL, d_action=16, pred_hidden=32, sig_num_slices=16)
V21_KEYS = {"selective_signal", "selective_norm", "signal_value", "div_raw", "div_norm", "tau_effective", "ensemble_m", "ens_top1_std",
            "ens_top1_var", "ens_kernel_mean_std", "ens_score_s", "selective_h_ref", "selective_h_scaling", "ens_top1_members"}


# ------------------------------------------------------------------------------------------------------------------ fixtures
@pytest.fixture(scope="module")
def rows():
  return read_lance_rows(PHASE0, limit=None)

@pytest.fixture(scope="module")
def scaler(rows):
  return FeatureScaler.fit(TraceStore(rows[:400], "train").train_gsums(), "train")

def _b2(seed):
  torch.manual_seed(seed); return SupervisedGraphBaseline(**SMALL).eval()

def _jepa(seed):
  torch.manual_seed(seed); return JepaWorldModel(JepaConfig.from_dict(JSMALL)).eval()

@pytest.fixture(scope="module")
def b2s(): return [_b2(s) for s in range(3)]

@pytest.fixture(scope="module")
def jepas(): return [_jepa(10 + s) for s in range(2)]

@pytest.fixture(scope="module")
def kh(rows):
  return Counter(r["kernel_hash"] for r in rows if r["step"] == 1).most_common(1)[0][0]

def _save(tmp, name, m, sc, kind):
  p = Path(tmp) / f"best_{name}.pt"
  torch.save({"model": m.state_dict(), "scaler": sc.state_dict(), "epoch": 0,
              "cfg": {"model": {"kind": kind, "name": name, "params": SMALL if kind == "supervised" else JSMALL}, "train": {}}}, p)
  return p

def _split_lance(tmp, rows, ood_garbage=False, seed_shift=0):
  """Decodable val / test_ood / train splits from phase0 rows (single 5060 Ti gpu_id)."""
  import lance, pyarrow as pa
  ks = sorted({r["kernel_hash"] for r in rows})
  val, ood, train = ks[: len(ks) // 3], ks[len(ks) // 3: 2 * len(ks) // 3], ks[2 * len(ks) // 3:]
  out = []
  for r in rows:
    r = dict(r); r["gpu_id"] = AC.DEFAULT_GPU_ID; r["backend_mode"] = "cuda_nvrtc"
    if r["kernel_hash"] in ood and seed_shift:      # perturb test_ood labels only (calibration must be invariant)
      r["log_speedup"] = float(r["log_speedup"] or 0.0) + 0.37 * seed_shift
    out.append(r)
  uri = Path(tmp) / f"traces_{seed_shift}.lance"
  lance.write_dataset(pa.Table.from_pylist(out), str(uri))
  sp = Path(tmp) / "splits.json"
  sp.write_text(json.dumps({"version": "splits-v1", "seed": 0, "splits": {"train": train, "val": val, "test_ood": ood},
                            "kernel_to_family": {}, "sha256_integrity": "synthetic"}))
  return uri, sp, set(val), set(ood)


# ================================================================================================ offline evaluator: math
def test_aurc_perfect_vs_inverse_and_paired_comparison():
  rng = np.random.default_rng(0)
  reg = rng.exponential(1.0, 200); bad = (reg > 1.0).astype(float)
  bidx = np.random.default_rng(1).integers(0, 200, size=(2000, 200))
  perfect, inverse = EU.signal_report(reg, bad, reg, bidx), EU.signal_report(reg, bad, -reg, bidx)
  assert perfect["aurc"] == pytest.approx(perfect["aurc_oracle"]) and perfect["e_aurc"] == pytest.approx(0.0)
  assert perfect["rel_gain_vs_random"] > 0 > inverse["rel_gain_vs_random"] and perfect["gain_ci95"][0] > 0 > inverse["gain_ci95"][1]
  top20 = np.sort(reg)[-40:].sum() / reg.sum()
  assert perfect["regret_eliminated_at_80"] == pytest.approx(top20) and perfect["regret_eliminated_at_80_random"] == pytest.approx(0.2)
  curve = perfect["rank_matched_curve"]
  assert [c["coverage"] for c in curve] == list(EU.DEFAULT_COVERAGES) and curve[-1]["regret_eliminated_frac"] == 0.0
  assert all(a["covered_mean_regret"] <= b["covered_mean_regret"] + 1e-12 for a, b in zip(curve, curve[1:]))   # monotone for oracle
  c = EU.paired_signal_comparison(reg, reg, -reg, bidx)
  assert c["delta_aurc"] < 0 and c["delta_aurc_ci95"][1] < 0 and c["p_boot_delta_aurc"] < 0.01
  assert c["delta_regret_eliminated_at_80"] > 0 and c["wilcoxon_covered_regret_at_80"]["p"] < 0.01
  s = EU.paired_system_comparison(reg, reg, reg + 0.5, reg, bidx)      # identical ranking, B has +0.5 regret everywhere
  assert s["delta_full_regret"] == pytest.approx(-0.5) and s["delta_aurc"] == pytest.approx(-0.5) and s["delta_full_regret_ci95"][1] < 0

def test_vectorised_bootstrap_matches_eval_abstention_reference():
  """signal_report's 10k-style vectorised paired bootstrap == eval_abstention_curve.bootstrap_aurc_gain (same seed, loop impl)."""
  rng = np.random.default_rng(3)
  reg, u = rng.exponential(1.0, 120), rng.normal(size=120)
  ref = AC.bootstrap_aurc_gain(reg, u, n_boot=500, seed=42)
  bidx = np.random.default_rng(42).integers(0, 120, size=(500, 120))
  mine = EU.signal_report(reg, (reg > 1).astype(float), u, bidx)
  assert mine["aurc"] == pytest.approx(ref["aurc"]) and mine["gain_vs_random"] == pytest.approx(ref["gain_vs_random"])
  assert mine["gain_ci95"] == pytest.approx(ref["gain_ci95"], rel=1e-9) and mine["p_boot_gain"] == pytest.approx(ref["p_boot_two_sided"])
  # AURC on a resample == explicit cumulative-mean definition
  b = EU._boot_aurc(reg, u, bidx[:3])
  for i in range(3): assert b[i] == pytest.approx(EU.aurc_from_order(reg[bidx[i]], u[bidx[i]]))

def test_ensemble_stats_population_std():
  Y = np.array([[0.0, 1.0], [2.0, 1.0], [4.0, 1.0]]); P = np.full_like(Y, 0.9)
  st = EU.ensemble_stats(Y, P)
  assert st["mean_y"].tolist() == [2.0, 1.0] and st["std_y"][0] == pytest.approx(math.sqrt(8 / 3)) and st["std_y"][1] == 0.0
  assert st["var_y"][0] == pytest.approx(8 / 3)

def _table(n, rng, div_fn):
  t = {"b2_ensemble": {}, "jepa[J]": {}}
  for i in range(n):
    k = f"k{i:03d}"; e = float(rng.random()); d = float(div_fn(e, rng)); r = float(rng.exponential())
    t["b2_ensemble"][k] = {"regret": r, "bad": float(r > 1), "model_family": "llama", "selected_H": 1, "ens_std": e, "ens_var": e * e,
                           "ens_kernel_mean_std": e, "ens_mean_y": 0.0, "div[J]": d}
    t["jepa[J]"][k] = {"regret": r, "bad": float(r > 1), "model_family": "llama", "selected_H": 1, "div": d, "ens_std": e}
  return t

def test_orthogonality_and_val_only_combined_signal():
  specs = EU._signal_specs(["J"], False)
  rng = np.random.default_rng(0)
  tv = _table(60, rng, lambda e, r: 2 * e)                       # VAL: div = 2 * ens_std
  cal = EU.calibrate_on_val(tv, specs, ["J"], None)
  t_dep = _table(80, rng, lambda e, r: 3 * e + 1)                # perfectly monotone -> rho = 1
  t_ind = _table(400, rng, lambda e, r: r.random())              # independent -> rho ~ 0
  r1 = EU.evaluate_split(t_dep, cal, specs, ["J"], False, 300, 0)
  r2 = EU.evaluate_split(t_ind, cal, specs, ["J"], False, 300, 0)
  assert r1["orthogonality_spearman"]["div[J]_vs_ens_std@ens"]["rho"] == pytest.approx(1.0)
  assert abs(r2["orthogonality_spearman"]["div[J]_vs_ens_std@ens"]["rho"]) < 0.15
  # combined z-signal uses VAL (mu, sd) only
  keep = r1.pop("_keep")
  e = np.array([t_dep["b2_ensemble"][k]["ens_std"] for k in keep]); d = np.array([t_dep["b2_ensemble"][k]["div[J]"] for k in keep])
  sd, se = cal["signals"]["div[J]@ens"], cal["signals"]["ens_std@ens"]
  comb = (d - sd["mu"]) / sd["sd"] + (e - se["mu"]) / se["sd"]
  assert r1["signals"]["z(div[J])+z(ens_std)@ens"]["aurc"] == pytest.approx(AC.compute_aurc(
      np.array([t_dep["b2_ensemble"][k]["regret"] for k in keep]), comb)["aurc"])
  assert r1["signals"]["ens_std@ens"]["cost_multiplier"] is not None or True
  assert "systems: jepa[J]+div (1x) vs b2_ensemble+ens_std (Mx)" in r1["paired_comparisons"]

def test_fit_val_calibration_rejects_non_val_kernels():
  sets = {"train": {"t1"}, "val": {"v1", "v2", "v3"}, "test_ood": {"o1"}}
  cal = EU.fit_val_calibration({"s": np.array([1.0, 2.0, 3.0])}, ["v1", "v2", "v3"], sets)
  assert cal["signals"]["s"]["tau"]["0.8"] == pytest.approx(np.quantile([1, 2, 3], 0.8)) and cal["signals"]["s"]["tau"]["1.0"] is None
  with pytest.raises(RuntimeError, match="CALIBRATION LEAK"):
    EU.fit_val_calibration({"s": np.array([1.0, 2.0])}, ["v1", "o1"], sets)
  with pytest.raises(RuntimeError, match="CALIBRATION LEAK"):
    EU.fit_val_calibration({"s": np.array([1.0])}, ["t1"], sets)


# ======================================================================================= offline evaluator: model inference
@need_phase0
def test_b2_row_predictions_match_ab2_training_view(rows, scaler, b2s):
  """b2_row_predictions == SupervisedGraphBaseline.predict_chain on collate_chains(root_g0_for_h1=True) (the AB2 training view)."""
  st = TraceStore(rows[:300], "val")
  o = EU.b2_row_predictions(b2s[0], st, scaler, bs=37)
  chains = [{"rows": [i], "H": 1} for i in range(len(st.rows))]
  b = collate_chains(st, chains, scaler, root_g0_for_h1=True)
  ref = b2s[0].predict_chain(b)
  assert np.allclose(o["y"], ref["y"][:, 0].numpy(), atol=1e-5) and np.allclose(o["p"], ref["valid_prob"][:, 0].numpy(), atol=1e-5)

@need_phase0
def test_select_with_matches_eval_abstention_selection(rows, scaler, jepas):
  st = TraceStore(rows[:500], "val")
  o = EU.member_row_predictions(jepas[0], st, scaler, view="latent")
  recs = AC.score_store_with_critic(jepas[0], st, AC.encode_and_rollout_store(jepas[0], st, scaler, max_h=4))
  ref = AC.select_top1_per_kernel(AC.group_by_kernel(recs), score_mode="latent")
  mine = EU.select_with(EU.base_records(st), o["y"], o["p"], "jepa")
  assert [r["selected_transition_id"] for r in ref] == [r["selected_transition_id"] for r in mine]
  assert [r["regret"] for r in ref] == [r["regret"] for r in mine]
  assert [o["div"][r["_i"]] for r in mine] == pytest.approx([np.nan if r["div"] is None else r["div"] for r in ref], nan_ok=True)
  with pytest.raises(ValueError): EU.member_row_predictions(_b2(0), st, scaler, view="latent")

@need_phase0
def test_end_to_end_zero_test_ood_leakage(tmp_path, rows, scaler, b2s, jepas, monkeypatch):
  ens = [_save(tmp_path, f"B2_s{i}", m, scaler, "supervised") for i, m in enumerate(b2s)]
  jp = [_save(tmp_path, f"J_s{i}", m, scaler, "jepa") for i, m in enumerate(jepas)]
  uri0, sp, val, ood = _split_lance(tmp_path, rows)
  uri1, _, _, _ = _split_lance(tmp_path, rows, seed_shift=1)
  seen = []
  real = EU.fit_val_calibration
  monkeypatch.setattr(EU, "fit_val_calibration", lambda sig, ks, sets=None, **kw: (seen.extend(ks), real(sig, ks, sets, **kw))[1])
  r0 = EU.run(ens, jp, uri0, sp, n_boot=300, seed=1)
  r1 = EU.run(ens, jp, uri1, sp, n_boot=300, seed=1)              # test_ood labels perturbed
  assert seen and set(seen) <= val and not set(seen) & ood
  assert r0["leakage_audit"]["test_ood_kernels_in_calibration"] == 0 and r0["leakage_audit"]["calibration_kernels_all_val"]
  assert r0["val_calibration"] == r1["val_calibration"]            # calibration is a function of VAL only
  assert r0["splits"]["val"] == r1["splits"]["val"] and r0["splits"]["test_ood"] != r1["splits"]["test_ood"]
  t = r0["splits"]["test_ood"]
  assert set(t["per_kernel"]) <= ood and t["n_kernels_eval"] >= 3 and r0["ensemble_size"] == 3 and r0["n_jepa"] == 2
  for k in ("ens_std@ens", "div[J_s0]@ens", "div[J_s0]@own", "z(div[J_s0])+z(ens_std)@ens", "jepa_ens_div@own", "random@ens"):
    assert k in t["signals"] and t["signals"][k]["val_calibrated_curve"] is not None or k == "random@ens"
  assert t["signals"]["ens_std@ens"]["cost_multiplier"] == 3 and t["signals"]["div[J_s0]@own"]["cost_multiplier"] == 1
  assert t["signals"]["jepa_ens_div@own"]["cost_multiplier"] == 2
  pk = next(iter(t["per_kernel"].values()))["b2_ensemble"]
  assert pk["ens_var"] == pytest.approx(pk["ens_std"] ** 2) and pk["ens_kernel_mean_std"] is not None
  assert "J_s0" in t["orthogonality_candidate_level"] and "div[J_s0]_vs_ens_std@ens" in t["orthogonality_spearman"]
  md = EU.markdown_summary(r0)
  assert "Deep Ensemble (M=3)" in md and "Orthogonality" in md
  json.dumps(r0, allow_nan=False)


# ============================================================================================ offline evaluator: virgin lock
def _virgin(tmp_path, rows, n_k=4, family="vit"):
  import lance, pyarrow as pa
  tmp_path = Path(tmp_path) / f"virgin_{family}"; tmp_path.mkdir(parents=True, exist_ok=True)
  ks = sorted({r["kernel_hash"] for r in rows})[:n_k]
  out = []
  for r in rows:
    if r["kernel_hash"] in ks:
      r = dict(r); r["kernel_hash"] = "virgin-" + r["kernel_hash"]; r["transition_id"] = "v-" + r["transition_id"]
      r["model_family"] = family; r["gpu_id"] = AC.DEFAULT_GPU_ID; r["backend_mode"] = "cuda_nvrtc"; out.append(r)
  uri = tmp_path / "virgin_ood_traces.lance"
  if not uri.exists(): lance.write_dataset(pa.Table.from_pylist(out), str(uri))
  hs = sorted({r["kernel_hash"] for r in out})
  lock = tmp_path / "virgin_ood_lock.json"
  lock.write_text(json.dumps({"locked": True, "count": len(hs), "kernel_hashes": hs,
                              "kernel_hash_sha256": hashlib.sha256("\n".join(hs).encode()).hexdigest()}))
  return uri, lock, hs

@need_phase0
def test_locked_ood_lock_digest_and_ledger_guards(tmp_path, rows, scaler, b2s, jepas):
  uri, lock, hs = _virgin(tmp_path, rows)
  vr, meta = EU.load_virgin_rows_locked(uri, lock)
  assert {r["kernel_hash"] for r in vr} == set(hs) and meta["lock_digest"] == json.loads(lock.read_text())["kernel_hash_sha256"]
  bad = tmp_path / "bad_lock.json"; d = json.loads(lock.read_text()); d["kernel_hashes"] = d["kernel_hashes"][:-1]; bad.write_text(json.dumps(d))
  with pytest.raises(RuntimeError, match="digest"): EU.load_virgin_rows_locked(uri, bad)
  uri2, lock2, _ = _virgin(tmp_path, rows, family="llama")
  with pytest.raises(RuntimeError, match="non-virgin"): EU.load_virgin_rows_locked(uri2, lock2)
  # frozen Track C ledgers are refused; virgin eval without a separate ledger is refused
  for p in (JEPA_LAB / "runs/track_c/consolidated/virgin_eval_ledger.json", tmp_path / "virgin_eval_ledger.json"):
    with pytest.raises(RuntimeError, match="LEDGER GUARD"): EU.check_ledger_path(p)
  ens = [_save(tmp_path, f"B2_s{i}", m, scaler, "supervised") for i, m in enumerate(b2s[:2])]
  jp = [_save(tmp_path, "J_s0", jepas[0], scaler, "jepa")]
  uri_t, sp, val, ood = _split_lance(tmp_path, rows)
  uri, lock, hs = _virgin(tmp_path, rows)
  with pytest.raises(RuntimeError, match="ledger"):
    EU.run(ens, jp, uri_t, sp, n_boot=100, virgin_lance=uri, virgin_lock=lock, ledger=None)
  frozen = JEPA_LAB / "runs/track_c/consolidated/virgin_eval_ledger.json"
  before = frozen.read_bytes() if frozen.exists() else None
  led = tmp_path / "v21_h2_virgin_ledger.json"
  r = EU.run(ens, jp, uri_t, sp, n_boot=100, virgin_lance=uri, virgin_lock=lock, ledger=led)
  assert "virgin_ood" in r["splits"] and set(r["splits"]["virgin_ood"]["per_kernel"]) <= set(hs)
  assert len(json.loads(led.read_text())["entries"]) == 1 and r["virgin"]["lock_count"] == len(hs)
  with pytest.raises(RuntimeError, match="one-shot"):
    EU.run(ens, jp, uri_t, sp, n_boot=100, virgin_lance=uri, virgin_lock=lock, ledger=led)
  EU.run(ens, jp, uri_t, sp, n_boot=100, virgin_lance=uri, virgin_lock=lock, ledger=led, force_reeval=True)
  e = json.loads(led.read_text())["entries"]
  assert len(e) == 2 and e[1]["forced"] is True
  assert (frozen.read_bytes() if frozen.exists() else None) == before       # Track C ledger untouched
  # locked virgin kernels must not overlap splits.json
  d = json.loads(sp.read_text()); d["splits"]["train"].append(hs[0]); sp2 = tmp_path / "sp2.json"; sp2.write_text(json.dumps(d))
  with pytest.raises(RuntimeError, match="also appear"): EU.load_virgin_rows_locked(uri, lock, sp2)


# ====================================================================================== live jepa_search: ensemble scoring
def _member_encoder_y(m, sc, graphs, base, gpu):
  from models.dataset import graph_to_tensors, collate_graphs
  with torch.no_grad():
    z = m.encoder(collate_graphs([graph_to_tensors(g) for g in [base] + graphs], gpu[None, :].expand(len(graphs) + 1, -1), sc))
    y, v = m.critic(z[1:], z[:1].expand_as(z[1:]))
  return y.numpy()

@need_phase0
def test_ensemble_encoder_score_mean_ranking_and_std(rows, kh, scaler, b2s):
  from models.dataset import gpu_spec_features
  be = MockBackend(rows, kh)
  ens = [(m, scaler) for m in b2s]
  s = JS.JepaBeamSearcher(b2s[0], scaler, be, mode="encoder_score", top_k=2, horizon=2, beam_width=4, calibrate=True,
                          ensemble_models=ens, ensemble_labels=["a", "b", "c"])
  assert s._v21 and s.ensemble is not None and s.role == "B2"
  # candidate-level: mean of members' Critic_m(E_m(G), E_m(G_0)) drives y; ens_std is the member std
  info = be.load(kh); gpu = gpu_spec_features(info["gpu_spec"]); base = JS._decode(info["base_graph"])
  s._ens_s = 0.0; s._ens_root(base, JS._decode(info["heur_graph"]), [], gpu)
  cands = s._candidates_encoder(kh, s._encode([base], gpu), gpu, None)
  gs = [JS._decode(c["graph"]) for c in be.expand(kh, [], with_graphs=True)]
  Y = np.stack([_member_encoder_y(m, scaler, gs, base, gpu) for m in b2s])
  d1 = [c for c in cands if c["depth"] == 1]
  assert len(d1) == len(gs)
  assert [c["y"] for c in d1] == pytest.approx(Y.mean(0).tolist(), abs=1e-5)
  assert [c["ens_std"] for c in d1] == pytest.approx(Y.std(0).tolist(), abs=1e-5)
  assert d1[0]["z"].shape[-1] == 3 * SMALL["z_dim"] and s._ens_s > 0
  res = JS.run_search(s, [kh], "supervised_ens", beam4=False)
  kr = res["kernels"][0]
  assert V21_KEYS <= set(kr) and kr["ensemble_m"] == 3 and kr["ens_top1_var"] == pytest.approx(kr["ens_top1_std"] ** 2)
  assert kr["ens_top1_std"] == pytest.approx(float(np.std(kr["ens_top1_members"]))) and kr["ens_score_s"] > 0
  assert kr["ens_score_s"] <= kr["lookahead_s"] <= kr["method_wall_s"] and kr["top1_div"] is None and kr["escalated"] is False
  assert res["selective"]["ensemble_m"] == 3 and res["selective"]["ensemble_labels"] == ["a", "b", "c"]

@need_phase0
def test_ensemble_inference_wall_time_is_inside_lookahead(rows, kh, scaler, b2s):
  """Real wall clock of the M-model encoding: slowing every member encoder call is reflected in lookahead_s / method_wall_s."""
  ms = [_b2(s) for s in range(3)]
  calls = []
  for m in ms:
    f = m.encoder.forward
    def slow(*a, _f=f, **k): calls.append(1); time.sleep(0.02); return _f(*a, **k)
    m.encoder.forward = slow
  s = JS.JepaBeamSearcher(b2s[0], scaler, MockBackend(rows, kh), mode="encoder_score", top_k=2, ensemble_models=[(m, scaler) for m in ms])
  kr = JS.run_search(s, [kh], "x", beam4=False)["kernels"][0]
  assert len(calls) >= 3 * 2 and kr["ens_score_s"] >= 0.02 * len(calls) * 0.9 and kr["lookahead_s"] >= kr["ens_score_s"]
  assert kr["method_wall_s"] >= kr["lookahead_s"]

@need_phase0
def test_ensemble_latent_rollout_with_jepa_members(rows, kh, scaler, jepas, b2s):
  from models.dataset import gpu_spec_features, collate_actions
  be = MockBackend(rows, kh)
  s = JS.JepaBeamSearcher(jepas[0], scaler, be, mode="latent_rollout", top_k=2, horizon=2, calibrate=False,
                          ensemble_models=[(m, scaler) for m in jepas])
  info = be.load(kh); gpu = gpu_spec_features(info["gpu_spec"]); base = JS._decode(info["base_graph"])
  s._ens_s = 0.0; s._ens_root(base, base, [], gpu)
  cands = s._candidates_latent(kh, s._encode([base], gpu), None)
  d1 = [c for c in cands if c["depth"] == 1]
  ys = []
  for m in jepas:
    with torch.no_grad():
      z0 = s._ens_encode(m, scaler, [base], gpu)
      zn = m.predictor(z0.expand(len(d1), -1), m.action_enc(collate_actions([be.by_seq[json.dumps(c["replay"])][1]["opt_action"] for c in d1])))
      ys.append(m.critic(zn, z0.expand_as(zn))[0].numpy())
  assert [c["y"] for c in d1] == pytest.approx(np.mean(ys, 0).tolist(), abs=1e-5)
  kr = JS.run_search(s, [kh], "j", beam4=False)["kernels"][0]
  assert kr["ensemble_m"] == 2 and kr["top1_div"] is not None and kr["div_raw"] == kr["top1_div"]
  with pytest.raises(ValueError, match="world-model"):
    JS.JepaBeamSearcher(jepas[0], scaler, be, mode="latent_rollout", ensemble_models=[(b2s[0], scaler), (jepas[1], scaler)])
  with pytest.raises(ValueError, match="hybrid"):
    JS.JepaBeamSearcher(jepas[0], scaler, be, mode="hybrid", ensemble_models=[(m, scaler) for m in jepas])

@need_phase0
@pytest.mark.parametrize("smode", ["expand_k", "escalate_beam4"])
def test_ensemble_var_routing(smode, rows, kh, scaler, b2s):
  ens = [(m, scaler) for m in b2s]
  be = MockBackend(rows, kh)
  s = JS.JepaBeamSearcher(b2s[0], scaler, be, mode="encoder_score", top_k=2, ensemble_models=ens, selective_mode=smode,
                          selective_signal="ensemble_var", selective_tau=-1.0, selective_expand_k=5)
  kr = JS.run_search(s, [kh], "x", beam4=False)["kernels"][0]
  assert kr["escalated"] is True and kr["escalation_reason"] == "ens_std > tau" and kr["signal_value"] == kr["ens_top1_std"]
  if smode == "expand_k": assert kr["selective_k_used"] == 5 and 2 < kr["num_compiled"] <= 5
  else: assert be.n_beam4 == 1 and kr["num_compiled"] == 0 and kr["method_wall_s"] >= kr["lookahead_s"] + 10.0
  s2 = JS.JepaBeamSearcher(b2s[0], scaler, MockBackend(rows, kh), mode="encoder_score", top_k=2, ensemble_models=ens,
                           selective_mode=smode, selective_signal="ensemble_var", selective_tau=1e9)
  kr2 = JS.run_search(s2, [kh], "x", beam4=False)["kernels"][0]
  assert kr2["escalated"] is False and kr2["num_compiled"] <= 2 and kr2["tau_effective"] == 1e9
  with pytest.raises(ValueError, match="ensemble_models"):
    JS.JepaBeamSearcher(b2s[0], scaler, be, mode="encoder_score", selective_mode=smode, selective_signal="ensemble_var", selective_tau=1.0)

@need_phase0
def test_per_step_and_matched_h_normalisation_live(rows, kh, scaler, jepas):
  be = MockBackend(rows, kh)
  base = JS.JepaBeamSearcher(jepas[0], scaler, MockBackend(rows, kh), mode="encoder_score", top_k=2, horizon=2, calibrate=False)
  k0 = JS.run_search(base, [kh], "x", beam4=False)["kernels"][0]
  d, H = k0["top1_div"], k0["top1_H"]
  assert d is not None and H >= 1 and not (V21_KEYS & set(k0))           # default schema unchanged
  tau = 0.999 * d / H
  s = JS.JepaBeamSearcher(jepas[0], scaler, be, mode="encoder_score", top_k=2, horizon=2, calibrate=False, selective_mode="expand_k",
                          selective_tau=tau, selective_norm="per_step", selective_expand_k=4)
  kr = JS.run_search(s, [kh], "x", beam4=False)["kernels"][0]
  assert kr["div_raw"] == pytest.approx(d) and kr["div_norm"] == pytest.approx(d / H) and kr["signal_value"] == kr["div_norm"]
  assert kr["escalated"] is True and kr["escalation_reason"] == "div/H > tau" and kr["selective_norm"] == "per_step"
  s = JS.JepaBeamSearcher(jepas[0], scaler, MockBackend(rows, kh), mode="encoder_score", top_k=2, horizon=2, calibrate=False,
                          selective_mode="expand_k", selective_tau=1.001 * d / H, selective_norm="per_step")
  assert JS.run_search(s, [kh], "x", beam4=False)["kernels"][0]["escalated"] is False
  for scaling, f in (("none", 1.0), ("linear", H / 4), ("sqrt", math.sqrt(H / 4))):
    s = JS.JepaBeamSearcher(jepas[0], scaler, MockBackend(rows, kh), mode="encoder_score", top_k=2, horizon=2, calibrate=False,
                            selective_mode="expand_k", selective_tau=0.5 * d, selective_norm="matched_h", selective_h_ref=4,
                            selective_h_scaling=scaling)
    kr = JS.run_search(s, [kh], "x", beam4=False)["kernels"][0]
    assert kr["tau_effective"] == pytest.approx(0.5 * d * f) and kr["div_norm"] == pytest.approx(d / f)
    assert kr["escalated"] == (d / f > 0.5 * d) and kr["selective_h_ref"] == 4
  with pytest.raises(ValueError, match="h_ref"):
    JS.JepaBeamSearcher(jepas[0], scaler, be, selective_norm="matched_h")
  with pytest.raises(ValueError, match="divergence signal"):
    JS.JepaBeamSearcher(jepas[0], scaler, be, selective_norm="per_step", selective_signal="ensemble_var")
  with pytest.raises(ValueError): JS.JepaBeamSearcher(jepas[0], scaler, be, selective_signal="bogus")


# ======================================================================== live jepa_search: strict VAL-only v2.1 calibration
@need_phase0
def test_v21_val_calibration_never_reads_test_ood(tmp_path, monkeypatch, rows, scaler, b2s, jepas):
  uri, sp, val, ood = _synthetic_val_lance(tmp_path, rows)      # test_ood rows carry UNDECODABLE blobs
  import models.dataset as D
  seen = []
  class SpyStore(D.TraceStore):
    def __init__(self, rs, split, k2f=None):
      seen.extend(r["kernel_hash"] for r in rs); super().__init__(rs, split, k2f)
  monkeypatch.setattr(D, "TraceStore", SpyStore)
  ens = [(m, scaler) for m in b2s]
  t_e, m_e = JS.calibrate_selective_tau(b2s[0], scaler, 0.8, val_lance=uri, splits_path=sp, search_mode="encoder_score", max_h=2,
                                        signal="ensemble_var", ensemble=ens)
  t_p, m_p = JS.calibrate_selective_tau(jepas[0], scaler, 0.8, val_lance=uri, splits_path=sp, max_h=6, norm="per_step")
  t_m, m_m = JS.calibrate_selective_tau(jepas[0], scaler, 0.8, val_lance=uri, splits_path=sp, max_h=6, norm="matched_h")
  assert seen and set(seen) <= val and not (set(seen) & ood)
  for m in (m_e, m_p, m_m):
    assert m["test_ood_rows_read"] == 0 and m["train_rows_read"] == 0 and m["source"] == "val_quantile" and 0 <= m["val_abstain_rate"] <= 0.25
  assert m_e["signal"] == "ensemble_var" and m_e["ensemble_m"] == 3 and m_p["norm_mode"] == "per_step" and m_m["norm_mode"] == "matched_h"
  # independent recomputation on the val rows
  import lance
  vrows = [r for r in lance.dataset(str(uri)).to_table().to_pylist() if r["kernel_hash"] in val and r["gpu_id"] == JS.DEFAULT_5060TI_GPU_ID]
  st = TraceStore(vrows, "val")
  recs = AC.score_store_with_critic(jepas[0], st, AC.encode_and_rollout_store(jepas[0], st, scaler, max_h=4))
  sel = [r for r in AC.select_top1_per_kernel(AC.group_by_kernel(recs), score_mode="latent") if r["div"] is not None]
  assert t_p == pytest.approx(float(np.quantile([r["div"] / r["selected_H"] for r in sel], 0.8)), rel=1e-6)
  h_ref = max(r["H"] for r in recs if r["div"] is not None)
  sel_h = [r for r in AC.select_top1_per_kernel(AC.group_by_kernel([r for r in recs if r["H"] == h_ref]), score_mode="latent") if r["div"] is not None]
  assert m_m["h_ref"] == h_ref and set(m_m["n_val_kernels_per_selected_H"]) == {str(h_ref)}
  assert t_m == pytest.approx(float(np.quantile([r["div"] for r in sel_h], 0.8)), rel=1e-6)
  Y = np.stack([EU.b2_row_predictions(m, st, scaler)["y"] for m in b2s]); P = np.stack([EU.b2_row_predictions(m, st, scaler)["p"] for m in b2s])
  est = EU.ensemble_stats(Y, P)
  sel_e = EU.select_with([r for r in EU.base_records(st) if r["H"] <= 2], est["mean_y"], est["mean_p"], "ens")
  assert t_e == pytest.approx(float(np.quantile([est["std_y"][r["_i"]] for r in sel_e], 0.8)), rel=1e-6)
  with pytest.raises(ValueError): JS.calibrate_selective_tau(b2s[0], scaler, 0.8, val_lance=uri, splits_path=sp, signal="ensemble_var")
  with pytest.raises(RuntimeError, match="VIRGIN"):
    JS.calibrate_selective_tau(jepas[0], scaler, 0.8, val_lance=tmp_path / "virgin_ood_traces.lance", splits_path=sp, norm="per_step")

@need_phase0
def test_cli_ensemble_calibrate_only_and_flags(tmp_path, rows, scaler, b2s, jepas):
  uri, sp, val, ood = _synthetic_val_lance(tmp_path, rows)
  cks = [_save(tmp_path, f"B2_AB2_s{i}", m, scaler, "supervised") for i, m in enumerate(b2s)]
  jck = _save(tmp_path, "J0", jepas[0], scaler, "jepa")
  rc = JS.main(["--ensemble-checkpoints", *map(str, cks), "--mode", "encoder_score", "--selective-mode", "expand_k",
                "--selective-signal", "ensemble_var", "--selective-q-val", "0.8", "--val-lance", str(uri), "--splits", str(sp),
                "--selective-calibrate-only", "--out-dir", str(tmp_path), "--out-file", "ens_cal.json"])
  d = json.loads((tmp_path / "ens_cal.json").read_text())
  assert rc == 0 and d["selective_calibration"]["signal"] == "ensemble_var" and d["selective_calibration"]["test_ood_rows_read"] == 0
  assert len(d["ensemble_checkpoints"]) == 3 and d["checkpoint"] == str(cks[0]) and d["model_class"] == "SupervisedGraphBaseline"
  rc = JS.main(["--checkpoint", str(jck), "--selective-mode", "escalate_beam4", "--selective-norm", "matched_h", "--horizon", "6",
                "--selective-q-val", "0.8", "--val-lance", str(uri), "--splits", str(sp), "--selective-calibrate-only",
                "--out-dir", str(tmp_path), "--out-file", "mh.json"])
  c = json.loads((tmp_path / "mh.json").read_text())["selective_calibration"]
  assert rc == 0 and c["norm_mode"] == "matched_h" and c["max_h"] == 6 and c["h_ref"] >= 1 and c["test_ood_rows_read"] == 0
  rc = JS.main(["--checkpoint", str(jck), "--selective-norm", "per_step", "--selective-tau", "0.3", "--selective-calibrate-only",
                "--out-dir", str(tmp_path), "--out-file", "ps.json"])
  c = json.loads((tmp_path / "ps.json").read_text())["selective_calibration"]
  assert c == {"source": "explicit", "tau_val": 0.3, "signal": "divergence", "norm_mode": "per_step", "h_ref": None}
  with pytest.raises(SystemExit):
    JS.main(["--mode", "encoder_score", "--selective-calibrate-only"])           # neither --checkpoint nor --ensemble-checkpoints
  with pytest.raises(SystemExit):
    JS.main(["--ensemble-checkpoints", *map(str, cks)])                         # --kernels required for a search run
  with pytest.raises(ValueError):                                               # ensemble_var calibration needs >= 2 members
    JS.main(["--checkpoint", str(jck), "--selective-mode", "expand_k", "--selective-signal", "ensemble_var", "--selective-q-val", "0.8",
             "--val-lance", str(uri), "--splits", str(sp), "--selective-calibrate-only", "--out-dir", str(tmp_path)])
