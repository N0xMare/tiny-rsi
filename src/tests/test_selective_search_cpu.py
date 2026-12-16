"""CPU-only tests for Live Selective-JEPA_BEAM + Track C checkpoint loading in envs/tinygrad_rsi/jepa_search.py (Worker V2-A).
NEVER touches the GPU (mock helper backends only; no tinygrad / CUDA in this process).

  CUDA_VISIBLE_DEVICES="" src/.venv/bin/pytest -q src/tests/test_selective_search_cpu.py
"""
from __future__ import annotations

import base64, json, math, os, sys, time
from collections import Counter
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np
import pytest
import torch

JEPA_LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(JEPA_LAB)); sys.path.insert(0, str(JEPA_LAB / "envs" / "tinygrad_rsi"))
torch.set_num_threads(2)

from models.dataset import TraceStore, FeatureScaler, read_lance_rows  # noqa: E402
from models.jepa_world_model import JepaWorldModel, JepaConfig  # noqa: E402
import eval.eval_abstention_curve as AC  # noqa: E402
import jepa_search as JS  # noqa: E402

PHASE0 = JEPA_LAB / "data" / "phase0_traces.lance"
CK_SSL = JEPA_LAB / "runs/track_c/g4_f100/sweep/JEPA_SSL_finetune_f1_s42/best_JEPA_SSL_finetune_f1_s42.pt"
CK_AB2 = JEPA_LAB / "runs/phase2/jepa_ab2/best_jepa_ab2.pt"
CK_SUP = JEPA_LAB / "runs/phase2/supervised_ab2/best_supervised_ab2.pt"
need_phase0 = pytest.mark.skipif(not PHASE0.exists(), reason="phase0_traces.lance not available")
need_ssl = pytest.mark.skipif(not CK_SSL.exists(), reason="Track C SSL finetune checkpoint not available")


# ------------------------------------------------------------------------------------------------------------------ fixtures
@pytest.fixture(scope="module")
def rows():
  if not PHASE0.exists(): pytest.skip("phase0_traces.lance not available")
  return read_lance_rows(PHASE0, limit=600)

@pytest.fixture(scope="module")
def scaler(rows):
  st = TraceStore(rows, "train")
  return FeatureScaler.fit(st.train_gsums(), "train")

@pytest.fixture(scope="module")
def jepa_model():
  torch.manual_seed(0)
  return JepaWorldModel(JepaConfig(sig_num_slices=64)).eval()

@pytest.fixture(scope="module")
def ssl_ck():
  if not CK_SSL.exists(): pytest.skip("Track C SSL finetune checkpoint not available")
  return JS.load_checkpoint(CK_SSL)

@pytest.fixture(scope="module")
def kh(rows):
  return Counter(r["kernel_hash"] for r in rows if r["step"] == 1).most_common(1)[0][0]

def _rep(r): return [a["replay"] for a in json.loads(r["applied_opts_json"])]

class MockBackend:
  """CPU stand-in for the tinygrad helper built from real phase0 rows of one kernel. validate(with_graphs=True) returns the observed
  G_H (uop_graph_t1) exactly like the real helper. time()/beam4() optionally sleep to emulate compile+timing wall time."""
  def __init__(self, rows, kh, time_sleep_s=0.0, beam4_wall_s=10.0, beam4_sleep_s=0.0):
    self.rows = [r for r in rows if r["kernel_hash"] == kh]
    self.kh = kh; self.timed = []; self.n_beam4 = 0; self.heur = self.rows[0]["heuristic_us"]
    self.time_sleep_s, self.beam4_wall_s, self.beam4_sleep_s = time_sleep_s, beam4_wall_s, beam4_sleep_s
    self.by_seq = {}
    for r in self.rows: self.by_seq[json.dumps(_rep(r))] = (_rep(r), r)
  def load(self, kh):
    base = next(r for r in self.rows if r["step"] == 0)
    b64 = base64.b64encode(base["uop_graph_t"]).decode()
    return {"kernel_hash": kh, "model_family": base["model_family"], "gpu_spec": base["gpu_spec"], "heuristic_us": self.heur,
            "base_graph": b64, "heur_graph": b64, "heur_opts": []}
  def expand(self, kh, prefix, with_graphs=True):
    return [{"replay": rep, "action": r["opt_action"], "graph": base64.b64encode(r["uop_graph_t1"]).decode() if with_graphs else None}
            for rep, r in self.by_seq.values()
            if len(rep) == len(prefix) + 1 and json.dumps(rep[:-1]) == json.dumps(prefix) and r["uop_graph_t1"]]
  def validate(self, kh, seqs, with_graphs=False):
    out = []
    for q in seqs:
      r = self.by_seq.get(json.dumps(q))
      out.append({"ok": r is not None, "graph": base64.b64encode(r[1]["uop_graph_t1"]).decode() if (r and with_graphs and r[1]["uop_graph_t1"]) else None})
    return out
  def time(self, kh, seqs):
    res = []
    for q in seqs:
      if self.time_sleep_s: time.sleep(self.time_sleep_s)
      self.timed.append(q); r = self.by_seq[json.dumps(q)][1]; ok = bool(r["valid"])
      res.append({"replay": q, "valid": ok, "us": self.heur / math.exp(r["log_speedup"]) if ok else None, "num_err": r["num_err_max"], "reason": ""})
    return res
  def beam4(self, kh):
    self.n_beam4 += 1
    if self.beam4_sleep_s: time.sleep(self.beam4_sleep_s)
    best = min(((self.heur / math.exp(r["log_speedup"]), rep) for rep, r in self.by_seq.values() if r["valid"]), key=lambda x: x[0])
    return {"wall_s": self.beam4_wall_s, "us": best[0], "valid": True, "num_err": 0.0, "reason": "", "replay": best[1],
            "tc_used": False, "tol_atol": None, "tol_rtol": None, "out_dtypes": ["float"]}


# ------------------------------------------------------------------------------------------------------- checkpoint loading
def _assert_loaded_exactly(path, model):
  ck = torch.load(path, map_location="cpu", weights_only=False)
  sd = model.state_dict()
  assert set(sd) == set(ck["model"])
  for k, v in ck["model"].items(): assert torch.equal(sd[k], v), k
  assert all(p.device.type == "cpu" for p in model.parameters()) and not model.training

@need_ssl
def test_load_track_c_ssl_finetune_cpu(ssl_ck):
  m, sc, cfg = ssl_ck
  assert type(m).__name__ == "JepaWorldModel" and hasattr(m, "predictor") and hasattr(m, "action_enc")
  assert cfg["model"]["kind"] == "jepa" and cfg["model"]["name"] == "JEPA_SSL_finetune_f1_s42"
  _assert_loaded_exactly(CK_SSL, m)
  from models.ssl_pretrain import load_ckpt_model     # identical weights to Track C's own loader
  m2, sc2, _ = load_ckpt_model(CK_SSL, torch.device("cpu"))
  for (k, a), (_, b) in zip(m.state_dict().items(), m2.state_dict().items()): assert torch.equal(a, b), k
  assert sc.state_dict() == sc2.state_dict()
  meta = JS.checkpoint_meta(CK_SSL, m, cfg)
  assert meta["has_predictor"] and len(meta["checkpoint_sha256"]) == 64 and meta["checkpoint_name"] == "JEPA_SSL_finetune_f1_s42"

@pytest.mark.skipif(not CK_AB2.exists(), reason="Phase 2 best_jepa_ab2.pt not available")
def test_load_phase2_jepa_ab2_cpu():
  m, sc, cfg = JS.load_checkpoint(CK_AB2)
  assert type(m).__name__ == "JepaWorldModel" and cfg["model"]["kind"] == "jepa"
  _assert_loaded_exactly(CK_AB2, m)
  assert JS.default_role(m) == "C"

@pytest.mark.skipif(not CK_SUP.exists(), reason="Phase 2 best_supervised_ab2.pt not available")
def test_load_phase2_supervised_ab2_cpu(rows, kh):
  m, sc, cfg = JS.load_checkpoint(CK_SUP)
  assert type(m).__name__ == "SupervisedGraphBaseline" and not hasattr(m, "predictor")
  _assert_loaded_exactly(CK_SUP, m)
  assert JS.default_role(m) == "B2"
  with pytest.raises(ValueError): JS.JepaBeamSearcher(m, sc, MockBackend(rows, kh), mode="encoder_score", selective_mode="escalate_beam4", selective_tau=1.0)
  s = JS.JepaBeamSearcher(m, sc, MockBackend(rows, kh), mode="encoder_score", top_k=2, calibrate=False)
  kr = JS.run_search(s, [kh], "supervised_x", beam4=False)["kernels"][0]
  assert kr["top1_div"] is None and kr["escalated"] is False          # no world model -> no divergence, never routed

def test_load_ssl_backbone_and_v2_layouts(tmp_path, jepa_model, scaler):
  """jepa_cfg (SSL pretrain backbone) layout and an unknown-kind (GraphJEPA-V2-style) cfg with torch.compile key prefixes."""
  sd = jepa_model.state_dict()
  p1 = tmp_path / "ssl_backbone.pt"
  torch.save({"model": sd, "jepa_cfg": jepa_model.cfg.__dict__ if hasattr(jepa_model.cfg, "__dict__") else dict(jepa_model.cfg),
              "scaler": scaler.state_dict()}, p1)
  m1, _, cfg1 = JS.load_checkpoint(p1)
  assert type(m1).__name__ == "JepaWorldModel" and cfg1["model"]["kind"] == "jepa"
  p2 = tmp_path / "v2.pt"
  torch.save({"model": {f"_orig_mod.{k}": v for k, v in sd.items()}, "scaler": scaler.state_dict(), "epoch": 3,
              "cfg": {"model": {"kind": "graphjepa_v2_multistep", "name": "GraphJEPA-V2-MultiStep", "params": {"sig_num_slices": 64}}}}, p2)
  m2, _, cfg2 = JS.load_checkpoint(p2)
  for k, v in sd.items(): assert torch.equal(m1.state_dict()[k], v) and torch.equal(m2.state_dict()[k], v)
  assert cfg2["model"]["name"] == "GraphJEPA-V2-MultiStep"
  p3 = tmp_path / "bad.pt"; torch.save({"model": {}, "scaler": scaler.state_dict()}, p3)
  with pytest.raises(ValueError): JS.load_checkpoint(p3)


@need_phase0
def test_load_graphjepa_v2_multistep_checkpoint(tmp_path, rows, kh, jepa_model, scaler):
  """Checkpoint written by models/multistep_jepa.save_checkpoint (Worker V2-B) loads and drives a selective search on CPU."""
  MS = pytest.importorskip("models.multistep_jepa")
  from dataclasses import asdict
  cfg = {"model": {"kind": "jepa", "name": "GraphJEPA-V2-MultiStep_test", "arch": MS.MODEL_ARCH, "eval_mode": "latent",
                   "params": asdict(jepa_model.cfg)}, "train": {}, "multistep": {}}
  ck = tmp_path / "best_v2.pt"
  MS.save_checkpoint(ck, jepa_model, cfg, scaler, 5)
  m, sc, c = JS.load_checkpoint(ck)
  for k, v in jepa_model.state_dict().items(): assert torch.equal(m.state_dict()[k], v), k
  meta = JS.checkpoint_meta(ck, m, c)
  assert meta["checkpoint_arch"] == MS.MODEL_ARCH and meta["has_predictor"]
  raw = torch.load(ck, map_location="cpu", weights_only=False)        # alias-only layout ({"model_state", "config"}) also loads
  ck2 = tmp_path / "alias_only.pt"
  torch.save({"model_state": raw["model_state"], "config": raw["config"], "scaler": raw["scaler"], "kind": "jepa"}, ck2)
  m2, _, _ = JS.load_checkpoint(ck2)
  for k, v in jepa_model.state_dict().items(): assert torch.equal(m2.state_dict()[k], v), k
  s = JS.JepaBeamSearcher(m, sc, MockBackend(rows, kh), mode="latent_rollout", top_k=2, selective_mode="expand_k", selective_tau=1e9)
  kr = JS.run_search(s, [kh], "jepa_v2", beam4=False)["kernels"][0]
  assert kr["top1_div"] is not None and kr["escalated"] is False


# ------------------------------------------------------------------------------------- exact top1_div vs eval_abstention_curve
def _eval_divs(model, sc, rows, kh):
  """Reference: eval_abstention_curve.encode_and_rollout_store on the same kernel's rows -> {terminal replay: (div, reldiv, H)}."""
  st = TraceStore([r for r in rows if r["kernel_hash"] == kh], "val")
  lat = AC.encode_and_rollout_store(model, st, sc, bs=64, max_h=4)
  chains = st.build_chains(max_h=4, root_only=True)
  ref = {}
  for i, c in enumerate(chains):
    if not lat["has_gt1"][i] or len(st.rows[c["rows"][0]]["applied"]) != 1: continue      # root-anchored (G_0 = base graph)
    rt = st.rows[c["rows"][-1]]
    ref[json.dumps([a["replay"] for a in rt["applied"]])] = (float(lat["div"][i]), float(lat["reldiv"][i]), int(lat["H"][i]),
                                                            [st.rows[j]["action"] for j in c["rows"]])
  assert ref
  return ref

@need_phase0
@pytest.mark.parametrize("mode", ["latent_rollout", "encoder_score", "hybrid"])
def test_top1_div_matches_eval_abstention(mode, rows, kh, jepa_model, scaler):
  ref = _eval_divs(jepa_model, scaler, rows, kh)
  be = MockBackend(rows, kh)
  s = JS.JepaBeamSearcher(jepa_model, scaler, be, mode=mode, top_k=2, horizon=2, beam_width=8, calibrate=False)
  # 1) per-candidate: every candidate the live expansion produced has the reference divergence
  from models.dataset import gpu_spec_features
  info = be.load(kh); gpu = gpu_spec_features(info["gpu_spec"]); z0 = s._encode([JS._decode(info["base_graph"])], gpu)
  cands = {"latent_rollout": lambda: s._candidates_latent(kh, z0, None), "encoder_score": lambda: s._candidates_encoder(kh, z0, gpu, None),
           "hybrid": lambda: s._candidates_hybrid(kh, z0, gpu, None)}[mode]()
  n = 0
  for c in cands:
    key = json.dumps(c["replay"])
    if key not in ref: continue
    d = s.top1_divergence(kh, c, z0, gpu); rd, rrel, rh, racts = ref[key]
    assert d["top1_H"] == rh == len(c["replay"]) and c["actions"] == racts
    assert d["top1_div"] == pytest.approx(rd, rel=1e-5, abs=1e-5) and d["top1_reldiv"] == pytest.approx(rrel, rel=1e-5, abs=1e-6)
    n += 1
  assert n >= 2
  # 2) end-to-end: the recorded top1_div belongs to the pre-timing top-1 candidate and equals the reference
  kr = JS.run_search(s, [kh], "jepa_x", beam4=False)["kernels"][0]
  assert kr["top1_div"] is not None and kr["selective_mode"] == "none" and kr["escalated"] is False
  rd, rrel, rh, _ = ref[json.dumps(kr["top1_replay"])]
  assert kr["top1_div"] == pytest.approx(rd, rel=1e-5, abs=1e-5) and kr["top1_reldiv"] == pytest.approx(rrel, rel=1e-5, abs=1e-6)
  assert kr["top1_H"] == rh and be.timed[0] == kr["top1_replay"]       # s* is exactly the first schedule sent for timing

@need_phase0
def test_top1_div_exact_with_real_ssl_checkpoint(rows, kh, ssl_ck):
  m, sc, _ = ssl_ck
  ref = _eval_divs(m, sc, rows, kh)
  be = MockBackend(rows, kh)
  s = JS.JepaBeamSearcher(m, sc, be, mode="latent_rollout", top_k=2, horizon=2, beam_width=4, calibrate=True)
  kr = JS.run_search(s, [kh], "jepa_ssl", beam4=False)["kernels"][0]
  rd, rrel, _, _ = ref[json.dumps(kr["top1_replay"])]
  assert kr["top1_div"] == pytest.approx(rd, rel=1e-5, abs=1e-5) and kr["top1_reldiv"] == pytest.approx(rrel, rel=1e-5, abs=1e-6)


# ---------------------------------------------------------------------------------------------- honest wall-time accounting
@need_phase0
@pytest.mark.parametrize("mode", ["latent_rollout", "encoder_score", "hybrid"])
def test_escalate_beam4_wall_time_live(mode, rows, kh, jepa_model, scaler):
  be = MockBackend(rows, kh, beam4_wall_s=0.05, beam4_sleep_s=0.05)
  s = JS.JepaBeamSearcher(jepa_model, scaler, be, mode=mode, top_k=4, horizon=2, beam_width=2, selective_mode="escalate_beam4",
                          selective_tau=-1.0)                         # every div >= 0 > tau -> always escalates
  res = JS.run_search(s, [kh], "jepa_sel", beam4=False)               # escalation runs BEAM=4 even with --skip-beam4
  assert not res.get("errors"), res.get("errors")
  kr = res["kernels"][0]
  assert kr["escalated"] is True and kr["escalation_reason"] == "div > tau" and kr["tau_val"] == -1.0
  assert kr["pre_escalation_top1_div"] == kr["top1_div"] and kr["top1_div"] > -1.0
  assert kr["lookahead_s"] > 0 and kr["beam4_wall_s"] == 0.05 and be.n_beam4 == 1
  assert kr["method_wall_s"] >= kr["lookahead_s"] + kr["beam4_wall_s"] - 1e-12
  assert kr["wall_time_fraction"] >= 1.0                              # an escalated kernel can never look cheaper than BEAM=4
  assert be.timed == [] and kr["num_compiled"] == 0                   # no JEPA candidate compiled on the escalated kernel
  assert kr["method_best_us"] == kr["beam4_best_us"] <= kr["heuristic_us"] and kr["selected_source"] == "beam4"
  assert kr["beam4_speedup_fraction"] in (None, pytest.approx(1.0))
  assert res["selective"]["n_escalated"] == 1 and res["selective"]["mode"] == "escalate_beam4"

@need_phase0
def test_escalate_beam4_wall_time_cached(rows, kh, jepa_model, scaler, tmp_path):
  be = MockBackend(rows, kh)
  heur = be.heur
  cache = tmp_path / "beam4_cache.json"
  cache.write_text(json.dumps({kh: {"wall_s": 123.0, "us": heur * 0.5, "valid": True, "num_err": 0.0, "reason": "", "replay": [["UPCAST", 0, 4]],
                                    "parallel": 8, "heuristic_us": heur}}))
  s = JS.JepaBeamSearcher(jepa_model, scaler, be, mode="latent_rollout", top_k=2, horizon=2, beam_width=2, beam4_cache=cache,
                          selective_mode="escalate_beam4", selective_tau=0.0)
  kr = JS.run_search(s, [kh], "jepa_sel")["kernels"][0]
  assert kr["escalated"] and kr["beam4_cached"] and be.n_beam4 == 0
  assert kr["method_wall_s"] == pytest.approx(kr["lookahead_s"] + 123.0) and kr["method_wall_s"] >= kr["lookahead_s"] + kr["beam4_wall_s"] - 1e-9
  assert kr["method_best_us"] == pytest.approx(heur * 0.5) and kr["selected_replay"] == [["UPCAST", 0, 4]]
  # invalid BEAM=4 result -> heuristic fallback (1.0x), still paying the full BEAM wall time
  cache.write_text(json.dumps({kh: {"wall_s": 7.0, "us": heur * 0.5, "valid": False, "num_err": 1.0, "reason": "numerical_mismatch",
                                    "replay": [], "parallel": 8, "heuristic_us": heur}}))
  s = JS.JepaBeamSearcher(jepa_model, scaler, MockBackend(rows, kh), mode="latent_rollout", top_k=2, beam4_cache=cache,
                          selective_mode="escalate_beam4", selective_tau=0.0)
  kr = JS.run_search(s, [kh], "jepa_sel")["kernels"][0]
  assert kr["fallback_heuristic"] and kr["method_best_us"] == heur and kr["method_wall_s"] >= kr["lookahead_s"] + 7.0 - 1e-9

@need_phase0
def test_no_escalation_below_tau_matches_v1(rows, kh, jepa_model, scaler):
  """tau above every divergence: escalate_beam4 / expand_k must reproduce the default (v1) search exactly."""
  base = JS.run_search(JS.JepaBeamSearcher(jepa_model, scaler, be0 := MockBackend(rows, kh), mode="latent_rollout", top_k=3), [kh], "a")["kernels"][0]
  for sm in ("escalate_beam4", "expand_k"):
    be = MockBackend(rows, kh)
    kr = JS.run_search(JS.JepaBeamSearcher(jepa_model, scaler, be, mode="latent_rollout", top_k=3, selective_mode=sm, selective_tau=1e9,
                                           selective_expand_k=8), [kh], "b")["kernels"][0]
    assert kr["escalated"] is False and be.timed == be0.timed and kr["method_best_us"] == base["method_best_us"]
    assert kr["num_compiled"] == base["num_compiled"] and kr["top1_div"] == pytest.approx(base["top1_div"], abs=1e-6)
    assert kr["selective_k_used"] == 3

@need_phase0
@pytest.mark.parametrize("sequential", [True, False])
def test_expand_k_compiles_more_and_counts_wall(sequential, rows, kh, jepa_model, scaler):
  be = MockBackend(rows, kh, time_sleep_s=0.01)
  s = JS.JepaBeamSearcher(jepa_model, scaler, be, mode="latent_rollout", top_k=2, horizon=2, beam_width=4, sequential_anchor=sequential,
                          selective_mode="expand_k", selective_tau=-1.0, selective_expand_k=5)
  kr = JS.run_search(s, [kh], "jepa_x", beam4=False)["kernels"][0]
  assert kr["escalated"] is True and kr["selective_k_used"] == 5 and kr["escalation_reason"] == "div > tau"
  assert kr["num_compiled"] == len(be.timed) and 2 < kr["num_compiled"] <= 5
  assert kr["method_wall_s"] >= kr["lookahead_s"] + 0.01 * kr["num_compiled"]      # real compile/time wall is inside method_wall_s
  assert kr["beam4_wall_s"] is None and be.n_beam4 == 0


# --------------------------------------------------------------------------------------------- strict VAL-only calibration
def _synthetic_val_lance(tmp_path, rows):
  """Lance + splits.json with distinct val / test_ood / train kernels. test_ood rows carry UNDECODABLE graph blobs (any read of
  them into a TraceStore would crash) and an extra foreign-GPU copy of the val rows checks the gpu_id filter."""
  import lance, pyarrow as pa
  ks = sorted({r["kernel_hash"] for r in rows})
  assert len(ks) >= 6
  val, ood, train = ks[: len(ks) // 2], ks[len(ks) // 2: len(ks) // 2 + 2], ks[len(ks) // 2 + 2:]
  out = []
  for r in rows:
    r = dict(r); r["gpu_id"] = JS.DEFAULT_5060TI_GPU_ID; r["backend_mode"] = "cuda_nvrtc"
    if r["kernel_hash"] in ood: r["uop_graph_t"] = b"\xffGARBAGE-test_ood"; r["uop_graph_t1"] = b"\xffGARBAGE-test_ood"
    out.append(r)
    if r["kernel_hash"] in val:
      f = dict(r); f["gpu_id"] = "GPU-foreign"; f["transition_id"] = r["transition_id"] + "-foreign"; out.append(f)
  uri = tmp_path / "val_traces.lance"
  lance.write_dataset(pa.Table.from_pylist(out), str(uri))
  sp = tmp_path / "splits.json"
  sp.write_text(json.dumps({"version": "splits-v1", "seed": 0, "splits": {"train": train, "val": val, "test_ood": ood},
                            "kernel_to_family": {}, "sha256_integrity": "synthetic"}))
  return uri, sp, set(val), set(ood)

@need_phase0
def test_val_only_calibration_never_reads_test_ood(tmp_path, monkeypatch, jepa_model, scaler):
  rows = read_lance_rows(PHASE0, limit=None)
  uri, sp, val, ood = _synthetic_val_lance(tmp_path, rows)
  import models.dataset as D
  seen = []
  class SpyStore(D.TraceStore):
    def __init__(self, rs, split, k2f=None):
      seen.extend(r["kernel_hash"] for r in rs); super().__init__(rs, split, k2f)
  monkeypatch.setattr(D, "TraceStore", SpyStore)
  tau, meta = JS.calibrate_selective_tau(jepa_model, scaler, 0.8, val_lance=uri, splits_path=sp, search_mode="latent_rollout", max_h=2)
  assert seen and set(seen) <= val and not (set(seen) & ood)
  assert meta["test_ood_rows_read"] == 0 and meta["train_rows_read"] == 0 and meta["gpu_ids_seen"] == [JS.DEFAULT_5060TI_GPU_ID]
  assert meta["source"] == "val_quantile" and meta["q"] == 0.8 and meta["tau_val"] == tau and math.isfinite(tau)
  # tau is exactly the q-quantile of eval_abstention_curve's VAL top-1 divergences (same pipeline, val rows only)
  import lance
  vrows = [r for r in lance.dataset(str(uri)).to_table().to_pylist() if r["kernel_hash"] in val and r["gpu_id"] == JS.DEFAULT_5060TI_GPU_ID]
  st = TraceStore(vrows, "val")
  lat = AC.encode_and_rollout_store(jepa_model, st, scaler, max_h=4)
  recs = [r for r in AC.score_store_with_critic(jepa_model, st, lat) if r["H"] <= 2]
  sel = AC.select_top1_per_kernel(AC.group_by_kernel(recs), score_mode="latent")
  divs = np.array([r["div"] for r in sel if r["div"] is not None])
  assert tau == pytest.approx(float(np.quantile(divs, 0.8)), rel=1e-6) and meta["n_val_kernels_with_div"] == len(divs)
  # the val-only scan is what keeps test_ood out: reading the whole dataset WOULD hit the undecodable test_ood blobs
  with pytest.raises(Exception): TraceStore(lance.dataset(str(uri)).to_table().to_pylist(), "all")
  for sm in ("encoder_score", "hybrid"):
    t2, m2 = JS.calibrate_selective_tau(jepa_model, scaler, 0.85, val_lance=uri, splits_path=sp, search_mode=sm, max_h=None)
    assert math.isfinite(t2) and m2["score_mode"] == JS.SCORE_MODE_OF[sm] and m2["test_ood_rows_read"] == 0

def test_val_calibration_guards(tmp_path, jepa_model, scaler):
  with pytest.raises(RuntimeError, match="VIRGIN"):
    JS.calibrate_selective_tau(jepa_model, scaler, 0.8, val_lance=tmp_path / "virgin_ood_traces.lance", splits_path=JEPA_LAB / "data/splits.json")
  with pytest.raises(ValueError): JS.calibrate_selective_tau(jepa_model, scaler, 1.5, val_lance=tmp_path / "x.lance")
  assert JS.default_val_lance().exists()

@need_phase0
def test_cli_calibrate_only_and_selective_requires_tau(tmp_path, rows, jepa_model, scaler):
  uri, sp, val, ood = _synthetic_val_lance(tmp_path, read_lance_rows(PHASE0, limit=None))
  ck = tmp_path / "ck.pt"
  torch.save({"model": jepa_model.state_dict(), "scaler": scaler.state_dict(), "epoch": 0,
              "cfg": {"model": {"kind": "jepa", "name": "synthetic", "params": {"sig_num_slices": 64}}, "train": {}}}, ck)
  rc = JS.main(["--checkpoint", str(ck), "--selective-mode", "escalate_beam4", "--selective-q-val", "0.8", "--val-lance", str(uri),
                "--splits", str(sp), "--selective-calibrate-only", "--out-dir", str(tmp_path), "--out-file", "cal.json"])
  d = json.loads((tmp_path / "cal.json").read_text())
  assert rc == 0 and d["selective_calibration"]["source"] == "val_quantile" and d["selective_calibration"]["test_ood_rows_read"] == 0
  assert d["checkpoint_name"] == "synthetic" and d["has_predictor"]
  rc = JS.main(["--checkpoint", str(ck), "--selective-tau", "0.7", "--selective-calibrate-only", "--out-dir", str(tmp_path), "--out-file", "c2.json"])
  assert json.loads((tmp_path / "c2.json").read_text())["selective_calibration"] == {"source": "explicit", "tau_val": 0.7}
  with pytest.raises(SystemExit):
    JS.main(["--checkpoint", str(ck), "--kernels", str(tmp_path / "k.json"), "--selective-mode", "expand_k", "--no-nix"])
  with pytest.raises(ValueError):
    JS.JepaBeamSearcher(jepa_model, scaler, None, selective_mode="expand_k", selective_tau=None)
  with pytest.raises(ValueError):
    JS.JepaBeamSearcher(jepa_model, scaler, None, selective_mode="bogus", selective_tau=1.0)


# ------------------------------------------------------------------------------------------------------ backward compat / JSON
@need_phase0
def test_default_none_records_div_and_writes_metadata(rows, kh, jepa_model, scaler, tmp_path):
  be = MockBackend(rows, kh)
  s = JS.JepaBeamSearcher(jepa_model, scaler, be, mode="encoder_score", top_k=2,
                          selective_calibration={"source": "explicit", "tau_val": None})
  out = tmp_path / "sb.json"
  res = JS.run_search(s, [kh], "jepa_encoder_score_k2_cal", out, extra_meta={"checkpoint": "x"})
  d = json.loads(out.read_text())
  assert d["selective"]["mode"] == "none" and d["selective"]["n_escalated"] == 0 and d["selective"]["n_top1_div"] == 1
  assert d["selective_calibration"] == {"source": "explicit", "tau_val": None} and d["checkpoint"] == "x"
  kr = d["kernels"][0]
  assert kr["top1_div"] is not None and kr["top1_reldiv"] is not None and kr["tau_val"] is None and kr["escalated"] is False
  assert kr["num_compiled"] <= 2 and kr["beam4_wall_s"] == 10.0     # v1 semantics untouched
