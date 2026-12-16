"""CPU-only tests for GraphJEPA-V2-MultiStep (Worker V2-B). NEVER touches the GPU.

  CUDA_VISIBLE_DEVICES="" src/.venv/bin/pytest -q src/tests/test_multistep_jepa_cpu.py
"""
from __future__ import annotations

import collections, json, os, subprocess, sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np
import pytest
import torch

JL = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(JL)); sys.path.insert(0, str(JL / "envs" / "tinygrad_rsi"))
torch.set_num_threads(2)

import models.multistep_jepa as MS  # noqa: E402
from models.dataset import FeatureScaler, batch_to  # noqa: E402
from models.jepa_world_model import JepaConfig, JepaWorldModel  # noqa: E402
from models.baselines import validate_eval_preds  # noqa: E402

TRACES, SPLITS = JL / "data" / "traces.lance", JL / "data" / "splits.json"
pytestmark = pytest.mark.skipif(not (TRACES.is_dir() and SPLITS.exists()), reason="traces.lance / splits.json not available")
TINY = {"d_model": 32, "z_dim": 32, "layers": 1, "heads": 4, "ffn_mult": 2, "d_action": 16, "pred_hidden": 64, "head_hidden": 32,
        "sig_num_slices": 32, "dropout": 0.0}

def test_cuda_hidden():
  assert not torch.cuda.is_available()

@pytest.fixture(scope="module")
def fixture_lance(tmp_path_factory):
  """Read-only subset of traces.lance: 4 train + 2 val + 2 test_ood kernels that ALSO have rows of other GPUs (GPU-filter check)."""
  import lance
  sp = json.loads(SPLITS.read_text())
  ds = lance.dataset(str(TRACES))
  t = ds.to_table(columns=["kernel_hash", "gpu_id"]).to_pylist()
  mine = collections.Counter(r["kernel_hash"] for r in t if r["gpu_id"] == MS.GPU_5060TI)
  other = collections.Counter(r["kernel_hash"] for r in t if r["gpu_id"] != MS.GPU_5060TI)
  pick = []
  for s, n in (("train", 4), ("val", 2), ("test_ood", 2)):
    c = sorted([h for h in sp["splits"][s] if 30 <= mine.get(h, 0) <= 80], key=lambda h: (-other.get(h, 0), h))
    assert len(c) >= n, s
    pick += c[:n]
  out = tmp_path_factory.mktemp("ms") / "fix.lance"
  lance.write_dataset(ds.to_table(filter="kernel_hash IN (" + ",".join(f"'{h}'" for h in pick) + ")"), str(out), mode="overwrite")
  return out

@pytest.fixture(scope="module")
def stores(fixture_lance):
  st, sp, stats = MS.load_gpu_split_stores(fixture_lance, SPLITS)
  return st, sp, stats

def test_gpu_filter_and_split_assignment(fixture_lance, stores):
  st, sp, stats = stores
  rows = MS.read_gpu_rows(fixture_lance)
  assert rows and all(r["gpu_id"] == MS.GPU_5060TI for r in rows)
  allr = MS.read_gpu_rows(fixture_lance, gpu_id=None, backend_mode=None)
  assert len(allr) > len(rows)                      # fixture really contains foreign-GPU rows that were filtered out
  for s in MS.SPLITS_ALL:
    assert st[s].rows and {r["kernel_hash"] for r in st[s].rows} <= sp["_sets"][s]
  assert sum(stats["rows"].values()) + stats["rows_unassigned"] == stats["rows_read"]

def test_chain_construction_zero_leakage(stores):
  st, sp, _ = stores
  ds = {s: MS.TrajectoryChainDataset(st[s], 4, "root", sp["_sets"][s]) for s in MS.SPLITS_ALL}
  ks = {s: d.kernel_hashes() for s, d in ds.items()}
  assert not ks["train"] & (sp["_sets"]["val"] | sp["_sets"]["test_ood"])          # 0 % val/test_ood overlap
  assert not ks["val"] & ks["test_ood"] and not ks["val"] & sp["_sets"]["train"]
  tids = {s: {st[s].rows[j]["transition_id"] for c in d.chains for j in c["rows"]} for s, d in ds.items()}
  assert not tids["train"] & (tids["val"] | tids["test_ood"])
  for s, d in ds.items():
    R = st[s].rows
    assert len(d) == len(R) and sorted(c["rows"][-1] for c in d.chains) == list(range(len(R)))   # each row = one terminal
    assert set(int(h) for h in d.horizon_hist()) <= {1, 2, 3, 4} and "4" in d.horizon_hist()
    for c in d.chains:
      assert 1 <= c["H"] <= 4 and len(c["g"]) == c["H"] + 1 and c["split"] == s
      for h in range(c["H"] - 1):
        a, b = R[c["rows"][h]], R[c["rows"][h + 1]]
        assert a["kernel_hash"] == b["kernel_hash"] == c["kernel_hash"]
        assert MS._replay_key(b["applied"])[:-1] == MS._replay_key(a["applied"])           # exact applied-opts prefix chaining
        assert c["g"][h + 1] == b["g_t"]                                                    # G_h = child's pre-state
      assert c["g"][0] == R[c["rows"][0]]["g_t"]
    ex = d.example(0); assert set(ex) >= {"G", "actions", "y", "valid", "H"}
  with pytest.raises(AssertionError, match="leakage"):
    MS.TrajectoryChainDataset(st["val"], 4, "root", sp["_sets"]["train"])
  all_ds = MS.TrajectoryChainDataset(st["train"], 4, "all")
  assert len(all_ds) > len(ds["train"])

def _tiny_model(seed=0):
  torch.manual_seed(seed)
  return JepaWorldModel(JepaConfig.from_dict({**TINY, "lambda_rank": 1.0, "valid_neg_weight": 5.0}))

def test_two_step_gradient_flow(stores):
  st, sp, _ = stores
  ds = MS.TrajectoryChainDataset(st["train"], 4, "root")
  two = [c for c in ds.chains if c["H"] == 2][:8]
  scaler = FeatureScaler.fit(st["train"].train_gsums(), "train")
  b = MS.collate_trajectories(st["train"], two, scaler, 1)
  assert b["actions"]["op"].shape == (len(two), 2) and bool(b["next_mask"].all())
  m = _tiny_model(); m.train()
  # (1) explicit P_phi(P_phi(z_0, a_1), a_2): loss on step 2 only must reach z_0, the predictor (twice) and the action encoder
  z0 = m.encoder(b["g0"]); z0.retain_grad()
  a_emb = m.action_enc(b["actions"])
  z1 = m.predictor(z0, a_emb[:, 0]); z1.retain_grad()
  z2 = m.predictor(z1, a_emb[:, 1])
  zr = MS.open_loop_rollout(m, z0, a_emb)
  assert torch.allclose(zr[:, 1], z2) and torch.allclose(zr[:, 0], z1)
  tgt = m.encoder(b["gnext"]).view(len(two), 2, -1)[:, 1]
  ((z2 - tgt) ** 2).mean().backward()
  assert z1.grad is not None and z1.grad.abs().sum() > 0 and z0.grad.abs().sum() > 0
  for mod in (m.encoder, m.predictor, m.action_enc):
    assert sum(float(p.grad.abs().sum()) for p in mod.parameters() if p.grad is not None) > 0
  # (2) the full multi-step objective back-propagates into every module (no stop-gradient anywhere)
  m.zero_grad(set_to_none=True)
  hp = MS.MultiStepHParams(horizon_weights=[1.0, 2.0, 1.0, 1.0])
  loss, logs = MS.multistep_losses(m, b, hp, 0.0)
  assert torch.isfinite(loss); loss.backward()
  for name in ("encoder", "predictor", "action_enc", "invdyn", "critic"):
    g = sum(float(p.grad.abs().sum()) for p in getattr(m, name).parameters() if p.grad is not None)
    assert g > 0, name
  assert {"mse_h1", "mse_h2", "l_rollout", "l_sig", "l_inv_roll", "l_crit", "l_crit_enc", "l_rank"} <= set(logs)
  # (3) scheduled sampling schedule: 0.2 -> 0 over the first 25 % of epochs; default 0 = pure open loop
  hs = MS.MultiStepHParams(scheduled_sampling_p=0.2)
  assert MS.ss_prob(hs, 0, 40) == pytest.approx(0.2) and MS.ss_prob(hs, 10, 40) == 0.0 and 0 < MS.ss_prob(hs, 5, 40) < 0.2
  assert MS.ss_prob(MS.MultiStepHParams(), 0, 40) == 0.0
  g = torch.Generator(); g.manual_seed(0)
  _, l2 = MS.multistep_losses(m, b, hp, 1.0, g)     # p=1: step-2 input is the encoded z_1 -> still finite
  assert np.isfinite(l2["loss"])
  assert MS.parse_horizon_weights("upweight") == [1.0, 1.25, 1.5, 1.5] and MS.parse_horizon_weights("1,2") == [1.0, 2.0, 2.0, 2.0]

def _fake_ssl_backbone(path: Path, st) -> Path:
  m = _tiny_model(7)
  sc = FeatureScaler.fit(st["train"].train_gsums(), "train")
  torch.save({"model": m.state_dict(), "jepa_cfg": dict(m.cfg.__dict__), "scaler": sc.state_dict(), "epoch": 3, "ssl": {}}, path)
  return path

@pytest.fixture(scope="module")
def trained(fixture_lance, stores, tmp_path_factory):
  st, _, _ = stores
  d = tmp_path_factory.mktemp("run")
  bb = _fake_ssl_backbone(d / "ssl_backbone.pt", st)
  res = MS.main(["--lance", str(fixture_lance), "--splits", str(SPLITS), "--out-dir", str(d / "out"), "--device", "cpu", "--epochs", "2",
                 "--batch-size", "16", "--max-steps-per-epoch", "3", "--init-ssl", str(bb), "--horizon-weights", "upweight",
                 "--scheduled-sampling-p", "0.2", "--name", "ms_test"])
  return d, res, bb

def test_checkpoint_reload_jepa_search_and_eval(trained, stores):
  d, res, bb = trained
  out = d / "out"; ck = out / "best_ms_test.pt"
  assert ck.exists() and res["checkpoint"] == str(ck)
  raw = torch.load(ck, map_location="cpu", weights_only=False)
  assert {"model", "cfg", "scaler", "epoch", "model_state", "config"} <= set(raw) and raw["kind"] == "jepa"
  assert raw["cfg"]["model"]["kind"] == "jepa" and raw["cfg"]["model"]["arch"] == MS.MODEL_ARCH
  assert raw["cfg"]["train"]["select_metric"] == "val_latent_rollout_regret_h1_4" and raw["cfg"]["train"]["root_only"] is True
  assert raw["scaler"]["fit_split"] == "train"
  # init from the SSL backbone: encoder/predictor/action_enc/invdyn loaded, critic fresh
  assert res["init"]["init"] == "ssl" and res["init"]["loaded_keys"] > 0
  assert not [k for k in res["init"]["missing"] if not k.startswith(("critic.", "sigreg."))]
  import jepa_search as JS
  import models.eval_modes as EM
  m1, sc1, cfg1 = JS.load_checkpoint(ck)
  m2, sc2, cfg2, _ = EM.load_checkpoint(ck, torch.device("cpu"))
  assert isinstance(m1, JepaWorldModel) and cfg1 == cfg2 and sc1.fit_split == "train"
  for mode in ("latent_rollout", "encoder_score", "hybrid"):
    assert mode in JS.MODES
  # reloaded model reproduces the in-training latent rollout predictions exactly
  st, _, _ = stores
  r1, _, _ = EM.predict_latent_root(m1, st["val"], sc1, torch.device("cpu"), 16)
  r2, _, _ = EM.predict_latent_root(m2, st["val"], sc2, torch.device("cpu"), 16)
  assert [x["pred_log_speedup"] for x in r1] == pytest.approx([x["pred_log_speedup"] for x in r2])

def test_summary_and_eval_preds(trained):
  d, res, _ = trained
  out = d / "out"
  summ = json.loads((out / "summary.json").read_text())
  for mode in ("latent_rollout", "encoder_score", "hybrid"):
    for s in ("val", "test_ood"):
      cell = summ["modes"][mode][s]
      assert set(cell["regret"]) >= {"H1", "H2", "H3", "H4", "mean_H1_4"} and "spearman" in cell and "valid_auroc" in cell
    assert "effective_rank" in summ["modes"][mode]["diagnostics"] and "invdyn_op_acc" in summ["modes"][mode]["diagnostics"]
  ep = json.loads((out / "eval_preds.json").read_text())
  validate_eval_preds(ep)
  assert ep["config"]["mode"] == "latent_rollout"
  assert {"val", "test_ood"} <= set(summ["latent_drift"]) and "mse_h1" in summ["latent_drift"]["val"]
  # selection on VAL only: every epoch record carries a val regret select value and no test_ood metric
  recs = [json.loads(l) for l in (out / "metrics_ms_test.jsonl").read_text().splitlines()]
  ep_recs = [r for r in recs if "epoch" in r]
  assert len(ep_recs) == 2 and all("val_lr_regret_mean_H1_4" in r for r in ep_recs)
  assert not any(k.startswith(("ood", "test")) for r in ep_recs for k in r)
  assert ep_recs[0]["ss_p"] == pytest.approx(0.2) and ep_recs[1]["ss_p"] == 0.0
  best = min(r["select_value"] for r in ep_recs)
  assert summ["best_val_select"] == pytest.approx(best)

def test_colab_plan_only_and_code_bundle(tmp_path):
  w = JL / "scripts" / "colab_v2_multistep_worker.py"
  r = subprocess.run([sys.executable, str(w), "--plan-only", "--run-tag", "t1"], capture_output=True, text=True, timeout=60,
                     env={**{k: v for k, v in os.environ.items() if k != "TINY_RSI_HF_BUCKET"}, "HF_TOKEN": ""})
  assert r.returncode == 0, r.stderr
  p = json.loads(r.stdout)
  assert p["plan_only"] and p["n_runs"] == 5 and p["parallel"] == 3
  assert p["bucket_dest"] == "hf://buckets/your-org/tiny-rsi-traces/v2/multistep/t1"
  main = [x for x in p["runs"] if x["group"] == "main"]
  assert sorted(x["seed"] for x in main) == [42, 43, 44] and all(x["init"] == "ssl" for x in main)
  assert {x["group"] for x in p["runs"]} == {"main", "ablation_init_scratch", "ablation_horizon_weights"}
  for x in p["runs"]:
    c = x["cmd"]
    assert c[1].endswith("models/multistep_jepa.py") and "--no-gpu-guard" in c and c[c.index("--gpu-id") + 1] == MS.GPU_5060TI
    assert ("--init-ssl" in c) == (x["init"] == "ssl") and x["bucket_dest"].startswith(p["bucket_dest"] + "/")
    assert "test_ood" not in " ".join(c)
  assert p["inputs"]["ssl_backbone"].endswith("track_c/l4_v1/ssl/ssl_backbone.pt")
  r2 = subprocess.run([sys.executable, str(w), "--make-code-bundle", str(tmp_path / "b.tar.gz")], capture_output=True, text=True, timeout=60)
  assert r2.returncode == 0, r2.stderr
  info = json.loads(r2.stdout)
  assert "src/models/multistep_jepa.py" in info["files"] and (tmp_path / "b.tar.gz.sha256").read_text().split()[0] == info["sha256"]
  # token redaction helper
  sys.path.insert(0, str(JL / "scripts"))
  import colab_v2_multistep_worker as W
  W.SECRETS.append("hf_SECRET123")
  assert W.redact({"argv": ["--hf-token", "hf_SECRET123"]}) == {"argv": ["--hf-token", "***"]}
  W.SECRETS.clear()
