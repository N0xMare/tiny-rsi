"""Track C (Worker 6C) CPU-only smoke tests. GPU-free by construction: CUDA_VISIBLE_DEVICES="" for this process and every child,
tinygrad children run with DEV=NULL (no CUDA context, no NVRTC), torch runs with --device cpu.

  CUDA_VISIBLE_DEVICES="" src/.venv/bin/pytest -q src/tests/test_track_c_cpu.py
"""
from __future__ import annotations

import json, os, subprocess, sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
import pytest

JL = Path(__file__).resolve().parents[1]; REPO = JL.parent
sys.path.insert(0, str(JL)); sys.path.insert(0, str(JL / "envs" / "tinygrad_rsi"))
PY = sys.executable
TG_PY = REPO / "tinygrad-target" / ".venv" / "bin" / "python"
ENV = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="2")
TINY = json.dumps({"d_model": 32, "z_dim": 32, "layers": 1, "heads": 2, "ffn_mult": 2, "d_action": 16, "pred_hidden": 64,
                   "head_hidden": 32, "sig_num_slices": 64})
ALL7 = "vit,mamba_ssm,convnext,unet,dit,gqa_mla,mobilenet"


def _tg(cmd, timeout=900):
  """Run a tinygrad-venv command inside the nix dev shell with DEV=NULL and no visible GPU."""
  env = dict(ENV, DEV="NULL")
  in_shell = os.environ.get("IN_NIX_SHELL") and os.environ.get("CUDA_PATH")
  full = cmd if in_shell else ["nix", "develop", str(REPO), "--command", *cmd]
  return subprocess.run(full, cwd=REPO, env=env, capture_output=True, text=True, timeout=timeout)


def _last_json(s: str) -> dict:
  return json.loads([l for l in s.strip().splitlines() if l.startswith("{")][-1])


@pytest.fixture(scope="module")
def work(tmp_path_factory):
  return tmp_path_factory.mktemp("track_c")


@pytest.fixture(scope="module")
def corpora(work):
  if not TG_PY.exists(): pytest.skip("tinygrad-target venv missing")
  r = _tg([str(TG_PY), str(JL / "envs/tinygrad_rsi/virgin_workloads.py"), "--families", ALL7, "--max-workloads", "2",
           "--out-pretrain", str(work / "pre"), "--out-virgin", str(work / "vir"), "--summary", str(work / "cap.json")])
  assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
  return work / "pre", work / "vir", _last_json(r.stdout)


@pytest.fixture(scope="module")
def unlabeled(work, corpora):
  pre, vir, _ = corpora
  out = work / "unl.lance"
  r = subprocess.run([PY, str(JL / "envs/tinygrad_rsi/harvest_unlabeled_cpu.py"), "--corpus", str(pre), "--corpus", str(vir),
                      "--out", str(out), "--max-kernels", "3", "--workers", "2", "--summary", str(work / "harv.json"),
                      "--tmp-dir", str(work / "harvest_tmp")],  # scratch inside pytest tmp_path, never src/runs/
                     cwd=REPO, env=ENV, capture_output=True, text=True, timeout=900)
  assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
  return out, json.loads((work / "harv.json").read_text())


@pytest.fixture(scope="module")
def labeled_fixture(work):
  """Small labeled Lance subset of traces.lance: 6 train + 2 val + 2 test_ood kernels (read-only source)."""
  import lance, collections
  src = JL / "data" / "traces.lance"
  if not src.is_dir(): pytest.skip("traces.lance missing")
  sp = json.loads((JL / "data" / "splits.json").read_text())
  ds = lance.dataset(str(src)); cnt = collections.Counter(ds.to_table(columns=["kernel_hash"]).column(0).to_pylist())
  pick = []
  for s, n in (("train", 6), ("val", 2), ("test_ood", 2)):
    pick += [h for h in sp["splits"][s] if 40 <= cnt.get(h, 0) <= 200][:n]
  out = work / "fix.lance"
  lance.write_dataset(ds.to_table(filter="kernel_hash IN (" + ",".join(f"'{h}'" for h in pick) + ")"), str(out), mode="overwrite")
  return out


def _ssl(*args, timeout=900):
  r = subprocess.run([PY, "-m", "models.ssl_pretrain", "--device", "cpu", "--splits", str(JL / "data/splits.json"), *args],
                     cwd=JL, env=ENV, capture_output=True, text=True, timeout=timeout)
  assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
  return r


# ---------------------------------------------------------------------------------------------------------- virgin_workloads
def test_virgin_workloads_capture_zero_overlap(corpora):
  pre, vir, res = corpora
  for f in ("convnext", "unet", "dit", "gqa_mla", "depthwise_mobilenet", "vit", "mamba_ssm"):
    assert res["families"].get(f, 0) >= 1, (f, res["families"])
  assert res["phase1_overlap"] == 0 and res["phase1_overlap_frac"] == 0.0
  assert res["pretrain_virgin_overlap"] == 0 and res["duplicate_hashes"] == 0
  assert res["cuda_device_opened"] is False and res["dev"] == "NULL" and res["cuda_visible_devices"] == ""
  sp = json.loads((JL / "data/splits.json").read_text())
  p1 = {k["kernel_hash"] for k in json.loads((JL / "data/phase1_corpus/index.json").read_text())["kernels"]}
  split_hashes = {h for v in sp["splits"].values() for h in v}
  ipre, ivir = json.loads((pre / "index.json").read_text()), json.loads((vir / "index.json").read_text())
  new = [k["kernel_hash"] for k in ipre["kernels"] + ivir["kernels"]]
  assert not (set(new) & p1) and not (set(new) & split_hashes)
  assert {k["model_family"] for k in ivir["kernels"]} == {"vit", "mamba_ssm"}
  assert all((pre / k["ast_file"]).exists() for k in ipre["kernels"]) and all((vir / k["ast_file"]).exists() for k in ivir["kernels"])
  lock = json.loads((vir / "virgin_ood_lock.json").read_text())
  assert lock["locked"] and lock["count"] == len(ivir["kernels"])


def test_virgin_asts_reload_and_schedule(corpora):
  """Fresh tinygrad process: every captured AST unpickles, re-canonicalizes to its kernel_hash, schedules on CUDARenderer(sm_120)."""
  pre, vir, _ = corpora
  code = (
    "import json,pickle,sys;sys.path.insert(0,sys.argv[3])\n"
    "from canonicalize import canonicalize_ast\nfrom virgin_workloads import cuda_renderer\n"
    "from tinygrad.codegen.opt.postrange import Scheduler\nfrom tinygrad.codegen.opt.heuristic import hand_coded_optimizations\n"
    "ren=cuda_renderer();bad=0;n=0\n"
    "for d in sys.argv[1:3]:\n"
    "  for k in json.load(open(d+'/index.json'))['kernels']:\n"
    "    a=pickle.load(open(d+'/'+k['ast_file'],'rb'));n+=1\n"
    "    bad+=canonicalize_ast(a)['kernel_hash']!=k['kernel_hash']\n"
    "    assert hand_coded_optimizations(Scheduler(a,ren)).shape_len>0\n"
    "from tinygrad import Device\nprint(json.dumps({'n':n,'bad':bad,'devs':sorted(Device._opened_devices)}))")
  r = _tg([str(TG_PY), "-c", code, str(pre), str(vir), str(JL / "envs/tinygrad_rsi")])
  assert r.returncode == 0, r.stderr[-3000:]
  res = _last_json(r.stdout)
  assert res["n"] > 0 and res["bad"] == 0 and not any(d.startswith("CUDA") for d in res["devs"])


def test_workload_registry_static():
  import virgin_workloads as V
  assert set(V.PRETRAIN_FAMILIES).isdisjoint(V.VIRGIN_FAMILIES)
  assert not set(V.TRACK_C_FAMILIES) & {"resnet", "gpt2", "qwen", "llama", "whisper", "moe_synth"}
  assert V.canon_family("mobilenet") == "depthwise_mobilenet"


# ---------------------------------------------------------------------------------------------------------- harvest_unlabeled_cpu
def test_harvest_unlabeled_lance_schema_and_chains(unlabeled):
  out, summ = unlabeled
  import lance
  from harvest_unlabeled_cpu import unlabeled_schema, EXCLUDED_FAMILIES
  from models.dataset import read_lance_rows, TraceStore, ChainDataset
  assert summ["kernels_done"] == 3 and summ["kernel_errors"] == 0 and summ["dataset_rows"] > 100
  assert summ["worker_summary"]["cuda_device_opened"] is False and summ["worker_start"]["cuda_visible_devices"] == ""
  assert summ["selection"]["rejected"].get("excluded_family:vit", 0) + summ["selection"]["rejected"].get("excluded_family:mamba_ssm", 0) > 0
  ds = lance.dataset(str(out))
  assert ds.schema.equals(unlabeled_schema())
  t = ds.to_table(columns=["model_family", "valid", "log_speedup", "labeled", "step"]).to_pydict()
  assert not set(t["model_family"]) & set(EXCLUDED_FAMILIES)
  assert not any(t["valid"]) and all(x is None for x in t["log_speedup"]) and not any(t["labeled"])
  assert max(t["step"]) >= 1
  st = TraceStore(read_lance_rows(str(out)), "pretrain")
  ch = ChainDataset(st, root_only=True).chains
  assert len(ch) == len(st.rows) and max(c["H"] for c in ch) >= 2
  assert {r["action"]["op_name"] for r in st.rows} <= {"TC", "SPLIT", "PADTO", "SWAP"}
  for c in ch:   # (G_t, a_t, G_{t+1}) chains link: parent's G_{t+1} is the child's G_t
    assert all(st.rows[a]["g_t1"] == st.rows[b]["g_t"] for a, b in zip(c["rows"][:-1], c["rows"][1:]))


@pytest.mark.skipif(not (JL / "data/phase1_corpus/index.json").is_file(), reason="phase1_corpus not present")
def test_harvest_selection_leakage_guard(tmp_path):
  from harvest_unlabeled_cpu import select_kernels
  sel, stats = select_kernels([JL / "data/phase1_corpus"], JL / "data/splits.json")
  sp = json.loads((JL / "data/splits.json").read_text())
  hs = {k["kernel_hash"] for _, k in sel}
  assert hs <= set(sp["splits"]["train"]) and len(hs) == len(sp["splits"]["train"])
  assert stats["rejected"].get("splits_val_or_test_ood", 0) == len(sp["splits"]["val"])


# ---------------------------------------------------------------------------------------------------------- ssl_pretrain
@pytest.fixture(scope="module")
def backbone(work, unlabeled):
  out, _ = unlabeled
  _ssl("--mode", "pretrain", "--unlabeled", str(out), "--out-dir", str(work / "run"), "--epochs", "1", "--max-steps-per-epoch", "2",
       "--batch-size", "32", "--ssl-val-frac", "0.34", "--model-overrides", TINY)
  return work / "run" / "ssl_backbone.pt"


def test_ssl_pretrain_zero_labels(backbone, work):
  import torch
  ck = torch.load(backbone, map_location="cpu", weights_only=False)
  assert ck["jepa_cfg"]["lambda_val"] == 0.0 and ck["jepa_cfg"]["invdyn_label_smoothing"] == 0.05
  assert ck["ssl"]["rows_with_labels_ignored"] == 0 and "no critic" in ck["ssl"]["objective"]
  s = json.loads((work / "run" / "ssl_pretrain_summary.json").read_text())
  assert s["final_sslval"]["l_pred"] is not None and s["final_sslval"]["l_sig"] is not None
  recs = [json.loads(l) for l in (work / "run" / "metrics_ssl_pretrain.jsonl").read_text().splitlines()]
  assert not any(k.startswith(("sslval_l_y", "sslval_l_valid")) for r in recs for k in r)


def test_ssl_loss_never_reads_labels_and_critic_frozen(unlabeled):
  import torch
  from models.ssl_pretrain import ssl_forward_losses, _split_unlabeled
  from models.dataset import read_lance_rows, make_loader
  from models.jepa_world_model import JepaConfig, JepaWorldModel
  rows = read_lance_rows(str(unlabeled[0]))
  st, _ = _split_unlabeled(rows, 0.0)
  m = JepaWorldModel(JepaConfig.from_dict(json.loads(TINY)))
  b = next(iter(make_loader(st, None, 16, False, root_only=True, kernel_group_size=4)))
  b["y"] = torch.full_like(b["y"], float("nan")); b["valid"] = torch.full_like(b["valid"], float("nan"))   # poison labels
  loss, logs = ssl_forward_losses(m, b)
  assert torch.isfinite(loss); loss.backward()
  assert all(p.grad is None for p in m.critic.parameters())


def test_unlabeled_leakage_guard_aborts(tmp_path, unlabeled):
  import lance
  from models.ssl_pretrain import load_unlabeled_store
  t = lance.dataset(str(unlabeled[0])).to_table()
  fam = t.column("model_family").to_pylist(); fam[0] = "vit"
  import pyarrow as pa
  bad = t.set_column(t.schema.get_field_index("model_family"), "model_family", pa.array(fam))
  lance.write_dataset(bad, str(tmp_path / "bad.lance"))
  with pytest.raises(RuntimeError, match="leakage guard"): load_unlabeled_store(str(tmp_path / "bad.lance"), JL / "data/splits.json")


def test_label_subset_stratified_deterministic():
  from models.ssl_pretrain import label_subset
  sp = json.loads((JL / "data/splits.json").read_text()); tr = set(sp["splits"]["train"]); k2f = sp["kernel_to_family"]
  a, b = label_subset(tr, k2f, 0.1, 42), label_subset(tr, k2f, 0.1, 42)
  assert a == b and a <= tr and {k2f[h] for h in a} == {k2f[h] for h in tr}
  assert abs(len(a) - 0.1 * len(tr)) <= 3 and label_subset(tr, k2f, 0.1, 43) != a and label_subset(tr, k2f, 1.0, 42) == tr


@pytest.mark.parametrize("frac", [0.1, 0.25, 1.0])
def test_probe_and_finetune_label_fracs(backbone, labeled_fixture, work, frac):
  out = work / "sweep"
  common = ["--lance", str(labeled_fixture), "--out-dir", str(out), "--label-frac", str(frac), "--epochs", "1",
            "--max-steps-per-epoch", "2", "--seed", "42"]
  _ssl("--mode", "probe", "--backbone", str(backbone), *common)
  _ssl("--mode", "finetune", "--backbone", str(backbone), *common)
  pr = json.loads((out / f"JEPA_SSL_probe_f{frac:g}_s42" / "summary.json").read_text())
  ft = json.loads((out / f"JEPA_SSL_finetune_f{frac:g}_s42" / "summary.json").read_text())
  assert pr["init"]["missing"] == [] and pr["init"]["unexpected"] == []
  assert pr["trainable_params"] < ft["trainable_params"]           # probe: critic only
  for s in (pr, ft):
    assert s["train_kernels"] >= 3 and Path(s["checkpoint"]).exists()
    assert s["val"]["rollout_regret"] is not None and s["test_ood"]["rollout_regret"] is not None
    assert s["diagnostics"]["monitor_ood"] is False


def test_scratch_baselines(labeled_fixture, work):
  common = ["--lance", str(labeled_fixture), "--out-dir", str(work / "sweep"), "--label-frac", "0.25", "--epochs", "1",
            "--max-steps-per-epoch", "2", "--seed", "43", "--model-overrides", TINY]
  _ssl("--mode", "scratch", "--kind", "jepa", *common); _ssl("--mode", "scratch", "--kind", "supervised", *common)
  for n in ("JEPA_scratch", "B2_AB2_scratch"):
    s = json.loads((work / "sweep" / f"{n}_f0.25_s43" / "summary.json").read_text())
    assert s["init"]["loaded"] is None and s["test_ood"]["rollout_regret"] is not None


def test_latent_uncertainty_diagnostic(backbone, labeled_fixture, work):
  ck = work / "sweep" / "JEPA_SSL_finetune_f1_s42" / "best_JEPA_SSL_finetune_f1_s42.pt"
  if not ck.exists():
    _ssl("--mode", "finetune", "--backbone", str(backbone), "--lance", str(labeled_fixture), "--out-dir", str(work / "sweep"),
         "--label-frac", "1.0", "--epochs", "1", "--max-steps-per-epoch", "2", "--seed", "42")
  _ssl("--mode", "uncertainty", "--lance", str(labeled_fixture), "--checkpoint", str(ck), "--out-dir", str(work / "unc"))
  u = json.loads((work / "unc" / "uncertainty_JEPA_SSL_finetune_f1_s42.json").read_text())
  for s in ("val", "test_ood"):
    d = u["splits"][s]
    assert d["n"] >= 3 and d["spearman_div_err"] is not None and -1 <= d["spearman_div_err"] <= 1
    assert d["auroc_div_err_gt_median"] is not None and 0 <= d["auroc_div_err_gt_median"] <= 1 and d["per_horizon"]


def test_virgin_eval_requires_flag_and_is_one_shot(backbone, work, corpora, labeled_fixture):
  ck = work / "sweep" / "JEPA_SSL_probe_f1_s42" / "best_JEPA_SSL_probe_f1_s42.pt"
  r = subprocess.run([PY, "-m", "models.ssl_pretrain", "--mode", "evaluate", "--device", "cpu", "--checkpoint", str(ck),
                      "--virgin-lance", str(labeled_fixture), "--out-dir", str(work / "ve")], cwd=JL, env=ENV, capture_output=True, text=True)
  assert r.returncode != 0 and "final-virgin-eval" in (r.stdout + r.stderr)
  from models.ssl_pretrain import _ledger_check, _ledger_add
  led = _ledger_check(work / "ve" / "ledger.json", "abc", "evaluate", False)
  _ledger_add(work / "ve" / "ledger.json", led, {"checkpoint_sha256": "abc", "what": "evaluate"})
  with pytest.raises(RuntimeError, match="one-shot"): _ledger_check(work / "ve" / "ledger.json", "abc", "evaluate", False)


# ---------------------------------------------------------------------------------------------------------- colab worker
def test_colab_worker_plan_only():
  import py_compile
  py_compile.compile(str(JL / "scripts/colab_track_c_worker.py"), doraise=True)
  r = subprocess.run([PY, str(JL / "scripts/colab_track_c_worker.py"), "--plan-only"], env=ENV, capture_output=True, text=True, timeout=60)
  assert r.returncode == 0, r.stderr
  p = json.loads(r.stdout)
  assert p["n_stage2_runs"] == 36 and set(p["excluded_from_ssl"]) == {"llama", "whisper", "moe_synth", "vit", "mamba_ssm"}
  meth = {x["method"] for x in p["stage2"]}
  assert meth == {"JEPA_SSL_probe", "JEPA_SSL_finetune", "JEPA_scratch", "B2_AB2_scratch"}
  assert {x["seed"] for x in p["stage2"]} == {42, 43, 44} and {x["frac"] for x in p["stage2"]} == {0.1, 0.25, 1.0}
  assert "--lambda-val" not in p["stage1"]["cmd"] and "--mode" in p["stage1"]["cmd"]
  for job in [p["stage1"], *p["stage2"], *p["stage3"]]:                 # every path handed to a child is absolute
    for flag in ("--lance", "--splits", "--checkpoint", "--out-dir", "--unlabeled", "--backbone", "--virgin-lance"):
      if flag in job["cmd"]: assert Path(job["cmd"][job["cmd"].index(flag) + 1]).is_absolute(), (flag, job["cmd"])
