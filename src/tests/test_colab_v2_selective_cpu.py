"""CPU-only tests for scripts/colab_v2_selective_worker.py (no GPU, no network, no installs)."""
import base64, contextlib, io, json, subprocess, sys
from pathlib import Path

import pytest

JL = Path(__file__).resolve().parents[1]
SCRIPT = JL / "scripts" / "colab_v2_selective_worker.py"
sys.path.insert(0, str(JL / "scripts")); sys.path.insert(0, str(JL / "envs" / "tinygrad_rsi"))
import colab_v2_selective_worker as W  # noqa: E402
import jepa_search as JS  # noqa: E402

EXTRA = "v2/multistep/a100/best_ms_ssl_uniform_s42.pt"
DEFAULT_BUCKET = "hf://buckets/your-org/tiny-rsi-traces"   # run_plan uses a hermetic env (no TINY_RSI_HF_BUCKET)
V2A = ["jepa_ab2_enc_k4_sel_expk8_q95", "jepa_ab2_enc_k4_sel_expk8_q90", "jepa_ab2_enc_k8_cal", "supervised_ab2_enc_k8_cal",
       "jepa_ssl_f1_s42_enc_k4_cal", "jepa_ssl_f1_s42_enc_k4_sel_expk8_q90"]

def run_plan(*args):
  p = subprocess.run([sys.executable, str(SCRIPT), "--plan-only", *args], capture_output=True, text=True, timeout=60,
                     env={"PATH": "/usr/bin:/bin", "HOME": "/nonexistent"})
  assert p.returncode == 0, p.stderr
  return json.loads(p.stdout), p.stdout + p.stderr

def parse_js(args):
  """Run jepa_search.main() on the exact generated argv with controller/helper stubbed -> the argparse Namespace."""
  got = {}
  orig = JS.controller_main, JS.helper_main
  JS.controller_main = lambda ns: got.setdefault("ns", ns) and 0
  JS.helper_main = lambda ns: pytest.fail("helper must not be invoked")
  try:
    with contextlib.redirect_stderr(io.StringIO()) as err:
      try: rc = JS.main(args)
      except SystemExit as e: pytest.fail(f"jepa_search argparse rejected {args}: {err.getvalue()} (exit {e.code})")
  finally: JS.controller_main, JS.helper_main = orig
  assert rc == 0 and "ns" in got
  return got["ns"]

@pytest.mark.parametrize("tag,sm", [("l4", 58), ("a100", 108)])
def test_plan_only_v2a(tag, sm):
  plan, _ = run_plan("--gpu-tag", tag)
  assert plan["plan_only"] and plan["gpu_tag"] == tag and plan["expected_sm_count"] == sm and plan["token_present"] is False
  assert [r["name"] for r in plan["runs"]] == V2A
  assert plan["beam4_cache_source"] == f"{DEFAULT_BUCKET}/phase3/{tag}/beam4_cache_{tag}.json"
  assert plan["upload_to"] == f"{DEFAULT_BUCKET}/v2/selective_{tag}/"
  assert plan["val_lance_source"] == f"{DEFAULT_BUCKET}/traces.lance"
  assert plan["bundle"].endswith("v2/selective_bundle/selective_bundle.tar.gz")
  assert plan["guard_relaxations"] == {"GPU_GUARD_ALLOW_NO_PERSIST": "1", "GPU_GUARD_ALLOW_NAMES": "python,python3,python3.12"}
  assert f"colab_summary_selective_{tag}.json" in plan["outputs"]
  for r in plan["runs"]:
    a = r["args"]
    assert a[a.index("--beam4-cache") + 1].endswith(f"/out/beam4_cache_{tag}.json")
    assert a[a.index("--out-file") + 1] == f"search_bench_{r['name']}.json"

@pytest.mark.parametrize("tag", ["l4", "a100"])
def test_plan_only_with_extra_ckpt(tag):
  plan, _ = run_plan("--gpu-tag", tag, "--extra-ckpt", EXTRA, "--extra-tag", "ms_ssl_uniform_s42")
  names = [r["name"] for r in plan["runs"]]
  assert names == V2A + ["ms_ssl_uniform_s42_latent_k4_cal", "ms_ssl_uniform_s42_encoder_k4_cal"]
  assert plan["extra_ckpts"] == [{"tag": "ms_ssl_uniform_s42", "source": f"{DEFAULT_BUCKET}/{EXTRA}"}]
  lat, enc = plan["runs"][-2:]
  assert lat["mode"] == "latent_rollout" and enc["mode"] == "encoder_score" and lat["top_k"] == enc["top_k"] == 4
  assert lat["checkpoint"] == enc["checkpoint"] == f"/tmp/tiny-rsi/src/runs/v2/extra_ckpts/ms_ssl_uniform_s42/best_ms_ssl_uniform_s42.pt"
  # suite none + default tag + --only
  plan, _ = run_plan("--gpu-tag", tag, "--suite", "none", "--extra-ckpt", EXTRA, "--only", "ms_ssl_uniform_s42_encoder_k4_cal")
  assert [r["name"] for r in plan["runs"]] == ["ms_ssl_uniform_s42_encoder_k4_cal"] and plan["val_lance_source"] is None

def test_only_filter_and_bad_names():
  plan, _ = run_plan("--gpu-tag", "l4", "--only", "jepa_ab2_enc_k8_cal,supervised_ab2_enc_k8_cal")
  assert [r["name"] for r in plan["runs"]] == ["jepa_ab2_enc_k8_cal", "supervised_ab2_enc_k8_cal"] and plan["val_lance_source"] is None
  p = subprocess.run([sys.executable, str(SCRIPT), "--plan-only", "--gpu-tag", "l4", "--only", "nope"], capture_output=True, text=True)
  assert p.returncode != 0 and "unknown run" in p.stderr
  p = subprocess.run([sys.executable, str(SCRIPT), "--plan-only", "--extra-ckpt", "hf://x/y.pt"], capture_output=True, text=True)
  assert p.returncode != 0

def _all_runs(tag):
  a = W.build_parser().parse_args(["--plan-only", "--gpu-tag", tag, "--extra-ckpt", EXTRA])
  return W.build_runs(a, Path("/tmp/tiny-rsi"), tag)

@pytest.mark.parametrize("tag", ["l4", "a100", "g4"])
def test_every_run_parses_with_jepa_search_cli(tag):
  runs = _all_runs(tag)
  assert len(runs) == 8
  for r in runs:
    assert r["args"][0] == "envs/tinygrad_rsi/jepa_search.py"
    ns = parse_js(r["args"][1:])
    assert ns.helper is False and ns.no_nix is True and ns.calibrate is True and ns.cal_mode == "similarity" and ns.sequential_anchor is True
    assert ns.beam_width == 4 and ns.horizon == 6 and ns.top_k == r["top_k"] and ns.mode == r["mode"]
    assert ns.method == r["name"] and ns.out_file == f"search_bench_{r['name']}.json" and ns.out_dir == "/tmp/tiny-rsi/out"
    assert str(ns.checkpoint) == r["checkpoint"] and str(ns.kernels) == "/tmp/tiny-rsi/work/transfer_kernels_60.json"
    assert str(ns.corpus) == "/tmp/tiny-rsi/src/runs/phase3/corpus_360" and str(ns.splits) == "/tmp/tiny-rsi/src/data/splits.json"
    assert str(ns.beam4_cache) == f"/tmp/tiny-rsi/out/beam4_cache_{tag}.json" and ns.skip_beam4 is False
    assert ns.padto is True and ns.latent_shift is False and ns.role is None and ns.selective_tau is None and not ns.selective_calibrate_only
    if r["selective"]:
      assert ns.selective_mode == "expand_k" and ns.selective_expand_k == 8 and ns.selective_q_val in (0.95, 0.90)
      assert str(ns.val_lance) == "/tmp/tiny-rsi/src/data/traces.lance" and ns.selective_val_gpu_id == JS.DEFAULT_5060TI_GPU_ID
      assert ns.mode == "encoder_score" and ns.top_k == 4
    else:
      assert ns.selective_mode == "none" and ns.selective_q_val is None and ns.val_lance is None
  spec = {r["name"]: r for r in runs}
  assert parse_js(spec["jepa_ab2_enc_k4_sel_expk8_q95"]["args"][1:]).selective_q_val == 0.95
  assert parse_js(spec["jepa_ssl_f1_s42_enc_k4_sel_expk8_q90"]["args"][1:]).selective_q_val == 0.90
  assert spec["supervised_ab2_enc_k8_cal"]["checkpoint"].endswith("runs/phase2/supervised_ab2/best_supervised_ab2.pt")
  assert spec["jepa_ssl_f1_s42_enc_k4_cal"]["checkpoint"].endswith("JEPA_SSL_finetune_f1_s42/best_JEPA_SSL_finetune_f1_s42.pt")

def test_jepa_search_parser_has_no_unknown_flags():
  """Every flag the worker emits must be declared in jepa_search.main() (guards against e.g. a non-existent --cal-anchor)."""
  src = (JL / "envs" / "tinygrad_rsi" / "jepa_search.py").read_text()
  for r in _all_runs("l4"):
    for x in r["args"][1:]:
      if x.startswith("--"): assert f'"{x}"' in src or f'"--{x[5:]}"' in src and x.startswith("--no-"), x
  assert '"--cal-anchor"' not in src   # => "--cal-anchor sequential" is expressed as --sequential-anchor

def test_ipython_exec_without___file__(monkeypatch, capsys):
  src = SCRIPT.read_text()
  g = {"__name__": "colab_kernel"}                       # import-like exec: no __file__, main() not run
  exec(compile(src, "<colab-cell>", "exec"), g)
  assert "__file__" not in g and g["HERE"] == Path.cwd() and g["JEPA_LAB"] == Path.cwd().parent
  assert g["main"](["--plan-only", "--gpu-tag", "l4"]) == 0
  assert json.loads(capsys.readouterr().out)["gpu_tag"] == "l4"
  monkeypatch.setattr(sys, "argv", ["colab_v2_selective_worker.py", "--plan-only", "--gpu-tag", "a100", "--extra-ckpt", EXTRA])
  g2 = {"__name__": "__main__"}                          # how `colab run` executes the uploaded file
  exec(compile(src, "<colab-cell>", "exec"), g2)        # rc 0 -> must NOT raise SystemExit / NameError
  plan = json.loads(capsys.readouterr().out)
  assert plan["gpu_tag"] == "a100" and len(plan["runs"]) == 8

def test_token_redaction(monkeypatch, capsys):
  tok = "hf_" + "dummyRedactionTest" + "0123456789"  # built by concatenation: no literal token in source
  b64 = base64.b64encode(tok.encode()).decode()
  monkeypatch.delenv("HF_TOKEN", raising=False)
  monkeypatch.setattr(W, "SECRETS", [])
  monkeypatch.setattr(sys, "argv", ["w.py", "--plan-only", "--hf-token-b64", b64])
  assert W.main(["--plan-only", "--gpu-tag", "l4", "--hf-token-b64", b64]) == 0
  out = capsys.readouterr().out
  assert tok not in out and b64 not in out and json.loads(out)["token_present"] is True and "***" in out
  assert W.redact({"a": [f"x{tok}y", {"k": b64}]}) == {"a": ["x***y", {"k": "***"}]}
  W.log("token is", tok, b64)
  rc, o = W.sh([sys.executable, "-c", f"print('leak {tok} {b64}')"], capture=True, quiet=False)
  allout = capsys.readouterr().out + o
  assert rc == 0 and tok not in allout and b64 not in allout and allout.count("***") >= 4
  # env token path
  monkeypatch.setattr(W, "SECRETS", []); monkeypatch.setenv("HF_TOKEN", tok)
  monkeypatch.setattr(sys, "argv", ["w.py", "--plan-only"])
  assert W.main(["--plan-only", "--gpu-tag", "a100"]) == 0
  out = capsys.readouterr().out
  assert tok not in out and json.loads(out)["token_present"] is True

def test_tag_from_name():
  assert W.tag_from_name("NVIDIA L4") == "l4" and W.tag_from_name("NVIDIA A100-SXM4-40GB") == "a100"
  assert W.tag_from_name("NVIDIA RTX PRO 6000 Blackwell Server Edition") == "g4" and W.tag_from_name("NVIDIA L40S") == "nvidia_l40s"

def test_bundle_inputs_present_and_cover_runs():
  members = W.bundle_members(JL)
  missing = [f for f in members if not (JL / f).is_file()]
  if any(f.endswith(".pt") for f in missing): pytest.skip(f"checkpoints not present locally: {missing}")
  assert not missing
  for f in ("envs/tinygrad_rsi/jepa_search.py", "eval/eval_abstention_curve.py", "models/dataset.py", "scripts/gpu_guard.py",
            "data/splits.json", "runs/phase3/ood_transfer_60.json", "runs/phase3/corpus_360/index.json", "configs/phase2_jepa_ablation2.toml"):
    assert f in members
  assert not any("traces.lance" in f for f in members)   # VAL lance is pulled from the bucket on the VM, never bundled
  root = Path("/tmp/tiny-rsi/src")
  for r in W.build_runs(W.build_parser().parse_args(["--plan-only", "--gpu-tag", "l4"]), Path("/tmp/tiny-rsi"), "l4"):
    assert str(Path(r["checkpoint"]).relative_to(root)) in members
  ood = [k["kernel_hash"] for k in json.loads((JL / W.OOD_REL).read_text())["kernels"]]
  idx = {k["kernel_hash"] for k in json.loads((JL / W.CORPUS_REL / "index.json").read_text())["kernels"]}
  assert len(ood) == 60 and set(ood) <= idx

def test_summarize_search_tau_parity(tmp_path):
  d = {"method": "jepa_ab2_enc_k4_sel_expk8_q95", "mode": "encoder_score", "kernels": [
         {"valid": True, "speedup_vs_heuristic": 2.0, "beam4_valid": True, "beam4_best_us": 10.0, "method_best_us": 10.0, "wall_time_fraction": 0.1}],
       "selective": {"mode": "expand_k", "tau_val": 5.0, "n_escalated": 1}, "selective_calibration": {"tau_val": 5.0, "test_ood_rows_read": 0}}
  p = tmp_path / "s.json"; p.write_text(json.dumps(d))
  s = W.summarize_search(p, {"jepa_ab2_enc_k4_sel_expk8_q95": {"tau_val": 5.0}})
  assert s["geomean_speedup_vs_heuristic"] == pytest.approx(2.0) and s["geomean_speedup_vs_beam4"] == pytest.approx(1.0)
  assert s["tau_parity_vs_5060ti"]["match_1e-4"] and s["selective_calibration"]["test_ood_rows_read"] == 0
