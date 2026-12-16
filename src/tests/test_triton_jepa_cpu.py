"""CPU contracts and Triton interpreter numerics. No device queries."""

import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from envs.triton_jepa import featurize as F
from envs.triton_jepa import harvester as H
from envs.triton_jepa import kernels as K
from envs.triton_jepa import live_autotuner as L
from models import triton_jepa as M


@pytest.fixture(scope="module", autouse=True)
def cpu():
    assert os.environ["CUDA_VISIBLE_DEVICES"] == ""
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(threads)


CAT = K.make_catalog()


def test_catalog(tmp_path):
    assert CAT == K.make_catalog() and len(CAT) == 96
    path = tmp_path / "triton_splits.json"
    data = K.make_splits(CAT, path)
    assert data == K.make_splits(CAT, path) and data["splits_sha256"] == M.split_hash()
    assert [len(data[k]) for k in ["train", "val", "test_ood"]] == [50, 10, 36]
    assert len({s["kernel_hash"] for s in CAT}) == 96

    def values(split, fn):
        return {fn(s) for s in CAT if s["split"] == split}

    assert values("train", lambda s: s["family"]).isdisjoint(
        values("test_ood", lambda s: s["family"])
    )
    assert values("train", lambda s: str(s["shape_params"])).isdisjoint(
        values("val", lambda s: str(s["shape_params"]))
    )
    with pytest.raises(ValueError):
        K.make_splits(CAT + [CAT[0]], path)
    with pytest.raises(ValueError):
        K.make_splits(CAT[:-1], path)


def test_features():
    for name in F.GPU_REGISTRY:
        gpu = F.detect_gpu_spec(name)
        assert (
            gpu.shape == (8,)
            and gpu.dtype == np.float32
            and gpu[6] == 32 * (1 + gpu[7])
        )
    assert F.detect_gpu_spec("gfx950")[7] == F.detect_gpu_spec("gfx942")[7] == 1
    for s in CAT:
        t = F.extract_kernel_tokens(s)
        assert t.shape == (12, F.TOKEN_DIM) and np.isfinite(t).all()
        np.testing.assert_equal(
            t, F.extract_kernel_tokens(dict(s, kernel_hash="hidden", split="unknown"))
        )
        cs = K.configs(s)
        assert len(cs) == 36 and cs[0] == K.default_config(s)
        assert {c["num_warps"] for c in cs} == {2, 4, 8} and {
            c["num_stages"] for c in cs
        } == set(range(1, 6))
        v, f = F.encode_config_action(cs[-1], s, gpu)
        assert len(v) == len(F.ACTION_KEYS) and f.keys() == F.FACTORS.keys()
    # Batch=1 has exactly the same structural description as unbatched.
    assert np.array_equal(
        F.extract_kernel_tokens(CAT[0]),
        F.extract_kernel_tokens(dict(CAT[0], family=K.BMM)),
    )


def test_interpreter():
    # Triton 3.8 interpreter dot treats BF16 storage as uint16, so exercise
    # dot via fp16/fp32 and run all BF16 non-dot families as well.
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
from envs.triton_jepa import kernels as K
import torch
torch.set_num_threads(1)
for s in K.make_catalog()[:16]:
 for causal in ([0,1] if s['family']==K.ATTN else [0]):
  p=s['shape_params'];p.update({a:dict(B=2,H=1,S=65,D=32,K=65,N=61,M=17,C=causal)[a] for a in p})
  args=K.inputs(s,'cpu');ref=K.reference(s,*args)
  assert ref.dtype==args[0].dtype and torch.isfinite(ref).all()
  if s['dtype']=='bf16' and s['family'] in (K.GEMM,K.BMM,K.ATTN):continue
  out=K.launcher(s,K.default_config(s),args)();a,r=K.tolerances(s)
  torch.testing.assert_close(out,ref,atol=a,rtol=r)
""",
        ],
        cwd=ROOT,
        env=dict(os.environ, TRITON_INTERPRET="1"),
        check=True,
    )


def test_dry_runs(capsys, monkeypatch):
    monkeypatch.setattr(
        torch.cuda, "get_device_properties", lambda *_: pytest.fail("device query")
    )
    H.main(["--dry-run"])
    assert json.loads(capsys.readouterr().out)["transitions"] == 3456
    L.main(["--dry-run", "--gpu-name", "MI350X"])
    plan = json.loads(capsys.readouterr().out)
    assert plan["kernels"] == 36 and "exhaustive" in plan["policies"]
    assert len(H.select(True)) == 8 and len(H.select(False, 2)) == 2


def test_drift():
    def snap(gfx=1000, mem=1000, temp=80):
        return {
            "clocks.current.graphics": gfx,
            "clocks.current.memory": mem,
            "temperature.gpu": temp,
        }

    assert not H.check_drift(snap(), snap(1030))["drift_rejected"]
    for bad in [snap(1031), snap(mem=959), snap(temp=81)]:
        assert H.check_drift(snap(), bad)["drift_rejected"]


def synthetic(name):
    gpu = F.detect_gpu_spec(name)
    rows = []
    sha = M.split_hash()
    for s in [CAT[0], CAT[2], CAT[-16], CAT[6]]:
        for i, c in enumerate(K.configs(s)[:9]):
            y = 0.05 * i
            ok = i != 7
            r = H.blank(s, c, gpu)
            r.update(
                splits_sha256=sha,
                valid=ok,
                allclose=ok,
                reason="" if ok else "compile",
                default_us=10.0,
                exec_us_median=10 * math.exp(-y) if ok else None,
                exec_us_iqr=0.04,
                log_speedup=y if ok else None,
            )
            rows.append(r)
    return rows


def test_transitions():
    model = M.TritonJEPA()
    assert 1_500_000 < sum(p.numel() for p in model.parameters()) < 3_000_000
    rows = synthetic("L4")
    fit = rows[:18]
    with pytest.raises(ValueError):
        M.fit_scaler(rows)
    scale = M.fit_scaler(fit)
    x = M.tensors(fit, scale, "cpu")
    o = model(*x[:4])
    torch.testing.assert_close(o["divergence"], (o["pred"] - o["latent"]).norm(dim=-1))
    assert len(o["inv"]) == 5 and o["divergence"].shape == (18,)
    altered = [dict(r, log_speedup=999, valid=False) for r in fit]
    for a, b in zip(x, M.tensors(altered, scale, "cpu")):
        torch.testing.assert_close(a, b)


def test_calibration():
    np.testing.assert_allclose(
        M.calibrate([1.0, 2.0, 3.0], [0, 1], [0.0, 0.0]), [-0.5, 0.5, 1.5]
    )
    assert M.aurc([0, 1], [0, 2]) == 0.5
    assert len(L.choose(range(12), [1] * 12, 3, 0, 0.5)) == 8
    assert L.choose(range(12), [0] * 12, 3, 2, 0.5) == [0, 11, 10]
    assert L.crossover(
        {"policy": "a", "wall_ms": 1, "exec_us_median": 3},
        {"policy": "b", "wall_ms": 2, "exec_us_median": 2},
    ) == {"winner": "b", "steps": 1000}


def test_train_eval_logo(tmp_path, capsys):
    paths = []
    for name in ("A100", "MI300X"):
        folder = tmp_path / name
        folder.mkdir()
        K.make_splits(CAT, folder / "triton_splits.json")
        path = folder / "harvest.json"
        paths.append(str(path))
        path.write_text(
            json.dumps({"splits_sha256": M.split_hash(), "rows": synthetic(name)})
        )
    for mode in ("train", "eval", "logo"):
        M.main(
            [
                "--mode",
                mode,
                "--inputs",
                *paths,
                "--epochs",
                "1",
                "--seeds",
                "42",
                "--out",
                str(tmp_path),
            ]
        )
        results = json.loads(capsys.readouterr().out)["results"]
        assert len(results) == (16 if mode == "logo" else 8)
        assert {r["model"] for r in results} == set(M.MODELS)
        for r in results:
            assert (
                0 <= r["oracle_pct@8"] <= 100
                and r["aurc"] >= 0
                and math.isfinite(r["delta_2shot"])
            )
            if r["model"] == "TritonJEPA":
                assert r["effective_rank"] > 0 and 0 <= r["invdyn_accuracy"] <= 1
            if mode == "logo":
                assert r["held_gpu"] and r["groups"] == 1
    path.with_name("triton_splits.json").write_text("{}")
    with pytest.raises(ValueError):
        M.load_rows([path])


def test_isolation():
    assert "tinygrad" not in sys.modules
    for p in [
        *(ROOT / "envs/triton_jepa").glob("*.py"),
        ROOT / "models/triton_jepa.py",
    ]:
        src = p.read_text()
        assert all(v not in src for v in ("tinygrad", "/ho" + "me/", "hf:" + "//"))


@pytest.mark.parametrize("success", [True, False])
def test_fake_events_and_compile_failure(monkeypatch, success):
    from unittest.mock import Mock

    timer = object.__new__(H.Timer)
    timer.gpu = F.detect_gpu_spec("L4")
    timer.repeats = 3
    timer.flush = Mock()
    monkeypatch.setattr(torch.cuda, "synchronize", Mock())
    monkeypatch.setattr(torch.cuda, "empty_cache", Mock())
    events = Mock()
    events.elapsed_time.side_effect = [0.005, 0.003, 0.004] * 2
    monkeypatch.setattr(torch.cuda, "Event", lambda **kw: events)
    timer.sample = Mock(
        side_effect=[
            {
                "temperature.gpu": 60,
                "clocks.current.graphics": g,
                "clocks.current.memory": 1000,
            }
            for g in (1000, 1100, 1000, 1000 if success else 1100)
        ]
    )
    s = CAT[0]
    ref = torch.ones(3)
    monkeypatch.setattr(K, "launcher", lambda *_: lambda: ref)
    row = timer.measure(s, K.default_config(s), (), ref)
    assert (
        row["retry"] == 1
        and row["valid"] == success
        and row["drift_rejected"] != success
    )
    assert timer.flush.add_.call_count == 14
    if success:
        assert row["exec_us_median"] == 4 and row["exec_us_iqr"] == 1
    else:
        assert row["exec_us_median"] is None
    monkeypatch.setattr(
        K, "launcher", Mock(side_effect=torch.OutOfMemoryError("resource limit"))
    )
    row = timer.measure(s, K.default_config(s), (), ref)
    assert not row["valid"] and "resource limit" in row["reason"]
    torch.cuda.empty_cache.assert_called()


def test_amd_guard(monkeypatch):
    def query(cmd, **kw):
        if "process" in cmd:
            return '[{"pid":99999999}]'
        if "metric" in cmd:
            return '[{"clock":{"gfx":{"cur":"1650 MHz"},"mem":"1100 MHz"},"temperature":{"edge":45,"hotspot":55}}]'
        if "--showpids" in cmd:
            return "{}"
        return (
            '{"card0":{"sclk":"1400MHz","mclk":"1100MHz","Temperature (edge)":"55C"}}'
        )

    monkeypatch.setattr(H.subprocess, "check_output", query)
    monkeypatch.setattr(H.shutil, "which", lambda _: True)
    g = H.AMDGuard(require_persistence=False)
    assert not g.preflight()["ok"] and g._snap()["gpu"]["temperature.gpu"] == 55
    monkeypatch.setattr(H.shutil, "which", lambda _: False)
    assert g.preflight()["ok"] and g._snap()["gpu"]["clocks.current.graphics"] == 1400


def test_resume_and_live(tmp_path, monkeypatch):
    from types import SimpleNamespace

    gpu = F.detect_gpu_spec("H100")
    s = CAT[6]
    cs = K.configs(s)
    history = []

    def measure(s, c, *_):
        history.append(c)
        t = 10 / (cs.index(c) + 1)
        return dict(
            H.blank(s, c, gpu),
            allclose=True,
            valid=True,
            reason="",
            exec_us_median=t,
            exec_us_iqr=0.1,
        )

    timer = SimpleNamespace(gpu=gpu, measure=measure)
    opts = SimpleNamespace(
        out=tmp_path, quick=True, lance=False, benchmark_torch_compile=False
    )
    monkeypatch.setattr(K, "inputs", lambda s: ())
    monkeypatch.setattr(K, "reference", lambda s: None)
    H.harvest(opts, timer, [s])
    with (tmp_path / "rows.jsonl").open("a") as fp:
        fp.write("{")
    H.harvest(opts, timer, [s])
    assert len(history) == 3 and len(M.load_rows([tmp_path / "harvest.json"])) == 3
    monkeypatch.setattr(H, "sync_time", H.time.perf_counter)
    monkeypatch.setattr(
        M,
        "predict",
        lambda *a, **kw: {
            "mu": np.zeros(36),
            "score": np.arange(36),
            "uncertainty": np.ones(36),
        },
    )
    result = L.tune(
        timer, s, (), None, "JEPA.selective.2shot", (None, {"threshold": 0.5})
    )
    assert (
        result["k"] == 8
        and result["config"] == cs[-1]
        and result["calibration"]["residual"] == pytest.approx(math.log(36) / 2)
    )
