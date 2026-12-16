"""python -m envs.triton_jepa.harvester --dry-run (or --out runs/device)."""

import argparse
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.gpu_guard import GpuGuard, GpuGuardError

from envs.triton_jepa import kernels as K
from envs.triton_jepa.featurize import (
    detect_gpu_spec,
    encode_config_action,
    extract_kernel_tokens,
)


class AMDGuard(GpuGuard):
    """Use the same flock and preflight policy; AMD has no persistence mode."""

    def _snap(self):
        def query(*cmd):
            return json.loads(
                subprocess.check_output([*cmd, "--json"], text=True, timeout=30)
            )

        def num(v):
            if isinstance(v, bool) or v is None:
                return None
            m = re.search(r"-?\d+(?:\.\d+)?", str(v))
            return float(m[0]) if m else None

        def fields(obj):
            if isinstance(obj, dict):
                for k, v in obj.items():
                    if not isinstance(v, (dict, list)):
                        yield k.lower(), v
                    else:
                        yield from fields(v)
            elif isinstance(obj, list):
                for v in obj:
                    yield from fields(v)

        gfx = mem = temp = None
        pids = []
        if not getattr(self, "_skip_amd_smi", False):
            try:
                if not shutil.which("amd-smi"):
                    raise FileNotFoundError
                data = query("amd-smi", "metric", "-g", str(self.gpu_index), "-c", "-t")
                proc = query("amd-smi", "process", "-g", str(self.gpu_index))

                def find_prefix(obj, prefixes):
                    if isinstance(obj, dict):
                        for k, v in obj.items():
                            kl = k.lower()
                            if any(kl == p or kl.startswith(p + "_") for p in prefixes):
                                yield v
                            yield from find_prefix(v, prefixes)
                    elif isinstance(obj, list):
                        for v in obj:
                            yield from find_prefix(v, prefixes)

                def clock(prefixes):
                    for vals in find_prefix(data, prefixes):
                        if isinstance(vals, (dict, list)):
                            for a, v in fields(vals):
                                if "cur" in a or a == "value" or "clk" in a:
                                    n = num(v)
                                    if n is not None and n > 0:
                                        return n
                        else:
                            n = num(vals)
                            if n is not None and n > 0:
                                return n
                    return None

                gfx, mem = clock(("gfx", "sclk")), clock(("mem", "mclk"))
                temps = [
                    n
                    for k, v in fields(data)
                    if any(t in k for t in ("edge", "hotspot", "junction", "mem_temp", "temperature"))
                    for n in (num(v),)
                    if n is not None and 0 < n < 150
                ]
                temp = max(temps) if temps else None
                pids = [int(n) for k, v in fields(proc) if k == "pid" for n in (num(v),) if n is not None]
            except (
                OSError,
                ValueError,
                StopIteration,
                TypeError,
                subprocess.SubprocessError,
            ):
                pass
            if not (gfx and mem and temp):
                self._skip_amd_smi = True
        if not (gfx and mem and temp):
            raw = query("rocm-smi", "-d", str(self.gpu_index), "--showclocks", "--showtemp")
            card = raw.get(f"card{self.gpu_index}") if isinstance(raw, dict) else raw
            if not isinstance(card, dict):
                card = next(iter(raw.values())) if isinstance(raw, dict) and raw else {}

            def read(key):
                return [
                    n
                    for k, v in card.items()
                    if key in k.lower() and "level" not in k.lower()
                    for n in (num(v),)
                    if n is not None and n > 0
                ]

            gvals, mvals = read("sclk"), read("mclk")
            tvals = [t for t in read("temp") if 0 < t < 150]
            if not (gvals and mvals and tvals):
                raise GpuGuardError("invalid AMD telemetry")
            gfx, mem, temp = gvals[0], mvals[0], max(tvals)
            proc = query("rocm-smi", "--showpids")
            pids = [
                int(v)
                for v in re.findall(
                    r"PID\s*[: ]\s*(\d+)", json.dumps(proc), re.IGNORECASE
                )
            ]
        if not (gfx > 0 and mem > 0 and temp > 0):
            raise GpuGuardError("invalid AMD telemetry")
        return {
            "gpu": {
                "clocks.current.graphics": gfx,
                "clocks.current.memory": mem,
                "temperature.gpu": temp,
                "persistence_mode": "N/A",
            },
            "foreign_compute_apps": [p for p in pids if p != os.getpid()],
        }


@contextmanager
def guarded(device):
    torch.cuda.set_device(device)
    physical = (
        os.getenv("ROCR_VISIBLE_DEVICES")
        or os.getenv("HIP_VISIBLE_DEVICES")
        or os.getenv("CUDA_VISIBLE_DEVICES")
    )
    index = int(physical.split(",")[device]) if physical else device
    guard = (
        AMDGuard(gpu_index=index, require_persistence=False)
        if torch.version.hip
        else GpuGuard(gpu_index=index)
    )
    guard.acquire()
    try:
        check = guard.preflight()
        if not check["ok"]:
            raise GpuGuardError(str(check["problems"]))
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
        yield guard
    finally:
        guard.release()


def check_drift(a, b):
    def drift(key):
        x, y = (z["clocks.current." + key] for z in (a, b))
        if not all(
            isinstance(v, (float, int)) and math.isfinite(v) and v > 0 for v in (x, y)
        ):
            raise GpuGuardError("missing clocks")
        return abs(y / x - 1) * 100

    g, m = drift("graphics"), drift("memory")
    t = max(a["temperature.gpu"], b["temperature.gpu"])
    return {
        "clock_drift_gfx_pct": g,
        "clock_drift_mem_pct": m,
        "max_temp_c": t,
        "drift_rejected": max(g, m) > 3 + 1e-9 or t > 80,
    }


def blank(s, c, gpu):
    return {
        "spec": s,
        "config": c,
        "gpu_spec": list(map(float, gpu)),
        "valid": False,
        "reason": "not measured",
        "allclose": False,
        "atol": K.tolerances(s)[0],
        "rtol": K.tolerances(s)[1],
        "max_abs_err": None,
        "compile_ms": None,
        "exec_us_median": None,
        "exec_us_iqr": None,
        "default_us": None,
        "log_speedup": None,
        "clock_drift_gfx_pct": None,
        "clock_drift_mem_pct": None,
        "max_temp_c": None,
        "drift_rejected": False,
    }


def sync_time():
    torch.cuda.synchronize()
    return time.perf_counter()


def configure_triton_env():
    """On NixOS flakes, Triton needs libcuda path (no /sbin/ldconfig) and a libc-capable C compiler for launcher .so."""
    if "TRITON_LIBCUDA_PATH" not in os.environ and Path("/run/opengl-driver/lib/libcuda.so.1").exists():
        os.environ["TRITON_LIBCUDA_PATH"] = "/run/opengl-driver/lib"
    if not torch.version.hip and os.environ.get("IN_NIX_SHELL"):
        import glob
        cands = sorted(glob.glob("/nix/store/*-gcc-wrapper-*/bin/gcc"), reverse=True)
        if not cands:
            cands = sorted(glob.glob("/nix/store/*-clang-wrapper-*/bin/clang"), reverse=True)
        if cands:
            from triton.runtime import build
            orig = getattr(build, "_orig_find_compiler", None) or build._find_compiler
            build._orig_find_compiler = orig
            cc = cands[0]
            build._find_compiler = lambda language, _cc=cc, _orig=orig: _cc if language == "c" else _orig(language)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")


class Timer:
    def __init__(self, guard, gpu, repeats):
        if repeats < 3:
            raise ValueError("at least three timing samples required")
        configure_triton_env()
        self.guard = guard
        self.gpu = gpu
        self.repeats = repeats
        self.flush = torch.zeros(
            max(96, math.ceil(3 * gpu[1])) * 2**20, device="cuda", dtype=torch.uint8
        )

    def sample(self):
        s = self.guard.mark()
        self.guard._marks.clear()
        gpu = s["gpu"]
        temp = gpu.get("temperature.gpu")
        if (
            s["foreign_compute_apps"]
            or not isinstance(temp, (float, int))
            or not 0 < temp <= 80
            or (
                self.guard.require_persistence
                and gpu.get("persistence_mode") != "Enabled"
            )
        ):
            raise GpuGuardError("unsafe timing environment")
        return s["gpu"]

    def measure(self, s, c, args, ref):
        row = blank(s, c, self.gpu)
        if isinstance(c, str):
            # Isolate Dynamo's per-code recompile limit across distinct OOD shapes.
            torch.compiler.reset()
        start = sync_time()
        try:
            if isinstance(c, str):
                compiled = torch.compile(
                    lambda *a: K.reference(s, *a), mode=c, fullgraph=True
                )
                fn = lambda: compiled(*args)
            else:
                fn = K.launcher(s, c, args)
            out = fn()
            row["compile_ms"] = (sync_time() - start) * 1000
            if out.shape != ref.shape or out.dtype != ref.dtype:
                raise ValueError("output shape/dtype mismatch")
            err = (out.float() - ref.float()).abs().max().item()
            row.update(
                max_abs_err=err if math.isfinite(err) else None,
                allclose=torch.allclose(out, ref, atol=row["atol"], rtol=row["rtol"]),
            )
            if not row["allclose"]:
                raise ValueError("numerical mismatch")
            timing_start = sync_time()
            begin, end = (
                torch.cuda.Event(enable_timing=True),
                torch.cuda.Event(enable_timing=True),
            )
            for attempt in range(2):
                if attempt:
                    row["first_drift_pct"] = max(
                        row["clock_drift_gfx_pct"], row["clock_drift_mem_pct"]
                    )
                    # Touch the full buffer to raise the memory clock before retrying.
                    for _ in range(8):
                        self.flush.add_(1)
                for _ in range(32 if attempt else 3):
                    fn()
                torch.cuda.synchronize()
                before = self.sample()
                times = []
                for _ in range(self.repeats):
                    self.flush.add_(1)
                    torch.cuda.synchronize()
                    begin.record()
                    fn()
                    end.record()
                    torch.cuda.synchronize()
                    times.append(begin.elapsed_time(end) * 1000)
                row.update(check_drift(before, self.sample()), retry=attempt)
                if not row["drift_rejected"]:
                    break
            row["timing_ms"] = (sync_time() - timing_start) * 1000
            if row["drift_rejected"]:
                raise ValueError("clock drift")
            q1, med, q3 = np.percentile(times, [25, 50, 75]).tolist()
            if not med > 0:
                raise ValueError("invalid event duration")
            row.update(valid=True, reason="", exec_us_median=med, exec_us_iqr=q3 - q1)
        except GpuGuardError:
            raise
        except Exception as exc:  # noqa: BLE001 -- backend-specific compiler/resource exceptions
            if row["compile_ms"] is None:
                row["compile_ms"] = (time.perf_counter() - start) * 1000
            row["reason"] = f"{type(exc).__name__}: {exc}"[:600]
            torch.cuda.empty_cache()
        return row


def validate(row):
    s = row["spec"]
    gpu = row["gpu_spec"]
    c = row["config"]
    if set(blank(s, c, gpu)) - row.keys() or len(gpu) != 8:
        raise ValueError("schema mismatch")
    if not isinstance(c, str):
        v, _ = encode_config_action(c, s, gpu)
        if not np.isfinite(v).all() or not np.isfinite(extract_kernel_tokens(s)).all():
            raise ValueError("nonfinite")
    if row["valid"] and (
        not row["allclose"]
        or row["drift_rejected"]
        or not row["exec_us_median"] > 0
        or row["log_speedup"] is None
    ):
        raise ValueError("unverified timing")
    json.dumps(row, allow_nan=False)


def select(quick=False, max_kernels=None, ood=False):
    if max_kernels is not None and max_kernels < 1:
        raise ValueError("max-kernels must be positive")
    cat = K.make_catalog()
    if ood:
        cat = [s for s in cat if s["split"] == "test_ood"]
    return cat[
        : max_kernels
        if max_kernels is not None
        else (3 if ood else 8)
        if quick
        else None
    ]


def dry_run(cat, gpu):
    count = 0
    for s in cat:
        cs = K.configs(s)
        assert len(set(map(K.digest, cs))) == len(cs)
        for c in cs:
            validate(blank(s, c, gpu))
            count += 1
    return {
        "kernels": len(cat),
        "transitions": count,
        "splits_sha256": K.make_splits(K.make_catalog(), None)["splits_sha256"],
    }


def harvest(opts, timer, cat):
    out = opts.out
    out.mkdir(parents=True, exist_ok=True)
    splits = K.make_splits(K.make_catalog(), out / "triton_splits.json")
    log = out / "rows.jsonl"
    rows = {}

    def key(s, c):
        return (s["kernel_hash"], K.digest(c))

    if log.exists():
        # A killed process can leave only the final JSONL record incomplete.
        with log.open("rb+") as fp:
            while line := fp.readline():
                if not line.endswith(b"\n"):
                    fp.truncate(fp.tell() - len(line))
                    break
        for line in log.read_text().splitlines():
            r = json.loads(line)
            validate(r)
            if (
                r["gpu_spec"] != timer.gpu.tolist()
                or r["splits_sha256"] != splits["splits_sha256"]
            ):
                raise ValueError("resume mismatch")
            rows[key(r["spec"], r["config"])] = r
    with log.open("a") as fp:
        for s in cat:
            cs = K.configs(s)[: 3 if opts.quick else None]
            if opts.benchmark_torch_compile and s["split"] == "test_ood":
                cs += ["default", "max-autotune"]
            if all(key(s, c) in rows for c in cs):
                continue
            args = K.inputs(s)
            ref = K.reference(s, *args)
            for c in cs:
                if key(s, c) in rows:
                    continue
                r = timer.measure(s, c, args, ref)
                rows[key(s, c)] = r
                default = rows[key(s, cs[0])]["exec_us_median"]
                r.update(default_us=default, splits_sha256=splits["splits_sha256"])
                if r["valid"]:
                    if default:
                        r["log_speedup"] = math.log(default / r["exec_us_median"])
                    else:
                        r.update(valid=False, reason="no valid default")
                validate(r)
                print(json.dumps(r), file=fp, flush=True)
    data = list(rows.values())
    (out / "harvest.json").write_text(
        json.dumps({"splits_sha256": splits["splits_sha256"], "rows": data})
    )
    if opts.lance:
        import lance
        import pyarrow as pa

        lance.write_dataset(
            pa.Table.from_pylist(
                [
                    dict(r, config=json.dumps(r["config"]), spec=json.dumps(r["spec"]))
                    for r in data
                ]
            ),
            str(out / "harvest.lance"),
            mode="overwrite",
        )


def parser():
    p = argparse.ArgumentParser()
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--quick", action="store_true")
    p.add_argument("--max-kernels", type=int)
    p.add_argument("--repeats", type=int, default=9)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--gpu-name", default="RTX 5060 Ti")
    return p


def main(argv=None):
    p = parser()
    p.add_argument("--out", type=Path, default=Path("runs/triton"))
    p.add_argument("--lance", action="store_true")
    p.add_argument("--benchmark-torch-compile", action="store_true")
    opts = p.parse_args(argv)
    cat = select(opts.quick, opts.max_kernels)
    if opts.dry_run:
        return print(json.dumps(dry_run(cat, detect_gpu_spec(opts.gpu_name))))
    with guarded(opts.device) as guard:
        harvest(opts, Timer(guard, detect_gpu_spec(), opts.repeats), cat)


if __name__ == "__main__":
    main()
