#!/usr/bin/env python3
"""Exclusive-GPU guard for tiny-rsi measurement hygiene.

CLI:
    python scripts/gpu_guard.py --check            # JSON snapshot, exit 0 iff GPU is clean
    python scripts/gpu_guard.py --check --lock     # also try to acquire the exclusive lock
    python scripts/gpu_guard.py --run -- CMD ...   # hold lock + pre/post checks around CMD

Python:
    from scripts.gpu_guard import GpuGuard
    with GpuGuard(timeout_s=600) as g:      # flock + preflight (fail closed)
        warmup()
        g.mark()                             # clock sample at start of timed region
        ... timed runs ...
        g.mark()                             # clock sample at end of timed region
    g.report                                 # dict: pre/post snapshots, drift %, ok flags
Exiting the context raises GpuGuardError if clock drift > max_drift_pct or temp > max_temp_c.

Stdlib only (usable from both the src venv and the zero-dep tinygrad-target venv).

Ephemeral cloud VMs (Colab, Phase 3 / Worker 5B) -- explicit opt-in env vars, OFF by default (local runs stay strict):
    GPU_GUARD_ALLOW_NO_PERSIST=1   don't fail on persistence_mode != Enabled (Colab containers can't run nvidia-persistenced);
                                   recorded as snapshot["relaxed"]["persistence"]. Clock-drift/temp/foreign-PID checks unchanged.
    GPU_GUARD_ALLOW_NAMES=a,b      extra allowed compute-process basenames (only for containers whose nvidia-smi reports
                                   host-namespace PIDs, so our own CUDA context would look "foreign"); recorded likewise.
"""
from __future__ import annotations

import argparse
import errno
import fcntl
import json
import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path

JEPA_LAB = Path(__file__).resolve().parents[1]
# GPU_GUARD_LOCK_PATH overrides the lock file (tests/conftest.py points it outside the repo so CPU pytest never touches data/.gpu.lock);
# real GPU jobs leave it unset and share the one repo-wide lock.
DEFAULT_LOCK = Path(os.environ.get("GPU_GUARD_LOCK_PATH") or (JEPA_LAB / "data" / ".gpu.lock"))
NVIDIA_PARAMS = Path("/proc/driver/nvidia/params")
GPU_FIELDS = ["index", "name", "uuid", "pstate", "clocks.current.graphics", "clocks.current.memory",
              "clocks.max.graphics", "clocks.max.memory", "temperature.gpu", "persistence_mode",
              "power.draw", "utilization.gpu", "memory.used"]


class GpuGuardError(RuntimeError):
    pass


def _num(s: str):
    s = s.strip()
    try:
        return float(s) if "." in s else int(s)
    except ValueError:
        return None if s in ("[N/A]", "N/A", "[Not Supported]", "") else s


def _smi(args: list[str]) -> str:
    exe = shutil.which("nvidia-smi") or "/run/current-system/sw/bin/nvidia-smi"
    r = subprocess.run([exe, *args, "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=30)
    if r.returncode != 0:
        raise GpuGuardError(f"nvidia-smi failed ({r.returncode}): {r.stderr.strip() or r.stdout.strip()}")
    return r.stdout


def query_gpus() -> list[dict]:
    out = _smi(["--query-gpu=" + ",".join(GPU_FIELDS)])
    gpus = []
    for line in out.strip().splitlines():
        vals = [v.strip() for v in line.split(",")]
        gpus.append({k: (_num(v) if k not in ("name", "uuid", "pstate", "persistence_mode") else v)
                     for k, v in zip(GPU_FIELDS, vals)})
    return gpus


def query_compute_apps() -> list[dict]:
    out = _smi(["--query-compute-apps=pid,process_name,used_memory,gpu_uuid"])
    apps = []
    for line in out.strip().splitlines():
        if not line.strip():
            continue
        pid, name, mem, uuid = [v.strip() for v in line.split(",", 3)]
        apps.append({"pid": int(pid), "process_name": name, "used_memory_mib": _num(mem), "gpu_uuid": uuid})
    return apps


def rm_profiling_admin_only() -> int | None:
    try:
        for line in NVIDIA_PARAMS.read_text().splitlines():
            if line.startswith("RmProfilingAdminOnly:"):
                return int(line.split(":", 1)[1])
    except OSError:
        pass
    return None


def _own_pids() -> set[int]:
    """This process and its ancestors (a harvester child holding a CUDA context is 'ours')."""
    pids, pid = {os.getpid()}, os.getpid()
    while pid > 1:
        try:
            pid = int(Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[1])
        except (OSError, ValueError, IndexError):
            break
        pids.add(pid)
    return pids


def snapshot(gpu_index: int = 0, allowed_pids: set[int] | None = None,
             allowed_names: tuple[str, ...] = ()) -> dict:
    allowed = _own_pids() | set(allowed_pids or ())
    gpus = query_gpus()
    gpu = next((g for g in gpus if g["index"] == gpu_index), None)
    if gpu is None:
        raise GpuGuardError(f"GPU index {gpu_index} not found")
    apps = [a for a in query_compute_apps() if a["gpu_uuid"] == gpu["uuid"]]
    foreign = [a for a in apps if a["pid"] not in allowed
               and not any(os.path.basename(a["process_name"]) == n for n in allowed_names)]
    return {"time": time.time(), "gpu": gpu, "compute_apps": apps, "foreign_compute_apps": foreign,
            "rm_profiling_admin_only": rm_profiling_admin_only()}


def drift_pct(a: float | None, b: float | None) -> float | None:
    if not a or not b:
        return None
    return abs(b - a) / max(a, b) * 100.0


def _env_allowed_names() -> tuple[str, ...]:
    return tuple(n.strip() for n in os.environ.get("GPU_GUARD_ALLOW_NAMES", "").split(",") if n.strip())


@dataclass
class GpuGuard:
    lock_path: Path = DEFAULT_LOCK
    timeout_s: float = 0.0               # 0 => non-blocking
    gpu_index: int = 0
    max_drift_pct: float = 3.0
    max_temp_c: float = 80.0
    require_persistence: bool = field(default_factory=lambda: os.environ.get("GPU_GUARD_ALLOW_NO_PERSIST") != "1")
    allowed_pids: set[int] = field(default_factory=set)
    allowed_names: tuple[str, ...] = field(default_factory=lambda: _env_allowed_names())
    report: dict = field(default_factory=dict)
    _fd: int | None = None
    _marks: list[dict] = field(default_factory=list)

    # --- locking ---------------------------------------------------------------------
    def acquire(self) -> None:
        if os.environ.get("GPU_GUARD_HELD") == "1":   # parent `gpu_guard.py --run` already holds the lock
            return
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(self.lock_path, os.O_RDWR | os.O_CREAT, 0o644)
        deadline = time.monotonic() + self.timeout_s
        while True:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except OSError as e:
                if e.errno not in (errno.EAGAIN, errno.EACCES):
                    os.close(fd); raise
                if time.monotonic() >= deadline:
                    holder = Path(self.lock_path).read_text().strip() if self.lock_path.exists() else ""
                    os.close(fd)
                    raise GpuGuardError(f"GPU lock {self.lock_path} busy (holder: {holder or 'unknown'})")
                time.sleep(0.25)
        os.ftruncate(fd, 0)
        os.write(fd, json.dumps({"pid": os.getpid(), "argv": sys.argv, "since": time.time()}).encode())
        self._fd = fd

    def release(self) -> None:
        if self._fd is not None:
            try:
                os.ftruncate(self._fd, 0)
                fcntl.flock(self._fd, fcntl.LOCK_UN)
            finally:
                os.close(self._fd)
                self._fd = None

    # --- checks ----------------------------------------------------------------------
    def _snap(self) -> dict:
        return snapshot(self.gpu_index, self.allowed_pids, self.allowed_names)

    def preflight(self) -> dict:
        s = self._snap()
        problems = []
        if s["foreign_compute_apps"]:
            problems.append(f"foreign compute processes on GPU: {s['foreign_compute_apps']}")
        if self.require_persistence and s["gpu"]["persistence_mode"] != "Enabled":
            problems.append(f"persistence mode is {s['gpu']['persistence_mode']}")
        t = s["gpu"]["temperature.gpu"]
        if isinstance(t, (int, float)) and t > self.max_temp_c:
            problems.append(f"temperature {t}C > {self.max_temp_c}C")
        relaxed = {}
        if not self.require_persistence:
            relaxed["persistence"] = s["gpu"]["persistence_mode"]
        if self.allowed_names:
            relaxed["allowed_names"] = list(self.allowed_names)
        if relaxed:
            s["relaxed"] = relaxed
        s["problems"] = problems
        s["ok"] = not problems
        return s

    def mark(self) -> dict:
        """Sample clocks/temp (call right after warmup and right after the timed region)."""
        s = self._snap()
        self._marks.append(s)
        return s

    def postflight(self, pre: dict) -> dict:
        post = self.preflight()
        a, b = (self._marks[0], self._marks[-1]) if len(self._marks) >= 2 else (pre, post)
        d_gfx = drift_pct(a["gpu"]["clocks.current.graphics"], b["gpu"]["clocks.current.graphics"])
        d_mem = drift_pct(a["gpu"]["clocks.current.memory"], b["gpu"]["clocks.current.memory"])
        temps = [m["gpu"]["temperature.gpu"] for m in [pre, *self._marks, post]
                 if isinstance(m["gpu"]["temperature.gpu"], (int, float))]
        problems = list(post["problems"])
        if d_gfx is not None and d_gfx > self.max_drift_pct:
            problems.append(f"graphics clock drift {d_gfx:.2f}% > {self.max_drift_pct}%")
        if d_mem is not None and d_mem > self.max_drift_pct:
            problems.append(f"memory clock drift {d_mem:.2f}% > {self.max_drift_pct}%")
        if temps and max(temps) > self.max_temp_c:
            problems.append(f"max temperature {max(temps)}C > {self.max_temp_c}C")
        return {"post": post, "drift_source": "marks" if len(self._marks) >= 2 else "pre/post",
                "graphics_clock_drift_pct": d_gfx, "memory_clock_drift_pct": d_mem,
                "max_temp_c": max(temps) if temps else None, "problems": problems, "ok": not problems}

    # --- context manager -------------------------------------------------------------
    def __enter__(self) -> "GpuGuard":
        self.acquire()
        try:
            pre = self.preflight()
            self.report = {"pre": pre}
            if not pre["ok"]:
                raise GpuGuardError("preflight failed: " + "; ".join(pre["problems"]))
        except BaseException:
            self.release(); raise
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        try:
            post = self.postflight(self.report["pre"])
            self.report.update(post, marks=self._marks)
            if exc_type is None and not post["ok"]:
                raise GpuGuardError("postflight failed: " + "; ".join(post["problems"]))
        finally:
            self.release()
        return False


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="print JSON snapshot; exit 0 iff GPU clean")
    ap.add_argument("--lock", action="store_true", help="with --check: also test-acquire the lock")
    ap.add_argument("--run", action="store_true", help="run CMD (after --) under the guard")
    ap.add_argument("--lock-path", type=Path, default=DEFAULT_LOCK)
    ap.add_argument("--timeout", type=float, default=0.0, help="lock wait seconds (0 = non-blocking)")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--max-drift-pct", type=float, default=3.0)
    ap.add_argument("--max-temp", type=float, default=80.0)
    ap.add_argument("--allow-pid", type=int, action="append", default=[])
    ap.add_argument("--allow-name", action="append", default=[])
    ap.add_argument("cmd", nargs=argparse.REMAINDER)
    a = ap.parse_args(argv)
    g = GpuGuard(lock_path=a.lock_path, timeout_s=a.timeout, gpu_index=a.gpu, max_drift_pct=a.max_drift_pct,
                 max_temp_c=a.max_temp, allowed_pids=set(a.allow_pid), allowed_names=tuple(a.allow_name) + _env_allowed_names())
    if a.run:
        cmd = a.cmd[1:] if a.cmd[:1] == ["--"] else a.cmd
        if not cmd:
            ap.error("--run requires a command after --")
        try:
            with g:
                rc = subprocess.call(cmd, env={**os.environ, "GPU_GUARD_HELD": "1"})
        except GpuGuardError as e:
            print(json.dumps({"ok": False, "error": str(e), "report": g.report}, default=str), file=sys.stderr)
            return 3
        print(json.dumps({"ok": True, "returncode": rc, "drift_source": g.report.get("drift_source"),
                          "graphics_clock_drift_pct": g.report.get("graphics_clock_drift_pct"),
                          "max_temp_c": g.report.get("max_temp_c")}), file=sys.stderr)
        return rc
    # default: --check
    try:
        out = g.preflight()
    except GpuGuardError as e:
        print(json.dumps({"ok": False, "error": str(e)}, indent=2)); return 2
    out["thresholds"] = {"max_drift_pct": g.max_drift_pct, "max_temp_c": g.max_temp_c}
    if a.lock:
        try:
            g.acquire(); g.release(); out["lock"] = {"path": str(g.lock_path), "acquirable": True}
        except GpuGuardError as e:
            out["lock"] = {"path": str(g.lock_path), "acquirable": False, "error": str(e)}
            out["ok"] = False
    print(json.dumps(out, indent=2, default=str))
    return 0 if out["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
