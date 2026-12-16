"""Shared pytest setup for the CPU-only src test-suite.

Hygiene (v2.2 audit blocker 3): a CPU test run must not add, remove or modify ANY file inside the repo. Code paths that construct a
`GpuGuard` (dry-run / plan-only benches) would otherwise create/truncate `src/data/.gpu.lock`, so the lock file is redirected to
a per-session temp directory outside the repo. The variable is exported via os.environ so subprocesses launched by tests inherit it.
"""
import importlib.util
import os
import tempfile

os.environ.setdefault("GPU_GUARD_LOCK_PATH", os.path.join(tempfile.mkdtemp(prefix="src_pytest_gpulock_"), ".gpu.lock"))
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

# test_canonicalize.py is a stdlib-unittest suite that imports tinygrad and runs inside tinygrad-target/.venv
if importlib.util.find_spec("tinygrad") is None:
  collect_ignore = ["test_canonicalize.py"]
