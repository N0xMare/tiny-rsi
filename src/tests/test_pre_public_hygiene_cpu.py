"""Pre-public OSS hygiene & measurement-guard regression tests (CPU-only, zero GPU, bare-clone safe)."""
from __future__ import annotations

import io
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

os.environ["CUDA_VISIBLE_DEVICES"] = ""

SRC = Path(__file__).resolve().parents[1]
REPO = SRC.parent
TG = REPO / "tinygrad-target"
PATCH_DIR = REPO / "patches"
EXPECTED_PATCHES = (
    "0001-coalesced-group-reduce.patch",
    "0002-multi-reduce-tensor-cores.patch",
    "0003-padded-tensor-core-fallback.patch",
    "combined-capability-guarded.patch",
)

if str(SRC / "envs" / "tinygrad_rsi") not in sys.path:
  sys.path.insert(0, str(SRC / "envs" / "tinygrad_rsi"))
import jepa_search as JS  # noqa: E402


# ---------------------------------------------------------------- OSS hygiene
def test_mit_license_present_and_agents_removed():
  lic = (REPO / "LICENSE").read_text(encoding="utf-8")
  assert "MIT License" in lic and "Permission is hereby granted, free of charge" in lic
  assert not (REPO / ".agents").exists(), ".agents/ must not exist in public repo"
  gi = (REPO / ".gitignore").read_text(encoding="utf-8")
  assert ".agents" not in gi


# ---------------------------------------------------------------- standalone patches/
@pytest.mark.parametrize("name", EXPECTED_PATCHES)
def test_standalone_patches_valid_and_zero_ml_deps(name):
  p = PATCH_DIR / name
  assert p.is_file(), f"missing standalone patch {p}"
  txt = p.read_text(encoding="utf-8")
  assert txt.startswith("From ") and "Subject: [PATCH]" in txt
  assert "+++ b/tinygrad/codegen/opt/heuristic.py" in txt
  touched = re.findall(r"^\+\+\+ b/(.+)$", txt, re.M)
  assert touched == ["tinygrad/codegen/opt/heuristic.py"], touched
  added = "\n".join(line[1:] for line in txt.splitlines() if line.startswith("+") and not line.startswith("+++"))
  assert not re.search(r"\b(torch|numpy|jax|tensorflow|lejepa)\b", added)
  assert "/home/" not in txt and "/Users/" not in txt


@pytest.mark.skipif(not (TG / ".git").exists(), reason="tinygrad-target checkout not present")
@pytest.mark.parametrize("name", EXPECTED_PATCHES)
def test_standalone_patches_apply_cleanly_to_pinned_tinygrad(name):
  r = subprocess.run(
      ["git", "-C", str(TG), "apply", "--check", str(PATCH_DIR / name)],
      capture_output=True, text=True,
  )
  assert r.returncode == 0, f"{name} failed git apply --check: {r.stderr}"


def test_patches_readme_links_all_patches():
  txt = (PATCH_DIR / "README.md").read_text(encoding="utf-8")
  for name in EXPECTED_PATCHES:
    assert name in txt, name
  assert "d9597fdd7bdf485cd24957164503076a3d83be30" in txt


# ---------------------------------------------------------------- GpuGuard teardown propagation
def test_helper_close_propagates_postflight_guard_error():
  """_Helper.close() must propagate GpuGuard.__exit__ errors (e.g. clock drift / thermal failure) instead of swallowing them."""
  class _FailingGuard:
    def __init__(self):
      self.exited = 0
    def __exit__(self, exc_type, exc, tb):
      self.exited += 1
      raise RuntimeError("postflight clock drift > 3%")

  h = object.__new__(JS._Helper)
  g = _FailingGuard()
  h.guard = g
  with pytest.raises(RuntimeError, match="postflight clock drift"):
    h.close()
  assert g.exited == 1
  assert h.guard is None
  # Second close() is idempotent once guard has been exited
  h.close()
  assert g.exited == 1


def test_subprocess_backend_close_raises_on_nonzero_helper_exit():
  """SubprocessBackend.close() must surface non-zero helper exit codes (such as postflight GpuGuard failure)."""
  class _FakeProc:
    def __init__(self, rc: int):
      self.stdin = io.StringIO()
      self.returncode = None
      self._rc = rc
      self.killed = False
    def poll(self):
      return self.returncode
    def wait(self, timeout=None):
      self.returncode = self._rc
      return self._rc
    def kill(self):
      self.killed = True
      self.returncode = -9

  be_fail = object.__new__(JS.SubprocessBackend)
  be_fail.p = _FakeProc(rc=1)
  with pytest.raises(RuntimeError, match="helper exited with code 1"):
    be_fail.close()

  be_ok = object.__new__(JS.SubprocessBackend)
  be_ok.p = _FakeProc(rc=0)
  be_ok.close()
  be_ok.close()  # idempotent
