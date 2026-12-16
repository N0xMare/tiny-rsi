"""V2.2-4d pre-public scrub: env-var defaults for HF bucket / Mac SSH target / repo root, CLI overrides, and a repo-wide guard
against concrete developer paths or bucket owners in tracked files. CPU-only, offline (plan-only modes, DRY_RUN shell)."""
import json, os, re, shutil, subprocess, sys
from pathlib import Path

import pytest

JL = Path(__file__).resolve().parents[1]; REPO = JL.parent; S = JL / "scripts"
DEFAULT_BUCKET = "hf://buckets/your-org/tiny-rsi-traces"
DEFAULT_SSH = "user@apple-silicon-host"
SCRUB_VARS = ("TINY_RSI_HF_BUCKET", "TINY_RSI_MAC_SSH", "TINY_RSI_METAL_HOST", "TINY_RSI_METAL_BASE", "TINY_RSI_ROOT", "BUCKET", "HF_TOKEN")


def _env(**kw):
  e = {k: v for k, v in os.environ.items() if k not in SCRUB_VARS}; e.update(CUDA_VISIBLE_DEVICES="", **kw); return e


def _plan(script, *args, **env):
  r = subprocess.run([sys.executable, str(S / script), "--plan-only", *args], capture_output=True, text=True, env=_env(**env), timeout=120)
  assert r.returncode == 0, r.stderr
  return json.loads(r.stdout)


# ---------------------------------------------------------------- HF bucket: clean default, env override, CLI override
@pytest.mark.parametrize("script,args,key,suffix", [
  ("colab_v2_selective_worker.py", ("--gpu-tag", "l4"), "upload_to", "/v2/selective_l4/"),
  ("colab_v2_tier2_e2e_worker.py", ("--gpu-tag", "a100"), "upload_to", "/v2/tier2_e2e/a100/"),
  ("colab_v21_tier2_worker.py", ("--gpu-tag", "t4"), "upload_to", "/v21/tier2_e2e/t4/"),
  ("colab_v2_multistep_worker.py", ("--run-tag", "t1"), "bucket_dest", "/v2/multistep/t1"),
  ("colab_v21_causal_worker.py", (), "destination", "/v21/causal/v21h1"),
])
def test_bucket_default_env_and_cli(script, args, key, suffix):
  assert _plan(script, *args)[key] == DEFAULT_BUCKET + suffix
  env_b = "hf://buckets/env-org/tiny-rsi-traces"
  assert _plan(script, *args, TINY_RSI_HF_BUCKET=env_b)[key] == env_b + suffix
  cli_b = "hf://buckets/cli-org/tiny-rsi-traces"
  assert _plan(script, *args, "--bucket", cli_b, TINY_RSI_HF_BUCKET=env_b)[key] == cli_b + suffix   # CLI beats env


def test_multistep_ssl_backbone_follows_bucket_env():
  src = (S / "colab_v2_multistep_worker.py").read_text()
  assert 'os.environ.get("TINY_RSI_HF_BUCKET", "hf://buckets/your-org/tiny-rsi-traces") + "/track_c/l4_v1/ssl/ssl_backbone.pt"' in src


@pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")
def test_sync_bucket_sh_env_default():
  def ls(**env):
    r = subprocess.run(["bash", str(S / "sync_bucket.sh"), "ls"], capture_output=True, text=True, env=_env(DRY_RUN="1", HF_BIN="hf", **env), timeout=60)
    assert r.returncode == 0, r.stderr
    return r.stderr
  assert " your-org/tiny-rsi-traces " in ls()                                   # `ls` strips the hf://buckets/ prefix
  assert " env-org/x " in ls(TINY_RSI_HF_BUCKET="hf://buckets/env-org/x")
  assert " legacy/x " in ls(TINY_RSI_HF_BUCKET="hf://buckets/env-org/x", BUCKET="hf://buckets/legacy/x")   # legacy BUCKET wins


@pytest.mark.parametrize("sh", ["colab_burst.sh", "push_track_c_bundle.sh", "sync_bucket.sh"])
def test_shell_scripts_use_env_defaults(sh):
  src = (S / sh).read_text()
  assert "${TINY_RSI_HF_BUCKET:-hf://buckets/your-org/tiny-rsi-traces}" in src
  if sh == "push_track_c_bundle.sh": assert 'REPO="${TINY_RSI_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"' in src


# ---------------------------------------------------------------- Mac SSH target: clean default, env override, --host override
def test_metal_v2_runner_ssh_target():
  assert _plan("metal_v2_runner.py")["host"] == DEFAULT_SSH
  assert _plan("metal_v2_runner.py", TINY_RSI_MAC_SSH="alice@mac-mini")["host"] == "alice@mac-mini"
  assert _plan("metal_v2_runner.py", TINY_RSI_METAL_HOST="bob@legacy")["host"] == "bob@legacy"                  # legacy var still honoured
  assert _plan("metal_v2_runner.py", "--host", "carol@cli", TINY_RSI_MAC_SSH="alice@mac-mini")["host"] == "carol@cli"
  assert _plan("metal_v2_runner.py")["remote_base"] == "$HOME/tiny-rsi-metal"                                     # no concrete home dir


def test_metal_transfer_runner_ssh_target():
  assert _plan("metal_transfer_runner.py")["host"] == DEFAULT_SSH
  assert _plan("metal_transfer_runner.py", TINY_RSI_MAC_SSH="alice@mac-mini")["host"] == "alice@mac-mini"
  assert _plan("metal_transfer_runner.py", "--host", "carol@cli", TINY_RSI_MAC_SSH="alice@mac-mini")["host"] == "carol@cli"


# ---------------------------------------------------------------- repo root resolution
def test_repo_root_resolution():
  for rel in ("scripts/run_track_c_local_shard.py", "eval/verify_wave1.py"):
    src = (JL / rel).read_text()
    assert 'os.environ.get("TINY_RSI_ROOT", str(Path(__file__).resolve().parents[2]))' in src, rel
  assert Path(__file__).resolve().parents[2] == REPO


# ---------------------------------------------------------------- repo-wide guard (generic patterns only, no concrete names)
_PATH_PATS = [re.compile(r"/(?:home|Users)/[A-Za-z0-9_.-]+/"), re.compile(r"\b[a-z][a-z0-9._-]*@[A-Za-z0-9-]+-(?:mac[b]ook|mbp|imac)[A-Za-z0-9-]*\b", re.I)]
_BUCKET_PAT = re.compile(r"hf://buckets/([A-Za-z0-9_.-]+)/")
_ALLOWED_OWNERS = {"your-org", "test-org", "env-org", "cli-org", "legacy"}


@pytest.mark.skipif(shutil.which("git") is None or not (REPO / ".git").exists(), reason="needs a git checkout")
def test_no_concrete_local_paths_or_bucket_owners_in_tracked_files():
  files = subprocess.run(["git", "ls-files"], cwd=REPO, capture_output=True, text=True, check=True).stdout.split()
  bad = []
  for f in files:
    if f == "src/data/splits.json": continue
    p = REPO / f
    if not p.is_file() or p.stat().st_size > 5_000_000: continue
    try: txt = p.read_text()
    except UnicodeDecodeError: continue
    for i, line in enumerate(txt.splitlines(), 1):
      bad += [f"{f}:{i}: {m.group(0)}" for pat in _PATH_PATS for m in pat.finditer(line)]
      bad += [f"{f}:{i}: {m.group(0)}" for m in _BUCKET_PAT.finditer(line) if m.group(1) not in _ALLOWED_OWNERS]
  assert not bad, "\n".join(bad[:50])
