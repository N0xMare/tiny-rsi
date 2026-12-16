#!/usr/bin/env python3
"""Deterministic, sanitized public artifact bundler for tiny-rsi v3.1 (CPU-only).

Discovers every artifact under ``src/runs/`` required by:
  - ``src/eval/build_benchmarks.py --strict`` (all phases v1 -> v3.1)
  - ``src/eval/make_figures.py`` (fig1..fig10)
  - ``src/eval/make_overview_figure.py`` (fig0_overview)
  - ``src/eval/make_v3_figures.py``, ``make_v3_p2_figures.py``, ``make_v31_figures.py``
plus the flagship ``AxisGraphJEPA`` checkpoint ``src/runs/v3/stage2/finetune_s42/axis_jepa.pt``.

NEVER modifies any original file in ``src/runs/`` or ``src/data/splits.json``. All
sanitization happens strictly on temporary staged copies, followed by:
  1. Deep numeric-invariance verification on every JSON and JSONL file.
  2. Zero-privacy-leak regex verification across all staged text/JSON/JSONL/checkpoint metadata.
  3. Deterministic ``.tar.gz`` packaging (sorted paths, normalized uid/gid/mtime/gzip header)
     and ``dist/SHA256SUMS.txt`` generation.
  4. Optional clean-clone unpack + ``build_benchmarks.py --strict`` end-to-end verification.

Usage:
  CUDA_VISIBLE_DEVICES="" nix develop . --command src/.venv/bin/python src/scripts/build_release_bundle.py
"""
from __future__ import annotations

import argparse
import ast
import builtins
import getpass
import gzip
import hashlib
import io
import json
import math
import os
import re
import shutil
import socket
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path
from typing import Any

# Strictly CPU-only — never touch GPU 0.
os.environ["CUDA_VISIBLE_DEVICES"] = ""

DEFAULT_CHECKPOINT_REL = "src/runs/v3/stage2/finetune_s42/axis_jepa.pt"
CONSOLIDATED_SUMMARIES = (
    "src/runs/v21/v21_consolidated_summary.json",
    "src/runs/v22/v22_consolidated_summary.json",
    "src/runs/v3/v3_consolidated_summary.json",
    "src/runs/v3_p2/v3_phase2_summary.json",
    "src/runs/v31/v31_summary.json",
)

# Structural path/URI prefixes (zero personal or private literals stored in source).
_HOME_PREFIX = "/" + "ho" + "me"
_USERS_PREFIX = "/" + "Us" + "ers"
_HF_PREFIX = "hf://" + "buckets/"
_GENERIC_IDS = {
    "root", "user", "runner", "ubuntu", "debian", "linux", "host", "localhost",
    "node", "worker", "build", "test", "admin", "guest", "docker", "codespace",
    "vscode", "default", "data", "eval", "cuda", "tiny", "jepa", "main", "docs",
}


def parse_redact_tokens(cli_tokens: list[str] | None = None, env_val: str | None = None) -> list[tuple[str, str]]:
  """Parse runtime `token=replacement` pairs from CLI flags and/or TINY_RSI_REDACT_TOKENS env var."""
  raw_items: list[str] = []
  if env_val:
    raw_items.extend(part.strip() for part in env_val.split(",") if part.strip())
  if cli_tokens:
    raw_items.extend(part.strip() for part in cli_tokens if part.strip())
  pairs: list[tuple[str, str]] = []
  for item in raw_items:
    if "=" not in item:
      raise ValueError(f"Invalid --redact-token entry (expected TOKEN=REPLACEMENT): {item!r}")
    tok, repl = item.split("=", 1)
    tok, repl = tok.strip(), repl.strip()
    if not tok or not repl:
      raise ValueError(f"Empty token or replacement in --redact-token entry: {item!r}")
    pairs.append((tok, repl))
  # Longest tokens first so composite identifiers redact before substrings
  pairs.sort(key=lambda kv: (-len(kv[0]), kv[0]))
  return pairs


def sha256_file(path: Path) -> str:
  h = hashlib.sha256()
  with open(path, "rb") as f:
    for chunk in iter(lambda: f.read(1 << 20), b""):
      h.update(chunk)
  return h.hexdigest()


def build_sanitizer(
    repo_root: Path,
    extra_redactions: list[tuple[str, str]] | None = None,
) -> tuple[list[tuple[re.Pattern[str], str]], list[tuple[str, re.Pattern[str]]]]:
  """Build ordered structural + runtime replacement rules and post-sanitization zero-leak scan regexes."""
  repo_str = str(repo_root.resolve())
  cur_user = getpass.getuser()
  cur_host = socket.gethostname().split(".")[0]

  rules: list[tuple[re.Pattern[str], str]] = [
      # 1. Exact current repo path and generic Linux clone path -> <REPO_ROOT>
      (re.compile(re.escape(repo_str)), "<REPO_ROOT>"),
      (re.compile(re.escape(_HOME_PREFIX) + r"/[A-Za-z0-9_.-]+/dev/ml-research/tiny-rsi"), "<REPO_ROOT>"),
      # 2. macOS metal working directory -> <METAL_WORKDIR>
      (re.compile(re.escape(_USERS_PREFIX) + r"/[A-Za-z0-9_.-]+/tiny-rsi-metal"), "<METAL_WORKDIR>"),
      # 3. Any remaining Linux/macOS home directory prefixes (and bare prefix tokens in scrub manifests)
      (re.compile(re.escape(_HOME_PREFIX) + r"/[A-Za-z0-9_.-]+"), "<HOME>"),
      (re.compile(re.escape(_HOME_PREFIX) + r"/"), "<HOME>/"),
      (re.compile(re.escape(_USERS_PREFIX) + r"/[A-Za-z0-9_.-]+"), "<MAC_HOME>"),
      (re.compile(re.escape(_USERS_PREFIX) + r"/"), "<MAC_HOME>/"),
      # 4. Private HF bucket owner URLs
      (
          re.compile(re.escape(_HF_PREFIX) + r"(?!<|your-org/|env-org/|cli-org/|test-org/|legacy/)[A-Za-z0-9_.-]+/"),
          _HF_PREFIX + "<bucket-owner>/",
      ),
      # 5. Structural macOS SSH targets (user@<name>-macbook* / -mbp* / -imac*)
      (re.compile(r"\b[A-Za-z0-9._-]+@[A-Za-z0-9-]+-(?:macbook|mbp|imac)[A-Za-z0-9-]*\b", re.IGNORECASE), "<mac_user>@<mac-host>"),
      (re.compile(r"\b[A-Za-z0-9-]+-(?:macbook|mbp|imac)[A-Za-z0-9-]*\b", re.IGNORECASE), "<mac-host>"),
  ]
  if cur_host and len(cur_host) >= 5 and cur_host.lower() not in _GENERIC_IDS:
    rules.append((re.compile(rf"\b{re.escape(cur_host)}\b", re.IGNORECASE), "<local-host>"))
  for idx, (tok, repl) in enumerate(extra_redactions or ()):
    pat = re.compile(rf"\b{re.escape(tok)}\b", re.IGNORECASE) if tok.isalnum() else re.compile(re.escape(tok), re.IGNORECASE)
    rules.append((pat, repl))

  scan_patterns: list[tuple[str, re.Pattern[str]]] = [
      ("linux_home_path", re.compile(re.escape(_HOME_PREFIX) + r"/")),
      ("macos_users_path", re.compile(re.escape(_USERS_PREFIX) + r"/")),
      ("mac_ssh_host", re.compile(r"\b[A-Za-z0-9-]+-(?:macbook|mbp|imac)[A-Za-z0-9-]*\b", re.IGNORECASE)),
      ("private_hf_bucket", re.compile(re.escape(_HF_PREFIX) + r"(?!<|your-org/|env-org/|cli-org/|test-org/|legacy/)[A-Za-z0-9_.-]+/")),
      ("email", re.compile(r"[A-Za-z0-9._%+-]+@(?!users\.noreply)[A-Za-z0-9.-]+\.(?:com|org|net|io|edu|dev|me|co)\b", re.IGNORECASE)),
      ("api_key", re.compile(r"\b(?:sk-[A-Za-z0-9]{16,}|hf_[A-Za-z0-9]{16,}|rpa_[A-Za-z0-9]{16,}|gh[pousr]_[A-Za-z0-9]{16,}|AKIA[0-9A-Z]{16})\b")),
  ]
  if cur_user and cur_user.lower() not in _GENERIC_IDS:
    if len(cur_user) >= 5:
      scan_patterns.append(("current_user", re.compile(rf"\b{re.escape(cur_user)}\b")))
    elif len(cur_user) >= 2:
      scan_patterns.append(("current_user_path", re.compile(rf"/{re.escape(cur_user)}/|\b{re.escape(cur_user)}@")))
  if cur_host and len(cur_host) >= 5 and cur_host.lower() not in _GENERIC_IDS:
    scan_patterns.append(("current_host", re.compile(rf"\b{re.escape(cur_host)}\b", re.IGNORECASE)))
  for idx, (tok, _) in enumerate(extra_redactions or ()):
    pat = re.compile(rf"\b{re.escape(tok)}\b", re.IGNORECASE) if tok.isalnum() else re.compile(re.escape(tok), re.IGNORECASE)
    scan_patterns.append((f"redact_token_{idx}", pat))
  return rules, scan_patterns


def sanitize_str(text: str, rules: list[tuple[re.Pattern[str], str]]) -> str:
  out = text
  for pat, repl in rules:
    out = pat.sub(repl, out)
  return out


def sanitize_json_obj(obj: Any, rules: list[tuple[re.Pattern[str], str]]) -> Any:
  if isinstance(obj, str):
    return sanitize_str(obj, rules)
  if isinstance(obj, list):
    return [sanitize_json_obj(v, rules) for v in obj]
  if isinstance(obj, dict):
    out: dict[Any, Any] = {}
    for k, v in obj.items():
      nk = sanitize_str(k, rules) if isinstance(k, str) else k
      if nk in out:
        raise ValueError(f"Key collision after sanitizing dict key {k!r} -> {nk!r}")
      out[nk] = sanitize_json_obj(v, rules)
    return out
  return obj


def assert_numeric_invariance(orig: Any, san: Any, rules: list[tuple[re.Pattern[str], str]], ctx: str = "$") -> None:
  """Assert 100% structural and numeric/bool/null invariance between original and sanitized JSON."""
  if type(orig) is not type(san):
    raise AssertionError(f"Type mismatch at {ctx}: {type(orig).__name__} vs {type(san).__name__}")
  if isinstance(orig, dict):
    if len(orig) != len(san):
      raise AssertionError(f"Dict length mismatch at {ctx}: {len(orig)} vs {len(san)}")
    for (ok, ov), (sk, sv) in zip(orig.items(), san.items(), strict=True):
      exp_k = sanitize_str(ok, rules) if isinstance(ok, str) else ok
      if sk != exp_k:
        raise AssertionError(f"Dict key mismatch at {ctx}: expected {exp_k!r}, got {sk!r}")
      assert_numeric_invariance(ov, sv, rules, f"{ctx}.{ok}")
  elif isinstance(orig, list):
    if len(orig) != len(san):
      raise AssertionError(f"List length mismatch at {ctx}: {len(orig)} vs {len(san)}")
    for i, (ov, sv) in enumerate(zip(orig, san, strict=True)):
      assert_numeric_invariance(ov, sv, rules, f"{ctx}[{i}]")
  elif isinstance(orig, str):
    exp = sanitize_str(orig, rules)
    if san != exp:
      raise AssertionError(f"Unexpected string change at {ctx}")
  elif isinstance(orig, float):
    if math.isnan(orig) and math.isnan(san):
      return
    if orig != san:
      raise AssertionError(f"Float mismatch at {ctx}: {orig!r} vs {san!r}")
  else:
    if orig != san:
      raise AssertionError(f"Value mismatch at {ctx}: {orig!r} vs {san!r}")


def scan_text(text: str, scan_patterns: list[tuple[str, re.Pattern[str]]]) -> list[tuple[str, str]]:
  hits: list[tuple[str, str]] = []
  for name, pat in scan_patterns:
    for m in pat.finditer(text):
      hits.append((name, m.group(0)))
  return hits


def scan_checkpoint_metadata(ckpt_path: Path, scan_patterns: list[tuple[str, re.Pattern[str]]]) -> list[tuple[str, str, str]]:
  """Load PyTorch checkpoint strictly on CPU and scan all non-tensor metadata strings."""
  import torch

  obj = torch.load(ckpt_path, map_location="cpu", weights_only=False)
  hits: list[tuple[str, str, str]] = []

  def walk(x: Any, path: str) -> None:
    if isinstance(x, torch.Tensor):
      return
    if isinstance(x, str):
      for name, match in scan_text(x, scan_patterns):
        hits.append((path, name, match))
    elif isinstance(x, dict):
      for k, v in x.items():
        if isinstance(k, str):
          for name, match in scan_text(k, scan_patterns):
            hits.append((f"{path}.<key>", name, match))
        if isinstance(v, torch.Tensor):
          continue
        walk(v, f"{path}.{k}" if path else str(k))
    elif isinstance(x, (list, tuple)):
      for i, v in enumerate(x):
        if not isinstance(v, torch.Tensor):
          walk(v, f"{path}[{i}]")

  walk(obj, "$")
  return hits


def parse_overview_input_paths(repo_root: Path) -> set[str]:
  """Extract INPUT_PATHS from src/eval/make_overview_figure.py via AST (no matplotlib required)."""
  src_file = repo_root / "src" / "eval" / "make_overview_figure.py"
  if not src_file.is_file():
    return set()
  tree = ast.parse(src_file.read_text(encoding="utf-8"))
  for node in tree.body:
    if isinstance(node, ast.Assign):
      for tgt in node.targets:
        if isinstance(tgt, ast.Name) and tgt.id == "INPUT_PATHS":
          mapping = ast.literal_eval(node.value)
          if isinstance(mapping, dict):
            return {str(v) for v in mapping.values() if str(v).startswith("src/runs/")}
  return set()


def discover_artifacts(repo_root: Path, checkpoint_rel: str) -> list[str]:
  """Discover every file under src/runs/ required by build_benchmarks.py --strict and figure generators."""
  runs_root = (repo_root / "src" / "runs").resolve()
  eval_dir = str((repo_root / "src" / "eval").resolve())
  if eval_dir not in sys.path:
    sys.path.insert(0, eval_dir)

  opened: set[str] = set()
  orig_open = builtins.open
  orig_io_open = io.open

  def tracking_open(file: Any, *args: Any, **kwargs: Any) -> Any:
    try:
      p = Path(os.fspath(file)).resolve()
      if str(p).startswith(str(runs_root) + "/") and p.is_file():
        opened.add(str(p.relative_to(repo_root.resolve())))
    except Exception:
      pass
    return orig_open(file, *args, **kwargs)

  import build_benchmarks as B
  import make_figures as MF

  builtins.open = tracking_open
  io.open = tracking_open
  try:
    rep = B.build_report(root=repo_root / "src")
    md = B.render_benchmark_card(rep, allow_partial=False)
    strict_errs = B.validate_strict(rep, md)
    if strict_errs:
      raise RuntimeError(f"build_benchmarks strict validation failed during discovery: {strict_errs[:5]}")
    with tempfile.TemporaryDirectory(prefix="tiny_rsi_fig_trace_") as td:
      rc = MF.main(["--out", str(Path(td) / "figs")])
      if rc not in (0, None):
        raise RuntimeError(f"make_figures.py failed during discovery (rc={rc})")
  finally:
    builtins.open = orig_open
    io.open = orig_io_open

  # Union with overview figure inputs, consolidated summaries, and the flagship checkpoint
  extra = set(parse_overview_input_paths(repo_root)) | set(CONSOLIDATED_SUMMARIES) | {checkpoint_rel}
  for rel in sorted(extra):
    p = repo_root / rel
    if not p.is_file():
      raise FileNotFoundError(f"Required release artifact missing: {rel}")
    opened.add(rel)

  return sorted(opened)


def stage_and_sanitize(
    repo_root: Path,
    rel_paths: list[str],
    checkpoint_rel: str,
    stage_root: Path,
    rules: list[tuple[re.Pattern[str], str]],
    scan_patterns: list[tuple[str, re.Pattern[str]]],
) -> dict[str, Any]:
  """Copy artifacts to stage_root, sanitize staged copies only, and verify invariance & zero leaks."""
  manifest_files: list[dict[str, Any]] = []
  n_sanitized = 0
  n_unchanged = 0
  n_json_checked = 0
  n_jsonl_lines_checked = 0
  ckpt_info: dict[str, Any] = {}

  for rel in rel_paths:
    src = repo_root / rel
    dst = stage_root / rel
    dst.parent.mkdir(parents=True, exist_ok=True)
    suffix = src.suffix.lower()

    if rel == checkpoint_rel or suffix == ".pt":
      ckpt_hits = scan_checkpoint_metadata(src, scan_patterns)
      if ckpt_hits:
        raise RuntimeError(f"Privacy leak in checkpoint metadata {rel}: {ckpt_hits[:5]}")
      shutil.copyfile(src, dst)
      sha = sha256_file(dst)
      sz = dst.stat().st_size
      n_unchanged += 1
      ckpt_info = {"path": rel, "bytes": sz, "sha256": sha, "privacy_scan_hits": 0}
      manifest_files.append({"path": rel, "bytes": sz, "sha256": sha, "sanitized": False})
      continue

    if suffix == ".json":
      raw_text = src.read_text(encoding="utf-8")
      orig_obj = json.loads(raw_text)
      san_obj = sanitize_json_obj(orig_obj, rules)
      assert_numeric_invariance(orig_obj, san_obj, rules, ctx=rel)
      changed = san_obj != orig_obj
      if changed:
        out_text = json.dumps(san_obj, indent=2, ensure_ascii=False) + "\n"
        dst.write_text(out_text, encoding="utf-8")
        # Re-parse written file and verify numeric invariance on round-tripped JSON too
        reloaded = json.loads(dst.read_text(encoding="utf-8"))
        assert_numeric_invariance(orig_obj, reloaded, rules, ctx=f"{rel}(roundtrip)")
        n_sanitized += 1
      else:
        shutil.copyfile(src, dst)
        n_unchanged += 1
      n_json_checked += 1
      hits = scan_text(dst.read_text(encoding="utf-8"), scan_patterns)
      if hits:
        raise RuntimeError(f"Privacy leak remained in staged JSON {rel}: {hits[:5]}")
      manifest_files.append({"path": rel, "bytes": dst.stat().st_size, "sha256": sha256_file(dst), "sanitized": changed})
      continue

    if suffix == ".jsonl":
      raw_lines = src.read_text(encoding="utf-8").splitlines()
      out_lines: list[str] = []
      any_changed = False
      for idx, line in enumerate(raw_lines):
        if not line.strip():
          out_lines.append(line)
          continue
        orig_obj = json.loads(line)
        san_obj = sanitize_json_obj(orig_obj, rules)
        assert_numeric_invariance(orig_obj, san_obj, rules, ctx=f"{rel}:{idx + 1}")
        if san_obj != orig_obj:
          any_changed = True
          out_lines.append(json.dumps(san_obj, ensure_ascii=False))
        else:
          out_lines.append(line)
        n_jsonl_lines_checked += 1
      if any_changed:
        dst.write_text("\n".join(out_lines) + ("\n" if raw_lines else ""), encoding="utf-8")
        # Re-verify round-trip
        for idx, (orig_line, new_line) in enumerate(zip(raw_lines, dst.read_text(encoding="utf-8").splitlines(), strict=True)):
          if orig_line.strip():
            assert_numeric_invariance(json.loads(orig_line), json.loads(new_line), rules, ctx=f"{rel}:{idx + 1}(rt)")
        n_sanitized += 1
      else:
        shutil.copyfile(src, dst)
        n_unchanged += 1
      hits = scan_text(dst.read_text(encoding="utf-8"), scan_patterns)
      if hits:
        raise RuntimeError(f"Privacy leak remained in staged JSONL {rel}: {hits[:5]}")
      manifest_files.append({"path": rel, "bytes": dst.stat().st_size, "sha256": sha256_file(dst), "sanitized": any_changed})
      continue

    # Plain text (.log, .md, etc.)
    raw_text = src.read_text(encoding="utf-8", errors="replace")
    san_text = sanitize_str(raw_text, rules)
    changed = san_text != raw_text
    if changed:
      dst.write_text(san_text, encoding="utf-8")
      n_sanitized += 1
    else:
      shutil.copyfile(src, dst)
      n_unchanged += 1
    hits = scan_text(dst.read_text(encoding="utf-8", errors="replace"), scan_patterns)
    if hits:
      raise RuntimeError(f"Privacy leak remained in staged text file {rel}: {hits[:5]}")
    manifest_files.append({"path": rel, "bytes": dst.stat().st_size, "sha256": sha256_file(dst), "sanitized": changed})

  uncompressed_artifacts_bytes = sum(f["bytes"] for f in manifest_files)
  manifest = {
      "schema": "tiny-rsi.release_bundle_manifest.v1",
      "bundle": "tiny-rsi-v3.1-artifacts",
      "n_artifact_files": len(manifest_files),
      "n_sanitized_files": n_sanitized,
      "n_unchanged_files": n_unchanged,
      "n_json_files_numeric_invariance_verified": n_json_checked,
      "n_jsonl_lines_numeric_invariance_verified": n_jsonl_lines_checked,
      "numeric_invariance_verified": True,
      "privacy_scan_hits": 0,
      "uncompressed_artifact_bytes": uncompressed_artifacts_bytes,
      "sanitization_rules": [
          "Repository root paths -> <REPO_ROOT>",
          "Linux user home directories -> <HOME>",
          "macOS Metal workdir -> <METAL_WORKDIR>",
          "macOS user home directories -> <MAC_HOME>",
          "Personal macOS usernames/hostnames -> <mac_user> / <mac-host>",
          "Private Hugging Face bucket owners -> <bucket-owner>",
      ],
      "checkpoint": ckpt_info,
      "files": manifest_files,
  }
  man_rel = "src/runs/BUNDLE_MANIFEST.json"
  man_path = stage_root / man_rel
  man_text = json.dumps(manifest, indent=2, ensure_ascii=False) + "\n"
  man_hits = scan_text(man_text, scan_patterns)
  if man_hits:
    raise RuntimeError(f"Privacy leak in generated {man_rel}: {man_hits[:5]}")
  man_path.write_text(man_text, encoding="utf-8")

  return {
      "manifest_rel": man_rel,
      "manifest": manifest,
      "all_staged_rels": sorted([*rel_paths, man_rel]),
      "uncompressed_total_bytes": uncompressed_artifacts_bytes + man_path.stat().st_size,
  }


def write_deterministic_targz(stage_root: Path, rel_paths: list[str], out_path: Path) -> tuple[str, int]:
  """Create a byte-deterministic gzipped tar archive (sorted order, normalized metadata, mtime=0)."""
  out_path.parent.mkdir(parents=True, exist_ok=True)
  fd, tmp_name = tempfile.mkstemp(prefix=f".{out_path.name}.", suffix=".tmp", dir=str(out_path.parent))
  try:
    with os.fdopen(fd, "wb") as raw_f:
      with gzip.GzipFile(filename="", mode="wb", fileobj=raw_f, mtime=0, compresslevel=6) as gz_f:
        with tarfile.open(fileobj=gz_f, mode="w", format=tarfile.GNU_FORMAT) as tf:
          for rel in sorted(rel_paths):
            full = stage_root / rel
            ti = tarfile.TarInfo(name=rel)
            ti.size = full.stat().st_size
            ti.mtime = 0
            ti.uid = 0
            ti.gid = 0
            ti.uname = ""
            ti.gname = ""
            ti.mode = 0o644
            with open(full, "rb") as src_f:
              tf.addfile(ti, src_f)
      raw_f.flush()
      os.fsync(raw_f.fileno())
    os.chmod(tmp_name, 0o644)
    os.replace(tmp_name, out_path)
  except BaseException:
    if os.path.exists(tmp_name):
      os.unlink(tmp_name)
    raise
  return sha256_file(out_path), out_path.stat().st_size


def verify_clean_unpack(repo_root: Path, tarball_path: Path) -> dict[str, Any]:
  """Unpack tarball into a temporary clean copy of the repo (with src/runs/ empty) and run build_benchmarks.py --strict."""
  with tempfile.TemporaryDirectory(prefix="tiny_rsi_bundle_verify_") as td:
    tmp_repo = Path(td) / "tiny-rsi-clean"
    tmp_src = tmp_repo / "src"
    tmp_src.mkdir(parents=True)

    # Copy minimal tracked inputs needed by build_benchmarks.py --strict (no src/runs/ copied!)
    shutil.copytree(repo_root / "src" / "eval", tmp_src / "eval")
    shutil.copytree(repo_root / "src" / "configs", tmp_src / "configs")
    (tmp_src / "data").mkdir(parents=True)
    shutil.copy2(repo_root / "src" / "data" / "splits.json", tmp_src / "data" / "splits.json")

    assert not (tmp_src / "runs").exists()

    # Unpack tarball from clean repo root
    with tarfile.open(tarball_path, "r:gz") as tf:
      tf.extractall(path=tmp_repo, filter="data")

    assert (tmp_src / "runs").is_dir()
    assert (tmp_src / "runs" / "BUNDLE_MANIFEST.json").is_file()

    # Run build_benchmarks.py --strict inside the unpacked temp repo (using existing CPU-only Python venv)
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
    cmd = [sys.executable, str(tmp_src / "eval" / "build_benchmarks.py"), "--strict"]
    r1 = subprocess.run(cmd, cwd=str(tmp_repo), env=env, capture_output=True, text=True, timeout=120)
    if r1.returncode != 0:
      raise RuntimeError(f"Clean-unpack build_benchmarks.py --strict failed (rc={r1.returncode}):\n{r1.stderr}\n{r1.stdout}")
    out_md = tmp_repo / "docs" / "benchmarks.md"
    if not out_md.is_file():
      raise RuntimeError("Clean-unpack build_benchmarks.py did not emit docs/benchmarks.md")
    h1 = sha256_file(out_md)

    # Second run to verify determinism inside clean clone
    r2 = subprocess.run(cmd, cwd=str(tmp_repo), env=env, capture_output=True, text=True, timeout=120)
    if r2.returncode != 0:
      raise RuntimeError(f"Second clean-unpack build_benchmarks.py --strict failed: {r2.stderr}")
    h2 = sha256_file(out_md)
    if h1 != h2:
      raise RuntimeError(f"Non-deterministic build in clean clone: {h1} != {h2}")

    # Compare body (everything before Appendix) and Appendix provenance hash diffs against local docs/benchmarks.md
    unpacked_txt = out_md.read_text(encoding="utf-8")
    local_card = repo_root / "docs" / "benchmarks.md"
    body_identical = None
    n_provenance_hash_diffs = None
    if local_card.is_file():
      local_txt = local_card.read_text(encoding="utf-8")
      marker = "## Appendix — Artifact Provenance & Integrity Manifest"
      # Strip only the top manifest-digest line (which hashes appendix SHAs) and Appendix SHA table when checking body equivalence
      def strip_digest_and_appendix(t: str) -> str:
        body = t.split(marker, 1)[0]
        return re.sub(r"artifact-manifest digest `[0-9a-f]{12}`", "artifact-manifest digest `<DIGEST>`", body)

      body_identical = strip_digest_and_appendix(unpacked_txt) == strip_digest_and_appendix(local_txt)
      pat = re.compile(r"^\| `([^`]+)` \| `([0-9a-f]{12})` \|$", re.MULTILINE)
      loc_map = dict(pat.findall(local_txt))
      unp_map = dict(pat.findall(unpacked_txt))
      n_provenance_hash_diffs = sum(1 for k in set(loc_map) | set(unp_map) if loc_map.get(k) != unp_map.get(k))

    # Also test make_figures.py on unpacked sanitized bundle
    fig_out = tmp_repo / "tmp_figs"
    rf = subprocess.run(
        [sys.executable, str(tmp_src / "eval" / "make_figures.py"), "--out", str(fig_out)],
        cwd=str(tmp_repo),
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    if rf.returncode != 0:
      raise RuntimeError(f"Clean-unpack make_figures.py failed (rc={rf.returncode}):\n{rf.stderr}\n{rf.stdout}")

    return {
        "exit_code": 0,
        "byte_identical_in_clean_clone": True,
        "clean_clone_benchmarks_sha256": h1,
        "body_identical_to_local_benchmarks_md": body_identical,
        "appendix_provenance_hash_diffs_vs_local": n_provenance_hash_diffs,
        "make_figures_exit_code": rf.returncode,
    }


def main(argv: list[str] | None = None) -> int:
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[2], help="Path to tiny-rsi repository root")
  ap.add_argument("--out", type=Path, default=None, help="Output tarball path (default: <repo-root>/dist/tiny-rsi-v3.1-artifacts.tar.gz)")
  ap.add_argument("--sha-out", type=Path, default=None, help="Output SHA256SUMS.txt path (default: <repo-root>/dist/SHA256SUMS.txt)")
  ap.add_argument("--checkpoint", type=str, default=DEFAULT_CHECKPOINT_REL, help="Relative path to flagship checkpoint")
  ap.add_argument("--redact-token", action="append", default=[], metavar="TOKEN=REPL",
                  help="Additional runtime string redaction pair (repeatable; also reads TINY_RSI_REDACT_TOKENS env)")
  ap.add_argument("--no-verify-unpack", action="store_true", help="Skip temporary clean-clone unpack verification")
  args = ap.parse_args(argv)

  repo_root = args.repo_root.resolve()
  out_path = (args.out or (repo_root / "dist" / "tiny-rsi-v3.1-artifacts.tar.gz")).resolve()
  sha_path = (args.sha_out or (repo_root / "dist" / "SHA256SUMS.txt")).resolve()

  splits_path = repo_root / "src" / "data" / "splits.json"
  splits_sha_before = sha256_file(splits_path)

  rel_paths = discover_artifacts(repo_root, args.checkpoint)
  orig_shas = {rel: sha256_file(repo_root / rel) for rel in rel_paths}
  extra_redactions = parse_redact_tokens(args.redact_token, os.environ.get("TINY_RSI_REDACT_TOKENS"))
  rules, scan_patterns = build_sanitizer(repo_root, extra_redactions=extra_redactions)

  with tempfile.TemporaryDirectory(prefix="tiny_rsi_release_stage_") as td:
    stage_root = Path(td)
    staged = stage_and_sanitize(repo_root, rel_paths, args.checkpoint, stage_root, rules, scan_patterns)
    tar_sha, tar_bytes = write_deterministic_targz(stage_root, staged["all_staged_rels"], out_path)

  # Confirm zero mutation of any original file in src/runs/ or src/data/splits.json
  if sha256_file(splits_path) != splits_sha_before:
    raise RuntimeError("INVARIANT VIOLATION: src/data/splits.json changed!")
  for rel, before_sha in orig_shas.items():
    if sha256_file(repo_root / rel) != before_sha:
      raise RuntimeError(f"INVARIANT VIOLATION: original source artifact mutated: {rel}")

  # Write dist/SHA256SUMS.txt (compatible with `cd dist && sha256sum -c SHA256SUMS.txt`)
  sha_path.parent.mkdir(parents=True, exist_ok=True)
  man = staged["manifest"]
  sha_text = (
      f"# tiny-rsi v3.1 sanitized release artifacts\n"
      f"# compressed_bytes: {tar_bytes}  uncompressed_bytes: {staged['uncompressed_total_bytes']}  files: {len(staged['all_staged_rels'])}\n"
      f"{tar_sha}  {out_path.name}\n"
  )
  sha_path.write_text(sha_text, encoding="utf-8")

  verify_res = None if args.no_verify_unpack else verify_clean_unpack(repo_root, out_path)

  report = {
      "out": str(out_path),
      "sha_out": str(sha_path),
      "tarball_sha256": tar_sha,
      "compressed_bytes": tar_bytes,
      "uncompressed_total_bytes": staged["uncompressed_total_bytes"],
      "n_total_files_in_tarball": len(staged["all_staged_rels"]),
      "n_artifact_files": man["n_artifact_files"],
      "n_sanitized_files": man["n_sanitized_files"],
      "n_unchanged_files": man["n_unchanged_files"],
      "n_json_numeric_invariance_verified": man["n_json_files_numeric_invariance_verified"],
      "n_jsonl_lines_numeric_invariance_verified": man["n_jsonl_lines_numeric_invariance_verified"],
      "privacy_scan_hits": man["privacy_scan_hits"],
      "checkpoint": man["checkpoint"],
      "originals_untouched_verified": True,
      "clean_unpack_verification": verify_res,
  }
  print(json.dumps(report, indent=2))
  return 0


if __name__ == "__main__":
  sys.exit(main())
