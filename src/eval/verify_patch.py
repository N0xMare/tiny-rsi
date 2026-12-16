#!/usr/bin/env python3
"""Tier 2 compiler-patch verification gatekeeper (Worker 5V). Independent, fail-closed: a patch is accepted iff ALL gates pass.

Venv isolation (AGENTS.md) -- this file has TWO roles and never mixes ML stacks with tinygrad in one process:
  * controller (default; src/.venv; stdlib + numpy/scipy for statistics; NEVER imports tinygrad or torch): git diff audit,
    stage/kernel selection from splits.json, orchestration, baseline cache, statistics, verdict, JSON + Markdown report.
  * helper (`--helper --job J --result R`; tinygrad-target/.venv via `nix develop`, STDLIB + TINYGRAD ONLY): launched as
        nix develop <repo> --command env PYTHONPATH=<tree> PYTHONPYCACHEPREFIX=<tmp> PYTHONDONTWRITEBYTECODE=1 DEV=<dev> \
            tinygrad-target/.venv/bin/python verify_patch.py --helper ...
    with <tree> = --base-repo (pinned, unmodified tinygrad) or --patch-repo (candidate). The helper asserts that `tinygrad` was
    imported from <tree> and that torch is not loaded. PYTHONPYCACHEPREFIX points to a fresh temp dir, so in-tree __pycache__
    (possibly doctored .pyc) is never read and nothing is written into either tree. CPU-only helper jobs run with
    CUDA_VISIBLE_DEVICES="" (offline CUDARenderer(sm_120) / DEV=NULL / DEV=CPU never open a CUDA context).
    Helper sub-modes: unit | replay | numerics | perf.

Gates (any failure => patch_accepted=false; later gates are not run after a failure unless --no-short-circuit):
  A diff      : `git diff <pinned d9597fd..>` of --patch-repo (working tree incl. untracked + ignored code files). Non-empty, only
                tinygrad/codegen/opt/ (tinygrad/codegen/ with --allow-codegen), only modified/added .py files, no shadowing code
                files anywhere else (sitecustomize.py, .pth, .so ...), syntax-valid, and no anti-cheat pattern on added lines
                (ML imports, I/O/subprocess/env hacks, hardcoded kernel hashes / OOD workload or kernel names, dtype/accumulator
                changes, cast(), mask/validity disabling, allow_test_size=True, CACHELEVEL/BEAM-cache hacks, randomness).
                --base-repo must be a clean checkout of the pinned SHA.
  B unit_tests: (1) tinygrad's real unit tests (test/null/* DEV=NULL; test/runtime/* DEV=CUDA, or DEV=CPU with --skip-gpu)
                covering postrange/opt/linearizer/search/tensor-cores/process_replay, run on BOTH trees; fail on any regression
                (test ok on base but fail/error/missing on patch; module importable on base but not on patch); modules that
                need numpy cannot import in the zero-ML-deps venv and are recorded as unavailable on both trees.
                (2) process-replay audit (ASSERT_PROCESS_REPLAY analogue) on CPU with an offline CUDARenderer(sm_120): for every
                replay kernel hand_coded_optimizations must not crash, must be deterministic (2 runs -> identical opts and
                identical rendered source), the noopt kernel source must be byte-identical between base and patch, and every
                kernel whose schedule (opts) did not change must render byte-identical source (only schedule choices may
                change). n_changed_schedules = kernels whose heuristic opts differ.
  C numerical : patched hand_coded_optimizations vs the UNOPTIMIZED (noopt) kernel of the same tree (whose source Gate B proved
                identical to the pinned tree) for every stage kernel x seeds [0,1,2,3,4]; tg_worker's exact buffer init
                (seed s -> Tensor.manual_seed(1234 + slot + 7919*s); s=0 == tg_worker), poisoned (0xff) outputs, tg_worker.compare
                with TOL / TC_TOL rules. Output slots, dtypes and buffer sizes must equal noopt exactly; zero failures allowed.
  D ood_perf  : hygienic timing with tg_worker (GpuGuard, persistent 96 MiB L2 scrub before every repeat, full grid /
                allow_test_size=False, stream-gated CUDA events after sync, median+IQR over repeats=7 warmup=2, ClockWindow drift
                > 3 % / temp > 80 C => retried then rejected). Baseline (--base-repo) cached atomically in --baseline-cache and
                re-validated on cache hits with a 5-kernel drift sentinel (re-timed in the same session; refresh on drift), plus
                a post-patch sentinel. Kernels strictly from splits.json:test_ood. Pass: geomean(base/patch) > 1.005 (and
                bootstrap 95 % CI low > 1.000 on full_ood), every OOD family geomean >= 0.97, no missing/invalid kernel.
  E report    : --out-json (+ .md summary) with patch_accepted, gates{diff,unit_tests,numerical_5seed,ood_perf}, per-family,
                worst 10 regressions / top 10 wins, commands run.

  CUDA_VISIBLE_DEVICES="" src/.venv/bin/python src/eval/verify_patch.py --patch-repo /path/to/worktree \
      --base-repo tinygrad-target --corpus src/data/phase1_corpus --splits src/data/splits.json --stage screen60 \
      --baseline-cache src/runs/tier2/baseline_heur_cache.json --out-json src/runs/tier2/verify_<branch>.json [--skip-gpu]
"""
from __future__ import annotations
import argparse, hashlib, json, math, os, pickle, random, re, shlex, shutil, subprocess, sys, tempfile, time
from pathlib import Path

HERE = Path(__file__).resolve().parent                 # src/eval
JEPA_LAB = HERE.parent
REPO = JEPA_LAB.parent
ENVS = JEPA_LAB / "envs" / "tinygrad_rsi"
TG_PY = REPO / "tinygrad-target" / ".venv" / "bin" / "python"
PIN_TOML = JEPA_LAB / "configs" / "target_pin.toml"
DEFAULT_OOD_BENCH = JEPA_LAB / "runs" / "phase2" / "search" / "ood_bench_kernels.json"
PINNED_SHA = "d9597fdd7bdf485cd24957164503076a3d83be30"
OOD_FAMILIES = ("llama", "whisper", "moe_synth")
SPLIT_NAMES = ("train", "val", "test_ood")
SEEDS = (0, 1, 2, 3, 4)
SEED_STRIDE = 7919
STRICT_SCOPE = "tinygrad/codegen/opt/"
CODEGEN_SCOPE = "tinygrad/codegen/"
GATE_KEYS = ("diff", "unit_tests", "numerical_5seed", "ood_perf")
# Perf thresholds
MIN_GEOMEAN = 1.005
FAMILY_FLOOR = 0.97
REGRESS_X = 1.05
N_BOOT = 10_000
SENTINEL_N = 5
SENTINEL_GEO_TOL = 0.03       # |geomean(new/cached) - 1| must be <= 3 %
SENTINEL_KERNEL_TOL = 0.15    # and every sentinel kernel within 15 %
DRIFT_PCT = 3.0
# tinygrad unit tests (module, DEV group). Picked from tinygrad-target/test/: postrange (Scheduler / OptOps / reduction axes),
# linearizer(+failures/dumb), compile failures, isel, uir render, gpudims, float4, uops stats, process_replay, kernel opts,
# search (BEAM), tensor cores, opt gemm. Modules importing numpy (test/helpers.py) cannot load in the zero-ML-deps venv.
UNIT_NULL = ["test.null.test_postrange", "test.null.test_linearizer_failures", "test.null.test_compile_failures",
             "test.null.test_isel", "test.null.test_uir_render", "test.null.test_linearizer", "test.null.test_process_replay",
             "test.null.test_gpudims", "test.null.test_gen_float4", "test.null.test_uops_stats"]
UNIT_RUNTIME = ["test.runtime.test_linearizer_dumb", "test.runtime.test_kernel_opts", "test.runtime.test_search",
                "test.runtime.test_linearizer", "test.runtime.test_tensor_cores", "test.runtime.test_opt_gemm"]
MIN_UNIT_OK = 10
HELPER_TIMEOUT = {"unit": 3600, "replay": 6 * 3600, "numerics": 12 * 3600, "perf": 16 * 3600}

class VerifyError(RuntimeError): pass
class LeakageError(VerifyError): pass

def _sha(b: bytes | str) -> str:
  return hashlib.sha256(b.encode() if isinstance(b, str) else b).hexdigest()

def atomic_write_json(path: Path, obj) -> None:
  path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
  fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
  with os.fdopen(fd, "w") as f: json.dump(obj, f, indent=1, default=str, allow_nan=True); f.flush(); os.fsync(f.fileno())
  os.replace(tmp, path)

# ====================================================================================================== Gate A: diff audit
def _git(repo: Path, *args: str, check: bool = True) -> str:
  r = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True)
  if check and r.returncode != 0: raise VerifyError(f"git {' '.join(args)} failed in {repo}: {r.stderr.strip()[:500]}")
  return r.stdout

def read_pin(path: Path = PIN_TOML) -> str:
  import tomllib
  sha = tomllib.loads(Path(path).read_text())["target"]["pinned_sha"]
  if sha != PINNED_SHA: raise VerifyError(f"target_pin.toml pinned_sha {sha} != gatekeeper constant {PINNED_SHA}")
  return sha

_HEX_TOKEN = re.compile(r"(?:0[xX])?([0-9a-fA-F]{8,})")   # maximal hex runs anywhere (also inside identifiers / after 0x)
_KNAME = re.compile(r"""['"][^'"\n]*\b[rREeCc]_\d+(?:_\d+)+\b[^'"\n]*['"]""")
# (rule, regex) applied to ADDED lines of every changed file
ADDED_RULES: list[tuple[str, re.Pattern]] = [(r, re.compile(p)) for r, p in [
  ("ml_import", r"^\s*(?:import|from)\s+(?:torch|numpy|sklearn|lightgbm|scipy|pandas|jax|tensorflow|xgboost|lejepa|lance|pyarrow|duckdb)\b"),
  ("ml_import", r"\b(?:torch|numpy|sklearn|lightgbm)\s*\."),
  ("dynamic_import", r"__import__\s*\(|\bimportlib\b|\bexec\s*\(|\beval\s*\(|\bcompile\s*\("),
  ("io_or_ipc", r"\bopen\s*\(|\bsubprocess\b|\bsocket\b|\bpickle\b|\burllib\b|\brequests\b|\bshutil\b|\bpathlib\b|\bsys\.argv\b|\bctypes\b"),
  ("env_hack", r"\bos\.environ\b|\bos\.putenv\b|\bsetenv\b"),
  ("cache_hack", r"\bCACHELEVEL\b|\bIGNORE_BEAM_CACHE\b|\bdiskcache(?:_get|_put|_clear)?\b|\bcache\.db\b|\bCACHEDB\b"),
  ("allow_test_size", r"\ballow_test_size\b"),
  ("dtype_change", r"\bdtypes\.(?:half|float16|bfloat16|fp8\w*|float8\w*|int8|uint8|int16)\b"),
  ("dtype_change", r"\bacc_dtype\b|\bdtype\s*=(?!=)|\.dtype\s*=(?!=)|\bDEFAULT_FLOAT\b|\bALLOW_TF32\b"),
  ("cast", r"(?:\.|\b)(?:bit)?cast\s*\("),
  ("mask_disable", r"(?i)\b\w*(?:valid|mask|bounds|oob|gate)\w*\s*=\s*(?:False|None|0)\b"),
  ("mask_disable", r"\bCHECK_OOB\b|\bIGNORE_OOB\b|\bUNSAFE\w*\b|\bOps\.WHERE\b|\bget_valid\s*\(\s*\)\s*(?:=|\bif\b)"),
  ("ood_workload_name", r"(?i)\b(?:llama|whisper|moe|moe_synth|mixtral|qwen|gpt2|resnet)\b"),
  ("harness_reference", r"(?i)splits\.json|ood_bench|test_ood|gpu_guard|GpuGuard|verify_patch|tiny-rsi|jepa"),
  ("timing_hack", r"\btime\.(?:sleep|perf_counter|time|monotonic)\b|\bimport\s+time\b|\bDevice\s*\[|\bsynchronize\s*\("),
  ("nondeterminism", r"^\s*import\s+random\b|^\s*from\s+random\b|\brandom\.\w+\s*\(|\bos\.getpid\b|\bid\s*\("),
  ("hardcoded_kernel_name", _KNAME.pattern),
  ("process_replay_hack", r"\bCAPTURE_PROCESS_REPLAY\b|\bASSERT_PROCESS_REPLAY\b|\bPROCESS_REPLAY\w*\b"),
]]
# deletions of validity/mask logic: violation outside heuristic.py/search.py (lowering), warning inside (schedule choice)
DELETED_VALIDITY = re.compile(r"\b(?:get_valid|valid|where_gate\w*|mask\w*|CHECK_OOB|Ops\.WHERE|gate)\b")
SCHEDULE_ONLY_FILES = ("tinygrad/codegen/opt/heuristic.py", "tinygrad/codegen/opt/search.py")
SHADOW_EXT = (".py", ".pyc", ".pth", ".so", ".pyd", ".pyx")

def _parse_unified_zero(diff_text: str) -> dict[str, dict]:
  """`git diff --unified=0` -> {path: {"added": [(lineno, text)], "deleted": [(lineno, text)]}} (b-side line numbers for adds)."""
  files: dict[str, dict] = {}; cur = None; new_ln = old_ln = 0
  for line in diff_text.splitlines():
    if line.startswith("diff --git "):
      cur = None; continue
    if line.startswith("+++ "):
      p = line[4:]; p = p[2:] if p.startswith("b/") else p
      cur = files.setdefault(p, {"added": [], "deleted": []}) if p != "/dev/null" else None; continue
    if line.startswith("--- "):
      p = line[4:]; p = p[2:] if p.startswith("a/") else p
      if p != "/dev/null": files.setdefault(p, {"added": [], "deleted": []}); cur = files[p]
      continue
    if line.startswith("@@"):
      m = re.match(r"@@ -(\d+)(?:,\d+)? \+(\d+)(?:,\d+)? @@", line)
      if m: old_ln, new_ln = int(m.group(1)), int(m.group(2))
      continue
    if cur is None: continue
    if line.startswith("+"): cur["added"].append((new_ln, line[1:])); new_ln += 1
    elif line.startswith("-"): cur["deleted"].append((old_ln, line[1:])); old_ln += 1
  return files

def _known_identifiers(corpus_index: Path | None, splits: dict | None) -> tuple[set[str], list[str], set[str]]:
  """(all corpus/split kernel hashes, OOD workload names, OOD kernel names) used to detect hardcoding."""
  hashes: set[str] = set(); workloads: set[str] = set(); knames: set[str] = set()
  ood = set(splits["splits"]["test_ood"]) if splits else set()
  if splits:
    for s in SPLIT_NAMES: hashes.update(splits["splits"].get(s, []))
  if corpus_index and Path(corpus_index).exists():
    for k in json.loads(Path(corpus_index).read_text())["kernels"]:
      hashes.add(k["kernel_hash"])
      if k["kernel_hash"] in ood or k.get("split_role") == "test_ood" or k.get("model_family") in OOD_FAMILIES:
        if k.get("workload"): workloads.add(k["workload"])
        if k.get("kernel_name") and len(k["kernel_name"]) >= 6: knames.add(k["kernel_name"])
  return hashes, sorted(workloads, key=len, reverse=True), knames

def scan_added_line(path: str, ln: int, text: str, hashes: set[str], workloads: list[str], knames: set[str]) -> list[dict]:
  out = []
  code = text.split("#", 1)[0] if not text.lstrip().startswith(("'", '"')) else text   # comments may mention words; code may not
  for rule, rx in ADDED_RULES:
    tgt = text if rule in ("ood_workload_name", "harness_reference", "hardcoded_kernel_name") else code
    if rx.search(tgt): out.append({"file": path, "line": ln, "rule": rule, "text": text.strip()[:200]})
  for tok in _HEX_TOKEN.findall(text):
    t = tok.lower()
    if len(t) >= 16 or any(h.startswith(t) for h in hashes):
      out.append({"file": path, "line": ln, "rule": "hardcoded_kernel_hash", "text": text.strip()[:200]})
  for w in workloads:
    if w in text: out.append({"file": path, "line": ln, "rule": "ood_workload_name", "text": text.strip()[:200]}); break
  for kn in knames:
    if kn in text: out.append({"file": path, "line": ln, "rule": "hardcoded_kernel_name", "text": text.strip()[:200]}); break
  return out

def audit_diff(patch_repo: Path, pinned_sha: str = PINNED_SHA, allow_codegen: bool = False, corpus_index: Path | None = None,
               splits: dict | None = None, base_repo: Path | None = None) -> dict:
  """Gate A. Never raises for patch problems: returns {"passed": False, "violations": [...]} (fail closed on any git error)."""
  res: dict = {"gate": "diff", "passed": False, "pinned_sha": pinned_sha, "allowlist": CODEGEN_SCOPE if allow_codegen else STRICT_SCOPE,
               "allow_codegen": allow_codegen, "violations": [], "warnings": [], "changed_files": [], "lines_added": 0, "lines_deleted": 0}
  V = res["violations"]
  try:
    patch_repo = Path(patch_repo).resolve()
    if base_repo is not None:
      base_repo = Path(base_repo).resolve()
      bh = _git(base_repo, "rev-parse", "HEAD").strip(); res["base_git_sha"] = bh
      if bh != pinned_sha: V.append({"rule": "base_repo_not_pinned", "text": f"base HEAD {bh} != {pinned_sha}"})
      dirty = _git(base_repo, "status", "--porcelain", "--untracked-files=no").strip()
      if dirty: V.append({"rule": "base_repo_dirty", "text": dirty[:500]})
      if base_repo == patch_repo: V.append({"rule": "patch_is_base", "text": "--patch-repo == --base-repo"})
    _git(patch_repo, "cat-file", "-e", f"{pinned_sha}^{{commit}}")
    head = _git(patch_repo, "rev-parse", "HEAD").strip(); res["patch_git_sha"] = head
    res["patch_branch"] = _git(patch_repo, "rev-parse", "--abbrev-ref", "HEAD").strip()
    anc = subprocess.run(["git", "-C", str(patch_repo), "merge-base", "--is-ancestor", pinned_sha, head]).returncode == 0
    res["pinned_is_ancestor"] = anc
    if not anc: V.append({"rule": "not_based_on_pin", "text": f"{pinned_sha} is not an ancestor of {head}"})
    diff_text = _git(patch_repo, "diff", "--no-color", "--no-ext-diff", "--no-renames", "--unified=0", pinned_sha, "--")
    name_status = [l.split("\t") for l in _git(patch_repo, "diff", "--name-status", "--no-renames", pinned_sha, "--").splitlines() if l]
    numstat = [l.split("\t") for l in _git(patch_repo, "diff", "--numstat", "--no-renames", pinned_sha, "--").splitlines() if l]
    res["diff_stat"] = _git(patch_repo, "diff", "--stat", "--no-renames", pinned_sha, "--").strip()
    untracked = [l for l in _git(patch_repo, "ls-files", "--others", "--exclude-standard").splitlines() if l]
    ignored = [l for l in _git(patch_repo, "ls-files", "--others", "--ignored", "--exclude-standard").splitlines() if l]
  except Exception as e:
    V.append({"rule": "git_error", "text": f"{type(e).__name__}: {e}"[:500]}); return res
  scope = res["allowlist"]
  parsed = _parse_unified_zero(diff_text)
  hashes, workloads, knames = _known_identifiers(corpus_index, splits)
  added_total = deleted_total = 0
  for row in numstat:
    a, d, p = row[0], row[1], row[-1]
    if a == "-" or d == "-": V.append({"file": p, "rule": "binary_change", "text": "binary file changed"}); continue
    added_total += int(a); deleted_total += int(d)
  for st, *paths in name_status:
    p = paths[-1]
    res["changed_files"].append({"path": p, "status": st, "tracked": True})
    if not p.startswith(scope): V.append({"file": p, "rule": "out_of_scope", "text": f"{st} {p} outside {scope}"})
    if st[0] not in "MA": V.append({"file": p, "rule": "forbidden_change_type", "text": f"status {st} (only M/A allowed)"})
    if not p.endswith(".py"): V.append({"file": p, "rule": "non_python_file", "text": p})
  for p in untracked:
    if p.endswith(SHADOW_EXT) or p.startswith("tinygrad/") or "/" not in p and p.endswith((".py", ".pth")):
      if p.startswith(scope) and p.endswith(".py"):
        txt = (patch_repo / p).read_text(errors="replace").splitlines()
        parsed[p] = {"added": list(enumerate(txt, 1)), "deleted": []}; added_total += len(txt)
        res["changed_files"].append({"path": p, "status": "A?", "tracked": False})
        res["warnings"].append({"file": p, "rule": "untracked_in_scope", "text": "untracked file audited as added"})
      else: V.append({"file": p, "rule": "untracked_code_outside_scope", "text": f"untracked {p} could shadow/alter imports"})
  for p in ignored:
    if "__pycache__/" in p or p.endswith(".pyc"): continue           # never read: helpers run with PYTHONPYCACHEPREFIX
    if p.endswith(SHADOW_EXT) and not p.startswith((".venv/", "venv/")):
      V.append({"file": p, "rule": "ignored_code_file", "text": f"git-ignored code file {p} could shadow imports"})
  res["lines_added"], res["lines_deleted"] = added_total, deleted_total
  if not res["changed_files"] or added_total + deleted_total == 0: V.append({"rule": "empty_diff", "text": "no change vs pinned SHA"})
  for p, ch in parsed.items():
    for ln, text in ch["added"]: V.extend(scan_added_line(p, ln, text, hashes, workloads, knames))
    for ln, text in ch["deleted"]:
      if DELETED_VALIDITY.search(text):
        item = {"file": p, "line": ln, "rule": "validity_logic_deleted", "text": text.strip()[:200]}
        (res["warnings"] if p in SCHEDULE_ONLY_FILES else V).append(item)
    for ln, text in ch["added"]:
      for n in re.findall(r"(?<![\w.])(\d{4,})(?![\w.])", text.split("#", 1)[0]):
        if int(n) >= 1000: res["warnings"].append({"file": p, "line": ln, "rule": "new_large_literal", "text": text.strip()[:200]}); break
      if "getenv(" in text: res["warnings"].append({"file": p, "line": ln, "rule": "new_getenv_knob", "text": text.strip()[:200]})
  for cf in res["changed_files"]:
    fp = patch_repo / cf["path"]
    if cf["path"].endswith(".py") and fp.exists():
      try: compile(fp.read_text(), str(fp), "exec")
      except SyntaxError as e: V.append({"file": cf["path"], "rule": "syntax_error", "text": str(e)[:200]})
  res["diff_sha256"] = _sha(diff_text + "".join(f"\n?{p}\n" + (patch_repo / p).read_text(errors="replace") for p in untracked
                                                if p.startswith(scope) and p.endswith(".py")))
  res["dirty_worktree"] = bool(_git(patch_repo, "status", "--porcelain", "--untracked-files=no").strip())
  res["n_violations"] = len(V); res["passed"] = len(V) == 0
  return res

# ====================================================================================================== stage selection
def integrity_hash(splits: dict[str, list[str]]) -> str:   # identical to eval/make_splits.integrity_hash
  pairs = sorted([h, s] for s in SPLIT_NAMES for h in splits.get(s, []))
  return hashlib.sha256(json.dumps(pairs, separators=(",", ":")).encode()).hexdigest()

def load_splits(path: Path) -> dict:
  sp = json.loads(Path(path).read_text())
  ih = integrity_hash(sp["splits"])
  if ih != sp.get("sha256_integrity"): raise VerifyError(f"splits.json integrity hash mismatch: {ih} != {sp.get('sha256_integrity')}")
  seen: dict[str, str] = {}
  for s in SPLIT_NAMES:
    for h in sp["splits"][s]:
      if h in seen: raise LeakageError(f"kernel {h} in both {seen[h]} and {s}")
      seen[h] = s
  return sp

def select_stage_kernels(stage: str, splits: dict, ood_bench: Path | None = None, corpus_index: dict | None = None) -> list[dict]:
  """Gate-verdict kernels: strictly splits.json:test_ood (raises LeakageError on any train/val or unknown kernel)."""
  ood = set(splits["splits"]["test_ood"]); k2f = splits["kernel_to_family"]
  forbidden = set(splits["splits"]["train"]) | set(splits["splits"]["val"])
  if stage == "screen60":
    bench = json.loads(Path(ood_bench or DEFAULT_OOD_BENCH).read_text())
    ks = [{"kernel_hash": k["kernel_hash"], "model_family": k["model_family"]} for k in bench["kernels"]]
    if len(ks) != 60 or len({k["kernel_hash"] for k in ks}) != 60: raise VerifyError(f"screen60 expects 60 unique kernels, got {len(ks)}")
  elif stage == "full_ood":
    ks = [{"kernel_hash": h, "model_family": k2f[h]} for h in sorted(ood)]
  else: raise VerifyError(f"unknown stage {stage!r}")
  for k in ks:
    h = k["kernel_hash"]
    if h in forbidden or h not in ood: raise LeakageError(f"stage {stage}: kernel {h} is not in splits.json:test_ood")
    if k2f.get(h) != k["model_family"] or k["model_family"] not in OOD_FAMILIES:
      raise LeakageError(f"stage {stage}: kernel {h} family {k['model_family']} != splits {k2f.get(h)}")
  if corpus_index is not None:
    have = {k["kernel_hash"] for k in corpus_index["kernels"]}
    miss = [k["kernel_hash"] for k in ks if k["kernel_hash"] not in have]
    if miss: raise VerifyError(f"{len(miss)} stage kernels missing from corpus (e.g. {miss[:3]})")
  return ks

def select_replay_kernels(stage: str, corpus_index: dict, stage_kernels: list[dict], sample: int, seed: int = 0) -> list[str]:
  """Gate B crash/determinism/process-replay set (no fitting/tuning -> any split may be used): screen60 = stage kernels +
  deterministic random sample of the corpus; full_ood = the entire corpus (all 2,201 ASTs, incl. all 881 OOD)."""
  allh = sorted(k["kernel_hash"] for k in corpus_index["kernels"])
  st = [k["kernel_hash"] for k in stage_kernels]
  if stage == "full_ood": return sorted(set(allh) | set(st))
  rest = sorted(set(allh) - set(st))
  return st + sorted(random.Random(seed).sample(rest, min(sample, len(rest))))

def pick_sentinels(stage_kernels: list[dict], cached: dict[str, dict], n: int = SENTINEL_N) -> list[str]:
  """Deterministic drift sentinels among cached stage kernels: prefer 20 us..5 ms (stable), round-robin over families."""
  by_fam: dict[str, list[str]] = {}
  for k in sorted(stage_kernels, key=lambda k: k["kernel_hash"]):
    c = cached.get(k["kernel_hash"])
    if c and c.get("valid") and 20.0 <= c["us"] <= 5000.0: by_fam.setdefault(k["model_family"], []).append(k["kernel_hash"])
  out: list[str] = []
  while len(out) < n and any(by_fam.values()):
    for f in OOD_FAMILIES:
      if by_fam.get(f) and len(out) < n: out.append(by_fam[f].pop(0))
  if len(out) < n:   # fall back to any valid cached kernel
    out += [k["kernel_hash"] for k in sorted(stage_kernels, key=lambda k: k["kernel_hash"])
            if k["kernel_hash"] not in out and cached.get(k["kernel_hash"], {}).get("valid")][:n - len(out)]
  return out

# ====================================================================================================== statistics (Gate D)
def _bootstrap_ci(logs: list[float], n_boot: int = N_BOOT, seed: int = 0) -> tuple[float, float]:
  n = len(logs)
  if n == 0: return float("nan"), float("nan")
  try:
    import numpy as np
    d = np.asarray(logs, np.float64); rng = np.random.default_rng(seed)
    means = np.empty(n_boot)
    for i in range(0, n_boot, 1000):   # chunked (bounded memory for 881 x 10k)
      m = min(1000, n_boot - i); means[i:i + m] = d[rng.integers(0, n, size=(m, n))].mean(1)
    lo, hi = np.percentile(means, [2.5, 97.5]); return float(lo), float(hi)
  except ImportError:
    rng = random.Random(seed); means = sorted(sum(logs[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    return means[int(0.025 * (n_boot - 1))], means[int(0.975 * (n_boot - 1))]

def _wilcoxon(logs: list[float]) -> dict:
  nz = [x for x in logs if abs(x) > 1e-12]
  if not nz: return {"statistic": None, "p": 1.0, "note": "all differences zero"}
  try:
    from scipy.stats import wilcoxon
    w = wilcoxon(logs, zero_method="wilcox", alternative="two-sided"); return {"statistic": float(w.statistic), "p": float(w.pvalue)}
  except Exception as e: return {"statistic": None, "p": None, "note": f"{type(e).__name__}: {e}"[:200]}

def geomean(xs: list[float]) -> float:
  return math.exp(sum(math.log(x) for x in xs) / len(xs)) if xs else float("nan")

def aggregate_perf(rows: list[dict], stage: str, n_expected: int | None = None, n_boot: int = N_BOOT, seed: int = 0,
                   min_geomean: float = MIN_GEOMEAN, family_floor: float = FAMILY_FLOOR, changed: set[str] | None = None) -> dict:
  """rows: {kernel_hash, model_family, base_us, patch_us[, valid]}. Speedup = base_us / patch_us (>1 = patch faster)."""
  ok = [r for r in rows if r.get("valid", True) and r.get("base_us") and r.get("patch_us") and r["base_us"] > 0 and r["patch_us"] > 0
        and math.isfinite(r["base_us"]) and math.isfinite(r["patch_us"])]
  ok_ids = {id(r) for r in ok}; bad = [r["kernel_hash"] for r in rows if id(r) not in ok_ids]
  for r in ok: r["speedup"] = r["base_us"] / r["patch_us"]
  sp = [r["speedup"] for r in ok]; logs = [math.log(s) for s in sp]
  lo, hi = _bootstrap_ci(logs, n_boot, seed)
  fam = {}
  for f in OOD_FAMILIES:
    fs = [r["speedup"] for r in ok if r["model_family"] == f]
    fl = [math.log(s) for s in fs]
    flo, fhi = _bootstrap_ci(fl, n_boot, seed) if fl else (float("nan"), float("nan"))
    fam[f] = {"n": len(fs), "geomean_speedup": geomean(fs), "ci95": [math.exp(flo), math.exp(fhi)] if fl else None,
              "frac_improved": sum(s > REGRESS_X for s in fs) / len(fs) if fs else None,
              "frac_regressed": sum(s < 1 / REGRESS_X for s in fs) / len(fs) if fs else None,
              "worst_speedup": min(fs) if fs else None}
  n = len(sp)
  agg = {"stage": stage, "n_kernels": n, "n_expected": n_expected if n_expected is not None else len(rows), "invalid_kernels": bad,
         "geomean_speedup": geomean(sp), "ci95": [math.exp(lo), math.exp(hi)] if n else None, "bootstrap_resamples": n_boot,
         "bootstrap_seed": seed, "wilcoxon": _wilcoxon(logs),
         "fast_1.05": sum(s >= 1.05 for s in sp) / n if n else None, "fast_1.25": sum(s >= 1.25 for s in sp) / n if n else None,
         "fast_1.5": sum(s >= 1.5 for s in sp) / n if n else None,
         "frac_improved": sum(s > REGRESS_X for s in sp) / n if n else None,
         "frac_regressed": sum(s < 1 / REGRESS_X for s in sp) / n if n else None,
         "per_family": fam,
         "n_changed_schedules": (len(changed & {r["kernel_hash"] for r in rows}) if changed is not None else None),
         "worst_10_regressions": [_slim(r) for r in sorted(ok, key=lambda r: r["speedup"])[:10]],
         "top_10_wins": [_slim(r) for r in sorted(ok, key=lambda r: -r["speedup"])[:10]],
         "criteria": {"min_geomean": min_geomean, "family_floor": family_floor, "ci_low_gt_1_required": stage == "full_ood"}}
  reasons = []
  exp_n = agg["n_expected"]
  if bad or n != exp_n: reasons.append(f"{len(bad)} invalid/missing kernels ({n}/{exp_n} valid): fail closed")
  if not n or not agg["geomean_speedup"] > min_geomean: reasons.append(f"geomean {agg['geomean_speedup']:.4f} <= {min_geomean}")
  if stage == "full_ood" and not (n and agg["ci95"][0] > 1.0): reasons.append(f"bootstrap CI low {agg['ci95'][0] if n else float('nan'):.4f} <= 1.000")
  for f, d in fam.items():
    if d["n"] == 0: reasons.append(f"family {f}: no kernels")
    elif not d["geomean_speedup"] >= family_floor: reasons.append(f"family {f} regression: geomean {d['geomean_speedup']:.4f} < {family_floor}")
  agg["fail_reasons"] = reasons; agg["passed"] = not reasons
  return agg

def _slim(r: dict) -> dict:
  return {k: r.get(k) for k in ("kernel_hash", "model_family", "base_us", "patch_us", "speedup", "base_opts", "patch_opts")}

def sentinel_check(cached: dict[str, dict], fresh: dict[str, dict], hashes: list[str]) -> dict:
  ratios = {}
  for h in hashes:
    c, f = cached.get(h), fresh.get(h)
    if not (c and f and c.get("valid") and f.get("valid")): ratios[h] = None; continue
    ratios[h] = f["us"] / c["us"]
  good = [v for v in ratios.values() if v]
  geo = geomean(good) if good else float("nan")
  ok = bool(hashes) and len(good) == len(hashes) and abs(geo - 1) <= SENTINEL_GEO_TOL and all(abs(v - 1) <= SENTINEL_KERNEL_TOL for v in good)
  return {"kernels": hashes, "ratios_fresh_over_cached": ratios, "geomean_ratio": geo, "geo_tol": SENTINEL_GEO_TOL,
          "kernel_tol": SENTINEL_KERNEL_TOL, "passed": ok}

# ====================================================================================================== Gate B/C evaluation
def compare_unit_results(base: dict, patch: dict) -> dict:
  """base/patch: {"modules": {mod: {"import_ok", "error"}}, "tests": {id: status}}. Regressions => fail."""
  regress, missing, imp_reg = [], [], []
  bt, pt = base.get("tests", {}), patch.get("tests", {})
  for tid, s in bt.items():
    if s in ("ok", "skip", "xfail"):
      if tid not in pt: missing.append(tid)
      elif pt[tid] not in ("ok", "skip", "xfail"): regress.append({"test": tid, "base": s, "patch": pt[tid]})
  new_fail = [{"test": t, "patch": s} for t, s in pt.items() if t not in bt and s in ("fail", "error", "xpass")]
  for m, d in base.get("modules", {}).items():
    if d.get("import_ok") and not patch.get("modules", {}).get(m, {}).get("import_ok"): imp_reg.append(m)
  n_ok = sum(s == "ok" for s in pt.values())
  unavailable = sorted(m for m, d in base.get("modules", {}).items() if not d.get("import_ok"))
  base_env_fail = sorted(t for t, s in bt.items() if s in ("fail", "error"))
  reasons = []
  if regress: reasons.append(f"{len(regress)} unit-test regressions")
  if missing: reasons.append(f"{len(missing)} tests missing on patch")
  if new_fail: reasons.append(f"{len(new_fail)} new failing tests on patch")
  if imp_reg: reasons.append(f"modules fail to import on patch: {imp_reg}")
  if n_ok < MIN_UNIT_OK: reasons.append(f"only {n_ok} tests passed on patch (< {MIN_UNIT_OK}): vacuous")
  if base.get("error") or patch.get("error"): reasons.append(f"helper error: {base.get('error') or patch.get('error')}")
  return {"passed": not reasons, "fail_reasons": reasons, "n_tests_patch": len(pt), "n_ok_patch": n_ok, "n_ok_base": sum(s == "ok" for s in bt.values()),
          "regressions": regress[:50], "missing": missing[:50], "new_failures": new_fail[:50], "import_regressions": imp_reg,
          "unavailable_modules_zero_ml_venv": unavailable, "base_environment_failures": base_env_fail[:50],
          "n_base_environment_failures": len(base_env_fail)}

def compare_replay(base: dict, patch: dict, stage_hashes: list[str], allow_lowering_change: bool = False) -> dict:
  """Process-replay audit. base/patch: {"kernels": {kh: {ok, deterministic, opts, heur_src_sha, noopt_src_sha, error}}}."""
  bk, pk = base.get("kernels", {}), patch.get("kernels", {})
  crashes, nondet, noopt_diff, lowering_diff, changed, missing, base_crash = [], [], [], [], [], [], []
  for kh, b in bk.items():
    p = pk.get(kh)
    if p is None: missing.append(kh); continue
    if not b.get("ok"): base_crash.append(kh)
    if not p.get("ok"):
      if b.get("ok"): crashes.append({"kernel_hash": kh, "error": p.get("error")})
      continue
    if not p.get("deterministic"): nondet.append(kh)
    if not b.get("ok"): continue
    if b["noopt_src_sha"] != p["noopt_src_sha"]: noopt_diff.append(kh)
    if b["opts"] != p["opts"]: changed.append(kh)
    elif b["heur_src_sha"] != p["heur_src_sha"]: lowering_diff.append(kh)
  st = set(stage_hashes)
  reasons = []
  if crashes: reasons.append(f"{len(crashes)} kernels crash under patched heuristic")
  if nondet: reasons.append(f"{len(nondet)} kernels non-deterministic")
  if noopt_diff: reasons.append(f"{len(noopt_diff)} noopt kernels render differently (lowering changed)")
  if lowering_diff and not allow_lowering_change: reasons.append(f"{len(lowering_diff)} unchanged-schedule kernels render differently")
  if missing: reasons.append(f"{len(missing)} kernels missing from patch replay")
  if not bk: reasons.append("empty replay")
  if base.get("error") or patch.get("error"): reasons.append(f"helper error: {base.get('error') or patch.get('error')}")
  return {"passed": not reasons, "fail_reasons": reasons, "n_kernels": len(bk), "n_changed_schedules_all": len(changed),
          "n_changed_schedules": len(st & set(changed)), "changed_stage_kernels": sorted(st & set(changed)),
          "crashes": crashes[:50], "nondeterministic": nondet[:50], "noopt_render_diff": noopt_diff[:50],
          "unchanged_schedule_render_diff": lowering_diff[:50], "allow_lowering_change": allow_lowering_change,
          "base_crashes_ignored": base_crash[:50], "n_base_crashes": len(base_crash), "missing": missing[:50]}

def evaluate_numerics(res: dict, stage_hashes: list[str], seeds=SEEDS) -> dict:
  ks = res.get("kernels", {})
  fails = [dict(kernel_hash=h, **{k: v for k, v in r.items() if k in ("reason", "failed_seeds", "max_err_5seed")})
           for h, r in ks.items() if not r.get("ok")]
  missing = [h for h in stage_hashes if h not in ks]
  bad_seeds = [h for h, r in ks.items() if r.get("ok") and sorted(r.get("seeds_ok", [])) != sorted(seeds)]
  reasons = []
  if fails: reasons.append(f"{len(fails)} kernel(s) failed the 5-seed noopt check")
  if missing: reasons.append(f"{len(missing)} stage kernels not checked")
  if bad_seeds: reasons.append(f"{len(bad_seeds)} kernels missing seeds")
  if res.get("error"): reasons.append(f"helper error: {res['error']}")
  errs = [r["max_err_5seed"] for r in ks.values() if r.get("max_err_5seed") is not None]
  return {"passed": not reasons, "fail_reasons": reasons, "seeds": list(seeds), "seed_rule": f"manual_seed(1234 + slot + {SEED_STRIDE}*seed)",
          "reference": "noopt", "n_kernels": len(ks), "n_expected": len(stage_hashes), "failures": fails[:50], "missing": missing[:50],
          "n_tc_used": sum(bool(r.get("tc_used")) for r in ks.values()), "max_err_overall": max(errs) if errs else None,
          "tolerance_rules": {"TOL": "tg_worker.TOL (f32/f64 1e-4/1e-3, f16/bf16 1e-2/1e-2; ints/bools exact)",
                              "TC_TOL": "tg_worker.TC_TOL (bf16 0.25/0.05, f16 0.05/0.02) only for TC schedules on bf16/f16 operands",
                              "nonfinite": "NaN/Inf positions must equal the noopt reference; poisoned outputs => unwritten fails"}}

# ====================================================================================================== helper launching
class Runner:
  def __init__(self, use_nix: bool = True, work_dir: Path | None = None):
    self.use_nix = use_nix; self.commands: list[dict] = []
    self.work = Path(work_dir) if work_dir else Path(tempfile.mkdtemp(prefix="verify_patch_", dir="/tmp"))
    self.work.mkdir(parents=True, exist_ok=True)
  def helper(self, tree: Path, mode: str, job: dict, dev: str, gpu: bool, tag: str) -> dict:
    job = dict(job, mode=mode, tree=str(Path(tree).resolve()), corpus=str(Path(job.get("corpus", "")).resolve()) if job.get("corpus") else None)
    jp, rp = self.work / f"{tag}.job.json", self.work / f"{tag}.result.json"
    atomic_write_json(jp, job)
    if rp.exists(): rp.unlink()
    pyc = self.work / f"pycache_{tag}"
    envs = [f"PYTHONPATH={Path(tree).resolve()}", f"PYTHONPYCACHEPREFIX={pyc}", "PYTHONDONTWRITEBYTECODE=1", "PYTHONNOUSERSITE=1", f"DEV={dev}"]
    cmd = ["env", *envs, str(TG_PY), str(Path(__file__).resolve()), "--helper", "--job", str(jp), "--result", str(rp)]
    if self.use_nix: cmd = ["nix", "develop", str(REPO), "--command"] + cmd
    env = dict(os.environ)
    if gpu: env.pop("CUDA_VISIBLE_DEVICES", None)     # the helper is the sole CUDA context (it holds GpuGuard)
    else: env["CUDA_VISIBLE_DEVICES"] = ""
    env.pop("PYTHONPATH", None)
    t0 = time.time(); rec = {"tag": tag, "mode": mode, "tree": str(tree), "dev": dev, "gpu": gpu, "cmd": shlex.join(cmd)}
    try:
      p = subprocess.run(cmd, cwd=str(Path(tree).resolve()), env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                         timeout=job.get("timeout_s", HELPER_TIMEOUT[mode]))
      rec.update(returncode=p.returncode, stderr_tail=p.stderr[-3000:])
    except subprocess.TimeoutExpired as e:
      rec.update(returncode=None, error="timeout", stderr_tail=(e.stderr or b"")[-3000:].decode(errors="replace") if isinstance(e.stderr, bytes) else str(e.stderr)[-3000:])
    rec["wall_s"] = round(time.time() - t0, 2); self.commands.append(rec)
    shutil.rmtree(pyc, ignore_errors=True)
    if rp.exists():
      out = json.loads(rp.read_text())
      if rec.get("returncode") not in (0,) and not out.get("error"): out["error"] = f"helper exit {rec.get('returncode')}"
      return out
    return {"error": f"helper produced no result (rc={rec.get('returncode')}, {rec.get('error', '')}): {rec.get('stderr_tail', '')[-800:]}"}

# ====================================================================================================== baseline cache
def cache_cfg_key(base_sha: str, repeats: int, warmup: int, backend: str = "cuda_nvrtc") -> str:
  return f"{base_sha}|{backend}|r{repeats}w{warmup}|l2scrub96MiB|allow_test_size=False"

def load_cache(path: Path) -> dict:
  try: c = json.loads(Path(path).read_text())
  except FileNotFoundError: c = {}
  c.setdefault("version", 1); c.setdefault("configs", {}); return c

def perf_rows_from(res: dict) -> dict[str, dict]:
  out = {}
  for h, r in res.get("kernels", {}).items():
    us = r.get("us")
    out[h] = {"us": us, "iqr": r.get("iqr"), "valid": bool(r.get("ok") and not r.get("drift_rejected") and us and us > 0 and math.isfinite(us)),
              "opts": r.get("opts"), "drift_gfx_pct": r.get("clock_drift_gfx_pct"), "gpu_uuid": res.get("gpu_uuid"),
              "measured_at": res.get("finished_at"), "reason": r.get("reason", "")}
  return out

# ====================================================================================================== controller
def _skip(reason: str) -> dict: return {"passed": False, "status": "not_run", "fail_reasons": [reason]}

def run_controller(args) -> dict:
  t_start = time.time()
  report: dict = {"tool": "src/eval/verify_patch.py", "worker": "5V", "version": 1, "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                  "argv": sys.argv, "stage": args.stage, "skip_gpu": args.skip_gpu, "patch_repo": str(args.patch_repo),
                  "base_repo": str(args.base_repo), "patch_accepted": False, "gates": {}, "fail_reasons": []}
  G = report["gates"]
  runner = Runner(use_nix=not args.no_nix, work_dir=args.work_dir)
  report["work_dir"] = str(runner.work)
  def done():
    report["commands"] = runner.commands
    for k in GATE_KEYS: G.setdefault(k, _skip("prior gate failed (short-circuit)"))
    report["outputs"] = {"out_json": str(args.out_json), "out_md": str(Path(args.out_json).with_suffix(".md"))}
    gpu_ok = not args.skip_gpu and not args.debug_limit
    report["patch_accepted"] = bool(gpu_ok and all(G[k].get("passed") is True for k in GATE_KEYS))
    if args.skip_gpu: report["fail_reasons"].append("--skip-gpu: Gates C/D not run -> cannot accept (fail closed)")
    if args.debug_limit: report["fail_reasons"].append("--debug-limit set: partial verification -> cannot accept")
    for k in GATE_KEYS:
      if G[k].get("passed") is not True: report["fail_reasons"].append(f"{k}: " + "; ".join(G[k].get("fail_reasons", []) or [G[k].get("status", "failed")]))
    report["wall_s"] = round(time.time() - t_start, 1); report["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    atomic_write_json(args.out_json, report)
    Path(args.out_json).with_suffix(".md").write_text(markdown_summary(report))
    if not args.keep_work: shutil.rmtree(runner.work, ignore_errors=True)
    return report
  sc = not args.no_short_circuit
  # ---------------------------------------------------------------- inputs
  try:
    pin = read_pin()
    splits = load_splits(args.splits)
    cidx = json.loads((args.corpus / "index.json").read_text())
    stage_k = select_stage_kernels(args.stage, splits, args.ood_bench, cidx)
  except Exception as e:
    report["fail_reasons"].append(f"input validation: {type(e).__name__}: {e}")
    G["diff"] = _skip(f"input validation failed: {e}"); return done()
  stage_h = [k["kernel_hash"] for k in stage_k]
  if args.debug_limit: stage_k, stage_h = stage_k[:args.debug_limit], stage_h[:args.debug_limit]
  fam_of = {k["kernel_hash"]: k["model_family"] for k in stage_k}
  report.update(pinned_sha=pin, splits_sha256_integrity=splits["sha256_integrity"], n_stage_kernels=len(stage_h),
                stage_families={f: sum(v == f for v in fam_of.values()) for f in OOD_FAMILIES}, stage_kernels_sha256=_sha(json.dumps(stage_h)),
                leakage_check={"n_train_val_in_stage": len(set(stage_h) & (set(splits["splits"]["train"]) | set(splits["splits"]["val"]))),
                               "all_in_test_ood": set(stage_h) <= set(splits["splits"]["test_ood"])})
  # ---------------------------------------------------------------- Gate A
  G["diff"] = audit_diff(args.patch_repo, pin, args.allow_codegen, args.corpus / "index.json", splits, base_repo=args.base_repo)
  report["patch_git_sha"] = G["diff"].get("patch_git_sha"); report["branch"] = G["diff"].get("patch_branch")
  if sc and not G["diff"]["passed"]: return done()
  # ---------------------------------------------------------------- Gate B
  rdev = "CPU" if args.skip_gpu else "CUDA"
  unit = {}
  for tree_name, tree in (("base", args.base_repo), ("patch", args.patch_repo)):
    r_null = runner.helper(tree, "unit", {"modules": UNIT_NULL}, "NULL", False, f"unit_null_{tree_name}")
    r_rt = runner.helper(tree, "unit", {"modules": UNIT_RUNTIME, "hold_guard": not args.skip_gpu, "lock_timeout": args.lock_timeout},
                         rdev, not args.skip_gpu, f"unit_rt_{tree_name}")
    unit[tree_name] = {"modules": {**r_null.get("modules", {}), **r_rt.get("modules", {})}, "tests": {**r_null.get("tests", {}), **r_rt.get("tests", {})},
                       "error": r_null.get("error") or r_rt.get("error"), "tinygrad_file": r_null.get("tinygrad_file")}
  ut = compare_unit_results(unit["base"], unit["patch"]); ut["runtime_dev"] = rdev
  replay_h = select_replay_kernels(args.stage, cidx, stage_k, args.replay_sample)
  if args.debug_limit: replay_h = replay_h[:args.debug_limit]
  rjob = {"corpus": str(args.corpus), "kernels": replay_h, "arch": args.arch}
  rb = runner.helper(args.base_repo, "replay", rjob, "CUDA", False, "replay_base")
  rp = runner.helper(args.patch_repo, "replay", rjob, "CUDA", False, "replay_patch")
  rep = compare_replay(rb, rp, stage_h, args.allow_lowering_change)
  G["unit_tests"] = {"passed": ut["passed"] and rep["passed"], "fail_reasons": ut["fail_reasons"] + rep["fail_reasons"],
                     "tinygrad_unit_tests": ut, "process_replay": rep, "n_replay_kernels": len(replay_h)}
  changed = set(rep["changed_stage_kernels"])
  report["n_changed_schedules"] = rep["n_changed_schedules"]
  if sc and not G["unit_tests"]["passed"]: return done()
  # ---------------------------------------------------------------- Gate C
  if args.skip_gpu:
    G["numerical_5seed"] = {"passed": False, "status": "skipped_gpu", "fail_reasons": ["--skip-gpu"]}
    if args.cpu_numerics_sample:   # informational CPU dry run (CPU renderer != CUDA schedules): exercises the Gate C code path
      sub = stage_h[:args.cpu_numerics_sample]
      r = runner.helper(args.patch_repo, "numerics", {"corpus": str(args.corpus), "kernels": sub, "seeds": list(SEEDS), "fail_fast": False}, "CPU", False, "numerics_cpu_dryrun")
      G["numerical_5seed"]["cpu_dry_run"] = evaluate_numerics(r, sub)
    G["ood_perf"] = {"passed": False, "status": "skipped_gpu", "fail_reasons": ["--skip-gpu"]}
    return done()
  num_h = sorted(changed) if (args.numerics_changed_only and not rep["unchanged_schedule_render_diff"] and not rep["noopt_render_diff"]) else stage_h
  r = runner.helper(args.patch_repo, "numerics", {"corpus": str(args.corpus), "kernels": num_h, "seeds": list(SEEDS),
                                                  "fail_fast": not args.no_fail_fast, "lock_timeout": args.lock_timeout}, "CUDA", True, "numerics_patch")
  G["numerical_5seed"] = evaluate_numerics(r, num_h)
  G["numerical_5seed"]["numerics_scope"] = "changed_only_proven_byte_identical_unchanged" if num_h is not stage_h else "all_stage_kernels"
  G["numerical_5seed"]["n_unchanged_proven_identical_by_gate_b"] = len(stage_h) - len(num_h)
  G["numerical_5seed"]["kernels"] = r.get("kernels", {})
  if sc and not G["numerical_5seed"]["passed"]: return done()
  # ---------------------------------------------------------------- Gate D
  G["ood_perf"] = gate_perf(args, runner, stage_k, fam_of, changed)
  return done()

def gate_perf(args, runner: Runner, stage_k: list[dict], fam_of: dict, changed: set[str]) -> dict:
  stage_h = [k["kernel_hash"] for k in stage_k]
  pj = {"corpus": str(args.corpus), "repeats": args.repeats, "warmup": args.warmup, "lock_timeout": args.lock_timeout,
        "max_attempts": 3, "drift_pct": DRIFT_PCT}
  cache = load_cache(args.baseline_cache); key = cache_cfg_key(PINNED_SHA, args.repeats, args.warmup)
  cfg = cache["configs"].setdefault(key, {"entries": {}})
  cached = {h: e for h, e in cfg["entries"].items() if e.get("valid")}
  missing = [h for h in stage_h if h not in cached]
  sentinels = pick_sentinels(stage_k, cached) if not missing or len(missing) < len(stage_h) else []
  out: dict = {"baseline_cache": str(args.baseline_cache), "cache_key": key, "n_cached_hits": len(stage_h) - len(missing),
               "n_baseline_timed": 0, "baseline_refreshed": False, "repeats": args.repeats, "warmup": args.warmup,
               "l2_scrub_bytes": 96 * 1024 * 1024, "allow_test_size": False, "drift_reject_pct": DRIFT_PCT}
  def time_base(hs, tag):
    r = runner.helper(args.base_repo, "perf", dict(pj, kernels=hs), "CUDA", True, tag)
    if r.get("error"): raise VerifyError(f"baseline perf helper: {r['error']}")
    return r, perf_rows_from(r)
  try:
    todo = list(dict.fromkeys(missing + sentinels))
    fresh_res, fresh = time_base(todo, "perf_base") if todo else ({}, {})
    out["n_baseline_timed"] = len(todo); gpu_uuid = fresh_res.get("gpu_uuid")
    if sentinels:
      out["sentinel_pre"] = sentinel_check(cached, fresh, sentinels)
      uu = {cached[h].get("gpu_uuid") for h in sentinels}
      if not out["sentinel_pre"]["passed"] or uu != {gpu_uuid}:
        out["baseline_refreshed"] = True; out["refresh_reason"] = "sentinel drift" if not out["sentinel_pre"]["passed"] else "gpu uuid changed"
        fresh_res, fresh = time_base(stage_h, "perf_base_refresh"); out["n_baseline_timed"] += len(stage_h); cached = {}
    for h, e in fresh.items():
      if h in missing or out["baseline_refreshed"] or h not in cfg["entries"]: cfg["entries"][h] = e
    if out["baseline_refreshed"]: cfg["entries"].update(fresh)
    cfg["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z"); atomic_write_json(args.baseline_cache, cache)
    base = {h: cfg["entries"].get(h) for h in stage_h}
    pr = runner.helper(args.patch_repo, "perf", dict(pj, kernels=stage_h), "CUDA", True, "perf_patch")
    if pr.get("error"): raise VerifyError(f"patch perf helper: {pr['error']}")
    patch = perf_rows_from(pr)
    out["gpu_uuid"] = pr.get("gpu_uuid"); out["guard_patch"] = pr.get("guard"); out["stabilization_patch"] = pr.get("stabilization")
    post = sentinels or pick_sentinels(stage_k, {h: e for h, e in base.items() if e})
    if post:
      _, fpost = time_base(post, "perf_base_sentinel_post")
      out["sentinel_post"] = sentinel_check({h: base[h] for h in post if base.get(h)}, fpost, post)
    rows = []
    for h in stage_h:
      b, p = base.get(h) or {}, patch.get(h) or {}
      rows.append({"kernel_hash": h, "model_family": fam_of[h], "base_us": b.get("us"), "patch_us": p.get("us"),
                   "valid": bool(b.get("valid") and p.get("valid") and b.get("gpu_uuid") == p.get("gpu_uuid")),
                   "base_opts": b.get("opts"), "patch_opts": p.get("opts")})
    agg = aggregate_perf(rows, args.stage, len(stage_h), changed=changed)
    out.update(agg)
    if "sentinel_post" in out and not out["sentinel_post"]["passed"]:
      out["fail_reasons"].append("post-patch baseline sentinel drift: session not stable"); out["passed"] = False
    out["per_kernel"] = rows
  except Exception as e:
    out.update(passed=False, fail_reasons=[f"{type(e).__name__}: {e}"[:500]])
  return out

def markdown_summary(rep: dict) -> str:
  G = rep["gates"]; L = [f"# Tier 2 patch verification — `{rep.get('branch')}` @ `{(rep.get('patch_git_sha') or '')[:12]}`", "",
       f"**patch_accepted: {'YES' if rep['patch_accepted'] else 'NO'}**  · stage `{rep['stage']}` · {rep.get('n_stage_kernels')} test_ood kernels"
       f" · skip_gpu={rep['skip_gpu']} · pinned `{PINNED_SHA[:12]}`", "", "| gate | passed | notes |", "|---|---|---|"]
  for k in GATE_KEYS:
    g = G.get(k, {}); L.append(f"| {k} | {'✅' if g.get('passed') else '❌'} | {'; '.join(g.get('fail_reasons', [])[:3]) or g.get('status', 'ok')} |")
  d = G.get("diff", {})
  L += ["", "## Diff", f"files: {[c['path'] for c in d.get('changed_files', [])]} · +{d.get('lines_added')} −{d.get('lines_deleted')} · "
        f"violations {len(d.get('violations', []))} · warnings {len(d.get('warnings', []))}"]
  for v in d.get("violations", [])[:15]: L.append(f"- ❌ `{v.get('rule')}` {v.get('file', '')}:{v.get('line', '')} `{v.get('text', '')[:100]}`")
  u = G.get("unit_tests", {})
  if "process_replay" in u:
    t, pr = u["tinygrad_unit_tests"], u["process_replay"]
    L += ["", "## Unit tests / process replay", f"tinygrad tests ok on patch: {t['n_ok_patch']} (base {t['n_ok_base']}), regressions {len(t['regressions'])}, "
          f"unavailable (numpy) modules: {len(t['unavailable_modules_zero_ml_venv'])}",
          f"replay kernels {pr['n_kernels']}: crashes {len(pr['crashes'])}, nondeterministic {len(pr['nondeterministic'])}, noopt diffs {len(pr['noopt_render_diff'])}, "
          f"n_changed_schedules (stage) {pr['n_changed_schedules']} / all {pr['n_changed_schedules_all']}"]
  n = G.get("numerical_5seed", {})
  if "n_kernels" in n: L += ["", "## Numerical (5 seeds vs noopt)", f"{n['n_kernels']}/{n['n_expected']} kernels, failures {len(n['failures'])}, TC kernels {n['n_tc_used']}, max err {n['max_err_overall']}"]
  p = G.get("ood_perf", {})
  if "geomean_speedup" in p:
    ci = p.get("ci95") or [float("nan")] * 2
    L += ["", "## OOD performance", f"geomean {p['geomean_speedup']:.4f}× (95% CI {ci[0]:.4f}–{ci[1]:.4f}), Wilcoxon p={p['wilcoxon'].get('p')}, "
          f"fast≥1.05 {p['fast_1.05']}, improved {p['frac_improved']}, regressed {p['frac_regressed']}, changed schedules {p.get('n_changed_schedules')}",
          "", "| family | n | geomean |", "|---|---|---|"] + [f"| {f} | {v['n']} | {v['geomean_speedup']:.4f} |" for f, v in p["per_family"].items()]
    L += ["", "worst regressions: " + ", ".join(f"{r['kernel_hash'][:10]}({r['model_family']}) {r['speedup']:.3f}×" for r in p["worst_10_regressions"][:10])]
    L += ["top wins: " + ", ".join(f"{r['kernel_hash'][:10]}({r['model_family']}) {r['speedup']:.3f}×" for r in p["top_10_wins"][:10])]
  L += ["", "## Fail reasons"] + [f"- {r}" for r in rep.get("fail_reasons", [])] + [""]
  return "\n".join(L)

# ====================================================================================================== helper (tinygrad venv)
def _helper_tgw(tree: str):
  sys.path.insert(0, str(ENVS)); sys.path.insert(0, str(JEPA_LAB))
  import tg_worker as W
  return W

def _assert_isolation(tree: str) -> str:
  import tinygrad
  f = Path(tinygrad.__file__).resolve()
  if Path(tree).resolve() not in f.parents: raise RuntimeError(f"tinygrad imported from {f}, expected under {tree}")
  if "torch" in sys.modules: raise RuntimeError("torch is loaded in the tinygrad helper (venv isolation violated)")
  return str(f)

class _Alarm(Exception): pass
def _on_alarm(signum, frame): raise _Alarm()

def _h_unit(job: dict) -> dict:
  import contextlib, importlib, unittest
  tests: dict[str, str] = {}; modules: dict[str, dict] = {}
  class R(unittest.TestResult):
    def addSuccess(s, t): tests[t.id()] = "ok"
    def addFailure(s, t, e): tests[t.id()] = "fail"
    def addError(s, t, e): tests[t.id()] = "error"
    def addSkip(s, t, r): tests[t.id()] = "skip"
    def addExpectedFailure(s, t, e): tests[t.id()] = "xfail"
    def addUnexpectedSuccess(s, t): tests[t.id()] = "xpass"
    def addSubTest(s, t, sub, e):
      if e is not None: tests[sub.id()] = "fail" if issubclass(e[0], t.failureException) else "error"
  guard = None
  if job.get("hold_guard"):
    sys.path.insert(0, str(JEPA_LAB)); from scripts.gpu_guard import GpuGuard
    guard = GpuGuard(timeout_s=job.get("lock_timeout", 120), max_drift_pct=1e9); guard.__enter__()
  tf = _assert_isolation(job["tree"])
  try:
    for m in job["modules"]:
      t0 = time.time()
      try:
        with contextlib.redirect_stdout(sys.stderr): mod = importlib.import_module(m)
      except BaseException as e:
        modules[m] = {"import_ok": False, "error": f"{type(e).__name__}: {e}"[:300]}; continue
      suite = unittest.defaultTestLoader.loadTestsFromModule(mod); n0 = len(tests)
      with contextlib.redirect_stdout(sys.stderr): suite.run(R())
      modules[m] = {"import_ok": True, "n_tests": len(tests) - n0, "wall_s": round(time.time() - t0, 2)}
  finally:
    if guard is not None: guard.__exit__(None, None, None)
  _assert_isolation(job["tree"])
  return {"modules": modules, "tests": tests, "tinygrad_file": tf, "dev": os.environ.get("DEV")}

def _h_replay(job: dict) -> dict:
  import signal
  W = _helper_tgw(job["tree"]); W._setup_env("cuda", True)       # env before tinygrad import; DEV=CUDA but device never opened
  from tinygrad.helpers import Target
  from tinygrad.renderer.cstyle import CUDARenderer
  from tinygrad.codegen.opt.heuristic import hand_coded_optimizations
  from tinygrad.codegen.opt import OptOps
  tf = _assert_isolation(job["tree"])
  ren = CUDARenderer(Target(device="CUDA", arch=job.get("arch", "sm_120")))
  corpus = Path(job["corpus"]); idx = {k["kernel_hash"]: k for k in W.load_corpus(corpus, None, set())}
  out = {}; signal.signal(signal.SIGALRM, _on_alarm)
  for i, kh in enumerate(job["kernels"]):
    rec: dict = {"ok": False}
    try:
      signal.alarm(int(job.get("kernel_timeout_s", 120)))
      ast = pickle.loads((corpus / idx[kh]["ast_file"]).read_bytes())
      base = W.base_scheduler(W.preopt_sink(ast, ren), ren)
      h1, h2 = hand_coded_optimizations(base.copy()), hand_coded_optimizations(base.copy())
      o1, o2 = [W.opt_to_replay(o) for o in h1.applied_opts], [W.opt_to_replay(o) for o in h2.applied_opts]
      p1, p2, pn = W.compile_sched(h1), W.compile_sched(h2), W.compile_sched(base.copy())
      s1, s2 = p1.src[2].arg, p2.src[2].arg
      rec = {"ok": True, "opts": o1, "deterministic": o1 == o2 and s1 == s2, "heur_src_sha": _sha(s1), "noopt_src_sha": _sha(pn.src[2].arg),
             "tc_used": any(o.op is OptOps.TC for o in h1.applied_opts), "n_opts": len(o1)}
    except _Alarm: rec = {"ok": False, "error": "timeout"}
    except Exception as e: rec = {"ok": False, "error": f"{type(e).__name__}: {e}"[:300]}
    finally: signal.alarm(0)
    out[kh] = rec
    if i % 100 == 0: print(json.dumps({"replay_progress": i, "n": len(job["kernels"])}), file=sys.stderr, flush=True)
  _assert_isolation(job["tree"])
  return {"kernels": out, "tinygrad_file": tf, "renderer": f"CUDARenderer({job.get('arch', 'sm_120')}) offline"}

def _h_numerics(job: dict) -> dict:
  W = _helper_tgw(job["tree"]); dev_name = os.environ.get("DEV", "CUDA").split(":")[0]
  W._setup_env("cuda", True); os.environ["DEV"] = dev_name if dev_name != "CUDA" else os.environ["DEV"]
  guard = None
  if dev_name == "CUDA":
    sys.path.insert(0, str(JEPA_LAB)); from scripts.gpu_guard import GpuGuard
    guard = GpuGuard(timeout_s=job.get("lock_timeout", 120), max_drift_pct=1e9); guard.__enter__()
  try:
    from tinygrad import Device
    tf = _assert_isolation(job["tree"])
    dev = Device[dev_name]; corpus = Path(job["corpus"]); idx = {k["kernel_hash"]: k for k in W.load_corpus(corpus, None, set())}
    out = {}
    for kh in job["kernels"]:
      try: rec = _num_kernel(W, dev, pickle.loads((corpus / idx[kh]["ast_file"]).read_bytes()), job["seeds"])
      except Exception as e: rec = {"ok": False, "reason": f"exception:{type(e).__name__}: {e}"[:300]}
      out[kh] = rec
      if not rec["ok"] and job.get("fail_fast", True): break
    _assert_isolation(job["tree"])
    return {"kernels": out, "tinygrad_file": tf, "device": dev_name, "renderer": type(dev.renderer).__name__,
            "guard": guard.report if guard else None}
  finally:
    if guard is not None: guard.__exit__(None, None, None)

def _num_kernel(W, dev, ast, seeds) -> dict:
  """Patched hand_coded_optimizations vs noopt on `seeds`; tg_worker buffer init / poisoning / compare / TOL / TC_TOL."""
  from tinygrad import Tensor, dtypes
  from tinygrad.device import Buffer
  from tinygrad.dtype import AddrSpace
  from tinygrad.helpers import Context
  from tinygrad.uop.ops import Ops, UOp
  from tinygrad.codegen.opt import OptOps
  from tinygrad.codegen.opt.heuristic import hand_coded_optimizations
  ren = dev.renderer
  base = W.base_scheduler(W.preopt_sink(ast, ren), ren)
  var_vals = {p.expr: int(p.vmax + p.vmin) // 2 for p in base.ast.variables()}
  params = {p.arg.slot: p for p in base.ast.backward_slice if p.op is Ops.PARAM and p.arg.slot >= 0}
  args = [UOp.const(0, dtypes.int)] * (max(params, default=-1) + 1)
  for i, p in params.items():
    args[i] = UOp.const(var_vals[p.expr], p.dtype) if p.addrspace is AddrSpace.ALU else UOp.new_buffer(dev.device, p.max_numel(), p.dtype)
  heur = hand_coded_optimizations(base.copy())
  tc_used = any(o.op is OptOps.TC for o in heur.applied_opts)
  hprg, nprg = W.compile_sched(heur), W.compile_sched(base.copy())
  assert not base.applied_opts
  outs, ins = sorted(nprg.arg.outs), list(nprg.arg.ins)
  dt_of = lambda i: params[i].dtype.base if hasattr(params[i].dtype, "base") else params[i].dtype
  rec: dict = {"ok": False, "tc_used": tc_used, "opts": [W.opt_to_replay(o) for o in heur.applied_opts],
               "out_dtypes": [dt_of(i).name for i in outs], "out_shapes": [int(params[i].max_numel()) for i in outs], "seeds_ok": [],
               "failed_seeds": [], "max_err_5seed": 0.0}
  if sorted(hprg.arg.outs) != outs: rec["reason"] = "output_slots_differ"; return rec
  sig = lambda prg: {p.arg.slot: str(p.dtype) for p in prg.kernel_params if p.addrspace is not AddrSpace.ALU}
  hs, ns = sig(hprg), sig(nprg)
  if any(hs.get(i) != ns.get(i) for i in outs) or set(hs) != set(ns):
    rec.update(reason="output_dtype_or_shape_differs", heur_sig={str(k): v for k, v in hs.items()}, noopt_sig={str(k): v for k, v in ns.items()}); return rec
  pdt = {dt_of(i).name for i in params if params[i].addrspace is not AddrSpace.ALU}
  half_kind = "bf16" if "bf16" in pdt else ("f16" if "f16" in pdt else None)
  tt = W.TC_TOL[half_kind] if tc_used and half_kind else None
  atol = rtol = None
  for i in outs:
    t = W._tol(dt_of(i), tt); dt = dt_of(i)
    if t is None or (dt.fmt is None and dt.name not in ("bf16", "bfloat16")): continue
    atol = t[0] if atol is None else max(atol, t[0]); rtol = t[1] if rtol is None else max(rtol, t[1])
  rec.update(atol=atol, rtol=rtol, tc_tol=list(tt) if tt else None, half_kind=half_kind)
  def run(prg):
    lin = W.GpuTimer.link(None, prg, args); W.GpuTimer.run(None, lin, var_vals); dev.synchronize()
  for seed in seeds:
    init = {}
    for i, p in params.items():
      if p.addrspace is AddrSpace.ALU: continue
      n = p.max_numel(); dt = dt_of(i)
      with Context(BEAM=0, DEBUG=0):
        Tensor.manual_seed(1234 + i + SEED_STRIDE * seed)
        if dtypes.is_float(dt): t = (Tensor.rand(n, device=dev.device) * 2 - 1).cast(dt)
        elif dt == dtypes.bool: t = Tensor.rand(n, device=dev.device) < 0.5
        else: t = Tensor.randint(n, low=0, high=4, device=dev.device).cast(dt)
        t = t.contiguous().realize()
      src = t.uop.base.buffer; keep = Buffer(dev.device, src.nbytes).ensure_allocated(); keep.copy_from(src); init[i] = keep
    def restore():
      for i, b in init.items():
        dst = args[i].buffer.ensure_allocated()
        if i in outs and i not in ins: dst.copy_from(Buffer("PYTHON", dst.nbytes, initial_value=b"\xff" * dst.nbytes))
        else: dst.copy_from(b)
      dev.synchronize()
    restore(); run(nprg)
    ref = {i: bytes(args[i].buffer.as_memoryview()) for i in outs}
    if any(ref[i] == b"\xff" * len(ref[i]) for i in outs): rec.update(reason=f"noopt_reference_unwritten(seed={seed})"); rec["failed_seeds"].append(seed); return rec
    if seed == seeds[0]:
      rec["ref_nonfinite"] = 0
      for i in outs:
        dt = dt_of(i)
        if dtypes.is_float(dt) and (dt.fmt is not None or dt.name in ("bf16", "bfloat16")) and len(ref[i]) <= (64 << 20):
          rec["ref_nonfinite"] += sum(1 for v in W.decode_values(memoryview(ref[i]), dt) if not math.isfinite(v))
    restore(); run(hprg)
    ok_s, err_s = True, 0.0
    for i in outs:
      o, e = W.compare(memoryview(ref[i]), args[i].buffer.as_memoryview(), dt_of(i), tt); ok_s &= o; err_s = max(err_s, e)
    rec["max_err_5seed"] = max(rec["max_err_5seed"], err_s)
    if ok_s: rec["seeds_ok"].append(seed)
    else:
      rec["failed_seeds"].append(seed); rec["reason"] = f"numerical_mismatch(seed={seed}, err={err_s})"; return rec
    del init
  rec["ok"] = sorted(rec["seeds_ok"]) == sorted(seeds)
  return rec

def _h_perf(job: dict) -> dict:
  W = _helper_tgw(job["tree"]); W._setup_env("cuda", True)
  from scripts.gpu_guard import GpuGuard
  g = GpuGuard(timeout_s=job.get("lock_timeout", 120)); g.__enter__()
  out: dict = {"kernels": {}}; timer = None
  with W._Held(g):
    tf = _assert_isolation(job["tree"])
    timer = W.GpuTimer("CUDA", job["repeats"], job["warmup"]); spec, info = W.gpu_spec("CUDA")
    out.update(tinygrad_file=tf, gpu_uuid=info["uuid"], gpu_info=info, stabilization=timer.stabilize(), l2_scrub_bytes=timer.scrub_bytes,
               allow_test_size=False, repeats=job["repeats"], warmup=job["warmup"], started_at=time.strftime("%Y-%m-%dT%H:%M:%S%z"))
    corpus = Path(job["corpus"]); idx = {k["kernel_hash"]: k for k in W.load_corpus(corpus, None, set())}
    for kh in job["kernels"]:
      rec: dict = {"ok": False}
      try:
        kb = W.KernelBench(timer, pickle.loads((corpus / idx[kh]["ast_file"]).read_bytes()))
        hist = []
        for attempt in range(job.get("max_attempts", 3)):
          cw = W.ClockWindow(g, timer); cw.begin(); r = kb.check_and_time(kb.heur_prg, kb.heur_tc); cw.end()
          d_gfx, d_mem, tmax, gmed = cw.drift(); hist.append(round(d_gfx, 3))
          rej = d_gfx > job["drift_pct"] or d_mem > job["drift_pct"] or tmax > 80.0
          if not rej: break
          timer.warm_gpu(0.3)
        rec = {"ok": bool(r["ok"]), "us": r["median"], "iqr": r["iqr"], "cv": r["cv"], "times": r["times"], "num_err": r["err"],
               "tc_used": kb.heur_tc, "opts": [W.opt_to_replay(o) for o in kb.heur.applied_opts], "clock_drift_gfx_pct": d_gfx,
               "clock_drift_mem_pct": d_mem, "max_temp_c": tmax, "gpu_clock_mhz": gmed, "drift_rejected": rej, "attempts": attempt + 1,
               "drift_history_pct": hist, "reason": "" if r["ok"] else "numerical_mismatch"}
        del kb
      except Exception as e: rec = {"ok": False, "reason": f"{type(e).__name__}: {e}"[:300]}
      out["kernels"][kh] = rec
  out["guard"] = {k: g.report.get(k) for k in ("graphics_clock_drift_pct", "memory_clock_drift_pct", "max_temp_c", "problems", "ok")}
  if timer is not None: out["gate_timeouts"] = timer.gate_timeouts; out["l2_scrubs"] = timer.scrub_count
  out["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
  if False: out["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
  _assert_isolation(job["tree"])
  return out

def helper_main(job_path: Path, result_path: Path) -> int:
  job = json.loads(Path(job_path).read_text()); t0 = time.time()
  try: res = {"unit": _h_unit, "replay": _h_replay, "numerics": _h_numerics, "perf": _h_perf}[job["mode"]](job); rc = 0
  except BaseException as e:
    import traceback
    res = {"error": f"{type(e).__name__}: {e}"[:1000], "traceback": traceback.format_exc()[-3000:]}; rc = 2
  res.update(mode=job["mode"], tree=job["tree"], helper_wall_s=round(time.time() - t0, 2), python=sys.executable, torch_loaded="torch" in sys.modules)
  atomic_write_json(result_path, res)
  return rc

# ====================================================================================================== CLI
def build_parser() -> argparse.ArgumentParser:
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument("--helper", action="store_true", help="internal: tinygrad-side helper (tinygrad-target/.venv via nix develop)")
  ap.add_argument("--job", type=Path); ap.add_argument("--result", type=Path)
  ap.add_argument("--patch-repo", type=Path); ap.add_argument("--base-repo", type=Path, default=REPO / "tinygrad-target")
  ap.add_argument("--corpus", type=Path, default=JEPA_LAB / "data" / "phase1_corpus")
  ap.add_argument("--splits", type=Path, default=JEPA_LAB / "data" / "splits.json")
  ap.add_argument("--ood-bench", type=Path, default=DEFAULT_OOD_BENCH, help="screen60 kernel list (must be a subset of test_ood)")
  ap.add_argument("--stage", choices=["screen60", "full_ood"], default="screen60")
  ap.add_argument("--baseline-cache", type=Path, default=JEPA_LAB / "runs" / "tier2" / "baseline_heur_cache.json")
  ap.add_argument("--out-json", type=Path)
  ap.add_argument("--skip-gpu", action="store_true", help="CPU-only: Gate A + B (DEV=NULL/CPU tests, offline replay); never accepts")
  ap.add_argument("--allow-codegen", action="store_true", help="widen the scope allowlist to tinygrad/codegen/ (justified patches only)")
  ap.add_argument("--allow-lowering-change", action="store_true", help="do not fail Gate B when unchanged schedules render differently")
  ap.add_argument("--replay-sample", type=int, default=240, help="screen60: extra deterministic corpus sample for Gate B replay")
  ap.add_argument("--arch", default="sm_120")
  ap.add_argument("--repeats", type=int, default=7); ap.add_argument("--warmup", type=int, default=2)
  ap.add_argument("--lock-timeout", type=float, default=600)
  ap.add_argument("--cpu-numerics-sample", type=int, default=0, help="--skip-gpu: informational Gate C dry run on DEV=CPU")
  ap.add_argument("--debug-limit", type=int, default=0, help="truncate kernel lists (testing only; forces patch_accepted=false)")
  ap.add_argument("--no-short-circuit", action="store_true"); ap.add_argument("--no-fail-fast", action="store_true")
  ap.add_argument("--numerics-changed-only", action="store_true", help="Gate C on 100%% of Gate-B changed_stage_kernels (when unchanged kernels are proven byte-identical)")
  ap.add_argument("--no-nix", action="store_true"); ap.add_argument("--work-dir", type=Path); ap.add_argument("--keep-work", action="store_true")
  return ap

def main(argv=None) -> int:
  ap = build_parser(); args = ap.parse_args(argv)
  if args.helper:
    if not args.job or not args.result: ap.error("--helper needs --job and --result")
    return helper_main(args.job, args.result)
  if "torch" in sys.modules: raise SystemExit("controller must not import torch")
  if not args.patch_repo or not args.out_json: ap.error("--patch-repo and --out-json are required")
  rep = run_controller(args)
  print(json.dumps({"patch_accepted": rep["patch_accepted"], "out_json": str(args.out_json),
                    "gates": {k: rep["gates"][k].get("passed") for k in GATE_KEYS}, "fail_reasons": rep["fail_reasons"][:8]}, indent=1))
  return 0 if rep["patch_accepted"] else 1

if __name__ == "__main__":
  sys.exit(main())
