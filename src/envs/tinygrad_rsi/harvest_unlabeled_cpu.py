#!/usr/bin/env python3
"""Track C (Worker 6C): CPU-only, compile-free unlabeled (G_t, a_t, G_{t+1}) trajectory generator -> Lance.

Two-process isolation (AGENTS.md: never mix venvs):
  * orchestrator  (src/.venv: pyarrow + lance)   -- selects allowed kernels, spawns the worker, streams JSONL -> Lance
  * --role worker (tinygrad-target/.venv: stdlib + tinygrad ONLY, via `nix develop --command`) -- N multiprocessing CPU workers
    expand multi-step schedule trajectories with tinygrad's Scheduler + `get_kernel_actions` (4-op grammar TC/SPLIT/PADTO/SWAP).
Nothing is compiled, nothing is timed, no GPU is touched: DEV=NULL, CUDA_VISIBLE_DEVICES="", the renderer is a bare
CUDARenderer(sm_120) object (exactly the renderer the labeled harvest featurizes with) used only by the Scheduler.

Trajectories (per kernel, deterministic RNG seeded by kernel_hash + --seed): from the step-0 root schedule (same
preopt_sink -> Scheduler -> convert_weak_to_global path as tg_worker.py), depth d records up to widths[d] op-stratified random
children of each frontier state, then expands beams[d] op-diverse random children -> depth 1..4 chains whose applied_opts_json
prefixes link exactly like the labeled traces (TraceStore.build_chains / ChainDataset(root_only=True) work unchanged).

Leakage guard (asserted in the orchestrator AND the worker): only kernels whose kernel_hash is in splits.json `train` (Phase-1
corpora) or whose family is an unlabeled-pretraining family (Track C corpus) are used; anything in splits val/test_ood or of
family llama/whisper/moe_synth/vit/mamba_ssm is rejected. Rows carry valid=False, log_speedup=NULL (ZERO runtime labels).

  src/.venv/bin/python src/envs/tinygrad_rsi/harvest_unlabeled_cpu.py \
      --corpus src/data/phase1_corpus --corpus src/data/track_c_pretrain_corpus \
      --out src/data/unlabeled_traces.lance --workers 12
"""
from __future__ import annotations

import argparse, base64, hashlib, json, math, os, pickle, random, subprocess, sys, tempfile, time, uuid
from pathlib import Path

HERE = Path(__file__).resolve().parent
JEPA_LAB = HERE.parents[1]; REPO = JEPA_LAB.parent
sys.path.insert(0, str(HERE))

EXCLUDED_FAMILIES = ("llama", "whisper", "moe_synth", "vit", "mamba_ssm")
PRETRAIN_FAMILIES = ("convnext", "unet", "dit", "gqa_mla", "depthwise_mobilenet")
TRAIN_FAMILIES = ("resnet", "gpt2", "qwen")
SOURCE_TAG = "unlabeled_cpu_v1"
# RTX 5060 Ti spec vector (lance_schema.GPU_SPEC_FIELDS) used by the labeled traces; overridden from --gpu-spec-from if available
DEFAULT_GPU_SPEC = [36.0, 32.0, 448.032, 115.0157, 28.7539, 100.0, 15.5287, 12.0]


# ======================================================================================================================
# worker role (tinygrad venv)

def opt_to_replay(opt) -> list:
  def enc(a):
    if isinstance(a, tuple): return {"t": [enc(x) for x in a]}
    if hasattr(a, "name") and type(a).__name__ == "AxisType": return {"ax": a.name}
    return a
  return [opt.op.name, opt.axis, enc(opt.arg)]


def encode_opts_list(opts, base) -> list[dict]:
  import canonicalize as C
  out, s = [], base.copy()
  for o in opts:
    d = C.encode_opt_action(o, s); d["replay"] = opt_to_replay(o); out.append(d)
    try: s.apply_opt(o)
    except Exception: pass
  return out


class _Cap(Exception): pass


def preopt_sink(ast, ren):
  """The sink exactly as tinygrad's apply_opts (hence beam search / tg_worker) receives it."""
  import tinygrad.codegen as cg
  orig = cg.apply_opts
  def fake(sink, ren, beam=0): raise _Cap(sink)
  cg.apply_opts = fake
  try: cg.full_rewrite_to_sink(ast, ren, optimize=True)
  except _Cap as e: return e.args[0]
  finally: cg.apply_opts = orig
  raise RuntimeError("apply_opts not reached")


_W: dict = {}

def _init_worker(arch: str):
  from tinygrad.helpers import Target
  from tinygrad.renderer.cstyle import CUDARenderer
  _W["ren"] = CUDARenderer(Target(device="CUDA", arch=arch))


def _stratified(children: list, k: int, rng: random.Random) -> list:
  """Up to k children, round-robin over op types (TC/SPLIT/PADTO/SWAP) so rare ops are not drowned out by SPLITs."""
  by: dict[str, list] = {}
  for c in children: by.setdefault(c.applied_opts[-1].op.name, []).append(c)
  for v in by.values(): rng.shuffle(v)
  ops = sorted(by); rng.shuffle(ops); out = []
  while len(out) < k and any(by[o] for o in ops):
    for o in ops:
      if by[o] and len(out) < k: out.append(by[o].pop())
  return out


def expand_kernel(task) -> dict:
  """task = (kernel record, corpus dir, widths, beams, seed) -> {"rows": [...], "done": {...}}."""
  import canonicalize as C
  from tinygrad.codegen.opt.postrange import Scheduler
  from tinygrad.codegen.opt.search import get_kernel_actions
  k, corpus, widths, beams, seed = task
  t0 = time.perf_counter(); ren = _W["ren"]; kh = k["kernel_hash"]; fam = k.get("model_family", "")
  if fam in EXCLUDED_FAMILIES: return {"rows": [], "done": {"kernel_hash": kh, "error": f"excluded_family:{fam}"}}
  try:
    ast = pickle.loads((Path(corpus) / k["ast_file"]).read_bytes())
    base = Scheduler(preopt_sink(ast, ren), ren); base.convert_weak_to_global()
  except Exception as e:
    return {"rows": [], "done": {"kernel_hash": kh, "error": f"base:{type(e).__name__}:{str(e)[:160]}"}}
  rng = random.Random(int(hashlib.sha256(f"{kh}:{seed}".encode()).hexdigest()[:12], 16))
  rows, frontier, n_actions, ops = [], [base], 0, {}
  gcache: dict[int, bytes] = {}
  def ser(s):
    key = id(s)
    if key not in gcache: gcache[key] = C.serialize_graph(s)
    return gcache[key]
  for step, width in enumerate(widths):
    recorded = []
    for parent in frontier:
      try: kids = list(get_kernel_actions(parent, include_0=False).values())
      except Exception: kids = []
      n_actions += len(kids)
      g_t = ser(parent)
      for s2 in _stratified(kids, width, rng):
        try:
          g_t1 = ser(s2); a = s2.applied_opts[-1]
          act = C.encode_opt_action(a, parent)
        except Exception: continue
        ops[act["op_name"]] = ops.get(act["op_name"], 0) + 1
        rows.append({"transition_id": str(uuid.uuid5(uuid.NAMESPACE_URL, f"{kh}:{seed}:{json.dumps([opt_to_replay(o) for o in s2.applied_opts])}")),
                     "kernel_hash": kh, "model_family": fam, "step": step,
                     "uop_graph_t": base64.b64encode(g_t).decode(), "uop_graph_t1": base64.b64encode(g_t1).decode(),
                     "opt_action": act, "applied_opts_json": json.dumps(encode_opts_list(s2.applied_opts, base))})
        recorded.append(s2)
    if step + 1 >= len(widths) or not recorded: break
    nb = beams[min(step, len(beams) - 1)]
    frontier = _stratified(recorded, nb, rng)
  return {"rows": rows, "done": {"kernel_hash": kh, "model_family": fam, "n_transitions": len(rows), "n_actions_seen": n_actions,
                                 "max_step": max((r["step"] for r in rows), default=-1), "ops": ops, "wall_s": time.perf_counter() - t0}}


def worker_main(args) -> int:
  os.environ["CUDA_VISIBLE_DEVICES"] = ""; os.environ["DEV"] = "NULL"; os.environ["BEAM_PADTO"] = "1" if args.padto else "0"
  import multiprocessing as mp
  allowed = json.loads(Path(args.allowed).read_text())     # [[corpus_dir, kernel_record], ...]
  for corpus, k in allowed:
    if k.get("model_family") in EXCLUDED_FAMILIES: raise SystemExit(f"leakage guard: excluded family {k.get('model_family')}")
  widths = [int(x) for x in args.widths.split(",")]; beams = [int(x) for x in args.beams.split(",")]
  tasks = [(k, corpus, widths, beams, args.seed) for corpus, k in allowed]
  out = sys.stdout
  def emit(r): out.write(json.dumps(r) + "\n"); out.flush()
  emit({"type": "start", "kernels": len(tasks), "workers": args.workers, "dev": os.environ.get("DEV"),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"), "widths": widths, "beams": beams})
  ctx = mp.get_context("spawn")
  n = 0
  if args.workers <= 1:
    _init_worker(args.arch); it = map(expand_kernel, tasks)
    pool = None
  else:
    pool = ctx.Pool(args.workers, initializer=_init_worker, initargs=(args.arch,), maxtasksperchild=64)
    it = pool.imap_unordered(expand_kernel, tasks, chunksize=1)
  for res in it:
    for r in res["rows"]: emit({"type": "transition", **r})
    emit({"type": "kernel_done", **res["done"]}); n += 1
  if pool is not None: pool.close(); pool.join()
  from tinygrad import Device
  emit({"type": "summary", "kernels_done": n, "opened_devices": sorted(Device._opened_devices),
        "cuda_device_opened": any(d.split(":")[0] in ("CUDA", "NV") for d in Device._opened_devices)})
  return 0


# ======================================================================================================================
# orchestrator role (src venv)

def unlabeled_schema():
  import pyarrow as pa
  from lance_schema import OPT_ACTION_TYPE
  return pa.schema([("transition_id", pa.string()), ("kernel_hash", pa.string()), ("model_family", pa.string()),
                    ("backend_mode", pa.string()), ("gpu_id", pa.string()), ("gpu_spec", pa.list_(pa.float32(), 8)),
                    ("step", pa.int32()), ("uop_graph_t", pa.binary()), ("uop_graph_t1", pa.binary()), ("opt_action", OPT_ACTION_TYPE),
                    ("applied_opts_json", pa.string()), ("valid", pa.bool_()), ("log_speedup", pa.float32()),
                    ("labeled", pa.bool_()), ("source", pa.string())])


def select_kernels(corpora: list[Path], splits_path: Path, max_kernels: int = 0, per_family_max: int = 0) -> tuple[list, dict]:
  """-> ([(corpus, kernel_record)], stats). Phase-1 style corpora: only splits.json TRAIN kernels. Track-C pretrain corpus:
  only PRETRAIN_FAMILIES. Hard-asserts no val/test_ood hash and no excluded family survives."""
  sp = json.loads(Path(splits_path).read_text())
  sets = {s: {x["kernel_hash"] if isinstance(x, dict) else str(x) for x in v} for s, v in sp["splits"].items()}
  heldout = sets.get("val", set()) | sets.get("test_ood", set())
  out, seen, stats = [], set(), {"rejected": {}, "per_family": {}}
  def rej(why): stats["rejected"][why] = stats["rejected"].get(why, 0) + 1
  for corpus in corpora:
    idx = json.loads((Path(corpus) / "index.json").read_text())
    per_fam = {}
    for k in idx["kernels"]:
      h, fam = k["kernel_hash"], k.get("model_family", "")
      if fam in EXCLUDED_FAMILIES: rej(f"excluded_family:{fam}"); continue
      if h in heldout: rej("splits_val_or_test_ood"); continue
      if fam in TRAIN_FAMILIES and h not in sets.get("train", set()): rej("not_in_splits_train"); continue
      if fam not in TRAIN_FAMILIES and fam not in PRETRAIN_FAMILIES: rej(f"unknown_family:{fam}"); continue
      if h in seen: rej("duplicate"); continue
      if per_family_max and per_fam.get(fam, 0) >= per_family_max: rej("per_family_cap"); continue
      per_fam[fam] = per_fam.get(fam, 0) + 1; seen.add(h); out.append((str(Path(corpus).resolve()), k))
  if max_kernels:
    rng = random.Random(0); rng.shuffle(out); out = sorted(out[:max_kernels], key=lambda x: (x[1].get("model_family", ""), x[1]["kernel_hash"]))
  for _, k in out: stats["per_family"][k.get("model_family", "")] = stats["per_family"].get(k.get("model_family", ""), 0) + 1
  assert not ({k["kernel_hash"] for _, k in out} & heldout), "leakage: val/test_ood kernel selected"
  assert not any(k.get("model_family") in EXCLUDED_FAMILIES for _, k in out), "leakage: excluded family selected"
  stats["selected"] = len(out)
  return out, stats


def gpu_spec_from(uri: Path | None) -> tuple[list[float], str]:
  if uri and Path(uri).is_dir():
    try:
      import lance
      r = lance.dataset(str(uri)).to_table(columns=["gpu_spec", "gpu_id"], limit=1).to_pylist()
      if r: return [float(x) for x in r[0]["gpu_spec"]], str(r[0]["gpu_id"])
    except Exception: pass
  return list(DEFAULT_GPU_SPEC), "rtx5060ti_spec_only"


def worker_cmd(args, allowed_file: Path) -> list[str]:
  py = str(REPO / "tinygrad-target" / ".venv" / "bin" / "python") if not args.tg_python else args.tg_python
  cmd = [py, str(Path(__file__).resolve()), "--role", "worker", "--allowed", str(allowed_file), "--workers", str(args.workers),
         "--widths", args.widths, "--beams", args.beams, "--seed", str(args.seed), "--arch", args.arch,
         "--padto" if args.padto else "--no-padto"]
  in_shell = os.environ.get("IN_NIX_SHELL") and os.environ.get("CUDA_PATH")
  return cmd if (in_shell or args.no_nix) else ["nix", "develop", str(REPO), "--command", *cmd]


def orchestrate(args) -> int:
  import lance, pyarrow as pa
  t0 = time.time()
  corpora = [Path(c) for c in args.corpus]
  allowed, sel_stats = select_kernels(corpora, args.splits, args.max_kernels, args.per_family_max)
  if not allowed: raise SystemExit("no kernels selected")
  out = Path(args.out)
  done_hashes = set()
  if out.is_dir() and args.resume:
    done_hashes = set(lance.dataset(str(out)).to_table(columns=["kernel_hash"]).column(0).to_pylist())
    allowed = [a for a in allowed if a[1]["kernel_hash"] not in done_hashes]
  elif out.exists() and not args.resume:
    import shutil; shutil.rmtree(out)
  spec, gpu_id = gpu_spec_from(args.gpu_spec_from)
  # scratch dir (allowed.json + worker.log): explicit --tmp-dir, else a fresh system temp dir OUTSIDE the repo, so that unit
  # tests / ad-hoc runs never write into src/runs/ (v2.2 audit blocker 3).
  tmp = Path(args.tmp_dir) if args.tmp_dir else Path(tempfile.mkdtemp(prefix=f"harvest_tmp_{os.getpid()}_")); tmp.mkdir(parents=True, exist_ok=True)
  allowed_file = tmp / "allowed.json"; allowed_file.write_text(json.dumps(allowed))
  env = dict(os.environ, CUDA_VISIBLE_DEVICES="", DEV="NULL", BEAM_PADTO="1" if args.padto else "0", PYTHONUNBUFFERED="1")
  schema = unlabeled_schema()
  pending, written, kd, errors, ops, summary, start = [], 0, [], [], {}, None, None
  def flush():
    nonlocal pending, written
    if not pending: return
    tbl = pa.Table.from_pylist(pending, schema=schema)
    mode = "append" if (out.is_dir() and (out / "_versions").is_dir()) else "create"
    lance.write_dataset(tbl, str(out), schema=schema, mode=mode, max_rows_per_file=1 << 20)
    written += tbl.num_rows; pending = []
  proc = subprocess.Popen(worker_cmd(args, allowed_file), stdout=subprocess.PIPE, stderr=open(tmp / "worker.log", "w"),
                          cwd=str(REPO), env=env, text=True)
  last = time.time()
  for line in proc.stdout:
    line = line.strip()
    if not line.startswith("{"): continue
    r = json.loads(line); t = r.pop("type")
    if t == "transition":
      a = r["opt_action"]; ops[a["op_name"]] = ops.get(a["op_name"], 0) + 1
      pending.append({**r, "uop_graph_t": base64.b64decode(r["uop_graph_t"]), "uop_graph_t1": base64.b64decode(r["uop_graph_t1"]),
                      "backend_mode": args.backend_mode, "gpu_id": gpu_id, "gpu_spec": spec, "valid": False, "log_speedup": None,
                      "labeled": False, "source": SOURCE_TAG})
      if len(pending) >= args.flush_rows: flush()
    elif t == "kernel_done":
      (errors if r.get("error") else kd).append(r)
      if time.time() - last > 15:
        last = time.time()
        print(f"[harvest_unlabeled] kernels={len(kd) + len(errors)}/{len(allowed)} rows={written + len(pending)} "
              f"{(written + len(pending)) / max(1e-9, time.time() - t0):.0f} rows/s", flush=True)
    elif t == "start": start = r
    elif t == "summary": summary = r
  proc.wait(); flush()
  wall = time.time() - t0
  n_rows = lance.dataset(str(out)).count_rows() if out.is_dir() else 0
  fam_rows: dict[str, int] = {}
  for k in kd: fam_rows[k["model_family"]] = fam_rows.get(k["model_family"], 0) + k["n_transitions"]
  res = {"out": str(out), "returncode": proc.returncode, "wall_s": round(wall, 1), "rows_written": written, "dataset_rows": n_rows,
         "kernels_selected": sel_stats["selected"], "kernels_resumed_skip": len(done_hashes), "kernels_done": len(kd),
         "kernel_errors": len(errors), "kernel_error_examples": errors[:5], "selection": sel_stats, "rows_per_family": fam_rows,
         "op_counts": ops, "transitions_per_kernel_median": sorted(k["n_transitions"] for k in kd)[len(kd) // 2] if kd else 0,
         "max_step_hist": {s: sum(1 for k in kd if k["max_step"] == s) for s in range(-1, 8) if any(k["max_step"] == s for k in kd)},
         "throughput_rows_per_s": round(written / wall, 1) if wall else None, "worker_start": start, "worker_summary": summary,
         "gpu_spec": spec, "gpu_id": gpu_id, "backend_mode": args.backend_mode, "excluded_families": list(EXCLUDED_FAMILIES),
         "worker_log": str(tmp / "worker.log"), "labels": "none (valid=False, log_speedup=NULL, labeled=False)"}
  if args.summary: Path(args.summary).parent.mkdir(parents=True, exist_ok=True); Path(args.summary).write_text(json.dumps(res, indent=1, default=str))
  print(json.dumps({k: v for k, v in res.items() if k not in ("kernel_error_examples",)}, default=str))
  ok = proc.returncode == 0 and summary is not None and not summary.get("cuda_device_opened")
  return 0 if ok else 1


def main(argv=None) -> int:
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument("--role", choices=("orchestrator", "worker"), default="orchestrator")
  ap.add_argument("--corpus", action="append", default=[], help="corpus dir with index.json (repeatable)")
  ap.add_argument("--splits", type=Path, default=JEPA_LAB / "data" / "splits.json")
  ap.add_argument("--out", default=str(JEPA_LAB / "data" / "unlabeled_traces.lance"))
  ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
  ap.add_argument("--widths", default="64,12,8,6", help="children recorded per frontier state at depth 0..3")
  ap.add_argument("--beams", default="6,4,3", help="states expanded at depth 1..3")
  ap.add_argument("--seed", type=int, default=0); ap.add_argument("--arch", default="sm_120")
  ap.add_argument("--padto", action=argparse.BooleanOptionalAction, default=True)
  ap.add_argument("--max-kernels", type=int, default=0); ap.add_argument("--per-family-max", type=int, default=0)
  ap.add_argument("--flush-rows", type=int, default=20000); ap.add_argument("--resume", action="store_true")
  ap.add_argument("--backend-mode", default="cuda_nvrtc", help="renderer family the graphs were featurized for")
  ap.add_argument("--gpu-spec-from", type=Path, default=JEPA_LAB / "data" / "traces.lance")
  ap.add_argument("--tg-python", default=None); ap.add_argument("--no-nix", action="store_true")
  ap.add_argument("--tmp-dir", default=None); ap.add_argument("--summary", type=Path)
  ap.add_argument("--allowed", default=None, help="(worker) JSON list of [corpus, kernel_record]")
  args = ap.parse_args(argv)
  if args.role == "worker": return worker_main(args)
  if not args.corpus: args.corpus = [str(JEPA_LAB / "data" / "phase1_corpus"), str(JEPA_LAB / "data" / "track_c_pretrain_corpus")]
  return orchestrate(args)


if __name__ == "__main__":
  sys.exit(main())
