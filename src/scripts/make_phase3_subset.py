#!/usr/bin/env python3
"""Phase 3 corpus subset builder (Worker 5B). CPU-only, deterministic (seed=42), src/.venv (pyarrow + lance).

Selects 360 kernels from src/data/phase1_corpus using the FIXED splits in src/data/splits.json (never regenerated):
  * train    : 60 = 20 x {resnet, gpt2, qwen}        stratified by per-kernel heuristic_us quantiles (traces.lance, cuda_nvrtc)
  * val      : 30 = 10 x {resnet, gpt2, qwen}        same stratification (selection only -- nothing is fit/tuned on val)
  * test_ood : 270 = 90 x {llama, whisper, moe_synth}: all 20/family Phase 2 OOD bench kernels
               (runs/phase2/search/ood_bench_kernels.json) are forced in, the remaining 70/family are stratified over the rest.
Stratification: sort the family pool by heuristic_us (kernels without a trace go last, ordered by hash), cut it into n
equal-count strata, draw one kernel per stratum with random.Random(f"{seed}:{split}:{family}") (str seeds are deterministic).
Selection uses only kernel identity + heuristic_us (the stock hand-coded schedule time): no labels/targets/model outputs.

Outputs (both under the gitignored src/runs/ tree, so `git status` stays clean):
  runs/phase3/corpus_360/{<hash>.pkl x360, index.json}  (phase1_corpus index format + split/stratum/phase3 metadata;
                                                          kernels round-robin interleaved across the 9 split/family groups so a
                                                          time-capped harvest (--max-kernels) still covers every group)
  runs/phase3/ood_transfer_60.json                       (the exact same 60 OOD kernels/order as Phase 2's ood_bench_kernels.json)

  CUDA_VISIBLE_DEVICES="" src/.venv/bin/python src/scripts/make_phase3_subset.py [--check]
"""
from __future__ import annotations
import argparse, hashlib, json, random, shutil, sys, time
from pathlib import Path

JEPA_LAB = Path(__file__).resolve().parents[1]
PLAN = {"train": {"resnet": 20, "gpt2": 20, "qwen": 20},
        "val": {"resnet": 10, "gpt2": 10, "qwen": 10},
        "test_ood": {"llama": 90, "whisper": 90, "moe_synth": 90}}

def sha256(p: Path) -> str:
  return hashlib.sha256(p.read_bytes()).hexdigest()

def heuristic_us_by_kernel(lance_uri: Path) -> dict[str, float]:
  """Median heuristic_us per kernel_hash over cuda_nvrtc rows (heuristic_us is constant per kernel/session)."""
  import lance, pyarrow.compute as pc
  t = lance.dataset(str(lance_uri)).to_table(columns=["kernel_hash", "heuristic_us"], filter="backend_mode = 'cuda_nvrtc'")
  g = t.group_by("kernel_hash").aggregate([("heuristic_us", "approximate_median")])
  return {k: float(v) for k, v in zip(g.column("kernel_hash").to_pylist(), g.column("heuristic_us_approximate_median").to_pylist())
          if v is not None}

def stratified_pick(pool: list[str], n: int, hus: dict[str, float], rng: random.Random) -> list[tuple[str, int]]:
  if n <= 0: return []
  if len(pool) < n: raise ValueError(f"pool of {len(pool)} < {n}")
  order = sorted(pool, key=lambda h: (h not in hus, hus.get(h, 0.0), h))
  out = []
  for s in range(n):
    lo, hi = (s * len(order)) // n, ((s + 1) * len(order)) // n
    out.append((order[lo + rng.randrange(hi - lo)], s))
  return out

def build(args) -> dict:
  splits = json.loads(args.splits.read_text())
  k2f, split_lists = splits["kernel_to_family"], splits["splits"]
  index = json.loads((args.corpus / "index.json").read_text())
  by_hash = {k["kernel_hash"]: k for k in index["kernels"]}
  hus = heuristic_us_by_kernel(args.lance)
  ood = json.loads(args.ood_bench.read_text())
  forced: dict[str, list[str]] = {}
  for k in ood["kernels"]:
    if k["kernel_hash"] not in split_lists["test_ood"]: raise ValueError(f"OOD bench kernel {k['kernel_hash']} not in test_ood")
    forced.setdefault(k["model_family"], []).append(k["kernel_hash"])
  groups, summary = {}, {}
  for split, fams in PLAN.items():
    members = set(split_lists[split])
    for fam, n in fams.items():
      pool = sorted(h for h in members if k2f.get(h) == fam and h in by_hash)
      rng = random.Random(f"{args.seed}:{split}:{fam}")
      f = forced.get(fam, []) if split == "test_ood" else []
      rest = [h for h in pool if h not in set(f)]
      picked = [(h, -1) for h in f] + stratified_pick(rest, n - len(f), hus, rng)
      assert len({h for h, _ in picked}) == n
      groups[(split, fam)] = picked
      us = [hus[h] for h, _ in picked if h in hus]
      summary[f"{split}/{fam}"] = {"pool": len(pool), "selected": n, "forced_ood_bench": len(f),
                                   "missing_heuristic_us": sum(h not in hus for h, _ in picked),
                                   "min_us": min(us) if us else None, "max_us": max(us) if us else None}
  # round-robin interleave across the 9 groups (deterministic order)
  queues = [list(v) for v in groups.values()]; keys = list(groups.keys()); ordered = []
  while any(queues):
    for (split, fam), q in zip(keys, queues):
      if q: h, s = q.pop(0); ordered.append((h, split, fam, s))
  seen = [h for h, *_ in ordered]
  assert len(seen) == len(set(seen)) == sum(sum(f.values()) for f in PLAN.values())
  out = args.out; tmp = out.with_name(out.name + ".tmp")
  if tmp.exists(): shutil.rmtree(tmp)
  tmp.mkdir(parents=True)
  ks = []
  for h, split, fam, s in ordered:
    e = dict(by_hash[h]); src = args.corpus / e["ast_file"]
    shutil.copy2(src, tmp / e["ast_file"])
    e.update(split=split, stratum=s, ood_bench=(s == -1), phase1_heuristic_us=hus.get(h), ast_sha256=sha256(src)); ks.append(e)
  meta = {k: v for k, v in index.items() if k != "kernels"}
  meta.update(count=len(ks), phase3={"seed": args.seed, "plan": PLAN, "source_corpus": str(args.corpus.relative_to(JEPA_LAB)),
              "splits_sha256": sha256(args.splits), "splits_version": splits.get("version"),
              "splits_sha256_integrity_field": splits.get("sha256_integrity"), "ood_bench_sha256": sha256(args.ood_bench),
              "stratification": "per split/family: equal-count heuristic_us quantile strata, 1 random draw per stratum",
              "order": "round-robin over split/family groups", "summary": summary, "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z")})
  meta["kernels"] = ks
  (tmp / "index.json").write_text(json.dumps(meta, indent=1))
  if out.exists(): shutil.rmtree(out)
  tmp.rename(out)
  ood_out = {"seed": ood.get("seed", args.seed), "source": "src/runs/phase2/search/ood_bench_kernels.json (identical 60 kernels + order)",
             "stratification": ood.get("stratification"), "summary": ood.get("summary"), "kernels": ood["kernels"]}
  args.ood_out.write_text(json.dumps(ood_out, indent=1))
  return {"corpus_out": str(out), "n_kernels": len(ks), "n_pkl": len(list(out.glob("*.pkl"))), "ood_transfer_out": str(args.ood_out),
          "n_ood_transfer": len(ood["kernels"]), "index_sha256": sha256(out / "index.json"), "summary": summary,
          "selected_sha256": hashlib.sha256("\n".join(seen).encode()).hexdigest()}

def main(argv=None) -> int:
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument("--corpus", type=Path, default=JEPA_LAB / "data" / "phase1_corpus")
  ap.add_argument("--splits", type=Path, default=JEPA_LAB / "data" / "splits.json")
  ap.add_argument("--lance", type=Path, default=JEPA_LAB / "data" / "traces.lance")
  ap.add_argument("--ood-bench", type=Path, default=JEPA_LAB / "runs" / "phase2" / "search" / "ood_bench_kernels.json")
  ap.add_argument("--out", type=Path, default=JEPA_LAB / "runs" / "phase3" / "corpus_360")
  ap.add_argument("--ood-out", type=Path, default=JEPA_LAB / "runs" / "phase3" / "ood_transfer_60.json")
  ap.add_argument("--seed", type=int, default=42)
  ap.add_argument("--check", action="store_true", help="rebuild into a temp dir and verify byte-identical index.json (determinism)")
  args = ap.parse_args(argv)
  args.out.parent.mkdir(parents=True, exist_ok=True)
  res = build(args)
  if args.check:
    import tempfile
    d = Path(tempfile.mkdtemp())
    a2 = argparse.Namespace(**{**vars(args), "out": d / "c", "ood_out": d / "o.json"})
    r2 = build(a2)
    strip = lambda p: {k: v for k, v in json.loads(p.read_text()).items() if k != "phase3"} | \
                      {"p3": {k: v for k, v in json.loads(p.read_text())["phase3"].items() if k != "created_at"}}
    res["determinism_check"] = {"selected_sha256_equal": r2["selected_sha256"] == res["selected_sha256"],
                                "index_equal_mod_timestamp": strip(d / "c" / "index.json") == strip(args.out / "index.json")}
    shutil.rmtree(d)
  print(json.dumps(res, indent=1))
  return 0

if __name__ == "__main__":
  sys.exit(main())
