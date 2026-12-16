#!/usr/bin/env python3
"""Worker 4B -- deterministic family-level train/val/test_ood splits (contract `splits-v1`). CPU only, src/.venv.

  CUDA_VISIBLE_DEVICES="" src/.venv/bin/python src/eval/make_splits.py \
      --lance src/data/traces.lance --out src/data/splits.json --val-frac 0.15 --seed 42 \
      --ood-families llama,whisper,moe_synth

Rules (fail closed, exit code 2 on any violation):
  * distinct (kernel_hash, model_family) pairs are read from Lance via DuckDB (blob columns are never loaded);
  * a kernel_hash under >1 model_family aborts (identity leakage across families);
  * every OOD-family kernel -> test_ood; each train_val family is split independently (stratified) into train / val by
    kernel_hash: kernels are ordered by sha256(f"{seed}:{kernel_hash}") and the first round(val_frac*n) go to val
    (>=1 val kernel when n >= 2). The assignment depends only on (seed, hash set), never on row order or on any label;
  * a family that is neither train_val nor OOD aborts (unless mapped with --family-alias RAW=CANON, e.g. qwen_block=qwen
    for the Phase-0 dataset; kernel_to_family then stores the canonical family name);
  * an existing --out is never overwritten without --force (anti-leakage: splits are fixed before any result is seen).

sha256_integrity = sha256(json.dumps(sorted([kernel_hash, split] for every assignment), separators=(",", ":"))).
"""
from __future__ import annotations
import argparse, hashlib, json, sys
from pathlib import Path

VERSION = "splits-v1"
TRAIN_VAL_FAMILIES = ("resnet", "gpt2", "qwen")
OOD_FAMILIES = ("llama", "whisper", "moe_synth")
SPLIT_NAMES = ("train", "val", "test_ood")


class SplitError(RuntimeError):
  pass


def integrity_hash(splits: dict[str, list[str]]) -> str:
  pairs = sorted([h, s] for s in SPLIT_NAMES for h in splits.get(s, []))
  return hashlib.sha256(json.dumps(pairs, separators=(",", ":")).encode()).hexdigest()


def read_kernel_families(lance_uri: str) -> list[tuple[str, str]]:
  """Distinct (kernel_hash, model_family) pairs via DuckDB over a Lance scanner (projection: 2 string columns only)."""
  import duckdb, lance
  ds = lance.dataset(lance_uri)
  tbl = ds.to_table(columns=["kernel_hash", "model_family"])  # noqa: F841  (referenced by duckdb replacement scan)
  con = duckdb.connect()
  nulls = con.execute("SELECT count(*) FROM tbl WHERE kernel_hash IS NULL OR kernel_hash = '' OR model_family IS NULL OR model_family = ''").fetchone()[0]
  if nulls: raise SplitError(f"{nulls} rows with null/empty kernel_hash or model_family")
  return [(h, f) for h, f in con.execute("SELECT DISTINCT kernel_hash, model_family FROM tbl ORDER BY 1, 2").fetchall()]


def _order_key(seed: int, h: str) -> str:
  return hashlib.sha256(f"{seed}:{h}".encode()).hexdigest()


def build_splits(pairs: list[tuple[str, str]], val_frac: float = 0.15, seed: int = 42,
                 ood_families=OOD_FAMILIES, train_families=TRAIN_VAL_FAMILIES, aliases: dict | None = None,
                 lance_uri: str = "") -> dict:
  if not 0.0 < val_frac < 1.0: raise SplitError(f"val_frac must be in (0,1), got {val_frac}")
  ood_families, train_families, aliases = tuple(ood_families), tuple(train_families), dict(aliases or {})
  if set(ood_families) & set(train_families): raise SplitError(f"family in both roles: {set(ood_families) & set(train_families)}")
  fam_of: dict[str, set[str]] = {}
  for h, f in pairs: fam_of.setdefault(h, set()).add(f)
  collisions = {h: sorted(fs) for h, fs in fam_of.items() if len(fs) > 1}
  if collisions:
    ex = dict(list(sorted(collisions.items()))[:5])
    raise SplitError(f"FAIL CLOSED: {len(collisions)} kernel_hash(es) appear under >1 model_family, e.g. {ex}")
  k2f: dict[str, str] = {}
  for h, fs in fam_of.items():
    raw = next(iter(fs)); fam = aliases.get(raw, raw)
    if fam not in train_families and fam not in ood_families:
      raise SplitError(f"FAIL CLOSED: unknown model_family {raw!r} (kernel {h[:12]}); roles cover {train_families + ood_families}")
    k2f[h] = fam
  splits = {s: [] for s in SPLIT_NAMES}
  for fam in train_families:
    hs = sorted((h for h, f in k2f.items() if f == fam), key=lambda h: _order_key(seed, h))
    n_val = int(round(val_frac * len(hs)))
    if len(hs) >= 2: n_val = min(max(n_val, 1), len(hs) - 1)
    splits["val"] += hs[:n_val]; splits["train"] += hs[n_val:]
  splits["test_ood"] = [h for h, f in k2f.items() if f in ood_families]
  splits = {s: sorted(v) for s, v in splits.items()}
  tr, va, te = (set(splits[s]) for s in SPLIT_NAMES)
  assert tr & va == set(), "train/val overlap"
  assert tr & te == set(), "train/test_ood overlap"
  assert va & te == set(), "val/test_ood overlap"
  assert len(tr) + len(va) + len(te) == len(k2f), "kernel unaccounted for"
  assert all(k2f[h] in ood_families for h in te) and not any(k2f[h] in ood_families for h in tr | va)
  roles = {**{f: "train_val" for f in train_families}, **{f: "test_ood" for f in ood_families}}
  return {"version": VERSION, "seed": seed, "lance_uri": lance_uri, "family_roles": roles, "splits": splits,
          "counts": {s: len(splits[s]) for s in SPLIT_NAMES}, "kernel_to_family": dict(sorted(k2f.items())),
          "sha256_integrity": integrity_hash(splits)}


def main(argv=None) -> int:
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument("--lance", required=True)
  ap.add_argument("--out", required=True)
  ap.add_argument("--val-frac", type=float, default=0.15)
  ap.add_argument("--seed", type=int, default=42)
  ap.add_argument("--ood-families", default=",".join(OOD_FAMILIES))
  ap.add_argument("--train-families", default=",".join(TRAIN_VAL_FAMILIES))
  ap.add_argument("--family-alias", action="append", default=[], help="RAW=CANON (repeatable), e.g. qwen_block=qwen")
  ap.add_argument("--force", action="store_true", help="overwrite an existing splits file (anti-leakage: avoid!)")
  a = ap.parse_args(argv)
  out = Path(a.out)
  if out.exists() and not a.force:
    print(f"REFUSING to overwrite existing {out} (splits are fixed by identity; pass --force only if no results were seen)", file=sys.stderr)
    return 3
  try:
    aliases = dict(kv.split("=", 1) for kv in a.family_alias)
    sp = build_splits(read_kernel_families(a.lance), a.val_frac, a.seed, [f for f in a.ood_families.split(",") if f],
                      [f for f in a.train_families.split(",") if f], aliases, str(Path(a.lance).resolve()))
  except (SplitError, AssertionError, ValueError) as e:
    print(f"make_splits FAILED: {e}", file=sys.stderr); return 2
  out.parent.mkdir(parents=True, exist_ok=True)
  tmp = out.with_name(out.name + ".tmp")
  tmp.write_text(json.dumps(sp, indent=1) + "\n"); tmp.replace(out)
  print(json.dumps({"out": str(out), "counts": sp["counts"], "sha256_integrity": sp["sha256_integrity"]}))
  return 0


if __name__ == "__main__":
  sys.exit(main())
