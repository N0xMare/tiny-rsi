"""Lance trace table + splits.json -> padded/disjoint batched PyTorch graph tensors (Worker 4A, Phase 2).

Pure PyTorch (no torch_geometric). ZERO tinygrad import: graphs are decoded with `canonicalize.deserialize_graph` (stdlib
zlib+json) and the opt-action struct follows `lance_schema.OPT_ACTION_TYPE` / `canonicalize.encode_opt_action` exactly:
  op_enum {TC=1, SPLIT=2, PADTO=3, SWAP=4}; axis_idx / axis_type / split_target_axis_type: -1 = N/A; AxisType values 1..8
  (DEVICE, GLOBAL, LOCAL, WARP, WEAK, LOOP, UPCAST, PLACEHOLDER); node axis_type 0 = not a RANGE.

Leakage rules (AGENTS.md): rows are assigned to splits ONLY by `kernel_hash` membership in splits.json; the only fitted
statistic (`FeatureScaler`, graph-summary standardization) is fit on the train split exclusively and then frozen.
"""
from __future__ import annotations

import hashlib
import json
import math
import random
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch

JEPA_LAB = Path(__file__).resolve().parents[1]
_TG_ENV = JEPA_LAB / "envs" / "tinygrad_rsi"
if str(_TG_ENV) not in sys.path: sys.path.insert(0, str(_TG_ENV))
from canonicalize import deserialize_graph, OPT_ENUM  # noqa: E402  (stdlib-only import path; tinygrad is never imported)

# ---------------------------------------------------------------------------------------------------------------- vocab
OP_VOCAB = 128                       # tinygrad Ops enum values (op_id) observed 7..72; clamp into [0, 127]
DTYPE_VOCAB = ["<unk>", "none", "void", "bool", "i8", "u8", "i16", "u16", "i32", "u32", "i64", "u64", "f16", "bf16", "f32",
               "f64", "weakint", "weakfloat", "fp8e4m3", "fp8e5m2", "half", "float", "int", "index"]
DTYPE_TO_ID = {d: i for i, d in enumerate(DTYPE_VOCAB)}
N_ACCESS = 4                         # ACCESS_OTHER/READ/WRITE/REDUCE
N_AXIS_TYPE = 10                     # node axis_type in 0..8 (0 = not a RANGE), +1 headroom
N_OPS = 4                            # TC, SPLIT, PADTO, SWAP  (op_enum 1..4; 0 = padding)
OP_NAMES = {v: k for k, v in OPT_ENUM.items()}
MAX_AXIS = 16                        # axis_idx classes (axis_idx clamped to 0..15; -1 -> ignore)
N_ACT_AXIS_TYPE = 10                 # action axis_type / split_target_axis_type: (-1..8) + 1 -> 0..9
N_SLOTS = 8                          # operand slot vocabulary (slot clamped to 0..7)
NODE_CONT_DIM = 10
GSUM_DIM = 24
GPU_SPEC_DIM = 8
MAX_H = 4

def dtype_id(s: str) -> tuple[int, float, float]:
  """-> (vocab id of base dtype, is_ptr, is_vec)."""
  is_ptr = s.endswith(".ptr")
  base = s[:-4] if is_ptr else s
  is_vec = ".vec" in base
  base = base.split(".vec")[0]
  return DTYPE_TO_ID.get(base, 0), float(is_ptr), float(is_vec)

# ---------------------------------------------------------------------------------------------------------------- graphs
def graph_to_tensors(g: dict) -> dict:
  """Decoded canonicalize graph dict -> per-graph tensors (unbatched)."""
  nodes = g["nodes"]; n = len(nodes)
  cat = torch.zeros((n, 4), dtype=torch.long)
  cont = torch.zeros((n, NODE_CONT_DIM), dtype=torch.float32)
  for i, nd in enumerate(nodes):
    did, is_ptr, is_vec = dtype_id(nd.get("dtype", "none"))
    cat[i, 0] = min(max(int(nd.get("op_id", 0)), 0), OP_VOCAB - 1)
    cat[i, 1] = did
    cat[i, 2] = min(max(int(nd.get("access_kind", 0)), 0), N_ACCESS - 1)
    cat[i, 3] = min(max(int(nd.get("axis_type", 0)), 0), N_AXIS_TYPE - 1)
    isz = max(0, int(nd.get("itemsize", 0)))
    cont[i] = torch.tensor([math.log2(1 + min(isz, 64)) / 6.0, float(nd.get("is_reduce", False)),
                            float(nd.get("log2_axis_len", 0.0)) / 16.0, float(nd.get("stride_contiguous", False)),
                            float(nd.get("stride_pow2", False)), float(nd.get("stride_coalesced", False)), is_ptr, is_vec,
                            i / max(1, n - 1), math.log2(1 + n) / 10.0])
  e = g.get("edges", {"src": [], "dst": [], "slot": []})
  edge_index = torch.tensor([e["src"], e["dst"]], dtype=torch.long).reshape(2, -1)
  edge_slot = torch.tensor(e["slot"], dtype=torch.long).clamp_(0, N_SLOTS - 1)
  return {"x_cat": cat, "x_cont": cont, "edge_index": edge_index, "edge_slot": edge_slot,
          "gsum": torch.from_numpy(graph_summary(g)), "num_nodes": n}

def graph_summary(g: dict) -> np.ndarray:
  """Fixed GSUM_DIM-dim graph-level summary (raw, unscaled; standardized later by FeatureScaler fit on train only)."""
  gf = g.get("graph_features", {})
  shape = [int(x) for x in gf.get("full_shape", [])]
  ats = [int(x) for x in gf.get("axis_types", [])]
  red = [bool(x) for x in gf.get("reduce_mask", [])]
  def l2(x): return math.log2(1 + max(0.0, float(x)))
  per_type = [0.0] * 9
  prod_t = [0.0] * 9   # log2 product of axis lengths per type
  for s, t in zip(shape, ats):
    if 0 <= t < 9: per_type[t] += 1; prod_t[t] += math.log2(s) if s > 0 else 0.0
  out = [l2(gf.get("num_uops", len(g.get("nodes", [])))), float(gf.get("num_bufs", 0)), float(gf.get("num_reduce_ops", 0)),
         l2(gf.get("est_reg_pressure", 0.0)), l2(gf.get("est_shared_bytes", 0)), float(gf.get("applied_opts_len", 0)),
         sum(math.log2(s) for s in shape if s > 0), float(len(shape)), float(sum(red)),
         sum(math.log2(s) for s, r in zip(shape, red) if r and s > 0)]
  # GLOBAL(2) LOCAL(3) WARP(4) LOOP(6) UPCAST(7) counts + log2 extents (DEVICE/WEAK/PLACEHOLDER rare -> folded out)
  for t in (2, 3, 4, 6, 7): out += [per_type[t], prod_t[t]]
  out += [float(any(nd.get("op") == "WMMA" for nd in g.get("nodes", []))), float(sum(1 for nd in g.get("nodes", []) if nd.get("op") == "LOAD" or nd.get("access_kind") == 1)),
          float(sum(1 for nd in g.get("nodes", []) if nd.get("stride_coalesced")))]
  out += [0.0] * (GSUM_DIM - len(out))
  return np.asarray(out[:GSUM_DIM], dtype=np.float32)

def gpu_spec_features(spec: Iterable[float]) -> torch.Tensor:
  """Fixed (non-fitted) transform of lance_schema.GPU_SPEC_FIELDS: log1p for magnitudes, compute_cap / 10."""
  s = [float(x) for x in spec]
  s = (s + [0.0] * GPU_SPEC_DIM)[:GPU_SPEC_DIM]
  return torch.tensor([math.log1p(max(0.0, x)) / 5.0 for x in s[:7]] + [s[7] / 10.0], dtype=torch.float32)

@dataclass
class GraphBatch:
  x_cat: torch.Tensor; x_cont: torch.Tensor; edge_index: torch.Tensor; edge_slot: torch.Tensor
  batch: torch.Tensor; gsum: torch.Tensor; gpu: torch.Tensor; num_graphs: int
  def to(self, device):
    return GraphBatch(*(getattr(self, f).to(device) for f in ("x_cat", "x_cont", "edge_index", "edge_slot", "batch", "gsum", "gpu")),
                      self.num_graphs)

def collate_graphs(graphs: list[dict], gpu_specs: list[torch.Tensor] | torch.Tensor, scaler: "FeatureScaler | None" = None) -> GraphBatch:
  """Disjoint union of graphs (node offsets added to edge indices); `batch[n]` = graph index of node n."""
  xs_c, xs_f, eis, ess, bs, gs = [], [], [], [], [], []
  off = 0
  for gi, g in enumerate(graphs):
    n = g["num_nodes"]
    xs_c.append(g["x_cat"]); xs_f.append(g["x_cont"]); eis.append(g["edge_index"] + off); ess.append(g["edge_slot"])
    bs.append(torch.full((n,), gi, dtype=torch.long)); gs.append(g["gsum"]); off += n
  gsum = torch.stack(gs) if gs else torch.zeros((0, GSUM_DIM))
  if scaler is not None: gsum = scaler.transform(gsum)
  gpu = torch.stack(list(gpu_specs)) if not isinstance(gpu_specs, torch.Tensor) else gpu_specs
  return GraphBatch(torch.cat(xs_c) if xs_c else torch.zeros((0, 4), dtype=torch.long),
                    torch.cat(xs_f) if xs_f else torch.zeros((0, NODE_CONT_DIM)),
                    torch.cat(eis, 1) if eis else torch.zeros((2, 0), dtype=torch.long),
                    torch.cat(ess) if ess else torch.zeros((0,), dtype=torch.long),
                    torch.cat(bs) if bs else torch.zeros((0,), dtype=torch.long), gsum, gpu, len(graphs))

class FeatureScaler:
  """Standardizes the graph-summary vector. Fit ONLY on train-split graphs (asserted via `fit_split`)."""
  def __init__(self, mean=None, std=None, fit_split: str | None = None):
    self.mean = torch.zeros(GSUM_DIM) if mean is None else torch.as_tensor(mean, dtype=torch.float32)
    self.std = torch.ones(GSUM_DIM) if std is None else torch.as_tensor(std, dtype=torch.float32)
    self.fit_split = fit_split
  @classmethod
  def fit(cls, gsums: torch.Tensor, split: str) -> "FeatureScaler":
    if split != "train": raise ValueError(f"leakage guard: FeatureScaler may only be fit on 'train', got {split!r}")
    m = gsums.mean(0); s = gsums.std(0, unbiased=False).clamp_min(1e-3)
    return cls(m, s, split)
  def transform(self, x: torch.Tensor) -> torch.Tensor:
    return ((x - self.mean.to(x.device)) / self.std.to(x.device)).clamp(-10, 10)
  def state_dict(self) -> dict: return {"mean": self.mean.tolist(), "std": self.std.tolist(), "fit_split": self.fit_split}
  @classmethod
  def from_state(cls, d: dict) -> "FeatureScaler": return cls(d["mean"], d["std"], d.get("fit_split"))

# ---------------------------------------------------------------------------------------------------------------- actions
ACTION_FIELDS = ("op_enum", "axis_idx", "axis_type", "is_reduce", "split_target_axis_type", "split_top", "log_arg")

def action_to_tensor_fields(a: dict | None) -> dict:
  """opt_action struct -> model-index fields. op 0 / everything 0 = padding (no action)."""
  if a is None: return {"op": 0, "axis": -1, "axis_type": 0, "is_reduce": 0.0, "split_tgt": 0, "split_top": 0.0, "log_arg": 0.0}
  ax = int(a.get("axis_idx", -1))
  return {"op": int(a.get("op_enum", 0)), "axis": (min(ax, MAX_AXIS - 1) if ax >= 0 else -1),
          "axis_type": min(max(int(a.get("axis_type", -1)) + 1, 0), N_ACT_AXIS_TYPE - 1), "is_reduce": float(bool(a.get("is_reduce", False))),
          "split_tgt": min(max(int(a.get("split_target_axis_type", -1)) + 1, 0), N_ACT_AXIS_TYPE - 1),
          "split_top": float(bool(a.get("split_top", False))), "log_arg": float(a.get("log_arg", 0.0) or 0.0)}

def collate_actions(acts: list[dict | None]) -> dict[str, torch.Tensor]:
  f = [action_to_tensor_fields(a) for a in acts]
  out = {}
  for k in ("op", "axis", "axis_type", "split_tgt"): out[k] = torch.tensor([x[k] for x in f], dtype=torch.long)
  for k in ("is_reduce", "split_top", "log_arg"): out[k] = torch.tensor([x[k] for x in f], dtype=torch.float32)
  return out

# ---------------------------------------------------------------------------------------------------------------- splits
def load_splits(path: str | Path) -> dict:
  d = json.loads(Path(path).read_text())
  if d.get("version") != "splits-v1": raise ValueError(f"unsupported splits version {d.get('version')!r}")
  sp = d["splits"]
  def keys(lst): return [x["kernel_hash"] if isinstance(x, dict) else str(x) for x in lst]
  out = {k: set(keys(v)) for k, v in sp.items()}
  names = list(out)
  for i, a in enumerate(names):
    for b in names[i + 1:]:
      if out[a] & out[b]: raise ValueError(f"splits.json leakage: {len(out[a] & out[b])} kernel_hash shared by {a}/{b}")
  d["_sets"] = out
  return d

TRACE_COLUMNS = ["transition_id", "kernel_hash", "model_family", "step", "gpu_spec", "uop_graph_t", "uop_graph_t1", "opt_action",
                 "applied_opts_json", "valid", "log_speedup", "heuristic_us", "exec_us_median", "num_err_max", "backend_mode"]

def read_lance_rows(uri: str | Path, limit: int | None = None, backend_mode: str | None = None,
                    kernel_hashes: set[str] | None = None) -> list[dict]:
  """Read-only scan of a Lance traces table (never writes)."""
  import lance
  ds = lance.dataset(str(uri))
  cols = [c for c in TRACE_COLUMNS if c in ds.schema.names]
  filt = f"backend_mode = '{backend_mode}'" if backend_mode else None
  rows = ds.to_table(columns=cols, filter=filt, limit=limit).to_pylist()
  if kernel_hashes is not None: rows = [r for r in rows if r["kernel_hash"] in kernel_hashes]
  return rows

# ---------------------------------------------------------------------------------------------------------------- dataset
def _replay_key(applied: list[dict]) -> tuple:
  return tuple(json.dumps(a.get("replay", [a.get("op_name"), a.get("axis_idx"), a.get("raw_arg")]), sort_keys=True) for a in applied)

class TraceStore:
  """Decoded transitions of one split. Graph tensors are deduplicated by blob digest (siblings share uop_graph_t)."""
  def __init__(self, rows: list[dict], split: str, kernel_to_family: dict | None = None):
    self.split = split
    self.graphs: dict[str, dict] = {}
    self.raw_graphs: dict[str, dict] = {}
    self.rows: list[dict] = []
    for r in rows:
      gt = self._add(r["uop_graph_t"]); gt1 = self._add(r.get("uop_graph_t1") or b"")
      ls = r.get("log_speedup")
      y_ok = bool(r.get("valid")) and ls is not None and math.isfinite(float(ls))
      try: applied = json.loads(r.get("applied_opts_json") or "[]")
      except json.JSONDecodeError: applied = []
      # splits.json kernel_to_family holds the canonical (alias-resolved) family -> it wins over the raw Lance value
      fam = (kernel_to_family or {}).get(r["kernel_hash"]) or r.get("model_family") or ""
      self.rows.append({"transition_id": r["transition_id"], "kernel_hash": r["kernel_hash"], "model_family": fam,
                        "step": int(r.get("step") or 0), "g_t": gt, "g_t1": gt1, "action": r["opt_action"],
                        "applied": applied, "valid": bool(r.get("valid")), "y": float(ls) if y_ok else 0.0, "y_ok": y_ok,
                        "gpu": gpu_spec_features(r["gpu_spec"]), "gpu_raw": [float(x) for x in r["gpu_spec"]],
                        "heuristic_us": r.get("heuristic_us"), "exec_us_median": r.get("exec_us_median")})

  def _add(self, blob) -> str | None:
    if not blob: return None
    key = hashlib.blake2b(bytes(blob), digest_size=16).hexdigest()
    if key not in self.graphs:
      g = deserialize_graph(bytes(blob))
      self.raw_graphs[key] = g
      self.graphs[key] = graph_to_tensors(g)
    return key

  def train_gsums(self) -> torch.Tensor:
    return torch.stack([g["gsum"] for g in self.graphs.values()]) if self.graphs else torch.zeros((1, GSUM_DIM))

  # ---- step-0 root graph (Ablation 2, B2 root context) ------------------------------------------------------------------
  def root_graph_key(self, i: int) -> str:
    """Graph key of the kernel's step-0 root G_0 for row i (the schedule BEFORE any opt; z0 = E(G_0) exactly as live
    jepa_search encodes `base_graph`). Walks applied-opts replay prefixes back to the step-0 row (len(applied) == 1, whose g_t is
    G_0; no G_{t+1} needed for the links, no horizon cap); if the walk breaks, any step-0 row of the same kernel (all share G_0);
    falls back to r["g_t"] if the kernel has no step-0 row in this split."""
    cache = self.__dict__.setdefault("_root_cache", {})
    if i in cache: return cache[i]
    if "_root_index" not in self.__dict__:
      idx: dict[str, dict[tuple, int]] = defaultdict(dict); k0: dict[str, int] = {}
      for j, r in enumerate(self.rows):
        if r["applied"]:
          idx[r["kernel_hash"]].setdefault(_replay_key(r["applied"]), j)
          if len(r["applied"]) == 1: k0.setdefault(r["kernel_hash"], j)
      self._root_index, self._root_k0 = idx, k0
    r = self.rows[i]; kh = r["kernel_hash"]
    j, key = i, (_replay_key(r["applied"]) if r["applied"] else None)
    while key is not None and len(key) > 1:
      p = self._root_index[kh].get(key[:-1])
      if p is None: j = None; break
      j, key = p, key[:-1]
    if j is None or key is None or len(key) != 1: j = self._root_k0.get(kh)
    out = self.rows[j]["g_t"] if j is not None else r["g_t"]
    cache[i] = out
    return out

  # ---- multi-step trajectory chains -------------------------------------------------------------------------------------
  def build_chains(self, max_h: int = MAX_H, min_h: int = 1, root_only: bool = False) -> list[dict]:
    """Link transitions inside each kernel_hash by applied_opts_json prefixes.

    A row with applied opts A (len L, A[-1] = its action) has parent row = the row whose applied opts == A[:-1]. Chain windows
    (G_0, a_0, G_1, ..., G_H): rows r_1..r_H with r_{i+1}.parent == r_i; G_0 = r_1.g_t, a_i = r_{i+1}.action, G_{i+1} = r_{i+1}.g_t1.
    Every interior row must have a decoded G_{t+1} (otherwise the chain is cut). Windows for every H in [min_h, max_h] ending at
    every row are emitted (rows without G_{t+1} still yield an H=1 window for the validity/critic loss).

    root_only=True (Ablation 1): emit ONLY the single longest ancestor chain per row (H = len(path) in 1..max_h, rooted at
    step 0 whenever the ancestor links exist and fit in max_h) -> len(chains) == len(rows) and every row is the terminal
    step path[-1] exactly once (1:1 critic weight; no overlapping-suffix over-weighting of beam-winner rows). `min_h` is
    ignored in this mode (every row must appear)."""
    by_kernel: dict[str, dict[tuple, int]] = defaultdict(dict)
    for i, r in enumerate(self.rows):
      if r["applied"]: by_kernel[r["kernel_hash"]][_replay_key(r["applied"])] = i
    chains = []
    for i, r in enumerate(self.rows):
      idx = by_kernel[r["kernel_hash"]]
      path = [i]
      key = _replay_key(r["applied"]) if r["applied"] else None
      while key is not None and len(key) > 1 and len(path) < max_h:
        p = idx.get(key[:-1])
        if p is None or self.rows[p]["g_t1"] is None: break
        path.append(p); key = key[:-1]
      path.reverse()                                      # oldest -> newest, path[-1] == i
      if root_only:
        chains.append({"rows": path, "H": len(path)}); continue
      for h in range(min_h, len(path) + 1):
        chains.append({"rows": path[-h:], "H": h})
    return chains

class ChainDataset(torch.utils.data.Dataset):
  def __init__(self, store: TraceStore, max_h: int = MAX_H, min_h: int = 1, horizons: Iterable[int] | None = None,
               root_only: bool = False):
    self.store = store; self.root_only = root_only
    ch = store.build_chains(max_h=max_h, min_h=min_h, root_only=root_only)
    if horizons is not None: ch = [c for c in ch if c["H"] in set(horizons)]
    self.chains = ch
  def __len__(self): return len(self.chains)
  def __getitem__(self, i): return self.chains[i]

def collate_chains(store: TraceStore, chains: list[dict], scaler: FeatureScaler | None = None, root_g0_for_h1: bool = False,
                   kernel_group_size: int = 1) -> dict:
  """Batch of variable-length chains -> padded [B, Hmax] actions/targets + disjoint graph batches.

  g0: B graphs (G_0). gnext: M graphs for every (b, h) with an observed G_{h+1}; `next_pos[m] = b * Hmax + h`.
  masks [B, Hmax]: step_mask (step exists), next_mask (G_{h+1} observed), y_mask (valid & finite log_speedup).
  kernel_ids [B]: compact per-batch kernel id 0..K-1 (first-appearance order, same kernel_hash -> same id);
  root_g0_first_idx [K]: first chain index b of every kernel id (dedups z_0 per kernel for SIGReg under kernel grouping);
  kernel_group_size: the loader's grouping (plain int; >1 enables the SIGReg z_0 dedup -> default 1 is bit-identical to Round 0).
  root_g0_for_h1=True (H=1 chains only, Ablation 2 B2): g0 = the kernel's step-0 root G_0 (TraceStore.root_graph_key) instead
  of G_t, while gnext stays G_{t+1} -> (E(G_{t+1}), E(G_0)) exactly as live jepa_search scores candidates."""
  B = len(chains); Hm = max(c["H"] for c in chains)
  if root_g0_for_h1:
    if Hm != 1: raise ValueError("root_g0_for_h1=True requires H=1 chains (max_h=1, horizons=[1])")
    g0 = [store.graphs[store.root_graph_key(c["rows"][0])] for c in chains]
  else:
    g0 = [store.graphs[store.rows[c["rows"][0]]["g_t"]] for c in chains]
  gpu0 = [store.rows[c["rows"][0]]["gpu"] for c in chains]
  acts: list[dict | None] = []
  y = torch.zeros(B, Hm); valid = torch.zeros(B, Hm); step_mask = torch.zeros(B, Hm, dtype=torch.bool)
  next_mask = torch.zeros(B, Hm, dtype=torch.bool); y_mask = torch.zeros(B, Hm, dtype=torch.bool)
  gn, gpun, pos = [], [], []
  for b, c in enumerate(chains):
    for h in range(Hm):
      if h < c["H"]:
        r = store.rows[c["rows"][h]]
        acts.append(r["action"]); step_mask[b, h] = True
        y[b, h] = r["y"]; valid[b, h] = float(r["valid"]); y_mask[b, h] = r["y_ok"]
        if r["g_t1"] is not None:
          next_mask[b, h] = True; gn.append(store.graphs[r["g_t1"]]); gpun.append(r["gpu"]); pos.append(b * Hm + h)
      else: acts.append(None)
  a = collate_actions(acts)
  a = {k: v.view(B, Hm) for k, v in a.items()}
  last = [store.rows[c["rows"][-1]] for c in chains]
  kid: dict[str, int] = {}; first: list[int] = []
  for b, c in enumerate(chains):
    kh = store.rows[c["rows"][0]]["kernel_hash"]
    if kh not in kid: kid[kh] = len(kid); first.append(b)
  return {"kernel_ids": torch.tensor([kid[store.rows[c["rows"][0]]["kernel_hash"]] for c in chains], dtype=torch.long),
          "root_g0_first_idx": torch.tensor(first, dtype=torch.long), "kernel_group_size": int(kernel_group_size),
          "g0": collate_graphs(g0, gpu0, scaler), "gnext": collate_graphs(gn, gpun, scaler) if gn else None,
          "next_pos": torch.tensor(pos, dtype=torch.long), "actions": a, "y": y, "valid": valid, "step_mask": step_mask,
          "next_mask": next_mask, "y_mask": y_mask, "H": torch.tensor([c["H"] for c in chains]),
          # flat [B*Hm] indices: terminal step of every chain; (prev, term) consecutive pairs for chains with H >= 2
          "term_pos": torch.tensor([b * Hm + (c["H"] - 1) for b, c in enumerate(chains)], dtype=torch.long),
          "prev_pos": torch.tensor([b * Hm + (c["H"] - 2) for b, c in enumerate(chains) if c["H"] >= 2], dtype=torch.long),
          "prev_term_pos": torch.tensor([b * Hm + (c["H"] - 1) for b, c in enumerate(chains) if c["H"] >= 2], dtype=torch.long),
          "meta": [{"transition_id": r["transition_id"], "kernel_hash": r["kernel_hash"], "model_family": r["model_family"],
                    "step": r["step"]} for r in last]}

def batch_to(batch: dict, device) -> dict:
  out = {}
  for k, v in batch.items():
    if isinstance(v, (torch.Tensor, GraphBatch)): out[k] = v.to(device)
    elif isinstance(v, dict): out[k] = {kk: vv.to(device) for kk, vv in v.items()}
    else: out[k] = v
  return out

class KernelGroupBatchSampler(torch.utils.data.Sampler):
  """Within-kernel batching (Ablation 2): chain indices are grouped by kernel_hash, shuffled within each kernel, cut into chunks
  of `group_size` sibling chains, the chunks are shuffled across kernels and `batch_size // group_size` chunks are packed per
  batch (~16 kernels x 4 siblings at 64/4) -> every chain is yielded EXACTLY ONCE per epoch and same-kernel pairs exist for
  pairwise_rank_loss. Deterministic: epoch e uses random.Random(seed + e) (the epoch counter advances on every __iter__).
  shuffle=False: kernels in first-appearance order, chains in dataset order (no randomness)."""
  def __init__(self, chains: list[dict], store: TraceStore, batch_size: int, group_size: int, shuffle: bool = True, seed: int = 0):
    if group_size < 1 or batch_size < 1: raise ValueError("batch_size and group_size must be >= 1")
    self.batch_size, self.group_size, self.shuffle, self.seed, self.epoch = int(batch_size), int(group_size), bool(shuffle), int(seed), 0
    self.per_batch = max(1, self.batch_size // self.group_size)
    by_k: dict[str, list[int]] = {}
    for i, c in enumerate(chains): by_k.setdefault(store.rows[c["rows"][0]]["kernel_hash"], []).append(i)
    self.groups = list(by_k.values())
    self.n_chunks = sum(-(-len(g) // self.group_size) for g in self.groups)
  def __len__(self) -> int: return -(-self.n_chunks // self.per_batch)
  def __iter__(self):
    rng = random.Random(self.seed + self.epoch); self.epoch += 1
    groups = [list(g) for g in self.groups]
    if self.shuffle:
      rng.shuffle(groups)
      for g in groups: rng.shuffle(g)
    chunks = [g[i:i + self.group_size] for g in groups for i in range(0, len(g), self.group_size)]
    if self.shuffle: rng.shuffle(chunks)
    for i in range(0, len(chunks), self.per_batch):
      yield [j for ch in chunks[i:i + self.per_batch] for j in ch]

def make_loader(store: TraceStore, scaler: FeatureScaler | None, batch_size: int, shuffle: bool, max_h: int = MAX_H,
                horizons=None, seed: int = 0, root_only: bool = False, kernel_group_size: int = 1,
                root_g0_for_h1: bool = False) -> torch.utils.data.DataLoader:
  """kernel_group_size > 1 -> KernelGroupBatchSampler (within-kernel sibling chunks); root_g0_for_h1 -> collate_chains G_0 context.
  Defaults (1, False) reproduce the Round 0 / Ablation 1 loader exactly (same generator-driven RandomSampler order)."""
  ds = ChainDataset(store, max_h=max_h, horizons=horizons, root_only=root_only)
  kgs = int(kernel_group_size)
  collate = lambda ch: collate_chains(store, ch, scaler, root_g0_for_h1=root_g0_for_h1, kernel_group_size=kgs)
  if kgs > 1:
    bs = KernelGroupBatchSampler(ds.chains, store, batch_size, kgs, shuffle=shuffle, seed=seed)
    return torch.utils.data.DataLoader(ds, batch_sampler=bs, num_workers=0, collate_fn=collate)
  g = torch.Generator(); g.manual_seed(seed)
  return torch.utils.data.DataLoader(ds, batch_size=batch_size, shuffle=shuffle, generator=g, num_workers=0, collate_fn=collate)

def load_split_stores(lance_uri: str | Path, splits_path: str | Path, backend_mode: str | None = None,
                      limit: int | None = None, splits_wanted=("train", "val", "test_ood")) -> tuple[dict, FeatureScaler, dict]:
  """-> ({split: TraceStore}, FeatureScaler fit on TRAIN ONLY, splits dict)."""
  sp = load_splits(splits_path)
  rows = read_lance_rows(lance_uri, limit=limit, backend_mode=backend_mode)
  k2f = sp.get("kernel_to_family", {})
  stores = {s: TraceStore([r for r in rows if r["kernel_hash"] in sp["_sets"].get(s, set())], s, k2f) for s in splits_wanted}
  scaler = FeatureScaler.fit(stores["train"].train_gsums(), "train")
  return stores, scaler, sp

# ---------------------------------------------------------------------------------------------------------------- tabular (B1)
_TAB_OPS = ["ADD", "AND", "CAST", "CMPEQ", "CMPLT", "CONST", "DIV", "END", "EXP2", "INDEX", "LOG2", "MAX", "MOD", "MUL", "OR",
            "PARAM", "RANGE", "RECIP", "REDUCE", "SINK", "SQRT", "STACK", "STORE", "WHERE", "WMMA", "LOAD"]
_TAB_DTYPES = ["f32", "f16", "bf16", "i32", "bool", "weakint", "weakfloat"]

def _graph_tab(g: dict | None) -> list[float]:
  if g is None: return [float("nan")] * (len(_TAB_OPS) + len(_TAB_DTYPES) + 4 + 3 + GSUM_DIM)
  nodes = g.get("nodes", []); n = max(1, len(nodes))
  opc = defaultdict(float); dtc = defaultdict(float); acc = [0.0] * 4; st = [0.0] * 3
  for nd in nodes:
    opc[nd.get("op")] += 1; dtc[dtype_id(nd.get("dtype", "none"))[0]] += 1
    acc[min(max(int(nd.get("access_kind", 0)), 0), 3)] += 1
    st[0] += nd.get("stride_contiguous", False); st[1] += nd.get("stride_pow2", False); st[2] += nd.get("stride_coalesced", False)
  return ([opc[o] for o in _TAB_OPS] + [dtc[DTYPE_TO_ID[d]] / n for d in _TAB_DTYPES] + acc + st + graph_summary(g).tolist())

def extract_tabular_features(graph_dict: dict | None, opt_action: dict | None, gpu_spec: Iterable[float],
                             graph_prev: dict | None = None) -> np.ndarray:
  """Flat float32 vector for Baseline B1 (LightGBM): G_{t+1} (or G_t) counts/summary + optional G_t summary + typed action
  one-hots + raw gpu_spec. NaN marks missing graphs (LightGBM handles NaN natively)."""
  f = _graph_tab(graph_dict)
  f += graph_summary(graph_prev).tolist() if graph_prev is not None else [float("nan")] * GSUM_DIM
  a = action_to_tensor_fields(opt_action)
  f += [float(a["op"] == k) for k in range(1, N_OPS + 1)] + [float(a["axis"]), float(a["axis_type"]), a["is_reduce"],
                                                             float(a["split_tgt"]), a["split_top"], a["log_arg"]]
  f += [float(x) for x in list(gpu_spec)[:GPU_SPEC_DIM]]
  return np.asarray(f, dtype=np.float32)

def tabular_matrix(store: TraceStore) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
  """-> X, y (log_speedup, nan if not y_ok), valid (0/1), y_ok mask, for every row of a split store."""
  X, y, v, m = [], [], [], []
  for r in store.rows:
    g1 = store.raw_graphs.get(r["g_t1"]) if r["g_t1"] else None
    X.append(extract_tabular_features(g1 if g1 is not None else store.raw_graphs[r["g_t"]], r["action"], r["gpu_raw"],
                                      graph_prev=store.raw_graphs[r["g_t"]]))
    y.append(r["y"] if r["y_ok"] else float("nan")); v.append(float(r["valid"])); m.append(r["y_ok"])
  return np.stack(X) if X else np.zeros((0, 1), np.float32), np.asarray(y, np.float32), np.asarray(v, np.float32), np.asarray(m, bool)
