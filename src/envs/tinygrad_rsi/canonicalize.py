"""Canonicalization + graph featurization for tinygrad kernel ASTs (tinygrad 0.14.0, pinned SHA in configs/target_pin.toml).

Dependency contract: Python stdlib + tinygrad ONLY (runs inside tinygrad-target/.venv). tinygrad is imported lazily inside
functions so that `deserialize_graph` (pure zlib + json) is importable from the src venv without tinygrad installed.

Public API (consumed by Worker 2B's harvester / Lance writer):
  canonicalize_ast(ast) -> dict           kernel_hash (64-hex sha256), canonical_repr, num_uops, param_shapes, param_dtypes, has_reduce
  featurize_scheduler(sched) -> dict      nodes / edges / graph_features
  serialize_graph(sched) -> bytes         zlib(json(featurize_scheduler(sched), sort_keys, compact separators))
  deserialize_graph(blob) -> dict         inverse of serialize_graph (stdlib only)
  encode_opt_action(opt, sched) -> dict   fixed non-null struct for the 4-op OptOps grammar {TC=1, SPLIT=2, PADTO=3, SWAP=4}
"""
from __future__ import annotations

import hashlib
import json
import math
import zlib
from typing import Any

__all__ = ["canonicalize_ast", "featurize_scheduler", "serialize_graph", "deserialize_graph", "encode_opt_action",
           "OPT_ENUM", "ACCESS_OTHER", "ACCESS_READ", "ACCESS_WRITE", "ACCESS_REDUCE"]

OPT_ENUM = {"TC": 1, "SPLIT": 2, "PADTO": 3, "SWAP": 4}
ACCESS_OTHER, ACCESS_READ, ACCESS_WRITE, ACCESS_REDUCE = 0, 1, 2, 3
CANON_VERSION = "canon-v1"


# ----------------------------------------------------------------------------------------------------------------------
# helpers

def _dtype_str(dt) -> str:
  """Stable dtype string (e.g. 'float', 'half', '__bf16', 'int', 'float.ptr'); never includes object identity."""
  if dt is None: return "none"
  try:
    base = getattr(dt, "base", None)
    name = getattr(dt, "name", None)
    if name is None: return repr(dt)
    s = name
    if getattr(dt, "count", 1) != 1: s += f".vec{dt.count}"
    if base is not None and base is not dt and type(dt).__name__ != "DType": s = _dtype_str(base) + ".ptr"
    return s
  except Exception:  # pragma: no cover - defensive
    return repr(dt)


def _itemsize(dt) -> int:
  try: return int(dt.itemsize)
  except Exception: return 0


def _const_int(u) -> int | None:
  """int value of a CONST-like UOp / int, else None (symbolic)."""
  if isinstance(u, int): return u
  try:
    from tinygrad.uop.ops import Ops
    if getattr(u, "op", None) is Ops.CONST and isinstance(u.arg, int): return int(u.arg)
    s = u.ssimplify()
    return int(s) if isinstance(s, int) else None
  except Exception:
    return None


def _is_var_param(u) -> bool:
  from tinygrad.uop.ops import Ops
  from tinygrad.dtype import AddrSpace
  return u.op is Ops.PARAM and getattr(u.arg, "addrspace", None) is AddrSpace.ALU


def _is_buf_param(u) -> bool:
  from tinygrad.uop.ops import Ops
  return u.op is Ops.PARAM and not _is_var_param(u)


# ----------------------------------------------------------------------------------------------------------------------
# canonicalization

def _canon_arg(u, pmap: dict, rmap: dict, vmap: dict) -> str:
  from tinygrad.uop.ops import Ops, KernelInfo, ParamArg
  a = u.arg
  if u.op is Ops.RANGE:
    return f"({a[0].name},r{rmap[u]})"
  if u.op is Ops.PARAM and isinstance(a, ParamArg):
    # buffer identity / names / device Buffer / bound values are stripped. keep dtype, addrspace, vrange, image, volatile.
    tag = f"v{vmap[u]}" if u in vmap else f"p{pmap[u]}"
    return (f"({tag},{_dtype_str(a.dtype)},{a.addrspace.name},vr={a.vmin_vmax!r},img={a.image!r},vol={int(bool(a.volatile))})")
  if isinstance(a, KernelInfo):
    # kernel name stripped; applied opts kept (unoptimized ASTs have none)
    return f"KI(opts={tuple(repr(o) for o in a.applied_opts)!r},opt={int(bool(a.optimized))})"
  if a is None: return "-"
  return repr(a)


def canonicalize_ast(ast) -> dict:
  """Deterministic, identity-free hash of a kernel AST.

  Nodes are visited in tinygrad's DFS toposort (source-order, independent of UOp ids/slots). PARAM buffer slots, RANGE axis ids
  and symbolic variables (ALU PARAMs) are renumbered by first appearance in that order; KernelInfo names and Buffer objects are
  dropped. Equivalent DAGs that only differ in slot/axis numbering/names therefore produce identical `kernel_hash`.
  """
  from tinygrad.uop.ops import Ops
  topo = list(ast.toposort())
  idx = {u: i for i, u in enumerate(topo)}
  pmap: dict = {}; rmap: dict = {}; vmap: dict = {}
  axis_ids: dict = {}
  for u in topo:
    if u.op is Ops.RANGE:
      key = tuple(u.arg[1:])
      if key not in axis_ids: axis_ids[key] = len(axis_ids)
      rmap[u] = axis_ids[key]
    elif u.op is Ops.PARAM:
      if _is_var_param(u): vmap.setdefault(u, len(vmap))
      else: pmap.setdefault(u, len(pmap))
  lines = [CANON_VERSION]
  for u in topo:
    srcs = ",".join(str(idx[s]) for s in u.src)
    lines.append(f"{idx[u]}:{u.op.name}:{_dtype_str(u.dtype)}:{_canon_arg(u, pmap, rmap, vmap)}:[{srcs}]")
  canonical_repr = "\n".join(lines)
  bufs = sorted(pmap.items(), key=lambda kv: kv[1])
  param_shapes, param_dtypes = [], []
  for p, _ in bufs:
    n = _const_int(p.src[0]) if len(p.src) else None
    param_shapes.append(int(n) if n is not None else -1)
    param_dtypes.append(_dtype_str(p.arg.dtype))
  return {
    "kernel_hash": hashlib.sha256(canonical_repr.encode("utf-8")).hexdigest(),
    "canonical_repr": canonical_repr,
    "num_uops": len(topo),
    "param_shapes": param_shapes,
    "param_dtypes": param_dtypes,
    "has_reduce": any(u.op is Ops.REDUCE for u in topo),
  }


# ----------------------------------------------------------------------------------------------------------------------
# featurization

def _stride_of(idx_expr, rng, all_rngs) -> int | None:
  """Stride of an index expression w.r.t. one RANGE (other ranges pinned to 0). None if not affine/const-evaluable."""
  try:
    if rng not in idx_expr.ranges: return 0
    zero = {r: r.const_like(0) for r in all_rngs if r is not rng and r in idx_expr.ranges}
    f0 = idx_expr.substitute({**zero, rng: rng.const_like(0)}).simplify()
    f1 = idx_expr.substitute({**zero, rng: rng.const_like(1)}).simplify()
    a, b = _const_int(f0), _const_int(f1)
    if a is None or b is None: return None
    return b - a
  except Exception:
    return None


def featurize_scheduler(sched) -> dict:
  from tinygrad.uop.ops import Ops, GroupOp, AxisType
  from tinygrad.dtype import AddrSpace
  ast = sched.ast
  topo = list(ast.toposort())
  idx = {u: i for i, u in enumerate(topo)}
  red = sched.reduce_ranges
  rngs = list(sched.rngs)
  # innermost output (non-reduce) axis drives the coalescing heuristic; fall back to the last axis
  out_rngs = [r for r in rngs if r not in red]
  inner = out_rngs[-1] if out_rngs else (rngs[-1] if rngs else None)
  consumers: dict = {}
  for u in topo:
    for slot, s in enumerate(u.src): consumers.setdefault(s, []).append((u, slot))

  nodes: list[dict] = []
  src_l, dst_l, slot_l = [], [], []
  num_loads = 0
  for u in topo:
    access = ACCESS_OTHER
    if u.op is Ops.LOAD: access = ACCESS_READ; num_loads += 1
    elif u.op is Ops.STORE: access = ACCESS_WRITE
    elif u.op is Ops.REDUCE: access = ACCESS_REDUCE
    elif u.op is Ops.INDEX:
      access = ACCESS_WRITE if any(c.op is Ops.STORE and slot == 0 for c, slot in consumers.get(u, [])) else ACCESS_READ
    axis_type, log2_len, is_red = 0, 0.0, False
    if u.op is Ops.RANGE:
      at = u.arg[0]
      axis_type = int(at.value) if isinstance(at, AxisType) else 0
      n = _const_int(u.src[0]) if u.src else None
      log2_len = math.log2(n) if n is not None and n > 0 else 0.0
      is_red = u in red
    elif u.op is Ops.REDUCE:
      is_red = True
    s_contig = s_pow2 = s_coal = False
    if u.op is Ops.INDEX and len(u.src) >= 2 and inner is not None:
      st = _stride_of(u.src[1], inner, rngs)
      if st is not None:
        s_contig = st == 1
        s_pow2 = st > 0 and (st & (st - 1)) == 0
        s_coal = st in (0, 1)
    nodes.append({
      "op": u.op.name, "op_id": int(u.op.value), "dtype": _dtype_str(u.dtype), "itemsize": _itemsize(u.dtype),
      "access_kind": access, "axis_type": axis_type, "is_reduce": bool(is_red), "log2_axis_len": float(log2_len),
      "stride_contiguous": bool(s_contig), "stride_pow2": bool(s_pow2), "stride_coalesced": bool(s_coal),
    })
    for slot, s in enumerate(u.src):
      src_l.append(idx[s]); dst_l.append(idx[u]); slot_l.append(slot)

  bufs = [u for u in topo if _is_buf_param(u)]
  global_bufs = [u for u in bufs if u.arg.addrspace is AddrSpace.GLOBAL]
  local_bytes = 0
  for u in bufs:
    if (u.arg.addrspace is AddrSpace.LOCAL):
      n = _const_int(u.src[0]) if u.src else None
      local_bytes += (n or 0) * _itemsize(u.arg.dtype)
  full_shape = [(_const_int(s) if _const_int(s) is not None else -1) for s in sched.full_shape]
  try: upcast = int(sched.upcast_size())
  except Exception: upcast = 1
  reduceops = sched.reduceops
  # shared memory for grouped (LOCAL/WARP) reductions: one accumulator per (local x non-reduce upcast) slot per group element
  grp_bytes = 0
  try:
    if reduceops and sched.group_for_reduces:
      grp = 1
      for a in sched.axes_of(AxisType.UPCAST, reduce=False) + sched.axes_of(AxisType.WARP, AxisType.LOCAL): grp *= max(1, full_shape[a])
      grp_bytes = grp * _itemsize(reduceops[0].dtype)
  except Exception:
    grp_bytes = 0
  n_alu = sum(1 for u in topo if u.op in GroupOp.ALU)
  # crude register-pressure proxy: live accumulators + loaded values per thread, scaled by upcast factor, + ALU temporaries
  est_reg = float(upcast * (len(reduceops) + num_loads) + 0.25 * n_alu)
  return {
    "nodes": nodes,
    "edges": {"src": src_l, "dst": dst_l, "slot": slot_l},
    "graph_features": {
      "num_uops": len(topo),
      "num_bufs": len(global_bufs),
      "num_reduce_ops": len(reduceops),
      "est_reg_pressure": est_reg,
      "est_shared_bytes": int(local_bytes + grp_bytes),
      "applied_opts_len": len(sched.applied_opts),
      "full_shape": full_shape,
      "axis_types": [int(t.value) for t in sched.axis_types],
      "reduce_mask": [r in red for r in rngs],
    },
  }


def serialize_graph(sched) -> bytes:
  return zlib.compress(json.dumps(featurize_scheduler(sched), sort_keys=True, separators=(",", ":")).encode("utf-8"))


def deserialize_graph(blob: bytes) -> dict:
  """Pure stdlib (zlib + json): safe to call from src/.venv without tinygrad."""
  return json.loads(zlib.decompress(blob).decode("utf-8"))


# ----------------------------------------------------------------------------------------------------------------------
# action encoding

def encode_opt_action(opt, sched=None) -> dict:
  """Encode an `Opt` of the 4-op grammar into a fixed, non-null struct (Lance-schema compatible).

  N/A conventions: ints -> -1, log_arg -> 0.0, bools -> False. `raw_arg` is always `repr(opt.arg)`.
  """
  name = opt.op.name
  if name not in OPT_ENUM: raise ValueError(f"unsupported OptOps {opt.op!r}")
  out: dict[str, Any] = {"op_enum": OPT_ENUM[name], "op_name": name, "axis_idx": opt.axis if isinstance(opt.axis, int) else -1,
                         "axis_type": -1, "is_reduce": False, "split_target_axis_type": -1, "split_top": False,
                         "log_arg": 0.0, "raw_arg": repr(opt.arg)}
  # axis_type / is_reduce from the scheduler's current axes (TC's axis indexes tensor-core candidates, not rngs -> N/A)
  if name != "TC" and sched is not None and isinstance(opt.axis, int):
    try:
      rngs = sched.rngs
      if 0 <= opt.axis < len(rngs):
        out["axis_type"] = int(rngs[opt.axis].arg[0].value)
        out["is_reduce"] = rngs[opt.axis] in sched.reduce_ranges
    except Exception:
      pass
  arg = opt.arg
  if name == "SPLIT":
    if isinstance(arg, tuple) and len(arg) >= 2:
      amt, tgt = arg[0], arg[1]
      top = arg[2] if len(arg) >= 3 else False
      out["split_target_axis_type"] = int(tgt.value) if hasattr(tgt, "value") else -1
      out["split_top"] = bool(top)
      out["log_arg"] = math.log2(amt) if isinstance(amt, int) and amt > 0 else 0.0
  elif name == "TC":
    out["log_arg"] = float(opt.axis) if isinstance(opt.axis, int) else 0.0
  elif name == "PADTO":
    out["log_arg"] = math.log2(arg) if isinstance(arg, (int, float)) and arg > 0 else 0.0
  elif name == "SWAP":
    out["log_arg"] = float(arg) if isinstance(arg, (int, float)) else 0.0
  return out
