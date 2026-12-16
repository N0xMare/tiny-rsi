"""Stdlib-unittest suite for envs/tinygrad_rsi/canonicalize.py + the phase0 corpus (runs inside tinygrad-target/.venv).

  nix develop . --command tinygrad-target/.venv/bin/python -m unittest src/tests/test_canonicalize.py

No GPU is touched: the CUDA renderer is constructed offline from a Target (no CUDA context is created).
"""
from __future__ import annotations

import json
import math
import pickle
import sys
import unittest
from dataclasses import replace
from pathlib import Path

JEPA_LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(JEPA_LAB / "envs" / "tinygrad_rsi"))
CORPUS = JEPA_LAB / "data" / "phase0_corpus"

from canonicalize import (canonicalize_ast, featurize_scheduler, serialize_graph, deserialize_graph,  # noqa: E402
                          encode_opt_action, OPT_ENUM)
from tinygrad.uop.ops import UOp, Ops, AxisType, KernelInfo  # noqa: E402
from tinygrad.dtype import dtypes  # noqa: E402
from tinygrad.helpers import Target  # noqa: E402
from tinygrad.renderer.cstyle import CUDARenderer  # noqa: E402
from tinygrad.codegen.opt import Opt, OptOps  # noqa: E402
from tinygrad.codegen.opt.postrange import Scheduler  # noqa: E402
from tinygrad.codegen.opt.heuristic import hand_coded_optimizations  # noqa: E402

REN = CUDARenderer(Target(device="CUDA", arch="sm_120"))


def matvec(sa=0, sb=1, so=2, ra=0, rb=1, dt=dtypes.float, N=32, K=64, name="k"):
  """out[i] = sum_k a[i*K+k] * b[k]   (PARAM slots / RANGE ids / kernel name are free parameters)"""
  a = UOp.param(sa, dt, N * K, device="CUDA"); b = UOp.param(sb, dt, K, device="CUDA"); o = UOp.param(so, dt, N, device="CUDA")
  i = UOp.range(N, ra, AxisType.WEAK); k = UOp.range(K, rb, AxisType.WEAK)
  red = (a.index(i * K + k).load() * b.index(k).load()).reduce(k, arg=Ops.ADD)
  return o.index(i).store(red).end(i).sink(arg=KernelInfo(name=name))


def corpus_index():
  p = CORPUS / "index.json"
  return json.loads(p.read_text()) if p.exists() else None


class TestCanonicalHash(unittest.TestCase):
  def test_a_renumbering_invariance(self):
    base = canonicalize_ast(matvec())
    self.assertRegex(base["kernel_hash"], r"^[0-9a-f]{64}$")
    for kw in [dict(sa=5, sb=3, so=9), dict(ra=7, rb=2), dict(sa=2, sb=0, so=1, ra=1, rb=0, name="other_name_E_32")]:
      self.assertEqual(canonicalize_ast(matvec(**kw))["kernel_hash"], base["kernel_hash"], kw)
    self.assertEqual(base["param_shapes"], [32, 2048, 64])   # canonical (first-visit) order: out, a, b
    self.assertTrue(base["has_reduce"]); self.assertEqual(base["num_uops"], len(matvec().toposort()))

  def test_a_renumbering_invariance_real_kernels(self):
    idx = corpus_index()
    if idx is None: self.skipTest("phase0 corpus missing")
    for k in idx["kernels"][:10]:
      ast = pickle.loads((CORPUS / k["ast_file"]).read_bytes())
      sub = {}
      for u in ast.toposort():
        if u.op is Ops.PARAM: sub[u] = u.replace(arg=replace(u.arg, slot=u.arg.slot + 17, name="renamed"))
        elif u.op is Ops.RANGE: sub[u] = u.replace(arg=(u.arg[0], *[x + 100 for x in u.arg[1:]]))
      perm = ast.substitute(sub).replace(arg=replace(ast.arg, name="junk_name"))
      self.assertIsNot(perm, ast)
      self.assertEqual(canonicalize_ast(perm)["kernel_hash"], k["kernel_hash"])
      self.assertEqual(canonicalize_ast(ast)["kernel_hash"], k["kernel_hash"])

  def test_b_distinct_shapes_dtypes(self):
    hs = {canonicalize_ast(matvec(**kw))["kernel_hash"] for kw in
          [{}, dict(N=16), dict(K=128), dict(dt=dtypes.half), dict(dt=dtypes.bfloat16)]}
    self.assertEqual(len(hs), 5)
    self.assertEqual(canonicalize_ast(matvec(dt=dtypes.half))["param_dtypes"], ["f16"] * 3)

  def test_b_corpus_hashes_unique(self):
    idx = corpus_index()
    if idx is None: self.skipTest("phase0 corpus missing")
    hs = [k["kernel_hash"] for k in idx["kernels"]]
    self.assertEqual(len(hs), len(set(hs)))


class TestGraphSerialization(unittest.TestCase):
  def test_c_roundtrip(self):
    s = Scheduler(matvec(), REN)
    blob = serialize_graph(s)
    self.assertEqual(blob, serialize_graph(Scheduler(matvec(sa=4, ra=3), REN)))   # deterministic + id-free
    g = deserialize_graph(blob)
    self.assertEqual(g, featurize_scheduler(s))
    n = len(g["nodes"]); gf = g["graph_features"]
    self.assertEqual(n, gf["num_uops"])
    self.assertEqual(len(g["edges"]["src"]), len(g["edges"]["dst"])); self.assertEqual(len(g["edges"]["src"]), len(g["edges"]["slot"]))
    self.assertTrue(all(0 <= a < b < n for a, b in zip(g["edges"]["src"], g["edges"]["dst"])))   # topological order
    valid_at = {0} | {t.value for t in AxisType}
    self.assertTrue(all(nd["axis_type"] in valid_at for nd in g["nodes"]))
    rng_nodes = [nd for nd in g["nodes"] if nd["op"] == "RANGE"]
    self.assertEqual(sorted(nd["is_reduce"] for nd in rng_nodes), [False, True])
    self.assertEqual({nd["axis_type"] for nd in rng_nodes}, {AxisType.WEAK.value})
    self.assertEqual(gf["full_shape"], [32, 64]); self.assertEqual(gf["reduce_mask"], [False, True])
    self.assertEqual(gf["axis_types"], [AxisType.WEAK.value] * 2)
    self.assertEqual(gf["num_bufs"], 3); self.assertEqual(gf["num_reduce_ops"], 1)
    kinds = {nd["op"]: nd["access_kind"] for nd in g["nodes"]}
    self.assertEqual((kinds["LOAD"], kinds["STORE"], kinds["REDUCE"]), (1, 2, 3))
    # b[k] is unit-stride along the reduce axis only -> broadcast (stride 0) w.r.t. the innermost output axis i
    idx_nodes = [nd for nd in g["nodes"] if nd["op"] == "INDEX"]
    self.assertTrue(any(nd["stride_contiguous"] for nd in idx_nodes))   # out[i]
    # after optimizations the graph still featurizes and reflects applied opts
    s2 = hand_coded_optimizations(Scheduler(matvec(N=256, K=256), REN))
    g2 = deserialize_graph(serialize_graph(s2))
    self.assertEqual(g2["graph_features"]["applied_opts_len"], len(s2.applied_opts))
    self.assertEqual(len(g2["graph_features"]["axis_types"]), len(g2["graph_features"]["full_shape"]))

  def test_c_deserialize_is_stdlib_only(self):
    import ast as pyast
    src = (JEPA_LAB / "envs" / "tinygrad_rsi" / "canonicalize.py").read_text()
    top = [n for n in pyast.parse(src).body if isinstance(n, (pyast.Import, pyast.ImportFrom))]
    mods = {(a.name if isinstance(n, pyast.Import) else n.module).split(".")[0] for n in top for a in n.names}
    self.assertFalse(mods & {"tinygrad", "torch", "numpy", "pyarrow", "lance", "lightgbm"}, mods)


class TestOptEncoding(unittest.TestCase):
  KEYS = {"op_enum", "op_name", "axis_idx", "axis_type", "is_reduce", "split_target_axis_type", "split_top", "log_arg", "raw_arg"}

  def check(self, d):
    self.assertEqual(set(d), self.KEYS); self.assertTrue(all(v is not None for v in d.values()))
    self.assertIsInstance(d["log_arg"], float); self.assertIsInstance(d["raw_arg"], str)

  def test_d_all_ops(self):
    self.assertEqual(OPT_ENUM, {o.name: o.value for o in OptOps})
    s = Scheduler(matvec(N=256, K=256), REN)
    d = encode_opt_action(Opt(OptOps.SPLIT, 0, (4, AxisType.UPCAST)), s); self.check(d)
    self.assertEqual((d["op_enum"], d["axis_idx"], d["axis_type"], d["is_reduce"]), (2, 0, AxisType.WEAK.value, False))
    self.assertEqual((d["split_target_axis_type"], d["split_top"], d["log_arg"]), (AxisType.UPCAST.value, False, 2.0))
    d = encode_opt_action(Opt(OptOps.SPLIT, 0, (16, AxisType.LOCAL, True)), s); self.check(d)
    self.assertEqual((d["split_target_axis_type"], d["split_top"], d["log_arg"]), (AxisType.LOCAL.value, True, 4.0))
    d = encode_opt_action(Opt(OptOps.SPLIT, 1, (8, AxisType.UPCAST)), s); self.check(d)
    self.assertTrue(d["is_reduce"]); self.assertEqual(d["log_arg"], 3.0)
    d = encode_opt_action(Opt(OptOps.SPLIT, 1, (0, AxisType.UPCAST)), s); self.check(d); self.assertEqual(d["log_arg"], 0.0)
    d = encode_opt_action(Opt(OptOps.TC, 0, (-1, 2, 1)), s); self.check(d)
    self.assertEqual((d["op_enum"], d["op_name"], d["raw_arg"], d["log_arg"], d["axis_type"], d["split_target_axis_type"], d["split_top"]),
                     (1, "TC", "(-1, 2, 1)", 0.0, -1, -1, False))
    d = encode_opt_action(Opt(OptOps.PADTO, 0, 32), s); self.check(d)
    self.assertEqual((d["op_enum"], d["log_arg"], d["split_target_axis_type"]), (3, 5.0, -1))
    d = encode_opt_action(Opt(OptOps.SWAP, 0, 1), s); self.check(d)
    self.assertEqual((d["op_enum"], d["log_arg"], d["axis_type"]), (4, 1.0, AxisType.WEAK.value))
    d = encode_opt_action(Opt(OptOps.SWAP, 0, 1), None); self.check(d); self.assertEqual(d["axis_type"], -1)

  def test_d_encodes_heuristic_opts(self):
    s = Scheduler(matvec(N=256, K=256), REN)
    s2 = hand_coded_optimizations(s.copy())
    self.assertGreater(len(s2.applied_opts), 0)
    for o in s2.applied_opts:   # replay each opt, encoding it against the pre-opt scheduler state
      d = encode_opt_action(o, s); self.check(d)
      self.assertEqual(d["op_enum"], o.op.value)
      self.assertTrue(math.isfinite(d["log_arg"]))
      s.apply_opt(o)


class TestCorpus(unittest.TestCase):
  def test_e_corpus_loads_and_schedules(self):
    idx = corpus_index()
    if idx is None: self.skipTest("phase0 corpus missing (run capture.py)")
    self.assertTrue(60 <= idx["count"] <= 100); self.assertEqual(idx["count"], len(idx["kernels"]))
    self.assertEqual({k["model_family"] for k in idx["kernels"]}, {"resnet", "gpt2", "qwen_block"})
    for k in idx["kernels"]:
      with self.subTest(kernel=k["kernel_hash"][:12]):
        ast = pickle.loads((CORPUS / k["ast_file"]).read_bytes())
        self.assertIs(ast.op, Ops.SINK)
        c = canonicalize_ast(ast)
        self.assertEqual(c["kernel_hash"], k["kernel_hash"]); self.assertEqual(c["num_uops"], k["num_uops"])
        self.assertEqual(c["param_dtypes"], k["param_dtypes"]); self.assertEqual(c["has_reduce"], k["has_reduce"])
        s = Scheduler(ast, REN)
        self.assertGreater(s.shape_len, 0)
        g = deserialize_graph(serialize_graph(s))
        self.assertEqual(len(g["nodes"]), len(s.ast.toposort()))
        s2 = hand_coded_optimizations(s)
        self.assertIsNotNone(s2.get_optimized_ast())


if __name__ == "__main__":
  unittest.main()
