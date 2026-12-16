"""Frozen Phase-2 B1 live benchmark. Only the shared JEPA helper ever opens a CUDA device.

H=6 / width=4 scores *all* depths on CPU; K=4 is the per-kernel compile budget, not a
per-depth allowance. Calibration uses the shared heuristic + sequential residual protocol.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
from pathlib import Path
import sys
import zlib

LAB = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(LAB))
from envs.tinygrad_rsi import jepa_search as JS

PHASE2 = LAB / 'runs/phase2'
ARTIFACT = PHASE2 / 'lgbm/lgbm'


def load_artifact(path):
  """Inference only. No fallback fitting, eval_preds, Lance table or split store."""
  from models.baselines import LightGBMBaseline
  model = LightGBMBaseline.load(path)
  if model.clf is None and model.const_valid is None:
    raise ValueError(f'{path}: missing validity classifier and no constant validity')
  return model


class _TransitionBackend:
  """Expose the raw GPU spec and heuristic action metadata to the encoder hook."""
  def __init__(self, backend): self.inner = backend
  def load(self, kh):
    self.info = self.inner.load(kh)
    return self.info
  def __getattr__(self, name): return getattr(self.inner, name)


class B1Searcher(JS.JepaBeamSearcher):
  """Implement only the CPU model-specific hooks of the shared search_kernel driver.

  For B1 the 'encoding' is a Phase-2 transition feature vector, not a learned latent.
  No torch model, graph scaler, predictor, or divergence routing is needed.
  """
  mode, role, top_k, horizon, beam_width = 'encoder_score', 'B1', 4, 6, 4
  has_world_model = False
  selective_mode, selective_tau, selective_calibration = 'none', None, None
  cal_mode, sequential, valid_threshold = 'similarity', True, 0.5

  def __init__(self, model, backend, calibrate=True, kernel_to_family=None, beam4_cache=None):
    self.model, self.backend = model, _TransitionBackend(backend)
    self.calibrate, self.k2f = calibrate, kernel_to_family or {}
    self.beam4_cache_path = Path(beam4_cache) if beam4_cache else None
    p = self.beam4_cache_path
    self.beam4_cache = json.loads(p.read_text()) if p and p.exists() and p.stat().st_size else {}

  def _features(self, graph, action, parent):
    from models.dataset import extract_tabular_features
    return extract_tabular_features(graph, action, self.backend.info['gpu_spec'], graph_prev=parent)

  def _encode(self, graphs, gpu):
    """Root pair hook: construct the heuristic anchor from its actual last transition."""
    import numpy as np
    import torch
    self.root, heuristic = graphs
    opts = self.backend.info['heur_opts']; parent = self.root
    if self.calibrate and len(opts) > 1:
      replay = [a['replay'] for a in opts[:-1]]
      result, = self.backend.validate(self.backend.info['kernel_hash'], [replay], with_graphs=True)
      if not result['ok']: raise RuntimeError(f'cannot reconstruct heuristic parent: {result}')
      parent = JS._decode(result['graph'])
    root = self._features(self.root, None, self.root)
    anchor = self._features(heuristic, opts[-1] if opts else None, parent) if self.calibrate else root
    return torch.from_numpy(np.stack([root, anchor]))

  def _critic(self, z, z0): return self.model.predict(z.numpy())

  def _candidates_encoder(self, kh, z0, gpu, cal, base_graph_hash=None):
    import numpy as np
    import torch
    from canonicalize import deserialize_graph
    frontier = [([], self.root)]
    candidates, seen_replay, seen_graph = [], set(), {base_graph_hash}
    for _ in range(self.horizon):
      children, rows = [], []
      for prefix, parent in frontier:
        for child in self.backend.expand(kh, prefix, with_graphs=True):
          rep = child['replay']; key = json.dumps(rep)
          if key in seen_replay or self._redundant_step(prefix, rep[-1]): continue
          seen_replay.add(key)
          blob = base64.b64decode(child['graph']); gh = hashlib.blake2b(blob, digest_size=16).hexdigest()
          if gh in seen_graph: continue
          seen_graph.add(gh)
          graph = deserialize_graph(blob)
          rows.append(self._features(graph, child['action'], parent)); children.append((rep, graph))
      if not rows: break
      X = np.stack(rows); y, p = self.model.predict(X)
      candidates.extend({'replay': rep, 'z': torch.from_numpy(x), 'y': float(yi), 'p': float(pi), 'checked': True}
                        for (rep, _graph), x, yi, pi in zip(children, X, y, p, strict=True))
      frontier = [children[i] for i in np.argsort(-self._score(y, p, cal, X))[:self.beam_width]]
    return candidates


class MockBackend:
  """Deterministic, synthetic CPU RPC fixture; never consults traces or real timings."""
  @staticmethod
  def graph(rep):
    graph = {'nodes': [{'op': 'ADD', 'dtype': 'f32'}], 'graph_features': {
      'full_shape': [8 + sum(o[2]['t'][0] for o in rep)], 'axis_types': [1], 'applied_opts_len': len(rep)}, 'mock_id': rep}
    return base64.b64encode(zlib.compress(json.dumps(graph).encode())).decode()

  def load(self, kh):
    return dict(kernel_hash=kh, gpu_spec=[1.] * 8, heuristic_us=10., heuristic_num_err=0., heuristic_tc_used=False,
                base_graph=self.graph([]), heur_graph=self.graph([]), heur_opts=[])

  def expand(self, kh, prefix, with_graphs=True):
    return [dict(replay=rep, action={'op_enum': 2, 'axis_idx': 0, 'split_target_axis_type': 3, 'log_arg': i}, graph=self.graph(rep))
            for i in range(1, 6) for rep in [prefix + [['SPLIT', 0, {'t': [2**i, {'ax': 'LOCAL'}]}]]]]

  def time(self, kh, seqs):
    return [dict(replay=q, us=9., valid=True, num_err=0., tc_used=False, out_dtypes=['float']) for q in seqs]

  def beam4(self, kh): return dict(us=8., wall_s=1., valid=True, reason='mock')
  def close(self): pass


def main(argv=None):
  ap = argparse.ArgumentParser(description=__doc__)
  group = ap.add_mutually_exclusive_group()
  group.add_argument('--plan-only', action='store_true'); group.add_argument('--dry-run', action='store_true')
  ap.add_argument('--model-dir', type=Path, default=ARTIFACT)
  ap.add_argument('--kernels', type=Path, default=PHASE2/'search/ood_bench_kernels.json')
  ap.add_argument('--splits', type=Path, default=LAB/'data/splits.json')
  ap.add_argument('--corpus', type=Path, default=LAB/'data/phase1_corpus')
  ap.add_argument('--beam4-cache', type=Path, default=PHASE2/'search/beam4_cache_60.json')
  ap.add_argument('--beam4-parallel', type=int)
  ap.add_argument('--no-calibrate', action='store_true')
  ap.add_argument('--out-dir', type=Path, default=LAB/'runs/v21/b1_live')
  args = ap.parse_args(argv)
  # Preserve caller's visibility for the real helper only. Hide devices before importing models.
  if 'CUDA_VISIBLE_DEVICES' in os.environ: os.environ['_JEPA_SEARCH_ORIG_CVD'] = os.environ['CUDA_VISIBLE_DEVICES']
  os.environ['CUDA_VISIBLE_DEVICES'] = ''
  os.environ.setdefault('OMP_NUM_THREADS', '2')
  from models.dataset import load_splits
  splits = load_splits(args.splits)
  selection = json.loads(args.kernels.read_text())
  kernels = [k['kernel_hash'] if isinstance(k, dict) else k for k in (selection['kernels'] if isinstance(selection, dict) else selection)]
  if not kernels or len(kernels) != len(set(kernels)) or set(kernels) - splits['_sets']['test_ood']:
    ap.error('expected nonempty list of distinct test_ood kernel hashes')
  method = 'b1_lgbm_k4_' + ('nocal' if args.no_calibrate else 'cal')
  # Synthetic results must not match a card collector glob or poison the live BEAM cache.
  out = args.out_dir / (('mock_' if args.dry_run else '') + f'search_bench_{method}.json')
  if args.plan_only:
    print(json.dumps(dict(method=method, kernels=len(kernels), horizon=6, beam_width=4, top_k=4,
                          artifact=str(args.model_dir), beam4_cache=str(args.beam4_cache), output=str(out))))
    return 0
  model = load_artifact(args.model_dir)
  helper_args = [] if args.beam4_parallel is None else ['--beam4-parallel', str(args.beam4_parallel)]
  backend = MockBackend() if args.dry_run else JS.SubprocessBackend(args.corpus.resolve(), extra_args=helper_args)
  try:
    searcher = B1Searcher(model, backend, not args.no_calibrate, splits['kernel_to_family'], None if args.dry_run else args.beam4_cache)
    doc = JS.run_search(searcher, kernels, method, out, extra_meta={'dry_run': args.dry_run, 'model_dir': str(args.model_dir)})
  finally: backend.close()
  print(json.dumps(dict(output=str(out), kernels=len(doc['kernels']), errors=doc.get('errors', []))))
  return int(bool(doc.get('errors')))


if __name__ == '__main__': raise SystemExit(main())
