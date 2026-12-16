"""Axis-JEPA latent beam. Run the controller in the lab venv inside nix develop.
Only the helper (and its spawn compile pool) ever imports tinygrad.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import math
import os
from pathlib import Path
import pickle
import subprocess
import sys
from time import perf_counter

if __package__:
  from . import jepa_search as js
else:
  import jepa_search as js

LAB = js.JEPA_LAB


class _Helper(js._Helper):
  pool = None

  def close(self):
    try:
      if self.pool: self.pool.close()
    finally:
      super().close()
    # Stock helper swallows __exit__ failures. Never publish a rejected run.
    if self.guard and not self.guard.report.get('ok'):
      probs = self.guard.report.get('problems') or []
      req_persist = getattr(self.guard, 'require_persistence', True)
      fatal = probs if req_persist else [p for p in probs if 'drift' not in str(p).lower()]
      if fatal: raise RuntimeError(f"guard rejected run: {fatal}")

  def _check_window(self, window):
    window.end()
    gfx, mem, temp, _ = window.drift()
    req_persist = getattr(self.guard, 'require_persistence', True)
    marks = self.guard._marks[self._kernel_marks:]
    for mark in marks:
      if mark['foreign_compute_apps'] or (req_persist and mark['gpu']['persistence_mode'] != 'Enabled'):
        raise RuntimeError('foreign process or persistence disabled')
    # Also reject a step change between heuristic and candidate windows when clocks are locked.
    def drift(clock):
      values = [m['gpu']['clocks.current.'+clock] for m in marks]
      if not values or not all(v and math.isfinite(v) and v > 0 for v in values):
        raise RuntimeError('missing GPU telemetry')
      return 100*(max(values)-min(values))/max(values)
    if req_persist: gfx, mem = max(gfx,drift('graphics')), max(mem,drift('memory'))
    if any(min(sample) <= 0 for sample in window.samples) or temp > 80 or self.timer.gate_timeouts:
      raise RuntimeError(f'invalid GPU window: {window.samples}')
    if req_persist and max(gfx, mem) > 3:
      raise RuntimeError(f'invalid GPU window: {window.samples}')
    return dict(clock_drift_gfx_pct=gfx, clock_drift_mem_pct=mem, max_temp_c=temp, drift_rejected=max(gfx, mem) > 3)

  def load(self, kh):
    import canonicalize as C
    st = self._k(kh)
    kb, W = st['kb'], self.W
    result = dict(median=None, iqr=None, err=None, ok=False)
    htel = dict(clock_drift_gfx_pct=None, clock_drift_mem_pct=None, max_temp_c=None, drift_rejected=False)
    if kb:
      if self.timer.scrub_bytes != 96*1024**2: raise RuntimeError('unexpected scrub size')
      req_persist = getattr(self.guard, 'require_persistence', True)
      if not req_persist:
        # Passive-cooled datacenter GPUs (e.g. fanless 72W Colab L4) can heat-soak past 80C under back-to-back runs.
        # Cool down BEFORE timing starts (outside method_wall_s) only when >76C, then run a 100ms boost-clock warmup pulse.
        from scripts.gpu_guard import query_gpus
        import time as _t
        t_c = _t.monotonic()
        cur_t = float(query_gpus()[0].get('temperature.gpu') or 0)
        if cur_t > 76.0:
          while _t.monotonic() - t_c < 15.0:
            cur_t = float(query_gpus()[0].get('temperature.gpu') or 0)
            if cur_t <= 75.0: break
            _t.sleep(2.0)
        self._loaded_n = getattr(self, '_loaded_n', 0) + 1
        if self._loaded_n == 1 or self._loaded_n % 15 == 0:
          print(f'[zero_ast_helper] loaded {self._loaded_n} temp={cur_t:.0f}C', file=sys.stderr, flush=True)
        self.timer.load(0.10)
      for _attempt in range(1 if req_persist else 2):
        self._kernel_marks = len(self.guard._marks)
        window = W.ClockWindow(self.guard, self.timer)
        window.begin()
        result = kb.check_and_time(kb.heur_prg, kb.heur_tc)
        htel = self._check_window(window)
        if not htel['drift_rejected']: break
      if not result['ok'] or not math.isfinite(result['median']) or result['median'] <= 0:
        raise RuntimeError('unverified heuristic')
    tol = self._tol_meta(kb, kb.heur_tc if kb else False)
    return dict(kernel_hash=kh, model_family=self.index[kh].get('model_family',''), gpu_spec=self.spec,
                heuristic_us=result['median'], heuristic_iqr=result['iqr'], heuristic_num_err=result['err'],
                heuristic_ok=result['ok'] and not htel['drift_rejected'],
                heuristic_drift_rejected=htel['drift_rejected'],
                heuristic_clock_drift_gfx_pct=htel['clock_drift_gfx_pct'],
                heuristic_clock_drift_mem_pct=htel['clock_drift_mem_pct'],
                heuristic_max_temp_c=htel['max_temp_c'],
                heuristic_tc_used=tol['tc_used'], heuristic_tol_atol=tol['tol_atol'],
                heuristic_tol_rtol=tol['tol_rtol'], out_dtypes=tol['out_dtypes'],
                base_graph=base64.b64encode(C.serialize_graph(st['base'])).decode(),
                heur_opts=W.encode_opts_list(st['heur'].applied_opts, st['base']))

  def root_legal(self, kh):
    from tinygrad.codegen.opt.search import get_kernel_actions
    children = get_kernel_actions(self._k(kh)['base'], include_0=False)
    return dict(replays=[self.W.opt_to_replay(s.applied_opts[-1]) for s in children.values()])

  def replay_and_filter(self, kh, candidate_replays, max_valid):
    import canonicalize as C
    base = self._k(kh)['base']
    # Ignore applied_opts metadata when comparing the actual scheduled DAGs.
    seen = {base.ast.replace(arg=None).key}
    verified, graph, full = [], None, 0
    for seq in candidate_replays:
      s = base.copy()
      for depth, action in enumerate(seq):
        # apply_opt may mutate before throwing. Commit only on success, preserving
        # the same range allocator as uninterrupted replay in the compiler.
        try: s.apply_opt(self.W.replay_to_opt(action))
        except Exception:
          s = self._apply(base, seq[:depth])
          seq = seq[:depth]
          break
      else: full += bool(seq)
      if not seq or len(verified) >= max_valid: continue
      key = s.ast.replace(arg=None).key
      if key in seen: continue
      seen.add(key)
      if graph is None: graph = base64.b64encode(C.serialize_graph(s)).decode()
      verified.append(seq)
    return dict(replays=verified, graph=graph, full_legal=full)

  def parallel_compile_and_time(self, kh, replays, compile_workers=8):
    if self.offline: raise RuntimeError('no compilation/timing offline')
    kb, W = self._k(kh)['kb'], self.W
    if W.L2_SCRUB_BYTES != 96*1024**2: raise RuntimeError('unexpected scrub size')
    # tg_worker uses spawn, per-process renderer/sink, compile timeout and
    # worker recycling. No shared mutable tinygrad context or fork after CUDA.
    if not self.pool:
      # Parent has initialized tinygrad already; block device creation in
      # fresh spawn interpreters (including replacement pool workers).
      os.environ['ALLOW_DEVICE_USAGE'] = '0'
      self.pool = W.CompilePool(self.ren, compile_workers)
    compiled = self.pool.run(kh, pickle.dumps(kb.sink), list(enumerate(replays)))
    req_persist = getattr(self.guard, 'require_persistence', True)
    if not req_persist: self.timer.load(0.10)
    results, telemetry = [], {}
    for _attempt in range(1 if req_persist else 2):
      window = W.ClockWindow(self.guard, self.timer)
      window.begin()
      results = []
      for i, seq in enumerate(replays):
        _, blob, ms, _, reason, _ = compiled[i]
        tc = any(a[0] == 'TC' for a in seq)
        row = dict(replay=seq, valid=False, us=None, iqr=None, num_err=None, compile_ms=ms,
                   reason=reason, **self._tol_meta(kb, tc))
        results.append(row)
        if blob is None: continue
        try:
          # Direct, full-grid launch; poisoned outputs vs noopt, then synced
          # CUDA events with a fresh 96 MiB scrub before every repeat.
          m = kb.check_and_time(pickle.loads(blob), tc)
          row.update(us=m['median'], iqr=m['iqr'], num_err=m['err'])
          if not m['ok']: row['reason'] = 'numerical_mismatch'
          elif not math.isfinite(m['median']) or m['median'] <= 0: row['reason'] = 'bad_timing'
          else: row['valid'] = True
        except Exception as exc:
          self.timer.sync()
          row['reason'] = f'error:{type(exc).__name__}:{exc}'
      telemetry = self._check_window(window)
      if not telemetry['drift_rejected']: break
    if telemetry.get('drift_rejected'):
      # Never allow a >3% clock-drifted timing to remain valid or eligible for selection.
      for r in results:
        if r['valid']:
          r['valid'] = False
          r['reason'] = 'clock_drift'
    return dict(results=[dict(r, **telemetry) for r in results])


if __name__ == '__main__' and '--helper' in sys.argv:
  js._Helper = _Helper  # isolated helper interpreter only; reuse stock JSON server
  sys.exit(js.main())

if __name__ != '__mp_main__':  # spawn re-imports this script in the zero-ML venv
  if str(LAB) not in sys.path: sys.path.insert(0, str(LAB))
  import torch
  import torch.nn.functional as F
  from models.axis_jepa import AxisGraphJEPA, collate_axis_graphs, extract_axis_features, rollout_divergence
  from models.counterfactual import CounterfactualCalibrator
  from models.dataset import FeatureScaler, collate_actions, gpu_spec_features, load_splits
  from models.v3_action_vocab import ActionVocab, DEFAULT_VOCAB


class SubprocessBackend(js.SubprocessBackend):
  def __init__(self, corpus, offline=False, repeats=7, warmup=2):
    self.offline = offline
    cmd = [str(js.TG_PY), '-B', str(Path(__file__).resolve()), '--helper', '--corpus', str(Path(corpus).resolve()),
           '--padto', '--repeats', str(repeats), '--warmup', str(warmup)]
    env = dict(os.environ)
    env.setdefault('GPU_GUARD_ALLOW_NO_PERSIST', '0')
    env.setdefault('GPU_GUARD_ALLOW_NAMES', '')
    if offline:
      cmd.append('--offline')
      env['CUDA_VISIBLE_DEVICES'] = ''
    if not (env.get('IN_NIX_SHELL') and env.get('CUDA_PATH')):
      cmd = ['nix','develop','.', '--command', *cmd]
    self.p = subprocess.Popen(cmd, cwd=js.REPO, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=env)
    if not json.loads(self.p.stdout.readline() or '{}').get('ready'):
      self.close()
      raise RuntimeError('helper not ready')

  def root_legal(self, kh): return self._call('root_legal', kh=kh)['replays']

  def replay_and_filter(self, kh, candidate_replays, max_valid):
    return self._call('replay_and_filter', kh=kh, candidate_replays=candidate_replays, max_valid=max_valid)

  def parallel_compile_and_time(self, kh, replays, compile_workers=8):
    return self._call('parallel_compile_and_time', kh=kh, replays=replays, compile_workers=compile_workers)['results']

  def close(self):
    super().close()
    for pipe in (self.p.stdin, self.p.stdout):
      try: pipe.close()
      except BrokenPipeError: pass
    if self.p.wait(): raise RuntimeError('helper failed or GPU guard rejected session')


class LatentPool:
  """All latents and scores stay on device. Decode just R paths and their possible ancestors."""
  def __init__(self, vocab, layers, parents):
    self.vocab = vocab
    self._index = {}
    self.order = []
    if not layers: return
    self.z, paths, stats = (torch.cat(parts) for parts in zip(*layers))
    self.order = stats[:,0].argsort(descending=True, stable=True)
    self.parents = torch.cat(parents) if parents else self.order[:0]
    # IDs and row numbers in this bank are small, exact float32 integers.
    rows = torch.arange(len(paths), device=paths.device)[:,None]
    self.packed = torch.cat((stats, paths.float(), rows), 1)

  def __len__(self): return len(self.order)

  def _fetch(self, indices):
    if not len(indices): return []
    paths = []
    for score,y,p,legal,minimum,cll,*ids,row in self.packed.index_select(0,indices).tolist():
      path = tuple(int(i) for i in ids if i >= 0)
      paths.append(path)
      self._index[path] = dict(row=int(row),score=score,y_hat=y,p_valid=p,p_legal=legal,min_p_legal=minimum,cum_log_legal=cll)
    return paths

  @property
  def by_path(self):
    """Explicit, fully ranked inspection view (not built in the search hot path)."""
    return {path:self._index[path] for path in self._fetch(self.order)}

  def top(self, n, dedup_commuting=False, depth_stratified=False):
    if not len(self): return []
    # Every proper prefix survived beam pruning at its depth. Prefetch those
    # rows in the same D2H transfer for O(1) truncated-leaf lookup.
    if not dedup_commuting and not depth_stratified:
      picked = self.order[:min(len(self.order), n)]
      paths = self._fetch(torch.cat((picked,self.parents)))[:len(picked)]
      return [[self.vocab.decode(i) for i in path] for path in paths]
    fetch_n = min(len(self.order), max(n * 8, 512))
    picked = self.order[:fetch_n]
    paths = self._fetch(torch.cat((picked,self.parents)))[:len(picked)]
    seen, unique = set(), []
    for path in paths:
      if dedup_commuting:
        key = path if any(self.vocab.actions[i]['op_enum'] in (1, 4) for i in path) else tuple(sorted(path))
        if key in seen: continue
        seen.add(key)
      unique.append(path)
    if depth_stratified and unique:
      max_h = max(len(p) for p in unique)
      quota = max(4, n // (max_h + 1))
      by_h = {h: [] for h in range(1, max_h + 1)}
      for p in unique: by_h[len(p)].append(p)
      chosen, chosen_set = [], set()
      for h in range(1, max_h + 1):
        for p in by_h[h][:quota]:
          chosen.append(p); chosen_set.add(p)
      for p in unique:
        if len(chosen) >= n: break
        if p not in chosen_set:
          chosen.append(p); chosen_set.add(p)
      chosen.sort(key=lambda p: -self._index[p]['score'])
      unique = chosen[:n]
    else:
      unique = unique[:n]
    return [[self.vocab.decode(i) for i in path] for path in unique]

  def lookup(self, seq):
    path = tuple(self.vocab.encode(a) for a in seq)
    if path not in self._index: self._fetch(self.order)
    return self._index[path]


def _vocab_axis_meta(vocab):
  v_op = vocab.tensors['op'].tolist()
  v_ax = vocab.tensors['axis'].tolist()
  v_stgt = [int(a.get('split_target_axis_type', -1)) for a in vocab.actions]
  v_split_amt = [int(r[2]['t'][0]) if r[0] == 'SPLIT' and isinstance(r[2], dict) and 't' in r[2] else 0 for r in vocab.replays]
  v_pad_amt = [int(r[2]) if r[0] == 'PADTO' and isinstance(r[2], int) else 0 for r in vocab.replays]
  v_swap_dst = [int(r[2]) if r[0] == 'SWAP' and isinstance(r[2], int) else -1 for r in vocab.replays]
  return v_op, v_ax, v_stgt, v_split_amt, v_pad_amt, v_swap_dst


def _step_axis_state(state, aid, meta):
  """Pure zero-AST axis (axis_type, is_reduce, length, order_id) update matching postrange.Scheduler.rngs."""
  if not state: return None
  v_op, v_ax, v_stgt, v_split_amt, v_pad_amt, v_swap_dst = meta
  op = v_op[aid]
  if op == 1: return None  # TC alters axis layout; fall back to neural policy legality after TC
  ax = v_ax[aid]
  if not 0 <= ax < len(state): return None
  st = list(state)
  at, red, sz, oid = st[ax]
  if op == 3:
    m = v_pad_amt[aid]
    if m > 1: st[ax] = (at, red, ((sz + m - 1) // m) * m, oid)
  elif op == 4:
    dst = v_swap_dst[aid]
    if 0 <= dst < len(st):
      at2, red2, sz2, oid2 = st[dst]
      st[ax], st[dst] = (at2, red2, sz2, oid), (at, red, sz, oid2)
  elif op == 2:
    amt, nt = v_split_amt[aid], v_stgt[aid]
    if nt > 0:
      if amt == 0 or amt >= sz: st[ax] = (nt, red, sz, oid)
      else:
        st[ax] = (at, red, max(1, sz // amt), oid)
        st.append((nt, red, amt, max(x[3] for x in st) + 1))
      st.sort(key=lambda x: (bool(x[1] and x[0] in (5, 7)), x[0], x[3]))
  return st[:16]


def _grammar_legal_mask(st, meta):
  """Exact zero-AST OptOps divisibility & axis-type legality mask (postrange.py invariants, zero UOp ASTs)."""
  v_op, v_ax, v_stgt, v_split_amt, v_pad_amt, v_swap_dst = meta
  n = len(st)
  loc_prod, up_prod, has_grp = 1, 1, False
  for at, red, sz, _ in st:
    if at in (3, 4): loc_prod *= sz
    if at == 7 and not red: up_prod *= sz
    if at == 3 and red: has_grp = True
  mask = [False] * len(v_op)
  for i, op in enumerate(v_op):
    if op == 1: continue  # TC only legal at h=0
    ax = v_ax[i]
    if not 0 <= ax < n: continue
    at, red, sz, _ = st[ax]
    if op == 2:
      nt = v_stgt[i]
      if nt == 7 and at not in (2, 3, 5): continue
      if nt == 3 and at not in (2, 5): continue
      if nt not in (3, 7): continue
      amt = v_split_amt[i]
      eff = sz if amt == 0 else amt
      if eff <= 1 or eff > sz or (amt > 0 and sz % amt != 0): continue
      if nt == 7:
        if (red and eff > 32) or (not red and (eff > 16 or up_prod * eff > 256)): continue
        if not red and has_grp and loc_prod * up_prod * eff * 4 > 49152: continue
      else:
        if loc_prod * eff > 1024: continue
        if (red or has_grp) and loc_prod * up_prod * eff * 4 > 49152: continue
      mask[i] = True
    elif op == 3:
      pm = v_pad_amt[i]
      if pm <= 1 or at in (4, 7) or sz % pm == 0: continue
      nsz = ((sz + pm - 1) // pm) * pm
      if sz <= nsz // 4: continue
      mask[i] = True
    elif op == 4:
      dst = v_swap_dst[i]
      if 0 <= dst < n and dst != ax and at == 2 and st[dst][0] == 2:
        mask[i] = True
  return mask


def zero_ast_beam_rollout(model, root, vocab, *, root_legal=None, root_graph=None, beam_width=24, branch_factor=24,
                          horizon=4, score_mode='weighted', alpha_valid=.25, alpha_legal=.25, min_legal_prob=.15,
                          dedup_commuting=True, mask_tc_after_root=True, grammar_mask=True, scaler=None, gpu_spec=None):
  """root: graph dict or pre-encoded (Z_0, mask_0). None root_legal means pure policy."""
  with torch.inference_mode():
    if isinstance(root, dict):
      if root_graph is None: root_graph = root
      batch = collate_axis_graphs([root], [gpu_spec_features(gpu_spec if gpu_spec is not None else [0.]*8)], scaler)
      root = model.encode(batch.to(next(model.parameters()).device))
    z0, mask0 = root
    if len(z0) != 1 or min(beam_width, branch_factor, horizon) < 1: raise ValueError('invalid beam shape')
    if score_mode not in ('weighted','critic_only'): raise ValueError(score_mode)
    if not 0. <= min_legal_prob <= 1.: raise ValueError('invalid min_legal_prob')
    device = z0.device
    seed = None if root_legal is None else vocab.legal_mask_from_replays(root_legal)
    first = len(vocab) if seed is None else int(seed.sum())
    if not first: return LatentPool(vocab, [], [])
    meta = _vocab_axis_meta(vocab)
    v_op, v_ax = meta[0], meta[1]
    actions = {k:v.to(device) for k,v in vocab.tensors.items()}
    tc_mask = actions['op'] == 1
    init_state = None
    if root_graph is not None:
      gf = root_graph.get('graph_features', {})
      rows_st = [(int(t), int(bool(r)), int(s), i) for i, (s, t, r) in enumerate(
          zip(gf.get('full_shape', []), gf.get('axis_types', []), gf.get('reduce_mask', [])))][:16]
      if rows_st:
        rows_st.sort(key=lambda x: (bool(x[1] and x[0] in (5, 7)), x[0], x[3]))
        init_state = rows_st
    static_embeddings = None if init_state is not None else model.action_encoder(actions)
    z, minimum, cum_log_l = z0, z0.new_ones(1), z0.new_zeros(1)
    history = torch.empty((1,0), device=device, dtype=torch.long)
    beam_states = [init_state]
    layers, parents, offset = [], [], 0
    horizon = min(horizon,len(vocab))
    for h in range(horizon):
      # Canonical IDs are unique replay triples. Mask TC at h >= 1 and enforce exact
      # zero-AST integer OptOps grammar on tracked non-TC beam states.
      logits = model.policy(z)
      if h == 0 and seed is not None: logits.masked_fill_(~seed.to(device), -torch.inf)
      if h:
        if mask_tc_after_root: logits.masked_fill_(tc_mask[None, :], -torch.inf)
        logits.scatter_(1, history, -torch.inf)
        if grammar_mask and any(st is not None for st in beam_states):
          grows = [_grammar_legal_mask(st, meta) if st is not None else [True] * len(vocab) for st in beam_states]
          gm_t = torch.tensor(grows, device=device, dtype=torch.bool)
          has_any = gm_t.any(dim=1)
          logits = torch.where(has_any[:, None] & (~gm_t), torch.full_like(logits, -torch.inf), logits)
      if h == 0 and seed is not None:
        m = first  # never truncate exact legal root actions (preserves rare TC)
      elif h == 0 and seed is None:
        m = min(max(branch_factor, 64), len(vocab))
      else:
        avail = int(logits.isfinite().sum(dim=1).max().item()) if (mask_tc_after_root or grammar_mask) else (len(vocab) - h)
        m = min(branch_factor, avail)
        if m <= 0: break
      values, idx = logits.topk(m, dim=1)
      flat_v = values.flatten()
      ok_mask = flat_v.isfinite()
      if not ok_mask.any(): break
      ids = idx.flatten()[ok_mask]
      parent = torch.arange(len(z), device=device).repeat_interleave(m)[ok_mask]
      flat_v = flat_v[ok_mask]
      if h == 0 and seed is not None:
        legal = torch.ones_like(ids, dtype=z0.dtype)
        step_log_l = torch.zeros_like(ids, dtype=z0.dtype)
      else:
        legal = flat_v.sigmoid()
        step_log_l = F.logsigmoid(flat_v)
      seq = torch.cat((history.index_select(0,parent), ids[:,None]),1)
      ids_l, par_l = ids.tolist(), parent.tolist()
      if init_state is not None:
        act_full = {k: actions[k].index_select(0, ids) for k in actions}
        dyn_at, dyn_red = act_full['axis_type'].tolist(), act_full['is_reduce'].tolist()
        for ci, (pi, aid) in enumerate(zip(par_l, ids_l)):
          st = beam_states[pi]
          if st is not None and v_op[aid] != 1:
            ax = v_ax[aid]
            if 0 <= ax < len(st):
              at, red, _, _ = st[ax]
              if at > 0: dyn_at[ci] = min(9, at + 1)
              dyn_red[ci] = float(red)
        act_full['axis_type'] = torch.tensor(dyn_at, device=device, dtype=torch.long)
        act_full['is_reduce'] = torch.tensor(dyn_red, device=device, dtype=torch.float32)
        a_emb = model.action_encoder(act_full)
        act = {k: act_full[k] for k in ('axis', 'op', 'swap_dst')}
      else:
        a_emb = static_embeddings.index_select(0, ids)
        act = {k: actions[k].index_select(0, ids) for k in ('axis', 'op', 'swap_dst')}
      child, active = model.predictor.step(z.index_select(0,parent), a_emb, act)
      y, valid = model.critic(child, z0.expand_as(child), active > 0, mask0.expand(len(ids),-1))
      cll = cum_log_l.index_select(0,parent) + step_log_l
      worst = torch.minimum(minimum.index_select(0,parent), legal)
      if score_mode == 'critic_only':
        score = y
      else:
        exact_child = torch.tensor([grammar_mask and beam_states[pi] is not None for pi in par_l], device=device)
        # Grammar-enforced non-TC children are already arithmetically legal; keep a tiny 0.05 policy tie-break.
        eff_alpha_l = torch.where(exact_child, torch.full_like(cll, min(alpha_legal, 0.05)), torch.full_like(cll, alpha_legal))
        score = y + alpha_valid*F.logsigmoid(valid) + eff_alpha_l*cll
        if min_legal_prob > 0.:
          score = torch.where((~exact_child) & (worst < min_legal_prob), score - 20., score)
      stats = torch.stack((score,y,valid.sigmoid(),legal,worst,cll),1)
      layers.append((child,F.pad(seq,(0,horizon-h-1),value=-1),stats))
      if h+1 == horizon: break
      if dedup_commuting:
        order = score.argsort(descending=True, stable=True).tolist()
        seen_k, keep_l = set(), []
        seq_l = seq.tolist()
        for r_i in order:
          p = tuple(seq_l[r_i])
          key = p if any(v_op[a] in (1, 4) for a in p) else tuple(sorted(p))
          if key in seen_k: continue
          seen_k.add(key)
          keep_l.append(r_i)
          if len(keep_l) >= beam_width: break
        keep = torch.tensor(keep_l, device=device, dtype=torch.long)
      else:
        keep = score.topk(min(beam_width,len(ids))).indices
      if init_state is not None:
        keep_idx = keep.tolist()
        beam_states = [_step_axis_state(beam_states[par_l[r_i]], ids_l[r_i], meta) for r_i in keep_idx]
      parents.append(keep+offset)
      offset += len(ids)
      z, history, minimum, cum_log_l = (x.index_select(0,keep) for x in (child,seq,worst,cll))
    return LatentPool(vocab,layers,parents)


def _legacy_replay(backend, kh, seqs):
  """Compatibility with whole_model_crossover_bench's restricted validation RPC."""
  results = backend.validate(kh,seqs)
  valid = [q for q,r in zip(seqs,results,strict=True) if r['ok']]
  graph = backend.validate(kh,valid[:1],with_graphs=True)[0]['graph'] if valid else None
  return dict(replays=valid, full_legal=len(valid), graph=graph)


def _baseline(cache, kh, heuristic):
  row = cache.get(kh)
  if not row: return {}, None
  return row, row['us'] if row.get('valid') and row.get('us') else heuristic


class ZeroAstBeamSearcher:
  """Same search_kernel(kh, beam4=False) and verified winner contract as JepaBeamSearcher."""
  role, mode = 'C', 'zero_ast'
  _v21, timing_breakdown, selective_calibration = False, True, None  # js.run_search protocol

  def __init__(self, model, scaler, backend, vocab, *, beam_width=24, horizon=4, branch_factor=24,
               seed_root_legal=True, pure_zero_ast=False, score_mode='weighted', alpha_valid=.25, alpha_legal=.25,
               min_legal_prob=.15, dedup_commuting=True, top_k=2, replay_buffer=64, compile_workers=8, calibrate=False,
               selective_mode='none', selective_expand_k=6, tau_val=None, beam4_cache=None, beam16_cache=None,
               kernel_to_family=None):
    if min(beam_width,horizon,branch_factor,top_k,replay_buffer,compile_workers) < 1: raise ValueError('expected positive sizes')
    if selective_mode not in ('none','expand_k'): raise ValueError(selective_mode)
    if selective_mode == 'expand_k' and (tau_val is None or not math.isfinite(tau_val) or selective_expand_k < top_k):
      raise ValueError('expand_k requires a finite threshold and expand_k >= top_k')
    self.model, self.scaler, self.backend, self.vocab = model.eval(), scaler, backend, vocab
    self.device = next(model.parameters()).device
    self.beam_width, self.horizon, self.branch_factor = beam_width, horizon, branch_factor
    self.dedup_commuting = dedup_commuting
    self.rollout = dict(beam_width=beam_width,horizon=horizon,branch_factor=branch_factor,
                        score_mode=score_mode,alpha_valid=alpha_valid,alpha_legal=alpha_legal,
                        min_legal_prob=min_legal_prob,dedup_commuting=dedup_commuting)
    self.seed = seed_root_legal and not pure_zero_ast
    self.top_k, self.replay_buffer = top_k, replay_buffer
    self.compile_workers, self.calibrate = compile_workers, calibrate
    self.selective_mode, self.selective_expand_k, self.selective_tau = selective_mode, selective_expand_k, tau_val
    self.beam4_cache, self.beam16_cache = beam4_cache or {}, beam16_cache or {}
    self.k2f = kernel_to_family or {}

  def _stamp(self):
    if self.device.type == 'cuda': torch.cuda.synchronize(self.device)
    return perf_counter()

  def _encode_graph(self, graph, spec):
    batch = collate_axis_graphs([graph],[gpu_spec_features(spec)],self.scaler)
    return self.model.encode(batch.to(self.device))

  def _encode(self, blob, spec):
    return self._encode_graph(js._decode(blob), spec)

  def _time(self, kh, seqs):
    if hasattr(self.backend,'parallel_compile_and_time'):
      return self.backend.parallel_compile_and_time(kh,seqs,self.compile_workers)
    return self.backend.time(kh,seqs)

  def _calibrate(self, info, root, pool, verified, first):
    # Anchor 1: heuristic, y_obs=0. Anchor 2: first verified pick (included
    # in K). Unit global tokens give squared distance 2*(1-cosine).
    cal = CounterfactualCalibrator(mode='similarity')
    z0,m0 = root
    z,mask = root
    if info['heur_opts']:
      a = {k:v.to(self.device) for k,v in collate_actions(info['heur_opts']).items()}
      for i,emb in enumerate(self.model.action_encoder(a).split(1)):
        z,active = self.model.predictor.step(z,emb,{k:v[i:i+1] for k,v in a.items()})
        mask = active > 0
    yh,_ = self.model.critic(z,z0,mask,m0)
    cal.add_anchor(0.,yh.item(),feat=F.normalize(z[:,0],dim=-1)[0].cpu().numpy())
    candidates = [pool.lookup(q) for q in verified]
    feats = F.normalize(pool.z[[c['row'] for c in candidates],0],dim=-1).cpu().numpy()
    obs = math.log(info['heuristic_us']/first['us']) if first['valid'] else -3.
    cal.add_anchor(obs,candidates[0]['y_hat'],feat=feats[0])
    score = cal.calibrate([c['score'] for c in candidates],feats)
    return [verified[i] for i in sorted(range(1,len(verified)),key=lambda i:-score[i])]

  def search_kernel(self, kh, beam4=True):
    with torch.inference_mode(): return self._search(kh,beam4)

  def _search(self, kh, beam4):
    start = self._stamp()
    info = self.backend.load(kh)
    t0 = self._stamp()
    base_graph = js._decode(info['base_graph'])
    root = self._encode_graph(base_graph,info['gpu_spec'])
    t1 = self._stamp()
    legal = None
    if self.seed:
      if hasattr(self.backend,'root_legal'): legal = self.backend.root_legal(kh)
      else: legal = [r['replay'][-1] for r in self.backend.expand(kh,[],with_graphs=False)]
    t2 = self._stamp()
    pool = zero_ast_beam_rollout(self.model,root,self.vocab,root_legal=legal,root_graph=base_graph,**self.rollout)
    seqs = pool.top(self.replay_buffer, dedup_commuting=self.dedup_commuting, depth_stratified=True)
    t3 = self._stamp()
    if hasattr(self.backend,'replay_and_filter'):
      replay = self.backend.replay_and_filter(kh,seqs,self.replay_buffer)
    else: replay = _legacy_replay(self.backend,kh,seqs)
    verified = replay['replays']
    t4 = self._stamp()
    top, div, depth = None, None, None
    if verified:
      top = verified[0]
      depth = len(top)
      row = pool.lookup(top)['row']
      true,mask = self._encode(replay['graph'],info['gpu_spec'])
      div = rollout_divergence(pool.z[row:row+1],true,depth,mask).item()
      if not math.isfinite(div): raise ValueError('nonfinite rollout divergence')
    escalate = self.selective_mode == 'expand_k' and div is not None and div > self.selective_tau
    k = self.selective_expand_k if escalate else self.top_k
    t5 = self._stamp()
    timed, cal_s = [], 0.
    offline = getattr(self.backend,'offline',False)
    if verified and not offline:
      if self.calibrate and k > 1 and len(verified) > 1:
        timed = self._time(kh,verified[:1])
        before = self._stamp()
        remaining = self._calibrate(info,root,pool,verified,timed[0])
        cal_s = self._stamp()-before
        timed.extend(self._time(kh,remaining[:k-1]))
      else: timed = self._time(kh,verified[:k])
    end = self._stamp()
    wall, compile_s = end-t0, (end-t5-cal_s if timed else 0.)
    infer, ast = t1-t0 + (t3-t2) + (t5-t4) + cal_s, t2-t1 + (t4-t3)
    heur = info['heuristic_us']
    ok = [r for r in timed if r['valid'] and not r.get('drift_rejected')]
    winner = min(ok,key=lambda r:r['us'],default=None)
    fallback = winner is None or (heur is not None and winner['us'] >= heur)
    selected = (dict(us=heur,valid=info['heuristic_ok'],replay=[],out_dtypes=info['out_dtypes'],
                     clock_drift_gfx_pct=info.get('heuristic_clock_drift_gfx_pct'),
                     clock_drift_mem_pct=info.get('heuristic_clock_drift_mem_pct'),
                     max_temp_c=info.get('heuristic_max_temp_c'),
                     drift_rejected=bool(info.get('heuristic_drift_rejected')),
                     **{key:info['heuristic_'+key] for key in ('tc_used','tol_atol','tol_rtol','num_err')})
                if fallback else winner)
    sel_drift = bool(selected.get('drift_rejected')) or bool(info.get('heuristic_drift_rejected'))
    errors = [r['num_err'] for r in [*ok,selected] if r.get('num_err') is not None]
    best = selected['us']
    speedup = heur/best if heur and best else None
    b4,u4 = _baseline(self.beam4_cache if beam4 else {},kh,heur)
    b16,u16 = _baseline(self.beam16_cache,kh,heur)
    rec = dict(kernel_hash=kh,model_family=self.k2f.get(kh) or info['model_family'],offline=offline,
                heuristic_us=heur,heuristic_iqr=info.get('heuristic_iqr'),beam4_best_us=u4,beam16_best_us=u16,
                beam4_valid=b4.get('valid'),beam4_cached=bool(b4),beam4_wall_s=b4.get('wall_s'),
                beam4_parallel=b4.get('parallel'),beam4_reason=b4.get('reason'),beam16_wall_s=b16.get('wall_s'),
                beam4_heuristic_us_ratio=heur/b4['heuristic_us'] if heur and b4.get('heuristic_us') else None,
                beam4_speedup_fraction=(speedup-1)/(heur/u4-1) if speedup and u4 and heur>u4 else None,
                wall_time_fraction=wall/b4['wall_s'] if b4.get('wall_s') else None,
                method_best_us=best,method_wall_s=wall,speedup_vs_heuristic=speedup,num_compiled=len(timed),
                timed=timed,valid=bool(selected['valid']) and not offline and not sel_drift,
                selected_replay=selected['replay'],fallback_heuristic=fallback,drift_rejected=sel_drift,
                num_err_max=max(errors,default=None),tc_used=selected['tc_used'],
                num_tol_atol=selected['tol_atol'],num_tol_rtol=selected['tol_rtol'],out_dtypes=selected['out_dtypes'],
                top1_div=div,top1_H=depth,top1_replay=top,top1_div_s=t5-t4,top1_reldiv=None,
                div_raw=div*depth if top else None,div_norm=div,signal_value=div,selective_signal='divergence',
                selective_norm='per_step',selective_mode=self.selective_mode,tau_val=self.selective_tau,
                tau_effective=self.selective_tau,escalated=escalate,selective_k_used=k,lookahead_s=t5-t0,
                pre_escalation_top1_div=div if escalate else None,escalation_reason='div/H > tau' if escalate else None,
                load_s=t0-start,encode_root_s=t1-t0,root_legal_s=t2-t1,latent_beam_gpu_s=t3-t2,leaf_replay_s=t4-t3,
                div_check_s=t5-t4,calibration_s=cal_s,compile_and_time_s=compile_s,total_search_s=wall,
                model_infer_s=infer,ast_materialize_s=ast,beam4_call_s=0.,other_s=max(0.,wall-infer-ast-compile_s),
                candidates_explored_latent=len(pool),num_candidates_scored=len(pool),num_replayed=len(seqs),
                num_verified=len(verified),replay_legal_rate=replay['full_legal']/len(seqs) if seqs else 0.)
    for tk in ('clock_drift_gfx_pct','clock_drift_mem_pct','max_temp_c'):
      if selected.get(tk) is not None: rec[tk] = selected[tk]
    return rec


def calibrate_selective_tau(model, scaler, vocab, val_lance, splits, q):
  """Same per-kernel top rollout and true-axis div/H as train_v3.divergence_metrics."""
  from models.train_v3 import AxisStore, evaluate
  if not 0 <= q <= 1: raise ValueError('invalid val quantile')
  rows, meta = js.load_val_rows_only(val_lance,splits)
  store = AxisStore(rows,'val',vocab,load_splits(splits).get('kernel_to_family',{}))
  args = argparse.Namespace(batch_size=64,seed=0,device=next(model.parameters()).device,top_k=[])
  _, predictions = evaluate(model,store,scaler,args)
  picks = {}
  for r in predictions:
    if r['divergence'] is None: continue
    key = r['kernel_hash']
    if key not in picks or r['latent_rollout'] > picks[key]['latent_rollout']: picks[key] = r
  if not picks: raise ValueError('no validation divergence samples')
  values = torch.tensor([p['divergence'] for p in picks.values()],dtype=torch.float64)
  tau = torch.quantile(values,float(q)).item()
  return tau,dict(meta,q_val=q,tau_val=tau,n_val_kernels_with_div=len(picks))


def load_checkpoint(path, vocab_path, splits):
  digest = hashlib.sha256(Path(splits).read_bytes()).hexdigest()
  ck = torch.load(path,map_location='cpu',weights_only=True) if path else None
  if ck and (ck['splits_sha256'] != digest or ck['scaler']['fit_split'] != 'train'):
    raise ValueError('incompatible splits or non-train scaler')
  vocab = ActionVocab(ck['action_vocab']) if ck else ActionVocab.load(vocab_path or DEFAULT_VOCAB,digest)
  if ck and vocab_path and ActionVocab.load(vocab_path,digest).state_dict() != vocab.state_dict():
    raise ValueError('vocab does not match checkpoint')
  cfg = ck['config'] if ck else dict(d_model=32,d_action=16,layers=1,heads=4,sig_num_slices=8)
  model = AxisGraphJEPA(vocab,**cfg)
  if ck: model.load_state_dict(ck['model'])
  return model.eval(), FeatureScaler.from_state(ck['scaler']) if ck else None, vocab


def main(argv=None):
  p = argparse.ArgumentParser(description=__doc__)
  for name in ('checkpoint','vocab','beam4-cache','beam16-cache','out-file','val-lance'):
    p.add_argument('--'+name,type=Path)
  p.add_argument('--kernels',type=Path,required=True,help='JSON list of hashes or kernel records')
  p.add_argument('--corpus',type=Path,default=LAB/'data/phase1_corpus')
  p.add_argument('--splits',type=Path,default=LAB/'data/splits.json')
  p.add_argument('--out-dir',type=Path,default=LAB/'runs/v3')
  p.add_argument('--offline',action='store_true',help='CPU replay only, no compile, timing or numerical claims')
  p.add_argument('--device',choices=['cuda','cpu'])
  p.add_argument('--seed-root-legal',action=argparse.BooleanOptionalAction,default=True)
  p.add_argument('--pure-zero-ast',action='store_true')
  p.add_argument('--calibrate',action=argparse.BooleanOptionalAction,default=False)
  p.add_argument('--score-mode',choices=['weighted','critic_only'],default='weighted')
  p.add_argument('--alpha-valid',type=float,default=.25)
  p.add_argument('--alpha-legal',type=float,default=.25)
  p.add_argument('--min-legal-prob',type=float,default=.15)
  p.add_argument('--dedup-commuting',action=argparse.BooleanOptionalAction,default=True)
  p.add_argument('--selective-mode',choices=['none','expand_k'],default='none')
  p.add_argument('--selective-q-val',type=float,default=.90)
  p.add_argument('--tau-val',type=float)
  for key,n in [('beam-width',24),('horizon',4),('branch-factor',24),('top-k',2),('selective-expand-k',6),
                ('replay-buffer',64),('compile-workers',8),('repeats',7),('warmup',2)]:
    p.add_argument('--'+key,type=int,default=n)
  a = p.parse_args(argv)
  if not a.offline and not a.checkpoint: p.error('--checkpoint required for live search')
  if a.offline and a.device == 'cuda': p.error('--offline requires CPU')
  if a.repeats < 3 or a.warmup < 1: p.error('need >=3 repeats and >=1 warmup')
  a.device = a.device or ('cpu' if a.offline else 'cuda')
  method = f'jepa_zero_ast_k{a.top_k}' + ('_cal' if a.calibrate else '_nocal')
  out = (a.out_dir/(a.out_file or f'search_bench_{method}.json')).resolve()
  if ('virgin' in str(out).lower() or out.name == 'splits.json' or
      any(out == path.resolve() for key,path in vars(a).items() if isinstance(path,Path) and key != 'out_file')):
    p.error('refusing to overwrite protected file')
  sp = load_splits(a.splits)
  keys = json.loads(a.kernels.read_text())
  if isinstance(keys,dict): keys = keys.get('kernels',keys)
  kernels = [r['kernel_hash'] if isinstance(r,dict) else r for r in keys]
  torch.set_num_threads(2)
  torch.manual_seed(0)
  model,scaler,vocab = load_checkpoint(a.checkpoint,a.vocab,a.splits)
  # Hold the helper's guard for the entire CUDA lifetime, including VAL inference.
  backend = SubprocessBackend(a.corpus,a.offline,a.repeats,a.warmup)
  try:
    model.to(a.device)
    tau, calibration = a.tau_val, None
    if a.selective_mode == 'expand_k' and tau is None:
      tau,calibration = calibrate_selective_tau(model,scaler,vocab,a.val_lance or js.default_val_lance(),a.splits,a.selective_q_val)
    search = ZeroAstBeamSearcher(model,scaler,backend,vocab,beam_width=a.beam_width,branch_factor=a.branch_factor,
      horizon=a.horizon,seed_root_legal=a.seed_root_legal,pure_zero_ast=a.pure_zero_ast,score_mode=a.score_mode,
      alpha_valid=a.alpha_valid,alpha_legal=a.alpha_legal,min_legal_prob=a.min_legal_prob,
      dedup_commuting=a.dedup_commuting,top_k=a.top_k,replay_buffer=a.replay_buffer,
      compile_workers=a.compile_workers,calibrate=a.calibrate,selective_mode=a.selective_mode,
      selective_expand_k=a.selective_expand_k,tau_val=tau,kernel_to_family=sp.get('kernel_to_family'),
      beam4_cache=json.loads(a.beam4_cache.read_text()) if a.beam4_cache else None,
      beam16_cache=json.loads(a.beam16_cache.read_text()) if a.beam16_cache else None)
    search.selective_calibration = calibration
    meta = dict(device=a.device,offline=a.offline,seed_root_legal=search.seed,compile_workers=a.compile_workers,
                replay_buffer=a.replay_buffer,checkpoint=str(a.checkpoint) if a.checkpoint else None,**search.rollout)
    if a.checkpoint: meta.update(js.checkpoint_meta(a.checkpoint,model))
    result = js.run_search(search,kernels,method,extra_meta=meta)
    result['selective'].update(div_definition='mean true-active token L2 / H',signal='divergence',norm='per_step')
    result['timing_breakdown_fields'] += ['encode_root_s','root_legal_s','latent_beam_gpu_s','leaf_replay_s','div_check_s','calibration_s']
  finally: backend.close()
  out.parent.mkdir(parents=True,exist_ok=True)
  out.write_text(json.dumps(result,indent=1,allow_nan=False)+'\n')
  print(json.dumps(dict(out=str(out),kernels=len(result['kernels']),errors=result.get('errors',[]))))
  return int(bool(result.get('errors')))


if __name__ == '__main__': sys.exit(main())
