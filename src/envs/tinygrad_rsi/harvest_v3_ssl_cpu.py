#!/usr/bin/env python3
"""V3 CPU-only SSL harvest. Run from the flake shell using the lab Python.

Each Lance commit contains whole kernels. Legal replays are dense, and the
aligned legal_opt_actions_json list is stored on one sibling per parent.
Vocabulary counts are legal occurrences, not multiplied by sibling count.
"""
from __future__ import annotations

import argparse, base64, hashlib, json, os, pickle, random, subprocess, sys, tempfile, uuid
from collections import Counter
from pathlib import Path

if __package__:
  from . import harvest_unlabeled_cpu as cpu
else:
  import harvest_unlabeled_cpu as cpu

LAB = cpu.JEPA_LAB
DATA = LAB / 'data'
PRETRAIN_FAMILIES = cpu.PRETRAIN_FAMILIES
EXCLUDED_FAMILIES = cpu.EXCLUDED_FAMILIES
CORPORA = ('phase1_corpus', 'track_c_pretrain_corpus')


def compact(value):
  return json.dumps(value, separators=(',', ':'), allow_nan=False)


def select_kernels(corpora, splits, limit=0):
  """Independently resolve hashes to trusted index records in both processes."""
  raw = splits.read_bytes()
  sp = json.loads(raw)['splits']
  def hashes(name):
    return {x['kernel_hash'] if isinstance(x, dict) else x for x in sp[name]}
  heldout = hashes('val') | hashes('test_ood')
  train = hashes('train')
  allowed, rejected = {}, Counter()
  for path in corpora:
    path = path.resolve()
    if path.name not in CORPORA: raise ValueError(f'unapproved corpus: {path}')
    for k in json.loads((path / 'index.json').read_text())['kernels']:
      kh, fam = k['kernel_hash'], k['model_family']
      if kh in heldout: rejected['heldout'] += 1
      elif fam in EXCLUDED_FAMILIES: rejected['excluded'] += 1
      elif path.name == CORPORA[0] and kh not in train: rejected['not_train'] += 1
      elif path.name == CORPORA[1] and fam not in PRETRAIN_FAMILIES: rejected['not_pretrain'] += 1
      elif kh in allowed: rejected['duplicate'] += 1
      else: allowed[kh] = (path, k)
  if limit:
    keys = list(allowed)
    random.Random(0).shuffle(keys)
    allowed = {h: allowed[h] for h in sorted(keys[:limit])}
  if heldout.intersection(allowed) or any(k['model_family'] in EXCLUDED_FAMILIES for _, k in allowed.values()):
    raise ValueError('leakage guard failed')
  return allowed, dict(excluded_families=EXCLUDED_FAMILIES, splits_sha256=hashlib.sha256(raw).hexdigest(),
                       n_val_test_overlap=0, n_excluded=0, rejected=rejected)


def expand(task):
  import canonicalize as C
  from tinygrad import Device
  from tinygrad.codegen.opt.postrange import Scheduler
  from tinygrad.codegen.opt.search import get_kernel_actions
  path, k, args = task
  kh = k['kernel_hash']
  ast = pickle.loads((path / k['ast_file']).read_bytes())
  if C.canonicalize_ast(ast)['kernel_hash'] != kh: raise ValueError(f'AST hash mismatch: {kh}')
  ren = cpu._W['ren']
  root = Scheduler(cpu.preopt_sink(ast, ren), ren)
  root.convert_weak_to_global()
  rng = random.Random(int(hashlib.sha256(f'{kh}:{args.seed}'.encode()).hexdigest()[:12], 16))
  groups = []

  def record(parent, prefix, graph, step):
    kids = list(get_kernel_actions(parent, include_0=False).values())
    if not kids: return []
    opts = [s.applied_opts[-1] for s in kids]
    legal = [cpu.opt_to_replay(a) for a in opts]
    actions = [C.encode_opt_action(a, parent) for a in opts]
    indices = {id(s): i for i, s in enumerate(kids)}
    children, next_states = [], []
    for child in cpu._stratified(kids, args.widths[step], rng):
      i = indices[id(child)]
      blob = base64.b64encode(C.serialize_graph(child)).decode()
      children.append((i, blob))
      next_states.append((child, prefix + [dict(actions[i], replay=legal[i])], blob))
    groups.append(dict(prefix=prefix, graph=graph, legal=legal, actions=actions, children=children))
    return next_states

  def choose(states, n):
    by_id = {id(s[0]): s for s in states}
    return [by_id[id(s)] for s in cpu._stratified([x[0] for x in states], n, rng)]

  roots = record(root, [], base64.b64encode(C.serialize_graph(root)).decode(), 0)
  # One default pass is capped at 182 rows. Reuse the root enumeration,
  # never the same root edge, to reach the corpus budget even on sparse trees.
  while roots and args.beams:
    frontier = choose(roots, args.beams[0])
    used = {id(s[0]) for s in frontier}
    roots = [s for s in roots if id(s[0]) not in used]
    for step in range(1, len(args.widths)):
      states = [s for p in frontier for s in record(*p, step)]
      if not states or step == len(args.beams): break
      frontier = choose(states, args.beams[step])
    if sum(len(g['children']) for g in groups) >= args.target_rows: break
  opened = sorted(Device._opened_devices)
  return dict(kernel_hash=kh, groups=groups, opened=opened, dev=os.environ['DEV'], cvd=os.environ['CUDA_VISIBLE_DEVICES'])


def worker(args, allowed):
  import multiprocessing as mp
  os.environ.update(DEV='NULL', CUDA_VISIBLE_DEVICES='', BEAM_PADTO=str(int(args.padto)),
                    BEAM_UPCAST_MAX='256', BEAM_LOCAL_MAX='1024')
  keys = json.load(sys.stdin)
  if len(set(keys)) != len(keys) or not set(keys) <= allowed.keys(): raise ValueError('unapproved worker kernel')
  out, sys.stdout = sys.stdout, sys.stderr
  with mp.get_context('spawn').Pool(min(args.workers, len(keys)), cpu._init_worker, ('sm_120',), maxtasksperchild=64) as pool:
    for res in pool.imap_unordered(expand, [(*allowed[h], args) for h in keys]):
      print(compact(res), file=out, flush=True)


def schema_for(args, proof):
  import pyarrow as pa
  from lance_schema import TRACES_SCHEMA
  config = dict(version=1, sha=proof['splits_sha256'], widths=args.widths, beams=args.beams,
                seed=args.seed, padto=args.padto, target_rows=args.target_rows)
  return pa.schema([*TRACES_SCHEMA, ('labeled', pa.bool_()), ('source', pa.string()), ('parent_replay_json', pa.string()),
                    ('legal_replays_json', pa.string()), ('legal_opt_actions_json', pa.string())], metadata={'v3': compact(config)})


def rows(result, fam, spec, gpu_id, seed):
  kh = result['kernel_hash']
  for group in result['groups']:
    prefix, legal, actions = group['prefix'], group['legal'], group['actions']
    parent = [x['replay'] for x in prefix]
    graph = base64.b64decode(group['graph'])
    labels = compact(legal)
    for j, (i, blob) in enumerate(group['children']):
      seq = parent + [legal[i]]
      yield dict(transition_id=str(uuid.uuid5(uuid.NAMESPACE_URL, f'{kh}:{seed}:{json.dumps(seq)}')),
                 kernel_hash=kh, model_family=fam, step=len(prefix), uop_graph_t=graph, uop_graph_t1=base64.b64decode(blob),
                 opt_action=actions[i], parent_replay_json=compact(parent), legal_replays_json=labels,
                 legal_opt_actions_json=None if j else compact(actions),
                 applied_opts_json=compact(prefix + [dict(actions[i], replay=legal[i])]),
                 gpu_spec=spec, gpu_id=gpu_id, backend_mode='cuda_nvrtc', labeled=False, source='v3_ssl_cpu',
                 valid=False, log_speedup=None, compile_ms=0., gpu_clock_mhz=0., gpu_temp_c=0.,
                 tc_used=any(a[0] == 'TC' for a in seq))


def vocabulary(ds, proof):
  # Rebuild from committed parents even on a no-op resume. A sample is the
  # lexicographically least encoding, independent of pool completion order.
  counts, samples = Counter(), {}
  cols = ['legal_replays_json', 'legal_opt_actions_json']
  for batch in ds.to_batches(columns=cols, filter='legal_opt_actions_json IS NOT NULL', batch_size=512):
    for row in batch.to_pylist():
      for replay, act in zip(json.loads(row[cols[0]]), json.loads(row[cols[1]]), strict=True):
        key = (act['op_enum'], act['axis_idx'], json.dumps(replay, sort_keys=True))
        counts[key] += 1
        sample = compact(act)
        if key not in samples or sample < samples[key]: samples[key] = sample
  actions = []
  for i, key in enumerate(sorted(counts)):
    act = json.loads(samples[key])
    actions.append(dict(id=i, op_enum=key[0], op_name=act['op_name'], axis_idx=key[1], replay=json.loads(key[2]),
                        sample_opt_action=act, count=counts[key]))
  return dict(actions=actions, size=len(actions), leakage_guard=proof)


def save(path, data):
  path.parent.mkdir(parents=True, exist_ok=True)
  with tempfile.NamedTemporaryFile('w', dir=path.parent, delete=False) as f:
    json.dump(data, f, indent=1, sort_keys=True, allow_nan=False)
  os.replace(f.name, path)


def orchestrate(args, allowed, proof):
  import lance, pyarrow as pa
  schema = schema_for(args, proof)
  out = args.out
  done, opened = set(), set()
  worker_summary = dict(dev='NULL', cuda_visible_devices='', cuda_device_opened=False)
  if out.exists():
    if not args.resume: raise ValueError('output exists; pass --resume')
    ds = lance.dataset(str(out))
    if ds.schema.metadata != schema.metadata or not ds.schema.equals(schema): raise ValueError('incompatible resume')
    for batch in ds.to_batches(columns=['kernel_hash', 'model_family', 'valid', 'log_speedup']):
      for h, fam, valid, label in zip(*[c.to_pylist() for c in batch.columns]):
        if h not in allowed or fam != allowed[h][1]['model_family'] or valid is not False or label is not None:
          raise ValueError('unsafe resume row')
        done.add(h)
  remaining = set(allowed) - done
  pending = []
  def flush():
    if pending:
      lance.write_dataset(pa.Table.from_pylist(pending, schema=schema), str(out), mode='append' if out.exists() else 'create')
      pending.clear()
  if remaining:
    spec, gpu_id = cpu.gpu_spec_from(DATA / 'traces.lance')
    cmd = [str(cpu.REPO / 'tinygrad-target/.venv/bin/python'), '-B', str(Path(__file__).resolve()), *args.argv, '--role', 'worker']
    if not os.getenv('IN_NIX_SHELL'): cmd = ['nix', 'develop', str(cpu.REPO), '--command', *cmd]
    env = dict(os.environ, DEV='NULL', CUDA_VISIBLE_DEVICES='', PYTHONDONTWRITEBYTECODE='1', PYTHONHASHSEED='0')
    with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=env) as proc:
      json.dump(sorted(remaining), proc.stdin)
      proc.stdin.close()
      for line in proc.stdout:
        result = json.loads(line)
        h = result['kernel_hash']
        remaining.remove(h)
        opened.update(result['opened'])
        worker_summary.update(dev=result['dev'], cuda_visible_devices=result['cvd'],
                              cuda_device_opened=any(d.split(':')[0] in ('CUDA', 'NV') for d in opened))
        if result['dev'] != 'NULL' or result['cvd'] or worker_summary['cuda_device_opened']:
          raise RuntimeError('CPU isolation violated')
        pending.extend(rows(result, allowed[h][1]['model_family'], spec, gpu_id, args.seed))
        if len(pending) >= 4096: flush()
      if proc.wait() or remaining: raise RuntimeError('worker failed or missing kernels')
    flush()
  ds = lance.dataset(str(out))
  vocab = vocabulary(ds, proof)
  save(args.vocab_out, vocab)
  summary = dict(kernels_selected=len(allowed), kernels_resumed_skip=len(done), dataset_rows=ds.count_rows(),
                 vocab_size=vocab['size'], leakage_guard=proof, worker_summary=dict(worker_summary, opened_devices=sorted(opened)))
  save(args.summary_out, summary)
  print(compact(summary))


def main(argv=None):
  ap = argparse.ArgumentParser(description=__doc__)
  ap.add_argument('--role', choices=['orchestrator', 'worker'], default='orchestrator')
  ap.add_argument('--corpus', type=Path, action='append')
  ap.add_argument('--splits', type=Path, default=DATA / 'splits.json')
  ap.add_argument('--out', type=Path, default=DATA / 'v3_ssl_traces.lance')
  ap.add_argument('--vocab-out', type=Path, default=LAB / 'configs/v3_action_vocab.json')
  ap.add_argument('--summary-out', type=Path, default=LAB / 'runs/v3/ssl_cpu_summary.json')
  ap.add_argument('--widths', default='40,12,8,6,4,4,3,3')
  ap.add_argument('--beams', default='5,4,3,3,2,2,2')
  ap.add_argument('--target-rows', type=int, default=240, help='per-kernel soft target; 0 for a single pass')
  ap.add_argument('--workers', type=int, default=12)
  ap.add_argument('--seed', type=int, default=0)
  ap.add_argument('--limit-kernels', type=int, default=0)
  ap.add_argument('--padto', action=argparse.BooleanOptionalAction, default=True)
  ap.add_argument('--resume', action='store_true')
  args = ap.parse_args(argv)
  if len({p.resolve() for p in (args.splits, args.out, args.summary_out, args.vocab_out)}) != 4:
    ap.error('splits and all output paths must be distinct')
  args.argv = sys.argv[1:] if argv is None else argv
  args.widths = list(map(int, args.widths.split(',')))
  args.beams = list(map(int, args.beams.split(','))) if args.beams else []
  if not 1 <= len(args.widths) <= 8 or len(args.beams) != len(args.widths)-1 or min(args.widths + args.beams + [args.workers]) < 1:
    ap.error('require H positive widths and H-1 positive beams (1 <= H <= 8), workers >= 1')
  if min(args.limit_kernels, args.target_rows) < 0: ap.error('negative limit or target')
  allowed, proof = select_kernels(args.corpus or [DATA / c for c in CORPORA], args.splits, args.limit_kernels)
  if not allowed: ap.error('no allowed kernels')
  if args.role == 'worker': worker(args, allowed)
  else: orchestrate(args, allowed, proof)


if __name__ == '__main__': main()
