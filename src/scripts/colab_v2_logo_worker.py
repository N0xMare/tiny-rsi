#!/usr/bin/env python3
"""Standalone Colab launcher. From the merged checkout, before launching:

 python src/scripts/colab_v2_logo_worker.py --make-bundle /tmp/logo.tar.gz
 hf buckets cp /tmp/logo.tar.gz $TINY_RSI_HF_BUCKET/v2/logo.tar.gz
 hf buckets cp /tmp/logo.tar.gz.sha256 $TINY_RSI_HF_BUCKET/v2/logo.tar.gz.sha256

Run this one file on high-memory Colab G4/A100 with HF_TOKEN in the environment,
--parallel 3 --run-tag <unique-id>. --plan-only is offline and never imports torch.
Warm starts default to SSL on each fold's source train rows (not legacy Track C's extra families).
Lower --parallel / --batch-size for smaller Colab allocations. Outputs sync per completed run.
"""
import argparse
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile

BUCKET = os.environ.get("TINY_RSI_HF_BUCKET", "hf://buckets/your-org/tiny-rsi-traces")
FOLDS = [('sm_120,sm_80','sm_89'), ('sm_120,sm_89','sm_80'), ('sm_120','sm_89'), ('sm_120','sm_80')]


def plan(a):
  tasks = []
  allow = set(a.eval_archs) if getattr(a, 'eval_archs', None) else None
  allow_src = set(a.train_archs_filter) if getattr(a, 'train_archs_filter', None) else None
  for src, target in FOLDS:
    if allow and target not in allow: continue
    if allow_src and src not in allow_src: continue
    for seed in a.seeds:
      for method in ('JEPA_SSL','JEPA_scratch','B2_AB2'):
        tag = f'{src.replace(",","+")}_to_{target}_{method}_s{seed}'
        cmd = ['.venv/bin/python','-m','models.logo_multigpu','--train-archs',src,'--eval-arch',target,
               '--kind','supervised' if method == 'B2_AB2' else 'jepa','--gpu-balance',a.gpu_balance,
               '--seed',str(seed),'--device','cuda','--epochs',str(a.epochs),'--batch-size',str(a.batch_size),'--out-dir',f'results/{tag}']
        if method == 'JEPA_SSL': cmd += ['--ssl-epochs',str(a.ssl_epochs)]
        tasks.append(dict(tag=tag,cmd=cmd))
  return dict(parallel=a.parallel,runs=tasks,bundle=a.bundle_uri,destination=f'{a.bucket}/v2/logo/{a.run_tag}')


def bundle(path):
  jl = Path(__file__).resolve().parents[1] if "__file__" in globals() else Path.cwd()
  items = [*sorted((jl/'models').glob('*.py')), *sorted((jl/'configs').glob('*.toml')), jl/'envs/tinygrad_rsi/canonicalize.py',
           jl/'pyproject.toml', jl/'uv.lock', jl/'data/traces.lance', jl/'data/splits.json']
  with tarfile.open(path, 'w:gz') as tf:
    for f in items: tf.add(f, arcname=str(f.relative_to(jl)))
  with path.open('rb') as fh: sha = hashlib.file_digest(fh,'sha256').hexdigest()
  Path(str(path)+'.sha256').write_text(sha+'  '+path.name+'\n')


def scrub(line, secret):
  if secret: line = line.replace(secret, '[REDACTED]')
  return re.sub(r'hf_[A-Za-z0-9_-]+', '[REDACTED]', line)


def execute(a, job):
  root = Path(tempfile.mkdtemp(prefix='logo-',dir=a.work_parent)); jl = root/'lab'; jl.mkdir()
  secret = os.environ.get('HF_TOKEN'); env = dict(os.environ); env.pop('HF_TOKEN',None)
  def cmd(argv, *, auth=False, cwd=root, log=None):
    child = env.copy()
    if auth and secret: child['HF_TOKEN'] = secret
    with subprocess.Popen(list(map(str,argv)), cwd=cwd, env=child, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True,errors='replace') as p:
      for line in p.stdout:
        print(scrub(line,secret).rstrip(), file=log or sys.stdout, flush=True)
      if p.wait(): raise RuntimeError(f'{Path(argv[0]).name} failed (exit {p.returncode}); see {log.name if log else "console"}')
  uv = shutil.which('uv')
  if not uv:
    cmd([sys.executable,'-m','pip','install','uv']); uv = shutil.which('uv') or str(Path(sys.executable).with_name('uv'))
  hf = [uv,'tool','run','--from','huggingface_hub>=2.7','hf','buckets']
  tgz = root/'payload.tar.gz'; checksum = root/'sha256'
  for uri,dst in [(a.bundle_uri,tgz),(a.bundle_uri+'.sha256',checksum)]: cmd([*hf,'cp',uri,dst],auth=True)
  with tgz.open('rb') as f: sha = hashlib.file_digest(f,'sha256').hexdigest()
  if sha != checksum.read_text().split()[0]: raise ValueError('bundle digest mismatch')
  with tarfile.open(tgz) as tf: tf.extractall(jl,filter='data')
  cmd([uv,'sync','--frozen','--python','3.12'],cwd=jl)
  cmd(['.venv/bin/python','-m','models.logo_multigpu','preflight'],cwd=jl)
  dest = job['destination']; results = jl/'results'; results.mkdir()
  def launch(task):
    d = results/task['tag']; d.mkdir()
    with (d/'train.log').open('w') as f: cmd(task['cmd'],cwd=jl,log=f)
    cmd([*hf,'sync',d,dest+'/'+task['tag']],auth=True)
    print('uploaded',task['tag'],flush=True)
  # Bounded submission: a broken environment/OOM must not burn through 36 failed runs.
  tasks = iter(job['runs'])
  with ThreadPoolExecutor(max_workers=a.parallel) as pool:
    active = {pool.submit(launch,t) for _,t in zip(range(a.parallel),tasks)}
    while active:
      done, active = wait(active,return_when=FIRST_COMPLETED)
      for f in done: f.result()
      active.update(pool.submit(launch,t) for _,t in zip(done,tasks))
  try:
    cmd(['.venv/bin/python','-m','models.logo_multigpu','compare',results],cwd=jl)
  except Exception as e:
    print('compare skipped/partial:', e, flush=True)
  (results/'plan.json').write_text(json.dumps(dict(**job,bundle_sha256=sha),indent=2))
  for name in ('comparisons.json','plan.json'):
    if (results/name).exists(): cmd([*hf,'cp',results/name,dest+'/'+name],auth=True)


def main():
  p = argparse.ArgumentParser(description=__doc__); p.add_argument('--plan-only',action='store_true'); p.add_argument('--make-bundle',type=Path)
  p.add_argument('--parallel',type=int,default=3); p.add_argument('--seeds',type=int,nargs='+',default=[42,43,44]); p.add_argument('--epochs',type=int,default=40)
  p.add_argument('--ssl-epochs',type=int,default=5); p.add_argument('--batch-size',type=int,default=64); p.add_argument('--gpu-balance',choices=['none','sqrt','equal'],default='sqrt')
  p.add_argument('--bucket',default=BUCKET); p.add_argument('--bundle-uri'); p.add_argument('--run-tag',default='v2c'); p.add_argument('--work-parent',default=None)
  p.add_argument('--eval-archs',nargs='+',default=None)
  p.add_argument('--train-archs-filter',nargs='+',default=None)
  a = p.parse_args(); a.bundle_uri = a.bundle_uri or a.bucket+'/v2/logo.tar.gz'
  if a.parallel < 1 or min(a.ssl_epochs,a.epochs) < 1 or a.batch_size < 4 or len(set(a.seeds)) != len(a.seeds): p.error('invalid training plan')
  if not re.fullmatch('[a-zA-Z0-9_-]+',a.run_tag): p.error('invalid run-tag')
  job = plan(a)
  if a.plan_only: print(json.dumps(job,indent=2)); return
  if a.make_bundle: bundle(a.make_bundle); return
  execute(a,job)


if __name__ == '__main__': main()
