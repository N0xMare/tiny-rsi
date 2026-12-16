#!/usr/bin/env python3
"""Standalone Colab entry point. Supply HF_TOKEN via the environment.

Inputs are bucket-relative tar.gz files (+ .sha256), rooted at src/.
The data bundle includes data/{traces.lance,v3_ssl_traces.lance,splits.json,
track_c_virgin_corpus/virgin_ood_lock.json} and configs/v3_action_vocab.json.
Use --make-code-bundle locally to package the model and pinned v2 provisioner.
"""
import argparse
import base64
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import threading


def sha(path):
  with path.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()


def bundle(path):
  lab = Path(__file__).resolve().parents[1]
  files = [*sorted((lab/'models').glob('*.py')),lab/'envs/tinygrad_rsi/canonicalize.py',
           lab/'scripts/colab_v2_multistep_worker.py',Path(__file__).resolve()]
  path.parent.mkdir(parents=True,exist_ok=True)
  with tarfile.open(path,'w:gz') as tf:
    for file in files: tf.add(file,arcname='src/'+str(file.relative_to(lab)))
  Path(str(path)+'.sha256').write_text(f'{sha(path)}  {path.name}\n')


def build_plan(a):
  lab = a.root/'src'
  out = a.root/'out'/a.run_tag
  dest = f'{a.bucket.rstrip("/")}/v3/{a.run_tag}'
  runs = []
  def add(mode, name, seed, extra, epochs):
    cmd = [str(lab/'.venv/bin/python'),'-m','models.train_v3','--mode',mode,'--device','cuda',
           '--out',str(out/name),'--seed',str(seed),'--epochs',str(epochs),'--batch-size',str(a.batch_size),
           '--max-steps-per-epoch',str(a.max_steps_per_epoch),*extra]
    runs.append(dict(name=name,cmd=cmd,dir=str(out/name),bucket_dest=f'{dest}/{name}'))
  ssl = ['--ssl-lance',a.ssl_lance]
  add('pretrain','ssl',42,ssl+['--val-max-batches',str(a.val_max_batches)],a.ssl_epochs)
  legal = ['--legal-lance',a.legal_lance] if a.legal_lance else []
  labeled = ['--lance','data/traces.lance']+(['--all-gpus'] if a.all_gpus else [])
  def pair(mode,seed):
    name = f'{mode}_s{seed}'
    init = ['--backbone',str(out/'ssl/axis_ssl_backbone.pt'),*ssl,'--ssl-every',str(a.ssl_every)] if mode=='finetune' else []
    add(mode,name,seed,labeled+init,a.epochs)
    add('eval',name+'_eval',seed,labeled+ssl+legal+['--checkpoint',str(out/name/'axis_jepa.pt')],1)
  for seed in a.seeds: pair('finetune',seed)
  if a.scratch: pair('scratch',42)
  return dict(plan_only=a.plan_only,bucket_dest=dest,n_runs=len(runs),runs=runs)


def execute(a,plan,token):
  root = a.root
  root.mkdir(parents=True,exist_ok=True)
  lab = root/'src'
  if lab.exists(): raise RuntimeError('use a fresh --root (refusing to overwrite a checkout)')
  # Never route HF credentials to model subprocesses, logs or command lines.
  env = dict(os.environ,PYTHONUNBUFFERED='1',OMP_NUM_THREADS='4')
  env.pop('HF_TOKEN',None)
  def quiet(cmd,hf=False):
    subprocess.run(cmd,env=dict(env,HF_TOKEN=token) if hf else env,stdout=subprocess.DEVNULL,
                   stderr=subprocess.DEVNULL,check=True,timeout=a.timeout)
  phase = ['bootstrap']
  stop = threading.Event()
  def heartbeat():
    while not stop.wait(60): print('heartbeat:',phase[0],flush=True)
  thread = threading.Thread(target=heartbeat,daemon=True)
  thread.start()
  try:
    if not shutil.which('uv'): quiet([sys.executable,'-m','pip','install','uv'])
    hf = ['uv','tool','run','--from','huggingface_hub>=2.7','hf','buckets']
    for kind,relative in [('code',a.code_bundle_path),('data',a.data_bundle_path)]:
      phase[0] = 'fetch '+kind
      path = root/(kind+'.tar.gz')
      for suffix in ('','.sha256'):
        quiet(hf+['cp',f'{a.bucket.rstrip("/")}/{relative}{suffix}',str(path)+suffix],hf=True)
      if sha(path)!=Path(str(path)+'.sha256').read_text().split()[0]: raise ValueError('bundle checksum mismatch')
      with tarfile.open(path) as tf: tf.extractall(root,filter='data')
    phase[0] = 'provision'
    spec = importlib.util.spec_from_file_location('provision',lab/'scripts/colab_v2_multistep_worker.py')
    v2 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(v2)
    v2.SECRETS.append(token)
    versions = v2.provision_jepa(root,'uv',env)['versions']
    if not versions['cuda']: raise RuntimeError('no CUDA runtime')
    for r in plan['runs']:
      phase[0] = r['name']
      print('starting',r['name'],flush=True)
      v2.sh(r['cmd'],cwd=lab,env=env,timeout=a.timeout)
      phase[0] = 'upload '+r['name']
      quiet(hf+['sync',r['dir'],r['bucket_dest']],hf=True)
    summary = root/'colab_summary.json'
    summary.write_text(json.dumps(dict(versions=versions,**plan),indent=2))
    quiet(hf+['cp',str(summary),plan['bucket_dest']+'/colab_summary.json'],hf=True)
  finally:
    stop.set(); thread.join()


def main(argv=None):
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument('--root',type=Path,default=Path('/tmp/tiny-rsi-v3'))
  p.add_argument('--bucket',default=os.environ.get('TINY_RSI_HF_BUCKET','hf://buckets/your-org/tiny-rsi-traces'))
  p.add_argument('--run-tag',default='stage2')
  p.add_argument('--code-bundle-path',default='v3/v3_code_bundle.tar.gz')
  p.add_argument('--data-bundle-path',default='v3/v3_data_bundle.tar.gz')
  p.add_argument('--ssl-lance',default='data/v3_ssl_traces.lance')
  p.add_argument('--legal-lance')
  p.add_argument('--hf-token')
  p.add_argument('--hf-token-b64')
  p.add_argument('--seeds',type=lambda s:[int(x) for x in s.split(',')],default=[42])
  p.add_argument('--scratch',action='store_true')
  p.add_argument('--all-gpus',action='store_true')
  p.add_argument('--plan-only',action='store_true')
  p.add_argument('--make-code-bundle',type=Path)
  for name,n in [('ssl-epochs',10),('epochs',40),('batch-size',32),('ssl-every',4),('max-steps-per-epoch',0),('val-max-batches',150),('timeout',21600)]:
    p.add_argument('--'+name,type=int,default=n)
  a = p.parse_args(argv)
  if a.make_code_bundle: return bundle(a.make_code_bundle)
  a.root = a.root.resolve()
  if Path(a.run_tag).name!=a.run_tag or a.run_tag in ('..',''): p.error('invalid run tag')
  plan = build_plan(a)
  if a.plan_only:
    print(json.dumps(plan,indent=2))
    return
  token = os.getenv('HF_TOKEN') or a.hf_token or (base64.b64decode(a.hf_token_b64).decode().strip() if a.hf_token_b64 else None)
  if not token: p.error('HF_TOKEN missing')
  try: execute(a,plan,token)
  except Exception as exc: raise SystemExit(str(exc).replace(token,'***')) from None


if __name__=='__main__': main()
