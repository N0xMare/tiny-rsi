#!/usr/bin/env python3
"""Cloud worker (stdlib bootstrap). Upload --make-code-bundle and .sha256 to
v3_p2/code.tar.gz and v3_p2/code.tar.gz.sha256. Only run on a dedicated GPU.
Use a frozen TRAIN-derived --tau-val or upload v3_p2/tau.json ({"tau": ...}).
"""
import argparse
import base64
import gzip
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import tarfile
import tempfile
import time

PIN = 'd9597fdd7bdf485cd24957164503076a3d83be30'
PATCHES = ('pr1-coalesced-group-reduce','pr2-tc-multi-reduce','pr3-tc-padded-fallback','v21-r3-cap-guarded')
ARCH = {'h100':'sm_90','amd_mi350x':'gfx950','nvidia_b200':'sm_100','nvidia_h200':'sm_90','nvidia_a100':'sm_80','nvidia_4090':'sm_89'}
OOD = 'runs/phase3/ood_transfer_60.json'
CORPUS = 'runs/phase3/corpus_360'
BUNDLE = 'v3_p2/code.tar.gz'
AXIS = 'v3/stage2_v2/finetune_s42/axis_jepa.pt'
TRITON = 'v3_p2/triton_5060ti_ckpts'
PY = '.venv/bin/python'


def scrub(text):
  for key, val in os.environ.items():
    if val and any(s in key.upper() for s in ('TOKEN','API_KEY','SECRET','PASSWORD')):
      for form in (val,base64.b64encode(val.encode()).decode()): text = text.replace(form,'***')
  return re.sub(r'/(?:home|Users)/[^/\s"\\]+|/root(?=/)|hf_[A-Za-z0-9]{12,}', '<redacted>',text)


def sha(path):
  h = hashlib.sha256()
  with path.open('rb') as f:
    for block in iter(lambda:f.read(1<<20),b''): h.update(block)
  return h.hexdigest()


def save(path,doc):
  tmp = path.with_suffix('.tmp')
  tmp.write_text(scrub(json.dumps(doc,indent=1,allow_nan=False))+'\n')
  tmp.replace(path)


def frozen(lab):
  records = json.loads((lab/OOD).read_text())['kernels']
  keys = {r['kernel_hash'] for r in records}
  have = {r['kernel_hash'] for r in json.loads((lab/CORPUS/'index.json').read_text())['kernels']
          if (lab/CORPUS/r['ast_file']).is_file()}
  if len(records)!=60 or len(keys)!=60 or not keys<=have: raise ValueError('invalid OOD corpus')
  return records


def bundle(path):
  if not path.name.endswith('.tar.gz') or path.is_symlink(): raise ValueError('expected tar.gz')
  lab = Path(__file__).resolve().parents[1]
  frozen(lab)
  members = {'data/splits.json':(lab/'data/splits.json').read_bytes(), OOD:(lab/OOD).read_bytes()}
  for directory in ('envs','scripts','models','configs','eval',CORPUS):
    for f in (lab/directory).rglob('*'):
      if f.is_file() and not f.is_symlink() and f.suffix in ('.py','.json','.toml','.pkl','.yaml','.txt','.sh','.md'):
        members[f.relative_to(lab).as_posix()] = f.read_bytes()
  for branch in PATCHES:
    diff = subprocess.check_output(['git','-C',lab.parent/'tinygrad-target','diff','--binary',PIN,'rsi/'+branch])
    if not diff: raise ValueError('empty patch')
    if branch in (PATCHES[0],PATCHES[-1]) and any(line!=b'+++ b/tinygrad/codegen/opt/heuristic.py'
        for line in diff.splitlines() if line.startswith(b'+++ ')): raise ValueError('patch changes stock replay backend')
    members['patches/'+branch+'.diff'] = diff
  path.parent.mkdir(parents=True,exist_ok=True)
  with path.open('wb') as raw, gzip.GzipFile(fileobj=raw,filename='',mode='wb',mtime=0) as gz, tarfile.open(fileobj=gz,mode='w') as tf:
    for name,data in sorted(members.items()):
      info = tarfile.TarInfo('src/'+name)
      info.size = len(data)
      tf.addfile(info,io.BytesIO(data))
  digest = sha(path)
  Path(str(path)+'.sha256').write_text(f'{digest}  {path.name}\n')
  return dict(bundle=BUNDLE,sha256=digest,files=len(members),patches=PATCHES)


def build_plan(a):
  amd = a.arch=='amd_mi350x'
  methods = {'axis_zero_ast_k2':['--top-k','2'],
             'axis_zero_ast_sel_k2_k6':['--top-k','2','--selective-mode','expand_k','--selective-expand-k','6'],
             'axis_zero_ast_k4_cal':['--top-k','4','--calibrate']}
  if a.arch=='h100': methods.update(axis_zero_ast_k8_cal=['--top-k','8','--calibrate'],axis_pure_zero_ast_k2=['--top-k','2','--pure-zero-ast'])
  return dict(arch=a.arch,target=ARCH[a.arch],dev='HIP' if amd else 'CUDA',tinygrad_sha=PIN,
              bucket_dest=f'{a.bucket}/v3_p2/{a.arch}',bundle=BUNDLE,checkpoint=AXIS,triton_checkpoints=TRITON,
              beam4_cache=f'beam4_cache_{a.arch}.json',max_beam_wall_min=a.max_beam_wall_min,kernels=60,
              smoke_only=a.smoke_only,methods=methods,patches=[PATCHES[0],PATCHES[-1]],
              steps=['telemetry','provision','smoke']+([] if a.smoke_only else ['beam4',*methods,'stock','patches','harvester','live_autotuner','summary']),
              allow_test_size=False,drift_limit_pct=3,temperature_limit_c=80,
              scrub_mib={'amd_mi350x':768,'nvidia_b200':384,'nvidia_4090':216,'nvidia_a100':120}.get(a.arch,150))


# Runs exclusively in the zero-ML venv. Reuse jepa_search's real parallel BEAM=4
# and KernelBench (poisoned outputs, seeded inputs, noopt numerical reference).
def measure(kind, path, keys):
  from envs.tinygrad_rsi import jepa_search as js
  helper = js._Helper(Path(CORPUS),False,7,2,True,8)
  rows = json.loads(path.read_text()) if path.exists() else {}
  stock = json.loads((path.parent/'stock.json').read_text()) if kind in PATCHES else None
  try:
    for kh in keys:
      if rows.get(kh,{}).get('valid'): continue
      kb = helper._k(kh)['kb']
      for _ in range(2):
        helper.timer.load(.10)
        window = helper.W.ClockWindow(helper.guard,helper.timer)
        window.begin()
        m = kb.check_and_time(kb.heur_prg,kb.heur_tc)
        window.end()
        dg,dm,temp,_ = window.drift()
        if max(dg,dm)<=3: break
      if (not m['ok'] or not math.isfinite(m['median']) or m['median']<=0 or max(dg,dm)>3 or temp>80
          or helper.timer.gate_timeouts or any(min(s)<=0 for s in window.samples)):
        reason = 'clock_drift' if max(dg,dm)>3 else ('overtemp' if temp>80 else 'invalid_heuristic')
        rows[kh] = dict(valid=False,reason=reason,wall_s=0.0,heuristic_us=m.get('median'),clocks=window.samples)
        save(path,rows)
        continue
      row = dict(valid=True,heuristic_us=m['median'],heuristic_iqr=m['iqr'],heuristic_err=m['err'],
                 clocks=window.samples,**helper._tol_meta(kb,kb.heur_tc))
      if kind=='stock':
        row['replay'] = [helper.W.opt_to_replay(o) for o in kb.heur.applied_opts]
      if stock is not None:
        if not stock.get(kh,{}).get('valid'):
          rows[kh] = dict(valid=False,reason='stock_invalid',wall_s=0.0)
          save(path,rows)
          continue
        # Both diffs touch only the heuristic. Recompile the recorded stock schedule
        # with that pass bypassed and compare the same seeded inputs, outside timing.
        base = helper.W.compile_sched(helper._apply(kb.base,stock[kh]['replay']))
        def outputs(prg):
          kb._restore(sentinel_outs=True)
          helper.timer.run(helper.timer.link(prg,kb.args),kb.var_vals)
          helper.timer.sync()
          return {i:bytes(kb.args[i].buffer.as_memoryview()) for i in kb.outs}
        ref,actual = outputs(base),outputs(kb.heur_prg)
        comparisons = [helper.W.compare(memoryview(ref[i]),memoryview(actual[i]),kb._dt(i),kb.tc_tol(kb.heur_tc)) for i in kb.outs]
        if not all(ok for ok,_ in comparisons):
          row['valid'] = False
          row['reason'] = 'stock_mismatch'
        row['stock_max_error'] = max(err for _,err in comparisons)
      if kind=='beam4':
        for _ in range(2):
          helper.timer.load(.10)
          b = helper.beam4(kh)
          if not str(b.get('reason','')).startswith('clock_drift'): break
        if helper.timer.gate_timeouts:
          b = dict(b, valid=False, reason='gate_timeout')
        row.update(b)
      if any(s['foreign_compute_apps'] or not 0<s['gpu']['temperature.gpu']<=80 or
             any(not (s['gpu']['clocks.current.'+c] or 0)>0 for c in ('graphics','memory'))
             for s in helper.guard._marks):
        raise RuntimeError('guard rejected sample')
      rows[kh] = row
      save(path,rows)
  finally: helper.close()


def run(cmd,env,cwd,timeout=900,check=True):
  p = subprocess.run(cmd,env=env,cwd=cwd,timeout=timeout,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
  if p.returncode and check:
    tail = scrub((p.stdout or '')[-800:])
    raise RuntimeError(f'subprocess failed ({p.returncode}): {Path(cmd[0]).name}: {tail}')
  return p


def tools(root,env):
  if not shutil.which('uv'):
    if not shutil.which('pip') and shutil.which('apt-get'):
      run(['apt-get','update','-qq'],env,root)
      run(['apt-get','install','-y','python3-pip'],env,root)
    run([sys.executable,'-m','pip','install','uv'],dict(env,PIP_BREAK_SYSTEM_PACKAGES='1'),root)
  if any(not shutil.which(tool) for tool in ('git','clang')):
    run(['apt-get','update','-qq'],env,root)
    run(['apt-get','install','-y','git','clang','libgomp1'],env,root)


def provision(root,lab,env,smoke):
  tg = root/'tinygrad-target'
  if not (tg/'.git').exists(): run(['git','init','-q',tg],env,root)
  if run(['git','rev-parse','HEAD'],env,tg,check=False).stdout.strip()!=PIN:
    run(['git','fetch','--depth=1','https://github.com/tinygrad/tinygrad.git',PIN],env,tg)
    run(['git','checkout','--detach',PIN],env,tg)
  if run(['git','rev-parse','HEAD'],env,tg).stdout.strip()!=PIN: raise ValueError('pin mismatch')
  run(['git','diff','--exit-code','HEAD'],env,tg)
  if not (tg/PY).exists(): run(['uv','venv','--python','3.12','.venv'],env,tg)
  run(['uv','pip','install','--python',PY,'-e','.'],env,tg)
  run([PY,'-c',"import importlib.util as u; assert not any(u.find_spec(s) for s in ('torch','numpy','triton'))"],env,tg)
  amd = env['DEV'] in ('AMD','HIP')
  if not smoke or amd:
    if not (lab/PY).exists():
      run(['uv','venv','--python','3.12','.venv'],env,lab)
    wheel = 'https://download.pytorch.org/whl/'+('rocm7.2' if amd else 'cu130')
    run(['uv','pip','install','--python',PY,'--index',wheel,'torch>=2.14,<2.15',*(['triton'] if not amd else [])],env,lab)
  if not smoke:
    run(['uv','pip','install','--python',PY,'pylance','lightgbm',
         'lejepa @ git+https://github.com/galilai-group/lejepa@c293d291ca87cd4fddee9d3fffe4e914c7272052','huggingface_hub>=2.7',
         'numpy','pyarrow','duckdb','scikit-learn','scipy','loguru','pytest'],env,lab)
  return tg


def telemetry(a,root,env):
  if a.arch=='amd_mi350x':
    from runpod_amd_p2_worker import amd_gpu
    return dict(gpu=amd_gpu(),locked=False)
  query = 'name,uuid,compute_cap,temperature.gpu,clocks.current.graphics,clocks.current.memory,persistence_mode'
  data = run(['nvidia-smi','--query-gpu='+query,'--format=csv,noheader,nounits'],env,root).stdout.strip()
  name,_,cc,temp,*_ = data.split(', ')
  if '\n' in data or a.arch.split('_')[-1].upper() not in name or 'sm_'+cc.replace('.','')!=ARCH[a.arch] or float(temp)>80:
    raise RuntimeError('incorrect or overheated GPU')
  lock_mhz = {'nvidia_a100':1410,'nvidia_4090':2235}.get(a.arch,1755)
  result = run(['nvidia-smi','-lgc',f'{lock_mhz},{lock_mhz}'],env,root,check=False)
  return dict(fields=query,sample=data,lock_mhz=lock_mhz,lock_status=result.stdout.strip(),
              locked=result.returncode==0 and 'not' not in result.stdout.lower())


def stage_helpers(lab,dev,mib):
  # Adapt only the checksum-verified disposable cloud extraction, never the checkout.
  def change(rel, before, after):
    file = lab/rel
    text = file.read_text()
    if text.count(before)!=1: raise RuntimeError('helper API changed: '+rel)
    file.write_text(text.replace(before,after))
  tg = 'envs/tinygrad_rsi/tg_worker.py'
  js = 'envs/tinygrad_rsi/jepa_search.py'
  change(tg,'L2_SCRUB_BYTES = 96 *',f'L2_SCRUB_BYTES = {mib} *')
  change('envs/tinygrad_rsi/zero_ast_search.py','scrub_bytes != 96*',f'scrub_bytes != {mib}*')
  change('envs/tinygrad_rsi/zero_ast_search.py','L2_SCRUB_BYTES != 96*',f'L2_SCRUB_BYTES != {mib}*')
  change(js,'("us", "valid", "num_err", "reason", "tc_used",','("us", "iqr", "valid", "num_err", "reason", "tc_used",')
  change('envs/triton_jepa/harvester.py','max(96, math.ceil(3 * gpu[1]))',f'max({mib}, math.ceil(3 * gpu[1]))')
  change('envs/triton_jepa/live_autotuner.py','with opts.out.open("w") as fp:\n            for s in cat:',
         '''done = {json.loads(line)['spec']['kernel_hash'] for line in opts.out.read_text().splitlines()} if opts.out.exists() else set()
        with opts.out.open('a') as fp:
            for s in cat:
                if s['kernel_hash'] in done: continue''')
  if dev!='CUDA':
    change(tg,'"cuda": ("CUDA",','"cuda": ("'+dev+'",')
    change(tg,'lin = DirectLaunch(t, prg, self.args, self.var_vals)','lin = t.link(prg, self.args)')
    change(js,'self.timer = W.GpuTimer("CUDA", repeats, warmup); self.ren = self.timer.ren',
           'from scripts.runpod_amd_p2_worker import hip_timer\n      self.timer = hip_timer(W, repeats, warmup); self.ren = self.timer.ren')
    change(js,'self.spec, _ = W.gpu_spec("CUDA")','self.spec = self.timer.spec')
    change('scripts/gpu_guard.py','def rm_profiling_admin_only()',
           'from scripts.runpod_amd_p2_worker import amd_gpus as query_gpus, amd_apps as query_compute_apps\n\ndef rm_profiling_admin_only()')


def stratified(records):
  # Interleave families and take every other quantile first, without fitting to measurements.
  ordered = sorted(records,key=lambda r:(r['stratum'],r['model_family']))
  return ordered[::2]+ordered[1::2]


class Session:
  def __init__(self,a,plan):
    self.a,self.plan = a,plan
    self.root = a.root.resolve()/a.arch
    self.root.mkdir(parents=True,exist_ok=True)
    self.lab = self.root/'src'
    self.out = self.lab/'out'
    self.dest = plan['bucket_dest']
    self.token = os.environ['HF_TOKEN']
    self.env = {k:v for k,v in os.environ.items() if k not in ('PYTHONPATH','VIRTUAL_ENV','PYTHONHOME','GPU_GUARD_HELD','GPU_GUARD_ALLOW_NAMES') and
                not any(s in k.upper() for s in ('TOKEN','API_KEY','SECRET','PASSWORD'))}
    if plan['dev'] == 'HIP' and self.env.get('LD_LIBRARY_PATH'):
      self.env['LD_LIBRARY_PATH'] = ':'.join(p for p in self.env['LD_LIBRARY_PATH'].split(':') if '/opt/rocm' not in p)
    self.env.update(DEV=plan['dev'],CC='clang',PYTHONNOUSERSITE='1',OMP_NUM_THREADS='4',IN_NIX_SHELL='cloud',
                    CUDA_PATH=self.env.get('CUDA_PATH','/opt/rocm' if plan['dev']=='HIP' else '/usr/local/cuda'),
                    PYTHONUNBUFFERED='1',DEBIAN_FRONTEND='noninteractive')
    self.summary = dict(arch=a.arch,tinygrad_sha=PIN,done=[],results={},scrub_mib=plan['scrub_mib'])
    self.summary_name = a.arch+'_p2_summary.json'

  def hf(self,op,src,dst,required=True,timeout=900):
    cmd = ['uv','tool','run','--from','huggingface_hub>=2.7','hf','buckets',op,str(src),str(dst)]
    return run(cmd,dict(self.env,HF_TOKEN=self.token),self.root,check=required,timeout=timeout).returncode==0

  def fetch(self,name,path): self.hf('cp',self.a.bucket+'/'+name,path)

  def sync(self,timeout=120):
    save(self.out/self.summary_name,self.summary)
    # Copy completed files only. Never send process logs, checkpoints, tokens or local paths.
    with tempfile.TemporaryDirectory(dir=self.root) as td:
      for f in self.out.rglob('*'):
        if f.suffix not in ('.json','.jsonl') or f.is_symlink(): continue
        dst = Path(td)/f.relative_to(self.out)
        dst.parent.mkdir(parents=True,exist_ok=True)
        text = f.read_text()
        if f.suffix=='.jsonl' and not text.endswith('\n'): text = text.rpartition('\n')[0]+'\n' if '\n' in text else ''
        dst.write_text(scrub(text))
      self.hf('sync',td,self.dest,timeout=timeout)

  def bootstrap(self):
    tools(self.root,self.env)
    archive = self.root/'code.tar.gz'
    checksum = self.root/'code.tar.gz.sha256'
    self.fetch(self.a.code_bundle_path+'.sha256',checksum)
    expected = checksum.read_text().split()[0]
    if not archive.exists() or sha(archive)!=expected: self.fetch(self.a.code_bundle_path,archive)
    if sha(archive)!=expected: raise ValueError('bad code bundle SHA-256')
    with tarfile.open(archive) as tf:
      for m in tf.getmembers():
        if not m.isfile() or not m.name.startswith('src/') or '..' in Path(m.name).parts: raise ValueError('unsafe bundle')
      tf.extractall(self.root,filter='data')
    self.records = frozen(self.lab)
    self.out.mkdir(exist_ok=True)
    self.summary['bundle_sha256'] = expected
    if not self.a.smoke_only:
      self.hf('sync',self.dest,self.out,False)
      previous = self.out/self.summary_name
      if previous.exists():
        old = json.loads(previous.read_text())
        if old['bundle_sha256']!=expected or old['arch']!=self.a.arch: raise ValueError('resume mismatch')
        self.summary = old
        self.summary.pop('failure',None)
    if 'telemetry' in self.summary:
      self.summary.setdefault('previous_telemetry',[]).append(self.summary.pop('telemetry'))
    self.summary['telemetry'] = telemetry(self.a,self.root,self.env)
    print(f"[p2] telemetry ok ({self.a.arch})", file=sys.stderr, flush=True)
    self.env['GPU_GUARD_ALLOW_NO_PERSIST'] = '0' if self.summary['telemetry']['locked'] else '1'
    self.summary['allow_no_persist'] = self.env['GPU_GUARD_ALLOW_NO_PERSIST']=='1'
    if not self.a.smoke_only: self.sync()
    self.tg = provision(self.root,self.lab,self.env,self.a.smoke_only)
    print(f"[p2] provision ok ({self.a.arch})", file=sys.stderr, flush=True)
    if self.a.arch!='h100':
      from runpod_amd_p2_worker import smoke
      self.summary['smoke'] = smoke(self.a,self.lab,self.tg,self.env,run)
      print(f"[p2] smoke ok ({self.a.arch}, dev={self.env['DEV']})", file=sys.stderr, flush=True)
    else:
      check = 'import torch,triton; assert torch.cuda.is_available(); print(torch.__version__,triton.__version__)'
      self.summary['torch_triton'] = run([PY,'-c',check],self.env,self.lab).stdout.strip()
    if self.summary.setdefault('dev',self.env['DEV'])!=self.env['DEV']: raise ValueError('backend changed')
    if self.a.smoke_only:
      f = self.root/'smoke.json'
      save(f,self.summary)
      self.hf('cp',f,self.dest+'/smoke.json')
      return
    self.sync()
    stage_helpers(self.lab,self.env['DEV'],self.plan['scrub_mib'])
    self.fetch(AXIS,self.lab/'axis_jepa.pt')
    ck = sha(self.lab/'axis_jepa.pt')
    if self.summary.setdefault('checkpoint_sha256',ck)!=ck: raise ValueError('changed checkpoint')
    self.cache = self.out/self.plan['beam4_cache']
    if 'beam4' in self.summary['done'] and sha(self.cache)!=self.summary['results']['beam4']['sha256']:
      raise ValueError('resume cache checksum mismatch')
    self.sync()

  def job(self,cmd,seconds=5400):
    # Kill the entire compile pool on a wall stop. Checkpoint atomic JSON/append-only JSONL while running.
    end = time.monotonic()+seconds
    p = subprocess.Popen(cmd,env=self.env,cwd=self.lab,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,start_new_session=True)
    try:
      while True:
        left = end-time.monotonic()
        if left<=0: raise TimeoutError('phase deadline')
        try: code = p.wait(timeout=min(60,left))
        except subprocess.TimeoutExpired:
          if time.monotonic()>=end: raise TimeoutError('phase deadline')
          self.sync(timeout=min(60,end-time.monotonic()))
          continue
        if code: raise RuntimeError('worker failed')
        return
    finally:
      if p.poll() is None:
        os.killpg(p.pid,signal.SIGKILL)
        p.wait()

  def step(self,name,action):
    if name in self.summary['done']: return
    self.summary['active'] = name
    try:
      self.summary['results'][name] = action()
      self.summary['done'].append(name)
      self.summary.pop('active')
    except Exception as exc:
      self.summary['failure'] = type(exc).__name__
      raise
    finally: self.sync()

  def screen(self,tg,name):
    beam = name=='beam4'
    path = self.cache if beam else self.out/(name+'.json')
    limited = beam and self.a.max_beam_wall_min is not None
    records = stratified(self.records) if limited else self.records
    keys = [r['kernel_hash'] for r in records]
    try:
      self.job([tg/PY,'-m','scripts.vast_h100_p2_worker','_measure',name,path,*keys],
               60*self.a.max_beam_wall_min if limited else 5400)
    except (TimeoutError,subprocess.TimeoutExpired):
      if not limited: raise
    data = json.loads(path.read_text())
    attempted = [k for k in keys if k in data]
    complete = [k for k in attempted if data.get(k,{}).get('valid')]
    min_att, min_val = (15, 10) if limited else (60, 30)
    if len(attempted)<min_att or len(complete)<min_val:
      raise RuntimeError(f'incomplete reference: attempted={len(attempted)} valid={len(complete)}')
    if beam:
      save(self.out/'beam_keys.json',attempted)
      return dict(attempted=len(attempted),valid=len(complete),count=len(complete),sha256=sha(path))
    if name=='stock': return dict(attempted=len(attempted),valid=len(complete),count=len(complete))
    base = json.loads((self.out/'stock.json').read_text())
    paired = [kh for kh in complete if base.get(kh,{}).get('valid')]
    for kh in paired:
      if base[kh]['out_dtypes']!=data[kh]['out_dtypes']: raise RuntimeError('precision changed')
    return dict(count=len(paired),attempted=len(attempted),valid=len(complete),
                numerical_reference='seeded noopt and stock replay',
                speedup_vs_stock={k:base[k]['heuristic_us']/data[k]['heuristic_us'] for k in paired})

  def axis(self,name,flags):
    if '--selective-mode' in flags:
      tau = self.a.tau_val
      if tau is None:
        self.fetch('v3_p2/tau.json',self.lab/'tau.json')
        tau = float(json.loads((self.lab/'tau.json').read_text())['tau'])
      if not math.isfinite(tau): raise ValueError('nonfinite tau')
      flags = flags+['--tau-val',str(tau)]
    path = self.out/(name+'.json')
    self.job([PY,'envs/tinygrad_rsi/zero_ast_search.py','--device','cuda','--checkpoint','axis_jepa.pt',
              '--vocab','configs/v3_action_vocab.json','--kernels','out/beam_keys.json','--corpus',CORPUS,
              '--beam4-cache',self.cache,'--out-dir','out','--out-file',path.name,*flags])
    import importlib.util
    spec = importlib.util.spec_from_file_location('transfer',self.lab/'scripts/colab_v3_zero_ast_transfer_worker.py')
    transfer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(transfer)
    return transfer.summarize(json.loads(path.read_text()),json.loads((self.out/'beam_keys.json').read_text()))

  def patch(self,name):
    with tempfile.TemporaryDirectory(dir=self.root) as td:
      copy = Path(td)/'patched'
      run(['git','clone','-q','--local',self.tg,copy],self.env,self.root)
      run(['git','checkout','--detach',PIN],self.env,copy)
      diff = self.lab/'patches'/(name+'.diff')
      run(['git','apply','--check',diff],self.env,copy)
      run(['git','apply',diff],self.env,copy)
      run(['uv','venv','--python','3.12','.venv'],self.env,copy)
      run(['uv','pip','install','--python',PY,'-e','.'],self.env,copy)
      # Upstream test_ops imports torch. Give the tests their own disposable testing environment.
      testpy = self.root/'upstream-tests/bin/python'
      if not testpy.exists():
        run(['uv','venv','--python','3.12',testpy.parents[1]],self.env,self.root)
      run(['uv','pip','install','--python',testpy,'numpy','torch','--index','https://download.pytorch.org/whl/cpu'],self.env,self.root)
      run([testpy,'-m','unittest','test.runtime.test_linearizer.TestLinearizer.test_arg_dedup',
           'test.runtime.test_ops.TestOps.test_add'],self.env,copy)
      self.summary['results'][name+'_smoke'] = dict(passed=True,diff_sha256=sha(diff))
      self.sync()
      return self.screen(copy,name)

  def triton(self,live):
    if live:
      self.hf('sync',self.a.bucket+'/'+TRITON,self.lab/'ckpts')
      checksums = {f.name:sha(f) for f in (self.lab/'ckpts').glob('*.pt')}
      if not checksums or self.summary.setdefault('triton_sha256',checksums)!=checksums: raise ValueError('checkpoint mismatch')
      self.sync()
      self.job([PY,'-m','envs.triton_jepa.live_autotuner','--models','ckpts','--out','out/live.jsonl'])
    else:
      extra = [] if self.a.arch=='amd_mi350x' else ['--benchmark-torch-compile']
      self.job([PY,'-m','envs.triton_jepa.harvester','--out','out/triton',*extra])
    return dict(completed=True)

  def execute(self):
    try:
      self.bootstrap()
      if self.a.smoke_only: return self.summary
      if self.a.arch=='amd_mi350x':
        # On high-rate MI350X, secure full 3,456-config ROCm Triton corpus + live cross-vendor transfer FIRST.
        self.step('harvester',lambda:self.triton(False))
        self.step('live_autotuner',lambda:self.triton(True))
      self.step('beam4',lambda:self.screen(self.tg,'beam4'))
      for name,flags in self.plan['methods'].items(): self.step(name,lambda:self.axis(name,flags))
      self.step('stock',lambda:self.screen(self.tg,'stock'))
      for name in self.plan['patches']: self.step(name,lambda:self.patch(name))
      if self.a.arch!='amd_mi350x':
        self.step('harvester',lambda:self.triton(False))
        self.step('live_autotuner',lambda:self.triton(True))
      self.summary['complete'] = True
      self.sync()
      return self.summary
    finally:
      if self.summary.get('telemetry',{}).get('locked'): run(['nvidia-smi','-rgc'],self.env,self.root,check=False)


def main(argv=None,runpod=False):
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument('--plan-only',action='store_true')
  p.add_argument('--make-code-bundle',type=Path)
  p.add_argument('--bucket',default=os.environ.get('TINY_RSI_HF_BUCKET','hf://buckets/your-org/tiny-rsi-traces'))
  p.add_argument('--code-bundle-path',default=BUNDLE)
  p.add_argument('--root',type=Path,default=Path('/tmp/tiny-rsi-p2'))
  p.add_argument('--tau-val',type=float)
  p.add_argument('--arch',choices=list(ARCH)[1:] if runpod else ['h100'],default='amd_mi350x' if runpod else 'h100')
  p.add_argument('--smoke-only',action='store_true')
  p.add_argument('--max-beam-wall-min',type=float)
  a = p.parse_args(argv)
  a.bucket = a.bucket.rstrip('/')
  if a.arch=='amd_mi350x' and a.max_beam_wall_min is None: a.max_beam_wall_min = 25
  if a.max_beam_wall_min is not None and not 0<a.max_beam_wall_min<=25: p.error('invalid BEAM wall')
  try:
    plan = build_plan(a)
    if a.plan_only: result = plan
    elif a.make_code_bundle: result = bundle(a.make_code_bundle)
    else:
      if not os.getenv('HF_TOKEN') or os.environ['HF_TOKEN'] in a.bucket: p.error('configure credentials via environment')
      if a.smoke_only:
        signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('smoke alarm')))
        signal.alarm(480 if a.arch=='amd_mi350x' else 180)
      result = Session(a,plan).execute()
    print(scrub(json.dumps(result,allow_nan=False)))
    return 0
  except Exception as exc:
    print(f"{type(exc).__name__}: {scrub(str(exc))[:300]}",file=sys.stderr)
    return 1


if __name__=='__main__':
  if sys.argv[1:2]==['_measure']: measure(sys.argv[2],Path(sys.argv[3]),sys.argv[4:])
  else: raise SystemExit(main())
