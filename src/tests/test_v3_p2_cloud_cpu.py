"""No cloud CLI, network, GPU or ML imports. Exercise the real supervisor against fake CLIs."""
import base64
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tarfile

import pytest

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(LAB))
from scripts import cloud_budget_runner as runner
from scripts import vast_h100_p2_worker as worker

TOKEN = 'hf_'+'Z'*25
KEY = 'provider-'+'X'*20


@pytest.fixture(autouse=True)
def offline(monkeypatch):
  monkeypatch.setenv('CUDA_VISIBLE_DEVICES','')
  monkeypatch.setenv('HF_TOKEN',TOKEN)
  monkeypatch.setenv('RUNPOD_API_KEY',KEY)
  monkeypatch.delenv('TINY_RSI_HF_BUCKET',raising=False)
  monkeypatch.setattr(runner,'cli',lambda *a,**kw: pytest.fail('unexpected cloud call'))


def clean(text):
  for value in (TOKEN,KEY,base64.b64encode(TOKEN.encode()).decode(),str(Path.home())): assert value not in text


@pytest.mark.parametrize('cap',[8.501,9.51,10,.5,float('nan'),float('inf')])
def test_budget(cap):
  with pytest.raises(ValueError): runner.hard_wall_s(cap,4,True)
  with pytest.raises(SystemExit): runner.main(['--provider','vast','--dry-run','--max-spend-usd',str(cap)])


def test_rate_and_wall():
  for rate in (None,0,-1,float('nan'),float('inf')):
    with pytest.raises(ValueError): runner.hard_wall_s(8.5,rate,True)
  with pytest.raises(ValueError): runner.hard_wall_s(8.5,2)
  assert runner.hard_wall_s(8.50,5.47,True)==int((8.5-.50)/5.47*3600)
  with pytest.raises(SystemExit): runner.main(['--provider','runpod','--smoke-timeout-s','601'])


@pytest.mark.parametrize('provider',['vast','runpod'])
def test_offline(provider,capsys):
  assert runner.main(['--provider',provider,'--plan-only'])==0
  result = capsys.readouterr().out
  clean(result)
  assert json.loads(result)['spend_usd']==0


@pytest.mark.parametrize('arch',list(worker.ARCH))
def test_worker_plans(arch):
  script = 'vast_h100_p2_worker.py' if arch=='h100' else 'runpod_amd_p2_worker.py'
  args = [sys.executable,'-B',str(LAB/'scripts'/script),'--plan-only','--arch',arch]
  text = subprocess.check_output(args,text=True)
  clean(text)
  plan = json.loads(text)
  assert plan['bucket_dest']=='hf://buckets/your-org/tiny-rsi-traces/v3_p2/'+arch
  assert plan['kernels']==60 and plan['dev']==('HIP' if arch=='amd_mi350x' else 'CUDA')
  assert plan['scrub_mib']>=(768 if arch=='amd_mi350x' else 96)
  assert plan['tinygrad_sha']==worker.PIN and not plan['allow_test_size']
  assert plan['drift_limit_pct']==3 and plan['target']==worker.ARCH[arch]
  assert len(plan['methods'])==(5 if arch=='h100' else 3)
  if arch=='amd_mi350x':
    assert plan['max_beam_wall_min']==25
    assert json.loads(subprocess.check_output(args+['--smoke-only']))['steps'][-1]=='smoke'


def test_redaction():
  clean(worker.scrub('|'.join((TOKEN,KEY,base64.b64encode(TOKEN.encode()).decode(),str(Path.home()/'test')))))


@pytest.fixture
def fake(monkeypatch,tmp_path):
  monkeypatch.setenv('TINY_RSI_HF_BUCKET','hf://buckets/'+tmp_path.name+'/mock')
  home = tmp_path/'local'
  for name in ('.ssh/id_ed25519','.runpod/ssh/runpodctl-ssh-key'):
    path = home/name
    path.parent.mkdir(parents=True,exist_ok=True)
    path.touch()
  monkeypatch.setattr(Path,'home',lambda: home)
  monkeypatch.setattr(runner.time,'sleep',lambda n:None)
  state = dict(commands=[],active=[],error=None,rate=5.48)
  def cli(cmd,timeout,data=None,raw=False):
    cmd = list(map(str,cmd))
    assert TOKEN not in str(cmd) and KEY not in str(cmd)
    assert timeout>0
    state['commands'].append(cmd)
    command = ' '.join(cmd[:3])
    if command in ('vastai show instances','runpodctl pod list'): return state['active'].copy()
    if command=='vastai search offers':return [dict(gpu_name='H100 SXM',num_gpus=1,id=33,dph_total=state['rate'])]
    if command=='runpodctl gpu list':
      return [dict(id=name,securePrice=state['rate']) for name in runner.NAMES.values()
              if state['error']!='stock' or 'AMD' not in name]
    if command in ('vastai create instance','runpodctl pod create'):
      assert not state['active']
      label = cmd[cmd.index('--label' if cmd[0]=='vastai' else '--name')+1]
      state['active'].append(dict(id='123',label=label,name=label,ssh_host='host',ssh_port=22,publicIp='host',
                                  portMappings={'22':123},costPerHr=5.48,dph_total=5.48))
      if state['error']=='create': raise subprocess.TimeoutExpired(cmd,timeout)
      return dict(id='123',new_contract=123)
    if command in ('vastai destroy instance','runpodctl pod remove'):
      assert cmd[-1]=='123'
      if state['error']!='remove':state['active'].clear()
      return
    if cmd[0]=='scp':return
    assert cmd[0]=='ssh'
    if cmd[-1]=='true':
      if state['error']=='first_key' and cmd[2].endswith('id_ed25519'):raise RuntimeError('key failure')
      return
    assert data==(TOKEN+'\n').encode()
    if '--smoke-only' in cmd[-1]:
      assert timeout<=180
      if state['error']=='smoke' and 'amd_mi350x' in cmd[-1]:raise RuntimeError(TOKEN+KEY)
    elif state['error']=='timeout':raise subprocess.TimeoutExpired(cmd,timeout)
    elif state['error']=='remote':raise RuntimeError(TOKEN+KEY)
    elif state['error']=='signal':signal.raise_signal(signal.SIGTERM)
  monkeypatch.setattr(runner,'cli',cli)
  return state


@pytest.mark.parametrize('provider,err',[('vast',None),('vast','timeout'),('vast','remote'),('runpod','smoke'),
    ('runpod',None),('runpod','first_key'),('runpod','create'),('runpod','signal')])
def test_destroy(provider,err,fake,tmp_path):
  fake['error'] = err
  args = ['--provider',provider,'--amd-template','rocm','--out-dir',str(tmp_path)]
  if err=='signal':
    with pytest.raises(KeyboardInterrupt): runner.main(args)
  else: assert runner.main(args)==int(err not in (None,'first_key'))
  text = next(tmp_path.glob('cloud_receipt_*.json')).read_text()
  clean(text)
  receipt = json.loads(text)
  assert receipt['destroyed_verified'] and receipt['instance_id']=='123' and not fake['active']
  if err=='smoke':assert not receipt['smoke_ok'] and receipt['est_spend_usd']<.95
  assert fake['commands'][-2][:3]==(['vastai','destroy','instance'] if provider=='vast' else ['runpodctl','pod','remove'])
  assert fake['commands'][-1][:3]==(['vastai','show','instances'] if provider=='vast' else ['runpodctl','pod','list'])


def test_fallback_shares_budget(fake,tmp_path):
  fake['error']='smoke'
  assert runner.main(['--provider','runpod','--amd-template','rocm','--fallback','nvidia_b200','--out-dir',str(tmp_path)])==0
  assert any('vm936006d3' in c and 'NVIDIA B200' in c for c in fake['commands'])
  doc = json.loads(next(tmp_path.glob('*b200.json')).read_text())
  assert doc['smoke_ok'] and doc['hard_wall_s']<runner.hard_wall_s(8.5,5.48,True)


def test_failed_destroy_blocks_fallback(fake,tmp_path):
  fake['error']='remove'
  with pytest.raises(RuntimeError,match='UNVERIFIED'):
    runner.main(['--provider','runpod','--amd-template','rocm','--fallback','nvidia_h200','--out-dir',str(tmp_path)])
  assert not json.loads(next(tmp_path.glob('*.json')).read_text())['destroyed_verified']


def test_bad_quote_never_creates(fake,tmp_path):
  fake['rate']=0
  with pytest.raises(ValueError): runner.main(['--provider','vast','--out-dir',str(tmp_path)])
  assert not any('create' in cmd for cmd in fake['commands'])


def test_bundle_and_staged_adapters(tmp_path):
  if not (LAB/worker.OOD).exists():pytest.skip('local frozen corpus absent')
  archive = tmp_path/'code.tar.gz'
  info = worker.bundle(archive)
  assert info['sha256']==worker.sha(archive)==Path(str(archive)+'.sha256').read_text().split()[0]
  with tarfile.open(archive) as tf:tf.extractall(tmp_path,filter='data')
  stage = tmp_path/'src'
  for branch in worker.PATCHES:assert (stage/'patches'/(branch+'.diff')).stat().st_size>0
  rows = worker.stratified(worker.frozen(stage))[:30]
  assert {sum(r['model_family']==family for r in rows) for family in {r['model_family'] for r in rows}}=={10}
  worker.stage_helpers(stage,'HIP',768)
  for f in ('scripts/gpu_guard.py','envs/tinygrad_rsi/tg_worker.py','envs/tinygrad_rsi/jepa_search.py',
            'envs/tinygrad_rsi/zero_ast_search.py','envs/triton_jepa/harvester.py','envs/triton_jepa/live_autotuner.py'):
    compile((stage/f).read_text(),f,'exec')
  assert worker.sha(stage/'data/splits.json')==worker.sha(LAB/'data/splits.json')


def test_no_stock_quotes_only_fallback(fake,tmp_path):
  fake['error']='stock'
  assert runner.main(['--provider','runpod','--fallback','nvidia_h200','--out-dir',str(tmp_path)])==0
  creates = [c for c in fake['commands'] if 'create' in c]
  assert len(creates)==1 and 'NVIDIA H200' in creates[0]
  rec = json.loads(next(tmp_path.glob('*mi350x.json')).read_text())
  assert rec['failure']=='NoStock' and rec['est_spend_usd']==0


def test_smoke_deadline_includes_boot(monkeypatch,fake,tmp_path):
  clock = [0.]
  monkeypatch.setattr(runner.time,'monotonic',lambda:clock[0])
  def late_connect(self):
    assert self.deadline+30<=600 and (self.deadline+30)*self.rate/3600<.95
    clock[0]=self.deadline
    raise TimeoutError('boot')
  monkeypatch.setattr(runner.Lease,'connect',late_connect)
  assert runner.main(['--provider','runpod','--amd-template','rocm','--out-dir',str(tmp_path)])==1
  rec = json.loads(next(tmp_path.glob('*mi350x.json')).read_text())
  assert rec['destroyed_verified'] and not rec['smoke_ok'] and rec['est_spend_usd']<.95
