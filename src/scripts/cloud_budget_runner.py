#!/usr/bin/env python3
"""Single-flight cloud supervisor. Requires an empty account and provider CLI auth.

Upload the verified bundle + sidecar first. Supply HF_TOKEN through the environment.
A local watchdog cannot enforce provider billing during network loss or SIGKILL;
use provider-side credit limits too. Never retry an ambiguous create.
"""
import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import re
import shlex
import shutil
import signal
import subprocess
import time
import uuid

HERE = Path(__file__).resolve().parent
NAMES = {'h100':'H100 SXM', 'amd_mi350x':'AMD Instinct MI350 OAM',
         'nvidia_b200':'NVIDIA B200', 'nvidia_h200':'NVIDIA H200',
         'nvidia_a100':'NVIDIA A100-SXM4-80GB', 'nvidia_4090':'NVIDIA GeForce RTX 4090'}
CAP = 8.50


def _rp_exe():
  if shutil.which('runpodctl'): return 'runpodctl'
  cand = Path.home()/'.local/bin/runpodctl'
  return str(cand) if cand.is_file() else 'runpodctl'


def _scrub(text):
  s = str(text)
  for key, val in os.environ.items():
    if val and any(tok in key.upper() for tok in ('TOKEN','API_KEY','SECRET','PASSWORD')):
      s = s.replace(val, '***')
  s = s.replace(str(Path.home()), '<redacted>')
  return re.sub(r'/(?:home|Users)/[^/\s"\\]+|hf_[A-Za-z0-9]{12,}', '<redacted>', s)


class NoStock(RuntimeError): pass


def hard_wall_s(max_spend_usd, hourly_rate, verified=False):
  if not .50 < max_spend_usd <= CAP: raise ValueError('budget must be in (0.50, 8.50]')
  if not verified or not hourly_rate or not math.isfinite(hourly_rate) or hourly_rate <= 0:
    raise ValueError('missing verified hourly rate')
  seconds = int((max_spend_usd - .50) / hourly_rate * 3600)
  if seconds <= 30 or hourly_rate*30/3600 > .50: raise ValueError('insufficient teardown margin')
  return seconds


def utc(): return datetime.now(timezone.utc).isoformat()


def cli(cmd, timeout, data=None, raw=False, log_path=None):
  if timeout <= 0: raise TimeoutError('deadline')
  env = {k:v for k,v in os.environ.items() if k != 'HF_TOKEN'}
  proc = subprocess.run(cmd, input=data or b'', capture_output=True, timeout=timeout, env=env)
  if log_path is not None:
    out = _scrub((proc.stdout or b'').decode('utf-8', 'replace')) + '\n' + _scrub((proc.stderr or b'').decode('utf-8', 'replace'))
    Path(log_path).write_text(out)
  if proc.returncode:
    err = _scrub(((proc.stderr or b'') + b' ' + (proc.stdout or b''))[-600:].decode('utf-8', 'replace')).strip()
    raise RuntimeError(f'cloud command failed ({proc.returncode}): {err}')
  return None if raw else json.loads(proc.stdout)


def rows(doc, key):
  result = doc[key] if isinstance(doc, dict) else doc
  if not isinstance(result, list): raise ValueError('unexpected provider response')
  return result


def identifier(value):
  if not value or not re.fullmatch('[A-Za-z0-9_-]+', str(value)): raise ValueError('invalid instance id')
  return str(value)


class Lease:
  def __init__(self, args, arch, budget):
    self.a, self.arch, self.budget = args, arch, budget
    self.vast, self.amd = arch == 'h100', arch == 'amd_mi350x'
    self.label = 'p2-'+uuid.uuid4().hex[:16]
    self.id = None
    self.name = NAMES[arch]
    self.rp = _rp_exe()
    self.list_cmd = ['vastai','show','instances','--raw'] if self.vast else [self.rp,'pod','list']

  def inventory(self, timeout=10):
    return rows(cli(self.list_cmd, timeout), 'instances' if self.vast else 'pods')

  def quote(self):
    if not any(k.is_file() for k in self.keys()): raise RuntimeError('no SSH key')
    if self.inventory(): raise RuntimeError('account must be empty')
    if self.vast:
      offers = rows(cli(['vastai','search','offers','gpu_name=H100_SXM num_gpus=1 reliability>=0.98 verified=true rentable=true rented=false disk_space>=80',
                         '--storage','80','--type','on-demand','--raw'], 30), 'offers')
      offer = min((o for o in offers if o['gpu_name'] in ('H100 SXM','H100 SXM5','H100_SXM') and o['num_gpus']==1),
                  key=lambda o: float(o['dph_total']))
      self.rate = float(offer['dph_total'])
      return ['vastai','create','instance',identifier(offer['id']),'--image','nvidia/cuda:13.0.2-devel-ubuntu24.04',
              '--disk','80','--ssh','--label',self.label,'--raw']
    gpus = rows(cli([self.rp,'gpu','list'], 30), 'gpus')
    item = next((g for g in gpus if (g.get('gpuId') or g.get('id')) == self.name), None)
    if item is None or item.get('available') is False: raise NoStock('requested GPU unavailable')
    sec = float(item.get('securePricePerHr') or item.get('securePrice') or item.get('secureCloudPrice') or item.get('secure_price') or 0)
    com = float(item.get('communityPricePerHr') or item.get('communityPrice') or 0)
    cloud_type = 'SECURE'
    if self.amd:
      self.rate = sec
    elif getattr(self.a, 'cloud_type', None) == 'COMMUNITY' and com > 0:
      cloud_type, self.rate = 'COMMUNITY', com
    elif sec > 0 and (sec <= 6.0 or com <= 0):
      self.rate = sec
    elif com > 0:
      cloud_type, self.rate = 'COMMUNITY', com
    else:
      self.rate = sec
    template = self.a.amd_template if self.amd else 'vm936006d3'
    amd_image = getattr(self.a, 'amd_image', None)
    if self.amd and not template and amd_image:
      boot = 'bash -c "apt-get update -qq && apt-get install -y -qq openssh-server >/dev/null && mkdir -p /run/sshd /root/.ssh && chmod 700 /root/.ssh && printf %s\\\\n \\"$PUBLIC_KEY\\" >> /root/.ssh/authorized_keys && chmod 600 /root/.ssh/authorized_keys && exec /usr/sbin/sshd -D"'
      return [self.rp,'pod','create','--name',self.label,'--image',amd_image,'--docker-args',boot,
              '--gpu-id',self.name,'--gpu-count','1','--cloud-type',cloud_type,'--ports','22/tcp','--container-disk-in-gb','80']
    if not template: raise ValueError('specify ROCm --amd-template or --amd-image')
    return [self.rp,'pod','create','--name',self.label,'--template-id',identifier(template),
            '--gpu-id',self.name,'--gpu-count','1','--cloud-type',cloud_type,'--ports','22/tcp','--container-disk-in-gb','80']

  def left(self, limit):
    return min(limit, self.deadline-time.monotonic())

  def keys(self):
    keys = [Path.home()/'.ssh/id_ed25519']
    if not self.vast: keys.append(Path.home()/'.runpod/ssh/runpodctl-ssh-key')
    return keys

  def connect(self):
    while self.left(10)>0:
      if self.vast:
        item = next((i for i in self.inventory(self.left(10)) if str(i['id']) == self.id), None)
      else:
        item = None
        try:
          got = cli([self.rp,'pod','get',self.id], self.left(10))
          if isinstance(got, dict) and str(got.get('id')) == self.id: item = got
        except Exception:
          item = next((i for i in self.inventory(self.left(10)) if str(i['id']) == self.id), None)
      if item:
        rate = float(item.get('dph_total' if self.vast else 'costPerHr') or 0)
        if not math.isfinite(rate) or rate<=0: raise RuntimeError('unverified price')
        if rate>self.rate:
          self.rate = rate
          raise RuntimeError('increased price')
        if self.vast:
          host,port = item.get('ssh_host'),item.get('ssh_port')
          if not (host and port) and item.get('public_ipaddr') and isinstance(item.get('ports'), dict):
            m22 = item['ports'].get('22/tcp') or []
            if m22 and isinstance(m22[0], dict): host, port = item['public_ipaddr'], m22[0].get('HostPort')
        else:
          ssh_info = item.get('ssh') if isinstance(item.get('ssh'), dict) else {}
          host = ssh_info.get('ip') or item.get('publicIp')
          port = ssh_info.get('port') or (item.get('portMappings') or {}).get('22')
        if host and port:
          if not re.fullmatch('[A-Za-z0-9.-]+', host): raise ValueError('invalid hostname')
          remote = 'root@'+host
          for key in self.keys():
            if not key.is_file(): continue
            opts = ['-i',str(key),'-o','IdentitiesOnly=yes','-o','BatchMode=yes','-o','StrictHostKeyChecking=accept-new',
                    '-o','ConnectTimeout=5','-o',f'Port={int(port)}']
            ssh = ['ssh',*opts,remote]
            try: cli(ssh+['true'], self.left(8), raw=True)
            except (RuntimeError, subprocess.TimeoutExpired): continue
            files = [HERE/'vast_h100_p2_worker.py', HERE/'runpod_amd_p2_worker.py']
            cli(['scp',*opts,*map(str,files),remote+':/tmp/'], self.left(30), raw=True)
            return ssh
      time.sleep(max(0,self.left(3)))
    raise TimeoutError('SSH deadline')

  def remote(self, ssh, smoke):
    worker = 'vast_h100_p2_worker.py' if self.vast else 'runpod_amd_p2_worker.py'
    cmd = ['python3','/tmp/'+worker,'--bucket',self.a.bucket]
    if not self.vast: cmd += ['--arch',self.arch]
    if smoke: cmd.append('--smoke-only')
    elif self.a.tau_val is not None: cmd += ['--tau-val',str(self.a.tau_val)]
    # read is a shell builtin; no token in process arguments or files.
    script = ('set +x; IFS= read -r HF_TOKEN || exit 1; '
              'command -v python3 >/dev/null || (apt-get update -qq && apt-get install -y python3) || exit 1; '
              'export HF_TOKEN; exec '+shlex.join(cmd))
    cli(ssh+[script], self.left(180 if smoke else self.wall), (os.environ['HF_TOKEN']+'\n').encode(), raw=True)

  def destroy(self):
    # A timed-out create may already have been accepted. Reconcile by unique name only.
    deadline = time.monotonic()+28
    def left(limit): return min(limit,deadline-time.monotonic())
    for attempt in range(5):
      if left(1)<=0: break
      try:
        if not self.id:
          matches = [i for i in self.inventory(left(5)) if i.get('label' if self.vast else 'name') == self.label]
          if matches: self.id = identifier(matches[0]['id'])
        if self.id:
          cmd = ['vastai','destroy','instance','-y',self.id] if self.vast else [self.rp,'pod','remove',self.id]
          try: cli(cmd, left(8), raw=True)
          except Exception: pass
          if not any(str(i.get('id')) == self.id for i in self.inventory(left(5))): return True
      except Exception: pass
      time.sleep(1)
    return False

  def receipt(self,rec):
    path = self.a.out_dir/f'cloud_receipt_{self.a.provider}_{self.arch}.json'
    path.write_text(json.dumps(rec,indent=2,allow_nan=False)+'\n')

  def run(self):
    try: create = self.quote()
    except NoStock:
      if not self.amd or not self.a.fallback or self.inventory(): raise
      # No create was submitted. A requested NVIDIA fallback must obtain its own quote.
      rec = dict(gpu_name=self.name,instance_id=None,hourly_rate_usd=None,start_utc=utc(),end_utc=utc(),
                 elapsed_s=0,est_spend_usd=0,destroyed_verified=True,smoke_ok=False,completed=False,failure='NoStock')
      self.receipt(rec)
      return rec
    self.wall = hard_wall_s(self.budget,self.rate,True)
    start = time.monotonic()
    end = start+self.wall
    self.deadline = end
    if self.amd:
      # Include boot, SSH, and teardown in both smoke ceilings.
      end = min(end,start+80*60)
      self.deadline = min(end,start+min(self.a.smoke_timeout_s, int(.94/self.rate*3600)))-30
      if self.deadline<=start: raise ValueError('rate too high for smoke allowance')
    rec = dict(gpu_name=self.name, hourly_rate_usd=self.rate,start_utc=utc(),hard_wall_s=self.wall,
               destroyed_verified=False,smoke_ok=None if self.vast else False,completed=False)
    def stop(*_): raise KeyboardInterrupt
    handlers = {sig:signal.signal(sig,stop) for sig in (signal.SIGTERM,signal.SIGINT)}
    try:
      created = cli(create,self.left(60))
      self.id = identifier(created['new_contract' if self.vast else 'id'])
      ssh = self.connect()
      if not self.vast:
        self.remote(ssh,True)
        if self.left(1)<=0: raise TimeoutError('smoke deadline exceeded')
        rec['smoke_ok'] = True
        self.deadline = end
      self.remote(ssh,False)
      rec['completed'] = True
    except Exception as exc:
      rec['failure'] = type(exc).__name__
      rec['failure_detail'] = _scrub(str(exc))[:400]
    finally:
      for sig in handlers: signal.signal(sig,signal.SIG_IGN)
      try:
        ok = self.destroy()
        elapsed = time.monotonic()-start
        rec.update(instance_id=self.id,end_utc=utc(),elapsed_s=elapsed,est_spend_usd=elapsed*self.rate/3600,destroyed_verified=ok)
        rec['hourly_rate_usd'] = self.rate
        self.receipt(rec)
        if not ok: raise RuntimeError('DESTRUCTION UNVERIFIED: check provider immediately')
      finally:
        for sig,old in handlers.items(): signal.signal(sig,old)
    return rec


def main(argv=None):
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument('--provider',choices=['vast','runpod'],required=True)
  p.add_argument('--arch',choices=NAMES)
  p.add_argument('--fallback',choices=['nvidia_b200','nvidia_h200','nvidia_a100','nvidia_4090'])
  p.add_argument('--amd-template',help='MI350X template with ROCm PyTorch, Triton and SSH already installed')
  p.add_argument('--amd-image',help='Custom ROCm Docker image for MI350X (e.g. rocm/pytorch:latest) with auto sshd boot')
  p.add_argument('--cloud-type',choices=['SECURE','COMMUNITY'])
  p.add_argument('--tau-val',type=float,help='frozen train-only selective threshold; otherwise read v3_p2/tau.json')
  p.add_argument('--bucket',default=os.environ.get('TINY_RSI_HF_BUCKET','hf://buckets/your-org/tiny-rsi-traces'))
  p.add_argument('--max-spend-usd',type=float,default=8.50)
  p.add_argument('--smoke-timeout-s',type=int,default=600)
  p.add_argument('--out-dir',type=Path,default=HERE.parent/'runs/v3_p2')
  p.add_argument('--dry-run','--plan-only',action='store_true')
  a = p.parse_args(argv)
  a.arch = a.arch or ('h100' if a.provider=='vast' else 'amd_mi350x')
  if (a.arch=='h100') != (a.provider=='vast') or (a.fallback and a.arch!='amd_mi350x'): p.error('provider/architecture mismatch')
  if not .5 < a.max_spend_usd <= CAP or not 30 < a.smoke_timeout_s <= 600: p.error('unsafe budget or smoke timeout')
  if a.dry_run:
    print(json.dumps(dict(provider=a.provider,arch=a.arch,max_spend_usd=a.max_spend_usd,smoke_timeout_s=a.smoke_timeout_s,
                          fallback=a.fallback,rate_source='live provider quote required',spend_usd=0)))
    return 0
  token = os.getenv('HF_TOKEN','')
  if (not token or not token.isprintable() or token in a.bucket or '/your-org/' in a.bucket or
      not re.fullmatch(r'hf://buckets/[\w.-]+/[\w.-]+',a.bucket)): p.error('configure bucket and HF_TOKEN')
  if a.tau_val is not None and not math.isfinite(a.tau_val): p.error('invalid threshold')
  a.out_dir.mkdir(parents=True,exist_ok=True)
  rec = Lease(a,a.arch,a.max_spend_usd).run()
  if a.fallback and not rec['smoke_ok'] and rec['destroyed_verified']:
    remaining = a.max_spend_usd-rec['est_spend_usd']-(.50 if rec['instance_id'] else 0)
    if remaining > .50: rec = Lease(a,a.fallback,remaining).run()
  return int(not rec['completed'])


if __name__ == '__main__': raise SystemExit(main())
