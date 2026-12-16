#!/usr/bin/env python3
"""Runpod launcher. Copy alongside vast_h100_p2_worker.py. Use a ROCm PyTorch
image with Triton installed for the 180 s smoke check. No ML imports at boot.
"""
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time


def smi(*args):
  return json.loads(subprocess.check_output([*args,'--json'],text=True,timeout=10,stderr=subprocess.DEVNULL))


def fields(doc):
  if isinstance(doc,list):
    for x in doc: yield from fields(x)
  if isinstance(doc,dict):
    for k,v in doc.items():
      yield k.lower(),v
      yield from fields(v)


def number(x):
  if isinstance(x, bool) or x is None: return None
  m = re.search(r'-?\d+(?:\.\d+)?', str(x))
  return float(m[0]) if m else None


def _extract_clk(data, prefixes):
  vals = []
  for k, v in data:
    kl = k.lower()
    if any(kl == p or kl.startswith(p + '_') or p in kl for p in prefixes):
      if isinstance(v, (list, dict)):
        for sk, sv in fields(v):
          if any(t in sk for t in ('clk', 'cur', 'val', 'freq')) or not isinstance(sv, (list, dict)):
            n = number(sv)
            if n is not None and n > 0: vals.append(n)
      else:
        n = number(v)
        if n is not None and n > 0: vals.append(n)
  return vals


def amd_gpu():
  gfx = mem = temp = None
  try:
    if not shutil.which('amd-smi'): raise FileNotFoundError('no amd-smi')
    data = list(fields(smi('amd-smi','metric','-g','0','-c','-t')))
    gvals = _extract_clk(data, ('gfx', 'sclk'))
    mvals = _extract_clk(data, ('mem_0', 'mem', 'mclk'))
    tvals = []
    for k, v in data:
      if any(t in k for t in ('edge', 'hotspot', 'junction', 'mem_temp', 'temperature')):
        if isinstance(v, (list, dict)):
          for _, sv in fields(v):
            n = number(sv)
            if n is not None and 0 < n < 150: tvals.append(n)
        else:
          n = number(v)
          if n is not None and 0 < n < 150: tvals.append(n)
    if gvals and mvals and tvals:
      gfx, mem, temp = gvals[0], mvals[0], max(tvals)
  except (OSError,ValueError,StopIteration,TypeError,subprocess.SubprocessError):
    pass
  if not (gfx and mem and temp):
    raw = smi('rocm-smi','-d','0','--showclocks','--showtemp')
    card = raw.get('card0') if isinstance(raw, dict) else raw
    if not isinstance(card, dict): card = next(iter(raw.values())) if isinstance(raw, dict) and raw else {}
    data = list(fields(card))
    gvals = [n for k, v in data if 'sclk' in k and 'level' not in k for n in (number(v),) if n is not None and n > 0]
    mvals = [n for k, v in data if 'mclk' in k and 'level' not in k for n in (number(v),) if n is not None and n > 0]
    tvals = [n for k, v in data if 'temp' in k for n in (number(v),) if n is not None and 0 < n < 150]
    if not (gvals and mvals and tvals): raise RuntimeError(f'unparseable AMD telemetry keys={list(card.keys())[:10]}')
    gfx, mem, temp = gvals[0], mvals[0], max(tvals)
  if min(gfx,mem)<=0 or not 0<temp<=80: raise RuntimeError(f'unsafe AMD telemetry gfx={gfx} mem={mem} temp={temp}')
  return {'name':'MI350X','uuid':'gpu0','index':0,'persistence_mode':'N/A','temperature.gpu':temp,
          'clocks.current.graphics':gfx,'clocks.current.memory':mem}


def amd_gpus(): return [amd_gpu()]


def amd_apps():
  pids = []
  try:
    if not shutil.which('amd-smi'): raise FileNotFoundError
    pids = [int(n) for k,v in fields(smi('amd-smi','process','-g','0')) if k=='pid' for n in (number(v),) if n is not None]
  except (OSError,ValueError,TypeError,subprocess.SubprocessError):
    try:
      pids = [int(v) for v in re.findall(r'PID\s*[: ]\s*(\d+)',json.dumps(smi('rocm-smi','--showpids')),re.I)]
    except (OSError,ValueError,TypeError,subprocess.SubprocessError):
      pids = []
  return [dict(gpu_uuid='gpu0',pid=p,process_name='compute') for p in pids]


def hip_timer(W,repeats,warmup):
  """Reuse the pinned worker's HCQ linker, not its CUDA-only direct launch ABI."""
  from tinygrad import Device, Tensor, dtypes
  from tinygrad.uop.ops import UOp
  from tinygrad.codegen import to_program
  class HipTimer(W.GpuTimer):
    def __init__(self):
      self.device = os.environ['DEV']
      self.dev = Device[self.device]
      self.ren = self.dev.renderer
      self.repeats,self.warmup = repeats,warmup
      self.gate_timeouts = self.scrub_count = 0
      # CDNA4 SKU features in tg_worker order, CC zero denotes non-CUDA.
      self.spec = [256.,256.,8000.,2307.,72.1,160.,288.,0.]
      n = W.L2_SCRUB_BYTES//4
      self.scrub_buf = UOp.new_buffer(self.device,n,dtypes.float32)
      ast = (Tensor.empty(n,device=self.device)+1).schedule_linear().src[0].without_after.src[0]
      self.scrub_lin = self.link(to_program(ast,self.ren),[self.scrub_buf,self.scrub_buf])
      self.scrub_bytes = self.scrub_buf.buffer.nbytes
      self.scrub_launch = lambda:self.run(self.scrub_lin)
      a = Tensor.empty(2048,2048,device=self.device)
      h = (a@Tensor.empty_like(a)).schedule_linear().src[-1].without_after.src[0]
      self.bufs = [UOp.new_buffer(self.device,2048**2,dtypes.float32) for _ in range(3)]
      self.heavy_lin = self.link(to_program(h,self.ren),self.bufs)
      self.heavy_launch = lambda:self.run(self.heavy_lin)
      self.heavy_launch(); self.scrub(); self.sync()
      t = time.perf_counter()
      for _ in range(3): self.scrub(); self.heavy_launch()
      self.sync()
      self.load_iter_s = max((time.perf_counter()-t)/3,1e-4)

    def time_once(self,lin,var_vals=None):
      self.sync(); self.scrub(); self.sync()
      t = time.perf_counter_ns()
      self.run(lin,var_vals); self.sync()
      return (time.perf_counter_ns()-t)/1000
  return HipTimer()


def torch_smoke(arch):
  global tl
  import torch
  import triton
  import triton.language as tl
  if not torch.cuda.is_available() or torch.cuda.device_count()!=1: raise RuntimeError('require one visible GPU')
  prop = torch.cuda.get_device_properties(0)
  if arch=='amd_mi350x':
    if not torch.version.hip or not prop.gcnArchName.startswith('gfx950'):
      raise RuntimeError(f'wrong ROCm device: hip={torch.version.hip} arch={prop.gcnArchName} name={prop.name}')
  elif torch.cuda.get_device_capability() != {'nvidia_b200':(10,0),'nvidia_a100':(8,0),'nvidia_4090':(8,9)}.get(arch,(9,0)):
    raise RuntimeError('wrong CUDA device')

  @triton.jit
  def gemm(a,b,out):
    r = tl.arange(0,32)
    ix = r[:,None]*32+r[None,:]
    tl.store(out+ix,tl.dot(tl.load(a+ix),tl.load(b+ix),input_precision='ieee'))
  a,b = [torch.randn((32,32),device='cuda') for _ in range(2)]
  out = torch.empty_like(a)
  torch.set_float32_matmul_precision('highest')
  gemm[(1,)](a,b,out)
  ref = a@b
  torch.cuda.synchronize()
  if not torch.allclose(out,ref,atol=1e-4,rtol=1e-4): raise RuntimeError('Triton mismatch')
  print(json.dumps(dict(torch=torch.__version__,triton=triton.__version__,hip=torch.version.hip,
                        gpu=prop.name,atol=1e-4,rtol=1e-4)))


def tiny_smoke():
  from tinygrad import Device,Tensor
  from tinygrad.codegen.opt.search import get_kernel_actions
  from envs.tinygrad_rsi import tg_worker as W
  dev = os.environ['DEV']
  ren = Device[dev].renderer
  a,b = Tensor.ones(32,32,device=dev).contiguous().realize(),Tensor.ones(32,32,device=dev).contiguous().realize()
  ast = (a@b).schedule_linear().src[-1].without_after.src[0]
  opts = get_kernel_actions(W.base_scheduler(W.preopt_sink(ast,ren),ren),include_0=False)
  out = (a@b).realize()
  Device[dev].synchronize()
  if not opts or out.tolist()!=[[32.]*32]*32: raise RuntimeError('tinygrad smoke failed')


def _find_rocm_sdk_root(lab):
  for p in (lab/'.venv/lib').glob('python*/site-packages/_rocm_sdk_core'):
    if (p/'lib/libamdhip64.so').exists() or list((p/'lib').glob('libamdhip64.so*')):
      return str(p)
  return None


def smoke(a,lab,tg,env,run):
  py = lab/'.venv/bin/python' if (a.arch=='amd_mi350x' or not a.smoke_only) else sys.executable
  versions = run([py,Path(__file__).resolve(),'_torch',a.arch],env,lab,timeout=180)
  info = json.loads(versions.stdout.strip().splitlines()[-1])
  rocm_candidates = [None]
  if a.arch=='amd_mi350x':
    sdk_root = _find_rocm_sdk_root(lab)
    if sdk_root: rocm_candidates.insert(0, sdk_root)
  errs = []
  for rocm_path in rocm_candidates:
    if rocm_path: env['ROCM_PATH'] = rocm_path
    else: env.pop('ROCM_PATH', None)
    for dev in (['HIP','AMD'] if a.arch=='amd_mi350x' else ['CUDA']):
      env['DEV'] = dev
      p = run([tg/'.venv/bin/python','-m','scripts.runpod_amd_p2_worker','_tiny'],env,lab,check=False,timeout=90)
      if not p.returncode:
        return dict(info,dev=dev,hip_failed=dev=='AMD',rocm_path=rocm_path or '/opt/rocm')
      errs.append(f"dev={dev} rocm={rocm_path or '/opt/rocm'} rc={p.returncode}: {(p.stdout or '')[-250:]}")
  raise RuntimeError('tinygrad smoke failed: ' + ' | '.join(errs))


if __name__=='__main__':
  if sys.argv[1:2]==['_torch']: torch_smoke(sys.argv[2])
  elif sys.argv[1:]==['_tiny']: tiny_smoke()
  else:
    from vast_h100_p2_worker import main
    raise SystemExit(main(runpod=True))
