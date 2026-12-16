#!/usr/bin/env python3
"""Stage 4 pilot. Run from the flake with the lab Python. No arguments runs CUDA.

Cold = compile wrapper creation through first synchronized output. Each mode gets
its own interpreter, Inductor/Triton/driver caches and identical seeded inputs.
Steady = synchronized wall time (includes dispatch); direct GEMM uses CUDA events.
The fixed Bernoulli mask isolates dropout arithmetic from backend RNG differences.
Roofline uses ideal input+output traffic and useful GEMM/conv FLOPs only (causal
triangle for attention, no padding for MoE); bandwidth is NOT a hardware counter.
"""
import argparse
import itertools
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
import time

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

if __package__:
    from . import pytorch_roofline_bench as roof
else:
    import pytorch_roofline_bench as roof

LAB = Path(__file__).resolve().parents[1]
SEED = 1234
DTYPES = {'bf16': torch.bfloat16, 'fp32': torch.float32}
TOL = {'bf16': (0.05, 0.03), 'fp32': (1e-3, 1e-3)}  # atol, rtol
MODES = {'eager': None, 'compile_default': 'default', 'compile_max_autotune': 'max-autotune'}
# Positional axes are recorded in the report along with both sizes.
SPECS = {
    'fused_rmsnorm_silu': ('B T D', (8, 2048, 4096), (2, 7, 32)),
    'fused_swiglu_mlp': ('B T D H', (4, 1024, 2048, 5632), (2, 7, 32, 64)),
    'gqa_causal_attn': ('B Hq Hkv T Dh', (4, 32, 8, 1024, 128), (2, 4, 2, 13, 16)),
    'fused_layernorm_residual_dropout': ('B T D', (8, 2048, 4096), (2, 7, 32)),
    'moe_router_topk_gemm': ('T D E K', (2048, 1024, 8, 2), (19, 16, 4, 2)),
    'irregular_strided_softmax': ('B H T', (16, 12, 1537), (2, 3, 17)),
    'int8_weight_only_dequant_gemv': ('M K N', (1, 4096, 4096), (1, 32, 48)),
    'depthwise_sep_conv_fused': ('B C H W k', (16, 256, 56, 56, 5), (2, 8, 9, 9, 5)),
}


class RMS(torch.nn.Module):
    def forward(self, x, w):
        z = x.float()
        return F.silu((z * torch.rsqrt(z.square().mean(-1, keepdim=True) + 1e-5)).to(x.dtype) * w)


class SwiGLU(torch.nn.Module):
    def forward(self, x, gate, up, down):
        return (F.silu(x @ gate) * (x @ up)) @ down


class Attention(torch.nn.Module):
    def forward(self, q, k, v):
        return F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)


class LayerNorm(torch.nn.Module):
    def forward(self, x, residual, mask, weight, bias):
        return F.layer_norm(residual + x * mask / 0.9, (x.shape[-1],), weight, bias)


class MoE(torch.nn.Module):
    def __init__(self, k):
        super().__init__()
        self.k = k

    def forward(self, x, router, experts):
        # Pack by expert into fixed-size tiles without CPU counts or token drops.
        # Each expert needs at most one extra partially filled tile.
        values, ids = (x.float() @ router).topk(self.k, dim=-1)
        t, d = x.shape
        e, tile = experts.size(0), 64
        routes = (ids.flatten()[:, None] == torch.arange(e, device=x.device)).long()
        ends = ((routes.sum(0) + tile - 1) // tile).cumsum(0)
        starts = F.pad(ends[:-1], (1, 0)) * tile
        slots = ((routes.cumsum(0) - 1 + starts) * routes).sum(1)
        blocks = (t * self.k + tile - 1) // tile + e
        owner = (torch.arange(blocks, device=x.device)[:, None] >= ends).sum(1).clamp_max(e - 1)
        packed = x.new_zeros(blocks * tile, d).index_copy(0, slots, x.repeat_interleave(self.k, 0))
        y = torch.bmm(packed.view(blocks, tile, d), experts[owner])
        selected = y.flatten(0, 1)[slots].view(t, self.k, d)
        return (selected.float() * values.softmax(-1).unsqueeze(-1)).sum(1).to(x.dtype)


class Softmax(torch.nn.Module):
    def forward(self, x, mask):
        return x.masked_fill(~mask, -torch.inf).softmax(-1)


class GEMV(torch.nn.Module):
    def forward(self, x, weights, scales):
        return F.linear(x, weights.to(x.dtype) * scales)


class Conv(torch.nn.Module):
    def forward(self, x, depth, point):
        z = F.conv2d(x, depth, padding=depth.size(-1) // 2, groups=x.size(1))
        return F.gelu(F.conv2d(z, point))


def workload(name, dt, device='cpu', tiny=False):
    """Return module, immutable inputs, expected shape and useful FLOPs."""
    shape = SPECS[name][2 if tiny else 1]
    gen = None if device == 'meta' else torch.Generator(device=device).manual_seed(SEED)
    opts = dict(generator=gen, device=device)

    def rand(*dims, dtype=DTYPES[dt]):
        return torch.randn(*dims, dtype=dtype, **opts)

    def matrix(k, n):
        return rand(k, n) / math.sqrt(k)

    match name:
        case 'fused_rmsnorm_silu':
            b, t, d = shape
            return RMS(), (rand(*shape), rand(d)), shape, 0
        case 'fused_swiglu_mlp':
            b, t, d, h = shape
            args = rand(b, t, d), matrix(d, h), matrix(d, h), matrix(h, d)
            return SwiGLU(), args, (b, t, d), 6*b*t*d*h
        case 'gqa_causal_attn':
            b, q, kv, t, d = shape
            args = rand(b, q, t, d), rand(b, kv, t, d), rand(b, kv, t, d)
            return Attention(), args, (b, q, t, d), 2*b*q*t*(t+1)*d
        case 'fused_layernorm_residual_dropout':
            b, t, d = shape
            mask = torch.rand(*shape, **opts) >= 0.1
            return LayerNorm(), (rand(*shape), rand(*shape), mask, rand(d), rand(d)), shape, 0
        case 'moe_router_topk_gemm':
            t, d, e, k = shape
            args = rand(t, d), rand(d, e, dtype=torch.float32)/math.sqrt(d), rand(e, d, d)/math.sqrt(d)
            return MoE(k), args, (t, d), 2*t*d*(e+k*d)
        case 'irregular_strided_softmax':
            b, h, t = shape
            args = rand(b, h, t, t).transpose(-1, -2), torch.ones(t, t, device=device, dtype=torch.bool).tril()
            return Softmax(), args, (b, h, t, t), 0
        case 'int8_weight_only_dequant_gemv':
            m, k, n = shape
            w = torch.randint(-127, 128, (n, k), dtype=torch.int8, **opts)
            return GEMV(), (rand(m, k), w, rand(n, 1).abs()/(74*math.sqrt(k))), (m, n), 2*m*k*n
        case 'depthwise_sep_conv_fused':
            b, c, h, w, k = shape
            args = rand(b, c, h, w), rand(c, 1, k, k)/k, rand(c, c, 1, 1)/math.sqrt(c)
            return Conv(), args, (b, c, h, w), 2*b*c*h*w*(k*k+c)


def parity(out, ref, dt):
    if out.shape != ref.shape or out.dtype != ref.dtype or out.dtype != DTYPES[dt]:
        raise ValueError('output shape or dtype changed')
    atol, rtol = TOL[dt]
    # Bound temporary storage for the 454M-element irregular softmax.
    err, ok = 0., True
    for a, b in zip(out.chunk(32), ref.chunk(32)):
        a, b = a.float(), b.float()
        delta = (a-b).abs().amax().item()
        if not math.isfinite(delta):
            raise ValueError('nonfinite output')
        err = max(err, delta)
        ok &= torch.allclose(a, b, atol=atol, rtol=rtol)
    return dict(atol=atol, rtol=rtol, max_abs_diff=err, allclose=ok)


def breakeven(cold_def_s, cold_max_s, def_ms, max_ms):
    """Fractional crossover; no future savings if max isn't faster."""
    if max_ms >= def_ms:
        return None
    return (cold_max_s - cold_def_s) * 1000 / (def_ms - max_ms)


def summarize(rows):
    groups = {}
    for r in rows:
        if r['status'] == 'ok':
            groups.setdefault((r['kernel'], r['dtype']), {})[r['mode']] = r
    pairs = []
    for (name, dt), modes in groups.items():
        if not MODES.keys() <= modes.keys():
            continue
        e, d, m = (modes[key] for key in MODES)
        x, y = d['steady_ms']['median'], m['steady_ms']['median']
        n = breakeven(d['cold_s'], m['cold_s'], x, y)
        pairs.append(dict(kernel=name, dtype=dt, speedup=x/y, vs_eager=e['steady_ms']['median']/y,
                          N_breakeven=n, first_step=None if n is None else max(0, math.ceil(n)),
                          extra_cold_s=m['cold_s']-d['cold_s']))
    return dict(comparisons=pairs, geomean_speedup=statistics.geometric_mean(p['speedup'] for p in pairs) if pairs else None,
                total_autotune_wall_s=sum(g['compile_max_autotune']['cold_s'] for g in groups.values() if 'compile_max_autotune' in g),
                paired_extra_cold_s=sum(p['extra_cold_s'] for p in pairs))


def install_counters():
    """Worker-local counts, not a guess based on generated .so or cache files."""
    counts = dict(selector_timed_choices=None, selector_triton_templates=None, triton_launcher_bench_calls=None)
    try:
        from torch._inductor.select_algorithm import add_feedback_saver
        from torch._inductor.ir import TritonTemplateCallerBase
        def feedback(timings, *args, **kwargs):
            for choice, elapsed in timings.items():
                if math.isfinite(elapsed):
                    counts["selector_timed_choices"] += 1
                    counts["selector_triton_templates"] += int(isinstance(choice, TritonTemplateCallerBase))
        add_feedback_saver(feedback)
        counts['selector_timed_choices'] = 0
        counts['selector_triton_templates'] = 0
    except (ImportError, AttributeError):
        pass
    try:
        from torch._inductor.runtime.triton_heuristics import CachingAutotuner
        original = CachingAutotuner.bench
        def bench(*args, **kwargs):
            counts['triton_launcher_bench_calls'] += 1
            return original(*args, **kwargs)
        CachingAutotuner.bench = bench
        counts['triton_launcher_bench_calls'] = 0
    except (ImportError, AttributeError):
        pass
    return counts


class Timer:
    def __init__(self, guard, repeats):
        self.flush = torch.zeros(roof.L2_FLUSH_BYTES // 4, device='cuda', dtype=torch.float32)
        self.clock = roof.TorchClockWindow(guard)
        self.clock.load(2.)
        self.repeats = repeats

    def reset(self):
        torch.cuda.synchronize()
        self.flush.add_(1.)
        torch.cuda.synchronize()

    def close(self):
        self.clock.end()
        gfx, mem, temp, _ = self.clock.drift()
        if max(gfx, mem) > 3 or temp > 80 or any(min(s[:2]) <= 0 for s in self.clock.samples[-2:]):
            raise RuntimeError(f'clock/temperature rejection: {gfx=}, {mem=}, {temp=}')

    def cold(self, fn):
        self.clock.begin()
        self.reset()
        start = time.perf_counter()
        out = fn()
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        self.close()
        return out, elapsed

    def steady(self, fn, events=False):
        for _ in range(3):
            fn()
        torch.cuda.synchronize()
        self.clock.begin()
        samples = []
        if events:
            a, b = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            a.record(); b.record()
        for _ in range(self.repeats):
            self.reset()
            if events:
                a.record()
                out = fn()
                b.record()
                torch.cuda.synchronize()
                samples.append(a.elapsed_time(b)*1000)  # us
            else:
                start = time.perf_counter()
                out = fn()
                torch.cuda.synchronize()
                samples.append((time.perf_counter()-start)*1000)  # ms
            del out
        self.close()
        return {**roof._stats(samples), 'samples': samples}


GEMM = (1024, 2048, 1024)  # M, N, K; all tiles exactly divide these sizes
CONFIGS = [dict(BLOCK_M=m, BLOCK_N=n, BLOCK_K=k, num_warps=w, num_stages=s)
           for m, n, k, w, s in itertools.product((32, 64), (64, 128), (16, 32), (4, 8), (2, 3))]


@triton.jit
def tiled_gemm(A, B, C, N: tl.constexpr, K: tl.constexpr,
               BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    ks = tl.arange(0, BLOCK_K)
    acc = tl.full((BLOCK_M, BLOCK_N), 0., tl.float32)
    for i in range(K // BLOCK_K):
        k = i * BLOCK_K + ks
        a = tl.load(A + rows[:, None] * K + k[None, :])
        b = tl.load(B + k[:, None] * N + cols[None, :])
        acc = tl.dot(a, b, acc, input_precision='ieee')
    tl.store(C + rows[:, None] * N + cols[None, :], acc)


def trace_plan(dt):
    m, n, k = GEMM
    for config in CONFIGS:
        if m % config['BLOCK_M'] or n % config['BLOCK_N'] or k % config['BLOCK_K']:
            raise ValueError('unmasked GEMM needs divisible tiles')
        yield dict(kernel='tiled_gemm', dtype=dt, M=m, N=n, K=k, config=config,
                   compile_ms=None, exec_us=None, parity=None, status='dry_run')


def profile_direct(timer, dt):
    m, n, k = GEMM
    gen = torch.Generator(device='cuda').manual_seed(SEED)
    opts = dict(generator=gen, device='cuda', dtype=DTYPES[dt])
    a, b = torch.randn(m, k, **opts), torch.randn(k, n, **opts)/math.sqrt(k)
    ref = a @ b
    out = torch.empty_like(ref)
    args = (a, b, out, n, k)
    rows = list(trace_plan(dt))
    for row in rows:
        try:
            profile_config(timer, row, args, ref)
        except triton.runtime.OutOfResources as exc:
            row.update(status='unsupported', error=str(exc))
    return rows


def profile_config(timer, row, args, ref):
    m, n, _ = GEMM
    dt, out = row['dtype'], args[2]
    cfg = row['config']
    grid = (m//cfg['BLOCK_M'], n//cfg['BLOCK_N'])
    out.fill_(torch.nan)
    # warmup() compiles this specialization without launching; launcher
    # initialization and the parity launch are outside both timing regions.
    _, seconds = timer.cold(lambda: tiled_gemm.warmup(*args, grid=grid, **cfg))
    row['compile_ms'] = seconds * 1000
    launch = tiled_gemm[grid]
    launch(*args, **cfg)
    torch.cuda.synchronize()
    row['parity'] = parity(out, ref, dt)
    if not row['parity']['allclose']:
        row['status'] = 'mismatch'
        return
    row['exec_us'] = timer.steady(lambda: launch(*args, **cfg), events=True)
    row['status'] = 'ok'


def base_row(name, dt, mode):
    _, args, shape, flops = workload(name, dt, 'meta')
    nbytes = sum(x.nbytes for x in args) + math.prod(shape)*roof.ESZ[dt]
    return dict(kernel=name, dtype=dt, mode=mode, status='dry_run', output_shape=list(shape),
                min_bytes=nbytes, useful_flops=flops, cold_s=None, steady_ms=None,
                parity=None, config_counts=None, roofline=None)


def _safe_roofline(flops, nbytes, step_ms, dt, peaks):
    if flops and flops > 0:
        return roof.roofline(flops, nbytes, step_ms, dt, peaks)
    bw = peaks['mem_bw_gbs']
    achieved_gbs = (nbytes / (step_ms / 1e3) / 1e9) if (step_ms and step_ms > 0) else None
    pct_bw = (100.0 * achieved_gbs / bw) if achieved_gbs is not None else None
    r = {'oi_flop_per_byte': 0.0, 'step_ms': step_ms, 'achieved_tflops': 0.0 if step_ms else None,
         'achieved_gbs': achieved_gbs, 'pct_peak_bw': pct_bw}
    for k in ('boost', 'locked'):
        r.update({f'attainable_tflops_{k}': 0.0, f'bound_{k}': 'memory',
                  f'pct_peak_tflops_{k}': 0.0 if step_ms else None, f'roofline_pct_{k}': pct_bw})
    return r


def measure(timer, name, dt, mode, sm):
    row = base_row(name, dt, mode)
    mod, args, shape, _ = workload(name, dt, 'cuda')
    torch._dynamo.reset()
    if mode != 'eager':
        row['config_counts'] = install_counters()

    def first():
        fn = mod if mode == 'eager' else torch.compile(mod, mode=MODES[mode], dynamic=False, fullgraph=True)
        def call():
            if mode == 'compile_max_autotune':
                torch.compiler.cudagraph_mark_step_begin()
            return fn(*args)
        return call, call()

    (step, cold_out), row['cold_s'] = timer.cold(first)
    if cold_out.shape != shape or cold_out.dtype != DTYPES[dt]:
        raise ValueError('incorrect cold shape or dtype')
    del cold_out
    row['steady_ms'] = timer.steady(step)
    out = step()
    torch.cuda.synchronize()
    ref = mod(*args)
    torch.cuda.synchronize()
    row['parity'] = parity(out, ref, dt)
    row['status'] = 'ok' if row['parity']['allclose'] else 'mismatch'
    if row['status'] == 'ok':
        row['roofline'] = _safe_roofline(row['useful_flops'], row['min_bytes'], row['steady_ms']['median'], dt, roof.peak_table(sm))
    return [row]


@torch.no_grad()
def worker(job):
    sys.path.insert(0, str(LAB))
    from scripts.gpu_guard import GpuGuard
    name, dt, mode, repeats = job
    guard = GpuGuard(timeout_s=120)
    with guard:
        if cc := os.environ.get('ROOFLINE_TRITON_CC'):
            # Only Triton's Python launcher needs the libc/Python headers.
            from triton.runtime import build
            find = build._find_compiler
            build._find_compiler = lambda language: cc if language == 'c' else find(language)
        torch.set_float32_matmul_precision('highest')
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
        props = torch.cuda.get_device_properties(0)
        timer = Timer(guard, repeats)
        try:
            rows = profile_direct(timer, dt) if mode == 'direct' else measure(timer, name, dt, mode, props.multi_processor_count)
        except Exception as exc:
            # Never substitute eager timings for a failed compiler/backend. The
            # guard still gets final say; a failed postflight aborts the suite.
            rows = list(trace_plan(dt)) if mode == 'direct' else [base_row(name, dt, mode)]
            for row in rows:
                row.update(status='error', error=f'{type(exc).__name__}: {exc}'[:3000])
    return dict(rows=rows, guard=guard.report, device=props.name)


def isolated(job, cc):
    with tempfile.TemporaryDirectory(prefix='triton_pilot_') as tmp:
        path = Path(tmp) / 'result.json'
        env = roof.worker_env(Path(tmp), 'pilot', cc)
        env.update(TORCHINDUCTOR_AUTOTUNE_REMOTE_CACHE='0', TORCHINDUCTOR_FX_GRAPH_REMOTE_CACHE='0',
                   TORCHINDUCTOR_BUNDLED_AUTOTUNE_REMOTE_CACHE='0')
        subprocess.run([sys.executable, str(Path(__file__).resolve()), '--worker', json.dumps(job), '--out', str(path)],
                       check=True, env=env)
        return json.loads(path.read_text())


@torch.no_grad()
def cpu_check(name, dt):
    mod, args, shape, _ = workload(name, dt, tiny=True)
    out = mod(*args)
    other, xs, _, _ = workload(name, dt, tiny=True)
    check = parity(out, other(*xs), dt)
    if out.shape != shape or check['max_abs_diff'] != 0:
        raise ValueError(f'{name} tiny forward is not reproducible or wrong shape')
    return dict(shape=list(shape), **check)


def validate(report, traces, names, direct):
    expected = set(itertools.product(names, DTYPES, MODES))
    for r in report['rows']:
        expected.remove((r['kernel'], r['dtype'], r['mode']))
        if r['min_bytes'] <= 0 or r['useful_flops'] < 0 or not r['output_shape']:
            raise ValueError('bad analytic profile')
        if report['dry_run']:
            if r['status'] != 'dry_run' or any(r[k] is not None for k in ('cold_s', 'steady_ms', 'roofline', 'parity')):
                raise ValueError('dry-run measurements must be null')
        elif r['status'] == 'ok' and not (r['cold_s'] > 0 and r['steady_ms']['median'] > 0 and r['parity']['allclose']):
            raise ValueError('invalid accepted measurement')
    if expected or len(traces) != (len(CONFIGS)*len(DTYPES) if direct else 0):
        raise ValueError('incomplete report')
    for row in traces:
        if row['config'] not in CONFIGS or (row['status'] == 'ok' and not (row['compile_ms'] > 0 and row['exec_us']['median'] > 0)):
            raise ValueError('bad direct trace')
    json.dumps([report, traces], allow_nan=False)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dry-run', action='store_true')
    p.add_argument('--kernels', default=','.join(SPECS))
    p.add_argument('--out', type=Path, help='report path; direct trace goes beside it')
    p.add_argument('--skip-direct', action='store_true', help='omit the standalone GEMM sweep')
    p.add_argument('--repeats', type=int, default=15)
    p.add_argument('--worker', help=argparse.SUPPRESS)
    a = p.parse_args(argv)
    if a.worker and a.dry_run:
        p.error('worker mode cannot be combined with --dry-run')
    if a.worker:
        roof.atomic_write_json(a.out, worker(json.loads(a.worker)))
        return 0
    names = [s.strip() for s in a.kernels.split(',')]
    if len(set(names)) != len(names) or not set(names) <= SPECS.keys():
        p.error('expected unique names from: ' + ', '.join(SPECS))
    if a.repeats < 2:
        p.error('--repeats must be >= 2')
    if a.dry_run:
        torch.set_num_threads(1)
    elif os.environ.get('CUDA_VISIBLE_DEVICES') == '':
        p.error('CUDA hidden; use --dry-run')
    elif not a.out:
        a.out = LAB / 'runs/v3/triton_autotune_pilot.json'
    trace_path = a.out.with_name('triton_config_traces.json') if a.out and not a.skip_direct else None
    if trace_path and a.dry_run and trace_path.exists() and not json.loads(trace_path.read_text()).get('dry_run'):
        p.error('refusing to overwrite measured traces in dry run')
    if trace_path and trace_path == a.out:
        p.error('--out conflicts with the direct trace file')
    cc = None if a.dry_run else roof.find_triton_cc()['cc']
    meta = dict(schema_version=1, dry_run=a.dry_run, torch=torch.__version__, triton=triton.__version__,
                cuda=torch.version.cuda, seed=SEED, repeats=a.repeats, warmup=3, tf32=False,
                l2_flush_bytes=roof.L2_FLUSH_BYTES, triton_cc=cc)
    report = dict(**meta, hardware_model=roof.HW, specs={n: SPECS[n] for n in names}, rows=[], cpu_checks={}, guards={},
                  count_scope='In-process finite selector choices and Triton launcher bench calls; separate, potentially overlapping; null if hook unavailable.',
                  trace_file=str(trace_path) if trace_path else None)
    traces = []
    for name, dt in itertools.product(names, DTYPES):
        if a.dry_run:
            report['cpu_checks'][f'{name}:{dt}'] = cpu_check(name, dt)
        for mode in MODES:
            if a.dry_run:
                report['rows'].append(base_row(name, dt, mode))
            else:
                result = isolated([name, dt, mode, a.repeats], cc)
                report['rows'].extend(result.pop('rows'))
                report['guards'][f'{name}:{dt}:{mode}'] = result
    if not a.skip_direct:
        for dt in DTYPES:
            if a.dry_run:
                traces.extend(trace_plan(dt))
            else:
                result = isolated(['tiled_gemm', dt, 'direct', a.repeats], cc)
                traces.extend(result.pop('rows'))
                report['guards'][f'direct:{dt}'] = result
    report['summary'] = summarize(report['rows'])
    if a.dry_run:
        report['summary'].update(total_autotune_wall_s=None, paired_extra_cold_s=None)
    report['tinygrad_imported'] = any(m.split('.')[0] == 'tinygrad' for m in sys.modules)
    report['ok'] = not report['tinygrad_imported'] and all(r['status'] == ('dry_run' if a.dry_run else 'ok') for r in report['rows'] + traces)
    validate(report, traces, names, not a.skip_direct)
    if trace_path:
        roof.atomic_write_json(trace_path, dict(**meta, traces=traces))
    if a.out:
        roof.atomic_write_json(a.out, report)
    print(json.dumps(dict(ok=report['ok'], dry_run=a.dry_run, rows=len(report['rows']), traces=len(traces), summary=report['summary'])))
    return 0 if report['ok'] else 1


if __name__ == '__main__':
    sys.exit(main())
