"""Static loop/operand IR (before lowering). No learned or categorical workload IDs."""

from math import ceil, log2

import numpy as np

from .kernels import ATTN, BMM, GEMM, INT8, LN, RMS, SOFT, SWI

GPU_REGISTRY = {
    "5060 TI": (36, 32, 16, 448, 94, 100, 32, 0),
    "H100": (132, 50, 80, 3350, 989, 228, 32, 0),
    "H200": (132, 50, 141, 4800, 989, 228, 32, 0),
    "B200": (148, 126, 180, 8000, 2250, 228, 32, 0),
    "A100": (108, 40, 80, 2039, 312, 164, 32, 0),
    "RTX 4090": (128, 72, 24, 1008, 165, 100, 32, 0),
    "L4": (58, 48, 24, 300, 121, 100, 32, 0),
    "MI350X": (256, 32, 288, 8000, 2307, 160, 64, 1),
    "MI300X": (304, 16, 192, 5300, 1307, 64, 64, 1),
}


def detect_gpu_spec(name=None):
    prop = None
    if name is None:
        import torch

        prop = torch.cuda.get_device_properties(torch.cuda.current_device())
        name = prop.name + " " + getattr(prop, "gcnArchName", "")
    name = name.upper().replace("GFX950", "MI350X").replace("GFX942", "MI300X")
    gpu = next((v for k, v in GPU_REGISTRY.items() if k in name), None)
    if gpu is None:
        raise ValueError(f"add bandwidth/compute defaults for {name}")
    out = np.array(gpu, dtype=np.float32)
    if prop is not None:
        out[0] = prop.multi_processor_count
        out[2] = round(prop.total_memory / 2**30)
        out[6] = prop.warp_size
        if getattr(prop, "L2_cache_size", 0):
            out[1] = prop.L2_cache_size / 2**20
    return out


TOKEN_DIM = 20
ACTION_KEYS = (
    "BLOCK_M",
    "BLOCK_N",
    "BLOCK_K",
    "BLOCK_SIZE",
    "num_warps",
    "num_stages",
    "GROUP_SIZE_M",
    "smem_bytes_est",
    "smem_frac_of_gpu",
    "tile_arith_intensity",
    "blocks_per_sm_est",
    "warp_util_est",
    "k_loop_iters",
    "divisibility_alignment",
)
FACTORS = {
    "block_m_idx": (1, 2, 4, 32, 64, 128),
    "block_n_idx": (1, 4, 8, 16, 32, 64, 128),
    "block_k_idx": (1, 16, 32, 64, 128, 256),
    "warps_idx": (2, 4, 8),
    "stages_idx": (1, 2, 3, 4, 5),
}


def layout(s):
    p = s["shape_params"]
    return (
        p.get("B", 1) * p.get("H", 1),
        p.get("M", p.get("S")),
        p.get("N", p.get("D")),
        p.get("K", p.get("S", 1)),
        4 if s["dtype"] == "fp32" else 2,
    )


def extract_kernel_tokens(spec):
    f = spec["family"]
    b, m, n, k, d = layout(spec)
    size = b * m * n
    dot = f in (GEMM, BMM, INT8, ATTN)
    reduction = f != SWI
    deq = f == INT8
    # Operands are (elements, bytes/element); output is last.
    reads = [(size, d)]
    flops = size * {RMS: 8, LN: 9, SOFT: 6, SWI: 5}.get(f, 2 * k)
    if f == ATTN:
        reads *= 3
        flops = size * 4 * k
    elif dot:
        reads = [(b * m * k, d), (b * k * n, 1 if deq else d)]
        if deq:
            reads.append((n, 4))
    elif f in (LN, SWI):
        reads *= 2
    operands = reads + [(size, d)]
    traffic = sum(a * w for a, w in operands)
    t = np.zeros((12, TOKEN_DIM), np.float32)
    t[0, :9] = [
        1,
        0,
        0,
        log2(flops),
        log2(traffic),
        log2(flops / traffic),
        log2(b * m),
        d,
        spec["shape_params"].get("C", 0),
    ]
    t[0, 9] = spec["dtype"] == "bf16"
    axes = [
        (b, 0, False, False),
        (m, 1, False, False),
        (n, 2, reduction and not dot, True),
    ]
    if dot:
        axes.append((k, 3, True, True))
    for i, (length, kind, red, coal) in enumerate(axes, 1):
        t[i, 1] = 1
        t[i, 3 + kind] = 1
        t[i, 7:14] = [
            log2(length),
            red,
            coal,
            *[length % a == 0 for a in (16, 32, 64, 128)],
        ]
    for i, (count, width) in enumerate(operands):
        write = i == len(reads)
        t[7 + i, 2:12] = [
            1,
            not write,
            write,
            width,
            log2(count),
            2 if f == ATTN else dot,
            2 if f in (LN, SOFT, ATTN) else reduction,
            2 if f in (RMS, ATTN) else f in (LN, SOFT, SWI),
            deq,
            {RMS: 5, LN: 6, SOFT: 3, SWI: 4, INT8: 1, ATTN: 6}.get(f, 0),
        ]
    return t


def encode_config_action(cfg, spec, gpu_spec):
    _, m, n, k, d = layout(spec)
    bm, bn, bk, bs, w, st, g = [cfg.get(key, 1) for key in ACTION_KEYS[:7]]
    if bs > 1:
        bn = bs
    if spec["family"] == ATTN:
        bk = n
        n = k
    threads = w * gpu_spec[6]
    traffic = (bm + bn) * bk * d
    if spec["family"] == INT8:
        traffic = bk * (d + bn) + 4 * bn
        smem = bn * w * 4
    elif spec["family"] == ATTN:
        traffic = (bm + 2 * bn) * bk * d
        smem = (bm + 2 * bn * st) * bk * d
    else:
        smem = traffic * st if bk > 1 else bm * w * 4
    frac = smem / (gpu_spec[5] * 1024)
    util = min(1, bn * (bk if spec["family"] == INT8 else bm) / threads)
    vals = [
        log2(bm),
        log2(cfg.get("BLOCK_N", 1)),
        log2(bk),
        log2(bs),
        log2(w),
        st,
        log2(g),
        smem,
        frac,
        2 * bm * bn * bk / traffic,
        min(2048 // threads, int(1 / frac)),
        util,
        ceil(k / (bn if spec["family"] == ATTN else bk)),
        sum([m % bm == 0, n % bn == 0, k % bk == 0]) / 3,
    ]
    idx = {
        key: choices.index(cfg.get(name, 1))
        for (key, choices), name in zip(
            FACTORS.items(),
            ("BLOCK_M", "BLOCK_N", "BLOCK_K", "num_warps", "num_stages"),
            strict=True,
        )
    }
    return np.asarray(vals, np.float32), idx
