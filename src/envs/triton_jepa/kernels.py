"""Frozen workloads, schedule grammar, PyTorch oracles and contiguous Triton launches."""

import hashlib
import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

GEMM, BMM, RMS, LN, SOFT, INT8, SWI, ATTN = FAMILIES = (
    "gemm",
    "batched_gemm",
    "fused_rmsnorm_silu",
    "fused_layernorm_residual",
    "fused_softmax_scale",
    "int8_weight_only_dequant_gemv",
    "fused_swiglu_ffn",
    "fused_flash_sdpa",
)
DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}
# Absolute, relative. Matrix inputs are scaled to keep outputs O(1).
TOL = {"bf16": (0.016, 0.016), "fp16": (0.002, 0.002), "fp32": (0.0001, 0.0001)}
ROWS = [(1024, 768), (2048, 1024), (512, 4096), (8192, 512), (1536, 3072), (997, 1537)]
SHAPES = {
    GEMM: (
        "MNK",
        [
            (512, 512, 512),
            (1024, 1024, 1024),
            (4096, 128, 512),
            (128, 4096, 512),
            (768, 3072, 768),
            (997, 769, 513),
        ],
    ),
    BMM: (
        "BMNK",
        [
            (32, 128, 128, 64),
            (16, 256, 256, 128),
            (8, 128, 2048, 512),
            (64, 32, 512, 256),
            (4, 512, 1024, 512),
            (12, 192, 384, 96),
        ],
    ),
    **{f: ("MN", ROWS) for f in (RMS, LN, SOFT, SWI)},
    INT8: (
        "MNK",
        [
            (1, 4096, 4096),
            (4, 4096, 4096),
            (8, 11008, 4096),
            (16, 4096, 11008),
            (1, 8192, 4096),
            (4, 32000, 2048),
        ],
    ),
    ATTN: (
        "BHSDC",
        [
            (2, 8, 256, 64, 0),
            (2, 8, 256, 64, 1),
            (1, 16, 512, 128, 0),
            (1, 16, 512, 128, 1),
            (1, 8, 1024, 64, 1),
            (2, 4, 384, 64, 0),
        ],
    ),
}


def digest(x):
    return hashlib.sha256(
        json.dumps(x, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def tolerances(spec):
    atol, rtol = TOL[spec["dtype"]]
    # Row probabilities can be much smaller than the ordinary absolute floor.
    if spec["family"] == SOFT:
        atol /= spec["shape_params"]["N"]
    return atol, rtol


def make_catalog():
    out = []
    for i in range(6):
        for dtype_pass in range(2):
            for f, (keys, shapes) in SHAPES.items():
                dtype = (
                    ("fp16" if f in (BMM, SWI, ATTN) else "fp32")
                    if dtype_pass
                    else "bf16"
                )
                s = {
                    "family": f,
                    "shape_params": dict(zip(keys, shapes[i], strict=True)),
                    "dtype": dtype,
                }
                out.append(
                    dict(
                        s,
                        kernel_hash=digest(s),
                        split="test_ood"
                        if f in FAMILIES[5:]
                        else "val"
                        if i == 5
                        else "train",
                    )
                )
    return out


def make_splits(catalog, path="triton_splits.json"):
    groups = {k: [] for k in ("train", "val", "test_ood")}
    seen = set()
    shapes = {}
    for s in catalog:
        h = s["kernel_hash"]
        split = s["split"]
        f = s["family"]
        key = digest([f, s["shape_params"]])
        if (
            h in seen
            or h != digest({k: s[k] for k in ("family", "shape_params", "dtype")})
            or shapes.setdefault(key, split) != split
            or (split == "test_ood") != (f in FAMILIES[5:])
        ):
            raise ValueError("split overlap or invalid identity")
        seen.add(h)
        groups[split].append(h)
    data = dict(groups, splits_sha256=digest(groups))
    if path is not None:
        p = Path(path)
        if p.exists():
            if json.loads(p.read_text()) != data:
                raise ValueError("frozen split mismatch")
        else:
            p.write_text(json.dumps(data, indent=2))
    return data


def configs(s):
    f = s["family"]
    p = s["shape_params"]
    out = []
    # 15 warp/stage pairs per tile size, with a third tile for the last six.
    for i in range(36):
        w = (4, 2, 8)[i % 3]
        st = (2, 1, 3, 4, 5)[i % 5]
        j = i // 15
        c = {"num_warps": w, "num_stages": st}
        if f in (GEMM, BMM):
            c.update(
                BLOCK_M=(64, 32, 128)[j],
                BLOCK_N=(64, 128, 32)[(i // 3) % 3],
                BLOCK_K=(32, 64, 16)[(i // 4) % 3],
                GROUP_SIZE_M=(4, 1, 8)[(i // 2) % 3],
            )
        elif f == INT8:
            c.update(BLOCK_N=(8, 4, 16)[j], BLOCK_K=(128, 64, 256)[(i // 3) % 3])
        elif f == ATTN:
            c.update(BLOCK_M=(64, 32, 128)[j], BLOCK_N=(32, 64, 128)[(i // 3) % 3])
        else:
            c.update(
                BLOCK_M=(1, 2, 4)[j],
                BLOCK_SIZE=triton.next_power_of_2(p["N"]) * (1 + (i // 6) % 2),
            )
        out.append(c)
    return out


def default_config(s):
    return configs(s)[0]


def inputs(s, device="cuda"):
    f = s["family"]
    p = s["shape_params"]
    dt = DTYPES[s["dtype"]]
    gen = torch.Generator(device=device).manual_seed(int(s["kernel_hash"][:8], 16))

    def rand(*shape):
        return torch.randn(shape, generator=gen, dtype=dt, device=device)

    if f == ATTN:
        return tuple(rand(*(p[i] for i in "BHSD")) for _ in range(3))
    m, n, k = p["M"], p["N"], p.get("K")
    batch = (p["B"],) if "B" in p else ()
    if f in (GEMM, BMM):
        return rand(*batch, m, k) / math.sqrt(k), rand(*batch, k, n)
    if f == INT8:
        return (
            rand(m, k),
            torch.randint(
                -127, 128, (n, k), device=device, generator=gen, dtype=torch.int8
            ),
            (torch.rand((n,), generator=gen, device=device) + 0.5)
            * (0.01 / math.sqrt(k)),
        )
    return tuple(rand(m, n) for _ in range(2 if f in (LN, SWI) else 1))


def reference(s, *args):
    f = s["family"]
    x = args[0]
    if f in (GEMM, BMM):
        return x @ args[1]
    a = x.float()
    if f == INT8:
        y = (a @ args[1].float().T) * args[2]
    elif f == RMS:
        y = F.silu(F.rms_norm(a, (a.size(-1),), eps=1e-5))
    elif f == LN:
        y = F.layer_norm(a + args[1].float(), (a.size(-1),))
    elif f == SOFT:
        y = (a / math.sqrt(a.size(-1))).softmax(-1)
    elif f == SWI:
        y = F.silu(a) * args[1].float()
    elif f == ATTN:
        y = F.scaled_dot_product_attention(
            *args, is_causal=bool(s["shape_params"]["C"])
        )
    else:
        raise ValueError(f)
    return y.to(x.dtype)


@triton.jit
def _mm(
    A,
    B,
    Y,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
):
    pid = tl.program_id(0)
    b = tl.program_id(1)
    tiles = tl.cdiv(N, BLOCK_N) * GROUP_SIZE_M
    start = pid // tiles * GROUP_SIZE_M
    size = tl.minimum(tl.cdiv(M, BLOCK_M) - start, GROUP_SIZE_M)
    m = (start + pid % tiles % size) * BLOCK_M + tl.arange(0, BLOCK_M)
    n = (pid % tiles // size) * BLOCK_N + tl.arange(0, BLOCK_N)
    acc = tl.full((BLOCK_M, BLOCK_N), 0.0, tl.float32)
    for i in range(0, K, BLOCK_K):
        k = i + tl.arange(0, BLOCK_K)
        x = tl.load(
            A + b * M * K + m[:, None] * K + k[None, :],
            (m[:, None] < M) & (k[None, :] < K),
            0.0,
        )
        w = tl.load(
            B + b * K * N + k[:, None] * N + n[None, :],
            (k[:, None] < K) & (n[None, :] < N),
            0.0,
        )
        acc = tl.dot(x, w, acc, input_precision="ieee")
    tl.store(
        Y + b * M * N + m[:, None] * N + n[None, :],
        acc,
        (m[:, None] < M) & (n[None, :] < N),
    )


@triton.jit
def _rows(
    X,
    R,
    Y,
    M: tl.constexpr,
    N: tl.constexpr,
    OP: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    m = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    n = tl.arange(0, BLOCK_SIZE)
    off = m[:, None] * N + n[None, :]
    mask = (m[:, None] < M) & (n[None, :] < N)
    x = tl.load(X + off, mask, 0.0).to(tl.float32)
    if OP == 0:
        a = x * tl.rsqrt(tl.sum(x * x, 1) / N + 1e-5)[:, None]
        y = a * tl.sigmoid(a)
    elif OP == 1:
        a = x + tl.load(R + off, mask, 0.0).to(tl.float32)
        z = tl.where(mask, a - (tl.sum(a, 1) / N)[:, None], 0.0)
        y = z * tl.rsqrt(tl.sum(z * z, 1) / N + 1e-5)[:, None]
    elif OP == 2:
        z = tl.where(n[None, :] < N, x * (N**-0.5), -float("inf"))
        a = tl.exp(z - tl.max(z, 1)[:, None])
        y = a / tl.sum(a, 1)[:, None]
    else:
        y = x * tl.sigmoid(x) * tl.load(R + off, mask, 0.0).to(tl.float32)
    tl.store(Y + off, y, mask)


@triton.jit
def _decode(
    X,
    W,
    S,
    Y,
    N: tl.constexpr,
    K: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    m = tl.program_id(1)
    n = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
    acc = tl.full((BLOCK_N, BLOCK_K), 0.0, tl.float32)
    for i in range(0, K, BLOCK_K):
        k = i + tl.arange(0, BLOCK_K)
        a = tl.load(X + m * K + k, k < K, 0.0).to(tl.float32)
        w = tl.load(
            W + n[:, None] * K + k[None, :], (n[:, None] < N) & (k[None, :] < K), 0
        ).to(tl.float32)
        acc += a[None, :] * w
    tl.store(Y + m * N + n, tl.sum(acc, 1) * tl.load(S + n, n < N, 0.0), n < N)


@triton.jit
def _attention(
    Q,
    K,
    V,
    Y,
    S: tl.constexpr,
    D: tl.constexpr,
    C: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    base = tl.program_id(1) * S * D
    m = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    d = tl.arange(0, D)
    off = base + m[:, None] * D + d[None, :]
    q = tl.load(Q + off, m[:, None] < S, 0.0)
    peak = tl.full((BLOCK_M,), -float("inf"), tl.float32)
    denom = tl.full((BLOCK_M,), 0.0, tl.float32)
    acc = tl.full((BLOCK_M, D), 0.0, tl.float32)
    for i in range(0, S, BLOCK_N):
        n = i + tl.arange(0, BLOCK_N)
        idx = base + n[:, None] * D + d[None, :]
        k = tl.load(K + idx, n[:, None] < S, 0.0)
        v = tl.load(V + idx, n[:, None] < S, 0.0)
        score = tl.dot(q, tl.trans(k)) * (D**-0.5)
        score = tl.where(n[None, :] < S, score, -float("inf"))
        if C:
            score = tl.where(m[:, None] >= n[None, :], score, -float("inf"))
        high = tl.maximum(peak, tl.max(score, 1))
        rescale = tl.exp(peak - high)
        probs = tl.exp(score - high[:, None])
        denom = denom * rescale + tl.sum(probs, 1)
        acc = acc * rescale[:, None] + tl.dot(probs.to(q.dtype), v)
        peak = high
    tl.store(Y + off, acc / denom[:, None], m[:, None] < S)


def launcher(s, c, args):
    """Allocate once and return a zero-argument callable (also accepts CPU interpreter tensors)."""
    f = s["family"]
    p = s["shape_params"]
    x = args[0]
    y = x.new_empty((*x.shape[:-1], p.get("N", x.size(-1))))
    if f == ATTN:
        grid = (triton.cdiv(p["S"], c["BLOCK_M"]), p["B"] * p["H"])
        fn = _attention
        params = (*args, y, p["S"], p["D"], p["C"])
    else:
        m, n = p["M"], p["N"]
        grid = (triton.cdiv(m, c.get("BLOCK_M", 1)),)
        if f in (GEMM, BMM):
            grid = (grid[0] * triton.cdiv(n, c["BLOCK_N"]), p.get("B", 1))
            fn = _mm
            params = (*args, y, m, n, p["K"])
        elif f == INT8:
            grid = (triton.cdiv(n, c["BLOCK_N"]), m)
            fn = _decode
            params = (*args, y, n, p["K"])
        else:
            fn = _rows
            params = (x, args[-1], y, m, n, (RMS, LN, SOFT, SWI).index(f))

    def run():
        fn[grid](*params, **c)
        return y

    return run
