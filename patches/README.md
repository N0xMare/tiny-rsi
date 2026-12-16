# Tier-2 Compiler Heuristic Patches (`tinygrad`)

Standalone `git format-patch` artifacts for the `tinygrad/codegen/opt/heuristic.py` heuristic changes explored in Tier-2 outer-loop experiments. All four patches touch only `tinygrad/codegen/opt/heuristic.py`, add zero external/ML dependencies, and apply cleanly onto the pinned `tinygrad` commit:

- **Pinned base commit:** [`d9597fdd7bdf485cd24957164503076a3d83be30`](https://github.com/tinygrad/tinygrad/commit/d9597fdd7bdf485cd24957164503076a3d83be30) (see [`src/configs/target_pin.toml`](../src/configs/target_pin.toml))

## Patch Index

| Patch file | Scope (`heuristic.py`) | Status | Notes |
| --- | --- | --- | --- |
| [`0001-coalesced-group-reduce.patch`](0001-coalesced-group-reduce.patch) | +20 / -6 lines | **Experimental upstream candidate** (blocked on T4 fp16 ResNet-18 seed-0 failure) | Coalesced medium-output grouped reductions (64 / 16 / largest divisor in `[8, 63]`) with outer-product (2D GEMM) guard; no TC or precision change. RTX 5060 Ti 881-OOD: `1.14×` per-kernel geomean, `1.001×` time-weighted (`1.0003×` median), `0.8896×` worst changed kernel (`patch_accepted=false`); 6-layer Llama-style (`dim=512, ctx=256`) decode `1.089×` bf16, `1.041×` real-model `@TinyJit` geomean (`8/8` valid). See [`docs/upstream-pr1-coalesced-group-reduce.md`](../docs/upstream-pr1-coalesced-group-reduce.md). |
| [`0002-multi-reduce-tensor-cores.patch`](0002-multi-reduce-tensor-cores.patch) | +8 / -3 lines | Research prototype (atomic) | Multi-reduce Tensor Core eligibility when `>= 32` global elements remain, guarded by the hardware-capability predicate `any(prod(tc.dims) >= 1024 for tc in k.ren.tensor_cores)` (excludes Apple Metal's `8×8×8` tiles automatically). |
| [`0003-padded-tensor-core-fallback.patch`](0003-padded-tensor-core-fallback.patch) | +9 / -3 lines | Research prototype (atomic) | Padded Tensor Core fallback for single-reduce kernels when `>= 32` global elements remain, under the same `>= 1024`-FMA TC capability predicate. |
| [`combined-capability-guarded.patch`](combined-capability-guarded.patch) | +31 / -11 lines | Research prototype (combined) | Union of PR1 + PR2 + PR3 with hardware-capability TC guard. Absorbs `43.8%` of valid-kernel BEAM=4 headroom on RTX 5060 Ti (`40.4%` across all rows; `1.035×` real-model `@TinyJit` geomean on `6/8` valid rows; `patch_accepted=false` due to strict worst-case regression tail and T4 fp16 decode regression). |

## Applying a Patch

```bash
git clone https://github.com/tinygrad/tinygrad.git tinygrad-target
git -C tinygrad-target checkout d9597fdd7bdf485cd24957164503076a3d83be30

# Dry-run check (any of the four patches):
git -C tinygrad-target apply --check ../patches/0001-coalesced-group-reduce.patch

# Apply onto a branch:
git -C tinygrad-target checkout -b pr1-coalesced-group-reduce
git -C tinygrad-target am ../patches/0001-coalesced-group-reduce.patch
```

For full verification numbers, fp64 numerical audits (`70/70` audited, `0` suspected codegen bugs), and cross-architecture E2E results (RTX 5060 Ti, A100, L4, T4, M1 Max `DEV=METAL`, H100), see [`docs/benchmarks.md`](../docs/benchmarks.md) and [`docs/research.md`](../docs/research.md).
