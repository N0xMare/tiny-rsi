# tiny-rsi — Contributor & Agent Guidelines

## Mission (two tiers)
- **Tier 1 — world model (`src/`)**: Schedule-JEPA world models (`AxisGraphJEPA` `7.59M`, `JepaWorldModel` `6.92M`, standalone PyTorch/Triton `TritonJEPA` `2.06M`) with SIGReg (LeJEPA) regularization, inverse dynamics (InvDyn), and counterfactual calibration, trained on tinygrad kernel-schedule traces. Action space is the restricted 4-op `OptOps` grammar **`{TC, SPLIT, PADTO, SWAP}`**; state features are canonicalized kernel UOp graphs + `AxisType` per axis + `is_reduce`.
- **Tier 2 — gated compiler RSI (`tinygrad-target/`, `patches/`)**: minimal, zero-ML-dependency patches to tinygrad's `heuristic.py` proposed from Tier 1 `train+val` headroom, accepted only if they pass correctness tests + hygienic benchmark gates. Pinned SHA lives in `src/configs/target_pin.toml`.

## Repo & environment isolation
- `tinygrad-target/` is a **separate git repo** with its own **zero-ML-deps Python 3.12 venv** (`tinygrad-target/.venv`). Never install torch/numpy-ML stacks there; never import torch in code that runs inside it.
- `src/` has its own Python 3.12 `uv` venv (`src/.venv`, `uv sync` from `src/pyproject.toml`): torch 2.14 (cu130, has `sm_120`), lejepa, pylance, pyarrow, duckdb, lightgbm, scikit-learn, scipy, pytest. Communicate with tinygrad only via subprocess + files (Lance/JSON), never by mixing venvs/`sys.path`.
- LeJEPA API note: `lejepa.univariate.EppsPulley(n_points=17)` — the kwarg is `n_points` (not `num_points`); signature `(t_max=3, n_points=17, integration='trapezoid')`.
- Primary local backend: **`DEV=CUDA`** (NVRTC) or **`DEV=CUDA:PTX`** (PTX path). `CUDA=1` is deprecated in tinygrad 0.14 — don't use it, and don't use `NV=1`. Remote cross-vendor evaluations (Apple Silicon `DEV=METAL` and Runpod AMD MI350X ROCm/`DEV=AMD` smoke) ran in isolated remote harnesses rather than the local CUDA dev loop.
- Keep changes scoped cleanly and don't commit or push unless explicitly requested.

## NixOS runtime rule
Run every CUDA / tinygrad / `ncu` / `nvcc` command inside the flake dev shell from the repo root:
```
nix develop . --command <cmd>
```
The shell (`mkShellNoCC`, `hardeningDisable = ["all"]`) provides, with **zero extra env overrides needed**:
- `CUDA_PATH`/`CUDA_HOME`: merged CUDA 13.5 (nvrtc, cudart, nvcc, cccl, nsight_compute) and `LD_LIBRARY_PATH=/run/opengl-driver/lib:$CUDA_PATH/lib:...` (real driver `libcuda.so.1` first).
- `CC` = **unwrapped** `clang` 21 (`llvmPackages.clang-unwrapped`), `NIX_HARDENING_ENABLE=""`. tinygrad compiles host-side glue with `$CC -c --target=x86_64-none-unknown-elf -ffreestanding -nostdlib`; gcc rejects `--target`, and the Nix cc-wrapper injects `-fstack-protector` (unresolvable `__stack_chk_guard` in tinygrad's ELF loader). Don't override `CC`. If you ever see `__stack_chk_guard` errors, delete rows of `compile_clang_obj_*` in `~/.cache/tinygrad/cache.db`.
- `LIBC_PATH=<glibc>/lib/libc.so.6` (tinygrad dlopens libc through it).
- Working **`ncu` 2026.4** (non-root profiling OK, `RmProfilingAdminOnly=0`). The flake restores NVIDIA's pristine `target/linux-desktop-glibc_2_11_3-x64/*.so` injection libs because nixpkgs' autoPatchelf corrupts their embedded protobuf descriptors (`Check failed: GeneratedDatabase()->Add`). Don't use another `ncu`.
- `duckdb`, `uv`, `python3.12` (`UV_PYTHON_DOWNLOADS=never`). Flakes only see git-tracked files: new flake files need `git add -N`.

## Measurement hygiene (mandatory for any timing)
- Hold the exclusive GPU lock: `src/scripts/gpu_guard.py` (`with GpuGuard() as g:` or `gpu_guard.py --run -- CMD`; `--check` for JSON status). It fails closed on foreign compute PIDs, persistence off, temp > 80 C, or clock drift > 3 % (call `g.mark()` after warmup and after the timed region).
- Flush L2 between timed runs with a **96 MiB** buffer (3x the 32 MiB L2).
- `allow_test_size=False` in tinygrad search/timing (no shrunk test sizes).
- `cudaDeviceSynchronize` (tinygrad `Device.synchronize()`) before/after every timed region; wall-time or CUDA events only after sync.
- Report **median + IQR** over repeats (never min/mean alone); reject runs with clock drift > 3 %.
- `ncu` is **offline only**, on a ~5 % random sample of kernels, never inside the timing loop and never while another job holds the GPU.

## Anti-cheat guardrails
- **No lazy-eval illusion**: always realize outputs (`.realize()` / `.numpy()`) and synchronize; a kernel that wasn't executed has no time.
- **No `splits.json` leakage**: train/val/test splits are fixed by kernel/graph identity in `src/data/splits.json` (`0.0%` overlap); fit parameters and scalers on `train` only, use `val` strictly for model/hyperparameter/threshold selection, keep `test_ood` and one-shot `virgin_ood` frozen and never tune or select on them, and never regenerate splits after seeing results.
- **No silent precision reduction**: dtypes/accumulators must match the reference; every speedup must pass a numerical check vs. the unmodified kernel (explicit tolerances logged). TC usage must not change output dtype.

## Structured outputs & repository layout
Record experiment outputs as structured JSON under `src/runs/<phase>/` (versions, commands, results, failures). `src/runs/` and `src/data/traces.lance/` are gitignored; tracked configs live in `src/configs/`, standalone Tier-2 diffs live in `patches/`, and machine-generated benchmark tables live in `docs/benchmarks.md`.
