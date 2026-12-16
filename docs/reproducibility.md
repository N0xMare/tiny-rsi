# Reproducibility Guide

All commands run from the repository root (`tiny-rsi/`) unless stated otherwise. [`AGENTS.md`](../AGENTS.md) is the authoritative policy specification and overrides any conflict. All published numbers trace verbatim to [`benchmarks.md`](benchmarks.md) and [`research.md`](research.md); this guide contains only environment invariants, hygiene contracts, and runnable reproduction commands.

---

## 1. Environment Support, Bootstrap & Isolation

| Environment | Supported Workflows | Setup |
|---|---|---|
| **Ubuntu / standard Linux (CPU-only)** | Bare-clone unit tests (`uv run pytest`), artifact-bundle verification (`build_benchmarks.py --strict`), overview & publication figure regeneration (`make_overview_figure.py`), offline analysis | Python 3.12 + [`uv`](https://docs.astral.sh/uv/); `cd src && uv sync && CUDA_VISIBLE_DEVICES="" uv run pytest -q` (artifact-dependent tests auto-skip when `src/runs/` is absent) |
| **NixOS + NVIDIA CUDA 13.5 (`flake.nix`)** | All CPU workflows **plus** live GPU kernel search (`DEV=CUDA`), clock-locked timing (`gpu_guard.py`), `ncu 2026.4` profiling, and Tier-2 `tinygrad-target` verification | `nix develop . --command <cmd>` (`CUDA 13.5`, unwrapped `clang 21`, `ncu 2026.4`, `duckdb`, `uv`, Python 3.12) |

### 1.1 Tier-1 ML Environment (`src/.venv`) & Pinned `tinygrad-target` Bootstrap

CPU-only commands always set `CUDA_VISIBLE_DEVICES=""` (and `DEV=NULL` when invoking tinygrad renderers). On NixOS, wrap every CUDA, tinygrad, `ncu`, or `nvcc` command in `nix develop . --command`.

```bash
# Optional on NixOS: verify flake dev shell (flakes only see git-tracked files: git add -N if adding new flake files)
nix develop . --command bash -lc 'echo "$CUDA_PATH"; $CC --version | head -1; ncu --version | tail -1'

# 1. Sync Tier-1 ML venv (src/.venv: torch 2.14 cu130, lejepa, pylance, duckdb, lightgbm, scipy, pytest)
#    On NixOS prefix with: nix develop . --command env CUDA_VISIBLE_DEVICES=""
CUDA_VISIBLE_DEVICES="" bash -lc 'cd src && uv sync'

# 2. Bare-clone CPU test pass (auto-skips artifact-dependent tests if src/runs/ is absent)
CUDA_VISIBLE_DEVICES="" bash -lc 'cd src && uv run pytest -q'

# 3. Bootstrap pinned tinygrad-target/ (separate git repo, strictly zero-ML-deps Python 3.12 venv)
git clone https://github.com/tinygrad/tinygrad.git tinygrad-target
git -C tinygrad-target checkout d9597fdd7bdf485cd24957164503076a3d83be30
git -C tinygrad-target rev-parse HEAD
# Expected: d9597fdd7bdf485cd24957164503076a3d83be30  (tinygrad v0.14.0, src/configs/target_pin.toml)
uv venv --python 3.12 tinygrad-target/.venv
uv pip install --python tinygrad-target/.venv/bin/python -e tinygrad-target pytest

# 4. Dry-run or apply standalone Tier-2 compiler patches from patches/ (heuristic.py only, 0 ML deps)
for p in patches/*.patch; do
  git -C tinygrad-target apply --check "../$p"
done
# To apply a patch onto a branch (e.g. experimental PR1):
# git -C tinygrad-target checkout -b pr1-coalesced-group-reduce
# git -C tinygrad-target am ../patches/0001-coalesced-group-reduce.patch
```

### 1.2 Optional Release Artifact Bundle (`tiny-rsi-v3.1-artifacts.tar.gz`)

`src/runs/` is gitignored; to reproduce [`docs/benchmarks.md`](benchmarks.md) and [`docs/figures/fig0_overview.png`](figures/fig0_overview.png) from the audited runs, download `tiny-rsi-v3.1-artifacts.tar.gz` (~73 MB: 428 sanitized measured artifacts + `axis_jepa.pt`) and `SHA256SUMS.txt` from the GitHub Release, verify the checksum, and unpack into the repo root (all numeric fields and rendered benchmark tables match byte-for-byte; only privacy-scrubbed path strings in appendix SHA-256 lines differ from the unsanitized local run logs):

```bash
sha256sum -c SHA256SUMS.txt
tar -xzf tiny-rsi-v3.1-artifacts.tar.gz -C .
CUDA_VISIBLE_DEVICES="" src/.venv/bin/python src/eval/build_benchmarks.py --strict --out docs/benchmarks.md
CUDA_VISIBLE_DEVICES="" src/.venv/bin/python src/eval/make_overview_figure.py
```

**Runtime rules:**
- Use `DEV=CUDA` (NVRTC, locked default) or `DEV=CUDA:PTX`. Never use deprecated `CUDA=1` or `NV=1`.
- Never override `CC` on NixOS (tinygrad host-side launch glue requires unwrapped clang without `-fstack-protector`). If `__stack_chk_guard` errors appear, delete `compile_clang_obj_*` rows in `~/.cache/tinygrad/cache.db`.
- Keep `tinygrad-target/.venv` strictly zero-ML-deps and never import `tinygrad` inside `src/.venv`; cross-venv work runs strictly over subprocesses and Lance/JSON files.

---

## 2. Frozen Splits & Data Invariants

Never regenerate or modify split files or one-shot evaluation ledgers after observing results:

| Artifact | Path | Expected SHA-256 | Notes |
|---|---|---|---|
| Frozen splits (`splits-v1`, seed `42`) | `src/data/splits.json` | File: `0bc8124d7df8f432b2705cb9cb7e8c8d99550576705905804930986e424f6ec6`<br>Integrity: `53b74012fae2164a447ab30d9ace27ebaa3ba393799bcdd8a89b297062bfa9d9` | `1,122` train / `198` val / `881` `test_ood` (`0.0%` overlap) |
| Virgin OOD lock (`vit` + `mamba_ssm`) | `src/data/track_c_virgin_corpus/virgin_ood_lock.json` | Lock prefix: `001c25cd6ed0f172…` | `240` kernels (`9,636` timed rows), one-shot ledgered |
| Triton 4-GPU splits | `src/runs/v3_p2/*/triton_splits.json` | Prefix: `af29fe366d35…` | `96` kernels/GPU (`5` train / `3` held-out OOD families) |

Verify `splits.json` before any run:

```bash
sha256sum src/data/splits.json
```

---

## 3. Measurement Hygiene Contract

Every hardware timing measurement enforces the following guardrails:

```bash
# Local RTX 5060 Ti setup (host clock lock used during all local timings)
sudo nvidia-smi -pm 1
sudo nvidia-smi -lgc 2500,2500       # reset afterward: sudo nvidia-smi -rgc

# Inspect guard status or wrap a timed command under the exclusive GPU lock
nix develop . --command src/.venv/bin/python src/scripts/gpu_guard.py --check
nix develop . --command src/.venv/bin/python src/scripts/gpu_guard.py --run -- <CMD>
```

- **Fail-closed checks:** foreign compute PIDs, persistence off (disclosed when relaxed on cloud containers), GPU temp `> 80 °C`, or clock drift `> 3%` (`g.mark()` before/after timed regions; drifted rows are marked invalid, never clamped).
- **Execution hygiene:** `96 MiB` L2 cache flush before timed calls, `allow_test_size=False`, `Device.synchronize()` before/after timing, explicit realization (`.realize()` / `.numpy()`), median + IQR over repeats, and offline-only `ncu` (`~5%` sample, never inside timing loops).
- **Cloud & remote env vars:** configure `$TINY_RSI_HF_BUCKET` (e.g. `hf://buckets/<org>/tiny-rsi-traces`) and `$TINY_RSI_MAC_SSH` (e.g. `user@apple-silicon-host`). Pass `HF_TOKEN` only via worker `--env HF_TOKEN`; always run `--plan-only` or `--dry-run` before spending cloud credits.

---

## 4. Deterministic CPU Regeneration & Verification Suites

These CPU-only commands rebuild every summary JSON, verify byte-identical `docs/benchmarks.md`, regenerate publication figures, and run the complete test suites without touching the GPU:

```bash
# 1. Rebuild deterministic consolidated summaries
nix develop . --command env CUDA_VISIBLE_DEVICES="" src/.venv/bin/python src/eval/v21_summary.py
nix develop . --command env CUDA_VISIBLE_DEVICES="" src/.venv/bin/python src/eval/v22_summary.py --strict
nix develop . --command env CUDA_VISIBLE_DEVICES="" src/.venv/bin/python src/eval/v3_summary.py --strict
nix develop . --command env CUDA_VISIBLE_DEVICES="" src/.venv/bin/python src/eval/v3_phase2_summary.py --strict --out src/runs/v3_p2/v3_phase2_summary.json
nix develop . --command env CUDA_VISIBLE_DEVICES="" src/.venv/bin/python src/eval/v31_summary.py --strict --out src/runs/v31/v31_summary.json

# 2. Rebuild docs/benchmarks.md twice and assert byte-identical SHA-256
nix develop . --command env CUDA_VISIBLE_DEVICES="" src/.venv/bin/python src/eval/build_benchmarks.py --strict --out docs/benchmarks.md
nix develop . --command env CUDA_VISIBLE_DEVICES="" src/.venv/bin/python src/eval/build_benchmarks.py --strict --out /tmp/benchmarks_check.md
cmp docs/benchmarks.md /tmp/benchmarks_check.md && sha256sum docs/benchmarks.md && rm -f /tmp/benchmarks_check.md

# 3. Regenerate overview & publication figures (fig1–fig10 in a temp dir so manifest entries stay intact; fig12–fig16 separately)
nix develop . --command env CUDA_VISIBLE_DEVICES="" src/.venv/bin/python src/eval/make_overview_figure.py --out-dir /tmp/fig0_check
nix develop . --command nix shell nixpkgs#resvg --command env CUDA_VISIBLE_DEVICES="" src/.venv/bin/python src/eval/make_figures.py --out /tmp/figs_check
nix develop . --command env CUDA_VISIBLE_DEVICES="" src/.venv/bin/python src/eval/make_v3_figures.py --summary src/runs/v3/v3_consolidated_summary.json --out-dir /tmp/figs_v3
nix develop . --command nix shell nixpkgs#resvg --command env CUDA_VISIBLE_DEVICES="" src/.venv/bin/python src/eval/make_v3_p2_figures.py --summary src/runs/v3_p2/v3_phase2_summary.json --out-dir /tmp/figs_v3p2
nix develop . --command nix shell nixpkgs#resvg --command env CUDA_VISIBLE_DEVICES="" src/.venv/bin/python src/eval/make_v31_figures.py --summary src/runs/v31/v31_summary.json --out-dir /tmp/figs_v31

# 4. Run full Tier-1 CPU pytest suite (no tinygrad imports; includes scrub & doc-hygiene guards)
nix develop . --command env CUDA_VISIBLE_DEVICES="" src/.venv/bin/pytest -q src/tests/ \
  --ignore=src/tests/test_canonicalize.py --ignore=src/tests/test_harvester_smoke.py --ignore=src/tests/test_ncu_enricher.py

# 5. Run tinygrad zero-ML-deps canonicalization & scheduler unit tests (9/9)
nix develop . --command env CUDA_VISIBLE_DEVICES="" tinygrad-target/.venv/bin/python -m unittest -v src/tests/test_canonicalize.py
```

---

## 5. Experiment Reproduction Commands

### 5.1 Base Trace Harvest, `JepaWorldModel`, Cross-GPU Transfer & Multi-GPU Merge

```bash
# Harvest BEAM=4 schedule traces on RTX 5060 Ti -> src/data/traces.lance (via tg_worker subprocess)
nix develop . --command bash -lc 'cd src && .venv/bin/python envs/tinygrad_rsi/harvester.py \
  --corpus data/phase1_corpus --out data/traces.lance --backend cuda --beam-width 4 --max-steps 4 \
  --padto --summary runs/phase1/harvest_summary.json'

# Train JepaWorldModel / supervised B2 / LightGBM B1 and run live search + n=58 sensitivity
nix develop . --command bash -lc 'cd src && .venv/bin/python -m models.train --config configs/phase2_jepa_ablation2.toml --lance data/traces.lance'
nix develop . --command src/.venv/bin/python src/envs/tinygrad_rsi/jepa_search.py --help
nix develop . --command env CUDA_VISIBLE_DEVICES="" src/.venv/bin/python src/scripts/phase2_n58_sensitivity.py

# Colab cross-GPU transfer & harvest (sm_120 -> A100 / L4) and atomic CPU trace merge
nix develop . --command env CUDA_VISIBLE_DEVICES="" src/.venv/bin/python src/scripts/make_phase3_subset.py --check
src/scripts/sync_bucket.sh push-traces && src/scripts/sync_bucket.sh push-bundle
src/scripts/colab_burst.sh --gpu A100 --dry-run
src/scripts/colab_burst.sh --gpu A100 --poll-minutes 12 --fallback L4
src/scripts/sync_bucket.sh pull-phase3 a100
nix develop . --command env CUDA_VISIBLE_DEVICES="" bash -lc 'cd src && .venv/bin/python scripts/merge_multi_gpu_traces.py \
  --base data/traces.lance --new runs/phase3/a100/traces_a100.lance --in-place \
  --backup-dir runs/phase3/traces_backup_5060ti --summary runs/phase3/merge_summary.json'
```

### 5.2 Pure-SSL Pretraining, Selective Search, Multi-Step Planning & LOGO

```bash
# Track C unlabeled SSL bundle, sharded sweep (10%/25%/100%), consolidation & abstention curve
src/scripts/push_track_c_bundle.sh "$TINY_RSI_HF_BUCKET"
nix develop . --command src/.venv/bin/python src/scripts/run_track_c_local_shard.py --fracs 0.25 --parallel 2
nix develop . --command env CUDA_VISIBLE_DEVICES="" src/.venv/bin/python src/scripts/consolidate_track_c.py \
  --shards src/runs/track_c/l4_v1 src/runs/track_c/local_f025 src/runs/track_c/g4_f100 \
  --out src/runs/track_c/consolidated
nix develop . --command env CUDA_VISIBLE_DEVICES="" src/.venv/bin/python src/eval/eval_abstention_curve.py

# Live Selective-JEPA_BEAM (tau calibrated on val rows only; --selective-norm per_step for escalate_beam4)
nix develop . --command src/.venv/bin/python src/envs/tinygrad_rsi/jepa_search.py \
  --checkpoint src/runs/phase2/jepa_ab2/best_jepa_ab2.pt --kernels src/runs/v2/selective_5060ti/kernels_60.json \
  --mode encoder_score --top-k 4 --horizon 6 --beam-width 4 --calibrate --cal-mode similarity --sequential-anchor \
  --splits src/data/splits.json --selective-mode expand_k --selective-expand-k 8 --selective-q-val 0.90 \
  --method jepa_ab2_enc_k4_sel_expk8_q90 --out-dir src/runs/v2/selective_5060ti

# Multi-step GraphJEPA-V2-MultiStep, 3-arch LOGO, and isolated Apple Silicon Metal transfer
nix develop . --command env CUDA_VISIBLE_DEVICES="" src/.venv/bin/python src/scripts/colab_v2_multistep_worker.py --plan-only
nix develop . --command env CUDA_VISIBLE_DEVICES="" src/.venv/bin/python src/scripts/colab_v2_logo_worker.py --plan-only --parallel 3
nix develop . --command env CUDA_VISIBLE_DEVICES="" src/.venv/bin/python src/scripts/metal_transfer_runner.py --plan-only --host "$TINY_RSI_MAC_SSH"
```

### 5.3 Causal 3-Seed Replication, Cheap Uncertainty, Deep Horizon & PyTorch Roofline

```bash
# Same-session 3-seed live H1 causal replication (Colab L4 & A100; 15 runs/GPU in one session)
nix develop . --command env CUDA_VISIBLE_DEVICES="" src/.venv/bin/python src/scripts/colab_v22_h1_3seed_worker.py --plan-only --gpu-tag l4
colab run --gpu L4   --timeout 900 --env HF_TOKEN --env TINY_RSI_HF_BUCKET src/scripts/colab_v22_h1_3seed_worker.py --gpu-tag l4   --resume --max-wall-min 270 --upload-reserve-min 10
colab run --gpu A100 --timeout 900 --env HF_TOKEN --env TINY_RSI_HF_BUCKET src/scripts/colab_v22_h1_3seed_worker.py --gpu-tag a100 --resume --max-wall-min 270 --upload-reserve-min 10

# 1x cheap uncertainty baselines (HeteroNLL, Mahalanobis, MC-Dropout, 5x ensemble) & beam=16/H=8 deep planning
# Uses the Phase-1 single-GPU sm_120 89,986-row trace snapshot (before Phase-3 multi-GPU merge)
nix develop . --command src/.venv/bin/python src/models/train.py --variant B2_AB2_HeteroNLL --seed 42 \
  --lance src/data/traces.lance \
  --splits src/data/splits.json --out-dir src/runs/v22/hetero --device cuda --expected-rows 89986
nix develop . --command env CUDA_VISIBLE_DEVICES="" src/.venv/bin/python src/eval/eval_cheap_uncertainty.py --help
nix develop . --command env CUDA_VISIBLE_DEVICES="" src/.venv/bin/python src/eval/eval_ensemble_uncertainty.py --help

# PyTorch eager / torch.compile roofline & whole-model T(N) cold-start crossover (RTX 5060 Ti)
nix develop . --command src/.venv/bin/python src/eval/pytorch_roofline_bench.py \
  --tinygrad-e2e-json src/runs/v21/real_model_e2e/real_e2e_v21-r3-cap-guarded_cuda.json \
  --out-json src/runs/v22/pytorch_roofline.json
nix develop . --command src/.venv/bin/python src/eval/whole_model_crossover_bench.py \
  --models llama_decode mnist_convnet_train --dtypes bf16 \
  --pytorch-json src/runs/v22/pytorch_roofline.json --out-json src/runs/v22/whole_model_crossover.json
```

### 5.4 `AxisGraphJEPA`, Zero-AST Search, Equal-Budget Baselines & Warm Daemon

```bash
# 1. Compile-free 746k SSL harvest (CPU) and higher-budget BEAM=16 reference (GPU)
nix develop . --command env CUDA_VISIBLE_DEVICES="" src/.venv/bin/python src/envs/tinygrad_rsi/harvest_v3_ssl_cpu.py \
  --splits src/data/splits.json --virgin-lock src/data/track_c_virgin_corpus/index.json \
  --out-lance src/data/v3_ssl_traces.lance --vocab-out src/configs/v3_action_vocab.json \
  --summary-out src/runs/v3/harvest_v3_ssl_summary.json --max-horizon 8 --workers 12
nix develop . --command src/.venv/bin/python src/envs/tinygrad_rsi/harvest_beam16_oracle.py \
  --kernels src/runs/phase3/ood_transfer_60.json --corpus src/runs/phase3/corpus_360 \
  --beam4-cache src/runs/phase2/search/beam4_cache_60.json --out src/runs/v3/beam16_oracle_60.json \
  --per-kernel-timeout 300 --sort-by-beam4-wall

# 2. Train AxisGraphJEPA (SSL finetune or scratch seeds s42–s44)
nix develop . --command bash -lc 'cd src && .venv/bin/python -m models.train_v3 --mode scratch --device cuda \
  --out runs/v3/stage2/scratch_s42 --seed 42 --epochs 35 --batch-size 64 --max-steps-per-epoch 1000 --lance data/traces.lance'

# 3. Zero-AST batched-GPU latent beam search (K=1/2/4/8, calibrated, selective, or pure zero-AST)
nix develop . --command env DEV=CUDA src/.venv/bin/python src/envs/tinygrad_rsi/zero_ast_search.py \
  --device cuda --checkpoint src/runs/v3/stage2/finetune_s42/axis_jepa.pt \
  --vocab src/configs/v3_action_vocab.json --kernels src/runs/phase3/ood_transfer_60.json \
  --corpus src/runs/phase3/corpus_360 --beam4-cache src/runs/phase2/search/beam4_cache_60.json \
  --beam16-cache src/runs/v3/beam16_oracle_60.json --out-dir src/runs/v3/stage3_5060ti \
  --out-file search_bench_axis_zero_ast_k8_cal.json --beam-width 24 --branch-factor 24 --horizon 4 \
  --alpha-legal 0.25 --min-legal-prob 0.15 --replay-buffer 64 --compile-workers 8 --seed-root-legal --calibrate --top-k 8

# 4. Equal-budget tinygrad Random-K & BO baselines (n=60 OOD)
for method in random_k2 random_k4 random_k8 bo_k4 bo_k8; do
  nix develop . --command env DEV=CUDA src/.venv/bin/python src/envs/tinygrad_rsi/baseline_search_v31.py \
    --method "$method" --seed 42 --compile-workers 8 --repeats 7 --warmup 2 \
    --kernels src/runs/phase3/ood_transfer_60.json --beam4-cache src/runs/phase2/search/beam4_cache_60.json \
    --beam16-cache src/runs/v3/beam16_oracle_60.json --out-dir src/runs/v31/tinygrad
done

# 5. Whole-model warm-daemon cold-start collapse (llama_decode bf16, resnet18_train fp32)
nix develop . --command src/.venv/bin/python src/eval/whole_model_v3_fast.py \
  --checkpoint src/runs/v3/stage2/finetune_s42/axis_jepa.pt --models llama_decode resnet18_train \
  --dtype bf16 --resnet-dtype fp32 --top-k 2 --out-json src/runs/v3_p2/whole_model_v3_fast.json

# 6. Budget-capped cloud bursts (Vast.ai H100 SXM5; Runpod RTX 4090 & AMD MI350X)
nix develop . --command env CUDA_VISIBLE_DEVICES="" src/.venv/bin/python src/scripts/cloud_budget_runner.py --provider vast --arch h100 --dry-run
nix develop . --command env CUDA_VISIBLE_DEVICES="" src/.venv/bin/python src/scripts/cloud_budget_runner.py --provider runpod --arch nvidia_4090 --dry-run
```

### 5.5 Isolated PyTorch / Triton-JEPA (Zero tinygrad Imports)

```bash
# Harvest 96 kernels x 36 configs + OOD torch.compile baselines, train 3 seeds, and run live autotuner
nix develop . --command bash -lc 'cd src && .venv/bin/python -m envs.triton_jepa.harvester --out runs/v3_p2/triton_5060ti --lance --benchmark-torch-compile'
nix develop . --command bash -lc 'cd src && .venv/bin/python -m models.triton_jepa --inputs runs/v3_p2/triton_5060ti/harvest.json --mode train --seeds 42 43 44 --epochs 40 --device cuda --out runs/v3_p2/triton_5060ti_models'

# Equal-budget Random-K, BO & closed-loop adaptive 2-shot live Triton autotuner (n=36 OOD)
nix develop . --command src/.venv/bin/python src/envs/triton_jepa/live_autotuner.py \
  --v31-baselines --seed 42 --repeats 9 --models src/runs/v3_p2/triton_5060ti_models \
  --out src/runs/v31/triton_live_s42.jsonl

# 4-GPU / 2-vendor Leave-One-GPU-Out (RTX 5060 Ti, H100, RTX 4090, AMD MI350X)
nix develop . --command bash -lc 'cd src && .venv/bin/python -m models.triton_jepa \
  --inputs runs/v3_p2/triton_5060ti/harvest.json runs/v3_p2/h100/triton/harvest.json \
           runs/v3_p2/nvidia_4090/triton/harvest.json runs/v3_p2/amd_mi350x/triton/harvest.json \
  --mode logo --seeds 42 43 44 --epochs 40 --device cuda --out runs/v3_p2/triton_logo'
```

### 5.6 Tier 2 — Gated Compiler RSI, Exact-`fp64` Oracle & Upstream PR Check

```bash
# Inspect local feature branches in tinygrad-target/ (master stays clean at d9597fdd7bdf)
git -C tinygrad-target branch -vv | grep rsi/

# Full 881-kernel held-out OOD verification (--no-short-circuit preserves fail-closed gate verdict)
nix develop . --command src/.venv/bin/python src/eval/verify_patch.py \
  --patch-repo src/runs/v21/worktrees/v21-r3-cap-guarded --base-repo tinygrad-target \
  --corpus src/data/phase1_corpus --splits src/data/splits.json --stage full_ood --no-short-circuit \
  --baseline-cache src/runs/tier2/baseline_heur_cache_full881.json \
  --out-json src/runs/v21/verify_final/verify_v21-r3-cap-guarded_full881.json

# Exact-fp64 CUDA tensor-core oracle, whole-block & real-model @TinyJit E2E
nix develop . --command src/.venv/bin/python src/eval/tc_fp64_check.py --help
nix develop . --command src/.venv/bin/python src/eval/e2e_bench.py --help
nix develop . --command src/.venv/bin/python src/eval/real_model_e2e_bench.py --dry-run --dtypes fp32 bf16 \
  --patch-repo src/runs/v21/worktrees/v21-r3-cap-guarded

# Upstream tinygrad/master clean-apply check for experimental atomic PR1 (disposable clone)
git clone --depth 50 https://github.com/tinygrad/tinygrad.git /tmp/tg_upstream_pr1_check
git -C /tmp/tg_upstream_pr1_check apply --check "$PWD/patches/0001-coalesced-group-reduce.patch"
rm -rf /tmp/tg_upstream_pr1_check
```
