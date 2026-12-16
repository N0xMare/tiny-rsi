# tiny-rsi

**World-model-guided GPU kernel search and gated compiler self-improvement on [tinygrad](https://github.com/tinygrad/tinygrad).**

GPU compilers face a sharp trade-off: hand-written heuristics leave 2–3× kernel speed on the table, while hardware-timed beam search (`BEAM`) compiles and benchmarks hundreds of variants per kernel. **tiny-rsi** trains a **Schedule-JEPA** family of action-conditioned world models—`AxisGraphJEPA` (`7.59M` params), `JepaWorldModel` (`6.92M` params), and standalone `TritonJEPA` (`2.06M` params; named to distinguish action-mutating schedule world models from static graph-masking Graph-JEPA of Skenderi et al., TMLR 2025)—that predict how discrete compiler edits (`TC`, `SPLIT`, `PADTO`, `SWAP`) reshape a kernel in latent space. Search runs via **latent beam expansion without intermediate AST evaluation, followed by compiler-verified replay** (with root legal-action seeding and symbolic grammar masking), compiling and timing only the top-$K$ picks. In Tier 2, recurring `train+val` wins are distilled into small, zero-ML-dependency patches to tinygrad's default `heuristic.py`.

![Schedule-JEPA search efficiency and zero-shot cross-GPU search transfer](docs/figures/fig0_overview.png)

---

## How It Works

```mermaid
flowchart LR
  K["Kernel Graph"] --> E["Schedule-JEPA<br/>World Model"]
  E --> B["Latent Beam Expansion<br/>(zero intermediate AST eval)"]
  B --> T["Replay, Compile & Time<br/>Top-K Schedules"]
  T -->|"Mine train+val wins"| P["Compiler Heuristic Patch<br/>(0 ML deps)"]
  P --> G["Correctness & Speed Gates"]
  G -.->|"Upgrade default"| K
```

1. **Encode once:** Canonicalize a tinygrad post-range UOp graph (ops, dtypes, per-axis loop structure) into 17 axis-structured tokens (`AxisGraphJEPA`).
2. **Plan in latent space:** Roll out sequences of legal 4-op edits (`TC`, `SPLIT`, `PADTO`, `SWAP`) on GPU with a learned transition model $P_\phi$, seeded by exact root legality and constrained by symbolic axis-divisibility masks—performing latent beam expansion without intermediate AST evaluation, followed by compiler-verified replay of top leaf candidates.
3. **Compile and benchmark top-$K$:** Optionally widen $K$ (`2 → 6`) when 1× rollout divergence signals high uncertainty, and run hardware timing with 2-shot residual calibration (note: `adaptive 2–6` ran uncalibrated, `calibrated=False`).
4. **Distill recurring wins (Tier 2):** Convert consistent `train+val` headroom into minimal, zero-ML-dependency `heuristic.py` patches gated by unit tests, 5-seed numerics, a widened-`fp64` reference audit, and held-out OOD benchmarks.

---

## Key Results

Every number traces verbatim to machine-generated, SHA-256-verified tables in [`docs/benchmarks.md`](docs/benchmarks.md) (332 audited artifacts). Speedups are geometric means over stock tinygrad `heuristic.py` on held-out OOD kernels (`llama`, `whisper`, `moe_synth`).

### 1. Kernel Search Efficiency (RTX 5060 Ti, `n=55` paired `BEAM=4 ∩ BEAM=16` valid OOD kernels)

| Method | Speedup vs. Stock | % of `BEAM=4` | % of `BEAM=16` | Search Time (% `BEAM=4`) |
|---|---:|---:|---:|---:|
| Random Search (`K=4`) | 1.66× | 54.7% | 47.1% | 6.6% (`74.3 s`) |
| Bayesian Opt GP-EI (`K=4`) | 1.78× | 58.7% | 50.6% | 12.8% (`142.8 s`) |
| Supervised `B2_AB2` (`K=4`)* | 3.15× | 103.8% | 89.5% | 23.9% (`266.9 s`) |
| **Schedule-JEPA (`K=1`)** | **2.68×** | **88.1%** | **76.0%** | **2.7%** (`30.1 s`) |
| **Schedule-JEPA (`K=2`)** | **2.80×** | **92.1%** | **79.4%** | **3.1%** (`34.3 s`) |
| **Schedule-JEPA (adaptive 2–6, uncal.)** | **2.94×** | **96.6%** | **83.3%** | **2.9%** (`32.8 s`) |
| **Schedule-JEPA (`K=4`, cal.)** | **3.09×** | **101.9%** | **87.9%** | **5.4%** (`60.1 s`) |
| **Schedule-JEPA (`K=8`, cal.)** | **3.34×** | **109.8%** | **94.7%** | **6.9%** (`76.9 s`) |
| `tinygrad BEAM=4` | 3.04× | 100.0% | 86.2% | 100.0% (`1,119.0 s`) |
| `tinygrad BEAM=16` *(higher-budget ref.)* | 3.52× | 116.0% | 100.0% | 262.0% (`2,931.8 s`) |

*Cohort & timing disclosures:* Table 1 uses the `n=55` `BEAM=4 ∩ BEAM=16` intersection (excluding 3 long kernels where `BEAM=16` hit its 300 s cap and 2 `BEAM=4` numerics failures); Table 2 uses all `BEAM=4`-valid kernels per GPU (`n=58` on RTX 5060 Ti, matching `fig14` and [`docs/benchmarks.md`](docs/benchmarks.md)). Schedule-JEPA achieves **comparable kernel speed** to `tinygrad BEAM=4` (statistically indistinguishable: paired Wilcoxon `p=0.499` at `K=4`, `p=0.180` at `K=8`) in **`15–37×` less search time** (`38.1×` faster than `BEAM=16` at `K=8`), excluding `~39 s` of shared kernel-unpickling `load_s` setup common across Zero-AST runs. *Harness note:* `B2_AB2` (as well as `b2_hetero` / `b2_ens5` in [`docs/research.md`](docs/research.md)) used the v1 2-thread CPU + serial-compile `jepa_search.py` harness rather than the 8-worker parallel-compile GPU harness used by `AxisGraphJEPA`/`Random`/`BO`; a matched 17-token `AxisSupervised` control has not yet been trained.

### 2. Zero-Shot Cross-GPU Search Transfer (`sm_120`-trained weights, 0 target retraining)

| GPU | `BEAM=4`-Valid Kernels | `K=4` cal. (% `BEAM=4` / Time) | Adaptive 2–6 uncal. (% `BEAM=4` / Time) |
|---|---:|---:|---:|
| RTX 5060 Ti *(trained GPU, `sm_120`)* | 58 | **98.2%** (`4.7%` time) | **93.0%** (`2.7%` time) |
| RTX 4090 *(zero-shot, `sm_89`)* | 55 | **105.0%** (`13.2%` time) | **98.2%** (`8.7%` time) |
| H100 SXM5 *(zero-shot, `sm_90`)* | 58 | **93.6%** (`10.2%` time) | **85.2%** (`6.6%` time) |

*Additional drift-filtered zero-shot adaptive 2–6 checks:* Colab L4 `102.6%` `BEAM=4` in `3.6%` time (`n=46`); Colab A100 `99.4%` in `6.4%` time (`n=21`). At `K=8` on H100, Schedule-JEPA reaches `99.3%` `BEAM=4` (`3.00×` vs. stock) in `16.5%` time.

### What Actually Drove the Gains — and Where Baselines Win / Honest Limitations

- **Zero-AST latent rollout drives the `15–37×` search speedup:** Across all `n=60` OOD kernels at `K=4`, `AxisGraphJEPA` beats GP-EI `BO` by `1.74×` (`p=8.6e-9`) and `Random` by `1.82×` (`p=1.9e-7`), cutting bad-candidate rates from `66.9–74.8%` to `12.7%`.
- **Multi-step world-model dynamics (`P_φ` recipe) drive cross-GPU safety, not SIGReg:** Same-session 3-seed replication on Colab L4/A100 (`JepaWorldModel` vs. `B2_AB2`) shows all latent-dynamics cells cut bad schedules by `3.9–7.3 pp`, whereas SIGReg inside JEPA yielded no significant live speedup (`p > 0.71`).
- **Where supervised & simple baselines win:**
  - *Same-GPU offline ranking:* On 3-seed `H=4` offline regret, supervised `B2_AB2` beats Full JEPA on `test_ood` (`0.128` vs. `0.150`, `p=1.1e-4`) and on one-shot `virgin_ood` (`0.073` vs. `0.090`, `p=0.012`).
  - *Standalone PyTorch/Triton 36-config space:* `TritonJEPA` (`2.06M` params, zero tinygrad imports) reaches `97.2%` of the exhaustive oracle at `K=4` (`10.8×` faster, `n=36` OOD), but `Random (4 trials)` already achieves `92.1%`, and `TritonHeteroNLL` edges out `TritonJEPA` on 4-GPU LOGO `@4` (`89.6%` vs. `89.5%`) and macro `AURC` (`0.209` vs. `0.287`) as well as RTX 5060 Ti offline `test_ood` (`96.2%` vs. `94.5%`).
  - *Cloud thermals & roofline:* Colab L4 3-seed sessions ran with relaxed thermal guards (`82–86 °C` on seeds 43–44 vs. `<80 °C` local lock) and `persistence_mode=Disabled`. Even with warm-daemon cold start (`32.57 s` E2E on 6-layer Llama-style `dim=512, ctx=256` bf16 decode), tinygrad still trails `torch.compile` on `0/8` steady-state roofline items.

### Tier 2: Distilled Compiler Patches (`patches/`, zero ML deps, 0% search cost)

Standalone `git format-patch` artifacts atop tinygrad `d9597fdd7bdf` live in [`patches/`](patches/README.md) (all touching only `tinygrad/codegen/opt/heuristic.py`):

- **[`0001-coalesced-group-reduce.patch`](patches/0001-coalesced-group-reduce.patch) (`+20/−6` LOC) — *Experimental upstream candidate (blocked pending T4 fp16 ResNet-18 seed-0 fix)*:** Clean apply on upstream `a220bd365d99` (`0` conflicts, `0` new `test/null` or numerical failures). RTX 5060 Ti 881-OOD (`876/881` valid): **`1.14×`** per-kernel geomean (`p=7.7e-14`), **`1.001×`** time-weighted (**`1.0003×`** median), `0.8896×` worst changed kernel (`patch_accepted=false` on the strict 881 gate). Real-model `@TinyJit` geomean: **`1.041×`** (`8/8` valid), including **`1.089×`** on 6-layer Llama-style (`dim=512, ctx=256`) bf16 decode. See [`docs/upstream-pr1-coalesced-group-reduce.md`](docs/upstream-pr1-coalesced-group-reduce.md).
- **[`combined-capability-guarded.patch`](patches/combined-capability-guarded.patch) (`+31/−11` LOC; union of [`0001`](patches/0001-coalesced-group-reduce.patch) + [`0002`](patches/0002-multi-reduce-tensor-cores.patch) + [`0003`](patches/0003-padded-tensor-core-fallback.patch)):** `1.75×` per-kernel geomean / `1.69×` time-weighted on RTX 5060 Ti (`866/881` OOD), `1.59×` on RTX 4090 (`n=60`), `1.53×` on H100 (`n=60`), `1.00×` on Apple M1 Max Metal (`15/15` blocks, `0` slower), and `1.035×` real-model `@TinyJit` (`6/8` valid). Gate remains fail-closed (`patch_accepted=false`: `15/881` invalids and `0.8904×` worst changed tail; `0.8948×` in the earlier `v2-r3-metal-safe` run). All `15/15` invalids and **`70/70`** audited TC schedules show **`0` suspected bugs under widened-`fp64` reference audit**.

---

## Documentation & Quickstart

| Document | Focus |
|---|---|
| [`docs/research.md`](docs/research.md) | Full technical report, glossary, causal/SSL ablations, Tier 2 patches, and figures (`fig0`–`fig16`) |
| [`docs/benchmarks.md`](docs/benchmarks.md) | Byte-deterministic audited tables across 332 SHA-256-hashed run artifacts |
| [`docs/related-work.md`](docs/related-work.md) | Literature positioning across 92 verified primary-source citations |
| [`docs/reproducibility.md`](docs/reproducibility.md) | Bare-clone, artifact-bundle, Linux vs. NixOS/CUDA setup, and regeneration recipes |
| [`docs/upstream-pr1-coalesced-group-reduce.md`](docs/upstream-pr1-coalesced-group-reduce.md) | Experimental PR1 diff (`+20/−6` LOC), AI disclosure, and blockers before upstream submission |
| [`patches/README.md`](patches/README.md) | Standalone `git format-patch` files for `tinygrad/codegen/opt/heuristic.py` |

### 1. Bare Clone — CPU-Only Verification (~1 min)

Artifact-dependent tests auto-skip cleanly when `src/runs/` is absent, so the test suite passes out of the box on standard Linux or NixOS:

```bash
git clone https://github.com/N0xMare/tiny-rsi.git && cd tiny-rsi
cd src && uv sync && CUDA_VISIBLE_DEVICES="" uv run pytest -q
```

### 2. Optional Full-Artifact Verification (Benchmarks & Figures)

Download and unpack the optional sanitized release bundle `tiny-rsi-v3.1-artifacts.tar.gz` (~73 MB: 428 sanitized measured artifacts + `axis_jepa.pt`) from GitHub Releases into the repo root, then regenerate and verify:

```bash
tar -xzf tiny-rsi-v3.1-artifacts.tar.gz -C .
CUDA_VISIBLE_DEVICES="" src/.venv/bin/python src/eval/build_benchmarks.py --strict --out docs/benchmarks.md
CUDA_VISIBLE_DEVICES="" src/.venv/bin/python src/eval/make_overview_figure.py
```

### 3. Optional Live CUDA Search & `tinygrad-target` Patches

For live GPU timing (`DEV=CUDA`, clock-locked `gpu_guard.py`, NixOS CUDA 13.5 flake), cloning pinned `tinygrad-target` (`d9597fdd7bdf`), and applying `patches/*.patch`, see [`docs/reproducibility.md`](docs/reproducibility.md).

**Measurement Hygiene:** Strict process/venv isolation (`src/.venv` vs. zero-ML-deps `tinygrad-target/.venv`); exclusive GPU guard (`src/scripts/gpu_guard.py`) rejecting clock drift `>3%` or temperature `>80 °C`; 96 MiB L2 flush and `Device.synchronize()` with median + IQR reporting; immutable `src/data/splits.json` (`0.0%` overlap) + one-shot virgin holdouts (`vit`, `mamba_ssm`); widened-`fp64` TC audit (`src/eval/tc_fp64_check.py`).

Licensed under the [MIT License](LICENSE). Built on [tinygrad](https://github.com/tinygrad/tinygrad), [LeJEPA / SIGReg](https://github.com/galilai-group/lejepa), and the JEPA world-modeling literature ([92 citations](docs/related-work.md)).
