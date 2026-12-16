# Schedule-JEPA World Models for Compiler Schedule Search and Gated Compiler Self-Improvement

This report documents the full **tiny-rsi** research program: Tier 1 Schedule-JEPA world models, Zero-AST latent beam search, cross-GPU/cross-vendor transfer, causal and SSL ablations, epistemic uncertainty routing, Tier 2 gated compiler self-improvement (`heuristic.py`), and an accounting of negative results and scope limits. Every number traces verbatim to [`benchmarks.md`](benchmarks.md) (332 SHA-256-verified input artifacts, 0 missing) and [`figures/figures_manifest.json`](figures/figures_manifest.json) (17 figures: overview + `fig1`–`fig16`, 0 text overlaps).

## Terminology & Model Glossary

The [`README`](../README.md) and overview figure use plain-English names; this report and [`benchmarks.md`](benchmarks.md) use the exact artifact identifiers below.

| Plain-English Name | Artifact Identifier(s) | Description |
|---|---|---|
| **Schedule-JEPA (17-token)** | `AxisGraphJEPA` (`src/models/axis_jepa.py`) | `7.59M`-param model: 1 global + up to 16 per-axis tokens ($\mathbb{R}^{256}$), Transformer predictor $P_\phi$, SIGReg, InvDyn, and legal-action policy $\pi_\psi$ |
| **Schedule-JEPA (4 / 8 trials)** | `axis_zero_ast_k4_cal`, `axis_zero_ast_k8_cal` | Latent beam expansion without intermediate AST evaluation, followed by compiler-verified replay + top-4/top-8 timing with 2-shot residual calibration |
| **Schedule-JEPA (adaptive 2–6)** | `axis_zero_ast_sel_k2_k6` (`v3 SEL K=2→6`) | 1× rollout-divergence router widening $K=2 \to 6$ on high-uncertainty kernels (ran uncalibrated, `calibrated=False`) |
| **Schedule-JEPA (pooled v1)** | `JepaWorldModel` (`C_AB2_enc`, `C_AB2_hyb`, `C_AB2_lat`), `v2b`, `v22_jepa` | `6.92M`-param pooled graph world model, multi-step rollout variant (`GraphJEPA-V2-MultiStep`), and `Selective-JEPA_BEAM` |
| **Supervised Neural Baseline** | `B2_AB2` (`supervised_ab2`, `B2_scratch`), `b2_hetero`, `b2_ens5` | Matched `GraphEncoder` + `CriticHead` without latent dynamics $P_\phi$ or InvDyn; `HeteroNLL` and 5× deep-ensemble variants |
| **Tree & Black-Box Baselines** | `B1` (`lgbm`), `random_k{2,4,8}` (`Random-K`), `bo_k{4,8}` (`BO-K4`/`BO-K8`) | LightGBM tabular baseline, uniform random walks, and sequential GP-EI Bayesian Optimization |
| **tinygrad Beam Search** | `BEAM=4`, `BEAM=16` | Stock tinygrad hardware-timed beam search (width 4 standard; width 16 higher-budget reference) |
| **Standalone Triton Autotuner** | `TritonJEPA` (`2.06M` params; `src/envs/triton_jepa/`) | Isolated PyTorch/Triton world model (0 tinygrad imports) vs `TritonSupervisedMLP` (`1.83M`), `TritonHeteroNLL` (`1.83M`), `TritonLGBM` |
| **Compiler Patches (Tier 2)** | `patches/0001`–`0003`, `patches/combined-capability-guarded.patch` | Atomic and combined (`+31/−11` LOC) zero-ML-dependency patches to tinygrad's `heuristic.py` (`rsi/pr1`–`pr3`, `rsi/v21-r3-cap-guarded`) |

---

## 1. Motivation & Two-Tier Thesis

Compiler autoschedulers face a three-way tradeoff between search cost, transferability, and safety. Brute-force search (`BEAM`) finds large speedups over hand-written heuristics but compiles and times hundreds of candidate kernels per workload. Supervised learned cost models speed up single-GPU search, yet degrade under microarchitectural shift when aggressive tiling triggers register spills or shared-memory failures. LLM-based raw CUDA/Triton generators add frontier-model latency and widen the reward-hacking surface (stream desync, tolerance gaming, aliasing, or precision loss; see [`related-work.md`](related-work.md)).

**tiny-rsi** addresses both bottlenecks with a grammar-constrained, two-tier system built on [tinygrad](https://github.com/tinygrad/tinygrad) (`v0.14.0`, pinned `d9597fdd7bdf485cd24957164503076a3d83be30`):

1. **Tier 1 — Schedule-JEPA World Models (`src/`):** Action-conditioned Joint-Embedding Predictive Architectures over canonicalized kernel UOp DAGs and tinygrad's 4-op `OptOps` grammar `{TC, SPLIT, PADTO, SWAP}`. The model predicts post-rewrite latent states, ranks schedules so only the top-$K$ are compiled and timed, and uses 1× rollout divergence to widen search on uncertain kernels.
2. **Tier 2 — Gated Compiler RSI (`tinygrad-target/`):** Recurring `train+val` search wins (mined via DuckDB and offline `ncu`) are distilled into minimal, zero-ML-dependency `heuristic.py` patches gated by diff audits, unit/replay suites, 5-seed numerics, an exact-`fp64` oracle, full 881-kernel OOD timing, and `@TinyJit` E2E benchmarks.

---

## 2. System Architecture & Formulation

### 2.1 State & Action Space

Each kernel is canonicalized from tinygrad's post-rangeified UOp `Scheduler` (`src/envs/tinygrad_rsi/canonicalize.py`), stripping arbitrary `PARAM` slot numbers, `RANGE` IDs, and kernel names so structurally equivalent ASTs hash deterministically. Node features encode UOp opcode, dtype, per-axis `AxisType` (`GLOBAL`, `LOCAL`, `UPCAST`, `WARP`, `WEAK`, `LOOP`, `DEVICE`), `is_reduce`, stride contiguity, and memory access kind (`LOAD`, `STORE`, `REDUCE`). Actions belong strictly to `{TC, SPLIT, PADTO, SWAP}` (207 legally reachable canonical actions with `BEAM_PADTO=1`), preventing aliasing, `memset`, or silent precision-reduction exploits by construction.

The frozen benchmark split (`src/data/splits.json`, `splits-v1`, seed `42`, integrity SHA-256 `53b74012fae2164a…`, file SHA-256 `0bc8124d7df8…`) partitions `2,201` kernels by family identity with `0.0%` overlap: `1,122` train, `198` validation, and `881` held-out OOD test kernels (`304` `llama`, `273` `whisper`, `304` `moe_synth`). An independent, digest-locked one-shot virgin OOD holdout (`240` kernels across `vit` and `mamba_ssm`, `9,636` timed transitions, lock `001c25cd6ed0…`) is evaluated strictly once per checkpoint under an append-only ledger (`one_shot_compliant=true`).

### 2.2 Schedule-JEPA Models

We name this family **Schedule-JEPA** to distinguish action-mutating compiler-schedule world models from static graph-masking Graph-JEPA (Skenderi et al., TMLR 2025; [`related-work.md`](related-work.md)). Three progressively specialized models instantiate the framework:

- **`JepaWorldModel` (`6,918,819` trainable parameters [`6.92M`]; `src/models/jepa_world_model.py`):** Maps a canonicalized UOp DAG through a `GraphEncoder` (`3.74M` params) to $z_t \in \mathbb{R}^{256}$. An `ActionEncoder` (`72K`) and `LatentPredictor` $P_\phi(z_t, a_t) \to \hat{z}_{t+1}$ (`1.91M`) predict post-action embeddings without EMA teachers or stop-gradients; collapse is prevented via LeJEPA's sketched isotropic Gaussian regularizer **SIGReg** (`EppsPulley(n_points=17)`, $\lambda_{\text{sig}}=0.015$) and an **InvDyn** head (`674K`, $\lambda_{\text{inv}}=0.15$) predicting `(op, axis)` from $(z_t, z_{t+1})$. A `CriticHead` (`527K`) scores schedules either after graph re-encoding (`encoder_score`, `4.27M` active params) or open-loop (`latent_rollout`, `2.50M` active), paired with 2-shot counterfactual residual calibration on target hardware. A multi-step variant (`GraphJEPA-V2-MultiStep`) trains directly over multi-hop rollouts $H \le 4$.
- **`AxisGraphJEPA` (`7,586,165` trainable parameters [`7.59M`; `7,587,045` total incl. `880` state-dict buffers]; `src/models/axis_jepa.py`):** Replaces flat $\mathbb{R}^{256}$ pooling with **17 structured tokens** $\times \mathbb{R}^{256}$ (`1` global token + up to `16` per-axis tokens; encoder `4.14M`, action encoder `72K`, Transformer predictor $P_\phi$ `1.62M`, critic `920K`, InvDyn `674K`, policy $\pi_\psi$ `160K`) over the 207-action canonical vocabulary.
- **`TritonJEPA` (`2,058,269` trainable parameters [`2.06M`; `2,058,321` incl. 52 SIGReg buffers]; `src/models/triton_jepa.py`, `src/envs/triton_jepa/`):** A standalone PyTorch/Triton autotuning world model with zero tinygrad imports (encoder `1.79M`, predictor `153K`, inverse `79K`, critic `37K`, vs. `1.83M` for `TritonSupervisedMLP`/`TritonHeteroNLL`), operating over hardware-conditioned kernel IR descriptors and discrete tile/warp/stage configuration transitions across 8 kernel families (5 train, 3 held-out OOD: `int8_weight_only_dequant_gemv`, `fused_swiglu_ffn`, `fused_flash_sdpa`).

![v1/v2 pooled JepaWorldModel (6.92M params) architecture and baseline comparison](figures/fig11_arch_comparison.png)
*Figure 11 illustrates the v1/v2 pooled `JepaWorldModel` (`6.92M` trainable params); v3's 17-token `AxisGraphJEPA` (`7.59M` params) extends this design with per-axis tokens, a Transformer predictor, and legal-action policy head $\pi_\psi$.*

### 2.3 Zero-AST Batched-GPU Latent Beam Search & Warm Daemon

In earlier search loops (`JEPA_BEAM`), Python AST materialization accounted for `50.8%` of total deep-search wall time (`141.1 s` of `278.0 s` at `beam=16, H=8`). **Zero-AST Latent Beam Search** (`src/envs/tinygrad_rsi/zero_ast_search.py`) performs **latent beam expansion without intermediate AST evaluation, followed by compiler-verified replay**:

1. Encode the root kernel DAG $G_0$ once into 17 axis tokens $Z_0$, optionally seeding step-0 exact legal actions from tinygrad's `Scheduler`.
2. Expand the search tree in batched GPU latent space (`P_φ` + critic + policy $\pi_\psi$, `~20–24 ms/kernel` on RTX 5060 Ti, `~26–37 ms` on H100/RTX 4090) coupled with a lightweight host-side symbolic axis-state tracker and divisibility mask.
3. Replay a buffered top pool of candidate action sequences against tinygrad's `Scheduler`, compile the top-$K$ legal leaf schedules in parallel (`8` workers), and benchmark them serially on the locked GPU.

For whole-model compilation (`src/envs/tinygrad_rsi/zero_ast_daemon.py`), a persistent warm CUDA daemon amortizes model and runtime initialization across all kernels in a model graph.

---

## 3. Tier 1: Schedule-JEPA Search, Equal-Budget Baselines & Cold-Start Economics

### 3.1 Equal-Budget Baselines (`Random-K` & Bayesian Optimization)

To evaluate Schedule-JEPA against standard black-box autotuners under identical hardware evaluation budgets, we compare `AxisGraphJEPA` (`s42`) against `Random-K` and sequential GP-EI Bayesian Optimization (`bo_k4`, `bo_k8`) on the `n=60` held-out OOD benchmark on the clock-locked RTX 5060 Ti (`sm_120`, `0` drift-selected timings across every run):

| Method | Valid $n$ | GM vs heur | % `BEAM=4` | % `BEAM=16` | Wall (s) | % `BEAM=4` wall | Bad-cand rate | Paired Schedule-JEPA ratio [95% CI] / Wilcoxon $p$ |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `AxisGraphJEPA K=2` | 60 | **2.7221×** | **87.9%** | 78.6% | **49.07** | **2.6%** | **13.6%** | `2.1784×` `[1.6651, 2.9164]` vs `random_k2` (`p=6.8e-8`) |
| `random_k2` | 60 | 1.2496× | 39.7% | 33.1% | 84.31 | 3.5% | 75.6% | — |
| `AxisGraphJEPA K=4` | 60 | **3.0267×** | **98.2%** | 87.2% | **87.12** | **4.7%** | **12.7%** | `1.8189×` vs `random_k4` (`p=1.9e-7`); `1.7394×` vs `bo_k4` (`p=8.6e-9`) |
| `random_k4` | 60 | 1.6640× | 53.4% | 44.9% | 210.33 | 9.2% | 74.8% | — |
| `bo_k4` | 60 | 1.7400× | 57.4% | 49.3% | 279.54 | 11.9% | 66.9% | — |
| `AxisGraphJEPA K=8` | 60 | **3.2415×** | **105.4%** | **93.8%** | **127.64** | **6.7%** | **13.0%** | `1.6180×` vs `random_k8` (`p=2.2e-7`); `1.5239×` vs `bo_k8` (`p=2.7e-7`) |
| `random_k8` | 60 | 2.0033× | 61.9% | 54.7% | 390.68 | 16.3% | 73.1% | — |
| `bo_k8` | 60 | 2.1271× | 68.4% | 58.3% | 473.24 | 20.5% | 65.9% | — |

At every matched budget $K \in \{2, 4, 8\}$, `AxisGraphJEPA` achieves **1.52×–2.18× higher geomean speedup** ($p \le 2.7 \times 10^{-7}$ on all five contrasts), cuts bad-candidate rates from `65.9%–75.6%` to `12.7%–13.6%`, and completes in **1.72×–3.71× less total wall-clock time** at the same $K$ because bad schedules also compile and run slower.

![Equal-budget tinygrad & Triton baselines and 3-seed live SSL vs Scratch](figures/fig16_v31_baselines_and_ssl.png)

### 3.2 Higher-Budget `BEAM=16` Pareto Frontier

Against a higher-budget `tinygrad BEAM=16` reference harvested on RTX 5060 Ti (`56/60` valid within `300 s`/kernel; `3.522×` geomean on the `n=55` paired `BEAM=4 ∩ BEAM=16` intersection, `2,931.75 s` = `2.62×` `BEAM=4` wall), Zero-AST `AxisGraphJEPA` defines the low-wall Pareto frontier (`★` = non-dominated on `n=55`, `0` drift rejections):

| Method | GM vs heur | % `BEAM=16` | % `BEAM=4` | Wall (s) | % `BEAM=4` wall | Speedup vs `BEAM=4` / `BEAM=16` | Replay legal |
|---|---:|---:|---:|---:|---:|---:|---:|
| `axis_pure_zero_ast_k2` ★ | 1.891× | 53.68% | 62.25% | 18.84 | 1.68% | 59.39× / 155.60× | 52.2% |
| `axis_zero_ast_k1` ★ | 2.676× | 75.98% | 88.10% | 30.10 | 2.69% | 37.17× / 97.40× | 94.3% |
| `axis_zero_ast_sel_k2_k6` (uncal.) ★ | **2.935×** | 83.34% | **96.64%** | **32.84** | **2.93%** | **34.07× / 89.27×** | 94.3% |
| `axis_zero_ast_k4_cal` ★ | **3.094×** | 87.85% | **101.86%** | **60.07** | **5.37%** | **18.63× / 48.81×** | 94.3% |
| `axis_zero_ast_k8_cal` ★ | **3.335×** | **94.71%** | **109.82%** | **76.90** | **6.87%** | **14.55× / 38.12×** | 94.3% |
| `b2_hetero` (supervised 1×, v1 harness) | 2.977× | 84.54% | 98.03% | 203.49 | 18.19% | 5.50× / 14.41× | n/a |
| `v2b` (multi-step `JepaWorldModel`, v1) | 3.189× | 90.56% | 105.01% | 226.99 | 20.28% | 4.93× / 12.92× | n/a |
| `v22_jepa` (`Selective-JEPA_BEAM`, v1) ★ | 3.413× | 96.92% | 112.38% | 252.58 | 22.57% | 4.43× / 11.61× | n/a |
| `B2_AB2` (`supervised_ab2` `K=4`, v1) | 3.151× | 89.48% | 103.75% | 266.90 | 23.85% | 4.19× / 10.98× | n/a |
| `b2_ens5` (5× deep ensemble, v1) | 3.161× | 89.75% | 104.08% | 540.34 | 48.29% | 2.07× / 5.43× | n/a |
| `beam4` | 3.037× | 86.24% | 100.00% | 1118.99 | 100.00% | 1.00× / 2.62× | n/a |
| `beam16` ★ | 3.522× | 100.00% | 115.95% | 2931.75 | 262.00% | 0.38× / 1.00× | n/a |

`axis_zero_ast_k8_cal` reaches `94.71%` of `BEAM=16` (paired ratio `0.947×`, 95% CI `[0.882, 1.015]`, Wilcoxon `p=0.1403`) and statistically comparable speed to `BEAM=4` (`109.82%`, Wilcoxon `p=0.1801`; `K=4` `101.86%`, `p=0.4991`; `adaptive 2–6` `96.64%`, `p=0.8603`, ran `calibrated=False`) in `2.9–6.9%` of `BEAM=4` wall time (`14.6×–34.1×` faster than `BEAM=4`; `38.12×` faster than `BEAM=16` at `K=8`). Two methodological disclosures apply: (i) `method_wall_s` excludes `~39 s` of common kernel-unpickling `load_s` setup shared across the `n=55` Zero-AST runs (`~52 s` on `n=58`), and (ii) v1 baselines (`B2_AB2`, `b2_hetero`, `v2b`, `v22_jepa`, `b2_ens5`) used the serial-compile, 2-thread CPU `jepa_search.py` harness rather than the 8-worker parallel-compile GPU harness used by `AxisGraphJEPA`, `Random-K`, and `BO`; a matched 17-token `AxisSupervised` control has not yet been trained. The simultaneous stretch target of `≥95%` of `BEAM=16` at `≤5%` of `BEAM=4` wall is honestly **missed** (`−0.29 pp` speed, `+1.87 pp` wall).

![AxisGraphJEPA Zero-AST asymptotic Pareto frontier and whole-model cold start](figures/fig12_v3_asymptotic_pareto.png)

### 3.3 Whole-Model Cold-Start Collapse & PyTorch Roofline

Evaluating total time-to-$N$-steps $T(N) = T_{\text{cold}} + N \cdot t_{\text{step}}$ under `@TinyJit` on RTX 5060 Ti for a **6-layer Llama-style model** (`dim=512`, `hidden_dim=1536`, `n_heads=8`, `n_kv_heads=4`, `vocab_size=4096`, `max_context=256`, `T=64`) and `resnet18_train` (`B=16`, `HW=64`, `100` classes):

- **Warm CUDA daemon (`K=2`):** Cuts `llama_decode (bf16)` cold compile from `181.85 s` (`BEAM=4`), `84.90 s` (`JEPA_BEAM`), and `66.24 s` (cold `AxisGraphJEPA`) down to **`30.43 s`** warm-daemon cold (**`32.57 s` E2E cold-start** including `2.14 s` daemon init, vs. `16.79 s` for `torch.compile(default)` and `31.52 s` for `torch.compile(max-autotune)`) at **`0.567 ms/token`** (`1.719×` live stock; `K=1`: `29.78 s` / `31.93 s` E2E, `0.581 ms/token`), breaking even against stock `BEAM=0` (`4.60 s`, `0.975 ms/tok`) at **`63,323` (`~63k`) decode steps** (`77,953` steps vs. patched `BEAM=0`). On `resnet18_train (fp32)`, cold compile drops `1.85×` from `294.23 s` to **`158.98 s`** (`161.12 s` E2E) at **`16.710 ms/step`** (`3.070×` live stock), cutting break-even vs. stock `BEAM=0` from `8,184` to **`4,286` steps**. Neither workload met the `<20–25 s` stretch target (`t_jepa_search_s` is `21.68 s` / `110.84 s`, dominated by candidate compilation and hardware verification rather than neural rollout).
- **PyTorch roofline (`src/eval/pytorch_roofline_bench.py`, RTX 5060 Ti):** Patched tinygrad (`v21-r3-cap-guarded`, `BEAM=0`) beats PyTorch eager on `llama_decode` (**`1.777×`** bf16, **`1.418×`** fp32), but **trails `torch.compile` on all 8 workload×dtype items** (`llama_decode` bf16: `0.570×` vs `default`, `0.343×` vs `max-autotune`; `llama_prefill`: `0.471×` bf16 / `0.478×` fp32 vs eager) and trails cuDNN-backed PyTorch on fp32 convolution training (`resnet18_train` `0.143×`, `mnist_convnet_train` `0.193×` of eager). Across all seven valid `llama_decode (bf16)` regimes, global-minimum $T(N)$ belongs to patched tinygrad `BEAM=0` (`4.44 s`, `0.901 ms/tok`) for $N \in [0, 31{,}533]$, `torch.compile(default)` for $N \in [31{,}534, 72{,}669]$, and `torch.compile(max-autotune)` for $N \ge 72{,}670$.

![PyTorch/tinygrad roofline and whole-model cold-start crossover](figures/fig10_v22_roofline_and_crossover.png)

---

## 4. Cross-GPU & Cross-Vendor Transfer

### 4.1 Zero-Shot Single-Source Transfer (`sm_120` → 5 Target Architectures)

All weights in this section are trained **exclusively on RTX 5060 Ti (`sm_120`)** with zero target-GPU training rows:

1. **`AxisGraphJEPA` Zero-AST transfer to Hopper & Ada (`0` drift-selected timings; `60/60` valid):**

| Target GPU | Method | `BEAM=4` pairs | GM vs heur | % `BEAM=4` | Wall (s) | % `BEAM=4` wall | Bad-cand rate | GPU latent |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **H100 SXM5** (`sm_90`) | `axis_zero_ast_k2` | 58 | 2.494× | 82.51% | 90.55 | 6.41% | 11.0% | 27.9 ms |
| **H100 SXM5** (`sm_90`) | `axis_zero_ast_sel_k2_k6` | 58 | 2.572× | 85.22% | 101.34 | 6.61% | **10.6%** | 27.7 ms |
| **H100 SXM5** (`sm_90`) | `axis_zero_ast_k4_cal` | 58 | **2.820×** | **93.58%** | 142.63 | **10.20%** | 11.9% | 26.6 ms |
| **H100 SXM5** (`sm_90`) | `axis_zero_ast_k8_cal` | 58 | **2.998×** | **99.27%** | 231.34 | **16.49%** | 14.0% | 29.2 ms |
| **RTX 4090** (`sm_89`) | `axis_zero_ast_k2` | 55 | 2.560× | **93.81%** | 113.53 | **7.12%** | 14.4% | 36.5 ms |
| **RTX 4090** (`sm_89`) | `axis_zero_ast_sel_k2_k6` | 55 | 2.673× | **98.21%** | 143.43 | **8.73%** | **12.0%** | 35.0 ms |
| **RTX 4090** (`sm_89`) | `axis_zero_ast_k4_cal` | 55 | **2.858×** | **104.99%** | 218.06 | **13.17%** | 12.7% | 34.2 ms |

On Colab A100 (`sm_80`, `21/60` strict-valid `BEAM=4` pairs due to baseline DVFS) and Colab L4 (`sm_89`, `46–47/60` drift-free valid method kernels), `axis_zero_ast_sel_k2_k6` transfers at `2.598×` (`99.4%` on `21/60` pairs, `6.4%` wall) and `2.036×` (`102.6%` on `46/60` pairs, `3.6%` valid-46 wall).

![Cross-GPU AxisGraphJEPA transfer and whole-model cold-start collapse](figures/fig14_v3_p2_cross_gpu_and_coldstart.png)

2. **`JepaWorldModel` vs Matched Supervised `B2_AB2` (`K=4`, calibrated):**

| Target GPU | $n$ | `JEPA_enc` GM | `B2_AB2` GM | Ratio (`p_wilc`) | Wall % (`JEPA` vs `B2`) | Bad-cand (`<1.0×` or invalid) |
|---|---:|---:|---:|---|---:|---|
| RTX 5060 Ti (`sm_120`, source) | 60 | **3.438×** | 3.297× | 1.043× (`0.411`, n.s.) | **12.3%** vs 16.7% | 14.7% vs 16.8% |
| Colab A100 (`sm_80`, strict) | 60 | **2.764×** | 2.232× | **1.239×** (`8.66e-5`) | **19.8%** vs 29.7% | **14.7%** vs 27.7% |
| Colab A100 (`sm_80`, drift-stripped) | 60 | **3.200×** | 2.874× | **1.114×** (`0.012`) | **19.6%** (n=59, `100.9%` B4) | — |
| Colab L4 (`sm_89`, strict) | 60 | **2.626×** | 2.246× | **1.169×** (`0.0014`) | **15.1%** vs 21.8% | **13.0%** vs 16.3% |
| Apple M1 Max (`Apple7`, `METAL`) | 40 | **2.035×** | 1.727× | 1.178× (`p_boot=0.0402`; `p_wil=0.3461` n.s.) | — | 38/160 vs 55/160 (`<0.9×`) |

Mechanistically, `B2_AB2` overfits source-GPU depth-6 upcasts (`1.67×` more depth-6 picks on A100, pushing its `<1.0×` bad-candidate rate from `16.8% → 27.7%`), whereas Schedule-JEPA's bad-candidate rate stays invariant across all three CUDA architectures (`14.7% → 13.0% → 14.7%`). In multi-GPU `gpu_spec`-conditioned LOGO (`112,011` rows across `sm_120`/`sm_80`/`sm_89`, `36/36` runs, `4/4` folds), in-hull interpolation (`sm_120+sm_80 → sm_89`) cuts `JEPA_SSL` double-OOD regret by `−8.0%` (`0.0663 → 0.0610`, parity with `B2_AB2` `0.0592`), whereas out-of-hull extrapolation (`sm_120+sm_89 → sm_80`, where training bandwidth moves opposite `448 → 300 GB/s` vs `1,555 GB/s`) hurts all methods relative to 1-GPU training, though `JEPA_SSL` (`0.2410 ± 0.0374`) and `JEPA_scratch` (`0.2353 ± 0.0552`) still beat `B2_AB2` (`0.3063 ± 0.1339`, `p_wil=4.45e-5`, `3.6×` lower seed std).

![Cross-GPU and cross-vendor transfer](figures/fig1_cross_gpu_transfer.png)

### 4.2 Isolated PyTorch / Triton-JEPA Across 4 GPUs & 2 Vendors

To test generality beyond tinygrad, we harvested **13,195** valid Triton tile configurations across 8 kernel families (`96` kernels/GPU, `36` configs/kernel, frozen `splits_sha256: af29fe366d35`) plus `216` `torch.compile` OOD baseline rows across **RTX 5060 Ti** (`3,374` Triton + `72` compile, `0` drift), **H100 SXM5** (`3,440 + 72`, `0` drift), **RTX 4090** (`3,374 + 72`, `0` drift), and **AMD Instinct MI350X `gfx950` CDNA 4** (`3,007/3,456` ROCm 7.2 Triton-only, `206` drift).

- **Equal-budget live autotuning & closed-loop adaptive 2-shot (RTX 5060 Ti, `n=36` OOD, exact 36-config pool):** Timing 2 anchors and updating residuals dynamically re-ranked remaining trials on `33/36` (`91.7%`) kernels at `K=4` (`36/36` at `K=8`):
  - `JEPA.k4.adaptive2shot`: **`97.2%`** mean oracle (`98.7%` median, `30.771 s` = **`10.81×`** faster than `332.680 s` exhaustive) — significantly beats equal-budget `random.k4` (`92.1%`, `+5.07 pp`, `p=0.0005`) and `bo.k4` (`93.0%`, `+4.14 pp`, `p=0.0046`, running `1.76×` faster than `bo.k4`'s `54.081 s`).
  - `JEPA.k8.adaptive2shot`: **`98.9%`** mean oracle (`99.7%` median, `61.746 s` = `5.39×` faster) — beats `bo.k8` (`95.2%`, `+3.62 pp`, `p=0.0021`) and `random.k8` (`95.4%`, `+3.50 pp`, `p=0.0059`).
  - Adaptive vs fixed-order `JEPA.k4.2shot` delta is `+0.60 pp` (`97.2%` vs `96.6%`, `p=0.104`, modest in-domain where `0shot` already hits `96.7%`).
- **Single-source live transfer (`RTX 5060 Ti` weights → unseen `H100` & `RTX 4090`, `n=36` OOD) and selective-threshold disclosure:** Under the large bandwidth/SMEM shift to H100 (`7.5×` BW, `2.28×` SMEM), `TritonJEPA` achieves the highest observed means at equal budgets (`JEPA.k4.0shot` `80.37%` in `61.86 s` = `9.80×` faster vs `SupervisedMLP.k4` `76.83%`, `LGBM.k4` `72.60%`, `HeteroNLL.k4` `71.88%`, `p=0.098–0.286`, n.s.). **Selective-budget caveat:** In these v3 Phase 2 cloud runs, the legacy `q=0.90` threshold (`scale["threshold"]`, fit on `train` rows rather than `val`) saturated at **`36/36` `K=8` escalations** for all three selective policies (`JEPA.selective.0shot`, `JEPA.selective.2shot`, and `TritonHeteroNLL.selective`) on both H100 and RTX 4090 (by contrast, local RTX 5060 Ti v3.1 used a `val`-calibrated threshold and escalated `0/36`, staying at `K=4`). Comparing equal-budget `K=8` selective runs on H100, `JEPA.selective.2shot` (`86.61%`, `117.37 s`) vs. `HeteroNLL.selective` (`84.11%`, `144.84 s`) is not statistically significant (`p=0.470`); we do not claim significance against `K=4` baselines from an unequal `K=8` budget. On nearby consumer RTX 4090 (same `100 KB` SMEM tier), `JEPA.selective.0shot` hits `95.86%` (`K=8`) while `SupervisedMLP.k4` (`96.77%`) and `HeteroNLL.selective` (`97.14%`) stay strong.
- **4-GPU / 2-Vendor Leave-One-GPU-Out (LOGO, `test_ood`, 3 seeds `s42–s44`, mean ± pop. SD):**

| Held-out GPU (OOD shapes retained) | `TritonJEPA` @4 / @8 | `SupervisedMLP` @4 / @8 | `HeteroNLL` @4 / @8 | `LightGBM` @4 / @8 | Best AURC ↓ |
|---|---:|---:|---:|---:|---|
| **RTX 5060 Ti** (`sm_120`, 36/36) | **92.97 ± 1.67%** / **97.10%** | 88.69 ± 2.65% / 94.81% | 91.81 ± 2.90% / 96.10% | 92.86% / 94.78% | `HeteroNLL` (0.166) |
| **H100 SXM5** (`sm_90`, 36/36) | **80.75 ± 3.49%** / 88.84% | 78.00 ± 1.87% / **89.33%** | 79.02 ± 3.55% / 88.16% | 74.95% / 83.48% | `LightGBM` (0.259) |
| **RTX 4090** (`sm_89`, 36/36) | 96.68 ± 0.89% / 98.63% | **97.55 ± 0.32%** / **98.94%** | 97.43 ± 0.19% / 98.68% | 96.16% / 98.38% | `HeteroNLL` (0.199) |
| **AMD MI350X** (`gfx950`, 31/36★) | 87.71 ± 0.94% / 92.41% | 89.17 ± 1.30% / 91.58% | **90.23 ± 1.37%** / **92.83%** | 86.47% / 90.91% | `HeteroNLL` (0.191) |
| **Macro (unequal: 36/36/36/31)** | 89.53 ± 0.92% / **94.24 ± 0.48%** | 88.36 ± 0.27% / 93.67 ± 0.58% | **89.62 ± 1.43%** / 93.94 ± 0.61% | 87.61% / 91.89% | **`HeteroNLL` (0.209)** |

★ Coverage disclosure: `amd_mi350x` retains `31/36` OOD shapes and `1,057/1,296` rankable candidates (`1,017` valid timings + `40` invalid shared-memory OOM configs; `13/36` complete 36-config sweeps) after excluding `206` clock-drift and missing-default rows. For single-step (`H=1`) multi-GPU config ranking, `TritonHeteroNLL` yields stronger uncertainty calibration (`AURC 0.209` vs `0.287`) and higher AMD `@4` (`90.23%` vs `87.71%`), whereas `TritonJEPA` ranks `#1` on held-out H100 (`80.75%`), RTX 5060 Ti (`92.97%`), and macro `@8` (`94.24%`).

![Isolated PyTorch/Triton-JEPA live autotuning and 4-GPU/2-vendor LOGO transfer](figures/fig15_v3_p2_triton_jepa_transfer.png)

---

## 5. Causal, SSL & Epistemic Uncertainty Ablations

### 5.1 Causal Isolation (`SIGReg × P_φ × InvDyn`, Same-Session 3-Seed Replication)

To isolate which training component causes cross-GPU safety and speedup gains, we trained all 5 factorial cells across 3 seeds (`s42–s44`) under identical hyperparameters (`40` epochs, $\lambda_{\text{sig}}=0.015$, $\lambda_{\text{inv}}=0.15$, `89,986` `sm_120`-only rows) and ran all `15` checkpoints inside **one contiguous Colab session per GPU** (`180` matched `(seed, kernel)` pairs/cell):

| Cell | SIGReg | $P_\phi$ | InvDyn | L4 GM (3 seeds) | L4 bad rate | A100 GM (3 seeds) | A100 bad rate |
|---|:-:|:-:|:-:|---:|---:|---:|---:|
| `b2_scratch` | ✗ | ✗ | ✗ | 2.218 ± 0.111× | 18.8% | 2.400 ± 0.227× | 22.7% |
| `b2_sigreg` | ✓ | ✗ | ✗ | 2.417 ± 0.041× | 17.4% | 2.468 ± 0.178× | 21.1% |
| `jepa_noinvdyn` | ✓ | ✓ | ✗ | **2.506 ± 0.037×** | 14.5% | **2.590 ± 0.088×** | 18.0% |
| `jepa_nosigreg` | ✗ | ✓ | ✓ | 2.392 ± 0.056× | 14.4% | 2.447 ± 0.088× | **15.4%** |
| `jepa_scratch` (Full JEPA) | ✓ | ✓ | ✓ | 2.439 ± 0.048× | **14.2%** | 2.555 ± 0.207× | 18.8% |

**Key scientific conclusion (revising an earlier single-seed, cross-session finding):**
- **Replicated (bundled multi-step JEPA recipe vs. single-step `B2_scratch`):** All three JEPA world-model cells reduce pooled bad-candidate rates vs. `b2_scratch` on both GPUs (`−4.3` to `−4.6 pp` on L4; `−3.9` to `−7.3 pp` on A100), and all three beat `b2_scratch` on L4 speedup (`1.100×` Full JEPA `p=0.0011`, `1.131×` `JEPA−InvDyn` `p=0.0125`, `1.079×` `JEPA−SIGReg` `p=0.0143`). After stripping `clock_drift>3%` candidates (`19.9%` L4, `24.6%` A100), bad-rate reductions persist directionally on both GPUs (L4 `12.3% → 7.7%–9.0%`, complete-pair Wilcoxon `p=0.089–0.516`, pooled Fisher `p=0.013` for Full JEPA; A100 `22.4% → 15.5%–17.4%`, complete-pair Wilcoxon `p=0.022 / 0.029 / 0.0024`). **Attribution & clustering disclosures:** (i) The L4/A100 advantage over `B2_scratch` is attributable to the **bundled multi-step JEPA training recipe** (`P_φ` + `max_h=4` chain training + `λ_step_delta=0.5` in `phase2_jepa_ablation2.toml`) relative to single-step `B2_AB2` (`max_h=1`, `root_g0_for_h1=True`), rather than `SIGReg`, `InvDyn`, or `P_φ` isolated from multi-step chain supervision; (ii) the pooled `180`-pair tests (`3 seeds × 60 kernels`) cluster 3 seeds over the same `n=60` kernels, so the effective independent kernel sample size is bounded by `n=60` and should be read alongside the per-seed means ± SD above.
- **Not replicated / revised:** Earlier single-seed cross-session runs attributed a `1.171×` (L4, `p=0.033`) / `1.191×` (A100, `p=0.012`) live gain to SIGReg inside JEPA. In the controlled same-session 3-seed replication, Full JEPA vs `JEPA−SIGReg` is **not significant** (`1.019×`, `p=0.934` L4; `1.042×`, `p=0.714` A100), nor is `B2+SIGReg` vs `B2_scratch` (`p=0.321` / `0.509`) or A100 speedup vs B2 (`1.065×`, `p=0.139`). Moreover, on `v2.1` offline representation diagnostics, adding SIGReg to `B2` inflates effective rank (`52.4 → 138.8`), whereas inside joint-trained JEPA **`JEPA_noSIGReg` actually has higher raw effective rank (`64.3`) than Full JEPA (`53.5`)** (`JEPA_noInvDyn`: `54.6`) while Full JEPA retains better live transfer—indicating that SIGReg enforces isotropic Gaussian marginal geometry (preventing collapse during pure-SSL pretraining, `140.5/256` on unlabeled traces) rather than monotonically maximizing raw effective rank under supervised joint training.

![Same-session 3-seed causal replication and 1x cheap uncertainty baselines](figures/fig9_v22_h1_3seed_and_cheap_uncertainty.png)

### 5.2 Compile-Free Self-Supervised Pretraining (SSL vs Scratch)

Because tinygrad's `Scheduler` runs deterministically on CPU without compiling CUDA kernels, Schedule-JEPA can pretrain on hundreds of thousands of zero-label AST transitions:

- **`AxisGraphJEPA` SSL corpus (`746,718` `H=1..8` transitions, `2,372` train+pretrain kernels, `0` val/test/virgin overlap):**
  - *Offline (`s42–s44` mean ± pop. SD):* Pure SSL lifts `ssl_val` legal-action policy AUROC from `0.4995 ± 0.0228` to **`0.9948 ± 0.0001`**, cuts `H=8` open-loop token MSE **`4.27×`** (`0.2770 ± 0.0136 → 0.0649 ± 0.0001`), sharpens `test_ood` divergence AURC (`0.4048 → 0.3788`), and lifts InvDyn axis accuracy (`0.9266 → 0.9486`).
  - *Matched 3-seed live (`n=60` OOD × 3 seeds = `180` pairs/arm, `K=4 cal`, RTX 5060 Ti, `0` drift):* `SSL` achieves **`2.9969× ± 0.0280×`** (`97.6%` `BEAM=4`, **`92.0% ± 0.3%`** replay legality, `15.8%` bad-cand) vs `Scratch` **`2.8561× ± 0.0399×`** (`93.0%` `BEAM=4`, `74.9% ± 0.3%` replay legality, `17.5%` bad-cand). Every SSL seed exceeds every Scratch seed (`+4.94%` geomean ratio `1.0494×`, `+17.2 pp` legality), though the pooled 180-pair per-kernel test (3 seeds clustered on `n=60` kernels) spans 1 (`95% CI [0.9979, 1.1054]`, Wilcoxon `p=0.245`).
  - **Policy-supervision confound disclosure:** Because `data/traces.lance` does not store `legal_replays_json` (present only in `v3_ssl_traces.lance`) and the `scratch` runs did not pass `--legal-lance`, the legal-action policy head $\pi_\psi$ received **zero supervised policy gradients** during scratch training (leaving scratch policy AUROC at chance, `0.4995`). Accordingly, the SSL-vs-Scratch replay legality and live speedup gap measures the **joint effect of SSL pretraining plus enumerated legal-action policy supervision**, not pure latent representation pretraining alone.
- **`JepaWorldModel` sample-efficiency sweep (`368,600` unlabeled transitions, `eff_rank 140.5/256`, `InvDyn 97.7%`, 3 seeds × `10%/25%/100%` labels + one-shot virgin `vit`/`mamba_ssm`):** At `10%` labels (`114` kernels), `JEPA_SSL_finetune` reduces median regret vs `B2_AB2_scratch` by `+3.1%` (`dev_ood`) and `+6.0%` (`virgin_ood`), with per-kernel CIs spanning 0 (`p_wilc=0.924 / 0.783`); at `100%` same-GPU labels, `B2_AB2_scratch` wins offline MSE regret (`0.1282` dev-OOD, `0.0729` virgin) while `JEPA_SSL_finetune` leads dev-OOD Spearman (`0.7326` vs `0.7124`).

![AxisGraphJEPA SSL vs scratch ablation and PyTorch/Triton pilot](figures/fig13_v3_axis_ablation_and_triton.png)

### 5.3 Epistemic Latent Divergence, Selective Search & Deep Horizons

Because compiler transitions $(G_t, a_t) \mapsto G_{t+1}$ are deterministic, rollout divergence $\|P_\phi^H(E(G_0), a_{1..H}) - E(G_H)\|_2$ is a **1× epistemic mismatch signal** requiring no ensemble or decoder:

| Uncertainty signal (AURC ↓) | Cost | `val` (`n=198`) | `test_ood` (`n=881`) | One-shot `virgin_ood` (`n=240`) |
|---|---:|---:|---:|---:|
| **1× JEPA divergence** (`div[jepa_ab2]`) | 1× | **0.0494** | 0.0871 (`−46.2%` vs random) | 0.0638 (`−29.5%`) |
| 1× `HeteroNLL` $\sigma$ (3 seeds) | 1× | 0.0639 ± 0.0063 | 0.0970 ± 0.0045 | 0.0641 ± 0.0030 |
| 1× `Mahalanobis` (3 seeds) | 1× | 0.0697 ± 0.0067 | 0.0901 ± 0.0035 | 0.0709 ± 0.0039 |
| 1× `valid_entropy` (3 seeds) | 1× | 0.0741 ± 0.0122 | 0.1233 ± 0.0101 | 0.0773 ± 0.0100 |
| 10× MC-Dropout std (3 seeds) | 10× | 0.0629 ± 0.0034 | 0.0902 ± 0.0035 | 0.0689 ± 0.0055 |
| 5× Deep ensemble std | 5× | 0.0579 | **0.0763** | **0.0586** |

- **Routing vs reranking:** Deferring the top-20% highest-divergence kernels to `BEAM=4` removes `42.2%` of OOD regret (`p_boot=0.0004`; `−25.8%` AURC even on a 100%-frozen SSL probe). Conversely, per-candidate pessimistic reranking (`score − β·z(div)`) is an **honest null** because deeper high-speedup schedules also accumulate larger divergence ($\text{Spearman}(\text{div}, \text{oracle\_best}) = +0.359$).
- **Live selective search & horizon calibration:** Normalizing divergence per step (`div/H`) eliminates `H=6` vs `H≤4` threshold mismatch, cutting `escalate_beam4` escalations from `33/60` (`73.8%` wall, `3.286×`) to **`5/60`** (`20.3%` wall, **`3.448×`**). In live `expand_k` (`K: 4→8`, q0.90, RTX 5060 Ti), 1× `Selective-JEPA_BEAM` reaches **`3.538×`** (`17.6%` wall; same-session replication **`3.512×`** in `341.9 s`), beating 1× `HeteroNLL` (`3.134×` in `283.4 s`, paired `1.128×`, `p=0.0151`) and 1× `Mahalanobis` (`3.172×` in `444.1 s`, `1.104×`, `p=0.0842`), while strictly Pareto-dominating all `B2_AB2` configs on RTX 5060 Ti, L4, and A100 and beating the 5× Deep Ensemble (`3.104–3.222×` at `31–33%` wall). `Selective-JEPA` does **not** strictly Pareto-dominate `HeteroNLL`, which finishes faster.
- **Deep-horizon open-loop planning (`beam=16, H=8`, `n=60`):** Multi-step `GraphJEPA-V2-MultiStep` latent rollout cuts neural inference **`71.83×`** (`389.78 s → 5.43 s`) and total wall time **`3.00×`** (`834.2 s → 278.0 s`) at equivalent selected-kernel speed (`3.126×` vs `3.075×`, 95% CI `[0.918, 1.126]`), proving an efficiency win (which motivated `AxisGraphJEPA` Zero-AST) rather than higher kernel quality.

![Epistemic uncertainty and live Selective-JEPA Pareto frontier](figures/fig3_selective_jepa_pareto.png)

---

## 6. Tier 2: Gated Compiler RSI & Closed-Loop Compounding

Mining `train+val` traces where search outperforms stock `heuristic.py` yielded three iterative compiler-RSI rounds, refactored into three atomic single-commit branches on pinned `tinygrad-target` (`d9597fdd7bdf`, zero ML deps, zero `getenv` knobs, touching only `tinygrad/codegen/opt/heuristic.py`):

| Branch (`tinygrad-target`) | Diff | Mechanism |
|---|---:|---|
| **`rsi/pr1-coalesced-group-reduce`** (`3ec15738e`) | `+20/−6` | Groups long, unit-stride reductions (`64`/`16`/divisor threads) for medium outputs (`≤32,768`) with an outer-product guard preserving 2D GEMM register tiling; small outputs with long reduces bypass `MATVEC`. No TC or dtype change. See [`upstream-pr1-coalesced-group-reduce.md`](upstream-pr1-coalesced-group-reduce.md). |
| **`rsi/pr2-tc-multi-reduce`** (`3fe15f3fa`) | `+8/−3` | Enables `TC_OPT=0` tensor cores for multi-reduce kernels (convs, batched $K$, fused SwiGLU) when `≥32` globals remain, gated on capability predicate `any(prod(tc.dims) >= 1024 for tc in k.ren.tensor_cores)`. |
| **`rsi/pr3-tc-padded-fallback`** (`a4cbd17ca`) | `+9/−3` | Retries `TC_OPT=2` (zero-padded, identical accumulate dtype) on non-multiple single-reduce shapes when `≥32` globals remain, under the same capability predicate. |
| **`rsi/v21-r3-cap-guarded`** (`fac723252`) | **`+31/−11`** | Composition of PR1 + PR2 + PR3. Capability predicate evaluates `True` on CUDA `sm_75..sm_120`, PTX, and AMD/HIP, and `False` on Apple7/Apple9 Metal and `sm_70` (preventing the `0.37×` Apple7 f32-TC conv regression found in Round 2). |

### 6.1 Cross-Architecture Verification & Widened-`fp64` Reference Audit

Standalone patch files for all four commits live in [`patches/`](../patches/README.md) (`0001-coalesced-group-reduce.patch`, `0002-multi-reduce-tensor-cores.patch`, `0003-padded-tensor-core-fallback.patch`, `combined-capability-guarded.patch`).

- **Full 881-kernel held-out OOD (`verify_patch.py`, `--no-short-circuit`, RTX 5060 Ti):**
  - Atomic `rsi/pr1-coalesced-group-reduce` (**experimental upstream candidate, blocked on T4 fp16 ResNet-18 seed-0 failure**): **`1.1426×`** `[1.1079, 1.1810]` per-kernel geomean, **`1.0012×` (`1.001×`) time-weighted**, and **`1.0003×` median** over `876/881` valid kernels (`p=7.71e-14`; `164` changed schedules: `2.036×` geomean / `2.565×` time-weighted, worst changed `0.8896×`). Introduces **`0` new numerical failures** (the 5 failures are pre-existing stock-master failures; strict gate remains `patch_accepted=false`). Applies cleanly (`0` conflicts, `0` new `test/null` failures) to upstream `tinygrad/master` `a220bd365d99`.
  - Combined `rsi/v21-r3-cap-guarded`: **`1.7457×`** `[1.6192, 1.8937]` per-kernel geomean (`1.691×` time-weighted, `1.0028×` median) over `866/881` valid kernels (`p=1.5e-37`; `35.3%` faster, `3.3%` slower, worst changed `0.8904×`; `0.8948×` in the earlier `v2-r3-metal-safe` run). Automated gate stays **fail-closed (`patch_accepted=false`)** due to `15/881` invalids (`10` patched-TC 5-seed `noopt` exceptions + `5` pre-existing stock failures).
- **Widened-`fp64` CUDA reference audit (`tc_fp64_check.py`):** All **`15/15`** invalid-881 kernels and **`70/70`** total audited TC schedules (`54` unique kernels) are rated `benign_rounding` — strictly closer to widened `fp64` than scalar `noopt`, with **`0` suspected bugs under widened-`fp64` reference audit**.
- **Cross-architecture & cloud verification (zero-ML-deps):**
  - *Cloud OOD (`n=60` stock-paired, upstream smoke `PASS`):* **H100 SXM5**: PR1 **`1.125×`** (`max 37.29×`), combined **`1.527×`** (`max 74.34×`). **RTX 4090**: PR1 **`1.127×`** (`max 9.88×`), combined **`1.589×`** (`max 81.69×`).
  - *Whole-block `@TinyJit` E2E (`rsi/v2-r3-metal-safe`, byte-identical CUDA schedules):* RTX 5060 Ti **`1.475×`** (`10/10`, Whisper bf16 `4.602×`, ResNet `2.754×`, Llama `1.905×`), A100 **`1.306×`** (`10/10`, upstream tests `462/471 = master`), L4 **`1.263×`** (`9/10`, upstream tests `472/481 = master`), `DEV=CUDA:PTX` `1.009×` (`10/10`), Apple M1 Max `DEV=METAL` **`1.0009×`** (`15/15`, `0` regressions, upstream tests `442/449 = master`).
  - *Real full models (`@TinyJit`, `BEAM=0`, RTX 5060 Ti):* PR1 achieves **`1.041×`** geomean (`8/8` valid), speeding up 6-layer Llama-style (`dim=512, ctx=256`) decode **`1.089×`** bf16 (`0.968 → 0.889 ms`) / **`1.074×`** fp32 (`1.174 → 1.094 ms`) and `mnist_convnet_train` `1.119×` bf16 / `1.057×` fp32 (`llama_prefill` neutral `0.999×`); combined reaches **`1.035×`** across `6/8` strict-valid rows (bf16 training rows `1.448×` ResNet-18 and `2.241×` MNIST pass bf16 weight `allclose` but are excluded from geomeans for `0.17–0.67%` f32-loss diff vs strict `0.1%` rtol). On Colab T4 (`sm_75`), PR1's outer-product guard repaired fp32 `llama_prefill` from `0.192× → 0.981×`, and upstream tests matched master (`447/455`, `0` new failures).

### 6.2 Second-Order Closed-Loop RSI Closure

Evaluating the Round-3 compiler patch together with **unretrained** Tier-1 search on RTX 5060 Ti (`n=60` OOD):

| Configuration | GM vs stock `heuristic.py` | Wall % of `BEAM=4` | Note |
|---|---:|---:|---|
| Stock `heuristic.py` (`BEAM=0`) | 1.000× | 0.0% | Baseline |
| **Round-3 `v21-r3-cap-guarded` (`BEAM=0`)** | **1.630×** | **0.0%** | Absorbs **43.8%** of numerics-valid stock `BEAM=4` log-speedup |
| Stock `BEAM=4` (numerics-valid, `n=58`) | 3.051× | 100.0% | All 60 rows incl. 2 invalid: `3.349×` |
| `JEPA_AB2 K=4` atop stock | 3.438× | 12.3% | Tier 1 alone (`Selective-JEPA` on stock: `3.538×`) |
| Round-3 + `B2_AB2 K=4` (unretrained) | 3.489× | 14.5% | `2.142×` over Round-3 |
| Round-3 + `JEPA_AB2 K=4` (unretrained) | 3.558× | 11.4% | `2.183×` over Round-3 |
| **Round-3 + `Selective-JEPA` `expand_k` q0.90** | **3.628×** | **16.2%** | `2.227×` over Round-3 (`+2.5%` above stock `Selective-JEPA` `3.538×`) |

*Non-multiplicative telescoping note:* The product `1.630× × 2.227× ≈ 3.63×` decomposes a single round into its zero-search compiler baseline (`1.630×` vs. stock) and the remaining search residual (`2.227×` vs. Round-3); gains do **not** telescope multiplicatively across rounds above the Tier-1 ceiling (`3.538×` on stock → `3.628×` atop Round-3 is `+2.5%`). The practical RSI payoff is permanently shifting `43.8%` of valid `BEAM=4` log-speedup into zero-search `BEAM=0` code (`1.000× → 1.630×`) while preserving headroom for unretrained Tier-1 search.

![Real-model atomic PRs and 2nd-order RSI compounding](figures/fig8_real_model_e2e_and_rsi_closure.png)

---

## 7. Honest Limitations, Nulls & Scope Boundaries

1. **Same-GPU offline regression parity (Gate 2 `PIVOT`):** On `sm_120`, Schedule-JEPA does not beat matched supervised `B2_AB2` on offline `test_ood` regret (`0.0902` val-selected / `0.0872` `encoder_score` vs `0.0842` `B2_AB2`, `p_wilc=0.632`; 3-seed median `H=4` `0.1496` vs `0.1282`, `p=1.1e-4`), nor is the live `sm_120` `K=4` speedup gap significant (`3.438×` vs `3.297×`, `p=0.411`). JEPA's advantages are live search efficiency vs black-box tuners, cross-GPU bad-candidate safety, and 1× epistemic routing.
2. **SIGReg live attribution revised & training-recipe confound:** Same-session 3-seed replication (`180` pairs/cell, clustered over `n=60` kernels) shows Full JEPA vs `JEPA−SIGReg` is non-significant (`1.019×`, `p=0.934` L4; `1.042×`, `p=0.714` A100), revising an earlier single-seed cross-session claim; `JEPA_noSIGReg` also has higher offline effective rank (`64.3`) than Full JEPA (`53.5`). On A100, Full JEPA's speedup contrast vs `B2_scratch` is also n.s. (`1.065×`, `p=0.139`); the replicated L4/A100 safety gain reflects the bundled multi-step JEPA training recipe (`P_φ` + `max_h=4` + `λ_step_delta=0.5`) vs. single-step `B2_AB2`, not `SIGReg` or `InvDyn` in isolation.
3. **Open-loop rollout & uncertainty boundaries:** Offline open-loop `latent_rollout` trails `encoder_score` at $H \ge 3$. Per-candidate pessimistic reranking (`score − β·z(div)`) is a null result. In 1× uncertainty sweeps, JEPA divergence beats every 1×/10× family mean on all splits, but margins are thin (individual supervised seeds beat JEPA on `test_ood`/virgin; 5× ensemble stays lower on OOD), and live `HeteroNLL` finishes faster than `Selective-JEPA`. On single-step multi-GPU Triton LOGO, `TritonHeteroNLL` achieves better macro AURC (`0.209` vs `0.287`).
4. **Compiler scope & PyTorch roofline gap:** Tier 2 optimizes single post-range kernels only (no cross-kernel fusion or FlashAttention algebraic rewrites). Tinygrad trails `torch.compile` on all 8 steady-state roofline items and trails cuDNN `5–7×` on fp32 conv training. Under `DEV=CUDA:PTX`, the combined patch is ~neutral (`1.009×`).
5. **Fail-closed Tier 2 gates & T4 unresolved items:** `verify_patch.py` reports `patch_accepted=false` on both PR1 (`5/881` pre-existing stock invalids; `1.1426×` per-kernel geomean vs. `1.0012×` time-weighted / `1.0003×` median; worst changed `0.8896×`) and combined `v21-r3-cap-guarded` (`15/881` invalids, all `fp64`-benign; worst changed `0.8904×`); human adjudication is required. On Colab T4, combined `llama_decode` fp16 measured `0.850×` (PR1 solo `1.015×` drift-rejected) despite identical `DEV=NULL` traced schedules and replay key multisets across 6/6 configs, and T4 fp16 ResNet-18 seed 0 failed `allclose` on PR1 (unresolved; blocks upstream submission until reproduced).
6. **Hardware, DVFS & cloud coverage disclosures:** Colab runs with `persistence_mode=Disabled` (`38/60` A100 `BEAM=4` rows drift-flagged; L4 3-seed session ran at `82–86 °C` in `s43–s44`; T4 per-kernel `jepa_search` halted at `17/60` with `16/17` drift-flagged). Cloud Vast.ai/Runpod containers used `allow_no_persist=True` while enforcing `>3%` drift rejection (`0` drift-selected across all 8 Zero-AST runs; audited total spend `$20.24` across `9/9` destroyed receipts). Apple M1 Max lacks non-root clock/temp telemetry (`7.13%` median CV, `20` kernels skipped with `EMFILE`). AMD MI350X (`gfx950`) completed ROCm Triton harvest (`31/36` LOGO shapes retained) and `DEV=AMD` smoke, while live MI350X autotuner and `DEV=AMD` Zero-AST did not finish within the cloud budget cap.

---

## 8. Publication Figure Index

All 17 SVGs and PNGs in [`figures/`](figures/) are verified with `0` text overlaps (including rotated labels) and `nonfinite: false` in [`figures/figures_manifest.json`](figures/figures_manifest.json):

| Fig | File | Content |
|---:|---|---|
| 0 | [`fig0_overview.png`](figures/fig0_overview.png) | Plain-English overview: search speed vs. wall-time Pareto (`n=55` paired OOD, incl. `B2_AB2`) & zero-shot cross-GPU search transfer (`BEAM=4`-valid cohort: RTX 5060 Ti `n=58`, RTX 4090 `n=55`, H100 SXM5 `n=58`) |
| 1 | [`fig1_cross_gpu_transfer.png`](figures/fig1_cross_gpu_transfer.png) | Cross-GPU & cross-vendor transfer (RTX 5060 Ti, L4, A100, M1 Max) |
| 2 | [`fig2_track_c_sample_efficiency.png`](figures/fig2_track_c_sample_efficiency.png) | 3-seed SSL sample-efficiency curve (`10%/25%/100%`) & virgin OOD |
| 3 | [`fig3_selective_jepa_pareto.png`](figures/fig3_selective_jepa_pareto.png) | Epistemic risk–coverage curve & live Selective-JEPA Pareto fronts |
| 4 | [`fig4_multistep_and_logo.png`](figures/fig4_multistep_and_logo.png) | Multi-step latent planning & 4-fold `gpu_spec` LOGO matrix |
| 5 | [`fig5_tier2_rsi_compounding.png`](figures/fig5_tier2_rsi_compounding.png) | Tier-2 whole-block `@TinyJit` E2E across 4 architectures & Metal guard |
| 6 | [`fig6_causal_ablation_2gpu.png`](figures/fig6_causal_ablation_2gpu.png) | Single-seed 2×2 causal ablation (superseded by Fig. 9 3-seed replication) |
| 7 | [`fig7_uncertainty_ensemble_horizon.png`](figures/fig7_uncertainty_ensemble_horizon.png) | 5× ensemble vs 1× JEPA divergence & `div/H` horizon calibration |
| 8 | [`fig8_real_model_e2e_and_rsi_closure.png`](figures/fig8_real_model_e2e_and_rsi_closure.png) | Real-model atomic PRs (5060 Ti, T4) & 2nd-order RSI compounding |
| 9 | [`fig9_v22_h1_3seed_and_cheap_uncertainty.png`](figures/fig9_v22_h1_3seed_and_cheap_uncertainty.png) | Same-session 3-seed causal replication & 1× cheap uncertainty sweep |
| 10 | [`fig10_v22_roofline_and_crossover.png`](figures/fig10_v22_roofline_and_crossover.png) | PyTorch eager / `torch.compile` roofline & whole-model $T(N)$ crossover |
| 11 | [`fig11_arch_comparison.png`](figures/fig11_arch_comparison.png) | v1/v2 pooled `JepaWorldModel` (`6.92M` params) architecture, search modes & parameter breakdown |
| 12 | [`fig12_v3_asymptotic_pareto.png`](figures/fig12_v3_asymptotic_pareto.png) | `AxisGraphJEPA` Zero-AST asymptotic `BEAM=16` Pareto & cold start |
| 13 | [`fig13_v3_axis_ablation_and_triton.png`](figures/fig13_v3_axis_ablation_and_triton.png) | `AxisGraphJEPA` SSL vs scratch ablation & PyTorch/Triton pilot |
| 14 | [`fig14_v3_p2_cross_gpu_and_coldstart.png`](figures/fig14_v3_p2_cross_gpu_and_coldstart.png) | Cloud `AxisGraphJEPA` transfer (H100, RTX 4090) & warm-daemon collapse |
| 15 | [`fig15_v3_p2_triton_jepa_transfer.png`](figures/fig15_v3_p2_triton_jepa_transfer.png) | Isolated `TritonJEPA` live autotuning & 4-GPU / 2-vendor LOGO |
| 16 | [`fig16_v31_baselines_and_ssl.png`](figures/fig16_v31_baselines_and_ssl.png) | Equal-budget tinygrad/Triton `Random`/`BO` baselines & 3-seed live SSL |
