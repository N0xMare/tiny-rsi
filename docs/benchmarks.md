# tiny-rsi — Unified Tier-1 & Tier-2 Benchmarks

*Auto-generated deterministically by `src/eval/build_benchmarks.py` (CPU-only, zero hand-typed numbers; artifact-manifest digest `07610e9d74aa`).*
*Pinned `tinygrad-target` SHA:* `d9597fdd7bdf485cd24957164503076a3d83be30`  
*Splits:* `splits-v1` (seed `42`, train=1,122, val=198, test_ood=881, integrity=`53b74012fae2164a…`, file=`0bc8124d7df8…`)  
*Phase 1 Base Corpus (Local RTX 5060 Ti):* 2,201 kernels, 89,986 transitions (99.18% valid), `ncu` 3,863/89,245 (4.33%), overlap 0.0%, Gate 1: ✅.

## Executive Gate Summary

| Gate / Track | Scope | Verdict / Status | Headline Quantitative Summary (Machine-Parsed) |
|---|---|---|---|
| **Gate 0** | Infra, Isolation & Measurement Hygiene | **✅ PASS** | Isolation ✅, Hygiene ✅, zero ML leaks ✅, smoke corpus 60 kernels / 2,325 rows |
| **Gate 1** | Base Dataset (`traces.lance`) & Split Hygiene | **✅ PASS** | 2,201 kernels, 89,986 transitions (99.18% valid), `ncu` 4.33%, split overlap 0.0% |
| **Gate 2 (Phase 2)** | Tier 1 Local RTX 5060 Ti (`sm_120`) Bake-Off | **PIVOT** (7/8) | `n=60` C_AB2_enc: 3.438× (117.5% BEAM=4 in 12.3% wall); `n=58`: 3.202× (105.4% BEAM=4); `tc_fp64`: 8/8 closer to fp64 |
| **Gate 3 (Phase 3)** | Cross-GPU Transfer (`sm_120 → A100 sm_80`) & Harvest | **✅ PASS (DVFS-audited)** | A100 `JEPA_enc` vs `B2`: **1.239×** strict `n=60` (`p=0.0004`), **1.114×** drift-stripped (`p=0.019`) at 66.6% B2 wall; drift-stripped `n=59` captures **100.9%** of raw `BEAM=4` in 19.6% wall; Colab DVFS confound disclosed (38/60 BEAM=4 clock-drift); 4 cal-vs-nocal transfer pair(s); merged `traces.lance`: 103,080 rows (+13,094) |
| **Track C** | Pure SSL LeJEPA, 3-Seed Curve & One-Shot Virgin OOD | **✅ PASS (36/36 + 27/27)** | SSL ep 21 (rank 140.5, InvDyn 97.7%, 0 labels); 10% labels `JEPA_SSL_finetune` vs `B2`: +3.1% Dev-OOD regret reduction; +6.0% Virgin-OOD regret reduction; one-shot ledger ✅ |
| **Tier 2** | Closed-Loop Compiler-Code RSI & `@TinyJit` E2E | **✅ PASS (Round 2)** | `combined-v2-coalesced` full OOD (`n=866`): **1.1043×** geo (`llama` **1.2398×** / TW **1.2071×**); outer-loop absorbed on `llama`: **42.2%** of `traces.lance` / **37.3%** of `JEPA_BEAM`; E2E `@TinyJit` 10/10 valid & bit-exact (`llama_fwd` **1.9024×**, `llama_fwd_bwd` **1.8501×**); `tc_fp64` oracle: **25/25** closer to fp64 (0 suspected bugs) |
| **v2.1-H1** | Causal isolation (SIGReg × world model × InvDyn), live L4/A100 2×2 | **Live 4/8 Wilcoxon-significant · offline 3/3 ablations n.s.** | Colab L4: Full **2.626×** vs B2_scratch 2.246×, B2+SIGReg 2.194×, JEPA-InvDyn 2.334×, JEPA-SIGReg 2.243×; SIGReg-within-JEPA 1.171×; Colab A100: Full **2.764×** vs B2_scratch 2.232×, B2+SIGReg 2.365×, JEPA-InvDyn 2.725×, JEPA-SIGReg 2.321×; SIGReg-within-JEPA 1.191× |
| **v2.1-H2** | Deep ensemble vs JEPA divergence, matched-horizon calibration | **Horizon calibration fixed; 5× ensemble no live gain over 1× JEPA** | escalate_beam4 33/60 → **5/60** escalated, wall 73.8% → **20.3%**, 3.286× → **3.448×** (escalate_beam4 per-step div/H q0.90); offline AURC 1× JEPA div 0.0871 vs 5× ensemble std 0.0763 |
| **v2.1-H3** | Live B1 + 2nd-order closed-loop RSI | **✅ gains compound** | R3 heuristic **1.630×** at zero search cost (43.8% of valid stock BEAM=4 log-speedup absorbed); `jepa_ab2_r3_enc_k4_sel_expk8_q90` atop R3: 2.227× → **3.628×** vs stock in 16.2% wall; B1 `b1_lgbm_k4_cal` 2.873× @ 18.4%; B1 `b1_lgbm_k4_nocal` 2.626× @ 13.6% |
| **v2.1-H4** | Atomic upstream PRs (`pr1`/`pr2`/`pr3` + combined), real models, 3 GPU vendors' renderers | **Staged for human review** (fail-closed gate: `patch_accepted=false`) | 5060 Ti real models 1.035× (6/8 valid); Metal 1.0009× (15/15, 0 slower); T4 upstream new failures 0; 881-kernel source `full881` |
| **v2.2-1** | Same-session 3-seed live H1 (L4 + A100, 180 pairs/cell) | **Latent-dynamics (P_φ) safety gain replicated; v2.1 SIGReg-within-JEPA attribution revised (n.s.)** | Colab L4: Full JEPA vs B2 1.100× (p 0.0011), Δbad -4.64 pp; JEPA−SIGReg vs Full 0.981× (p 0.9344); Colab A100: Full JEPA vs B2 1.065× (p 0.1388), Δbad -3.90 pp; JEPA−SIGReg vs Full 0.960× (p 0.7139) |
| **v2.2-2** | 1× cheap uncertainty, live selective, deep-horizon planning | **1× JEPA div beats every 1×/10× family mean on all splits; 5× ensemble lower AURC on test_ood/virgin_ood; live strict dominance 1/2** | JEPA div AURC 0.0494 / 0.0871 / 0.0638 (val/test_ood/virgin_ood); beats all 1×/10× family means = True; live 1x JEPA div 3.538×@344.2 s, 1x B2 HeteroNLL sigma 3.133×@305.2 s, 1x B2 Mahalanobis 3.172×@521.6 s; beam=16/H=8 latent crossover = True |
| **v2.2-3** | PyTorch eager / `torch.compile` roofline; whole-model T(N) crossover | **Patched tinygrad beats eager on 2/8 items (llama_decode bf16, llama_decode fp32); beats `torch.compile` on 0/8** | llama_decode bf16 patched vs eager 1.777× / vs compile 0.570×; llama_decode fp32 patched vs eager 1.418× / vs compile 0.500×; `llama_decode:bf16` JEPA_BEAM step 1.551× (valid True, 31/31 hits); `mnist_convnet_train:bf16` JEPA_BEAM step 3.082× (valid False, 101/101 hits); `mnist_convnet_train:fp32` JEPA_BEAM step 1.098× (valid True, 136/136 hits) |
| **v2.2-4** | T4 diagnosis, fp64 completion, upstream rebase, scrub | **All four items closed** | T4 trace choices and replay key multisets pr1==v21 in 6/6 configs; fp64 15/15 invalid-881 benign, 70/70 total; PR1 on `a220bd365d99` clean apply True (0 conflicts); scrub 0 hits |
| **v3 Phase 1** | `AxisGraphJEPA` Zero-AST search (RTX 5060 Ti, L4, A100) & BEAM=16 reference | **Pareto frontier advanced; ≥95% BEAM=16 @ ≤5% wall stretch missed (0.29 pp / +1.87 pp)** | SSL corpus 746,718 rows / 2,372 kernels (0 labels); 5060 Ti `k8_cal` **3.335×** (94.7% BEAM=16 / 109.8% BEAM=4 in 6.9% wall, 38.1× vs BEAM=16); `k4_cal` **3.094×** (101.9% BEAM=4 in 5.4% wall); `sel_k2_k6` **2.935×** (96.6% BEAM=4 in 2.9% wall); Colab Zero-AST `sel_k2_k6`: L4 2.036× (102.6% paired BEAM=4 @ 3.6% wall), A100 2.598× (99.4% @ 6.4%) |
| **v3 Phase 2** | Cloud Zero-AST (H100 SXM5, RTX 4090), cold-start collapse, 4-GPU Triton-JEPA & LOGO | **✅ Complete (4 GPUs, 0 drift-selected; warm llama 30.43 s vs <25 s stretch)** | H100 `k8_cal` **2.998×** (99.3% BEAM=4 @ 16.5% wall) / `k4_cal` 2.820× (93.6% @ 10.2%); RTX 4090 `k4_cal` **2.858×** (105.0% BEAM=4 @ 13.2% wall); warm `llama_decode` bf16 **30.43 s** (2.18× vs v3-P1, steady 0.567 ms = 1.719× vs stock); Triton live H100: `JEPA.k4.0shot` **80.4%** (9.80× wall), `JEPA.selective.2shot` **86.6%** (5.17× wall); 4-GPU LOGO macro `TritonJEPA`: @4 **89.5%** / @8 **94.2%** |
| **v3.1** | Equal-budget baselines (`Random-K` / BO), 3-seed live SSL vs Scratch & adaptive 2-shot Triton | **✅ Equal-budget tinygrad (5/5 p<0.05) & Triton adaptive (4/4 vs Random/BO p<0.05); live SSL vs Scratch n.s.** | 5060 Ti `AxisGraphJEPA K=4` **3.027×** (98.2% BEAM=4, 4.7% wall) vs `bo_k4` 1.740× (1.739×, p=8.6e-09) / `random_k4` 1.664× (1.819×, p=1.9e-07); `K=8` **3.242×** vs `bo_k8` 2.127× (1.524×, p=2.7e-07); 3-seed live SSL vs Scratch (n=180 pairs): **2.997×** vs **2.856×** (ratio 1.049×, p=0.245, Δbad -1.72%); Triton OOD (n=36): `JEPA.k4.adaptive2shot` **97.2%** (10.81× wall, 33 reranked, +4.14 pp vs `bo.k4` p=0.0046); `JEPA.k8.adaptive2shot` **98.9%** (5.39× wall, +3.62 pp vs `bo.k8` p=0.0021) |

---

## 1. Dataset & Multi-GPU `traces.lance` Provenance

### 1.1 Split Integrity, Phase 1 Corpus & `ncu` Coverage

| Check / Metric | Value |
|---|---|
| `splits.json` Version / Seed | `splits-v1` / `42` |
| Split Kernel Counts (`train` / `val` / `test_ood`) | 1,122 / 198 / 881 (total 2,201) |
| `splits.json` Integrity SHA-256 | `53b74012fae2164a447ab30d9ace27ebaa3ba393799bcdd8a89b297062bfa9d9` |
| `splits.json` File SHA-256 | `0bc8124d7df8f432b2705cb9cb7e8c8d99550576705905804930986e424f6ec6` |
| Split Overlap (`train∩val`, `train∩test_ood`, `val∩test_ood`) | **0.0%** (leakage audit: ✅) |
| Phase 1 Base Transitions (`traces.lance` v92) | 89,986 rows (89,245 valid = 99.18%; 0 corrupted; 0 clock-drift) |
| Multi-Step Rollout Depth (`step ≥ 2` / `step = 3` / kernels w/ `step = 3`) | 38,173 / 16,348 / 1,363 |
| Offline `ncu` Coverage (valid rows) | 3,863 / 89,245 (**4.33%**, 0 bad rows, ✅) |
| `tinygrad-target` Isolation | Pinned `d9597fdd7bdf485cd24957164503076a3d83be30`, zero ML packages ✅ |

### 1.2 Multi-GPU Merged `traces.lance` (`runs/phase3/merge_summary.json`)

- **Rows:** 89,986 base → **103,080** merged (+13,094 added) · `splits.json` unchanged: ✅ · dry-run: `False`.

| GPU | Arch | Rows | Kernels | Valid Rate | Median Valid Speedup× | Rows Added |
|---|---|---:|---:|---:|---:|---:|
| NVIDIA GeForce RTX 5060 Ti (sm_120) | `sm_120` | 89,986 | 2,201 | 99.18% | 0.616× | 0 |
| NVIDIA A100-SXM4-40GB (sm_80) | `sm_80` | 4,280 | 120 | 91.45% | 0.815× | 4,280 |
| NVIDIA A100-SXM4-40GB (sm_80, `GPU-8b238060`) | `sm_80` | 8,814 | 230 | 80.60% | 0.615× | 8,814 |

### 1.3 Track C Unlabeled SSL & One-Shot Virgin OOD Corpora

| Dataset Artifact | Kernels | Transitions / Rows | Valid Rate | Overlap vs Phase 1 | CUDA Opened | Notes |
|---|---:|---:|---:|---:|:---:|---|
| Unlabeled SSL (`unlabeled_traces.lance`) | 2,372 | 368,600 | — (0 labels) | 0 (`val/test_ood` excluded) | ✅ (`False`) | 112.3s CPU; families: resnet:374, gpt2:374, qwen:374, convnext:250, unet:250, dit:250, gqa_mla:250, depthwise_mobilenet:250 |
| Virgin OOD AST Capture (`track_c_virgin_corpus`) | 240 | — | — | 0 (pre/vir: 0) | ✅ (`False`) | vit:120, mamba_ssm:120; lock=`001c25cd6ed0…` |
| Virgin OOD GPU Harvest (`virgin_ood_traces.lance`) | 240 | 9,636 | 99.76% | 0 (locked) | GPU (`NVIDIA GeForce RTX 5060 Ti`) | TC rows=390, drift=0, guard=✅ |

---

## 2. Phase 2 — Tier 1 Local RTX 5060 Ti (`sm_120`) Search Bake-Off & Gate 2

**Gate 2 Verdict (strict matched `B2_AB2`, Lens A):** **PIVOT** (❌, 7/8 checks passed; failed: `c_beats_b2_ood_regret`).  
Val-selected role representatives: **C**=`jepa_hybrid` (val 0.0422 → OOD 0.0902); **B1**=`lgbm` (val 0.0834 → OOD 0.1131); **B2**=`supervised_ab2` (val 0.0580 → OOD 0.0842).

### 2.1 JEPA World-Model Non-Collapse Diagnostics (`best_jepa_ab2.pt`)

| Model | Effective Rank | InvDyn Op Acc | InvDyn Axis Acc | Valid AUROC (val) | Total Params |
|---|---:|---:|---:|---:|---:|
| `jepa_encoder` | 53.17 | 0.9998 | 0.9490 | 0.9941 | 6,918,819 |

### 2.2 Offline Multi-Step OOD Regret & Ranking (`test_ood`, 881 Kernels)

| Key | Model | Role | Mode | H=1 | H=2 | H=3 | H=4 | **Mean H1–4 (OOD)** | `llama` | `whisper` | `moe_synth` | Val H1–4 | OOD Spearman ρ (rows) | OOD MAE | OOD Valid AUROC |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `B1` | `lgbm` | B1 | — | 0.0232 | 0.1099 | 0.1443 | 0.1750 | **0.1131** | 0.0604 | 0.0864 | 0.1898 | 0.0834 | 0.725 | 0.9720 | 0.989 |
| `B2_AB2` | `supervised_ab2` | B2 | `encoder_score` | 0.0339 | 0.0680 | 0.1071 | 0.1278 | **0.0842** | 0.0510 | 0.0551 | 0.1437 | 0.0580 | 0.723 | 0.9708 | 0.953 |
| `B2_R0` | `supervised` | B2 | `encoder_score` | 0.0261 | 0.0848 | 0.1229 | 0.1471 | **0.0952** | 0.0492 | 0.0745 | 0.1598 | 0.0566 | 0.745 | 0.9596 | 0.969 |
| `C_AB2_enc` | `jepa_encoder` | C | `encoder_score` | 0.0289 | 0.0801 | 0.1120 | 0.1279 | **0.0872** | 0.0508 | 0.0584 | 0.1496 | 0.0459 | 0.719 | 1.0149 | 0.904 |
| `C_AB2_hyb` | `jepa_hybrid` | C | `hybrid` | 0.0315 | 0.0814 | 0.1113 | 0.1367 | **0.0902** | 0.0538 | 0.0581 | 0.1555 | 0.0422 | 0.716 | 1.0166 | 0.919 |
| `C_AB2_lat` | `jepa_latent_root` | C | `latent_rollout` | 0.0370 | 0.0896 | 0.1284 | 0.1617 | **0.1042** | 0.0553 | 0.0648 | 0.1884 | 0.0436 | 0.708 | 1.0301 | 0.901 |

#### Paired Offline Regret Significance (`Δ = A − B`, negative favours A; 10,000-resample kernel-cluster bootstrap, seed `42`)

| Pair (`A − B`) | n | Δ H1–4 [95% CI] | `p_boot` | `p_wilcoxon` | Δ `llama` | Δ `whisper` | Δ `moe_synth` |
|---|---:|---|---:|---:|---:|---:|---:|
| `C_AB2_enc-B1` | 881 | -0.0259 [-0.0374, -0.0143] | 0.0002 | 8.5e-08 | -0.0096 | -0.0280 | -0.0401 |
| `C_AB2_hyb-B1` | 881 | -0.0229 [-0.0347, -0.0111] | 0.0002 | 1.1e-06 | -0.0066 | -0.0283 | -0.0343 |
| `C_AB2_lat-B1` | 881 | -0.0089 [-0.0220, +0.0051] | 0.200 | 0.0098 | -0.0051 | -0.0216 | -0.0013 |
| `C_AB2_enc-B2_AB2` | 881 | +0.0030 [-0.0051, +0.0113] | 0.491 | 0.632 | -0.0002 | +0.0033 | +0.0059 |
| `C_AB2_hyb-B2_AB2` | 881 | +0.0060 [-0.0022, +0.0145] | 0.155 | 0.410 | +0.0029 | +0.0030 | +0.0118 |
| `C_AB2_lat-B2_AB2` | 881 | +0.0199 [+0.0091, +0.0315] | 0.0004 | 0.0040 | +0.0043 | +0.0097 | +0.0447 |
| `C_AB2_enc-B2_R0` | 881 | -0.0080 [-0.0167, +0.0009] | 0.076 | 0.019 | +0.0016 | -0.0161 | -0.0102 |
| `C_AB2_hyb-B2_R0` | 881 | -0.0050 [-0.0140, +0.0043] | 0.286 | 0.041 | +0.0046 | -0.0164 | -0.0044 |
| `B2_AB2-B2_R0` | 881 | -0.0110 [-0.0200, -0.0018] | 0.018 | 0.012 | +0.0018 | -0.0194 | -0.0161 |
| `C_AB2_lat-B2_R0` | 881 | +0.0090 [-0.0023, +0.0212] | 0.124 | 0.951 | +0.0061 | -0.0097 | +0.0286 |

### 2.3 Live `JEPA_BEAM` vs. `BEAM=4` on Held-Out OOD (`n=60` and `n=58` Sensitivity)

Bootstrap: 10,000 resamples (seed `42`). `n=58` excludes the 2 kernel(s) where `BEAM=4` failed numerical verification and was scored `1.0×`.

#### Full Live OOD Benchmark (`n=60`)

| Method | n (valid) | Geomean× vs Heur [95% CI] | `p_wilc` (vs 1×) | BEAM4 Geo× | Capture % of BEAM=4 [95% CI] | `p_wilc` (vs B4) | `fast_1.0` | `fast_1.25` [95% CI] | `fast_1.5` [95% CI] | Σ-Wall Frac [95% CI] (Med) | Gate-2 Eff |
|---|---:|---|---:|---:|---|---:|---:|---|---|---|:---:|
| `C_AB2_enc` | 60 (60) | 3.438× [2.560, 4.725] | 7.5e-11 | 2.927× | 117.5% [99.0%, 143.1%] | 0.155 | 100.0% | 76.7% [65.0%, 86.7%] | 66.7% [55.0%, 78.3%] | 12.3% [9.4%, 17.4%] (30.1%) | ✅ |
| `C_AB2_hyb` | 60 (60) | 3.314× [2.499, 4.522] | 1.1e-10 | 2.926× | 113.2% [96.8%, 135.3%] | 0.128 | 100.0% | 75.0% [63.3%, 85.0%] | 73.3% [61.7%, 83.3%] | 12.6% [8.7%, 19.2%] (32.7%) | ✅ |
| `C_AB2_lat` | 60 (60) | 3.074× [2.342, 4.147] | 2.4e-10 | 2.926× | 105.1% [88.2%, 126.2%] | 0.335 | 100.0% | 76.7% [65.0%, 86.7%] | 63.3% [50.0%, 75.0%] | 8.2% [6.1%, 11.8%] (20.1%) | ✅ |
| `B2_AB2` | 60 (60) | 3.297× [2.467, 4.549] | 2.4e-10 | 2.930× | 112.5% [95.4%, 136.0%] | 0.112 | 100.0% | 75.0% [63.3%, 85.0%] | 68.3% [56.7%, 80.0%] | 16.7% [12.0%, 24.6%] (35.2%) | ✅ |

| Method (`n=60`) | `llama` Geo× / %B4 / `f1.25` / `f1.5` (n) | `whisper` Geo× / %B4 / `f1.25` / `f1.5` (n) | `moe_synth` Geo× / %B4 / `f1.25` / `f1.5` (n) |
|---|---|---|---|
| `C_AB2_enc` | 2.37× / 102.1% / 65% / 60% (20) | 2.60× / 106.0% / 80% / 65% (20) | 6.58× / 149.7% / 85% / 75% (20) |
| `C_AB2_hyb` | 2.38× / 102.4% / 70% / 70% (20) | 2.40× / 97.7% / 75% / 70% (20) | 6.35× / 145.2% / 80% / 80% (20) |
| `C_AB2_lat` | 2.29× / 98.5% / 70% / 60% (20) | 2.19× / 89.1% / 75% / 65% (20) | 5.81× / 132.2% / 85% / 65% (20) |
| `B2_AB2` | 2.19× / 94.3% / 60% / 60% (20) | 2.36× / 96.8% / 70% / 65% (20) | 6.94× / 156.1% / 95% / 80% (20) |

| Paired Live Test (`n=60`, `A − B`) | Geomean Ratio A/B [95% CI] | `p_boot` (speedup) | `p_wilc` (speedup) | Wall Δlog [95% CI] (neg = A faster) | `p_wilc` (wall) |
|---|---|---:|---:|---|---:|
| `C_AB2_enc-B2_AB2` | 1.043× [0.959, 1.140] | 0.356 | 0.411 | -0.160 [-0.248, -0.083] | 5.6e-06 |
| `C_AB2_hyb-B2_AB2` | 1.005× [0.933, 1.077] | 0.882 | 0.105 | -0.140 [-0.231, -0.060] | 0.0032 |
| `C_AB2_lat-B2_AB2` | 0.932× [0.838, 1.022] | 0.146 | 0.940 | -0.560 [-0.657, -0.477] | 1.6e-11 |

#### Sensitivity Excluding BEAM=4 Numerical Failures (`n=58`)

| Method | n (valid) | Geomean× vs Heur [95% CI] | `p_wilc` (vs 1×) | BEAM4 Geo× | Capture % of BEAM=4 [95% CI] | `p_wilc` (vs B4) | `fast_1.0` | `fast_1.25` [95% CI] | `fast_1.5` [95% CI] | Σ-Wall Frac [95% CI] (Med) | Gate-2 Eff |
|---|---:|---|---:|---:|---|---:|---:|---|---|---|:---:|
| `C_AB2_enc` | 58 (58) | 3.202× [2.394, 4.388] | 1.6e-10 | 3.037× | 105.4% [93.7%, 118.2%] | 0.301 | 100.0% | 75.9% [63.8%, 86.2%] | 65.5% [53.4%, 77.6%] | 13.3% [9.9%, 18.9%] (32.7%) | ✅ |
| `C_AB2_hyb` | 58 (58) | 3.147× [2.373, 4.303] | 2.4e-10 | 3.037× | 103.6% [92.2%, 116.1%] | 0.253 | 100.0% | 74.1% [62.1%, 84.5%] | 72.4% [60.3%, 82.8%] | 13.8% [9.4%, 21.0%] (33.8%) | ✅ |
| `C_AB2_lat` | 58 (58) | 2.949× [2.239, 4.004] | 5.1e-10 | 3.037× | 97.1% [83.6%, 111.3%] | 0.575 | 100.0% | 75.9% [63.8%, 86.2%] | 62.1% [50.0%, 74.1%] | 8.6% [6.2%, 12.7%] (20.4%) | ✅ |
| `B2_AB2` | 58 (58) | 3.101× [2.318, 4.288] | 5.1e-10 | 3.040× | 102.0% [90.4%, 114.7%] | 0.226 | 100.0% | 74.1% [62.1%, 84.5%] | 67.2% [55.2%, 79.3%] | 18.3% [13.0%, 27.0%] (36.3%) | ✅ |

| Method (`n=58`) | `llama` Geo× / %B4 / `f1.25` / `f1.5` (n) | `whisper` Geo× / %B4 / `f1.25` / `f1.5` (n) | `moe_synth` Geo× / %B4 / `f1.25` / `f1.5` (n) |
|---|---|---|---|
| `C_AB2_enc` | 2.37× / 102.1% / 65% / 60% (20) | 2.60× / 106.0% / 80% / 65% (20) | 5.62× / 108.6% / 83% / 72% (18) |
| `C_AB2_hyb` | 2.38× / 102.4% / 70% / 70% (20) | 2.40× / 97.7% / 75% / 70% (20) | 5.78× / 112.2% / 78% / 78% (18) |
| `C_AB2_lat` | 2.29× / 98.5% / 70% / 60% (20) | 2.19× / 89.1% / 75% / 65% (20) | 5.45× / 105.2% / 83% / 61% (18) |
| `B2_AB2` | 2.19× / 94.3% / 60% / 60% (20) | 2.36× / 96.8% / 70% / 65% (20) | 6.19× / 118.0% / 94% / 78% (18) |

| Paired Live Test (`n=58`, `A − B`) | Geomean Ratio A/B [95% CI] | `p_boot` (speedup) | `p_wilc` (speedup) | Wall Δlog [95% CI] (neg = A faster) | `p_wilc` (wall) |
|---|---|---:|---:|---|---:|
| `C_AB2_enc-B2_AB2` | 1.033× [0.947, 1.129] | 0.481 | 0.651 | -0.164 [-0.252, -0.083] | 9.7e-06 |
| `C_AB2_hyb-B2_AB2` | 1.015× [0.945, 1.083] | 0.641 | 0.078 | -0.138 [-0.229, -0.055] | 0.0070 |
| `C_AB2_lat-B2_AB2` | 0.951× [0.862, 1.037] | 0.292 | 0.815 | -0.573 [-0.667, -0.489] | 3.5e-11 |

#### Excluded `BEAM=4` Numerically Invalid Kernels (`n=60 → n=58`)

| Kernel | Family | BEAM=4 Reason (`num_err`) | `C_AB2_enc` | `C_AB2_hyb` | `C_AB2_lat` | `B2_AB2` |
|---|---|---|---:|---:|---:|---:|
| `941cb5031cea` | moe_synth | `numerical_mismatch` (`0.00342`) | 29.20× | 8.38× | 5.68× | 19.42× |
| `b7c42757f380` | moe_synth | `numerical_mismatch` (`16`) | 24.86× | 26.24× | 18.62× | 19.45× |

#### Live Counterfactual Calibration Ablation (AB1 Latent Checkpoint)

| Run | Geomean× (`all`) | Capture (`all`) | Capture (`excl. B4-fail`) | Σ-Wall (`all` / `excl. B4-fail`) |
|---|---:|---:|---:|---:|
| `C_AB1_lat_cal` | 3.107× | 105.6% | 95.2% | 8.8% / 9.5% |
| `C_AB1_lat_nocal` | 2.708× | 92.4% | 92.1% | 8.7% / 9.2% |
| `C_AB1_lat_k2` | 2.874× | 97.9% | 89.9% | 5.7% / 6.1% |

Paired `C_AB1_lat_cal − C_AB1_lat_nocal` (`n=60`): Δlog = +0.137 [+0.003, +0.306], `p_boot` = 0.045, `p_wilc` = 0.061.

### 2.4 Phase 2 Tensor-Core `fp64` Precision Proof (`tc_fp64_phase2.json`)

- **Source:** `runs/tier2/tc_fp64_phase2.json` (audited: `src/runs/phase2/search_ab2/search_bench_jepa_ab2_encoder_k4_cal.json`) · **Ref:** `f64` on `CUDA` · **Seeds:** `[0, 1, 2]`
- **Summary:** **8/8** TC schedules closer to `fp64` than `noopt` · **8/8** `benign_rounding` · **0** `suspect_bug`.

| Kernel | Family | Out Dtype | `err(tc, noopt)` | `err(tc, fp64)` | `err(noopt, fp64)` | Rel `tc/fp64` | Max ULP (TC) | Max ULP (NoOpt) | Frac TC Closer | Closer to `fp64` | Verdict |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|:---:|---|
| `b1f60e5498ad` | llama | `bf16` | 1 | 0.931 | 0.931 | 0.00698 | 1.53 | 54.89 | 34.7% | ✅ | `benign_rounding` |
| `937c22ed200c` | moe_synth | `bf16` | 0.5 | 0.248 | 0.295 | 0.00414 | 4.00 | 81.67 | 17.1% | ✅ | `benign_rounding` |
| `8375b42e73b4` | whisper | `bf16` | 0.25 | 0.125 | 0.17 | 0.00261 | 0.50 | 71.81 | 42.0% | ✅ | `benign_rounding` |
| `a5e128b06b6b` | moe_synth | `bf16` | 0.25 | 0.125 | 0.163 | 0.00272 | 0.51 | 60.52 | 42.0% | ✅ | `benign_rounding` |
| `4c8f891f58f9` | whisper | `bf16` | 0.125 | 0.138 | 0.153 | 0.00491 | 188.17 | 192.17 | 25.7% | ✅ | `benign_rounding` |
| `56437b352a66` | whisper | `bf16` | 0.125 | 0.0875 | 0.0984 | 0.00444 | 121.43 | 130.46 | 25.6% | ✅ | `benign_rounding` |
| `93d5abd3e30a` | llama | `f16` | 0.125 | 0.108 | 0.108 | 0.000745 | 2.09 | 57.53 | 34.7% | ✅ | `benign_rounding` |
| `9947e010b9a1` | whisper | `f16` | 0.125 | 0.0904 | 0.0981 | 0.00082 | 9.87 | 82.19 | 19.5% | ✅ | `benign_rounding` |

---

## 3. Phase 3 — Gate 3 Cross-GPU Transfer (`sm_120 → A100 sm_80`) & Multi-GPU Harvest

### 3.1 Cross-GPU Hardware Specifications

| Tag | GPU Name | Arch | SMs | L2 (MiB) | VRAM (GiB) | Mem BW (GB/s) | FP16 Est. (TFLOPS) | Driver | Status |
|---|---|---|---:|---:|---:|---:|---:|---|---|
| `local` | NVIDIA GeForce RTX 5060 Ti | `sm_120` | 36 | 32.0 | 15.5 | 448.0 | 115.0 | — | Local Reference |
| `a100` | NVIDIA A100-SXM4-40GB | `sm_80` | 108 | 40.0 | 39.5 | 1555.2 | 155.9 | 580.82.07 | Complete |
| `l4` | NVIDIA L4 | `sm_89` | 58 | 48.0 | 22.0 | 300.0 | 121.2 | 580.82.07 | Partial (3B only) |

### 3.2 Audited Cross-GPU Transfer (`sm_120 → NVIDIA A100-SXM4-40GB sm_80`, `a100_gate3_audit.json`)

- **Target GPU:** NVIDIA A100-SXM4-40GB (`sm_80`, 108 SMs, max clocks `1410`/`1215` MHz) · **Bootstrap:** 10,000 resamples (seed `42`) · **Leakage Guard:** all 60 kernels in `test_ood` ✅ (`splits` integrity `53b74012fae2…`).

> **Colab A100 DVFS Confound Disclosure (Mandatory Audit Note):**  
> On Colab A100, `persistence_mode = Disabled` (`GPU_GUARD_ALLOW_NO_PERSIST=1`), causing DVFS idle clock drops between compile bursts and kernel timing. Consequently, **38/60** (`63.3%`) `BEAM=4` kernels failed the strict `>3%` clock-drift gate (dominant signature: `clock_drift:22.34%gfx/0.00%mem` on 29 kernels), plus **1/60** `numerical_mismatch` (`b7c42757f380`), leaving **21/60** strict-valid `BEAM=4` kernels. We therefore report **both** strict (`n=60` and `n=21`) **and** clock-drift-stripped sensitivity slices (`n=60` and `n=59` vs raw `BEAM=4`), plus the zero-drift subset (`n=7`). Secondary slot 1–3 clock drifts correlate strongly with compile wall-time for `supervised_ab2` (Spearman ρ=`0.510`, `p=3.2e-05`, 31 drifts) vs `jepa_ab2` (ρ=`0.225`, `p=0.085`, 18 drifts).

#### Strict `n=60` (all 60 OOD kernels; clock-drift slots clamped to `1.0×`)

| Method | n (valid) | Geomean× vs Heur [95% CI] | BEAM=4 Geo× | % of BEAM=4 [95% CI] | `fast_1.0` | `fast_1.25` | `fast_1.5` | Σ-Wall Frac [95% CI] (Med) |
|---|---:|---|---:|---|---:|---:|---:|---|
| `jepa_ab2_encoder_k4_cal` | 60 (60) | 2.764× [2.122, 3.666] | 1.520× | 181.8% [139.9%, 237.8%] | 100.0% | 65.0% | 55.0% | 19.8% [16.5%, 23.9%] (27.7%) |
| `jepa_ab2_latent_k4_cal` | 60 (60) | 2.613× [1.992, 3.518] | 1.504× | 173.7% [127.0%, 238.0%] | 100.0% | 68.3% | 55.0% | 14.6% [11.9%, 17.8%] (17.7%) |
| `supervised_ab2_encoder_k4_cal` | 60 (60) | 2.232× [1.753, 2.885] | 1.513× | 147.6% [110.4%, 196.9%] | 100.0% | 55.0% | 50.0% | 29.7% [22.4%, 39.1%] (32.6%) |
| `jepa_ab2_encoder_k4_nocal` | 60 (60) | 2.011× [1.539, 2.714] | 1.550× | 129.7% [102.4%, 167.1%] | 100.0% | 40.0% | 35.0% | 18.9% [15.5%, 23.2%] (23.3%) |
| `jepa_ab2_latent_k4_nocal` | 60 (60) | 2.232× [1.721, 2.977] | 1.511× | 147.7% [115.1%, 192.9%] | 100.0% | 58.3% | 46.7% | 42.2% [10.6%, 109.1%] (13.8%) |
| `beam4` | 60 (21) | 1.520× [1.214, 1.983] | 1.520× | 100.0% [100.0%, 100.0%] | 96.7% | 25.0% | 21.7% | 100.0% [100.0%, 100.0%] (100.0%) |

#### Strict `n=21` (`BEAM=4` valid-only slice, zero BEAM=4 clock drift)

| Method | n (valid) | Geomean× vs Heur [95% CI] | BEAM=4 Geo× | % of BEAM=4 [95% CI] | `fast_1.0` | `fast_1.25` | `fast_1.5` | Σ-Wall Frac [95% CI] (Med) |
|---|---:|---|---:|---|---:|---:|---:|---|
| `jepa_ab2_encoder_k4_cal` | 21 (21) | 2.983× [1.879, 5.068] | 3.311× | 90.1% [69.6%, 110.9%] | 100.0% | 81.0% | 52.4% | 18.3% [13.9%, 25.1%] (26.3%) |
| `jepa_ab2_latent_k4_cal` | 21 (21) | 2.320× [1.446, 4.088] | 3.210× | 72.3% [45.4%, 106.1%] | 100.0% | 57.1% | 42.9% | 15.1% [10.7%, 20.9%] (17.1%) |
| `supervised_ab2_encoder_k4_cal` | 21 (21) | 2.000× [1.336, 3.279] | 3.262× | 61.3% [40.8%, 87.6%] | 100.0% | 47.6% | 38.1% | 34.2% [21.9%, 56.2%] (33.4%) |
| `jepa_ab2_encoder_k4_nocal` | 21 (21) | 2.679× [1.588, 4.942] | 3.498× | 76.6% [56.7%, 100.3%] | 100.0% | 57.1% | 47.6% | 16.7% [12.6%, 23.2%] (20.9%) |
| `jepa_ab2_latent_k4_nocal` | 21 (21) | 2.740× [1.693, 4.738] | 3.254× | 84.2% [59.1%, 112.6%] | 100.0% | 61.9% | 52.4% | 67.4% [9.2%, 194.9%] (13.4%) |
| `beam4` | 21 (21) | 3.311× [1.927, 5.957] | 3.311× | 100.0% [100.0%, 100.0%] | 90.5% | 71.4% | 61.9% | 100.0% [100.0%, 100.0%] (100.0%) |

#### Clock-Drift-Stripped Sensitivity `n=60` (ignoring Colab DVFS flags, preserving numerical gates)

| Method | n (valid) | Geomean× vs Heur [95% CI] | BEAM=4 Geo× | % of BEAM=4 [95% CI] | `fast_1.0` | `fast_1.25` | `fast_1.5` | Σ-Wall Frac [95% CI] (Med) |
|---|---:|---|---:|---|---:|---:|---:|---|
| `jepa_ab2_encoder_k4_cal` | 60 (60) | 3.200× [2.408, 4.354] | 3.011× | 106.3% [91.3%, 125.9%] | 100.0% | 70.0% | 61.7% | 19.8% [16.5%, 23.9%] (27.7%) |
| `jepa_ab2_latent_k4_cal` | 60 (60) | 2.765× [2.108, 3.718] | 3.011× | 91.8% [75.3%, 113.1%] | 100.0% | 75.0% | 56.7% | 14.6% [11.9%, 17.8%] (17.7%) |
| `supervised_ab2_encoder_k4_cal` | 60 (60) | 2.874× [2.239, 3.744] | 3.011× | 95.4% [82.7%, 112.6%] | 100.0% | 70.0% | 65.0% | 29.7% [22.4%, 39.1%] (32.6%) |
| `jepa_ab2_encoder_k4_nocal` | 60 (60) | 3.058× [2.302, 4.132] | 3.011× | 101.5% [89.3%, 116.7%] | 100.0% | 73.3% | 60.0% | 18.9% [15.5%, 23.2%] (23.3%) |
| `jepa_ab2_latent_k4_nocal` | 60 (60) | 2.601× [1.997, 3.478] | 3.011× | 86.4% [72.0%, 103.0%] | 100.0% | 66.7% | 55.0% | 42.2% [10.6%, 109.1%] (13.8%) |
| `beam4` | 60 (21) | 3.011× [2.285, 4.020] | 3.011× | 100.0% [100.0%, 100.0%] | 93.3% | 73.3% | 63.3% | 100.0% [100.0%, 100.0%] (100.0%) |

#### Drift-Stripped `n=59` vs Raw `BEAM=4` (excluding 1 `BEAM=4` numerical failure `b7c42757f380`)

| Method | n (valid) | Geomean× vs Heur [95% CI] | BEAM=4 Geo× | % of BEAM=4 [95% CI] | `fast_1.0` | `fast_1.25` | `fast_1.5` | Σ-Wall Frac [95% CI] (Med) |
|---|---:|---|---:|---|---:|---:|---:|---|
| `jepa_ab2_encoder_k4_cal` | 59 (59) | 3.095× [2.334, 4.179] | 3.068× | 100.9% [88.9%, 114.9%] | 100.0% | 69.5% | 61.0% | 19.6% [16.2%, 23.8%] (27.7%) |
| `jepa_ab2_latent_k4_cal` | 59 (59) | 2.673× [2.046, 3.579] | 3.068× | 87.1% [73.0%, 103.5%] | 100.0% | 74.6% | 55.9% | 14.4% [11.6%, 17.6%] (17.6%) |
| `supervised_ab2_encoder_k4_cal` | 59 (59) | 2.779× [2.176, 3.611] | 3.068× | 90.6% [80.5%, 102.6%] | 100.0% | 69.5% | 64.4% | 29.5% [22.2%, 39.1%] (31.8%) |
| `jepa_ab2_encoder_k4_nocal` | 59 (59) | 3.116× [2.353, 4.225] | 3.068× | 101.6% [88.8%, 116.9%] | 100.0% | 74.6% | 61.0% | 18.2% [15.0%, 22.3%] (22.9%) |
| `jepa_ab2_latent_k4_nocal` | 59 (59) | 2.643× [2.017, 3.549] | 3.068× | 86.2% [72.1%, 102.4%] | 100.0% | 67.8% | 55.9% | 42.1% [10.0%, 110.9%] (13.4%) |
| `beam4` | 59 (21) | 3.068× [2.335, 4.100] | 3.068× | 100.0% [100.0%, 100.0%] | 93.2% | 74.6% | 64.4% | 100.0% [100.0%, 100.0%] (100.0%) |

#### Paired Cross-GPU Transfer Comparisons on A100 (`A / B`, ratio > `1.0×` favours A)

| Slice | Comparison (`A vs B`) | n | Geomean Ratio A/B [95% CI] | `p_boot` | `p_wilc` | W / L / T | Wall Ratio ΣA/ΣB | `p_wilc` (wall) |
|---|---|---:|---|---:|---:|:---:|---:|---:|
| Strict `n=60` | `JEPA_enc_cal` vs `B2_enc_cal` | 60 | **1.239× [1.090, 1.423]** | 0.0004 | 8.7e-05 | 40/15/5 | 0.666× | 0.071 |
| Strict `n=21` (B4-valid) | `JEPA_enc_cal` vs `B2_enc_cal` | 21 | **1.492× [1.161, 1.987]** | 0.0004 | 0.0006 | 17/4/0 | 0.535× | 0.035 |
| Drift-Stripped `n=60` | `JEPA_enc_cal` vs `B2_enc_cal` | 60 | **1.114× [1.015, 1.229]** | 0.019 | 0.012 | 35/19/6 | 0.666× | 0.071 |
| Strict `n=60` | `JEPA_enc_cal` vs `JEPA_enc_nocal` | 60 | **1.375× [1.115, 1.739]** | 0.0020 | 0.0060 | 32/17/11 | 1.047× | 4.7e-06 |
| Drift-Stripped `n=60` | `JEPA_enc_cal` vs `JEPA_enc_nocal` | 60 | **1.047× [0.964, 1.184]** | 0.481 | 0.970 | 26/25/9 | 1.047× | 4.7e-06 |
| Strict `n=60` | `JEPA_lat_cal` vs `JEPA_lat_nocal` | 60 | **1.170× [0.981, 1.434]** | 0.086 | 0.657 | 20/22/18 | 0.346× | 1.8e-06 |
| Drift-Stripped `n=60` | `JEPA_lat_cal` vs `JEPA_lat_nocal` | 60 | **1.063× [0.966, 1.208]** | 0.266 | 0.554 | 21/22/17 | 0.346× | 1.8e-06 |
| Strict `n=60` | `JEPA_lat_cal` vs `B2_enc_cal` | 60 | **1.170× [1.023, 1.342]** | 0.020 | 0.0052 | 34/17/9 | 0.492× | 4.0e-11 |
| Zero-Drift Both (`n=7`) | `JEPA_enc_cal` vs `B2_enc_cal` | 7 | **1.358× [1.139, 1.744]** | 0.0002 | 0.031 | 6/1/0 | 0.461× | 0.016 |

*Simpson's Paradox Diagnosis (`jepa_lat_cal` vs `jepa_lat_nocal`):* colab_summary_a100.json computes geomean_speedup_vs_heuristic on all n=60 kernels, but geomean_speedup_vs_beam4 ONLY on the n=21 subset where beam4_valid==True (38/60 BEAM=4 runs tripped A100 1095<->1410 MHz clock_drift > 3%; 1 failed numerical_mismatch). Simpson-style subset reversal occurs because the two subsets experience opposite clock-drift effects: on n=39 beam4_invalid kernels, jepa_lat_nocal suffers 6 batched-ClockWindow all-4 wipeouts (DDDD -> 1.0x) plus 1 genuine numerical_mismatch failure (b7c42757f380: 20.55x -> 1.0x), pulling its n=39 geomean down to 1.999x vs 2.785x for cal; on n=21 beam4_valid kernels, jepa_lat_nocal had only 1 wipeout while jepa_lat_cal lost high-speedup slots to individual clock_drift on 4 kernels (2380ab874e3e: 5.36x->1.0x, c86231976863: 1.0x vs 3.63x, 93d5abd3e30a: 1.36x->1.0x, 9947e010b9a1: 1.22x->1.0x), which alone shift n=21 log-mean by -0.1657 (factor 0.847x), explaining >100% of the 0.7226 vs 0.8419 gap.

#### Slot-by-Slot Candidate Ranking on A100 (`slot 0` = pure 1-shot prior; `slots 1–3` = calibrated)

| Slot | Unclamped n | Unclamped JEPA× | Unclamped B2× | Unclamped Ratio | `p_wilc` (unclamped) | `<1×` Heur (JEPA / B2) | Clamped JEPA× | Clamped B2× | Clamped Ratio | Clamped Wins (JEPA / B2) |
|---:|---:|---:|---:|---:|---:|:---:|---:|---:|---:|:---:|
| 0 | 59 | 2.565× | 1.970× | **1.302×** | 0.049 | 8 / 13 | 2.662× | 2.185× | 1.218× | 25 / 23 |
| 1 | 59 | 2.278× | 1.721× | **1.324×** | 0.0001 | 8 / 16 | 2.366× | 1.993× | 1.187× | 39 / 14 |
| 2 | 59 | 2.289× | 1.649× | **1.388×** | 0.0031 | 9 / 18 | 2.498× | 2.010× | 1.243× | 31 / 13 |
| 3 | 60 | 2.354× | 1.765× | **1.334×** | 0.018 | 10 / 19 | 2.554× | 2.053× | 1.244× | 33 / 12 |

#### Mechanistic Transfer Diagnosis: Schedule Depth, Bad-Candidate Rate & Cross-GPU Diff-in-Diff (`sm_120 → sm_80`)

| Metric | `JEPA_enc` (RTX 5060 Ti → A100) | `B2_enc` (RTX 5060 Ti → A100) | Interpretation |
|---|---|---|---|
| Bad-candidate rate (`<1×` heur among num-ok timed) | **14.7% → 14.7%** (35 → 35/238) | **16.8% → 27.7%** (40 → 66/238) | JEPA bad-candidate rate stays invariant across architectures; B2 degrades sharply |
| All-timed num-ok geomean× | 3.033× → 2.389× | 2.563× → 1.791× | Stronger top-4 candidate pool quality on A100 |
| Depth-6 timed schedules (`%` of 240 slots) | 28.7% → 20.4% (69 → 49) | 51.7% → 34.2% (124 → 82) | B2 over-tiles deep RTX-5060-specific schedules that spill/thrash on A100 |
| Avg timed schedule length | 4.30 → 3.64 | 4.96 → 3.98 | Shorter, lower-compile-cost schedules from JEPA |
| Selected Tensor-Core schedules (non-fallback) | 13 → 11 | 11 → 7 | Higher valid TC retention on Ampere |
| Fallbacks to heuristic (`n/60`) | 4 → 9 | 7 → 17 | Nearly half as many heuristic fallbacks on A100 |

- **Cross-GPU Advantage Widening (`JEPA / B2`):** RTX 5060 Ti `1.043×` (`p_wilc=0.411`) → A100 strict `1.239×` (diff-in-diff Δlog `+0.172`, `p_wilc=0.013`) / A100 drift-stripped `1.114×` (diff-in-diff Δlog `+0.066`, `p_wilc=0.305`).
- **Cross-GPU Rank Stability (RTX 5060 Ti vs A100 Spearman ρ):** `JEPA_enc` strict `0.888` / nodrift `0.947`; `B2_enc` strict `0.708` / nodrift `0.957`.

### 3.3 3rd-Architecture Replication (`sm_120 → NVIDIA L4 Ada sm_89`)

- **Target GPU:** NVIDIA L4 (`sm_89`, 58 SMs, `persistence_mode = Disabled`) · **BEAM=4 Audit:** 57/60 strict-valid (`clock_drift`: 2, `numerical_mismatch`: 1).

| Slice | Method | n (valid) | Geomean× vs Heur [95% CI] | BEAM=4 Geo× | % of BEAM=4 [95% CI] | `fast_1.25` | `fast_1.5` | Σ-Wall Frac (Med) |
|---|---|---:|---|---:|---|---:|---:|---:|
| Strict `n=60` | `jepa_ab2_encoder_k4_cal` | 60 (60) | 2.626× [2.010, 3.555] | 2.666× | 98.5% [82.0%, 116.7%] | 65.0% | 56.7% | 15.1% (24.4%) |
| Strict `n=60` | `jepa_ab2_latent_k4_cal` | 60 (60) | 2.249× [1.767, 2.980] | 2.651× | 84.8% [69.3%, 100.5%] | 61.7% | 53.3% | 10.6% (15.4%) |
| Strict `n=60` | `supervised_ab2_encoder_k4_cal` | 60 (60) | 2.246× [1.785, 2.906] | 2.656× | 84.6% [67.7%, 104.4%] | 58.3% | 53.3% | 21.8% (29.2%) |
| Strict `n=60` | `jepa_ab2_encoder_k4_nocal` | 60 (60) | 2.389× [1.835, 3.236] | 2.675× | 89.3% [73.8%, 104.3%] | 63.3% | 48.3% | 14.2% (21.1%) |
| Strict `n=60` | `jepa_ab2_latent_k4_nocal` | 60 (60) | 2.221× [1.734, 2.967] | 2.663× | 83.4% [66.6%, 102.2%] | 58.3% | 48.3% | 34.5% (12.7%) |
| Strict `n=60` | `beam4` | 60 (57) | 2.666× [1.992, 3.684] | 2.666× | 100.0% [100.0%, 100.0%] | 63.3% | 53.3% | 100.0% (100.0%) |
| Drift-Stripped `n=60` | `jepa_ab2_encoder_k4_cal` | 60 (60) | 2.881× [2.202, 3.881] | 2.821× | 102.1% [92.2%, 112.6%] | 70.0% | 61.7% | 15.1% (24.4%) |
| Drift-Stripped `n=60` | `jepa_ab2_latent_k4_cal` | 60 (60) | 2.588× [2.038, 3.411] | 2.821× | 91.7% [79.9%, 104.2%] | 70.0% | 63.3% | 10.6% (15.4%) |
| Drift-Stripped `n=60` | `supervised_ab2_encoder_k4_cal` | 60 (60) | 2.550× [2.018, 3.304] | 2.821× | 90.4% [76.3%, 107.6%] | 66.7% | 61.7% | 21.8% (29.2%) |
| Drift-Stripped `n=60` | `jepa_ab2_encoder_k4_nocal` | 60 (60) | 2.817× [2.138, 3.802] | 2.821× | 99.9% [91.2%, 109.0%] | 71.7% | 56.7% | 14.2% (21.1%) |
| Drift-Stripped `n=60` | `jepa_ab2_latent_k4_nocal` | 60 (60) | 2.476× [1.942, 3.285] | 2.821× | 87.8% [75.9%, 99.8%] | 68.3% | 56.7% | 34.5% (12.7%) |
| Drift-Stripped `n=60` | `beam4` | 60 (57) | 2.821× [2.105, 3.902] | 2.821× | 100.0% [100.0%, 100.0%] | 66.7% | 56.7% | 100.0% (100.0%) |
| Drift-Stripped `n=59` vs raw B4 | `jepa_ab2_encoder_k4_cal` | 59 (59) | 2.872× [2.190, 3.900] | 2.871× | 100.1% [91.1%, 109.6%] | 69.5% | 61.0% | 15.4% (24.9%) |
| Drift-Stripped `n=59` vs raw B4 | `jepa_ab2_latent_k4_cal` | 59 (59) | 2.574× [2.018, 3.409] | 2.871× | 89.7% [78.8%, 100.9%] | 69.5% | 62.7% | 10.7% (15.5%) |
| Drift-Stripped `n=59` vs raw B4 | `supervised_ab2_encoder_k4_cal` | 59 (59) | 2.472× [1.972, 3.211] | 2.871× | 86.1% [74.2%, 98.9%] | 66.1% | 61.0% | 22.4% (29.4%) |
| Drift-Stripped `n=59` vs raw B4 | `jepa_ab2_encoder_k4_nocal` | 59 (59) | 2.867× [2.176, 3.904] | 2.871× | 99.9% [91.2%, 109.1%] | 72.9% | 57.6% | 14.3% (21.3%) |
| Drift-Stripped `n=59` vs raw B4 | `jepa_ab2_latent_k4_nocal` | 59 (59) | 2.515× [1.965, 3.334] | 2.871× | 87.6% [75.9%, 99.4%] | 69.5% | 57.6% | 36.0% (12.6%) |
| Drift-Stripped `n=59` vs raw B4 | `beam4` | 59 (57) | 2.871× [2.145, 3.979] | 2.871× | 100.0% [100.0%, 100.0%] | 67.8% | 57.6% | 100.0% (100.0%) |

| L4 Slice | Comparison (`A vs B`) | n | Geomean Ratio A/B [95% CI] | `p_boot` | `p_wilc` | W / L / T | Wall Ratio ΣA/ΣB |
|---|---|---:|---|---:|---:|:---:|---:|
| Strict `n=60` | `JEPA_enc_cal` vs `B2_enc_cal` | 60 | **1.169× [1.056, 1.319]** | 0.0008 | 0.0014 | 35/12/13 | 0.692× |
| Strict `n=60` | `JEPA_enc_cal` vs `JEPA_enc_nocal` | 60 | **1.099× [1.000, 1.251]** | 0.052 | 0.334 | 22/19/19 | 1.059× |
| Strict `n=60` | `JEPA_lat_cal` vs `JEPA_lat_nocal` | 60 | **1.013× [0.915, 1.100]** | 0.743 | 0.350 | 20/18/22 | 0.307× |
| Drift-Stripped `n=60` | `JEPA_enc_cal` vs `B2_enc_cal` | 60 | **1.130× [1.006, 1.278]** | 0.039 | 0.013 | 36/16/8 | 0.692× |
| Drift-Stripped `n=60` | `JEPA_enc_cal` vs `JEPA_enc_nocal` | 60 | **1.023× [0.988, 1.076]** | 0.323 | 0.879 | 21/24/15 | 1.059× |
| Drift-Stripped `n=60` | `JEPA_lat_cal` vs `JEPA_lat_nocal` | 60 | **1.045× [0.997, 1.109]** | 0.070 | 0.205 | 23/20/17 | 0.307× |

- **L4 (`sm_89`) Bad-Candidate Rate (`<1×` heur):** `JEPA_enc` **13.0%** vs `B2_enc` **16.3%** (fallbacks: 12 vs 15).

### 3.4 Per-GPU Raw Transfer Runs (`search_bench_*.json` & `colab_summary_*.json`)

| GPU | Arch | Method | Role | Mode | Calib | n (valid) | Geomean× vs Heur | BEAM4 Geo× | Capture (all / B4-ok) | Mean Log-Regret vs B4 | `fast_1.25` | `fast_1.5` | Σ-Wall Frac (Med) |
|---|---|---|---|---|:---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `a100` | `sm_80` | `supervised_ab2_encoder_k4` | B2 | `encoder_score` | ✅ | 60 (60) | 2.232× | 1.513× | 147.6% / 61.3% | +0.4892 | 55.0% | 50.0% | 29.7% (32.6%) |
| `a100` | `sm_80` | `jepa_ab2_encoder_k4` | C | `encoder_score` | ✅ | 60 (60) | 2.764× | 1.520× | 181.8% / 90.1% | +0.1042 | 65.0% | 55.0% | 19.8% (27.7%) |
| `a100` | `sm_80` | `jepa_ab2_encoder_k4` | C | `encoder_score` | ❌ | 60 (60) | 2.011× | 1.550× | 129.7% / 76.6% | +0.2668 | 40.0% | 35.0% | 18.9% (23.3%) |
| `a100` | `sm_80` | `jepa_ab2_latent_k4` | C | `latent_rollout` | ✅ | 60 (60) | 2.613× | 1.504× | 173.7% / 72.3% | +0.3249 | 68.3% | 55.0% | 14.6% (17.7%) |
| `a100` | `sm_80` | `jepa_ab2_latent_k4` | C | `latent_rollout` | ❌ | 60 (60) | 2.232× | 1.511× | 147.7% / 84.2% | +0.1721 | 58.3% | 46.7% | 42.2% (13.8%) |
| `l4` | `sm_89` | `supervised_ab2_encoder_k4` | B2 | `encoder_score` | ✅ | 60 (60) | 2.246× | 2.656× | 84.6% / 80.0% | +0.2236 | 58.3% | 53.3% | 21.8% (29.2%) |
| `l4` | `sm_89` | `jepa_ab2_encoder_k4` | C | `encoder_score` | ✅ | 60 (60) | 2.626× | 2.666× | 98.5% / 93.9% | +0.0632 | 65.0% | 56.7% | 15.1% (24.4%) |
| `l4` | `sm_89` | `jepa_ab2_encoder_k4` | C | `encoder_score` | ❌ | 60 (60) | 2.389× | 2.675× | 89.3% / 88.8% | +0.1190 | 63.3% | 48.3% | 14.2% (21.1%) |
| `l4` | `sm_89` | `jepa_ab2_latent_k4` | C | `latent_rollout` | ✅ | 60 (60) | 2.249× | 2.651× | 84.8% / 84.1% | +0.1734 | 61.7% | 53.3% | 10.6% (15.4%) |
| `l4` | `sm_89` | `jepa_ab2_latent_k4` | C | `latent_rollout` | ❌ | 60 (60) | 2.221× | 2.663× | 83.4% / 79.4% | +0.2301 | 58.3% | 48.3% | 34.5% (12.7%) |

*Note:* Mean Log-Regret vs BEAM=4 = `mean(log(s_beam4) − log(eff_s_method))` over valid BEAM=4 kernels (lower/negative favours the learned searcher).

#### Paired 2-Shot Calibration Delta (`cal − nocal`, same GPU / method / mode)

| GPU | Method | Mode | n | Cal Geo× | NoCal Geo× | Gain % | Δlog [95% CI] | `p_boot` | `p_wilc` | Δ Regret vs B4 | Wall (cal / nocal) |
|---|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|
| `a100` | `jepa_ab2_encoder_k4` | `encoder_score` | 60 | 2.764× | 2.011× | +37.5% | +0.318 [+0.109, +0.553] | 0.0020 | 0.0060 | -0.1626 | 19.8% / 18.9% |
| `a100` | `jepa_ab2_latent_k4` | `latent_rollout` | 60 | 2.613× | 2.232× | +17.0% | +0.157 [-0.019, +0.360] | 0.086 | 0.657 | +0.1528 | 14.6% / 42.2% |
| `l4` | `jepa_ab2_encoder_k4` | `encoder_score` | 60 | 2.626× | 2.389× | +9.9% | +0.095 [-0.000, +0.224] | 0.052 | 0.334 | -0.0558 | 15.1% / 14.2% |
| `l4` | `jepa_ab2_latent_k4` | `latent_rollout` | 60 | 2.249× | 2.221× | +1.3% | +0.013 [-0.089, +0.095] | 0.743 | 0.350 | -0.0567 | 10.6% / 34.5% |

### 3.5 Phase 3A — Cross-GPU Trace Harvest & Merged `traces.lance`

| GPU | Name | Arch | Kernels | Rows | Valid Rate | TC Rows | Throughput (tr/s) | Drift Rejects | Guard OK | Wall (s) |
|---|---|---|---:|---:|---:|---:|---:|---:|:---:|---:|
| `a100` | NVIDIA A100-SXM4-40GB | `sm_80` | 120 | 4,317 | 90.04% | 185 | 2.24 | 9 | ❌ | 1927.7 |

#### Merged Multi-GPU `traces.lance` (`runs/phase3/merge_summary.json`)

- **Rows:** 89,986 base → **103,080** merged (+13,094 added) · `splits.json` unchanged: ✅ · dry-run: `False`.

| GPU | Arch | Rows | Kernels | Valid Rate | Median Valid Speedup× | Rows Added |
|---|---|---:|---:|---:|---:|---:|
| NVIDIA GeForce RTX 5060 Ti (sm_120) | `sm_120` | 89,986 | 2,201 | 99.18% | 0.616× | 0 |
| NVIDIA A100-SXM4-40GB (sm_80) | `sm_80` | 4,280 | 120 | 91.45% | 0.815× | 4,280 |
| NVIDIA A100-SXM4-40GB (sm_80, `GPU-8b238060`) | `sm_80` | 8,814 | 230 | 80.60% | 0.615× | 8,814 |

---

## 4. Track C — Pure SSL LeJEPA, 3-Seed Sample-Efficiency & One-Shot Virgin OOD (`vit`, `mamba_ssm`)

### 4.1 Stage 1 — Pure SSL LeJEPA Pretraining (`ssl_pretrain_summary.json`, ZERO Labels)

| Unlabeled Rows | Labels Ignored | Kernels | Best Epoch | Best SSL-Val Loss | Effective Rank | `L_pred` | `L_sig` | `L_inv` | InvDyn Op Acc | Backbone SHA-256 | Provenance |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|:---:|
| 368,600 | 0 | 2,372 | 21 | 0.7051 | 140.51 | 0.0742 | 2.9113 | 0.9718 | 0.9771 | `371c3dba63c670f7` | ✅ (18 SSL / 18 scratch) |

- **3-Shard Grid Completeness:** Stage 2 `36/36`, Virgin OOD `36/36`, Latent Uncertainty `27/27`.

### 4.2 Stage 2 & 3 — 3-Seed Sample-Efficiency Curve (`10% / 25% / 100%`, Median ± IQR)

#### Rollout Regret (Median ± IQR over seeds `42, 43, 44`; lower is better)

| Label Frac | Method | Seeds | Val Regret | **Dev-OOD Regret** | `llama` | `whisper` | `moe_synth` | **Virgin-OOD Regret** | `vit` | `mamba_ssm` |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 10% | `JEPA_SSL_probe` | `42,43,44` | 0.1996 ± 0.0224 | **0.3266 ± 0.0230** | 0.1968 ± 0.0148 | 0.2899 ± 0.0226 | 0.4651 ± 0.0435 | **0.1488 ± 0.0097** | 0.1274 ± 0.0245 | 0.1667 ± 0.0135 |
| 10% | `JEPA_SSL_finetune` | `42,43,44` | 0.1477 ± 0.0141 | **0.2096 ± 0.0085** | 0.1129 ± 0.0157 | 0.2088 ± 0.0184 | 0.3307 ± 0.0138 | **0.1100 ± 0.0050** | 0.1002 ± 0.0157 | 0.1199 ± 0.0057 |
| 10% | `JEPA_scratch` | `42,43,44` | 0.1310 ± 0.0111 | **0.2019 ± 0.0025** | 0.1163 ± 0.0031 | 0.1702 ± 0.0182 | 0.3221 ± 0.0154 | **0.1073 ± 0.0037** | 0.0985 ± 0.0126 | 0.1054 ± 0.0106 |
| 10% | `B2_AB2_scratch` | `42,43,44` | 0.1275 ± 0.0090 | **0.2162 ± 0.0354** | 0.1245 ± 0.0087 | 0.1756 ± 0.0041 | 0.3443 ± 0.0904 | **0.1171 ± 0.0101** | 0.1019 ± 0.0029 | 0.1282 ± 0.0210 |
| 25% | `JEPA_SSL_probe` | `42,43,44` | 0.1656 ± 0.0058 | **0.2817 ± 0.0216** | 0.1816 ± 0.0218 | 0.2232 ± 0.0128 | 0.4548 ± 0.0394 | **0.1122 ± 0.0039** | 0.0847 ± 0.0098 | 0.1332 ± 0.0052 |
| 25% | `JEPA_SSL_finetune` | `42,43,44` | 0.1231 ± 0.0051 | **0.2018 ± 0.0130** | 0.1107 ± 0.0104 | 0.1846 ± 0.0134 | 0.3083 ± 0.0153 | **0.1015 ± 0.0083** | 0.0746 ± 0.0022 | 0.1265 ± 0.0155 |
| 25% | `JEPA_scratch` | `42,43,44` | 0.1121 ± 0.0040 | **0.1920 ± 0.0163** | 0.0884 ± 0.0118 | 0.1477 ± 0.0171 | 0.3135 ± 0.0328 | **0.0877 ± 0.0144** | 0.0752 ± 0.0133 | 0.1001 ± 0.0156 |
| 25% | `B2_AB2_scratch` | `42,43,44` | 0.1013 ± 0.0090 | **0.1658 ± 0.0111** | 0.0950 ± 0.0168 | 0.1396 ± 0.0170 | 0.2478 ± 0.0369 | **0.0908 ± 0.0031** | 0.0766 ± 0.0086 | 0.0933 ± 0.0084 |
| 100% | `JEPA_SSL_probe` | `42,43,44` | 0.1494 ± 0.0125 | **0.2724 ± 0.0017** | 0.1319 ± 0.0116 | 0.2305 ± 0.0078 | 0.4596 ± 0.0183 | **0.1370 ± 0.0085** | 0.1050 ± 0.0124 | 0.1739 ± 0.0069 |
| 100% | `JEPA_SSL_finetune` | `42,43,44` | 0.0839 ± 0.0036 | **0.1710 ± 0.0085** | 0.0817 ± 0.0063 | 0.1388 ± 0.0054 | 0.2929 ± 0.0340 | **0.0884 ± 0.0053** | 0.0687 ± 0.0018 | 0.1095 ± 0.0096 |
| 100% | `JEPA_scratch` | `42,43,44` | 0.0844 ± 0.0033 | **0.1496 ± 0.0069** | 0.0828 ± 0.0041 | 0.1054 ± 0.0081 | 0.2724 ± 0.0169 | **0.0898 ± 0.0071** | 0.0710 ± 0.0035 | 0.1087 ± 0.0107 |
| 100% | `B2_AB2_scratch` | `42,43,44` | 0.0826 ± 0.0048 | **0.1282 ± 0.0066** | 0.0690 ± 0.0020 | 0.1109 ± 0.0088 | 0.2012 ± 0.0123 | **0.0729 ± 0.0039** | 0.0573 ± 0.0050 | 0.0832 ± 0.0053 |

#### Ranking Correlation (Spearman ρ), Valid AUROC & Top-1 Speedup vs. Heuristic (Median ± IQR)

| Label Frac | Method | Val ρ | Dev-OOD ρ | Dev-OOD AUROC | **Virgin-OOD ρ** | `vit` ρ | `mamba_ssm` ρ | Virgin AUROC | Virgin Top-1× |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 10% | `JEPA_SSL_probe` | 0.658 ± 0.009 | 0.586 ± 0.016 | 0.899 ± 0.056 | **0.663 ± 0.060** | 0.608 ± 0.056 | 0.675 ± 0.018 | 0.797 ± 0.073 | 1.324 ± 0.013 |
| 10% | `JEPA_SSL_finetune` | 0.809 ± 0.014 | 0.702 ± 0.012 | 0.915 ± 0.029 | **0.823 ± 0.015** | 0.773 ± 0.027 | 0.825 ± 0.009 | 0.485 ± 0.149 | 1.377 ± 0.007 |
| 10% | `JEPA_scratch` | 0.802 ± 0.021 | 0.672 ± 0.005 | 0.876 ± 0.021 | **0.820 ± 0.004** | 0.731 ± 0.048 | 0.819 ± 0.020 | 0.750 ± 0.156 | 1.381 ± 0.005 |
| 10% | `B2_AB2_scratch` | 0.826 ± 0.007 | 0.701 ± 0.023 | 0.918 ± 0.009 | **0.855 ± 0.018** | 0.788 ± 0.036 | 0.839 ± 0.029 | 0.750 ± 0.053 | 1.367 ± 0.014 |
| 25% | `JEPA_SSL_probe` | 0.745 ± 0.013 | 0.613 ± 0.030 | 0.934 ± 0.001 | **0.703 ± 0.044** | 0.701 ± 0.048 | 0.639 ± 0.018 | 0.834 ± 0.027 | 1.374 ± 0.005 |
| 25% | `JEPA_SSL_finetune` | 0.863 ± 0.007 | 0.717 ± 0.022 | 0.894 ± 0.017 | **0.855 ± 0.039** | 0.815 ± 0.020 | 0.864 ± 0.052 | 0.814 ± 0.183 | 1.389 ± 0.012 |
| 25% | `JEPA_scratch` | 0.864 ± 0.003 | 0.704 ± 0.014 | 0.932 ± 0.015 | **0.856 ± 0.033** | 0.821 ± 0.052 | 0.864 ± 0.033 | 0.867 ± 0.108 | 1.408 ± 0.020 |
| 25% | `B2_AB2_scratch` | 0.869 ± 0.002 | 0.720 ± 0.026 | 0.951 ± 0.012 | **0.861 ± 0.010** | 0.818 ± 0.030 | 0.853 ± 0.043 | 0.931 ± 0.081 | 1.404 ± 0.004 |
| 100% | `JEPA_SSL_probe` | 0.845 ± 0.000 | 0.668 ± 0.003 | 0.961 ± 0.004 | **0.708 ± 0.010** | 0.836 ± 0.005 | 0.633 ± 0.020 | 0.894 ± 0.012 | 1.340 ± 0.011 |
| 100% | `JEPA_SSL_finetune` | 0.930 ± 0.001 | 0.733 ± 0.003 | 0.903 ± 0.003 | **0.890 ± 0.015** | 0.885 ± 0.002 | 0.873 ± 0.024 | 0.860 ± 0.027 | 1.407 ± 0.007 |
| 100% | `JEPA_scratch` | 0.919 ± 0.002 | 0.710 ± 0.001 | 0.881 ± 0.012 | **0.892 ± 0.001** | 0.868 ± 0.002 | 0.886 ± 0.004 | 0.851 ± 0.045 | 1.405 ± 0.010 |
| 100% | `B2_AB2_scratch` | 0.925 ± 0.001 | 0.712 ± 0.005 | 0.927 ± 0.009 | **0.908 ± 0.006** | 0.875 ± 0.012 | 0.911 ± 0.012 | 0.923 ± 0.024 | 1.429 ± 0.006 |

#### Paired Comparisons vs. `B2_AB2_scratch` & `JEPA_scratch` (Seed-Level + Per-Kernel Bootstrap 95% CI & Wilcoxon)

| Label Frac | Split | Comparison (`A vs B`) | Seed Δ Regret (med) | Seed % Regret Red. | Per-Kernel Δ Regret [95% CI] | Per-Kernel % Red. [95% CI] | `p_wilc` (regret) | Seed Δ ρ (med) |
|---:|---|---|---:|---:|---|---|---:|---:|
| 10% | Dev-OOD | `JEPA_SSL_finetune` vs `B2_AB2_scratch` | -0.0068 | +3.1% | -0.0040 [-0.0236, +0.0152] | +1.8% [-7.2%, +10.3%] | 0.924 | -0.022 |
| 10% | **Virgin-OOD** | `JEPA_SSL_finetune` vs `B2_AB2_scratch` | -0.0071 | +6.0% | -0.0096 [-0.0240, +0.0046] | +8.2% [-4.4%, +19.0%] | 0.783 | -0.019 |
| 10% | Dev-OOD | `JEPA_SSL_probe` vs `B2_AB2_scratch` | +0.1104 | -51.1% | +0.0976 [+0.0715, +0.1236] | -44.5% [-59.9%, -30.9%] | 7.1e-23 | -0.114 |
| 10% | **Virgin-OOD** | `JEPA_SSL_probe` vs `B2_AB2_scratch` | +0.0369 | -34.6% | +0.0349 [+0.0156, +0.0546] | -29.9% [-49.7%, -12.9%] | 9.9e-06 | -0.156 |
| 10% | Dev-OOD | `JEPA_scratch` vs `B2_AB2_scratch` | -0.0164 | +7.6% | -0.0170 [-0.0352, +0.0011] | +7.8% [-0.5%, +15.2%] | 0.060 | -0.030 |
| 10% | **Virgin-OOD** | `JEPA_scratch` vs `B2_AB2_scratch` | -0.0151 | +12.9% | -0.0107 [-0.0250, +0.0031] | +9.2% [-2.9%, +19.8%] | 0.691 | -0.036 |
| 10% | Dev-OOD | `JEPA_SSL_finetune` vs `JEPA_scratch` | +0.0096 | -4.8% | +0.0130 [-0.0024, +0.0287] | -6.4% [-14.6%, +1.2%] | 0.083 | +0.022 |
| 10% | **Virgin-OOD** | `JEPA_SSL_finetune` vs `JEPA_scratch` | +0.0017 | -1.5% | +0.0012 [-0.0117, +0.0143] | -1.1% [-14.3%, +10.4%] | 0.866 | +0.003 |
| 25% | Dev-OOD | `JEPA_SSL_finetune` vs `B2_AB2_scratch` | +0.0214 | -11.8% | +0.0312 [+0.0127, +0.0501] | -18.6% [-30.6%, -7.3%] | 0.0017 | -0.003 |
| 25% | **Virgin-OOD** | `JEPA_SSL_finetune` vs `B2_AB2_scratch` | +0.0107 | -11.8% | +0.0078 [-0.0036, +0.0197] | -8.8% [-23.1%, +3.9%] | 0.080 | +0.002 |
| 25% | Dev-OOD | `JEPA_SSL_probe` vs `B2_AB2_scratch` | +0.1130 | -68.2% | +0.1260 [+0.1058, +0.1475] | -75.0% [-91.6%, -60.6%] | 1.1e-35 | -0.062 |
| 25% | **Virgin-OOD** | `JEPA_SSL_probe` vs `B2_AB2_scratch` | +0.0260 | -28.7% | +0.0237 [+0.0091, +0.0391] | -26.7% [-45.6%, -9.9%] | 0.0001 | -0.167 |
| 25% | Dev-OOD | `JEPA_scratch` vs `B2_AB2_scratch` | +0.0115 | -6.4% | +0.0202 [+0.0045, +0.0371] | -12.0% [-22.9%, -2.6%] | 0.104 | -0.009 |
| 25% | **Virgin-OOD** | `JEPA_scratch` vs `B2_AB2_scratch` | +0.0027 | -3.2% | +0.0025 [-0.0096, +0.0142] | -2.8% [-17.0%, +10.3%] | 0.254 | +0.005 |
| 25% | Dev-OOD | `JEPA_SSL_finetune` vs `JEPA_scratch` | +0.0098 | -5.1% | +0.0110 [-0.0073, +0.0286] | -5.8% [-15.6%, +3.7%] | 0.039 | +0.006 |
| 25% | **Virgin-OOD** | `JEPA_SSL_finetune` vs `JEPA_scratch` | +0.0072 | -9.1% | +0.0053 [-0.0055, +0.0167] | -5.8% [-19.3%, +5.7%] | 0.278 | -0.003 |
| 100% | Dev-OOD | `JEPA_SSL_finetune` vs `B2_AB2_scratch` | +0.0438 | -35.2% | +0.0447 [+0.0283, +0.0626] | -34.8% [-50.1%, -21.4%] | 6.5e-05 | +0.020 |
| 100% | **Virgin-OOD** | `JEPA_SSL_finetune` vs `B2_AB2_scratch` | +0.0144 | -21.5% | +0.0158 [+0.0041, +0.0283] | -22.0% [-40.6%, -5.7%] | 0.047 | -0.018 |
| 100% | Dev-OOD | `JEPA_SSL_probe` vs `B2_AB2_scratch` | +0.1442 | -112.5% | +0.1450 [+0.1208, +0.1700] | -112.9% [-138.7%, -90.4%] | 2.9e-36 | -0.045 |
| 100% | **Virgin-OOD** | `JEPA_SSL_probe` vs `B2_AB2_scratch` | +0.0694 | -103.3% | +0.0707 [+0.0477, +0.0961] | -98.7% [-140.5%, -66.4%] | 9.6e-13 | -0.199 |
| 100% | Dev-OOD | `JEPA_scratch` vs `B2_AB2_scratch` | +0.0214 | -16.7% | +0.0230 [+0.0090, +0.0381] | -17.9% [-30.8%, -6.8%] | 0.0001 | -0.002 |
| 100% | **Virgin-OOD** | `JEPA_scratch` vs `B2_AB2_scratch` | +0.0207 | -28.4% | +0.0160 [+0.0045, +0.0280] | -22.3% [-40.4%, -6.3%] | 0.012 | -0.017 |
| 100% | Dev-OOD | `JEPA_SSL_finetune` vs `JEPA_scratch` | +0.0214 | -14.3% | +0.0217 [+0.0075, +0.0365] | -14.3% [-24.4%, -4.8%] | 0.088 | +0.022 |
| 100% | **Virgin-OOD** | `JEPA_SSL_finetune` vs `JEPA_scratch` | -0.0014 | +1.5% | -0.0002 [-0.0111, +0.0106] | +0.3% [-13.0%, +12.1%] | 0.759 | -0.001 |

### 4.3 One-Shot Virgin OOD Ledger Audit (`virgin_eval_ledger.json`)

- **One-Shot Compliant:** ✅ · **Merged Entries:** 63 (`evaluate`: 36, `uncertainty`: 27) · **Forced Re-Evals:** 0 · **Duplicate Evals:** 0 · **Unledgered:** 0.
- **Virgin Lock (`virgin_ood_lock.json`):** 240 kernels (`vit, mamba_ssm`), digest verified ✅ (`001c25cd6ed0f172…`).

### 4.4 Latent-Uncertainty Diagnostic (`||ẑ_H − E(G_H)||₂` vs `|ŷ − y|`, 27 JEPA Runs)

| Label Frac | Method | Val ρ | Dev-OOD ρ | Dev-OOD Within-H ρ | Dev-OOD AUROC (>med / top-25%) | **Virgin-OOD ρ** | Virgin Within-H ρ | Virgin AUROC (>med / top-25%) | Div Shift (Dev/Val, Vir/Val) |
|---:|---|---:|---:|---:|---|---:|---:|---|---|
| 10% | `JEPA_SSL_probe` | -0.025 ± 0.049 | 0.126 ± 0.027 | 0.176 ± 0.016 | 0.556 ± 0.012 / 0.575 ± 0.022 | **0.039 ± 0.022** | 0.085 ± 0.007 | 0.522 ± 0.008 / 0.537 ± 0.019 | 1.24× / 1.19× |
| 10% | `JEPA_SSL_finetune` | 0.233 ± 0.034 | 0.282 ± 0.026 | 0.308 ± 0.016 | 0.647 ± 0.016 / 0.669 ± 0.026 | **0.254 ± 0.059** | 0.261 ± 0.040 | 0.618 ± 0.036 / 0.616 ± 0.028 | 1.14× / 1.04× |
| 10% | `JEPA_scratch` | 0.201 ± 0.024 | 0.263 ± 0.017 | 0.327 ± 0.018 | 0.629 ± 0.012 / 0.656 ± 0.011 | **0.168 ± 0.038** | 0.221 ± 0.019 | 0.578 ± 0.017 / 0.566 ± 0.019 | 1.14× / 1.02× |
| 25% | `JEPA_SSL_probe` | 0.019 ± 0.012 | 0.151 ± 0.015 | 0.220 ± 0.011 | 0.564 ± 0.011 / 0.604 ± 0.003 | **0.131 ± 0.027** | 0.158 ± 0.031 | 0.560 ± 0.013 / 0.620 ± 0.009 | 1.24× / 1.19× |
| 25% | `JEPA_SSL_finetune` | 0.271 ± 0.013 | 0.326 ± 0.009 | 0.346 ± 0.001 | 0.665 ± 0.006 / 0.682 ± 0.008 | **0.243 ± 0.062** | 0.247 ± 0.051 | 0.620 ± 0.035 / 0.646 ± 0.041 | 1.17× / 1.04× |
| 25% | `JEPA_scratch` | 0.195 ± 0.027 | 0.300 ± 0.020 | 0.356 ± 0.018 | 0.650 ± 0.011 / 0.672 ± 0.008 | **0.168 ± 0.024** | 0.219 ± 0.005 | 0.577 ± 0.014 / 0.600 ± 0.012 | 1.16× / 1.02× |
| 100% | `JEPA_SSL_probe` | 0.130 ± 0.010 | 0.209 ± 0.006 | 0.291 ± 0.003 | 0.605 ± 0.002 / 0.615 ± 0.002 | **0.211 ± 0.003** | 0.232 ± 0.005 | 0.603 ± 0.001 / 0.631 ± 0.003 | 1.24× / 1.19× |
| 100% | `JEPA_SSL_finetune` | 0.308 ± 0.008 | 0.430 ± 0.004 | 0.440 ± 0.003 | 0.724 ± 0.002 / 0.711 ± 0.000 | **0.380 ± 0.016** | 0.389 ± 0.018 | 0.683 ± 0.005 / 0.712 ± 0.012 | 1.25× / 1.07× |
| 100% | `JEPA_scratch` | 0.283 ± 0.017 | 0.366 ± 0.009 | 0.418 ± 0.009 | 0.691 ± 0.005 / 0.679 ± 0.006 | **0.233 ± 0.005** | 0.280 ± 0.014 | 0.611 ± 0.006 / 0.627 ± 0.005 | 1.21× / 1.05× |

### 4.5 Operational Selective-Abstention & Pessimistic Reranking (`abstention_analysis.json`)

- **Scope:** 16 JEPA checkpoints audited on `val` (198 kernels) → `test_ood` (881 kernels, 35,402 transitions), `n_boot=5,000` (seed `42`, CPU-only).

#### Part 1 — Kernel-Level Selective-BEAM Compute Routing (Escalate High-`div` Kernels to `BEAM=4`)

| Checkpoint / Group | Mode | Base OOD Regret | AURC (vs Rand) | **AURC Rel. Red.** (`p_boot`) | **20% Deferral Red.** (`p_boot`) | **50% Deferral Red.** (`p_boot`) | `q_val=0.90` OOD Cov | **Abst./Cov. Regret** (`p_mwu`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `best_jepa_ab2` (Phase 2, 100%) | `latent` | 0.1620 | 0.0871 (0.1620) | **46.2%** (0.0004) | **42.2%** (0.0004) | **74.7%** (0.0004) | 69.1% | **2.89×** (6.4e-10) |
| `best_jepa_ab2` (Phase 2, 100%) | `encoder` | 0.1276 | 0.0819 (0.1276) | **35.9%** (0.0004) | **34.4%** (0.0004) | **68.5%** (0.0004) | 68.7% | **2.08×** (4.7e-06) |
| `JEPA_SSL_finetune` (100%, s42) | `latent` | 0.1695 | 0.0869 (0.1695) | **48.7%** (0.0004) | **41.0%** (0.0004) | **76.9%** (0.0004) | 60.8% | **2.90×** (3.6e-14) |
| `JEPA_scratch` (100%, s42) | `latent` | 0.1491 | 0.0769 (0.1491) | **48.4%** (0.0004) | **45.3%** (0.0004) | **76.1%** (0.0004) | 71.1% | **3.15×** (1.1e-14) |
| `JEPA_SSL_probe` (100%, s42) [100% frozen SSL] | `latent` | 0.2729 | 0.2025 (0.2729) | **25.8%** (0.0004) | **35.4%** (0.0004) | **61.4%** (0.0004) | 68.4% | **1.79×** (7.3e-11) |
| `JEPA_SSL_finetune` (25%, 3-seed med) | `latent` | 0.2011 | 0.1297 (0.2011) | **38.2%** (0.0004) | **37.9%** (0.0004) | **68.3%** (0.0004) | 71.4% | **2.17×** (0.0016) |
| `JEPA_scratch` (25%, 3-seed med) | `latent` | 0.1913 | 0.1168 (0.1913) | **34.2%** (0.0004) | **38.5%** (0.0004) | **67.1%** (0.0004) | 70.4% | **2.19×** (6.0e-05) |
| `JEPA_SSL_probe` (25%, 3-seed med) [100% frozen SSL] | `latent` | 0.2817 | 0.2171 (0.2817) | **27.8%** (0.0004) | **33.9%** (0.0004) | **61.2%** (0.0004) | 73.9% | **1.93×** (7.7e-09) |
| `JEPA_SSL_finetune` (10%, s42) | `latent` | 0.2110 | 0.1573 (0.2110) | **25.4%** (0.0004) | **34.8%** (0.0004) | **64.4%** (0.0004) | 72.9% | **1.85×** (8.3e-05) |
| `JEPA_scratch` (10%, s42) | `latent` | 0.2043 | 0.1449 (0.2043) | **29.0%** (0.0004) | **33.9%** (0.0004) | **65.3%** (0.0004) | 77.0% | **2.07×** (5.5e-06) |
| `JEPA_SSL_probe` (10%, s42) [100% frozen SSL] | `latent` | 0.2930 | 0.2590 (0.2930) | **11.6%** (0.0100) | **26.2%** (0.0048) | **53.4%** (0.176) | 74.8% | **1.36×** (0.0005) |

*Baseline calibration:* Random deferral at 20% / 50% budget yields exactly 20.0% / 50.0% regret reduction; JEPA latent rollout divergence `||ẑ_H − E(G_H)||₂` yields ~2× the regret reduction per deferred kernel—even for 100%-frozen pure-SSL `JEPA_SSL_probe` whose encoder & predictor never saw a runtime label.

#### Part 2 — Per-Candidate Pessimistic Reranking (`score − β·z(div)`): Honest Null Result & Mechanism

| Checkpoint / Group | Mode | Global `β*` (val) | Global Δ Regret (`p_boot`, Δ`<1×`) | Horizon-Norm `β*` (val) | Horizon Δ Regret (`p_boot`, Δ`<1×`) |
|---|---|---:|---|---:|---|
| `best_jepa_ab2` (Phase 2, 100%) | `latent` | `0.00` | +0.0000 (`p=1.000`, +0.00%) | `0.00` | +0.0000 (`p=1.000`, +0.00%) |
| `best_jepa_ab2` (Phase 2, 100%) | `encoder` | `0.02` | +0.0013 (`p=0.591`, +0.11%) | `0.05` | +0.0047 (`p=0.331`, -0.34%) |
| `JEPA_SSL_finetune` (100%, s42) | `latent` | `0.00` | +0.0000 (`p=1.000`, +0.00%) | `0.00` | +0.0000 (`p=1.000`, +0.00%) |
| `JEPA_scratch` (100%, s42) | `latent` | `0.05` | -0.0028 (`p=0.494`, -0.45%) | `0.02` | -0.0010 (`p=0.799`, -0.11%) |
| `JEPA_SSL_probe` (100%, s42) [100% frozen SSL] | `latent` | `0.10` | +0.0119 (`p=0.082`, +0.57%) | `0.05` | -0.0044 (`p=0.435`, -0.23%) |
| `JEPA_SSL_finetune` (25%, 3-seed med) | `latent` | `0.00` | +0.0000 (`p=1.000`, +0.00%) | `0.00` | +0.0000 (`p=1.000`, +0.00%) |
| `JEPA_scratch` (25%, 3-seed med) | `latent` | `0.02` | +0.0032 (`p=0.240`, -0.11%) | `0.02` | -0.0019 (`p=0.627`, -0.23%) |
| `JEPA_SSL_probe` (25%, 3-seed med) [100% frozen SSL] | `latent` | `0.00` | +0.0000 (`p=1.000`, +0.00%) | `0.00` | +0.0000 (`p=1.000`, +0.00%) |
| `JEPA_SSL_finetune` (10%, s42) | `latent` | `0.10` | -0.0079 (`p=0.294`, +0.91%) | `0.10` | -0.0102 (`p=0.188`, +0.91%) |
| `JEPA_scratch` (10%, s42) | `latent` | `0.00` | +0.0000 (`p=1.000`, +0.00%) | `0.00` | +0.0000 (`p=1.000`, +0.00%) |
| `JEPA_SSL_probe` (10%, s42) [100% frozen SSL] | `latent` | `0.02` | -0.0015 (`p=0.714`, +0.00%) | `0.02` | +0.0045 (`p=0.578`, -0.45%) |

- **Why Per-Candidate Pessimism Is Null (Mechanism):** Rollout divergence `div` correlates strongly with both prediction error (`ρ=0.474`, `p=1.0e-49`) and regret (`ρ=0.252`, `p=3.4e-14`), **and also** with the kernel's true oracle speedup (`spearman_div_oracle_best ρ=0.359`, `p=2.9e-28`). Deeper, high-upside schedules carry larger rollout divergence, so penalizing `score − β·div` suppresses high-speedup candidates alongside errors.
- **Within-Family vs. Pooled `<1.0×` Simpson's Paradox:** Pooled `auroc_div_bad_lt1x_or_inv = 0.483` (`<0.50`), yet within every OOD family it is strictly `>0.50`: `llama` AUROC **0.620** (`div_med=3.29`, `<1×=49.0%`, regret `0.083`); `whisper` AUROC **0.526** (`div_med=3.09`, `<1×=34.1%`, regret `0.124`); `moe_synth` AUROC **0.587** (`div_med=4.70`, `<1×=14.5%`, regret `0.276`). Because `moe_synth` simultaneously has the highest divergence, lowest `<1×` rate, and largest oracle speedup, pooling across families flips the sign.
- **Operational Routing Verdict (`q_val=0.90`):** Escalating abstained kernels to `BEAM=4` cuts OOD regret by **56.3%** vs 30.9% random (`Δ=-0.0412`, `p=0.0004`), whereas falling back to `heuristic.py` abandons high-upside `moe_synth` kernels (mean regret rises to `0.6217`, `<1×` delta `+1.7%` vs random). High-`div` kernels should therefore trigger **Selective-BEAM escalation**, not heuristic fallback.

---

## 5. Tier 2 — Closed-Loop Compiler-Code RSI & Whole-Block `@TinyJit` E2E Verification

### 5.1 Round 1 → Round 2 `all(unit-stride)` Coalescing Discovery & Full 881-Kernel OOD Verification

| Patch | Round | Diff (+/−) | Unit/Replay (Δ Sched) | 5-Seed Num | Valid n (Changed) | **Geomean All× [95% CI]** | Geomean Changed× | **TW All× (`Σbase/Σpatch`)** | TW Changed× | `llama` Geo× / TW× | `whisper` Geo× / TW× | `moe_synth` Geo× / TW× |
|---|---|---:|---:|---:|---:|---|---:|---:|---:|---|---|---|
| `p1-tc-multi-reduce` | `R2` | +6/−3 | ✅ (33) | ❌ (10/33 fail) | 866 (23) | **1.0494× [1.0289, 1.0731]** | 6.083× | **1.0082×** | 4.555× | 1.1573× / 1.2035× | 0.9993× / 0.9996× | 0.9990× / 0.9993× |
| `p4-group-reduce-warp` | `R2` | +7/−4 | ✅ (85) | ✅ (0/85 fail) | 876 (85) | **1.0196× [1.0134, 1.0261]** | 1.226× | **1.0003×** | 1.104× | 1.0178× / 1.0000× | 1.0415× / 1.0000× | 1.0019× / 1.0003× |
| `p2-p4-group-reduce` | `R1` | +11/−5 | ✅ (127) | ❌ (1/127 fail) | 876 (127) | **1.0235× [1.0029, 1.0439]** | 1.186× | **0.9947×** | 0.343× | 1.0010× / 0.9236× | 1.0804× / 1.0196× | 0.9965× / 1.0001× |
| `p2-p4-coalesced` | `R2` | +13/−5 | ✅ (109) | ✅ (0/109 fail) | 876 (109) | **1.0507× [1.0369, 1.0656]** | 1.481× | **1.0013×** | 2.292× | 1.0683× / 1.0022× | 1.0853× / 1.0210× | 1.0040× / 1.0003× |
| `combined-p1-p2-p4` | `R1` | +17/−8 | ✅ (160) | ❌ (11/160 fail) | 866 (150) | **1.0762× [1.0458, 1.1091]** | 1.523× | **1.0022×** | 1.283× | 1.1566× / 1.0436× | 1.0802× / 1.0208× | 1.0016× / 0.9990× |
| `combined-v2-coalesced` | `R2` | +19/−8 | ✅ (142) | ❌ (10/142 fail) | 866 (132) | **1.1043× [1.0786, 1.1330]** | 1.900× | **1.0095×** | 3.968× | 1.2398× / 1.2071× | 1.0885× / 1.0206× | 1.0021× / 0.9996× |

- **Informational `n=876` (including the 10 `fp64`-verified SwiGLU TC kernels, geomean 1.6378×, TW 1.7443×):** `combined-v2-coalesced` reaches **1.1092×** overall geomean (**1.0209×** TW), and on `llama` (`n=299`) **1.2514×** geomean / **1.3506×** time-weighted.

#### `screen60` Screening Gate Ledger (Including Rejected Patches `p3-elemwise-upcast` & `p5-tc-padded`)

| Patch | Stage (n) | Diff (+/−) | A: Diff | B: Unit & Replay | C: 5-Seed Num | D: OOD Perf | Accepted | Changed Sched | Geomean× [95% CI] | Time-Weighted× (`Σbase/Σpatch`) | Notes / Fail Reason |
|---|---|---:|:---:|:---:|:---:|:---:|:---:|---:|---|---:|---|
| `p1-tc-multi-reduce` | `screen60` (60) | +7/−4 | ✅ | ✅ | ✅ | ✅ | **✅** | 6 | 1.0692× [0.9846, 1.2125] | 1.0080× | All gates passed |
| `p2-group-reduce` | `screen60` (60) | +4/−1 | ✅ | ✅ | ✅ | ✅ | **✅** | 3 | 1.0255× [0.9892, 1.0788] | 1.0007× | All gates passed |
| `p3-elemwise-upcast` | `screen60` (60) | +3/−1 | ✅ | ✅ | ✅ | ❌ | **❌** | 3 | 0.9955× [0.9818, 1.0087] | 1.0003× | ood_perf: geomean 0.9955 <= 1.005 |
| `p4-group-reduce-warp` | `screen60` (60) | +7/−4 | ✅ | ✅ | ✅ | ✅ | **✅** | 9 | 1.0106× [0.9914, 1.0317] | 1.0006× | All gates passed |
| `p5-tc-padded` | `screen60` (60) | +15/−3 | ✅ | ✅ | ❌ | ❌ | **❌** | 8 | — | — | numerical_5seed: 1 kernel(s) failed the 5-seed noopt check; ood_perf: prior gate failed (short-circuit) |
| `combined-p1-p2-p4` | `screen60` (60) | +18/−9 | ✅ | ✅ | ✅ | ✅ | **✅** | 18 | 1.1429× [1.0300, 1.3056] | 1.0083× | All gates passed |

### 5.2 Exact-`fp64` CUDA Oracle Precision Audit Rollup (**25/25** Closer to `fp64`, **0** Suspect Bugs)

| Audit Scope | Artifact | Selected | OK | `benign_rounding` | `suspect_bug` | Closer to `fp64` than `noopt` |
|---|---|---:|---:|---:|---:|---:|
| Phase 2 `JEPA_BEAM` TC schedules | `runs/tier2/tc_fp64_phase2.json` | 8 | 8 | 8 | 0 | **8/8** |
| Tier 2 `p1-tc-multi-reduce` (`screen60`) | `runs/tier2/tc_fp64_p1.json` | 6 | 6 | 6 | 0 | **6/6** |
| Tier 2 `full_ood` 10 SwiGLU TC kernels | `runs/tier2/tc_fp64_full_ood_swiglu.json` | 10 | 10 | 10 | 0 | **10/10** |
| Stock pinned tinygrad baseline TC kernel | `runs/tier2/tc_fp64_stock_baseline_5.json` | 1 | 1 | 1 | 0 | **1/1** |
| **TOTAL (All Audited TC Schedules)** | **4 oracle JSONs** | **25** | **25** | **25** | **0** | **25/25** |

### 5.2a Tier 2 `p1-tc-multi-reduce` Exact-`fp64` Kernel Breakdown (`tc_fp64_p1.json`)

- **Source:** `runs/tier2/tc_fp64_p1.json` (audited: `src/runs/tier2/verify_screen60_p1-tc-multi-reduce.json`) · **Ref:** `f64` on `CUDA` · **Seeds:** `[0, 1, 2]`
- **Summary:** **6/6** TC schedules closer to `fp64` than `noopt` · **6/6** `benign_rounding` · **0** `suspect_bug`.

| Kernel | Family | Out Dtype | `err(tc, noopt)` | `err(tc, fp64)` | `err(noopt, fp64)` | Rel `tc/fp64` | Max ULP (TC) | Max ULP (NoOpt) | Frac TC Closer | Closer to `fp64` | Verdict |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|:---:|---|
| `93d5abd3e30a` | llama | `f16` | 0.125 | 0.108 | 0.108 | 0.000745 | 2.09 | 57.53 | 34.7% | ✅ | `benign_rounding` |
| `c86231976863` | llama | `bf16` | 0.00781 | 0.00536 | 0.00556 | 0.00407 | 124.22 | 132.96 | 26.1% | ✅ | `benign_rounding` |
| `b1f60e5498ad` | llama | `bf16` | 1 | 0.931 | 0.931 | 0.00698 | 1.53 | 54.89 | 34.7% | ✅ | `benign_rounding` |
| `3e8ff9e26521` | llama | `f16` | 0.0312 | 0.0316 | 0.0316 | 0.000469 | 81.09 | 84.28 | 27.3% | ✅ | `benign_rounding` |
| `2380ab874e3e` | llama | `f16` | 0.000977 | 0.000596 | 0.000704 | 0.000499 | 106.99 | 124.78 | 26.2% | ✅ | `benign_rounding` |
| `8375b42e73b4` | whisper | `bf16` | 0.25 | 0.125 | 0.17 | 0.00261 | 0.51 | 71.81 | 42.0% | ✅ | `benign_rounding` |

### 5.3 Whole-Block `@TinyJit` E2E Throughput & Compile Delta

#### Cross-Patch E2E Summary (`e2e_*.json`)

| Patch | Valid Rows | JIT Bit-Exact | Total Step (Valid: base → patch ms) | Total Speedup× (Valid) | Geomean× (Valid) | Allclose Rows | Median Compile Δ% |
|---|---:|:---:|---|---:|---:|---:|---:|
| `p1-tc-multi-reduce` | 10/10 | ✅ | 450.55 → 416.74 | **1.0811×** | 1.1364× | 10/10 | +0.4% |
| `p2-group-reduce` | 8/10 | ❌ | 369.72 → 366.48 | **1.0089×** | 1.0042× | 10/10 | +0.1% |
| `p4-group-reduce-warp` | 10/10 | ✅ | 451.41 → 455.15 | **0.9918×** | 0.9965× | 10/10 | -2.0% |
| `p2-p4-group-reduce` | 10/10 | ✅ | 453.67 → 453.05 | **1.0014×** | 1.0010× | 10/10 | +1.2% |
| `p2-p4-coalesced` | 10/10 | ✅ | 446.55 → 451.31 | **0.9895×** | 0.9953× | 10/10 | -0.1% |
| `combined-p1-p2-p4` | 10/10 | ✅ | 447.80 → 422.94 | **1.0588×** | 1.1305× | 10/10 | +1.4% |
| `combined-v2-coalesced` | 10/10 | ✅ | 451.91 → 422.21 | **1.0703×** | 1.1340× | 10/10 | +1.2% |

#### Detailed Whole-Block `@TinyJit` Results — `combined-v2-coalesced` (`e2e_combined-v2-coalesced.json`)

| Workload | Family (OOD) | Dtype | Base Step ms (med ± IQR) | Patch Step ms (med ± IQR) | Speedup× | Compile s (base → patch, Δ%) | Max Err | Allclose | Dtype | JIT Bit-Exact | Valid |
|---|---|---|---:|---:|---:|---:|---:|:---:|:---:|:---:|:---:|
| `llama_block_fwd` | `llama` (OOD) | `bf16` | 34.120 ± 0.021 | 17.935 ± 0.042 | **1.9024×** | 0.44 → 0.57 (+29.1%) | 0.0156 | ✅ | ✅ | ✅ | ✅ |
| `llama_block_fwd` | `llama` (OOD) | `fp32` | 48.566 ± 0.050 | 48.594 ± 0.049 | **0.9994×** | 0.39 → 0.39 (-1.0%) | 1.65e-06 | ✅ | ✅ | ✅ | ✅ |
| `llama_block_fwd_bwd` | `llama` (OOD) | `bf16` | 29.322 ± 0.049 | 15.849 ± 0.103 | **1.8501×** | 0.78 → 0.94 (+21.2%) | 0.0117 | ✅ | ✅ | ✅ | ✅ |
| `llama_block_fwd_bwd` | `llama` (OOD) | `fp32` | 57.775 ± 0.053 | 57.787 ± 0.057 | **0.9998×** | 0.68 → 0.69 (+1.3%) | 2.33e-10 | ✅ | ✅ | ✅ | ✅ |
| `whisper_block_fwd` | `whisper` (OOD) | `bf16` | 14.512 ± 0.013 | 14.515 ± 0.007 | **0.9998×** | 0.30 → 0.29 (-4.1%) | 0 | ✅ | ✅ | ✅ | ✅ |
| `whisper_block_fwd` | `whisper` (OOD) | `fp32` | 12.191 ± 0.043 | 12.181 ± 0.026 | **1.0009×** | 0.27 → 0.29 (+6.2%) | 0 | ✅ | ✅ | ✅ | ✅ |
| `resnet_block_fwd` | `resnet` (ID) | `bf16` | 2.043 ± 0.007 | 2.047 ± 0.006 | **0.9982×** | 0.43 → 0.42 (-0.3%) | 0 | ✅ | ✅ | ✅ | ✅ |
| `resnet_block_fwd` | `resnet` (ID) | `fp32` | 3.034 ± 0.017 | 3.039 ± 0.015 | **0.9983×** | 0.36 → 0.36 (-0.2%) | 0 | ✅ | ✅ | ✅ | ✅ |
| `moe_block_fwd` | `moe_synth` (OOD) | `bf16` | 105.113 ± 7.208 | 104.179 ± 7.730 | **1.0090×** | 0.41 → 0.41 (+1.0%) | 0 | ✅ | ✅ | ✅ | ✅ |
| `moe_block_fwd` | `moe_synth` (OOD) | `fp32` | 145.226 ± 10.124 | 146.089 ± 10.127 | **0.9941×** | 0.41 → 0.43 (+5.1%) | 0 | ✅ | ✅ | ✅ | ✅ |

#### Cross-Patch E2E Speedup× Matrix

| Workload | Dtype | `p1-tc-multi-reduce` | `p2-group-reduce` | `p4-group-reduce-warp` | `p2-p4-group-reduce` | `p2-p4-coalesced` | `combined-p1-p2-p4` | `combined-v2-coalesced` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `llama_block_fwd` | `bf16` | 1.8916× | 1.0038× | 1.0001× | 1.0031× | 1.0031× | 1.9024× | 1.9024× |
| `llama_block_fwd` | `fp32` | 0.9997× | 0.9987× | 0.9997× | 0.9990× | 0.9992× | 0.9992× | 0.9994× |
| `llama_block_fwd_bwd` | `bf16` | 1.8505× | 0.9977× | 0.9999× | 0.9971× | 0.9996× | 1.8419× | 1.8501× |
| `llama_block_fwd_bwd` | `fp32` | 1.0001× | 0.9989× | 0.9998× | 0.9989× | 0.9999× | 0.9989× | 0.9998× |
| `whisper_block_fwd` | `bf16` | 0.9996× | 1.0001× | 0.9992× | 0.9997× | 1.0000× | 0.9999× | 0.9998× |
| `whisper_block_fwd` | `fp32` | 0.9995× | 1.0014× | 0.9986× | 0.9979× | 0.9993× | 1.0010× | 1.0009× |
| `resnet_block_fwd` | `bf16` | 0.9987× | 0.9981× | 0.9984× | 0.9951× | 0.9984× | 1.0000× | 0.9982× |
| `resnet_block_fwd` | `fp32` | 0.9993× | 1.0019× | 0.9986× | 1.0033× | 1.0007× | 1.0032× | 0.9983× |
| `moe_block_fwd` | `bf16` | 0.9964× | 1.0294× | 0.9847× | 1.0408× | 0.9514× | 1.0091× | 1.0090× |
| `moe_block_fwd` | `fp32` | 1.0331× | 1.0008× | 0.9860× | 0.9767× | 1.0021× | 0.9621× | 0.9941× |

#### 5.3a `DEV=CUDA:PTX` Backend Verification — `rsi/combined-v2-coalesced` (`e2e_combined-v2-coalesced_ptx.json`)

- **Summary (`DEV=CUDA:PTX`):** **10/10** valid & JIT bit-exact (✅) · **Total step time:** 715.29 → 713.21 ms (**1.0029×**) · **Geomean:** **1.0016×** · **Zero regressions (`min–max` speedup):** `0.9992×–1.0112×` · **Compile-time Δ range:** `-45.7%` to `-10.7%` (median `-24.5%`).

| Workload | Dtype | PTX Base ms | PTX Patch ms | PTX Speedup× | PTX Compile Δ% | `DEV=CUDA` (NVRTC) Patch ms | PTX / NVRTC Ratio | Valid & Bit-Exact |
|---|---|---:|---:|---:|---:|---:|---:|:---:|
| `llama_block_fwd` | `bf16` | 93.449 | 93.384 | 1.0007× | -30.7% | 17.935 | 5.21× | ✅ |
| `llama_block_fwd` | `fp32` | 48.363 | 48.403 | 0.9992× | -15.3% | 48.594 | 1.00× | ✅ |
| `llama_block_fwd_bwd` | `bf16` | 96.567 | 96.587 | 0.9998× | -45.7% | 15.849 | 6.09× | ✅ |
| `llama_block_fwd_bwd` | `fp32` | 55.510 | 55.360 | 1.0027× | -31.3% | 57.787 | 0.96× | ✅ |
| `whisper_block_fwd` | `bf16` | 23.117 | 23.129 | 0.9995× | -18.2% | 14.515 | 1.59× | ✅ |
| `whisper_block_fwd` | `fp32` | 12.230 | 12.210 | 1.0016× | -37.9% | 12.181 | 1.00× | ✅ |
| `resnet_block_fwd` | `bf16` | 3.629 | 3.626 | 1.0009× | -35.9% | 2.047 | 1.77× | ✅ |
| `resnet_block_fwd` | `fp32` | 3.036 | 3.034 | 1.0006× | -10.7% | 3.039 | 1.00× | ✅ |
| `moe_block_fwd` | `bf16` | 207.492 | 207.483 | 1.0000× | -16.2% | 104.179 | 1.99× | ✅ |
| `moe_block_fwd` | `fp32` | 171.900 | 169.994 | 1.0112× | -12.6% | 146.089 | 1.16× | ✅ |

*Blackwell TC Lowering Note:* Under `DEV=CUDA:PTX`, tinygrad's PTX path does not emit Blackwell `sm_120` tensor-core WMMA/MMA lowering for these multi-reduce bf16 GEMMs (`llama_block_fwd bf16`: **93.38 ms** on `DEV=CUDA:PTX` vs **17.94 ms** on `DEV=CUDA` NVRTC — **5.21×** slower), so `rsi/combined-v2-coalesced` safely falls through with zero regressions and faster PTX compile times across all 10 workloads.

### 5.4 Outer-Loop Re-Baseline — Searcher Gain Absorbed into Zero-Search Compiler Heuristics

| View / Family | n | `combined-v2` Geo× | Upper Bound Geo× | **% Log-Speedup Absorbed** | Remaining Headroom (Oracle) |
|---|---:|---:|---:|---:|---:|
| **View B: Full OOD vs `traces.lance` best (All)** | 866 | 1.1043× | 2.7395× | **9.84%** | 2.591× |
| View B: `llama` vs `traces.lance` best | 289 | 1.2398× | 1.6647× | **42.17%** | 1.517× |
| View B: `whisper` vs `traces.lance` best | 273 | 1.0885× | 1.8824× | **13.40%** | 1.738× |
| View B: `moe_synth` vs `traces.lance` best | 304 | 1.0021× | 6.1613× | **0.11%** | 6.171× |
| **View A: Phase 2 `n=58` vs `JEPA_BEAM` (All)** | 58 | 1.1486× | 3.2024× | **11.90%** | 2.822× |
| View A (`n=58`): `llama` vs `JEPA_BEAM` | 20 | 1.3803× | 2.3722× | **37.31%** | 1.765× |
| View A (`n=58`): `whisper` vs `JEPA_BEAM` | 20 | 1.1015× | 2.6047× | **10.10%** | 2.383× |
| View A (`n=58`): `moe_synth` vs `JEPA_BEAM` | 18 | 0.9811× | 5.6233× | **-1.10%** | 5.732× |

#### Next-Round RSI Roadmap (Kernels with `≥1.25×` Remaining Headroom: 554 → 505 after `combined-v2-coalesced`)

| Winner Op Signature | Kernels (`≥1.25×` left) | Geomean Remaining Headroom | Potential Time Saved (ms) | Family Split (`llama` / `whisper` / `moe_synth`) |
|---|---:|---:|---:|---|
| `SPLIT_LOCAL_UPCAST` | 243 | 3.184× | 4889.14 | 92 / 70 / 81 |
| `PADTO` | 135 | 4.495× | 545.01 | 13 / 14 / 108 |
| `TC` | 116 | 15.054× | 4845.34 | 16 / 36 / 64 |
| `SWAP` | 11 | 2.889× | 82.60 | 4 / 1 / 6 |

### 5.5 `p5-tc-padded` & `BEAM=4` Numerical Failure Diagnosis (`tinygrad_tc_pad_bug_report.md`)

- **Report:** `runs/tier2/tinygrad_tc_pad_bug_report.md` — Verdict: no upstream tinygrad codegen bug was found. Do NOT file a TC-padding issue on this evidence.

| Kernel Prefix | Simulated Outputs | Tolerance Failures | Fail Rate | Simulated Max Abs Err |
|---|---:|---:|---:|---:|
| `b7c42` | 149,184 | 187 | 0.1253% | 8 |
| `941cb` | 153,069 | 3 | 0.0020% | 0.00317 |

---

# tiny-rsi v2 Results (auto-ingested from `runs/v2/`)

v2 status: **Complete**. All v2 thrusts (V2-A through V2-D, including 3-GPU live selective/V2-B search and all 4/4 LOGO folds) are complete and recomputed directly from SHA-256-tracked JSON artifacts.

## V2-A — Live `Selective-JEPA_BEAM` & `JEPA_SSL_finetune` (multi-GPU)

Every number below is recomputed per kernel from `runs/v2/selective_*/search_bench_*.json` (+ v1 `K=4` references): geomean speedup vs `heuristic.py`; `wall %` = Σ method wall / Σ `BEAM=4` wall on the same kernels; `% valid BEAM=4` = geomean(`beam4_best_us / method_best_us`) over `BEAM=4`-valid kernels. Runs whose kernel set does not yet cover the reference set (still-running jobs) are listed but excluded from dominance claims.

### RTX 5060 Ti — n=60 OOD kernels (`BEAM=4` reference 3.037×, valid 58/60)

| Run | Mode | top-K | Selective | Geomean speedup | % valid `BEAM=4` | Wall % of `BEAM=4` | Wall (s) | Escalated | n |
|---|---|---|---|---|---|---|---|---|---|
| `v2b_ms_s42_latent_k4_cal` | `latent_rollout` | 4 | off | **2.970×** | 97.1% | 8.1% | 159 | 0/60 | 60 |
| `jepa_ab2_encoder_k4_cal` | `encoder_score` | 4 | off | **3.438×** | 105.4% | 12.3% | 242 | 0/60 | 60 |
| `v2b_ms_s42_encoder_k4_cal` | `encoder_score` | 4 | off | **3.136×** | 102.7% | 12.7% | 250 | 0/60 | 60 |
| `jepa_ssl_f1_s42_enc_k4_cal` | `encoder_score` | 4 | off | **2.993×** | 97.0% | 13.6% | 266 | 0/60 | 60 |
| `jepa_ab2_enc_k4_sel_expk8_q95` | `encoder_score` | 4 | expand_k q0.95 | **3.501×** | 106.9% | 16.0% | 313 | 28/60 | 60 |
| `supervised_ab2_encoder_k4_cal` | `encoder_score` | 4 | off | **3.297×** | 102.0% | 16.7% | 327 | 0/60 | 60 |
| `jepa_ab2_enc_k4_sel_expk8_q90` | `encoder_score` | 4 | expand_k q0.90 | **3.538×** | 108.2% | 17.6% | 344 | 33/60 | 60 |
| `jepa_ssl_f1_s42_enc_k4_sel_expk8_q90` | `encoder_score` | 4 | expand_k q0.90 | **3.151×** | 102.3% | 18.3% | 357 | 32/60 | 60 |
| `jepa_ab2_enc_k8_cal` | `encoder_score` | 8 | off | **3.539×** | 108.8% | 18.4% | 360 | 0/60 | 60 |
| `supervised_ab2_enc_k8_cal` | `encoder_score` | 8 | off | **3.486×** | 107.6% | 26.0% | 510 | 0/60 | 60 |
| `jepa_ab2_enc_k4_sel_beam_q95` | `encoder_score` | 4 | escalate_beam4 q0.95 | **3.241×** | 110.9% | 58.4% | 1145 | 28/60 | 60 |
| `jepa_ab2_lat_k4_sel_beam_q90` | `latent_rollout` | 4 | escalate_beam4 q0.90 | **3.114×** | 106.7% | 70.8% | 1386 | 41/60 | 60 |
| `jepa_ab2_enc_k4_sel_beam_q90` | `encoder_score` | 4 | escalate_beam4 q0.90 | **3.286×** | 112.7% | 73.8% | 1446 | 33/60 | 60 |
| `jepa_ssl_f1_s42_enc_k4_sel_beam_q90` | `encoder_score` | 4 | escalate_beam4 q0.90 | **3.209×** | 109.6% | 74.3% | 1455 | 32/60 | 60 |

- **`expand_k` vs `escalate_beam4` (`jepa_ab2_enc_k4_sel_expk8_q90` vs `jepa_ab2_enc_k4_sel_beam_q90`):** 3.538× in 17.6% wall vs 3.286× in 73.8% wall — `expand_k` **strictly dominates**. Escalation fired on 33/60 (55.0%) test kernels vs a calibrated validation abstain rate of 10.1%: the search scores `H=6` rollouts, deeper than the `H<=4` validation traces used to calibrate τ, so latent divergence is inflated and over-escalates to costly `BEAM=4`, whereas `expand_k` only widens top-K and stays cheap.
- **`expand_k` vs `escalate_beam4` (`jepa_ab2_enc_k4_sel_expk8_q95` vs `jepa_ab2_enc_k4_sel_beam_q95`):** 3.501× in 16.0% wall vs 3.241× in 58.4% wall — `expand_k` **strictly dominates**. Escalation fired on 28/60 (46.7%) test kernels vs a calibrated validation abstain rate of 5.1%: the search scores `H=6` rollouts, deeper than the `H<=4` validation traces used to calibrate τ, so latent divergence is inflated and over-escalates to costly `BEAM=4`, whereas `expand_k` only widens top-K and stays cheap.
- **`expand_k` vs `escalate_beam4` (`jepa_ssl_f1_s42_enc_k4_sel_expk8_q90` vs `jepa_ssl_f1_s42_enc_k4_sel_beam_q90`):** 3.151× in 18.3% wall vs 3.209× in 74.3% wall — `expand_k` does not dominate. Escalation fired on 32/60 (53.3%) test kernels vs a calibrated validation abstain rate of 10.1%: the search scores `H=6` rollouts, deeper than the `H<=4` validation traces used to calibrate τ, so latent divergence is inflated and over-escalates to costly `BEAM=4`, whereas `expand_k` only widens top-K and stays cheap.
- **Best selective run:** `jepa_ab2_enc_k4_sel_expk8_q90` = **3.538×** (108.2% of valid `BEAM=4`) in **17.6%** wall, capturing **99.96%** of all-kernels `K=8` (3.539× in 18.4% wall).
- **Strict Pareto dominance over `B2_AB2 K=8`:** `jepa_ab2_enc_k4_sel_expk8_q95` 3.501× / 16.0% vs 3.486× / 26.0% (**+0.4%** geomean in **38.7%** less wall time); all dominators: `jepa_ab2_enc_k4_sel_expk8_q90`, `jepa_ab2_enc_k4_sel_expk8_q95`.
- **V2-B live open-loop `latent_rollout`** (`v2b_ms_s42_latent_k4_cal`): **2.970×** (97.1% of valid `BEAM=4`) in **8.1%** wall (159 s) vs `encoder_score` on the same checkpoint 3.136× (12.7% wall); vs `B2_AB2 K=4` 3.297× in 16.7% wall (trails it, 2.06× less wall-clock); vs `B2_AB2 K=8` 3.486× in 26.0% wall (trails it, 3.22× less wall-clock). No post-opt graph re-encoding is needed in latent mode.
- Strict dominance pairs on this target: 41 (full list in `--json-out`).

### Colab L4 — n=60 OOD kernels (`BEAM=4` reference 2.807×, valid 57/60)

| Run | Mode | top-K | Selective | Geomean speedup | % valid `BEAM=4` | Wall % of `BEAM=4` | Wall (s) | Escalated | n |
|---|---|---|---|---|---|---|---|---|---|
| `v2b_ms_s42_latent_k4_cal` | `latent_rollout` | 4 | off | **2.408×** | 86.7% | 11.2% | 416 | 0/60 | 60 |
| `v2b_ms_s42_encoder_k4_cal` | `encoder_score` | 4 | off | **2.355×** | 87.9% | 14.8% | 552 | 0/60 | 60 |
| `jepa_ab2_encoder_k4_cal` | `encoder_score` | 4 | off | **2.626×** | 93.9% | 15.1% | 563 | 0/60 | 60 |
| `jepa_ssl_f1_s42_enc_k4_cal` | `encoder_score` | 4 | off | **2.364×** | 84.7% | 15.9% | 595 | 0/60 | 60 |
| `jepa_ab2_enc_k4_sel_expk8_q95` | `encoder_score` | 4 | expand_k q0.95 | **2.624×** | 94.3% | 20.1% | 751 | 27/60 | 60 |
| `jepa_ab2_enc_k4_sel_expk8_q90` | `encoder_score` | 4 | expand_k q0.90 | **2.592×** | 93.5% | 20.3% | 758 | 33/60 | 60 |
| `jepa_ab2_enc_k8_cal` | `encoder_score` | 8 | off | **2.586×** | 92.2% | 21.5% | 801 | 0/60 | 60 |
| `jepa_ssl_f1_s42_enc_k4_sel_expk8_q90` | `encoder_score` | 4 | expand_k q0.90 | **2.394×** | 85.6% | 21.5% | 801 | 32/60 | 60 |
| `supervised_ab2_encoder_k4_cal` | `encoder_score` | 4 | off | **2.246×** | 80.0% | 21.8% | 813 | 0/60 | 60 |
| `supervised_ab2_enc_k8_cal` | `encoder_score` | 8 | off | **2.406×** | 85.9% | 35.3% | 1319 | 0/60 | 60 |

- **Best selective run:** `jepa_ab2_enc_k4_sel_expk8_q95` = **2.624×** (94.3% of valid `BEAM=4`) in **20.1%** wall, capturing **101.48%** of all-kernels `K=8` (2.586× in 21.5% wall).
- **Strict Pareto dominance over `B2_AB2 K=8`:** `jepa_ab2_enc_k4_sel_expk8_q95` 2.624× / 20.1% vs 2.406× / 35.3% (**+9.1%** geomean in **43.1%** less wall time); all dominators: `jepa_ab2_enc_k4_sel_expk8_q90`, `jepa_ab2_enc_k4_sel_expk8_q95`.
- **V2-B live open-loop `latent_rollout`** (`v2b_ms_s42_latent_k4_cal`): **2.408×** (86.7% of valid `BEAM=4`) in **11.2%** wall (416 s) vs `encoder_score` on the same checkpoint 2.355× (14.8% wall); vs `B2_AB2 K=4` 2.246× in 21.8% wall (beats it, 1.95× less wall-clock); vs `B2_AB2 K=8` 2.406× in 35.3% wall (beats it, 3.17× less wall-clock). No post-opt graph re-encoding is needed in latent mode.
- Strict dominance pairs on this target: 27 (full list in `--json-out`).

### Colab A100 — n=60 OOD kernels (`BEAM=4` reference 3.311×, valid 21/60)

| Run | Mode | top-K | Selective | Geomean speedup | % valid `BEAM=4` | Wall % of `BEAM=4` | Wall (s) | Escalated | n |
|---|---|---|---|---|---|---|---|---|---|
| `v2b_ms_s42_latent_k4_cal` | `latent_rollout` | 4 | off | **2.594×** | 80.5% | 13.9% | 378 | 0/60 | 60 |
| `v2b_ms_s42_encoder_k4_cal` | `encoder_score` | 4 | off | **2.546×** | 88.1% | 19.4% | 528 | 0/60 | 60 |
| `jepa_ab2_encoder_k4_cal` | `encoder_score` | 4 | off | **2.764×** | 90.1% | 19.8% | 539 | 0/60 | 60 |
| `jepa_ssl_f1_s42_enc_k4_cal` | `encoder_score` | 4 | off | **2.328×** | 73.9% | 23.3% | 633 | 0/60 | 60 |
| `jepa_ab2_enc_k4_sel_expk8_q95` | `encoder_score` | 4 | expand_k q0.95 | **2.687×** | 92.3% | 25.0% | 680 | 28/60 | 60 |
| `jepa_ab2_enc_k4_sel_expk8_q90` | `encoder_score` | 4 | expand_k q0.90 | **2.842×** | 97.4% | 25.6% | 697 | 31/60 | 60 |
| `jepa_ab2_enc_k8_cal` | `encoder_score` | 8 | off | **2.978×** | 96.4% | 27.5% | 748 | 0/60 | 60 |
| `supervised_ab2_encoder_k4_cal` | `encoder_score` | 4 | off | **2.232×** | 61.3% | 29.7% | 808 | 0/60 | 60 |
| `jepa_ssl_f1_s42_enc_k4_sel_expk8_q90` | `encoder_score` | 4 | expand_k q0.90 | **2.419×** | 78.2% | 30.7% | 837 | 32/60 | 60 |
| `supervised_ab2_enc_k8_cal` | `encoder_score` | 8 | off | **2.547×** | 68.4% | 47.7% | 1298 | 0/60 | 60 |

- **Best selective run:** `jepa_ab2_enc_k4_sel_expk8_q90` = **2.842×** (97.4% of valid `BEAM=4`) in **25.6%** wall, capturing **95.44%** of all-kernels `K=8` (2.978× in 27.5% wall).
- **Strict Pareto dominance over `B2_AB2 K=8`:** `jepa_ab2_enc_k4_sel_expk8_q95` 2.687× / 25.0% vs 2.547× / 47.7% (**+5.5%** geomean in **47.6%** less wall time); all dominators: `jepa_ab2_enc_k4_sel_expk8_q90`, `jepa_ab2_enc_k4_sel_expk8_q95`.
- **V2-B live open-loop `latent_rollout`** (`v2b_ms_s42_latent_k4_cal`): **2.594×** (80.5% of valid `BEAM=4`) in **13.9%** wall (378 s) vs `encoder_score` on the same checkpoint 2.546× (19.4% wall); vs `B2_AB2 K=4` 2.232× in 29.7% wall (beats it, 2.14× less wall-clock); vs `B2_AB2 K=8` 2.547× in 47.7% wall (beats it, 3.44× less wall-clock). No post-opt graph re-encoding is needed in latent mode.
- Strict dominance pairs on this target: 23 (full list in `--json-out`).

## V2-B — `GraphJEPA-V2-MultiStep` Open-Loop Latent Planning

Source: `runs/v2/multistep/a100_v2b/v2_multistep_summary.json` + 5 per-run `summary.json`. Selection on val `latent_rollout` regret H1–4 only; test OOD = llama/whisper/moe_synth (never used for selection). Mean ± std (median) over seeds; v1 references are the Phase 2 `jepa_ab2` rows recomputed above.

| Group | Seeds | Mode | OOD regret H1–4 ↓ | OOD row Spearman ρ ↑ | OOD valid AUROC ↑ | Val regret H1–4 |
|---|---|---|---|---|---|---|
| `main` | 42, 43, 44 | `latent_rollout` | 0.1027 ± 0.0033 (0.1030) | 0.7280 ± 0.0027 (0.7289) | 0.9308 ± 0.0157 (0.9243) | 0.0459 ± 0.0030 (0.0466) |
| `main` | 42, 43, 44 | `encoder_score` | 0.0905 ± 0.0035 (0.0895) | 0.7349 ± 0.0055 (0.7343) | 0.9343 ± 0.0166 (0.9259) | 0.0457 ± 0.0045 (0.0449) |
| `ablation_init_scratch` | 42 | `latent_rollout` | 0.1092 | 0.7043 | 0.9196 | 0.0471 |
| `ablation_init_scratch` | 42 | `encoder_score` | 0.0900 | 0.7150 | 0.9290 | 0.0455 |
| `ablation_horizon_weights` | 42 | `latent_rollout` | 0.1016 | 0.7257 | 0.9406 | 0.0466 |
| `ablation_horizon_weights` | 42 | `encoder_score` | 0.0934 | 0.7349 | 0.9494 | 0.0483 |
| v1 `jepa_ab2` `latent_rollout` | 42 | — | 0.1042 | 0.7082 | 0.9013 | — |
| v1 `jepa_ab2` `encoder_score` | 42 | — | 0.0872 | 0.7191 | 0.9039 | — |
| v1 `B2_AB2` | 42 | — | 0.0842 | 0.7232 | 0.9531 | — |

- **Open-loop ranking:** test-OOD `latent_rollout` Spearman ρ 0.7082 (v1) → **0.7280** (v2 mean of 3 seeds), surpassing v1 `encoder_score` 0.7191.
- **Validity AUROC:** 0.9013 (v1 latent) → **0.9308** (best seed 0.9487).
- **SSL init vs scratch:** OOD latent regret H1–4 0.1027 vs 0.1092 (**-6.0%**).
- Remaining offline gap (median regret, latent − encoder) on test OOD: 0.0135 — yet live cross-GPU search (V2-A tables, Colab L4 & A100) shows `latent_rollout` already beats same-checkpoint `encoder_score` and `B2_AB2 K=8` in >3× less wall time.

| Run | Init | Seed | Best epoch | OOD regret H1 / H2 / H3 / H4 (latent) |
|---|---|---|---|---|
| `ms_scratch_uniform_s42` | scratch | 42 | 28 | 0.0363 / 0.0908 / 0.1406 / 0.1690 |
| `ms_ssl_hw-upweight_s42` | ssl | 42 | 19 | 0.0266 / 0.0811 / 0.1344 / 0.1644 |
| `ms_ssl_uniform_s42` | ssl | 42 | 33 | 0.0251 / 0.0897 / 0.1389 / 0.1696 |
| `ms_ssl_uniform_s43` | ssl | 43 | 33 | 0.0315 / 0.0865 / 0.1369 / 0.1570 |
| `ms_ssl_uniform_s44` | ssl | 44 | 18 | 0.0288 / 0.0824 / 0.1294 / 0.1563 |

## V2-C — Multi-GPU 3-Architecture Foundation Data, Cross-Vendor Apple Metal & LOGO

- **3-arch CUDA merge** (`runs/v2/merge_summary_3gpu.json`): **112,011** rows = 89,986 `sm_120` (1 GPU id, 2,201 kernels) + 13,094 `sm_80` (2 GPU ids, 350 kernels) + 8,931 `sm_89` (1 GPU id, 250 kernels); dropped corrupt-timing rows 0, dry-run False, `splits.json` unchanged: **True** (829 duplicate-key warnings kept & logged).

### Cross-vendor zero-shot transfer: CUDA `sm_120` → `apple-m1-max-24c` (`metal`)

| Method | n | Geomean vs heuristic | % of `BEAM=4` | Slot-0 geomean (valid) | Bad-candidate rate | Wall % of `BEAM=4` |
|---|---|---|---|---|---|---|
| `jepa_ab2_encoder_k4_cal` | 40 | **2.035×** | 112.1% | 1.406× | 33.8% | 15.1% |
| `supervised_ab2_encoder_k4_cal` | 40 | **1.727×** | 106.3% | 0.924× | 40.6% | 21.0% |
| `jepa_ab2_latent_k4_cal` | 40 | **1.852×** | 107.2% | 1.282× | 39.4% | 10.4% |
| `jepa_ab2_encoder_k4_nocal` | 40 | **1.979×** | 113.4% | 1.394× | 41.2% | 14.8% |

- **Paired `JEPA_enc` vs `B2_AB2`** (n=40): ratio **1.178×** CI [1.006, 1.407], `p_boot=0.0402`, `p_wil=0.3461` (2.035× vs 1.727×).
- **1-shot slot-0** (both valid, n=40): 1.406× vs 0.924×, ratio **1.521×**, `p_wil=0.0039`.
- **Wall:** 15.1% vs 21.0% of `BEAM=4` (per-kernel B2/JEPA wall ratio 1.232×, `p_wil=9.60e-06`).
- **Honest macOS hygiene:** isolated 889-row Metal trace store, median timing CV 7.13% (no clock telemetry without root; reference-kernel drift proxy logged), 20 planned kernels skipped and logged (20 of them `EMFILE` / Errno 24); all planned kernels in test OOD: True.

### `gpu_spec`-conditioned leave-one-GPU-architecture-out (LOGO): 36/36 runs, 4/4 folds complete

Regret@H4 on the held-out architecture (mean ± std over seeds; lower is better). Folds fill in automatically as `results/*/report.json` land.

| Fold (train → eval) | Runs | Cohort | `JEPA_SSL` | `JEPA_scratch` | `B2_AB2` |
|---|---|---|---|---|---|
| `sm_120+sm_80 → sm_89` ✅ | 9/9 | same kernels, new GPU | 0.0404 ± 0.0029 (s=3, k=88) | 0.0462 ± 0.0021 (s=3, k=88) | 0.0491 ± 0.0100 (s=3, k=88) |
| `sm_120+sm_80 → sm_89` ✅ | 9/9 | double OOD (new kernels + new GPU) | 0.0610 ± 0.0042 (s=3, k=162) | 0.0692 ± 0.0043 (s=3, k=162) | 0.0592 ± 0.0069 (s=3, k=162) |
| `sm_120+sm_80 → sm_89` ✅ | 9/9 | all eval-arch kernels | 0.0537 ± 0.0035 (s=3, k=250) | 0.0611 ± 0.0034 (s=3, k=250) | 0.0556 ± 0.0031 (s=3, k=250) |
| `sm_120+sm_89 → sm_80` ✅ | 9/9 | same kernels, new GPU | 0.1782 ± 0.0395 (s=3, k=88) | 0.1285 ± 0.0417 (s=3, k=88) | 0.1835 ± 0.0479 (s=3, k=88) |
| `sm_120+sm_89 → sm_80` ✅ | 9/9 | double OOD (new kernels + new GPU) | 0.2410 ± 0.0374 (s=3, k=262) | 0.2353 ± 0.0552 (s=3, k=262) | 0.3063 ± 0.1339 (s=3, k=262) |
| `sm_120+sm_89 → sm_80` ✅ | 9/9 | all eval-arch kernels | 0.2252 ± 0.0379 (s=3, k=350) | 0.2085 ± 0.0514 (s=3, k=350) | 0.2754 ± 0.1099 (s=3, k=350) |
| `sm_120 → sm_89` ✅ | 9/9 | same kernels, new GPU | 0.0374 ± 0.0013 (s=3, k=88) | 0.0365 ± 0.0022 (s=3, k=88) | 0.0517 ± 0.0081 (s=3, k=88) |
| `sm_120 → sm_89` ✅ | 9/9 | double OOD (new kernels + new GPU) | 0.0663 ± 0.0067 (s=3, k=162) | 0.0714 ± 0.0029 (s=3, k=162) | 0.0581 ± 0.0039 (s=3, k=162) |
| `sm_120 → sm_89` ✅ | 9/9 | all eval-arch kernels | 0.0561 ± 0.0048 (s=3, k=250) | 0.0591 ± 0.0011 (s=3, k=250) | 0.0559 ± 0.0042 (s=3, k=250) |
| `sm_120 → sm_80` ✅ | 9/9 | same kernels, new GPU | 0.0666 ± 0.0098 (s=3, k=88) | 0.0705 ± 0.0046 (s=3, k=88) | 0.0547 ± 0.0039 (s=3, k=88) |
| `sm_120 → sm_80` ✅ | 9/9 | double OOD (new kernels + new GPU) | 0.1369 ± 0.0245 (s=3, k=262) | 0.1374 ± 0.0151 (s=3, k=262) | 0.1056 ± 0.0035 (s=3, k=262) |
| `sm_120 → sm_80` ✅ | 9/9 | all eval-arch kernels | 0.1192 ± 0.0190 (s=3, k=350) | 0.1206 ± 0.0113 (s=3, k=350) | 0.0928 ± 0.0027 (s=3, k=350) |

- `sm_120+sm_80 → sm_89` JEPA_SSL vs B2_AB2 [train_val_kernels]: Δregret@H4 -0.0087 (CI [-0.0183, 0.0006], `p_wil=0.0955`, n=88 kernels × 3 seeds).
- `sm_120+sm_80 → sm_89` JEPA_SSL vs B2_AB2 [double_ood]: Δregret@H4 0.0018 (CI [-0.0087, 0.0121], `p_wil=0.5850`, n=162 kernels × 3 seeds).
- `sm_120+sm_80 → sm_89` JEPA_SSL vs B2_AB2 [all]: Δregret@H4 -0.0019 (CI [-0.0095, 0.0056], `p_wil=0.6127`, n=250 kernels × 3 seeds).
- `sm_120+sm_80 → sm_89` JEPA_SSL vs JEPA_scratch [train_val_kernels]: Δregret@H4 -0.0058 (CI [-0.0187, 0.0054], `p_wil=0.8628`, n=88 kernels × 3 seeds).
- `sm_120+sm_80 → sm_89` JEPA_SSL vs JEPA_scratch [double_ood]: Δregret@H4 -0.0082 (CI [-0.0206, 0.0035], `p_wil=0.3160`, n=162 kernels × 3 seeds).
- `sm_120+sm_80 → sm_89` JEPA_SSL vs JEPA_scratch [all]: Δregret@H4 -0.0073 (CI [-0.0165, 0.0016], `p_wil=0.3491`, n=250 kernels × 3 seeds).
- `sm_120+sm_89 → sm_80` JEPA_SSL vs B2_AB2 [train_val_kernels]: Δregret@H4 -0.0053 (CI [-0.0545, 0.0432], `p_wil=0.6952`, n=88 kernels × 3 seeds).
- `sm_120+sm_89 → sm_80` JEPA_SSL vs B2_AB2 [double_ood]: Δregret@H4 -0.0653 (CI [-0.1012, -0.0301], `p_wil=4.45e-05`, n=262 kernels × 3 seeds).
- `sm_120+sm_89 → sm_80` JEPA_SSL vs B2_AB2 [all]: Δregret@H4 -0.0502 (CI [-0.0795, -0.0209], `p_wil=1.61e-04`, n=350 kernels × 3 seeds).
- `sm_120+sm_89 → sm_80` JEPA_SSL vs JEPA_scratch [train_val_kernels]: Δregret@H4 0.0498 (CI [0.0085, 0.0960], `p_wil=0.0729`, n=88 kernels × 3 seeds).
- `sm_120+sm_89 → sm_80` JEPA_SSL vs JEPA_scratch [double_ood]: Δregret@H4 0.0057 (CI [-0.0318, 0.0421], `p_wil=0.6233`, n=262 kernels × 3 seeds).
- `sm_120+sm_89 → sm_80` JEPA_SSL vs JEPA_scratch [all]: Δregret@H4 0.0168 (CI [-0.0140, 0.0467], `p_wil=0.2121`, n=350 kernels × 3 seeds).
- `sm_120 → sm_89` JEPA_SSL vs B2_AB2 [train_val_kernels]: Δregret@H4 -0.0143 (CI [-0.0273, -0.0024], `p_wil=0.0052`, n=88 kernels × 3 seeds).
- `sm_120 → sm_89` JEPA_SSL vs B2_AB2 [double_ood]: Δregret@H4 0.0082 (CI [-0.0046, 0.0200], `p_wil=0.0439`, n=162 kernels × 3 seeds).
- `sm_120 → sm_89` JEPA_SSL vs B2_AB2 [all]: Δregret@H4 0.0003 (CI [-0.0093, 0.0092], `p_wil=0.8990`, n=250 kernels × 3 seeds).
- `sm_120 → sm_89` JEPA_SSL vs JEPA_scratch [train_val_kernels]: Δregret@H4 0.0009 (CI [-0.0080, 0.0102], `p_wil=0.9099`, n=88 kernels × 3 seeds).
- `sm_120 → sm_89` JEPA_SSL vs JEPA_scratch [double_ood]: Δregret@H4 -0.0051 (CI [-0.0151, 0.0051], `p_wil=0.2895`, n=162 kernels × 3 seeds).
- `sm_120 → sm_89` JEPA_SSL vs JEPA_scratch [all]: Δregret@H4 -0.0030 (CI [-0.0104, 0.0046], `p_wil=0.3766`, n=250 kernels × 3 seeds).
- `sm_120 → sm_80` JEPA_SSL vs B2_AB2 [train_val_kernels]: Δregret@H4 0.0120 (CI [-0.0021, 0.0269], `p_wil=0.2307`, n=88 kernels × 3 seeds).
- `sm_120 → sm_80` JEPA_SSL vs B2_AB2 [double_ood]: Δregret@H4 0.0312 (CI [0.0126, 0.0513], `p_wil=0.0022`, n=262 kernels × 3 seeds).
- `sm_120 → sm_80` JEPA_SSL vs B2_AB2 [all]: Δregret@H4 0.0264 (CI [0.0119, 0.0421], `p_wil=9.45e-04`, n=350 kernels × 3 seeds).
- `sm_120 → sm_80` JEPA_SSL vs JEPA_scratch [train_val_kernels]: Δregret@H4 -0.0039 (CI [-0.0158, 0.0067], `p_wil=0.7756`, n=88 kernels × 3 seeds).
- `sm_120 → sm_80` JEPA_SSL vs JEPA_scratch [double_ood]: Δregret@H4 -0.0005 (CI [-0.0144, 0.0137], `p_wil=0.3616`, n=262 kernels × 3 seeds).
- `sm_120 → sm_80` JEPA_SSL vs JEPA_scratch [all]: Δregret@H4 -0.0014 (CI [-0.0125, 0.0094], `p_wil=0.3351`, n=350 kernels × 3 seeds).
- `comparisons.json` (matrix contrasts from `models/logo_multigpu.py compare`): 14 contrast(s) loaded.

## V2-D — Cross-GPU / Cross-Vendor Tier 2 PR Verification & Outer-Loop Round 3 RSI

### Full-881 OOD compounding (`verify_patch.py` full_ood stage, kernel-level)

| Round / patch | n perf | Geomean speedup | 95% CI | Wilcoxon p | Time-weighted | ≥1.5× kernels | Regressed |
|---|---|---|---|---|---|---|---|
| Round 2 `combined-v2-coalesced` | 866 | **1.104×** | [1.079, 1.133] | 5.46e-10 | 1.010× | 7.2% | 4.3% |
| Round 3 `r3ac-combined` | 866 | **1.202×** | [1.160, 1.248] | 5.86e-18 | 1.009× | 11.1% | 4.3% |
| Round 3 `v2-r3-metal-safe` | 866 | **1.747×** | [1.620, 1.894] | 7.97e-41 | 1.692× | 24.6% | 3.9% |

- **True `fp64` TC oracle (`runs/v2/round3/tc_fp64_v2-r3-metal-safe.json`):** 40/40 `benign_rounding`, 0 suspect bugs, 40/40 TC outputs closer to true `fp64` than `noopt`. Supplemental audit of the remaining 5-seed numerics exception (`runs/v2/round3/tc_fp64_v2-r3-metal-safe_b2be1bf40ef2.json`): 1/1 `benign_rounding`, 0 suspect bugs, 1/1 closer to `fp64` (**41/41** audited total).

### 4-architecture / 2-vendor whole-block `@TinyJit` E2E (`v2-r3-metal-safe` vs stock) + upstream test suites

| Target | Arch | SMs | Backend | Valid rows | Geomean (valid) | Total-step | Best row | Upstream tests (patch / master) | New failures vs master |
|---|---|---|---|---|---|---|---|---|---|
| RTX 5060 Ti (local) | `sm_120` | 36 | CUDA (NVRTC) | 10/10 | **1.475×** | 1.103× | whisper_block_fwd bf16 4.602× | n/a | n/a |
| RTX 5060 Ti (local) | `sm_120` | 36 | CUDA:PTX | 10/10 | **1.009×** | 1.000× | whisper_block_fwd fp32 1.095× | n/a | n/a |
| NVIDIA A100-SXM4-40GB | `sm_80` | 108 | CUDA (NVRTC) | 10/10 | **1.306×** | 1.094× | whisper_block_fwd bf16 3.768× | 462/471 (`v2-r3-metal-safe`) / 462 | 0 |
| NVIDIA L4 | `sm_89` | 58 | CUDA (NVRTC) | 9/10 | **1.263×** | 1.093× | llama_block_fwd bf16 2.329× | 472/481 (`v2-r3-metal-safe`) / 472 | 0 |
| Apple M1 Max | `Apple7` | n/a | METAL | 15/15 | **1.000×** | 1.009× | moe_block_fwd fp32 1.023× | 442/449 (`combined-v2-coalesced`) / 442 | 0 |

- **NVIDIA A100-SXM4-40GB per-patch geomean (valid rows):** `p1-tc-multi-reduce` 1.076× (10/10), `p2-p4-coalesced` 0.999× (10/10), `combined-v2-coalesced` 1.076× (10/10), `v2-r3-metal-safe` 1.306× (10/10)
- **NVIDIA L4 per-patch geomean (valid rows):** `p1-tc-multi-reduce` 1.080× (8/10), `p2-p4-coalesced` 1.000× (9/10), `combined-v2-coalesced` 1.167× (9/10), `v2-r3-metal-safe` 1.263× (9/10)
  - clock-drift-rejected rows (excluded, never clamped): `p1-tc-multi-reduce` 2, `p2-p4-coalesced` 1, `combined-v2-coalesced` 1, `v2-r3-metal-safe` 1
- **Apple M1 Max `p1-tc-multi-reduce`:** 15/15 valid, significant regressions: llama_block_fwd_bwd:fp16 0.81×, llama_block_fwd_bwd:fp32 0.94×, resnet_block_fwd:fp16 0.54×, resnet_block_fwd:fp32 0.37×; allclose failures 0, JIT bit-exact failures 0.
- **Apple M1 Max `p2-p4-coalesced`:** 15/15 valid, significant regressions: **none** (`slower: []`); allclose failures 0, JIT bit-exact failures 0.
- **Apple M1 Max `combined-v2-coalesced`:** 15/15 valid, significant regressions: llama_block_fwd_bwd:fp16 0.72×, llama_block_fwd_bwd:fp32 0.93×, resnet_block_fwd:fp16 0.55×, resnet_block_fwd:fp32 0.37×; allclose failures 0, JIT bit-exact failures 0.
- **Apple M1 Max `v2-r3-metal-safe`:** 15/15 valid, significant regressions: **none** (`slower: []`); allclose failures 0, JIT bit-exact failures 0.

---

# tiny-rsi v2.1 Results (auto-ingested from `runs/v21/` via `eval/v21_summary.py`)

Ingested **137** v2.1 input artifact(s) (SHA-256 in the appendix and in `runs/v21/v21_consolidated_summary.json`). Every table below is recomputed deterministically from raw JSON on each build.

## V2.1-H1 — Causal Isolation Ablations (SIGReg, InvDyn, Multi-Step Dynamics)

### H1.1 Offline `test_ood` and one-shot virgin OOD (median [IQR] over seeds)

| Cell | Role | Seeds | Eff. rank | OOD regret@H4 ↓ | OOD Spearman ↑ | OOD validity AUROC ↑ | Virgin regret@H4 ↓ | Virgin Spearman ↑ | Virgin validity AUROC ↑ |
|---|---|---|---|---|---|---|---|---|---|
| `B2_AB2_scratch` | B2 (no SIGReg, no world model) | 42/43/44 (n=3) | 52.4 [50.0, 52.5] | 0.1282 [0.1251, 0.1316] | 0.7124 [0.7108, 0.7157] | 0.9270 [0.9266, 0.9358] | 0.0729 [0.0700, 0.0739] | 0.9078 [0.9070, 0.9133] | 0.9233 [0.9061, 0.9301] |
| `JEPA_scratch` | Full JEPA (SIGReg + predictor + InvDyn) | 42/43/44 (n=3) | 53.5 [53.1, 53.6] | 0.1496 [0.1475, 0.1545] | 0.7095 [0.7089, 0.7098] | 0.8805 [0.8796, 0.8914] | 0.0898 [0.0846, 0.0917] | 0.8922 [0.8917, 0.8931] | 0.8514 [0.8331, 0.8780] |
| `B2_AB2_SIGReg` | B2 + SIGReg | 42/43/44 (n=3) | 138.8 [138.4, 139.4] | 0.1472 [0.1427, 0.1588] | 0.7151 [0.7110, 0.7191] | 0.8988 [0.8912, 0.9161] | 0.0788 [0.0772, 0.0852] | 0.9007 [0.8999, 0.9065] | 0.5871 [0.5512, 0.6008] |
| `JEPA_noInvDyn` | JEPA - InvDyn | 42/43/44 (n=3) | 54.6 [53.4, 54.7] | 0.1475 [0.1454, 0.1511] | 0.7151 [0.7148, 0.7175] | 0.8984 [0.8981, 0.9032] | 0.0837 [0.0837, 0.0894] | 0.8925 [0.8896, 0.8926] | 0.7064 [0.5784, 0.8015] |
| `JEPA_noSIGReg` | JEPA - SIGReg | 42/43/44 (n=3) | 64.3 [64.0, 65.1] | 0.1570 [0.1549, 0.1577] | 0.7173 [0.7163, 0.7178] | 0.8999 [0.8923, 0.9014] | 0.0830 [0.0787, 0.0857] | 0.8897 [0.8895, 0.8959] | 0.7017 [0.6910, 0.7571] |

Kernels: `test_ood` n=881, virgin n=240. Regret@H4 = mean over kernels of regret at the largest scored horizon (H=4) from eval_preds splits.<split>.rollout.

**Hyper-parameter parity ✅** (read from each checkpoint's `eval_preds` config + `summary.json`): epochs [40], `lambda_sig` [0.015] (JEPA) / [0.015] (`B2_AB2_SIGReg`) / [0.0] (`JEPA_noSIGReg`), `lambda_inv` [0.15] / [0.0] (`JEPA_noInvDyn`), lr [0.0003], batch [64], select metric ['val_critic_rank'], backend ['cuda_nvrtc'], train kernels [1122], rows ['89,986'] on a single GPU id (1 distinct, `sm_120`-only).

**Per-kernel paired test vs full JEPA (`JEPA_scratch`)** — Δ = regret(cell) − regret(full JEPA), seed-mean over common seeds; positive Δ ⇒ the full JEPA has lower regret. 10k paired bootstrap (seed 0) + Wilcoxon signed-rank.

| Cell | Common seeds | Split | n | mean Δ | 95% CI | p_boot | p_Wilcoxon | +/−/= | Verdict |
|---|---|---|---|---|---|---|---|---|---|
| `B2_AB2_scratch` | 42/43/44 | test_ood | 881 | -0.0230 | [-0.0383, -0.0096] | 1.00e-03 | 1.10e-04 | +245/−335/=301 | `B2_AB2_scratch` better |
| `B2_AB2_scratch` | 42/43/44 | virgin_ood | 240 | -0.0160 | [-0.0280, -0.0048] | 0.0044 | 0.0123 | +61/−88/=91 | `B2_AB2_scratch` better |
| `B2_AB2_SIGReg` | 42/43/44 | test_ood | 881 | 0.0004 | [-0.0153, 0.0155] | 0.9437 | 0.8848 | +288/−295/=298 | n.s. |
| `B2_AB2_SIGReg` | 42/43/44 | virgin_ood | 240 | -0.0056 | [-0.0165, 0.0051] | 0.2992 | 0.0481 | +63/−87/=90 | n.s. |
| `JEPA_noInvDyn` | 42/43/44 | test_ood | 881 | -0.0029 | [-0.0120, 0.0058] | 0.5239 | 0.2950 | +244/−274/=363 | n.s. |
| `JEPA_noInvDyn` | 42/43/44 | virgin_ood | 240 | -0.0001 | [-0.0114, 0.0104] | 0.9855 | 0.6353 | +70/−70/=100 | n.s. |
| `JEPA_noSIGReg` | 42/43/44 | test_ood | 881 | 0.0046 | [-0.0103, 0.0207] | 0.5779 | 0.1428 | +244/−281/=356 | n.s. |
| `JEPA_noSIGReg` | 42/43/44 | virgin_ood | 240 | -0.0057 | [-0.0172, 0.0051] | 0.3046 | 0.2678 | +62/−66/=112 | n.s. |

### H1.2 Live cross-GPU 2×2 causal transfer (`encoder_score` K=4, calibrated, weights trained only on `sm_120`, zero target-GPU training)

**Colab L4 (`sm_89`, NVIDIA L4, persistence `Disabled`)** — 5/5 cells on disk, n=60 OOD kernels per cell.

| Cell | SIGReg | World model | GM speedup | % BEAM=4 (valid n) | Wall % of BEAM=4 (s) | Bad candidates (num-ok) | Fallbacks | Checkpoint |
|---|---|---|---|---|---|---|---|---|
| **Full JEPA_AB2** | ✓ | ✓ | **2.626×** | 93.9% (57) | 15.1% (563 s) | 31/238 (13.0%) | 12 | `Phase-3 v1 checkpoint` |
| **B2_scratch** | ✗ | ✗ | **2.246×** | 80.0% (57) | 21.8% (813 s) | 39/239 (16.3%) | 15 | `Phase-3 v1 checkpoint` |
| **B2+SIGReg** | ✓ | ✗ | **2.194×** | 81.0% (57) | 18.2% (680 s) | 37/237 (15.6%) | 15 | `B2_AB2_SIGReg_f1_s42` ✅ sha = offline run |
| **JEPA-InvDyn** | ✓ | ✓ | **2.334×** | 86.4% (57) | 16.2% (604 s) | 35/238 (14.7%) | 14 | `JEPA_noInvDyn_f1_s42` ✅ sha = offline run |
| **JEPA-SIGReg** | ✗ | ✓ | **2.243×** | 82.9% (57) | 21.0% (785 s) | 39/238 (16.4%) | 13 | `JEPA_noSIGReg_f1_s42` ✅ sha = offline run |

| Full `JEPA_AB2` vs | Paired GM ratio [95% CI] | p_Wilcoxon | p_boot | +/−/= | Paired wall ratio | Verdict |
|---|---|---|---|---|---|---|
| B2_scratch | 1.169× [1.057, 1.324] | 0.0014 | 8.00e-04 | +35/−12/=13 | 0.839× | full JEPA faster |
| B2+SIGReg | 1.197× [1.051, 1.402] | 0.1221 | 0.0028 | +26/−20/=14 | 0.939× | n.s. |
| JEPA-InvDyn | 1.125× [1.018, 1.277] | 0.0981 | 0.0152 | +29/−14/=17 | 0.964× | n.s. |
| JEPA-SIGReg | 1.171× [1.031, 1.372] | 0.0327 | 0.0070 | +27/−17/=16 | 0.871× | full JEPA faster |

2×2 factorial (geomean ratios): SIGReg effect **within JEPA 1.171×** vs within B2 0.977×; world-model effect **with SIGReg 1.197×** vs without SIGReg 0.999×; log-interaction 0.181.

**Colab A100 (`sm_80`, NVIDIA A100-SXM4-40GB, persistence `Disabled`)** — 5/5 cells on disk, n=60 OOD kernels per cell.

| Cell | SIGReg | World model | GM speedup | % BEAM=4 (valid n) | Wall % of BEAM=4 (s) | Bad candidates (num-ok) | Fallbacks | Checkpoint |
|---|---|---|---|---|---|---|---|---|
| **Full JEPA_AB2** | ✓ | ✓ | **2.764×** | 90.1% (21) | 19.8% (539 s) | 35/238 (14.7%) | 9 | `Phase-3 v1 checkpoint` |
| **B2_scratch** | ✗ | ✗ | **2.232×** | 61.3% (21) | 29.7% (808 s) | 66/238 (27.7%) | 17 | `Phase-3 v1 checkpoint` |
| **B2+SIGReg** | ✓ | ✗ | **2.365×** | 72.7% (21) | 25.4% (693 s) | 52/237 (21.9%) | 10 | `B2_AB2_SIGReg_f1_s42` ✅ sha = offline run |
| **JEPA-InvDyn** | ✓ | ✓ | **2.725×** | 86.3% (21) | 22.7% (617 s) | 43/238 (18.1%) | 9 | `JEPA_noInvDyn_f1_s42` ✅ sha = offline run |
| **JEPA-SIGReg** | ✗ | ✓ | **2.321×** | 72.3% (21) | 29.7% (809 s) | 43/238 (18.1%) | 11 | `JEPA_noSIGReg_f1_s42` ✅ sha = offline run |

| Full `JEPA_AB2` vs | Paired GM ratio [95% CI] | p_Wilcoxon | p_boot | +/−/= | Paired wall ratio | Verdict |
|---|---|---|---|---|---|---|
| B2_scratch | 1.239× [1.092, 1.422] | 8.66e-05 | 6.00e-04 | +40/−15/=5 | 0.880× | full JEPA faster |
| B2+SIGReg | 1.169× [0.997, 1.394] | 0.2276 | 0.0552 | +27/−25/=8 | 0.901× | n.s. |
| JEPA-InvDyn | 1.014× [0.929, 1.115] | 0.8621 | 0.7717 | +24/−26/=10 | 0.958× | n.s. |
| JEPA-SIGReg | 1.191× [1.054, 1.360] | 0.0116 | 0.0036 | +34/−18/=8 | 0.842× | full JEPA faster |

2×2 factorial (geomean ratios): SIGReg effect **within JEPA 1.191×** vs within B2 1.060×; world-model effect **with SIGReg 1.169×** vs without SIGReg 1.040×; log-interaction 0.117.

Definitions: GM = geomean over the 60 OOD kernels of speedup_vs_heuristic (fallbacks count as their measured speedup); % BEAM=4 = 100 * geomean(beam4_best_us / method_best_us) over BEAM=4-valid kernels; wall % = 100 * sum(method_wall_s) / sum(beam4_wall_s); bad = timed candidates with a finite time and no numerical failure that are slower than heuristic / all such num-ok timed candidates (Gate-3 audit definition); paired = per-kernel log(speedup_full) - log(speedup_ablation); bootstrap 10k (seed 0) + Wilcoxon signed-rank.

Caveats: the Full `JEPA_AB2` and `B2_scratch` live cells reuse the Phase-3 checkpoints (`runs/phase2/{jepa_ab2,supervised_ab2}`, same recipe, seed and epoch budget) while the three ablation cells are the v2.1 retrains, so every live cell is a single training run and live contrasts include training-seed variance; Colab GPUs run with `persistence_mode=Disabled` (drift-flagged timings are excluded from candidate selection, not clamped).

### H1.3 Hardware coverage gaps (reported, not hidden)

- **Colab T4 (`sm_75`)**: BEAM=4 reference cache holds 17/60 kernels; 16/17 rejected for clock drift > 3 % (drift 15.2%–61.0%), 1 valid; 0 live-search result files. The run was halted; **no T4 transfer claim is made.**
- **Colab H100 (`sm_90`)**: 7/7 Colab Pro+ allocation attempts returned HTTP 503 during v2.1/v2.2 (**no v2.1/v2.2 H100 causal-ablation numbers exist**); H100 SXM5 (`sm_90`) Zero-AST, upstream-PR, and Triton-JEPA transfer was later completed via Vast.ai in v3 Phase 2 (§9).

## V2.1-H2 — 5-Seed Deep Ensemble vs 1× JEPA Divergence & Matched-Horizon Calibration

Offline: `B2_AB2` deep ensemble M=5 (seeds 42/43/44/45/46) vs 1× JEPA latent divergence; τ/normalisation calibrated on `val` only (test_ood kernels used in calibration: 0); 10,000 bootstrap resamples.

**test_ood** (n=881) — full-coverage mean regret: `b2_ensemble` 0.1209, `jepa[jepa_ab2]` 0.1620, `jepa[JEPA_SSL_finetune_f1_s42]` 0.1695, `jepa[JEPA_scratch_f1_s42]` 0.1491, `jepa_ensemble` 0.1439.

| Signal | Cost | AURC ↓ | Rel. gain vs random | Abs. gain 95% CI | p_boot | Regret eliminated @80% coverage |
|---|---|---|---|---|---|---|
| `div[jepa_ab2]@own` | 1× | 0.0871 | +46.2% | [0.0544, 0.0974] | 2.00e-04 | 42.2% |
| `div[jepa_ab2]@ens` | 1× | 0.0685 | +43.3% | [0.0390, 0.0664] | 2.00e-04 | 37.2% |
| `ens_std@ens` | 5× | 0.0763 | +36.9% | [0.0317, 0.0586] | 2.00e-04 | 34.7% |
| `ens_kernel_mean_std@ens` | 5× | 0.0736 | +39.1% | [0.0355, 0.0600] | 2.00e-04 | 35.4% |
| `z(div[jepa_ab2])+z(ens_std)@own` | 6× | 0.0833 | +48.6% | [0.0591, 0.1011] | 2.00e-04 | 42.2% |
| `z(div[jepa_ab2])+z(ens_std)@ens` | 6× | 0.0702 | +42.0% | [0.0374, 0.0650] | 2.00e-04 | 39.7% |
| `jepa_ens_div@ens` | 3× | 0.0670 | +44.5% | [0.0407, 0.0677] | 2.00e-04 | 38.0% |
| `random@ens` | 0× | 0.1131 | +6.5% | [-0.0082, 0.0231] | 0.3284 | 24.7% |

Signal orthogonality (Spearman of JEPA divergence vs ensemble std, 7 pairings): ρ ∈ [0.48, 0.57] — correlated but not redundant.

| Paired comparison (A vs B) | ΔAURC (A − B) | 95% CI | p_boot |
|---|---|---|---|
| same_picks(ens): div[jepa_ab2] vs ens_std | -0.0078 | [-0.0153, -0.0000] | 0.0486 |
| same_picks(ens): z(div[jepa_ab2])+z(ens_std) vs ens_std | -0.0062 | [-0.0105, -0.0021] | 0.0020 |
| same_picks(jepa[jepa_ab2]): div vs ens_std | -0.0085 | [-0.0213, 0.0049] | 0.2178 |
| systems: jepa[jepa_ab2]+div (1x) vs b2_ensemble+ens_std (Mx) | 0.0108 | [-0.0040, 0.0271] | 0.1518 |
| systems: jepa_ensemble+jepa_ens_div (Jx) vs b2_ensemble+ens_std (Mx) | -0.0026 | [-0.0160, 0.0110] | 0.7083 |
| same_picks(ens): jepa_ens_div vs ens_std | -0.0093 | [-0.0165, -0.0017] | 0.0164 |

**virgin_ood** (n=240) — full-coverage mean regret: `b2_ensemble` 0.0632, `jepa[jepa_ab2]` 0.0905, `jepa[JEPA_SSL_finetune_f1_s42]` 0.0816, `jepa[JEPA_scratch_f1_s42]` 0.0894, `jepa_ensemble` 0.0809.

| Signal | Cost | AURC ↓ | Rel. gain vs random | Abs. gain 95% CI | p_boot | Regret eliminated @80% coverage |
|---|---|---|---|---|---|---|
| `div[jepa_ab2]@own` | 1× | 0.0638 | +29.5% | [0.0112, 0.0422] | 1.00e-03 | 36.0% |
| `div[jepa_ab2]@ens` | 1× | 0.0577 | +8.7% | [-0.0092, 0.0192] | 0.4440 | 29.0% |
| `ens_std@ens` | 5× | 0.0586 | +7.3% | [-0.0068, 0.0172] | 0.4374 | 18.5% |
| `ens_kernel_mean_std@ens` | 5× | 0.0520 | +17.7% | [-0.0003, 0.0227] | 0.0564 | 22.2% |
| `z(div[jepa_ab2])+z(ens_std)@own` | 6× | 0.0659 | +27.2% | [0.0096, 0.0402] | 8.00e-04 | 28.1% |
| `z(div[jepa_ab2])+z(ens_std)@ens` | 6× | 0.0556 | +12.1% | [-0.0040, 0.0193] | 0.1852 | 18.2% |
| `jepa_ens_div@ens` | 3× | 0.0586 | +7.3% | [-0.0084, 0.0170] | 0.4786 | 25.6% |
| `random@ens` | 0× | 0.0746 | -18.0% | [-0.0310, 0.0075] | 0.2906 | 17.5% |

Signal orthogonality (Spearman of JEPA divergence vs ensemble std, 7 pairings): ρ ∈ [0.57, 0.73] — correlated but not redundant.

| Paired comparison (A vs B) | ΔAURC (A − B) | 95% CI | p_boot |
|---|---|---|---|
| same_picks(ens): div[jepa_ab2] vs ens_std | -0.0009 | [-0.0144, 0.0162] | 0.8681 |
| same_picks(ens): z(div[jepa_ab2])+z(ens_std) vs ens_std | -0.0030 | [-0.0101, 0.0036] | 0.3680 |
| same_picks(jepa[jepa_ab2]): div vs ens_std | -0.0090 | [-0.0229, 0.0065] | 0.2250 |
| systems: jepa[jepa_ab2]+div (1x) vs b2_ensemble+ens_std (Mx) | 0.0052 | [-0.0113, 0.0238] | 0.5585 |
| systems: jepa_ensemble+jepa_ens_div (Jx) vs b2_ensemble+ens_std (Mx) | 0.0036 | [-0.0135, 0.0219] | 0.6875 |
| same_picks(ens): jepa_ens_div vs ens_std | -0.0000 | [-0.0121, 0.0148] | 0.9745 |

### H2.2 Live RTX 5060 Ti (`sm_120`, same 60 OOD kernels; v1/v2 references re-read from their own JSON)

| Configuration | Group | GM speedup | % BEAM=4 | Wall % | Escalated / expanded | Ensemble scoring wall (s) |
|---|---|---|---|---|---|---|
| JEPA_AB2 K=4 (v1) | v1/v2 reference | **3.438×** | 105.4% | 12.3% | 0/60 | n/a |
| B2_AB2 K=4 (v1) | v1/v2 reference | **3.297×** | 102.0% | 16.7% | 0/60 | n/a |
| JEPA_AB2 K=8 (v2) | v1/v2 reference | **3.539×** | 108.8% | 18.4% | 0/60 | n/a |
| B2_AB2 K=8 (v2) | v1/v2 reference | **3.486×** | 107.6% | 26.0% | 0/60 | n/a |
| Selective-JEPA expand_k q0.90 (v2) | v1/v2 reference | **3.538×** | 108.2% | 17.6% | 33/60 | n/a |
| Selective-JEPA expand_k q0.95 (v2) | v1/v2 reference | **3.501×** | 106.9% | 16.0% | 28/60 | n/a |
| Selective-JEPA escalate_beam4 q0.90 raw div (v2) | v1/v2 reference | **3.286×** | 112.7% | 73.8% | 33/60 | n/a |
| Selective-JEPA escalate_beam4 q0.95 raw div (v2) | v1/v2 reference | **3.241×** | 110.9% | 58.4% | 28/60 | n/a |
| B2 deep ensemble x5 K=4 | v2.1 H2 live | **3.104×** | 96.2% | 32.7% | 0/60 | 317.4 |
| B2 deep ensemble x5 K=4 expand_k q0.90 | v2.1 H2 live | **3.222×** | 100.0% | 33.3% | 18/60 | 287.0 |
| B2 deep ensemble x5 K=4 expand_k q0.95 | v2.1 H2 live | **3.185×** | 98.9% | 31.1% | 12/60 | 279.1 |
| escalate_beam4 matched-horizon linear q0.90 | v2.1 H2 live | **3.239×** | 110.9% | 55.0% | 19/60 | n/a |
| escalate_beam4 matched-horizon sqrt q0.90 | v2.1 H2 live | **3.247×** | 111.1% | 59.1% | 27/60 | n/a |
| escalate_beam4 per-step div/H q0.90 | v2.1 H2 live | **3.448×** | 104.9% | 20.3% | 5/60 | n/a |

**`escalate_beam4` horizon-normalisation sweep (q0.90)** — the v2 raw divergence used `H=6` rollouts against a τ calibrated on `H≤4`:

| Divergence normalisation | τ (val) | val abstain | Escalation rate | Wall % | GM speedup | % BEAM=4 |
|---|---|---|---|---|---|---|
| Selective-JEPA escalate_beam4 q0.90 raw div (v2) | 4.548 | 10.1% | 33/60 (55.0%) | 73.8% | **3.286×** | 112.7% |
| escalate_beam4 matched-horizon sqrt q0.90 | 4.800 | 10.5% | 27/60 (45.0%) | 59.1% | **3.247×** | 111.1% |
| escalate_beam4 matched-horizon linear q0.90 | 4.800 | 10.5% | 19/60 (31.7%) | 55.0% | **3.239×** | 110.9% |
| escalate_beam4 per-step div/H q0.90 | 1.618 | 10.1% | 5/60 (8.3%) | 20.3% | **3.448×** | 104.9% |

| Live paired test (A vs B) | GM ratio [95% CI] | p_Wilcoxon | +/−/= | Paired wall ratio |
|---|---|---|---|---|
| escalate_beam4 per-step div/H q0.90 vs Selective-JEPA expand_k q0.90 (v2) | 0.975× [0.948, 0.995] | 0.0111 | +20/−35/=5 | 0.915× |
| escalate_beam4 per-step div/H q0.90 vs JEPA_AB2 K=4 (v1) | 1.003× [0.975, 1.026] | 0.6537 | +26/−30/=4 | 1.169× |
| escalate_beam4 per-step div/H q0.90 vs Selective-JEPA escalate_beam4 q0.90 raw div (v2) | 1.050× [0.907, 1.261] | 0.7416 | +30/−27/=3 | 0.497× |
| Selective-JEPA expand_k q0.90 (v2) vs B2 deep ensemble x5 K=4 expand_k q0.90 | 1.098× [1.000, 1.220] | 0.1223 | +30/−27/=3 | 0.559× |
| JEPA_AB2 K=4 (v1) vs B2 deep ensemble x5 K=4 | 1.108× [1.001, 1.240] | 0.3691 | +31/−28/=1 | 0.413× |
| B2 deep ensemble x5 K=4 vs B2_AB2 K=4 (v1) | 0.941× [0.834, 1.057] | 0.7954 | +30/−28/=2 | 2.064× |

## V2.1-H3 — Live LightGBM B1 & 2nd-Order Closed-Loop RSI Closure

| Live B1 (RTX 5060 Ti, n=60) | GM speedup | % BEAM=4 | Wall % | Bad candidates (num-ok) | Fallbacks | JEPA_AB2 K=4 vs B1 [95% CI] | p_Wilcoxon |
|---|---|---|---|---|---|---|---|
| `b1_lgbm_k4_cal` | **2.873×** | 89.2% | 18.4% | 48/239 (20.1%) | 6 | 1.197× [1.067, 1.361] | 0.0245 |
| `b1_lgbm_k4_nocal` | **2.626×** | 85.7% | 13.6% | 50/236 (21.2%) | 10 | 1.309× [1.129, 1.556] | 8.59e-04 |

### H3.2 2nd-order RSI closure atop `v21-r3-cap-guarded` (same 60 OOD kernels, RTX 5060 Ti)

| Quantity | Value |
|---|---|
| Zero-cost Round-3 heuristic vs stock heuristic (geomean, n=60) | **1.630×** (39 faster / 20 slower) |
| Stock `BEAM=4` vs stock heuristic | 3.051× (numerics-valid n=58) · 3.349× (all rows n=60) |
| Share of stock `BEAM=4` log-speedup absorbed into zero-search code | **43.8%** (valid-only) · 40.4% (all rows) |
| Remaining `BEAM=4` headroom over the Round-3 heuristic | **1.855×** (valid n=59) · 1.985× (all rows n=60) |

`all rows` includes BEAM=4 schedules that **failed the numerics gate** (`941cb5031cea` numerical_mismatch 22.9×, `b7c42757f380` numerical_mismatch 107.4×, `b7c42757f380` numerical_mismatch 108.9×); the valid-only figures are the anti-cheat-compliant ones.

| Unretrained search atop Round-3 heuristic | GM vs R3 heuristic | % BEAM=4 | Wall % | Compounded vs stock heuristic (direct) | (product) |
|---|---|---|---|---|---|
| `jepa_ab2_r3_enc_k4_cal` | **2.183×** | 113.0% | 11.4% | **3.558×** | 3.558× |
| `jepa_ab2_r3_enc_k4_sel_expk8_q90` | **2.227×** | 115.1% | 16.2% | **3.628×** | 3.630× |
| `supervised_ab2_r3_enc_k4_cal` | **2.142×** | 111.2% | 14.5% | **3.489×** | 3.491× |
| reference: JEPA_AB2 K=4 on stock heuristic | 3.438× (vs stock) | 105.4% | 12.3% | 3.438× | — |
| reference: B2_AB2 K=4 on stock heuristic | 3.297× (vs stock) | 102.0% | 16.7% | 3.297× | — |

Definitions: geomean(stock heuristic_us from the stock BEAM cache / method_best_us), different heuristic timing sessions; product = r3 heuristic geomean x search geomean vs r3 heuristic.

## V2.1-H4 — Upstream tinygrad PR Hardening & Cross-Vendor Verification (atomic PRs, real models, 3 vendors' renderers)

All branches are single commits on pinned master `d9597fdd7`, local only (never pushed).

| Branch | Head | +/− | Patch SHA-256 | Capability predicate | 1 commit | `heuristic.py` only | 0 `getenv` | 0 `"METAL"` | `git apply --check` |
|---|---|---|---|---|---|---|---|---|---|
| `rsi/pr1-coalesced-group-reduce` | `3ec15738e` | +20/−6 | `b1ed8e5ed951` | — | ✅ | ✅ | ✅ | ✅ | ✅ |
| `rsi/pr2-tc-multi-reduce` | `3fe15f3fa` | +8/−3 | `ea141734a449` | `any(prod(tc.dims) >= 1024 for tc in k.ren.tensor_cores)` | ✅ | ✅ | ✅ | ✅ | ✅ |
| `rsi/pr3-tc-padded-fallback` | `a4cbd17ca` | +9/−3 | `0d9f095fc314` | `any(prod(tc.dims) >= 1024 for tc in k.ren.tensor_cores)` | ✅ | ✅ | ✅ | ✅ | ✅ |
| `rsi/v21-r3-cap-guarded` | `fac723252` | +31/−11 | `47edd82f4168` | `any(prod(tc.dims) >= 1024 for tc in k.ren.tensor_cores)` | ✅ | ✅ | ✅ | ✅ | ✅ |

`ext_tc` predicate evaluated on real renderer TC tables: **True** for `CUDARenderer(sm_75)`, `CUDARenderer(sm_80)`, `CUDARenderer(sm_86)`, `CUDARenderer(sm_89)`, `CUDARenderer(sm_90)`, `CUDARenderer(sm_120)`, `PTXRenderer(sm_75)`, `PTXRenderer(sm_90)`, `AMDRenderer=HIPRenderer(gfx1100)`, `HIPRenderer(gfx1201)`, `HIPRenderer(gfx942)`, `HIPRenderer(gfx950)`, `AMDLLVMRenderer(gfx1100)`; **False** for `MetalRenderer(Apple7)`, `MetalRenderer(Apple9)`, `CUDARenderer(sm_70, no TC)`.

**PR1 outer-product 2D-GEMM guard** (`627cecc00` → `3ec15738e`; combined `ef8163ca3` → `fac723252`): `any(all(r in i.ranges for j in idxs for r in j.ranges) for i in idxs)` — Medium outputs only group a coalesced reduce axis if ONE reduce input's index covers every range of the other reduce inputs (no outer product). X[m,k]*W[n,k] (2D GEMM), conv weight-grads, batched attention@V fail -> fall through to master's UPCAST+LOCAL tiling. GEMV W[n,k]*x[k], softmax/norm sums, masks/broadcast weights pass -> keep 64/16/divisor grouping. small_out (<= 2048) path untouched.

### H4.2 Real full-model E2E on RTX 5060 Ti (`sm_120`, `DEV=CUDA`, `@TinyJit`, 15 repeats / 3 warmup, 96 MiB L2 scrub, BEAM=0, drift reject > 3.0 %)

| Workload : dtype | `pr1-coalesced-group-reduce` | `pr2-tc-multi-reduce` | `pr3-tc-padded-fallback` | `v21-r3-cap-guarded` |
|---|---|---|---|---|
| llama_decode:bf16 | 1.089× | 1.000× | 1.000× | 1.089× |
| llama_decode:fp32 | 1.074× | 1.002× | 1.001× | 1.072× |
| llama_prefill:bf16 | 0.999× | 0.993× | 1.001× | 0.999× |
| llama_prefill:fp32 | 0.999× | 0.995× | 1.003× | 0.997× |
| resnet18_train:bf16 | 1.000× | 1.440× ✱(allclose✗) | 0.994× | 1.448× ✱(allclose✗) |
| resnet18_train:fp32 | 0.999× | 0.999× | 1.001× | 1.000× |
| mnist_convnet_train:bf16 | 1.119× | 1.116× ✱(allclose✗) | 1.000× | 2.241× ✱(allclose✗) |
| mnist_convnet_train:fp32 | 1.057× | 1.001× | 1.000× | 1.058× |
| **geomean (valid rows)** | **1.041×** (8/8) | **0.998×** (6/8) | **1.000×** (8/8) | **1.035×** (6/8) |

✱ = excluded from geomeans. `allclose✗` rows: every half-precision output (final weights) passes its bf16 tolerance, but the f32 training-loss output exceeds the strict f32 tolerance:
  - `pr2-tc-multi-reduce` resnet18_train:bf16: f32 loss rel. err 0.52%–0.53% vs f32 `rtol` 0.10%; bf16 outputs all within tolerance: ✅ (max rel. err 11.92%).
  - `pr2-tc-multi-reduce` mnist_convnet_train:bf16: f32 loss rel. err 0.13%–0.37% vs f32 `rtol` 0.10%; bf16 outputs all within tolerance: ✅ (max rel. err 2.51%).
  - `v21-r3-cap-guarded` resnet18_train:bf16: f32 loss rel. err 0.21%–0.21% vs f32 `rtol` 0.10%; bf16 outputs all within tolerance: ✅ (max rel. err 13.33%).
  - `v21-r3-cap-guarded` mnist_convnet_train:bf16: f32 loss rel. err 0.17%–0.67% vs f32 `rtol` 0.10%; bf16 outputs all within tolerance: ✅ (max rel. err 9.83%).

| Non-additive composition | PR1 | PR2 | PR3 | PR1×PR2×PR3 | Combined | Combined / product |
|---|---|---|---|---|---|---|
| mnist_convnet_train:bf16 | 1.119× | 1.116× | 1.000× | 1.249× | **2.241×** | 1.794× |

### H4.3 Tesla T4 (`sm_75`, Colab) — pre-fix (`t4/`) vs post-fix (`t4_final/`)

| `v21-r3-cap-guarded` fp32 | Pre-fix | Post-fix |
|---|---|---|
| llama_decode:fp32 | 1.007× ✱(drift) | 0.919× ✱(drift) |
| llama_prefill:fp32 | 0.192× | 0.981× |
| mnist_convnet_train:fp32 | 0.933× | 1.026× |
| resnet18_train:fp32 | 1.003× ✱(drift) | 1.023× |

| Post-fix T4 workload | `pr1-coalesced-group-reduce` fp16 | `pr1-coalesced-group-reduce` fp32 | `v21-r3-cap-guarded` fp16 | `v21-r3-cap-guarded` fp32 |
|---|---|---|---|---|
| llama_decode | 1.015× ✱(drift) | 1.039× ✱(drift) | 0.850× | 0.919× ✱(drift) |
| llama_prefill | 0.999× ✱(drift) | 0.962× | 0.996× | 0.981× |
| resnet18_train | 1.001× ✱(allclose✗) | 1.001× | 1.975× ✱(allclose✗) | 1.023× |
| mnist_convnet_train | 1.024× | 1.015× | 1.866× | 1.026× |
| **geomean (valid)** | 1.024× (1/4) | 0.992× (3/4) | 1.165× (3/4) | 1.010× (3/4) |

Upstream tests `t4`: `master` 447/455 passed (8 skipped, 0 failed); `v21-r3-cap-guarded` 447/455 passed (8 skipped, 0 failed) → **0 new failures** vs master.

Upstream tests `t4_final`: `master` 447/455 passed (8 skipped, 0 failed); `v21-r3-cap-guarded` 447/455 passed (8 skipped, 0 failed) → **0 new failures** vs master.

### H4.4 Apple M1 Max (`DEV=METAL`, ABA-bracketed, 15 repeats × seeds [0, 1, 2])

| Branch | Valid rows | Geomean | Total-step | Bit-exact vs base | Significant faster / slower |
|---|---|---|---|---|---|
| `pr1-coalesced-group-reduce` | 15/15 | **0.9942×** | 0.9950× | 7 | 0 / 0 |
| `v21-r3-cap-guarded` | 15/15 | **1.0009×** | 1.0047× | 7 | 0 / 0 |

Upstream tests (Metal): `master` 442/449 passed (1 failed: `test_upcast_with_locals`); `v21-r3-cap-guarded` 442/449 passed (1 failed: `test_upcast_with_locals`) → **0 new failures** vs master.

### H4.5 Full 881-kernel held-out OOD verification

Source used: **`full881`**. v2.1 full 881-kernel verification (--no-short-circuit) is on disk and used directly.

**`rsi/v21-r3-cap-guarded` @ `fac723252`** (`runs/v21/verify_final/verify_v21-r3-cap-guarded_full881.json`): `patch_accepted=False`; gates diff ✅, unit_tests ✅, numerical_5seed ❌, ood_perf ❌.

| Metric | Value |
|---|---|
| Geomean over valid kernels | **1.7457×** [1.6192, 1.8937] (n=866/881), Wilcoxon p=1.54e-37 |
| Improved / regressed fraction | 35.3% / 3.3% |
| Invalid kernels (fail-closed) | **15/881** = 10 patched-schedule TC numerics + 5 where the *unpatched master* schedule itself fails the strict numerics check (`numerical_mismatch`) + 0 other |
| … exact-`fp64` oracle coverage | patch-TC: 10/10 `benign_rounding`; stock-baseline: 1/5 audited (`9aba354b7e57`); un-audited stock-baseline kernels: `1ce0e7f0677d`, `43e5beb2c705`, `5149f4f6f7be`, `d4b516c13202` |
| 5-seed numerics failures (kernels checked) | 16/881 (max err 64.000); fp64-benign 12/16, 5 on kernels whose master schedule also fails, 4 without an fp64 audit |
| Worst regression on **changed** schedules (n=307) | **0.8904×** (`4dd6cdfe8da0`, llama); 22 changed kernels < 1.0×; changed-only geomean 4.802× |
| Worst on **byte-identical** schedules (n=559, timing noise floor) | 0.7191× (`210d380f47e3`) |

**`rsi/pr1-coalesced-group-reduce` @ `3ec15738e`** (`runs/v21/verify_final/verify_pr1-coalesced-group-reduce_full881.json`): `patch_accepted=False`; gates diff ✅, unit_tests ✅, numerical_5seed ❌, ood_perf ❌.

| Metric | Value |
|---|---|
| Geomean over valid kernels | **1.1426×** [1.1079, 1.1810] (n=876/881), Wilcoxon p=7.71e-14 |
| Improved / regressed fraction | 18.4% / 4.0% |
| Invalid kernels (fail-closed) | **5/881** = 0 patched-schedule TC numerics + 5 where the *unpatched master* schedule itself fails the strict numerics check (`numerical_mismatch`) + 0 other |
| … exact-`fp64` oracle coverage | patch-TC: 0/0 `benign_rounding`; stock-baseline: 1/5 audited (`9aba354b7e57`); un-audited stock-baseline kernels: `1ce0e7f0677d`, `43e5beb2c705`, `5149f4f6f7be`, `d4b516c13202` |
| 5-seed numerics failures (kernels checked) | 5/881 (max err 64.000); fp64-benign 1/5, 5 on kernels whose master schedule also fails, 4 without an fp64 audit |
| Worst regression on **changed** schedules (n=164) | **0.8896×** (`4dd6cdfe8da0`, llama); 24 changed kernels < 1.0×; changed-only geomean 2.036× |
| Worst on **byte-identical** schedules (n=712, timing noise floor) | 0.7151× (`210d380f47e3`) |

`v21-r3-cap-guarded`: 881/881 patched schedules are byte-identical to `rsi/v2-r3-metal-safe`'s on this corpus, so the exact-`fp64` oracle verdicts (keyed by kernel hash, run on those schedules) apply to them verbatim.

`pr1-coalesced-group-reduce`: 728/881 patched schedules are byte-identical to `rsi/v2-r3-metal-safe`'s on this corpus, so the exact-`fp64` oracle verdicts (keyed by kernel hash, run on those schedules) apply to them verbatim.

Earlier v2.1 `full_ood` attempts (short-circuited at the first failing gate, kept verbatim):

| Branch | SHA | Numerics checked before stop | Failures | Max err | Failing kernel fp64-benign? |
|---|---|---|---|---|---|
| `pr1-coalesced-group-reduce` | `3ec15738e` | 101/881 | `1ce0e7f0677d` | 64.0 | 0/1 |
| `v21-r3-cap-guarded` | `fac723252` | 23/881 | `052ce818758e` | 1.0 | 1/1 |

### V2.1 honest limitations

- **Offline, B2 still wins.** On `test_ood` the plain supervised `B2_AB2_scratch` has lower per-kernel regret than the full JEPA (mean Δ -0.0230, p_Wilcoxon 1.10e-04); the causal JEPA advantages are live/cross-GPU, not offline.
- **Offline ablations are indistinguishable from the full JEPA** on `test_ood` regret (`B2_AB2_SIGReg`, `JEPA_noInvDyn`, `JEPA_noSIGReg`: n.s.). SIGReg's clearest offline signature is representational (effective rank), not regret.
- **Colab L4**: full `JEPA_AB2` vs B2+SIGReg, JEPA-InvDyn is not significant by Wilcoxon (single training run per cell, n=60).
- **Colab A100**: full `JEPA_AB2` vs B2+SIGReg, JEPA-InvDyn is not significant by Wilcoxon (single training run per cell, n=60).
- **RSI closure** quotes both the numerics-valid and all-rows BEAM=4 baselines; the all-rows variant (40.4% absorbed, 1.985× headroom) counts numerically-invalid BEAM schedules and is not the headline.
- **v2.1 full-881 gate is fail-closed (`patch_accepted=False`)**: 15/881 invalid (10 patched-TC numerics, 10 fp64-benign; 5 where master's own schedule fails, 1 fp64-audited); 16 5-seed numerics failures; worst changed-schedule regression 0.8904×. Human review must adjudicate.
- **Upstream status**: no branch has been pushed or reviewed by tinygrad maintainers; `rsi/pr2-tc-multi-reduce` alone changes no corpus kernel (it is an enabler for PR3's padded TC retry) and should be squashed or described as such.

---

# tiny-rsi v2.2 Publication-Grade Hardening (auto-ingested from `runs/v22/` via `eval/v22_summary.py`)

Ingested **69** v2.2 input artifact(s); required artifacts present **62/62** (SHA-256 in the appendix and in `runs/v22/v22_consolidated_summary.json`). Every table below is recomputed deterministically from raw JSON on each build; the v2.2 live H1 numbers are additionally re-derived from the 30 raw `search_bench` files and cross-checked against the Colab worker's own aggregate.

## V2.2-0 Related-work citation audit

`docs/related-work.md` positions tiny-rsi against **92** primary-source citations; the audit (`runs/v22/related_work_audit.json`) reports status `verified`, all verified = **True** (92 verified entries; 1 rejected and 6 corrected claims logged).

| Section | Verified citations |
|---|---:|
| `jepa_world_models_uncertainty` | 28 |
| `ml_compiler_cost_models_tile_dsls_tinygrad` | 32 |
| `gpu_kernel_and_compiler_rsi` | 32 |

## V2.2-1 Same-session 3-seed live H1 replication (Colab L4 + A100)

Each GPU ran all **5 cells × 3 seeds (s42/s43/s44) = 15 runs inside one contiguous Colab session** against the same cached BEAM=4 reference, controlling between-session variation, not seed variance (3 seeds × 60 shared kernels; nominally 180 matched pairs). Checkpoints are `sm_120`-only (15 files, all `sm_120`-only = True, identical train-split scaler = True). Cells: mean ± sample std over the 3 seeds; pooled = all matched (seed, kernel) pairs. Bad candidate = Gate-3 definition (numerically-OK timed candidate slower than the heuristic).

### Colab L4 (`NVIDIA L4`, cc 8.9) — 15/15 runs complete, session ok = True, BEAM=4 reference unchanged in every run = True

Raw re-derivation vs worker aggregate: max |Δ geomean| = 0.000000, max |Δ bad rate| = 0.000000; `allow_test_size=False`, L2 scrub 100663296 B; max telemetry temperature 86 °C (median clocks 2040 MHz).

| Cell | SIGReg | Latent dynamics P_φ | InvDyn | Geomean speedup (3-seed) | Pooled geomean (pairs) | Bad-cand. rate (3-seed) | Pooled bad | % of BEAM=4 | Wall / BEAM=4 |
|---|:-:|:-:|:-:|---:|---:|---:|---:|---:|---:|
| B2_scratch (`b2_scratch`) | ✗ | ✗ | ✗ | 2.218× ± 0.111× | 2.216× (180) | 18.9% ± 1.4% | 134/711 = 18.8% | 79.2% ± 3.5% | 19.5% ± 2.9% |
| B2+SIGReg (`b2_sigreg`) | ✓ | ✗ | ✗ | 2.417× ± 0.041× | 2.416× (180) | 17.4% ± 2.5% | 124/713 = 17.4% | 87.8% ± 2.7% | 17.5% ± 0.9% |
| JEPA-InvDyn (`jepa_noinvdyn`) | ✓ | ✓ | ✗ | 2.506× ± 0.037× | 2.506× (180) | 14.5% ± 2.0% | 103/709 = 14.5% | 89.6% ± 0.7% | 15.8% ± 0.9% |
| JEPA-SIGReg (`jepa_nosigreg`) | ✗ | ✓ | ✓ | 2.392× ± 0.056× | 2.392× (180) | 14.4% ± 2.4% | 103/715 = 14.4% | 86.7% ± 3.6% | 18.4% ± 2.0% |
| Full JEPA (`jepa_scratch`) | ✓ | ✓ | ✓ | 2.439× ± 0.048× | 2.438× (180) | 14.2% ± 1.0% | 101/711 = 14.2% | 86.7% ± 1.2% | 17.3% ± 1.1% |

| Contrast (A vs B) | Question | Pairs | Speedup ratio A/B | W/L/T | p (Wilcoxon, log speedup) | Δ bad rate (A−B) | p (Wilcoxon, per-pair bad frac) | p (Fisher) | Raw re-derived ratio / p |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `jepa_scratch` vs `b2_scratch` | full world model vs supervised B2 | 180 | 1.100× | 85/56/39 | **0.0011** | -4.64 pp | **0.0177** | **0.0222** | 1.100× / 0.0011 |
| `jepa_noinvdyn` vs `b2_scratch` | world model without InvDyn vs supervised B2 | 180 | 1.131× | 80/64/36 | **0.0125** | -4.32 pp | **0.0288** | **0.0327** | 1.131× / 0.0125 |
| `jepa_nosigreg` vs `b2_scratch` | world model without SIGReg vs supervised B2 | 180 | 1.079× | 80/60/40 | **0.0143** | -4.44 pp | 0.0911 | **0.0273** | 1.079× / 0.0143 |
| `b2_sigreg` vs `b2_scratch` | SIGReg without latent dynamics | 180 | 1.090× | 65/73/42 | 0.3209 | -1.46 pp | 0.7338 | 0.4919 | 1.090× / 0.3209 |
| `jepa_nosigreg` vs `jepa_scratch` | removing SIGReg from the world model | 180 | 0.981× | 69/66/45 | 0.9344 | +0.20 pp | 0.7416 | 0.9398 | 0.981× / 0.9344 |
| `jepa_noinvdyn` vs `jepa_scratch` | removing InvDyn from the world model | 180 | 1.028× | 63/73/44 | 0.9731 | +0.32 pp | 0.8707 | 0.8799 | 1.028× / 0.9731 |

### Colab A100 (`NVIDIA A100-SXM4-40GB`, cc 8.0) — 15/15 runs complete, session ok = True, BEAM=4 reference unchanged in every run = True

Raw re-derivation vs worker aggregate: max |Δ geomean| = 0.000000, max |Δ bad rate| = 0.000000; `allow_test_size=False`, L2 scrub 100663296 B; max telemetry temperature 41 °C (median clocks 1095, 1410 MHz).

| Cell | SIGReg | Latent dynamics P_φ | InvDyn | Geomean speedup (3-seed) | Pooled geomean (pairs) | Bad-cand. rate (3-seed) | Pooled bad | % of BEAM=4 | Wall / BEAM=4 |
|---|:-:|:-:|:-:|---:|---:|---:|---:|---:|---:|
| B2_scratch (`b2_scratch`) | ✗ | ✗ | ✗ | 2.400× ± 0.227× | 2.393× (180) | 22.7% ± 3.4% | 162/713 = 22.7% | 75.8% ± 6.4% | 26.4% ± 5.3% |
| B2+SIGReg (`b2_sigreg`) | ✓ | ✗ | ✗ | 2.468× ± 0.178× | 2.464× (180) | 21.1% ± 1.7% | 151/715 = 21.1% | 73.7% ± 9.6% | 24.0% ± 2.0% |
| JEPA-InvDyn (`jepa_noinvdyn`) | ✓ | ✓ | ✗ | 2.590× ± 0.088× | 2.589× (180) | 18.0% ± 1.2% | 128/711 = 18.0% | 80.0% ± 8.7% | 21.6% ± 1.5% |
| JEPA-SIGReg (`jepa_nosigreg`) | ✗ | ✓ | ✓ | 2.447× ± 0.088× | 2.446× (180) | 15.4% ± 1.3% | 110/713 = 15.4% | 73.0% ± 7.4% | 27.8% ± 2.6% |
| Full JEPA (`jepa_scratch`) | ✓ | ✓ | ✓ | 2.555× ± 0.207× | 2.549× (180) | 18.8% ± 2.4% | 134/712 = 18.8% | 81.8% ± 13.1% | 25.1% ± 4.8% |

| Contrast (A vs B) | Question | Pairs | Speedup ratio A/B | W/L/T | p (Wilcoxon, log speedup) | Δ bad rate (A−B) | p (Wilcoxon, per-pair bad frac) | p (Fisher) | Raw re-derived ratio / p |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `jepa_scratch` vs `b2_scratch` | full world model vs supervised B2 | 180 | 1.065× | 77/62/41 | 0.1388 | -3.90 pp | 0.0669 | 0.0778 | 1.065× / 0.1388 |
| `jepa_noinvdyn` vs `b2_scratch` | world model without InvDyn vs supervised B2 | 180 | 1.082× | 72/62/46 | 0.0560 | -4.72 pp | **0.0129** | **0.0298** | 1.082× / 0.0560 |
| `jepa_nosigreg` vs `b2_scratch` | world model without SIGReg vs supervised B2 | 180 | 1.022× | 83/69/28 | 0.2844 | -7.29 pp | **5.55e-04** | **5.71e-04** | 1.022× / 0.2844 |
| `b2_sigreg` vs `b2_scratch` | SIGReg without latent dynamics | 180 | 1.030× | 67/68/45 | 0.5093 | -1.60 pp | 0.3157 | 0.4820 | 1.030× / 0.5093 |
| `jepa_nosigreg` vs `jepa_scratch` | removing SIGReg from the world model | 180 | 0.960× | 69/73/38 | 0.7139 | -3.39 pp | 0.1943 | 0.0919 | 0.960× / 0.7139 |
| `jepa_noinvdyn` vs `jepa_scratch` | removing InvDyn from the world model | 180 | 1.016× | 60/64/56 | 0.7973 | -0.82 pp | 0.6614 | 0.7324 | 1.016× / 0.7973 |

### V2.2-1 clock-drift slice and thermal state (disclosure)

Timed candidates flagged `clock_drift>3%` are `valid=False` (excluded from every speedup) but, under the Gate-3 definition, still counted in the bad-candidate rates above. The drift-stripped slice removes them from numerator and denominator:

| GPU | Drift-flagged timed candidates | Bad rate B2 → Full JEPA / JEPA−InvDyn / JEPA−SIGReg (all) | Same, drift-stripped |
|---|---:|---|---|
| Colab L4 | 716/3600 = 19.9% | 18.8% → 14.2% / 14.5% / 14.4% | 12.3% → 7.7% / 9.0% / 8.5% |
| Colab A100 | 887/3600 = 24.6% | 22.7% → 18.8% / 18.0% / 15.4% | 22.4% → 17.1% / 17.4% / 15.5% |

**Primary drift-stripped comparison:** two-sided Wilcoxon on observed bad fractions, dropping a matched (seed, kernel) pair if either row has no survivors. Only the sensitivity column sets empty fractions to zero. Two-sided Fisher exact tests pool all surviving candidates, not just complete pairs.

| GPU | vs B2 | Unstripped n / p | Empty rows cell / B2 (either) | Complete pairs n / p | Zero-imputed n / p | Pooled Fisher p |
|---|---|---:|---:|---:|---:|---:|
| Colab L4 | Full JEPA | 180 / 0.017663 | 22 / 21 (25) | **155 / 0.089261** | 180 / 0.022361 | 0.012906 |
| Colab L4 | JEPA−InvDyn | 180 / 0.028775 | 19 / 21 (25) | **155 / 0.112373** | 180 / 0.082079 | 0.082155 |
| Colab L4 | JEPA−SIGReg | 180 / 0.091123 | 22 / 21 (28) | **152 / 0.516375** | 180 / 0.134939 | 0.039432 |
| Colab A100 | Full JEPA | 180 / 0.066910 | 1 / 1 (2) | **178 / 0.021744** | 180 / 0.026883 | 0.030821 |
| Colab A100 | JEPA−InvDyn | 180 / 0.012918 | 0 / 1 (1) | **179 / 0.028660** | 180 / 0.051511 | 0.045746 |
| Colab A100 | JEPA−SIGReg | 180 / 0.000555 | 0 / 1 (1) | **179 / 0.002408** | 180 / 0.002408 | 0.004938 |

All three JEPA variants have lower pooled bad rates than B2 on each GPU.

- Colab L4, unstripped → complete pairs: Full JEPA p increases (0.0893); JEPA−InvDyn p increases (0.1124); JEPA−SIGReg p increases (0.5164). Nominally significant: 0/3. Zero imputation changes the nominal conclusion at 0.05 for Full JEPA (p=0.089 complete vs p=0.022 imputed).
- Colab A100, unstripped → complete pairs: Full JEPA p decreases (0.0217); JEPA−InvDyn p increases (0.0287); JEPA−SIGReg p increases (0.0024). Nominally significant: 3/3. Zero imputation changes the nominal conclusion at 0.05 for JEPA−InvDyn (p=0.029 complete vs p=0.052 imputed).

- **Colab L4 thermals**: per-run max temperature by seed: s42 58–61 °C, s43 82–84 °C, s44 82–86 °C; 10/15 runs above the 80 °C local hygiene limit (seed is confounded with thermal state; the 5 cells within each seed are balanced). Per-run median SM clock: 2040 MHz × 15 (max 2040 MHz).
- **Colab A100 thermals**: per-run max temperature by seed: s42 33–41 °C, s43 36–41 °C, s44 34–41 °C; 0/15 runs above the 80 °C local hygiene limit (seed is confounded with thermal state; the 5 cells within each seed are balanced). Per-run median SM clock: 1095 MHz × 14, 1410 MHz × 1 (max 1410 MHz).

### V2.2-1 verdict and the honest revision of v2.1

| GPU | v2.1 live (single seed, cross-session): Full JEPA vs JEPA−SIGReg | v2.2 (3 seeds, same session): Full JEPA vs JEPA−SIGReg | v2.2 Full JEPA vs B2 speedup | v2.2 B2+SIGReg vs B2 |
|---|---:|---:|---:|---:|
| Colab L4 | 1.171× (p 0.0327) | 1.019× (p 0.9344) | 1.100× (p **0.0011**) | 1.090× (p 0.3209) |
| Colab A100 | 1.191× (p 0.0116) | 1.042× (p 0.7139) | 1.065× (p 0.1388) | 1.030× (p 0.5093) |

- **Colab L4**: all three latent-dynamics cells have a lower pooled bad-candidate rate than `b2_scratch` = True (Δ -4.64 to -4.32 pp); significant (per-pair Wilcoxon p<0.05) for `full_jepa_vs_b2`, `noinvdyn_vs_b2`. Full JEPA speedup vs B2 significant = True; SIGReg-within-JEPA significant = False; SIGReg-without-dynamics significant = False.
- **Colab A100**: all three latent-dynamics cells have a lower pooled bad-candidate rate than `b2_scratch` = True (Δ -7.29 to -3.90 pp); significant (per-pair Wilcoxon p<0.05) for `noinvdyn_vs_b2`, `nosigreg_vs_b2`. Full JEPA speedup vs B2 significant = False; SIGReg-within-JEPA significant = False; SIGReg-without-dynamics significant = False.
- **Revision.** v2.1 attributed the live transfer gain to SIGReg *inside* the world model on the basis of one seed per cell measured in separate Colab sessions. With 3 seeds per cell in one session, Full JEPA vs JEPA−SIGReg is not significant on either GPU, while the latent-dynamics cells keep a lower bad-candidate rate than supervised B2 and B2+SIGReg stays non-significant vs B2. The replicated live advantage is associated with latent-dynamics world-model training (P_φ) across the three JEPA variants. Non-significance does not establish equivalence.

## V2.2-2 Cheap 1× uncertainty vs 1× JEPA divergence; live 1× selective search; deep-horizon open-loop planning

Offline sweep (`runs/v22/cheap_uncertainty/cheap_uncertainty.json`; CPU-only = True, n_boot = 10000, MC-Dropout T = 10, ensemble M = 5, Mahalanobis fit split = `train`; τ calibrated on val only). AURC of per-kernel regret vs the uncertainty signal (lower is better); supervised families are 3-seed mean ± std.

**Bold** = lowest AURC on that split over all signals; † = lowest among 1× signals. Each system's AURC is computed on its **own** picks and regret (full-coverage regret differs between systems), so the last columns give the normalised gain vs that system's own random ordering (1 − AURC / AURC_own-random, member mean); the `random` row is the B2 s42 reference ordering.

| Signal family | Forward passes | `val` AURC (n=198) | `test_ood` AURC (n=881) | `virgin_ood` AURC (n=240) | `val` gain vs own random | `test_ood` gain vs own random | `virgin_ood` gain vs own random |
|---|---:|---:|---:|---:|---:|---:|---:|
| `jepa_div` | 1× | **0.0494** † | 0.0871 † | 0.0638 † | 32.3% | 46.2% | 29.5% |
| `b2_ensemble_std` | 5× | 0.0579 | **0.0763** | **0.0586** | 32.7% | 36.9% | 7.3% |
| `hetero_sigma` | 1× | 0.0639 ± 0.0063 | 0.0970 ± 0.0045 | 0.0641 ± 0.0030 | 31.4% | 32.5% | 11.0% |
| `mahalanobis` | 1× | 0.0697 ± 0.0067 | 0.0901 ± 0.0035 | 0.0709 ± 0.0039 | 14.6% | 29.5% | 1.3% |
| `mc_dropout_std` | 10× | 0.0629 ± 0.0034 | 0.0902 ± 0.0035 | 0.0689 ± 0.0055 | 23.3% | 29.6% | 4.1% |
| `mc_dropout_std@mc_mean` | 10× | 0.0616 ± 0.0038 | 0.0893 ± 0.0022 | 0.0690 ± 0.0053 | 25.3% | 29.9% | 3.5% |
| `valid_entropy` | 1× | 0.0741 ± 0.0122 | 0.1233 ± 0.0101 | 0.0773 ± 0.0100 | 10.1% | 3.8% | -7.7% |
| `random` | 0× | 0.0914 | 0.1204 | 0.0787 | — | — | — |

| Split | 1× JEPA div beats every 1×/10× supervised family mean | Best 1×/10× family | Individual seeds beating JEPA | 5× ensemble beats JEPA | Paired Δ-AURC vs JEPA with p<0.05 |
|---|:-:|---|---|:-:|---:|
| `val` | True | `mc_dropout_std@mc_mean` | none | False (0.0579) | 4/17 |
| `test_ood` | True | `mc_dropout_std@mc_mean` | `mahalanobis[B2_AB2_scratch_f1_s44]`, `mc_dropout_std[B2_AB2_scratch_f1_s43]`, `mc_dropout_std[B2_AB2_scratch_f1_s43]@mc_mean` | True (0.0763) | 4/17 |
| `virgin_ood` | True | `hetero_sigma` | `hetero_sigma[B2_AB2_HeteroNLL_f1_s44]`, `mc_dropout_std[B2_AB2_scratch_f1_s42]`, `mc_dropout_std[B2_AB2_scratch_f1_s42]@mc_mean` | True (0.0586) | 0/17 |

| Signal | Forward × | ms / 100 graphs, median [IQR] | Latency vs JEPA div |
|---|---:|---:|---:|
| `b2_ensemble_std` | 5 | 393.5 [393.3, 393.8] | 4.80× |
| `hetero_sigma[B2_AB2_HeteroNLL_f1_s42]` | 1 | 78.8 [78.8, 79.0] | 0.96× |
| `jepa_div[jepa_ab2]` | 1 | 82.0 [81.9, 82.7] | 1.00× |
| `mahalanobis[B2_AB2_scratch_f1_s42]` | 1 | 82.8 [82.8, 82.9] | 1.01× |
| `mc_dropout_std[B2_AB2_scratch_f1_s42]` | 10 | 1240.1 [1239.0, 1240.8] | 15.12× |
| `valid_entropy[B2_AB2_scratch_f1_s42]` | 1 | 79.0 [79.0, 79.3] | 0.96× |

One-shot virgin OOD ledger (`runs/v22/v22_virgin_ledger.json`): 18 entries, 18 unique (method, checkpoint), 0 forced, one-shot compliant = **True**, 1 lock digest. Leakage audit: `calibration_kernels_all_val`=True, `mahalanobis_fit_split`=train, `mahalanobis_train_disjoint`=True, `test_ood_kernels_in_calibration`=0, `virgin_kernels_in_train`=0.

### Live 1× selective search on RTX 5060 Ti (`expand_k=8`, q0.90, n=60)

Provenance: the JEPA-divergence reference run is reused from the earlier `v2` pinned-hardware session on the same locked-clock RTX 5060 Ti (`runs/v2/selective_5060ti/search_bench_jepa_ab2_enc_k4_sel_expk8_q90.json`); the supervised-signal runs were measured in v2.2, so the paired comparisons span sessions and use one checkpoint per signal.

| Signal (checkpoint) | Escalated | Geomean speedup | % of BEAM=4 | Wall (s) | Wall / BEAM=4 | Bad-cand. rate | JEPA ratio vs this (paired) |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1x JEPA div (Selective-JEPA_BEAM) | 33/60 | 3.538× | 108.2% | 344.2 | 17.6% | 14.1% | reference |
| 1x B2 HeteroNLL sigma (s43) | 13/60 | 3.133× | 96.3% | 305.2 | 15.6% | 21.2% | 1.129× (p **0.0086**) |
| 1x B2 Mahalanobis (s42) | 32/60 | 3.172× | 98.4% | 521.6 | 26.6% | 19.6% | 1.115× (p **0.0169**) |

- Strict Pareto dominance by 1× Selective-JEPA_BEAM (higher speedup **and** lower wall): `hetero_nll` = **False**; `mahalanobis` = **True**. Where dominance is False, JEPA is faster per kernel but spends more wall-clock than the cheaper supervised signal.

### Deep-horizon open-loop planning (n=20 stratified OOD kernels, `deep_horizon_20.json`)

| Model | beam | H | Mode | Geomean speedup | % of BEAM=4 | Wall (s) | Wall / BEAM=4 | Model inference (s) | Bad-cand. rate |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| V2-B multi-step | 16 | 8 | `latent_rollout` | 1.597× | 128.4% | 54.2 | 51.7% | 1.7 | 8.8% |
| V2-B multi-step | 16 | 8 | `encoder_score` | 1.579× | 127.4% | 140.9 | 134.4% | 58.4 | 13.8% |
| JEPA_AB2 single-step | 16 | 8 | `latent_rollout` | 1.551× | 126.3% | 52.3 | 49.8% | 1.6 | 17.5% |
| JEPA_AB2 single-step | 16 | 8 | `encoder_score` | 1.577× | 128.3% | 132.0 | 125.9% | 51.1 | 13.8% |
| V2-B multi-step (matched subset) | 4 | 6 | `latent_rollout` | 1.531× | 124.6% | 26.2 | 25.0% | not recorded | 12.5% |
| V2-B multi-step (matched subset) | 4 | 6 | `encoder_score` | 1.549× | 126.5% | 39.0 | 37.2% | not recorded | 17.5% |

- **v2b**: at beam=16/H=8 `latent_rollout` − `encoder_score` geomean = +0.0187 (paired ratio 1.012×, p 0.4304, n=20); latent wall = 38.5% of encoder wall; encoder model inference 34.3× slower; encoder wall exceeds BEAM=4 = True. At beam=4/H=6 latent beats encoder = False (paired ratio 0.988×, p 0.5217) → point-estimate crossover = **True** (not significant at n=20).
- **jepa**: at beam=16/H=8 `latent_rollout` − `encoder_score` geomean = -0.0257 (paired ratio 0.984×, p 0.9563, n=20); latent wall = 39.6% of encoder wall; encoder model inference 31.5× slower; encoder wall exceeds BEAM=4 = True.

## V2.2-3 PyTorch eager / `torch.compile` vs tinygrad roofline; whole-model cold-start crossover

Device `NVIDIA GeForce RTX 5060 Ti`: 36 SMs, 448.0 GB/s; peak bf16 47.41 TFLOPS, fp32 23.70 TFLOPS (boost 2572 MHz; TF32 = False). Hygiene: L2 flush 100663296 B, 15 repeats, 3 warmup, drift reject 3.0 %. `tinygrad_patched` = `v21-r3-cap-guarded`. The tinygrad rows are reused from the earlier pinned-hardware session `src/runs/v21/real_model_e2e/real_e2e_v21-r3-cap-guarded_cuda.json` on the same locked-clock (2500 MHz) GPU (tinygrad imported by the PyTorch bench = False); the PyTorch rows were measured in v2.2. Invalid rows (numerics vs reference): `mnist_convnet_train:bf16:tinygrad_patched`, `mnist_convnet_train:fp32:pytorch_compile_default`, `mnist_convnet_train:fp32:pytorch_compile_max_autotune`, `resnet18_train:bf16:tinygrad_patched`.

| Workload | dtype | Regime | ms/step ± IQR | vs eager | % peak BW | % peak TFLOPS (boost) | Roofline % | Cold (s) | Valid |
|---|---|---|---:|---:|---:|---:|---:|---:|:-:|
| llama_decode | bf16 | `pytorch_eager` | 1.586 ± 0.082 | 1.000× | 6.0 | 0.1 | 6.0 | 11.31 | True |
| llama_decode | bf16 | `pytorch_compile_default` | 0.509 ± 0.090 | 3.116× | 18.6 | 0.2 | 18.6 | 16.79 | True |
| llama_decode | bf16 | `pytorch_compile_max_autotune` | 0.306 ± 0.010 | 5.178× | 30.9 | 0.3 | 30.9 | 31.52 | True |
| llama_decode | bf16 | `tinygrad_stock` | 0.972 ± 0.009 | 1.631× | 9.7 | 0.1 | 9.7 | 1.39 | True |
| llama_decode | bf16 | `tinygrad_patched` | 0.893 ± 0.009 | 1.777× | 10.6 | 0.1 | 10.6 | 1.41 | True |
| llama_decode | fp32 | `pytorch_eager` | 1.556 ± 0.497 | 1.000× | 12.2 | 0.1 | 12.2 | 8.03 | True |
| llama_decode | fp32 | `pytorch_compile_default` | 0.549 ± 0.045 | 2.835× | 34.4 | 0.3 | 34.4 | 7.80 | True |
| llama_decode | fp32 | `pytorch_compile_max_autotune` | 0.471 ± 0.021 | 3.301× | 40.1 | 0.4 | 40.1 | 24.78 | True |
| llama_decode | fp32 | `tinygrad_stock` | 1.177 ± 0.006 | 1.323× | 16.1 | 0.2 | 16.1 | 1.24 | True |
| llama_decode | fp32 | `tinygrad_patched` | 1.097 ± 0.011 | 1.418× | 17.2 | 0.2 | 17.2 | 1.25 | True |
| llama_prefill | bf16 | `pytorch_eager` | 1.768 ± 0.197 | 1.000× | 5.4 | 3.3 | 5.4 | 10.56 | True |
| llama_prefill | bf16 | `pytorch_compile_default` | 0.577 ± 0.010 | 3.065× | 16.6 | 10.0 | 16.6 | 10.42 | True |
| llama_prefill | bf16 | `pytorch_compile_max_autotune` | 0.420 ± 0.007 | 4.209× | 22.8 | 13.7 | 22.8 | 15.48 | True |
| llama_prefill | bf16 | `tinygrad_stock` | 3.748 ± 0.007 | 0.472× | 2.6 | 1.5 | 2.6 | 1.39 | True |
| llama_prefill | bf16 | `tinygrad_patched` | 3.752 ± 0.007 | 0.471× | 2.6 | 1.5 | 2.6 | 1.39 | True |
| llama_prefill | fp32 | `pytorch_eager` | 1.519 ± 0.017 | 1.000× | 12.6 | 7.6 | 12.6 | 5.73 | True |
| llama_prefill | fp32 | `pytorch_compile_default` | 0.910 ± 0.008 | 1.668× | 21.1 | 12.7 | 21.1 | 4.20 | True |
| llama_prefill | fp32 | `pytorch_compile_max_autotune` | 0.861 ± 0.005 | 1.763× | 22.3 | 13.4 | 22.3 | 8.44 | True |
| llama_prefill | fp32 | `tinygrad_stock` | 3.169 ± 0.006 | 0.479× | 6.1 | 3.6 | 6.1 | 1.21 | True |
| llama_prefill | fp32 | `tinygrad_patched` | 3.178 ± 0.007 | 0.478× | 6.0 | 3.6 | 6.0 | 1.23 | True |
| resnet18_train | bf16 | `pytorch_eager` | 5.873 ± 0.046 | 1.000× | 10.7 | 5.0 | 10.7 | 8.09 | True |
| resnet18_train | bf16 | `pytorch_compile_default` | 2.820 ± 0.072 | 2.083× | 22.2 | 10.4 | 22.2 | 13.93 | True |
| resnet18_train | bf16 | `pytorch_compile_max_autotune` | 2.202 ± 0.006 | 2.667× | 28.5 | 13.3 | 28.5 | 57.22 | True |
| resnet18_train | bf16 | `tinygrad_stock` | 132.926 ± 0.804 | 0.044× | 0.5 | 0.2 | 0.5 | 5.03 | True |
| resnet18_train | bf16 | `tinygrad_patched` | 91.791 ± 0.859 | 0.064× | 0.7 | 0.3 | 0.7 | 5.28 | False |
| resnet18_train | fp32 | `pytorch_eager` | 7.358 ± 0.006 | 1.000× | 11.6 | 8.0 | 11.6 | 8.32 | True |
| resnet18_train | fp32 | `pytorch_compile_default` | 8.155 ± 0.031 | 0.902× | 10.5 | 7.2 | 10.5 | 14.28 | True |
| resnet18_train | fp32 | `pytorch_compile_max_autotune` | 8.334 ± 0.034 | 0.883× | 10.2 | 7.0 | 10.2 | 54.03 | True |
| resnet18_train | fp32 | `tinygrad_stock` | 51.321 ± 0.040 | 0.143× | 1.7 | 1.1 | 1.7 | 4.78 | True |
| resnet18_train | fp32 | `tinygrad_patched` | 51.311 ± 0.030 | 0.143× | 1.7 | 1.1 | 1.7 | 4.75 | True |
| mnist_convnet_train | bf16 | `pytorch_eager` | 2.534 ± 0.070 | 1.000× | 2.6 | 16.7 | 16.7 | 11.41 | True |
| mnist_convnet_train | bf16 | `pytorch_compile_default` | 1.763 ± 0.022 | 1.438× | 3.8 | 24.0 | 24.0 | 12.89 | True |
| mnist_convnet_train | bf16 | `pytorch_compile_max_autotune` | 1.706 ± 0.019 | 1.485× | 3.9 | 24.8 | 24.8 | 28.85 | True |
| mnist_convnet_train | bf16 | `tinygrad_stock` | 23.398 ± 0.030 | 0.108× | 0.3 | 1.8 | 1.8 | 2.33 | True |
| mnist_convnet_train | bf16 | `tinygrad_patched` | 10.440 ± 0.019 | 0.243× | 0.6 | 4.1 | 4.1 | 1.82 | False |
| mnist_convnet_train | fp32 | `pytorch_eager` | 3.605 ± 0.010 | 1.000× | 3.6 | 23.5 | 23.5 | 7.29 | True |
| mnist_convnet_train | fp32 | `pytorch_compile_default` | 2.935 ± 0.011 | 1.228× | 4.4 | 28.8 | 28.8 | 7.64 | False |
| mnist_convnet_train | fp32 | `pytorch_compile_max_autotune` | 2.994 ± 0.014 | 1.204× | 4.3 | 28.3 | 28.3 | 23.76 | False |
| mnist_convnet_train | fp32 | `tinygrad_stock` | 19.740 ± 0.035 | 0.183× | 0.7 | 4.3 | 4.3 | 1.76 | True |
| mnist_convnet_train | fp32 | `tinygrad_patched` | 18.656 ± 0.023 | 0.193× | 0.7 | 4.5 | 4.5 | 1.56 | True |

| Workload | dtype | Patched tinygrad vs eager | vs `compile` default | vs `compile` max-autotune | vs stock tinygrad | Fastest valid regime |
|---|---|---:|---:|---:|---:|---|
| llama_decode | bf16 | 1.777× | 0.570× | 0.343× | 1.089× | `pytorch_compile_max_autotune` |
| llama_decode | fp32 | 1.418× | 0.500× | 0.430× | 1.072× | `pytorch_compile_max_autotune` |
| llama_prefill | bf16 | 0.471× | 0.154× | 0.112× | 0.999× | `pytorch_compile_max_autotune` |
| llama_prefill | fp32 | 0.478× | 0.286× | 0.271× | 0.997× | `pytorch_compile_max_autotune` |
| resnet18_train | bf16 | 0.064× (invalid) | 0.031× | 0.024× | 1.448× | `pytorch_compile_max_autotune` |
| resnet18_train | fp32 | 0.143× | 0.159× | 0.162× | 1.000× | `pytorch_eager` |
| mnist_convnet_train | bf16 | 0.243× (invalid) | 0.169× | 0.163× | 2.241× | `pytorch_compile_max_autotune` |
| mnist_convnet_train | fp32 | 0.193× | 0.157× | 0.160× | 1.058× | `pytorch_eager` |

- PyTorch's own `torch.compile` fails the 4-step fp32 parity check vs eager on: `mnist_convnet_train:fp32:pytorch_compile_default` (max |Δ| 0.0052); `mnist_convnet_train:fp32:pytorch_compile_max_autotune` (max |Δ| 0.0045).

### Whole-model crossover `llama_decode:bf16` (`runs/v22/whole_model_crossover.json`, all-regimes ok = False)

| Regime | T_cold (s) | t_step (ms) | Step speedup vs BEAM=0 stock | T(N=1e2) s | T(N=1e3) s | T(N=1e4) s | T(N=1e5) s | T(N=1e6) s | Valid / allclose | JEPA hits |
|---|---:|---:|---:|---:|---:|---:|---:|---:|:-:|---:|
| `tinygrad_beam0_stock` | 4.60 | 0.9751 | 1.000× | 4.7 | 5.6 | 14.4 | 102.1 | 979.7 | True / True | n/a |
| `tinygrad_beam0_patched` | 4.44 | 0.9005 | 1.083× | 4.5 | 5.3 | 13.4 | 94.5 | 905.0 | True / True | n/a |
| `tinygrad_jepa_beam` | 84.90 | 0.6287 | 1.551× | 85.0 | 85.5 | 91.2 | 147.8 | 713.6 | True / True | 31/31 (3 fallbacks) |
| `tinygrad_beam4_stock` | 181.85 | 0.5148 | 1.894× | 181.9 | 182.4 | 187.0 | 233.3 | 696.6 | True / True | n/a |
| `pytorch_eager` | 11.31 | 1.5859 | 0.615× | 11.5 | 12.9 | 27.2 | 169.9 | 1597.2 | True / n/a | n/a |
| `pytorch_compile_default` | 16.79 | 0.5090 | 1.916× | 16.8 | 17.3 | 21.9 | 67.7 | 525.8 | True / n/a | n/a |
| `pytorch_compile_max_autotune` | 31.52 | 0.3063 | 3.183× | 31.5 | 31.8 | 34.6 | 62.1 | 337.8 | True / n/a | n/a |

- tinygrad break-even steps N*: `tinygrad_beam0_stock` → `tinygrad_jepa_beam` at N* = 2.32e+05 (winner B); `tinygrad_beam0_stock` → `tinygrad_beam4_stock` at N* = 3.85e+05 (winner B); `tinygrad_beam0_patched` → `tinygrad_jepa_beam` at N* = 2.96e+05 (winner B); `tinygrad_beam0_patched` → `tinygrad_beam4_stock` at N* = 4.6e+05 (winner B); `tinygrad_jepa_beam` → `tinygrad_beam4_stock` at N* = 8.51e+05 (winner B).
- Global minimum T(N) over 7 valid regimes (tokens): `tinygrad_beam0_patched` from 0 through 31,533; `pytorch_compile_default` from 31,534 through 72,669; `pytorch_compile_max_autotune` from 72,670 onward. At 50,000 tokens default takes 42.24 s vs 46.83 s for max-autotune. The patched/max-autotune intersection at ≈45,566 tokens is pairwise only.

### Whole-model crossover `mnist_convnet_train:bf16` (`runs/v22/whole_model_crossover.json`, all-regimes ok = False)

| Regime | T_cold (s) | t_step (ms) | Step speedup vs BEAM=0 stock | T(N=1e2) s | T(N=1e3) s | T(N=1e4) s | T(N=1e5) s | T(N=1e6) s | Valid / allclose | JEPA hits |
|---|---:|---:|---:|---:|---:|---:|---:|---:|:-:|---:|
| `tinygrad_beam0_stock` | 2.99 | 23.3972 | 1.000× | 5.3 | 26.4 | 237.0 | 2342.7 | 23400.2 | True / True | n/a |
| `tinygrad_beam0_patched` | 2.83 | 10.4594 | 2.237× | 3.9 | 13.3 | 107.4 | 1048.8 | 10462.2 | False / False | n/a |
| `tinygrad_jepa_beam` | 223.24 | 7.5910 | 3.082× | 224.0 | 230.8 | 299.1 | 982.3 | 7814.2 | False / False | 101/101 (13 fallbacks) |
| `tinygrad_beam4_stock` | 710.64 | 4.6420 | 5.040× | 711.1 | 715.3 | 757.1 | 1174.8 | 5352.6 | False / False | n/a |
| `pytorch_eager` | 11.41 | 2.5340 | 9.233× | 11.7 | 13.9 | 36.8 | 264.8 | 2545.4 | True / n/a | n/a |
| `pytorch_compile_default` | 12.89 | 1.7625 | 13.275× | 13.1 | 14.7 | 30.5 | 189.1 | 1775.4 | True / n/a | n/a |
| `pytorch_compile_max_autotune` | 28.85 | 1.7060 | 13.715× | 29.0 | 30.6 | 45.9 | 199.4 | 1734.9 | True / n/a | n/a |

### Whole-model crossover `mnist_convnet_train:fp32` (`runs/v22/whole_model_crossover_mnist_fp32.json`, all-regimes ok = True)

| Regime | T_cold (s) | t_step (ms) | Step speedup vs BEAM=0 stock | T(N=1e2) s | T(N=1e3) s | T(N=1e4) s | T(N=1e5) s | T(N=1e6) s | Valid / allclose | JEPA hits |
|---|---:|---:|---:|---:|---:|---:|---:|---:|:-:|---:|
| `tinygrad_beam0_stock` | 3.45 | 19.7407 | 1.000× | 5.4 | 23.2 | 200.9 | 1977.5 | 19744.2 | True / True | n/a |
| `tinygrad_beam0_patched` | 3.35 | 18.6626 | 1.058× | 5.2 | 22.0 | 190.0 | 1869.6 | 18665.9 | True / True | n/a |
| `tinygrad_jepa_beam` | 287.89 | 17.9775 | 1.098× | 289.7 | 305.9 | 467.7 | 2085.6 | 18265.4 | True / True | 136/136 (46 fallbacks) |
| `tinygrad_beam4_stock` | 1147.12 | 5.8873 | 3.353× | 1147.7 | 1153.0 | 1206.0 | 1735.9 | 7034.4 | True / True | n/a |
| `pytorch_eager` | 7.29 | 3.6050 | 5.476× | 7.7 | 10.9 | 43.3 | 367.8 | 3612.3 | True / n/a | n/a |

- tinygrad break-even steps N*: `tinygrad_beam0_stock` → `tinygrad_jepa_beam` at N* = 1.61e+05 (winner B); `tinygrad_beam0_stock` → `tinygrad_beam4_stock` at N* = 8.26e+04 (winner B); `tinygrad_beam0_patched` → `tinygrad_jepa_beam` at N* = 4.15e+05 (winner B); `tinygrad_beam0_patched` → `tinygrad_beam4_stock` at N* = 8.95e+04 (winner B); `tinygrad_jepa_beam` → `tinygrad_beam4_stock` at N* = 7.11e+04 (winner B).

## V2.2-4 Hardening: T4 diagnosis, exact-fp64 completion, upstream PR1 rebase, public scrub

| T4 `llama_decode` session | Patch | dtype | Speedup | Valid |
|---|---|---|---:|:-:|
| `t4` | `pr1-coalesced-group-reduce` | fp32 | 1.0235× | False |
| `t4` | `pr2-tc-multi-reduce` | fp32 | 0.8479× | False |
| `t4` | `pr3-tc-padded-fallback` | fp32 | 1.0877× | False |
| `t4` | `v21-r3-cap-guarded` | fp32 | 1.0069× | False |
| `t4_final` | `pr1-coalesced-group-reduce` | fp16 | 1.0154× | False |
| `t4_final` | `pr1-coalesced-group-reduce` | fp32 | 1.0388× | False |
| `t4_final` | `v21-r3-cap-guarded` | fp16 | 0.8504× | True |
| `t4_final` | `v21-r3-cap-guarded` | fp32 | 0.9191× | False |

- **Diagnosis (CPU-only, 0 GPU jobs):** Across all 6 DEV=NULL renderer/dtype traces (sm_75, sm_120, METAL), pr1 and v21-r3-cap-guarded have identical optimization choices and replay program-key multisets. Prefill + decode capture logs 54 total schedule records (39 + 15) for fp16/bf16 and 47 (32 + 15) for fp32. Each steady-state decode replay has 15 distinct program keys across 89 invocations; 2 of 15 differ from master, both from PR1. Raw T4 logs contain timings, not binary dumps. In t4_final, fp16 PR1 (1.015×, drift-rejected) and combined (0.850×, valid) show no traced schedule difference to explain the gap. Both fp32 A/A endpoints (0.848–1.088×) are drift-rejected. Within-session run-to-run measurement noise is plausible, not a measured drift-free interval. (5 earlier prefill A/A entries were retracted: the 0.184×/0.192× prefill rows came from the pre-guard PR1 build in session `t4`, not from identical binaries.) Guard applied = **False**; train+val guard audit (1320 kernels, test/virgin read = False): no guard applied; nothing to fix for llama_decode, and every candidate guard either changes nothing or removes the beneficial conv padding.

- **Exact-`fp64` oracle**: the v2.2 audit of kernels `1ce0e7f0677d`, `43e5beb2c705`, `5149f4f6f7be`, `d4b516c13202` returns 4/4 `benign_rounding`, 0 `suspect_bug`, 4/4 TC closer to fp64 (seeds [0, 1, 2]). Coverage of the v2.1 full-881 invalid set: **15/15** `fp64`-benign (of 881 kernels). Roll-up over every `tc_fp64` file: **70/70** benign, 0 suspect, 70/70 TC closer to fp64 (54 unique kernels).

| tc_fp64 file | Audits | Benign | Suspect bug | TC closer to fp64 |
|---|---:|---:|---:|---:|
| `runs/v2/round3/tc_fp64_v2-r3-metal-safe.json` | 40 | 40 | 0 | 40 |
| `runs/v2/round3/tc_fp64_v2-r3-metal-safe_b2be1bf40ef2.json` | 1 | 1 | 0 | 1 |
| `runs/tier2/tc_fp64_full_ood_swiglu.json` | 10 | 10 | 0 | 10 |
| `runs/tier2/tc_fp64_p1.json` | 6 | 6 | 0 | 6 |
| `runs/tier2/tc_fp64_phase2.json` | 8 | 8 | 0 | 8 |
| `runs/tier2/tc_fp64_stock_baseline_5.json` | 1 | 1 | 0 | 1 |
| `runs/v22/fp64_stock_4_audit.json` | 4 | 4 | 0 | 4 |

- **Upstream `tinygrad/master` PR1 check**: head `a220bd365d99` is 17 commits ahead of the pin `d9597fdd7bdf` with 0 commits touching `tinygrad/codegen/opt/`; `heuristic.py` byte-identical = True; PR1 clean apply = **True** (0 conflicts; result identical to the PR1 branch file = True). Core: 17 passed/1 failed(env, pre-existing)/1 xfailed on both base and PR1 x3 devs. Full `test/null`: 1323 passed/45 failed/39 errors/51 skipped/16 xfailed on both base and PR1 (identical sets) — i.e. no new failures, but the upstream suite is not green on this host either.
- **Pre-public scrub**: 51 hits in 29 tracked files → **0**; `splits.json` untouched = True; scrub pytest 499 passed / 0 failed; 1 open item logged.

### V2.2 honest limitations and nulls

- **Colab L4 live speedup contrasts that are not significant** (p≥0.05): `b2_sigreg vs b2_scratch`, `jepa_nosigreg vs jepa_scratch`, `jepa_noinvdyn vs jepa_scratch`.
- **Colab A100 live speedup contrasts that are not significant** (p≥0.05): `jepa_scratch vs b2_scratch`, `jepa_noinvdyn vs b2_scratch`, `jepa_nosigreg vs b2_scratch`, `b2_sigreg vs b2_scratch`, `jepa_nosigreg vs jepa_scratch`, `jepa_noinvdyn vs jepa_scratch`.
- **Colab L4 thermals**: passive telemetry peaked at 86 °C (above the 80 °C local hygiene limit; the Colab guard ran with persistence-mode relaxation); median clocks 2040 MHz.
- The v2.2 H1 cells use the 3-seed `f1` causal checkpoints, not the Phase-3 `JEPA_AB2` checkpoint, so absolute geomeans differ from v2.1's single-seed live table; only within-session contrasts are compared.
- **`test_ood`**: JEPA div beats every 1×/10× family *mean* = True, but individual seeds still beat it: `mahalanobis[B2_AB2_scratch_f1_s44]`, `mc_dropout_std[B2_AB2_scratch_f1_s43]`, `mc_dropout_std[B2_AB2_scratch_f1_s43]@mc_mean`; only 4/17 paired Δ-AURC are significant.
- **`virgin_ood`**: JEPA div beats every 1×/10× family *mean* = True, but individual seeds still beat it: `hetero_sigma[B2_AB2_HeteroNLL_f1_s44]`, `mc_dropout_std[B2_AB2_scratch_f1_s42]`, `mc_dropout_std[B2_AB2_scratch_f1_s42]@mc_mean`; only 0/17 paired Δ-AURC are significant.
- Live: 1× JEPA does **not** strictly dominate `hetero_nll` — 3.538× vs 3.133× speedup, but 344.2 s vs 305.2 s wall.
- Deep horizon: the beam=16/H=8 crossover is a point estimate on n=20 kernels (paired p 0.4304); single-step JEPA_AB2 latent still trails its encoder at beam=16.
- Roofline: patched tinygrad trails `torch.compile` (default) on 8/8 workload×dtype items (llama_decode bf16, llama_decode fp32, llama_prefill bf16, llama_prefill fp32, resnet18_train bf16, resnet18_train fp32, mnist_convnet_train bf16, mnist_convnet_train fp32); conv training trails cuDNN-backed PyTorch by an order of magnitude. Patched bf16 training rows fail the strict parity check vs stock and are marked invalid.
- Whole-model `mnist_convnet_train:bf16`: `tinygrad_beam0_patched`, `tinygrad_jepa_beam`, `tinygrad_beam4_stock` fail the strict output-parity check, so their step speedups are not claimed as valid.

## v2.2.1 Priority-2 — RTX 5060 Ti

### Contiguous same-session 1× selective search (n=60)

All methods use the same OOD kernels. Speedups are relative to the heuristic; BEAM columns compare matched kernel times and total search wall separately.

| Signal | Geomean | Median [Q1, Q3] | % BEAM=4 | Wall s (% BEAM=4) | Escalated | Mean K | Inference s | Median heuristic ratio¹ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| JEPA | 3.5121× | 2.297 [1.332, 7.114] | 107.50% | 341.93 (17.46%) | 33/60 (55.0%) | 6.20 | 59.168 | 0.999985 |
| HeteroNLL | 3.1344× | 2.130 [1.201, 6.155] | 95.70% | 283.41 (14.47%) | 13/60 (21.7%) | 4.87 | 52.476 | 1.001532 |
| Mahalanobis | 3.1717× | 2.107 [1.304, 6.334] | 98.29% | 444.08 (22.68%) | 32/60 (53.3%) | 6.13 | 58.269 | 0.999572 |

¹ Median of the recorded `beam4_heuristic_us_ratio`. Gate-3 excludes numerical, compile and error failures; raw counts include all finite timings.

| Signal | Gate-3: slower than heuristic / num-ok | Raw: >1.05× heuristic time / timed |
|---|---:|---:|
| JEPA | 54/369 (14.63%) | 40/372 (10.75%) |
| HeteroNLL | 52/288 (18.06%) | 46/292 (15.75%) |
| Mahalanobis | 84/363 (23.14%) | 70/368 (19.02%) |

### Deep horizon (beam=16, H=8, n=60)

| Model | Mode | Geomean | Median [Q1, Q3] | % BEAM=4 | Wall % BEAM=4 | AST s (%) | Inference s | Compile + time s | Other s | Total s |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `v2b_ms_s42` | latent | 3.1257× | 2.074 [1.271, 5.210] | 101.62% | 14.20% | 141.098 (50.8%) | 5.427 | 128.813 | 2.651 | 277.989 |
| `v2b_ms_s42` | encoder | 3.0748× | 2.042 [1.232, 6.005] | 100.68% | 42.60% | 247.359 (29.7%) | 389.777 | 129.888 | 67.190 | 834.214 |
| `jepa_ab2` | latent | 2.9985× | 2.007 [1.183, 4.796] | 92.69% | 17.00% | 137.752 (41.4%) | 5.310 | 187.128 | 2.646 | 332.837 |
| `jepa_ab2` | encoder | 3.5289× | 2.282 [1.399, 6.663] | 108.41% | 43.17% | 252.446 (29.9%) | 401.595 | 123.202 | 68.132 | 845.375 |

Pilot membership refers to the original kernel hashes, not the original timings. Search cost ratios divide summed encoder time by summed latent time.

| Model | Cohort | n | Latent geomean | Encoder geomean | Neural speedup | Wall speedup |
|---|---|---:|---:|---:|---:|---:|
| `v2b_ms_s42` | full | 60 | 3.1257× | 3.0748× | 71.83× | 3.00× |
| `v2b_ms_s42` | pilot | 20 | 1.5856× | 1.5734× | 37.41× | 2.76× |
| `v2b_ms_s42` | non-pilot | 40 | 4.3886× | 4.2983× | 87.28× | 3.06× |
| `jepa_ab2` | full | 60 | 2.9985× | 3.5289× | 75.63× | 2.54× |
| `jepa_ab2` | pilot | 20 | 1.5384× | 1.5820× | 36.13× | 2.71× |
| `jepa_ab2` | non-pilot | 40 | 4.1861× | 5.2704× | 92.79× | 2.51× |

### Paired kernel outcomes

Ratios above one favour JEPA (live) or latent (deep): A/B for `speedup_vs_heuristic`, B/A for raw `method_best_us`. Intervals are paired percentile bootstrap CIs for geometric ratios (10,000 resamples, seed 42). Two-sided Wilcoxon p-values use paired differences on the stated scale and, separately, log ratios. These tests do not measure search cost.

| Contrast | Outcome | n | Ratio [95% CI] | p (difference) | p (log ratio) |
|---|---|---:|---:|---:|---:|
| JEPA vs HeteroNLL | `speedup_vs_heuristic` | 60 | 1.1205× [1.0257, 1.2267] | 0.0511 | 0.0238 |
| JEPA vs HeteroNLL | `method_best_us` | 60 | 1.1282× [1.0331, 1.2342] | 0.0151 | 0.0023 |
| JEPA vs Mahalanobis | `speedup_vs_heuristic` | 60 | 1.1073× [0.9931, 1.2500] | 0.0571 | 0.0898 |
| JEPA vs Mahalanobis | `method_best_us` | 60 | 1.1040× [0.9901, 1.2470] | 0.0842 | 0.1646 |
| `v2b_ms_s42` full | `speedup_vs_heuristic` | 60 | 1.0166× [0.9175, 1.1262] | 0.8145 | 0.9799 |
| `v2b_ms_s42` full | `method_best_us` | 60 | 1.0144× [0.9149, 1.1237] | 0.9599 | 0.8861 |
| `v2b_ms_s42` pilot | `speedup_vs_heuristic` | 20 | 1.0077× [0.9741, 1.0434] | 0.8983 | 0.9273 |
| `v2b_ms_s42` pilot | `method_best_us` | 20 | 1.0028× [0.9711, 1.0368] | 0.9679 | 0.9359 |
| `v2b_ms_s42` non-pilot | `speedup_vs_heuristic` | 40 | 1.0210× [0.8774, 1.1893] | 0.9478 | 0.9608 |
| `v2b_ms_s42` non-pilot | `method_best_us` | 40 | 1.0202× [0.8768, 1.1883] | 0.7429 | 0.8670 |
| `jepa_ab2` full | `speedup_vs_heuristic` | 60 | 0.8497× [0.7375, 0.9531] | 0.2256 | 0.1204 |
| `jepa_ab2` full | `method_best_us` | 60 | 0.8541× [0.7410, 0.9582] | 0.1129 | 0.1164 |
| `jepa_ab2` pilot | `speedup_vs_heuristic` | 20 | 0.9724× [0.9185, 1.0252] | 0.3884 | 0.3488 |
| `jepa_ab2` pilot | `method_best_us` | 20 | 0.9891× [0.9440, 1.0316] | 0.2626 | 0.3884 |
| `jepa_ab2` non-pilot | `speedup_vs_heuristic` | 40 | 0.7943× [0.6471, 0.9373] | 0.1868 | 0.1675 |
| `jepa_ab2` non-pilot | `method_best_us` | 40 | 0.7937× [0.6464, 0.9368] | 0.0940 | 0.1391 |

---

## 8. v3 Phase 1

### Stage 1 · Compile-free SSL corpus and leakage guard

| Rows | Kernels | Vocabulary | Held-out rejections | Val/test overlap | Excluded families |
|---|---|---|---|---|---|
| 746,718 | 2,372 | 207 | 1,079 | 0 | `llama`, `mamba_ssm`, `moe_synth`, `vit`, `whisper` |

### BEAM=16 higher-budget reference vs BEAM=4 · direct runtime ratios

| Valid / recorded | Timeouts | Paired | GM vs heuristic | GM vs BEAM=4 | Median (IQR) vs BEAM=4 | W / T / L | Wall (s) | Wall ratio |
|---|---|---|---|---|---|---|---|---|
| 56 / 60 | 4 | 55 | 3.522× | 1.153× | 1.060 (0.349) | 37 / 0 / 18 | 2931.75 | 2.620× |

### Stage 2 · AxisGraphJEPA SSL pretraining and multi-seed finetuning

| Split | Metric | SSL pretrain | n | Finetune ± population SD | Scratch s42 | Δ vs scratch |
|---|---|---|---|---|---|---|
| `ssl_val` | Policy AUROC | 0.9948 | 3 | 0.9948 ± 0.0001 | 0.5317 | +0.4631 |
| `ssl_val` | Recall@24 | 0.7674 | 3 | 0.7889 ± 0.0003 | 0.1552 | +0.6337 |
| `test_ood` | InvDyn op | — | 3 | 0.9996 ± 0.0001 | 0.9996 | +0.0000 |
| `test_ood` | InvDyn axis | — | 3 | 0.9486 ± 0.0045 | 0.9348 | +0.0138 |
| `test_ood` | Effective rank | — | 3 | 74.2870 ± 1.3050 | 71.9195 | +2.3675 |
| `test_ood` | Divergence AURC ↓ | — | 3 | 0.3788 ± 0.0096 | 0.4087 | -0.0300 |

### Open-loop regret ↓ · `test_ood`, H=1–4

| H | k | `latent_rollout` | Scratch latent | `encoder_score` | Scratch encoder |
|---|---|---|---|---|---|
| 1 | 1 | 0.02295 ± 0.00065 (n=3) | 0.02305 | 0.02587 ± 0.00286 (n=3) | 0.02118 |
| 1 | 3 | 0.00353 ± 0.00071 (n=3) | 0.00427 | 0.00263 ± 0.00106 (n=3) | 0.00334 |
| 1 | 5 | 0.00194 ± 0.00072 (n=3) | 0.00173 | 0.00051 ± 0.00031 (n=3) | 0.00027 |
| 2 | 1 | 0.07646 ± 0.00198 (n=3) | 0.06532 | 0.07893 ± 0.00519 (n=3) | 0.06120 |
| 2 | 3 | 0.01740 ± 0.00094 (n=3) | 0.01688 | 0.02085 ± 0.00134 (n=3) | 0.01659 |
| 2 | 5 | 0.00393 ± 0.00050 (n=3) | 0.00253 | 0.00773 ± 0.00204 (n=3) | 0.00510 |
| 3 | 1 | 0.11146 ± 0.00420 (n=3) | 0.10056 | 0.10602 ± 0.00380 (n=3) | 0.09141 |
| 3 | 3 | 0.03489 ± 0.00156 (n=3) | 0.02890 | 0.03204 ± 0.00216 (n=3) | 0.02774 |
| 3 | 5 | 0.01699 ± 0.00035 (n=3) | 0.01317 | 0.01383 ± 0.00046 (n=3) | 0.00965 |
| 4 | 1 | 0.13508 ± 0.00978 (n=3) | 0.13294 | 0.12506 ± 0.00502 (n=3) | 0.11512 |
| 4 | 3 | 0.05336 ± 0.00169 (n=3) | 0.04736 | 0.04438 ± 0.00310 (n=3) | 0.04368 |
| 4 | 5 | 0.02653 ± 0.00179 (n=3) | 0.01696 | 0.02139 ± 0.00075 (n=3) | 0.02064 |

### Stage 3 · RTX 5060 Ti asymptotic Pareto frontier

| Method | GM vs heuristic | % of BEAM=16 | % of BEAM=4 | wall_s | % of BEAM=4 wall | Wall speedup vs BEAM=4 | vs BEAM=16 | Replay legal | Mean GPU latent beam (ms) |
|---|---|---|---|---|---|---|---|---|---|
| `axis_pure_zero_ast_k2` ★ | 1.891× | 53.68% | 62.25% | 18.84 | 1.68% | 59.39× | 155.60× | 52.2% | 23.776 |
| `axis_zero_ast_k1` ★ | 2.676× | 75.98% | 88.10% | 30.10 | 2.69% | 37.17× | 97.40× | 94.3% | 22.770 |
| `axis_zero_ast_sel_k2_k6` ★ | 2.935× | 83.34% | 96.64% | 32.84 | 2.93% | 34.07× | 89.27× | 94.3% | 19.589 |
| `axis_zero_ast_k2` | 2.797× | 79.43% | 92.10% | 34.34 | 3.07% | 32.58× | 85.37× | 94.3% | 22.744 |
| `axis_zero_ast_k4_cal` ★ | 3.094× | 87.85% | 101.86% | 60.07 | 5.37% | 18.63× | 48.81× | 94.3% | 22.809 |
| `axis_zero_ast_k8_cal` ★ | 3.335× | 94.71% | 109.82% | 76.90 | 6.87% | 14.55× | 38.12× | 94.3% | 23.470 |
| `b2_hetero` | 2.977× | 84.54% | 98.03% | 203.49 | 18.19% | 5.50× | 14.41× | n/a | n/a |
| `v2b` | 3.189× | 90.56% | 105.01% | 226.99 | 20.28% | 4.93× | 12.92× | n/a | n/a |
| `v22_jepa` ★ | 3.413× | 96.92% | 112.38% | 252.58 | 22.57% | 4.43× | 11.61× | n/a | n/a |
| `b2_ens5` | 3.161× | 89.75% | 104.08% | 540.34 | 48.29% | 2.07× | 5.43× | n/a | n/a |
| `beam4` | 3.037× | 86.24% | 100.00% | 1118.99 | 100.00% | 1.00× | 2.62× | n/a | n/a |
| `beam16` ★ | 3.522× | 100.00% | 115.95% | 2931.75 | 262.00% | 0.38× | 1.00× | n/a | n/a |

★ Non-dominated on the common intersection (n=55). Quality compares geometric means of session-specific heuristic-normalized speedups, not the direct runtime ratios in Stage 1. Wall speedups compare total search times.

### Paired kernel comparisons · 10,000 bootstrap resamples

| Method | Reference | GM ratio | Bootstrap 95% CI | Paired Wilcoxon p |
|---|---|---|---|---|
| `axis_pure_zero_ast_k2` | `beam16` | 0.537× | [0.4094, 0.6835] | 1.05e-05 |
| `axis_pure_zero_ast_k2` | `beam4` | 0.622× | [0.4783, 0.7909] | 0.0030 |
| `axis_pure_zero_ast_k2` | `v22_jepa` | 0.554× | [0.4278, 0.6995] | 1.52e-05 |
| `axis_zero_ast_k1` | `beam16` | 0.760× | [0.6633, 0.8609] | 3.36e-04 |
| `axis_zero_ast_k1` | `beam4` | 0.881× | [0.7691, 0.9987] | 0.1617 |
| `axis_zero_ast_k1` | `v22_jepa` | 0.784× | [0.7016, 0.8703] | 1.34e-05 |
| `axis_zero_ast_sel_k2_k6` | `beam16` | 0.833× | [0.7438, 0.9261] | 0.0047 |
| `axis_zero_ast_sel_k2_k6` | `beam4` | 0.966× | [0.8484, 1.0924] | 0.8603 |
| `axis_zero_ast_sel_k2_k6` | `v22_jepa` | 0.860× | [0.7773, 0.9420] | 0.0105 |
| `axis_zero_ast_k2` | `beam16` | 0.794× | [0.6991, 0.8929] | 0.0016 |
| `axis_zero_ast_k2` | `beam4` | 0.921× | [0.8056, 1.0433] | 0.5134 |
| `axis_zero_ast_k2` | `v22_jepa` | 0.820× | [0.7385, 0.9022] | 8.04e-04 |
| `axis_zero_ast_k4_cal` | `beam16` | 0.878× | [0.7984, 0.9595] | 0.0025 |
| `axis_zero_ast_k4_cal` | `beam4` | 1.019× | [0.9054, 1.1386] | 0.4991 |
| `axis_zero_ast_k4_cal` | `v22_jepa` | 0.906× | [0.8339, 0.9780] | 0.0183 |
| `axis_zero_ast_k8_cal` | `beam16` | 0.947× | [0.8824, 1.0153] | 0.1403 |
| `axis_zero_ast_k8_cal` | `beam4` | 1.098× | [0.9975, 1.2093] | 0.1801 |
| `axis_zero_ast_k8_cal` | `v22_jepa` | 0.977× | [0.9230, 1.0356] | 0.9753 |

### Cross-GPU Zero-AST transfer · Colab

| GPU | Method | Valid n | BEAM=4 valid pairs | GM vs heuristic | Paired % of BEAM=4 | Wall (s) | % of BEAM=4 wall | Bad-cand rate | Replay legal | Mean GPU latent beam (ms) | Reported % of BEAM=4 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| L4 | `axis_pure_zero_ast_k2` | 46 | 46 | 1.379× | 69.1% | 35.71 | 2.9% | 13.1% | 58.9% | 38.236 | 69.1% |
| L4 | `axis_zero_ast_k2` | 47 | 47 | 1.931× | 97.0% | 44.94 | 3.4% | 11.1% | 96.0% | 37.307 | 97.0% |
| L4 | `axis_zero_ast_sel_k2_k6` | 46 | 46 | 2.036× | 102.6% | 44.77 | 3.6% | 14.0% | 96.0% | 35.442 | 102.6% |
| A100 | `axis_pure_zero_ast_k2` | 60 | 21 | 1.706× | 70.8% | 80.47 | 3.0% | 13.6% | 51.8% | 34.315 | 70.8% |
| A100 | `axis_zero_ast_k2` | 59 | 21 | 2.546× | 91.9% | 121.01 | 4.7% | 10.5% | 92.1% | 34.913 | 91.9% |
| A100 | `axis_zero_ast_sel_k2_k6` | 60 | 21 | 2.598× | 99.4% | 173.87 | 6.4% | 12.9% | 92.3% | 33.676 | 99.4% |

Paired % of BEAM=4 uses only kernels where both the method and the cached BEAM=4 reference are valid and drift-free (e.g. ≤21/60 on A100 due to 38 baseline clock-drift rejections and 1 numerical mismatch; ≤57/60 on L4 due to 2 clock-drift rejections and 1 numerical mismatch). Method `Valid n` < 60 reflects fail-closed top-level >3% clock-drift invalidations (13–14 heavy kernels on the 72 W fanless L4; 1 kernel on A100 `axis_zero_ast_k2`). Valid n, GM vs heuristic, Wall (s), and % of BEAM=4 wall cover the Valid n drift-free valid method kernels (the worker `transfer_summary.json` also records all-60 wall totals including any drift-invalidated kernels). Candidates with >3% clock drift are invalidated (`valid=False, reason=clock_drift`) and excluded from selection.

### Whole-model cold start and steady state · T(N) crossover

| Workload | dtype | v3 cold (s) | v3 step ms (IQR) | Baseline | Cold (s) | Step (ms) | N★ | Eventual winner |
|---|---|---|---|---|---|---|---|---|
| `llama_decode` | `bf16` | 66.24 | 0.566 (0.005) | `pytorch_compile_default` (v2.2) | 16.79 | 0.509 | — | baseline |
| `llama_decode` | `bf16` | 66.24 | 0.566 (0.005) | `pytorch_compile_max_autotune` (v2.2) | 31.52 | 0.306 | — | baseline |
| `llama_decode` | `bf16` | 66.24 | 0.566 (0.005) | `pytorch_eager` (v2.2) | 11.31 | 1.586 | 53,875 | v3 |
| `llama_decode` | `bf16` | 66.24 | 0.566 (0.005) | `tinygrad_beam0_patched` (v2.2) | 4.44 | 0.901 | 184,899 | v3 |
| `llama_decode` | `bf16` | 66.24 | 0.566 (0.005) | `tinygrad_beam0_stock` (v2.2) | 4.60 | 0.975 | 150,796 | v3 |
| `llama_decode` | `bf16` | 66.24 | 0.566 (0.005) | `tinygrad_beam4_stock` (v2.2) | 181.85 | 0.515 | 2,243,641 | baseline |
| `llama_decode` | `bf16` | 66.24 | 0.566 (0.005) | `tinygrad_jepa_beam` (v2.2) | 84.90 | 0.629 | — | v3 |
| `resnet18_train` | `fp32` | 294.23 | 16.673 (0.021) | `tinygrad_beam0_stock` (live) | 10.69 | 51.320 | 8,184 | v3 |

T(N) = cold + N × median step in consistent units. N★ is the rounded nonnegative intersection; — means no measured crossing.

### Stage 4 · PyTorch/Triton `max-autotune` pilot

| Kernel | dtype | `eager` | `compile_default` | `compile_max_autotune` | vs eager | vs default | Break-even steps |
|---|---|---|---|---|---|---|---|
| `depthwise_sep_conv_fused` | `bf16` | 5.76 / 1.4057 (0.0020) | 1.38 / 0.5850 (0.0047) | 9.83 / 0.7148 (0.0055) | 1.967× | 0.818× | — |
| `depthwise_sep_conv_fused` | `fp32` | 0.53 / 1.7892 (0.0064) | 1.14 / 1.5411 (0.0039) | 3.62 / 1.7310 (0.0031) | 1.034× | 0.890× | — |
| `fused_layernorm_residual_dropout` | `bf16` | 1.08 / 3.3777 (0.0050) | 0.98 / 1.2058 (0.0037) | 3.25 / 2.9799 (0.0081) | 1.134× | 0.405× | — |
| `fused_layernorm_residual_dropout` | `fp32` | 1.08 / 6.4218 (0.0109) | 1.15 / 2.2166 (0.0054) | 4.19 / 5.3942 (0.0180) | 1.190× | 0.411× | — |
| `fused_rmsnorm_silu` | `bf16` | 4.88 / 6.9109 (0.0071) | 1.08 / 0.7187 (0.0060) | 3.02 / 1.4286 (0.0047) | 4.838× | 0.503× | — |
| `fused_rmsnorm_silu` | `fp32` | 4.35 / 6.1980 (0.0164) | 1.07 / 1.4167 (0.0056) | 2.78 / 2.8043 (0.0083) | 2.210× | 0.505× | — |
| `fused_swiglu_mlp` | `bf16` | 6.02 / 6.8318 (0.0074) | 6.33 / 6.6541 (0.0045) | 6.68 / 7.1303 (0.0066) | 0.958× | 0.933× | — |
| `fused_swiglu_mlp` | `fp32` | 0.75 / 21.3948 (0.0032) | 1.11 / 20.9927 (0.0093) | 1.60 / 21.8897 (0.0126) | 0.977× | 0.959× | — |
| `gqa_causal_attn` | `bf16` | 0.14 / 1.0655 (0.0004) | 0.90 / 1.0827 (0.0044) | 0.90 / 1.3619 (0.0066) | 0.782× | 0.795× | — |
| `gqa_causal_attn` | `fp32` | 0.04 / 5.9981 (0.0094) | 0.80 / 6.0412 (0.0323) | 0.81 / 6.5544 (0.0058) | 0.915× | 0.922× | — |
| `int8_weight_only_dequant_gemv` | `bf16` | 6.81 / 0.4473 (0.0009) | 6.94 / 0.2226 (0.0045) | 1.98 / 0.1451 (0.0570) | 3.082× | 1.534× | 0 |
| `int8_weight_only_dequant_gemv` | `fp32` | 1.11 / 0.7193 (0.0024) | 1.19 / 0.3825 (0.0047) | 1.96 / 0.1739 (0.0052) | 4.136× | 2.199× | 3,690 |
| `irregular_strided_softmax` | `bf16` | 5.26 / 27.4956 (0.0178) | 2.75 / 8.5345 (0.0166) | 13.60 / 12.8388 (0.0648) | 2.142× | 0.665× | — |
| `irregular_strided_softmax` | `fp32` | 5.25 / 35.7193 (0.0149) | 2.92 / 13.5976 (0.0191) | 4.76 / 22.3904 (0.0287) | 1.595× | 0.607× | — |
| `moe_router_topk_gemm` | `bf16` | 10.79 / 1.7452 (0.0068) | 9.28 / 0.9728 (0.0086) | 14.85 / 1.0795 (0.0088) | 1.617× | 0.901× | — |
| `moe_router_topk_gemm` | `fp32` | 8.87 / 2.9676 (0.0272) | 4.01 / 2.0388 (0.0043) | 8.13 / 2.2552 (0.0041) | 1.316× | 0.904× | — |

Mode cells: cold seconds / median ms (IQR). Max-autotune vs default: 0.789× geometric mean steady speedup, +38.92 s extra paired cold cost. Break-even is the first step recovering that cost vs default; — indicates no steady saving or an incomplete pair.

### Direct Triton GEMM sweep · medians (IQR)

| dtype | Valid / configs | Compile (ms) | Execution (µs) | Best execution (µs) | Block M × N × K | Warps | Stages |
|---|---|---|---|---|---|---|---|
| `bf16` | 32 / 32 | 113.971 (38.581) | 126.608 (13.360) | 115.008 (1.632) | 64 × 64 × 32 | 4 | 3 |
| `fp32` | 32 / 32 | 146.351 (69.488) | 382.640 (64.072) | 330.816 (1.584) | 64 × 64 × 16 | 4 | 3 |

### v3 Phase 1 status and limitations

| Scope | Finding |
|---|---|
| Required artifacts | 0 missing |
| RTX 5060 Ti gate | ≥95% of BEAM=16 at ≤5% of BEAM=4 wall; both conditions must hold. |
| `axis_pure_zero_ast_k2` | Not met: 41.32 pp below quality target |
| `axis_zero_ast_k1` | Not met: 19.02 pp below quality target |
| `axis_zero_ast_k2` | Not met: 15.57 pp below quality target |
| `axis_zero_ast_k4_cal` | Not met: 7.15 pp below quality target; 0.37 pp over budget |
| `axis_zero_ast_k8_cal` | Not met: 0.29 pp below quality target; 1.87 pp over budget |
| `axis_zero_ast_sel_k2_k6` | Not met: 11.66 pp below quality target |
| Ablation | Seed dispersion is descriptive. Scratch is a single seed; observed-sibling proxies do not replace enumerated policy metrics. |
| Transfer | BEAM=4 comparisons do not establish a BEAM=16 gate on other GPUs. |
| Whole model | Cold start includes one-time PyTorch CUDA initialization and reference `load_s`, not just search. Live stock is not a historical JEPA comparison. |
| Triton | Pilot kernels and a direct GEMM sweep do not establish whole-model gains. |

---

## 9. v3 Phase 2

### Stage 2A-a · Whole-model cold-start collapse (RTX 5060 Ti)

| Workload | dtype | Regime | top-K | Cold (s) | E2E cold (s) | Steady ms (IQR) | vs live stock | vs v3-P1 cold | vs v2.2 JEPA cold | <25 s target |
|---|---|---|---|---|---|---|---|---|---|---|
| `llama_decode` | `bf16` | `cold_cpu_search` | 2 | 39.75 | 39.75 | 0.565 (0.007) | 1.736× | 1.67× | 2.14× | No |
| `resnet18_train` | `fp32` | `cold_cpu_search` | 2 | 239.41 | 239.41 | 16.678 (0.038) | 3.075× | 1.23× | n/a | No |
| `llama_decode` | `bf16` | `warm_daemon_cuda` | 2 | 30.43 | 32.57 | 0.567 (0.009) | 1.719× | 2.18× | 2.79× | No |
| `resnet18_train` | `fp32` | `warm_daemon_cuda` | 2 | 158.98 | 161.12 | 16.710 (0.048) | 3.070× | 1.85× | n/a | No |
| `llama_decode` | `bf16` | `warm_daemon_cuda` | 1 | 29.78 | 31.93 | 0.581 (0.006) | 1.677× | 2.22× | 2.85× | No |

### Whole-model T(N) break-even crossovers (Phase 2 vs baselines)

| Workload | dtype | Regime | top-K | Baseline | Baseline cold (s) | Baseline step (ms) | N★ | Eventual winner |
|---|---|---|---|---|---|---|---|---|
| `llama_decode` | `bf16` | `cold_cpu_search` | 2 | `axis_zero_ast_k2` | 66.24 | 0.566 | — | phase2 |
| `llama_decode` | `bf16` | `cold_cpu_search` | 2 | `pytorch_compile_default` | 16.79 | 0.509 | — | baseline |
| `llama_decode` | `bf16` | `cold_cpu_search` | 2 | `pytorch_compile_max_autotune` | 31.52 | 0.306 | — | baseline |
| `llama_decode` | `bf16` | `cold_cpu_search` | 2 | `tinygrad_beam0_patched` | 4.44 | 0.901 | 105,093 | phase2 |
| `llama_decode` | `bf16` | `cold_cpu_search` | 2 | `tinygrad_beam0_stock` | 4.60 | 0.975 | 85,623 | phase2 |
| `llama_decode` | `bf16` | `cold_cpu_search` | 2 | `tinygrad_beam4_stock` | 181.85 | 0.515 | 2,851,670 | baseline |
| `llama_decode` | `bf16` | `cold_cpu_search` | 2 | `tinygrad_jepa_beam` | 84.90 | 0.629 | — | phase2 |
| `resnet18_train` | `fp32` | `cold_cpu_search` | 2 | `axis_zero_ast_k2` | 294.23 | 16.673 | 10,629,864 | baseline |
| `resnet18_train` | `fp32` | `cold_cpu_search` | 2 | `tinygrad_beam0_stock` | 10.81 | 51.285 | 6,606 | phase2 |
| `llama_decode` | `bf16` | `warm_daemon_cuda` | 2 | `axis_zero_ast_k2` | 66.24 | 0.566 | 44,707,454 | baseline |
| `llama_decode` | `bf16` | `warm_daemon_cuda` | 2 | `pytorch_compile_default` | 16.79 | 0.509 | — | baseline |
| `llama_decode` | `bf16` | `warm_daemon_cuda` | 2 | `pytorch_compile_max_autotune` | 31.52 | 0.306 | 4,160 | baseline |
| `llama_decode` | `bf16` | `warm_daemon_cuda` | 2 | `tinygrad_beam0_patched` | 4.44 | 0.901 | 77,953 | phase2 |
| `llama_decode` | `bf16` | `warm_daemon_cuda` | 2 | `tinygrad_beam0_stock` | 4.60 | 0.975 | 63,323 | phase2 |
| `llama_decode` | `bf16` | `warm_daemon_cuda` | 2 | `tinygrad_beam4_stock` | 181.85 | 0.515 | 2,893,597 | baseline |
| `llama_decode` | `bf16` | `warm_daemon_cuda` | 2 | `tinygrad_jepa_beam` | 84.90 | 0.629 | — | phase2 |
| `resnet18_train` | `fp32` | `warm_daemon_cuda` | 2 | `axis_zero_ast_k2` | 294.23 | 16.673 | 3,685,030 | baseline |
| `resnet18_train` | `fp32` | `warm_daemon_cuda` | 2 | `tinygrad_beam0_stock` | 10.76 | 51.294 | 4,286 | phase2 |
| `llama_decode` | `bf16` | `warm_daemon_cuda` | 1 | `axis_zero_ast_k2` | 66.24 | 0.566 | 2,464,310 | baseline |
| `llama_decode` | `bf16` | `warm_daemon_cuda` | 1 | `pytorch_compile_default` | 16.79 | 0.509 | — | baseline |
| `llama_decode` | `bf16` | `warm_daemon_cuda` | 1 | `pytorch_compile_max_autotune` | 31.52 | 0.306 | 6,328 | baseline |
| `llama_decode` | `bf16` | `warm_daemon_cuda` | 1 | `tinygrad_beam0_patched` | 4.44 | 0.901 | 79,321 | phase2 |
| `llama_decode` | `bf16` | `warm_daemon_cuda` | 1 | `tinygrad_beam0_stock` | 4.60 | 0.975 | 63,912 | phase2 |
| `llama_decode` | `bf16` | `warm_daemon_cuda` | 1 | `tinygrad_beam4_stock` | 181.85 | 0.515 | 2,292,870 | baseline |
| `llama_decode` | `bf16` | `warm_daemon_cuda` | 1 | `tinygrad_jepa_beam` | 84.90 | 0.629 | — | phase2 |

### Stages 2B–2C · Cross-GPU AxisGraphJEPA Zero-AST transfer (cloud)

| GPU | Method | Valid / total | BEAM=4 pairs | GM vs heuristic | % of BEAM=4 | Wall (s) | % of BEAM=4 wall | Bad-cand rate | Replay legal | GPU latent (ms) | Drift-selected |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `h100` | `axis_pure_zero_ast_k2` | 60 / 60 | 58 | 1.747× | 55.89% | 58.94 | 4.49% | 19.8% | 51.2% | 24.928 | 0 |
| `h100` | `axis_zero_ast_k2` | 60 / 60 | 58 | 2.494× | 82.51% | 90.55 | 6.41% | 11.0% | 92.2% | 27.937 | 0 |
| `h100` | `axis_zero_ast_k4_cal` | 60 / 60 | 58 | 2.820× | 93.58% | 142.63 | 10.20% | 11.9% | 92.2% | 26.571 | 0 |
| `h100` | `axis_zero_ast_k8_cal` | 60 / 60 | 58 | 2.998× | 99.27% | 231.34 | 16.49% | 14.0% | 92.2% | 29.229 | 0 |
| `h100` | `axis_zero_ast_sel_k2_k6` | 60 / 60 | 58 | 2.572× | 85.22% | 101.34 | 6.61% | 10.6% | 92.2% | 27.684 | 0 |
| `nvidia_4090` | `axis_zero_ast_k2` | 60 / 60 | 55 | 2.560× | 93.81% | 113.53 | 7.12% | 14.4% | 92.2% | 36.508 | 0 |
| `nvidia_4090` | `axis_zero_ast_k4_cal` | 60 / 60 | 55 | 2.858× | 104.99% | 218.06 | 13.17% | 12.7% | 92.2% | 34.187 | 0 |
| `nvidia_4090` | `axis_zero_ast_sel_k2_k6` | 60 / 60 | 55 | 2.673× | 98.21% | 143.43 | 8.73% | 12.0% | 92.2% | 34.964 | 0 |

### Upstream tinygrad PR verification on cloud GPUs (stock-paired, zero-ML-deps)

| GPU | Patch | Paired n | GM vs stock | Median | Min | Max | Upstream smoke |
|---|---|---|---|---|---|---|---|
| `h100` | `pr1-coalesced-group-reduce` | 60 | 1.125× | 1.000× | 0.722× | 37.290× | PASS |
| `h100` | `v21-r3-cap-guarded` | 60 | 1.527× | 1.001× | 0.721× | 74.338× | PASS |
| `nvidia_4090` | `pr1-coalesced-group-reduce` | 60 | 1.127× | 1.000× | 0.611× | 9.881× | PASS |
| `nvidia_4090` | `v21-r3-cap-guarded` | 60 | 1.589× | 1.001× | 0.614× | 81.686× | PASS |

### Stage 2A-b / 2B / 2C · Isolated PyTorch / Triton-JEPA corpora

| GPU | Valid / total rows | Drift-rejected | Kernels | Median within-kernel spread | Splits SHA-256 |
|---|---|---|---|---|---|
| `amd_mi350x` | 3,007 / 3,456 | 206 | 96 | 1.14×–2.59× | `af29fe366d35` |
| `h100` | 3,512 / 3,528 | 0 | 96 | 2.54×–49.35× | `af29fe366d35` |
| `nvidia_4090` | 3,446 / 3,528 | 0 | 96 | 1.34×–28.24× | `af29fe366d35` |
| `rtx_5060ti` | 3,446 / 3,528 | 0 | 96 | 1.26×–43.25× | `af29fe366d35` |

Counts include 3,456 attempted Triton configs per GPU (13,195 valid Triton-only: 3,374 RTX 5060 Ti, 3,440 H100, 3,374 RTX 4090, 3,007 AMD MI350X) plus 72 valid OOD `torch.compile` (`default`/`max-autotune`) baseline rows per NVIDIA GPU (216 total; 13,411 combined valid rows).

### Isolated Triton-JEPA offline 3-seed evaluation (RTX 5060 Ti)

| Split | Model | Oracle@1 (%) | Oracle@2 (%) | Oracle@4 (%) | Oracle@8 (%) | MAE 0-shot | MAE 2-shot | AURC ↓ | InvDyn acc | Eff. rank |
|---|---|---|---|---|---|---|---|---|---|---|
| `val` | `TritonJEPA` | 88.12 ± 0.41 | 92.72 ± 1.65 | 95.68 ± 0.41 | 97.83 ± 0.69 | 0.1441 ± 0.0179 | 0.1244 ± 0.0030 | 0.0998 ± 0.0155 | 0.776 ± 0.045 | 13.66 ± 0.28 |
| `val` | `TritonSupervisedMLP` | 89.33 ± 1.47 | 93.72 ± 0.89 | 95.99 ± 1.36 | 97.49 ± 0.59 | 0.1156 ± 0.0107 | 0.1309 ± 0.0081 | 0.0922 ± 0.0033 | — | 22.15 ± 0.89 |
| `val` | `TritonHeteroNLL` | 87.37 ± 3.23 | 93.30 ± 1.40 | 95.39 ± 1.30 | 97.58 ± 0.22 | 0.1198 ± 0.0057 | 0.1305 ± 0.0070 | 0.0694 ± 0.0045 | — | 23.09 ± 0.18 |
| `val` | `TritonLGBM` | 85.90 ± 0.00 | 92.76 ± 0.00 | 96.51 ± 0.00 | 98.43 ± 0.00 | 0.1044 ± 0.0000 | 0.1003 ± 0.0000 | 0.0769 ± 0.0000 | — | — |
| `test_ood` | `TritonJEPA` | 82.41 ± 3.75 | 91.01 ± 5.39 | 94.50 ± 2.89 | 97.51 ± 1.43 | 0.3063 ± 0.0027 | 0.2968 ± 0.0173 | 0.1799 ± 0.0159 | 0.631 ± 0.019 | 15.02 ± 0.13 |
| `test_ood` | `TritonSupervisedMLP` | 89.18 ± 0.64 | 93.97 ± 1.86 | 96.20 ± 1.32 | 98.54 ± 0.29 | 0.3964 ± 0.0424 | 0.3340 ± 0.0428 | 0.2185 ± 0.0594 | — | 23.28 ± 0.99 |
| `test_ood` | `TritonHeteroNLL` | 88.98 ± 0.17 | 92.56 ± 1.69 | 96.24 ± 0.63 | 98.25 ± 0.63 | 0.3251 ± 0.0283 | 0.2893 ± 0.0312 | 0.1452 ± 0.0107 | — | 22.40 ± 0.59 |
| `test_ood` | `TritonLGBM` | 83.42 ± 0.00 | 85.72 ± 0.00 | 91.49 ± 0.00 | 96.05 ± 0.00 | 0.2288 ± 0.0000 | 0.2013 ± 0.0000 | 0.1683 ± 0.0000 | — | — |

### Live 36-OOD Triton autotuner across architectures

| GPU | Policy | Valid / total | Mean % oracle | Median (IQR) % | Total wall (s) | Wall speedup vs exhaustive | Median kernel wall speedup |
|---|---|---|---|---|---|---|---|
| `h100` | `TritonSupervisedMLP.k4` | 36 / 36 | 76.83% | 80.18 (34.43) | 53.03 | 11.44× | 9.71× |
| `h100` | `TritonLGBM.k4` | 36 / 36 | 72.60% | 76.98 (42.33) | 53.64 | 11.31× | 10.14× |
| `h100` | `TritonHeteroNLL.k4` | 36 / 36 | 71.88% | 66.75 (40.43) | 60.01 | 10.11× | 9.17× |
| `h100` | `TritonHeteroNLL.selective` | 36 / 36 | 84.11% | 89.95 (22.23) | 144.84 | 4.19× | 4.22× |
| `h100` | `exhaustive` | 36 / 36 | 100.00% | 100.00 (0.00) | 606.52 | 1.00× | 1.00× |
| `h100` | `torch.default` | 36 / 36 | 31.04% | 23.71 (20.20) | 18.62 | 32.57× | 18.79× |
| `h100` | `torch.max-autotune` | 36 / 36 | 26.48% | 25.18 (13.94) | 59.67 | 10.17× | 7.93× |
| `h100` | `JEPA.k2.0shot` | 36 / 36 | 61.74% | 55.47 (37.95) | 26.91 | 22.54× | 19.17× |
| `h100` | `JEPA.k2.2shot` | 36 / 36 | 60.16% | 55.42 (32.36) | 25.47 | 23.82× | 22.52× |
| `h100` | `JEPA.k4.0shot` | 36 / 36 | 80.37% | 79.18 (33.48) | 61.86 | 9.80× | 8.98× |
| `h100` | `JEPA.k4.2shot` | 36 / 36 | 70.28% | 71.45 (45.81) | 56.68 | 10.70× | 9.15× |
| `h100` | `JEPA.selective.0shot` | 36 / 36 | 81.24% | 83.74 (27.92) | 118.80 | 5.11× | 4.53× |
| `h100` | `JEPA.selective.2shot` | 36 / 36 | 86.61% | 88.87 (21.79) | 117.37 | 5.17× | 4.53× |
| `nvidia_4090` | `TritonSupervisedMLP.k4` | 36 / 36 | 96.77% | 97.52 (5.65) | 47.64 | 12.17× | 10.05× |
| `nvidia_4090` | `TritonLGBM.k4` | 36 / 36 | 88.99% | 93.34 (12.63) | 52.86 | 10.97× | 9.89× |
| `nvidia_4090` | `TritonHeteroNLL.k4` | 36 / 36 | 93.40% | 95.28 (9.05) | 68.48 | 8.47× | 8.38× |
| `nvidia_4090` | `TritonHeteroNLL.selective` | 36 / 36 | 97.14% | 98.11 (4.88) | 139.17 | 4.17× | 4.28× |
| `nvidia_4090` | `exhaustive` | 36 / 36 | 100.00% | 100.00 (0.00) | 579.92 | 1.00× | 1.00× |
| `nvidia_4090` | `torch.default` | 36 / 36 | 34.79% | 31.59 (13.10) | 21.14 | 27.43× | 17.43× |
| `nvidia_4090` | `torch.max-autotune` | 36 / 36 | 28.14% | 26.23 (8.17) | 83.44 | 6.95× | 11.24× |
| `nvidia_4090` | `JEPA.k2.0shot` | 36 / 36 | 81.87% | 85.14 (16.35) | 25.75 | 22.52× | 19.37× |
| `nvidia_4090` | `JEPA.k2.2shot` | 36 / 36 | 88.20% | 88.78 (8.42) | 23.49 | 24.68× | 21.69× |
| `nvidia_4090` | `JEPA.k4.0shot` | 36 / 36 | 91.27% | 93.50 (7.71) | 61.03 | 9.50× | 9.24× |
| `nvidia_4090` | `JEPA.k4.2shot` | 36 / 36 | 90.69% | 91.94 (9.22) | 60.46 | 9.59× | 9.27× |
| `nvidia_4090` | `JEPA.selective.0shot` | 36 / 36 | 95.86% | 97.90 (5.99) | 113.44 | 5.11× | 4.63× |
| `nvidia_4090` | `JEPA.selective.2shot` | 36 / 36 | 95.54% | 96.77 (5.69) | 111.82 | 5.19× | 4.67× |
| `rtx_5060ti` | `TritonSupervisedMLP.k4` | 36 / 36 | 95.04% | 98.49 (6.67) | 32.27 | 10.24× | 9.27× |
| `rtx_5060ti` | `TritonLGBM.k4` | 36 / 36 | 90.90% | 97.15 (11.48) | 31.82 | 10.38× | 9.83× |
| `rtx_5060ti` | `TritonHeteroNLL.k4` | 36 / 36 | 96.49% | 98.96 (4.31) | 33.13 | 9.97× | 9.32× |
| `rtx_5060ti` | `TritonHeteroNLL.selective` | 36 / 36 | 96.96% | 99.20 (3.79) | 25.85 | 12.78× | 11.95× |
| `rtx_5060ti` | `exhaustive` | 36 / 36 | 100.00% | 100.00 (0.00) | 330.45 | 1.00× | 1.00× |
| `rtx_5060ti` | `torch.default` | 36 / 36 | 53.88% | 55.81 (39.64) | 11.06 | 29.89× | 19.18× |
| `rtx_5060ti` | `torch.max-autotune` | 36 / 36 | 39.47% | 37.03 (18.98) | 24.81 | 13.32× | 9.17× |
| `rtx_5060ti` | `JEPA.k2.0shot` | 36 / 36 | 93.19% | 96.00 (9.72) | 15.93 | 20.74× | 18.98× |
| `rtx_5060ti` | `JEPA.k2.2shot` | 36 / 36 | 93.88% | 95.37 (8.73) | 14.77 | 22.37× | 21.56× |
| `rtx_5060ti` | `JEPA.k4.0shot` | 36 / 36 | 96.27% | 98.31 (3.61) | 31.35 | 10.54× | 9.48× |
| `rtx_5060ti` | `JEPA.k4.2shot` | 36 / 36 | 96.84% | 98.73 (3.33) | 30.44 | 10.86× | 10.08× |
| `rtx_5060ti` | `JEPA.selective.0shot` | 36 / 36 | 96.58% | 98.65 (4.51) | 46.39 | 7.12× | 5.81× |
| `rtx_5060ti` | `JEPA.selective.2shot` | 36 / 36 | 96.69% | 98.88 (4.41) | 46.15 | 7.16× | 5.78× |

### Paired live Triton-JEPA vs supervised baselines (10,000 bootstrap resamples)

| GPU | JEPA policy | Baseline | Paired n | Mean Δ (pp) | Bootstrap 95% CI (pp) | Paired Wilcoxon p |
|---|---|---|---|---|---|---|
| `h100` | `JEPA.k4.0shot` | `TritonHeteroNLL.k4` | 36 | +8.49 pp | [-0.84, 18.13] | 0.0978 |
| `h100` | `JEPA.k4.0shot` | `TritonHeteroNLL.selective` | 36 | -3.74 pp | [-12.23, 5.25] | 0.3149 |
| `h100` | `JEPA.k4.0shot` | `TritonLGBM.k4` | 36 | +7.77 pp | [-1.12, 17.22] | 0.1522 |
| `h100` | `JEPA.k4.0shot` | `TritonSupervisedMLP.k4` | 36 | +3.54 pp | [-7.05, 14.28] | 0.2856 |
| `h100` | `JEPA.selective.2shot` | `TritonHeteroNLL.k4` | 36 | +14.73 pp | [4.98, 23.94] | 0.0013 |
| `h100` | `JEPA.selective.2shot` | `TritonHeteroNLL.selective` | 36 | +2.50 pp | [-4.51, 9.71] | 0.4697 |
| `h100` | `JEPA.selective.2shot` | `TritonLGBM.k4` | 36 | +14.01 pp | [6.04, 21.45] | 0.0011 |
| `h100` | `JEPA.selective.2shot` | `TritonSupervisedMLP.k4` | 36 | +9.78 pp | [1.82, 17.39] | 0.0168 |
| `nvidia_4090` | `JEPA.k4.0shot` | `TritonHeteroNLL.k4` | 36 | -2.13 pp | [-4.68, 0.32] | 0.1014 |
| `nvidia_4090` | `JEPA.k4.0shot` | `TritonHeteroNLL.selective` | 36 | -5.87 pp | [-7.96, -3.87] | 1.25e-07 |
| `nvidia_4090` | `JEPA.k4.0shot` | `TritonLGBM.k4` | 36 | +2.27 pp | [-1.72, 6.89] | 0.2014 |
| `nvidia_4090` | `JEPA.k4.0shot` | `TritonSupervisedMLP.k4` | 36 | -5.51 pp | [-7.62, -3.45] | 1.65e-05 |
| `nvidia_4090` | `JEPA.selective.2shot` | `TritonHeteroNLL.k4` | 36 | +2.14 pp | [-1.08, 5.26] | 0.2087 |
| `nvidia_4090` | `JEPA.selective.2shot` | `TritonHeteroNLL.selective` | 36 | -1.60 pp | [-3.93, 0.52] | 0.2255 |
| `nvidia_4090` | `JEPA.selective.2shot` | `TritonLGBM.k4` | 36 | +6.55 pp | [2.67, 10.77] | 0.0127 |
| `nvidia_4090` | `JEPA.selective.2shot` | `TritonSupervisedMLP.k4` | 36 | -1.24 pp | [-3.42, 0.73] | 0.6021 |
| `rtx_5060ti` | `JEPA.k4.0shot` | `TritonHeteroNLL.k4` | 36 | -0.23 pp | [-2.63, 2.57] | 0.1277 |
| `rtx_5060ti` | `JEPA.k4.0shot` | `TritonHeteroNLL.selective` | 36 | -0.69 pp | [-3.52, 2.43] | 0.1522 |
| `rtx_5060ti` | `JEPA.k4.0shot` | `TritonLGBM.k4` | 36 | +5.36 pp | [1.10, 10.31] | 0.9359 |
| `rtx_5060ti` | `JEPA.k4.0shot` | `TritonSupervisedMLP.k4` | 36 | +1.23 pp | [-0.75, 3.79] | 0.1763 |
| `rtx_5060ti` | `JEPA.selective.2shot` | `TritonHeteroNLL.k4` | 36 | +0.20 pp | [-1.99, 2.87] | 0.2318 |
| `rtx_5060ti` | `JEPA.selective.2shot` | `TritonHeteroNLL.selective` | 36 | -0.26 pp | [-2.93, 2.71] | 0.4035 |
| `rtx_5060ti` | `JEPA.selective.2shot` | `TritonLGBM.k4` | 36 | +5.79 pp | [1.60, 10.68] | 0.2325 |
| `rtx_5060ti` | `JEPA.selective.2shot` | `TritonSupervisedMLP.k4` | 36 | +1.65 pp | [-0.18, 4.07] | 0.4230 |

### Stage 2D · Multi-architecture Leave-One-GPU-Out (LOGO) Triton-JEPA (`test_ood`)

| Held-out GPU | Model | Oracle@1 (%) | Oracle@2 (%) | Oracle@4 (%) | Oracle@8 (%) | MAE 0-shot | MAE 2-shot | AURC ↓ | InvDyn acc |
|---|---|---|---|---|---|---|---|---|---|
| `amd_mi350x` | `TritonJEPA` | 78.26 ± 4.31 | 83.15 ± 1.62 | 87.71 ± 0.94 | 92.41 ± 0.32 | 0.2591 ± 0.0320 | 0.2739 ± 0.0328 | 0.2310 ± 0.0436 | 0.542 ± 0.063 |
| `amd_mi350x` | `TritonSupervisedMLP` | 73.38 ± 12.95 | 85.89 ± 1.84 | 89.17 ± 1.30 | 91.58 ± 1.09 | 0.2796 ± 0.0509 | 0.1629 ± 0.0212 | 0.2800 ± 0.0052 | — |
| `amd_mi350x` | `TritonHeteroNLL` | 82.26 ± 2.63 | 85.92 ± 1.31 | 90.23 ± 1.37 | 92.83 ± 0.94 | 0.1824 ± 0.0499 | 0.1417 ± 0.0022 | 0.1905 ± 0.0322 | — |
| `amd_mi350x` | `TritonLGBM` | 78.40 ± 0.00 | 83.96 ± 0.00 | 86.47 ± 0.00 | 90.91 ± 0.00 | 0.2486 ± 0.0000 | 0.2145 ± 0.0000 | 0.2040 ± 0.0000 | — |
| `h100` | `TritonJEPA` | 55.70 ± 3.05 | 66.71 ± 3.90 | 80.75 ± 3.49 | 88.84 ± 2.69 | 0.3487 ± 0.0626 | 0.2749 ± 0.0054 | 0.3666 ± 0.0830 | 0.647 ± 0.041 |
| `h100` | `TritonSupervisedMLP` | 62.69 ± 1.40 | 69.23 ± 2.76 | 78.00 ± 1.87 | 89.33 ± 2.04 | 0.4636 ± 0.0807 | 0.2738 ± 0.0097 | 0.4166 ± 0.0722 | — |
| `h100` | `TritonHeteroNLL` | 60.93 ± 3.08 | 68.21 ± 0.83 | 79.02 ± 3.55 | 88.16 ± 3.36 | 0.3431 ± 0.0560 | 0.2503 ± 0.0167 | 0.2786 ± 0.0245 | — |
| `h100` | `TritonLGBM` | 57.86 ± 0.00 | 64.96 ± 0.00 | 74.95 ± 0.00 | 83.48 ± 0.00 | 0.2712 ± 0.0000 | 0.2491 ± 0.0000 | 0.2591 ± 0.0000 | — |
| `nvidia_4090` | `TritonJEPA` | 87.21 ± 3.36 | 93.23 ± 1.88 | 96.68 ± 0.89 | 98.63 ± 0.29 | 0.4398 ± 0.0142 | 0.3697 ± 0.0358 | 0.3332 ± 0.0061 | 0.670 ± 0.025 |
| `nvidia_4090` | `TritonSupervisedMLP` | 85.83 ± 6.20 | 91.09 ± 4.56 | 97.55 ± 0.32 | 98.94 ± 0.16 | 0.4217 ± 0.0459 | 0.3543 ± 0.0573 | 0.3423 ± 0.0285 | — |
| `nvidia_4090` | `TritonHeteroNLL` | 90.83 ± 0.43 | 94.71 ± 0.14 | 97.43 ± 0.19 | 98.68 ± 0.41 | 0.4471 ± 0.0187 | 0.3436 ± 0.0333 | 0.1986 ± 0.0165 | — |
| `nvidia_4090` | `TritonLGBM` | 87.22 ± 0.00 | 92.80 ± 0.00 | 96.16 ± 0.00 | 98.38 ± 0.00 | 0.2387 ± 0.0000 | 0.2098 ± 0.0000 | 0.2283 ± 0.0000 | — |
| `rtx_5060ti` | `TritonJEPA` | 74.12 ± 9.31 | 80.05 ± 10.21 | 92.97 ± 1.67 | 97.10 ± 0.31 | 0.2428 ± 0.0550 | 0.2465 ± 0.0502 | 0.2169 ± 0.0192 | 0.668 ± 0.023 |
| `rtx_5060ti` | `TritonSupervisedMLP` | 65.41 ± 6.93 | 73.98 ± 7.62 | 88.69 ± 2.65 | 94.81 ± 1.27 | 0.1724 ± 0.0030 | 0.1586 ± 0.0052 | 0.2077 ± 0.0106 | — |
| `rtx_5060ti` | `TritonHeteroNLL` | 82.35 ± 3.54 | 87.77 ± 3.66 | 91.81 ± 2.90 | 96.10 ± 0.52 | 0.1810 ± 0.0047 | 0.1777 ± 0.0023 | 0.1663 ± 0.0283 | — |
| `rtx_5060ti` | `TritonLGBM` | 81.71 ± 0.00 | 89.11 ± 0.00 | 92.86 ± 0.00 | 94.78 ± 0.00 | 0.2282 ± 0.0000 | 0.2312 ± 0.0000 | 0.2117 ± 0.0000 | — |
| `macro` | `TritonJEPA` | 73.82 ± 1.95 | 80.78 ± 3.44 | 89.53 ± 0.92 | 94.24 ± 0.48 | 0.3226 ± 0.0322 | 0.2912 ± 0.0258 | 0.2869 ± 0.0355 | 0.632 ± 0.025 |
| `macro` | `TritonSupervisedMLP` | 71.83 ± 3.24 | 80.05 ± 1.01 | 88.36 ± 0.27 | 93.67 ± 0.58 | 0.3343 ± 0.0258 | 0.2374 ± 0.0126 | 0.3117 ± 0.0146 | — |
| `macro` | `TritonHeteroNLL` | 79.09 ± 1.97 | 84.15 ± 1.43 | 89.62 ± 1.43 | 93.94 ± 0.61 | 0.2884 ± 0.0234 | 0.2283 ± 0.0105 | 0.2085 ± 0.0145 | — |
| `macro` | `TritonLGBM` | 76.30 ± 0.00 | 82.71 ± 0.00 | 87.61 ± 0.00 | 91.89 ± 0.00 | 0.2467 ± 0.0000 | 0.2261 ± 0.0000 | 0.2258 ± 0.0000 | — |

Coverage note: the three NVIDIA folds retain 36/36 complete OOD sweeps (1,296/1,296 candidates each), whereas `amd_mi350x` retains 31/36 OOD shapes after excluding clock-drift and missing-default rows (`1,057/1,296` retained rankable candidates = `1,017` valid timings + `40` invalid shared-memory OOM candidates; `13/36` complete 36-candidate sweeps, `11/36` with all 36 timings valid). Models rank all retained candidates (including invalid OOM configs), while oracle ratios are computed over valid timings; `macro` averages unequal fold coverage (36 / 36 / 36 / 31 shapes).

### Cloud budget governance & teardown audit (Phase 2)

| Provider | Attempts | Est. spend (USD) | All destroyed verified | Fail-fast smoke triggered | Out-of-stock observed |
|---|---|---|---|---|---|
| `runpod` | 8 | $12.98 | Yes | Yes | Yes |
| `vast` | 1 | $7.26 | Yes | No | No |

### v3 Phase 2 status and limitations

| Scope | Finding |
|---|---|
| Required artifacts | 0 missing; splits SHA-256 consistent=True |
| Cold-start stretch target | Warm daemon cut `llama_decode` cold compile to 30.43 s (faster than `torch.compile(max-autotune)` 31.52 s) and `resnet18_train` by 1.85× to 158.98 s, but neither met the <20–25 s stretch target. Within warm cold time, `t_jepa_search_s` (`21.68 s` / `110.84 s`) includes candidate compilation and GPU verification timing (neural encode/search itself is milliseconds/kernel); the recorded breakdown does not isolate NVRTC compilation alone. |
| In-domain vs cross-GPU Triton | On single-source `RTX 5060 Ti → H100 SXM5` live transfer, `TritonJEPA` achieves higher observed means at matched budgets (`80.37%` K=4 0-shot vs `76.83%` MLP `p=0.2856` / `72.60%` LGBM `p=0.1522` / `71.88%` HeteroNLL `p=0.0978`; `86.61%` selective 2-shot vs `84.11%` HeteroNLL selective `p=0.4697`, 95% CI `[-4.51, 9.71]`; significant gains `p <= 0.0168` compare selective vs fixed `K=4` budgets). Live `2-shot` includes the default anchor and logs calibration residuals on the fixed pre-ranked candidate set without adaptive mid-sweep reranking. On 4-GPU / 2-vendor LOGO, `TritonJEPA` ranks `#1` on held-out `H100` (`80.75%`), `RTX 5060 Ti` (`92.97%`), and macro `@8` (`94.24%`), near-ties `TritonHeteroNLL` on macro `@4` (`89.53%` vs `89.62%`), while `TritonHeteroNLL` leads `amd_mi350x` retained-candidate `@4` (`90.23%` vs `87.71%`) and macro `AURC` (`0.2085` vs `0.2869`). |
| AMD MI350X (`gfx950`) & cloud hygiene | MI350X verified ROCm 7.2 (`torch 2.14.1+rocm7.2`, `triton 3.8.0`) + zero-ML-deps `tinygrad DEV=AMD` smoke and completed 3,456 attempted ROCm Triton configs (`3,007` valid; `31/36` OOD shapes and `1,057/1,296` rankable candidates = `1,017` valid timings + `40` invalid LDS OOM candidates retained for LOGO; `13/36` complete 36-candidate sweeps, `11/36` all-valid); `MI350X` live autotuner and `DEV=AMD` Zero-AST did not finish before the Runpod budget ceiling. Cloud NVIDIA workers (`h100`, `nvidia_4090`) ran with `allow_no_persist=True` (relaxed container persistence enforcement despite `Enabled` samples) while enforcing strict `>3%` clock-drift rejection (`0` drift-selected timings across all 8 cloud Zero-AST runs). Receipt-estimated cloud spend: Vast.ai `$7.26` (`1` receipt; initial lease exited non-zero after `beam4` before resumed completion wrote `complete=true`), Runpod `$12.98` (`8` receipts), all `9/9` receipts verified destroyed. |

---

## 10. v3.1 — Phase A Equal-Budget Baselines, 3-Seed Live SSL vs Scratch & Adaptive 2-Shot Triton

### 10.1 Tinygrad equal-budget search

| Method | Valid n | GM vs heuristic | % of BEAM=4 | % of BEAM=16 | Wall s | % of BEAM=4 wall | Bad-cand rate | Drift-selected |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| AxisGraphJEPA K=2 | 60 | 2.7221× | 87.9% | 78.6% | 49.07 | 2.6% | 13.6% | 0 |
| `random_k2` | 60 | 1.2496× | 39.7% | 33.1% | 84.31 | 3.5% | 75.6% | 0 |
| AxisGraphJEPA K=4 | 60 | 3.0267× | 98.2% | 87.2% | 87.12 | 4.7% | 12.7% | 0 |
| `random_k4` | 60 | 1.6640× | 53.4% | 44.9% | 210.33 | 9.2% | 74.8% | 0 |
| `bo_k4` | 60 | 1.7400× | 57.4% | 49.3% | 279.54 | 11.9% | 66.9% | 0 |
| AxisGraphJEPA K=8 | 60 | 3.2415× | 105.4% | 93.8% | 127.64 | 6.7% | 13.0% | 0 |
| `random_k8` | 60 | 2.0033× | 61.9% | 54.7% | 390.68 | 16.3% | 73.1% | 0 |
| `bo_k8` | 60 | 2.1271× | 68.4% | 58.3% | 473.24 | 20.5% | 65.9% | 0 |

| Comparison | Pairs | GM speedup ratio | Paired bootstrap 95% CI | Wilcoxon p |
|---|---:|---:|---:|---:|
| AxisGraphJEPA K=2 vs `random_k2` | 60 | 2.1784 | [1.6651, 2.9164] | 6.8e-08 |
| AxisGraphJEPA K=4 vs `random_k4` | 60 | 1.8189 | [1.4692, 2.2904] | 1.9e-07 |
| AxisGraphJEPA K=4 vs `bo_k4` | 60 | 1.7394 | [1.4758, 2.0779] | 8.6e-09 |
| AxisGraphJEPA K=8 vs `random_k8` | 60 | 1.6180 | [1.3405, 1.9680] | 2.2e-07 |
| AxisGraphJEPA K=8 vs `bo_k8` | 60 | 1.5239 | [1.2829, 1.8234] | 2.7e-07 |

### 10.2 Matched live SSL vs Scratch · OOD (n=60 per seed) · K=4 cal

Per-seed results and mean ± SD across seeds.

| Method | Valid n | GM vs heuristic | % of BEAM=4 | % of BEAM=16 | Wall s | % of BEAM=4 wall | Bad-cand rate | Drift-selected |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| SSL s42 | 60 | 3.0351× | 98.4% | 87.4% | 84.19 | 4.5% | 10.2% | 0 |
| SSL s43 | 60 | 2.9685× | 96.9% | 86.6% | 90.97 | 4.9% | 17.8% | 0 |
| SSL s44 | 60 | 2.9872× | 97.4% | 86.7% | 88.50 | 4.8% | 19.5% | 0 |
| SSL (3-seed mean ± SD) | 180 total | 2.9969× ± 0.0280× | 97.6% ± 0.6% | 86.9% ± 0.4% | 87.89 ± 2.80 | 4.7% ± 0.2% | 15.8% ± 4.1% | 0.0 ± 0.0 |
| Scratch s42 | 60 | 2.8040× | 92.7% | 80.7% | 86.25 | 4.6% | 20.5% | 0 |
| Scratch s43 | 60 | 2.9009× | 93.9% | 83.4% | 81.77 | 4.5% | 16.1% | 0 |
| Scratch s44 | 60 | 2.8633× | 92.6% | 82.3% | 81.18 | 4.4% | 15.9% | 0 |
| Scratch (3-seed mean ± SD) | 180 total | 2.8561× ± 0.0399× | 93.0% ± 0.6% | 82.1% ± 1.1% | 83.07 ± 2.26 | 4.5% ± 0.1% | 17.5% ± 2.1% | 0.0 ± 0.0 |

Pooled seed–kernel pairs. Ratios divide SSL by Scratch; bad-rate differences subtract Scratch from SSL.

| Comparison | Pairs | GM speedup ratio | Paired bootstrap 95% CI | Wilcoxon p |
|---|---:|---:|---:|---:|
| SSL vs Scratch | 180 | 1.0494 | [0.9979, 1.1054] | 0.245 |

| Comparison | Pairs | Bad-candidate Δ (fraction) | Paired bootstrap 95% CI | Wilcoxon p |
|---|---:|---:|---:|---:|
| SSL vs Scratch | 180 | -0.0172 | [-0.0603, 0.0254] | 0.147 |

Bad-rate signed ranks use 177 pairs with both rates defined.

**Offline ablation (mean ± SD)**

| Arm | Seeds | ssl_val policy_auroc | H=8 token MSE | test_ood AURC | test_ood InvDyn op | test_ood InvDyn axis |
|---|---:|---:|---:|---:|---:|---:|
| SSL | 3 | 0.9948 ± 0.0001 | 0.0649 ± 0.0001 | 0.3788 ± 0.0096 | 0.9996 ± 0.0001 | 0.9486 ± 0.0045 |
| Scratch | 3 | 0.4995 ± 0.0228 | 0.2770 ± 0.0136 | 0.4048 ± 0.0067 | 0.9996 ± 0.0003 | 0.9266 ± 0.0059 |

### 10.3 Triton OOD (n=36, 11 policies) · Random-K, BO and closed-loop adaptive 2-shot

Adaptive policies time two anchors, then re-rank the remaining candidates. `order_changed` compares the new order with the prior. `JEPA.k4.2shot` is the legacy comparator.

| Policy | Valid n | Mean % oracle | Median % oracle | IQR (pp) | Wall s | Wall speedup vs exhaustive | order_changed |
|---|---:|---:|---:|---:|---:|---:|---:|
| `exhaustive` | 36 | 100.0% | 100.0% | 0.00 | 332.680 | 1.00× | — |
| `JEPA.k4.0shot` | 36 | 96.7% | 98.4% | 4.72 | 31.666 | 10.51× | — |
| `JEPA.k4.2shot` | 36 | 96.6% | 98.3% | 2.65 | 30.855 | 10.78× | — |
| `random.k2` | 35 | 90.7% | 96.4% | 10.99 | 16.587 | 19.07× | — |
| `random.k4` | 36 | 92.1% | 97.0% | 9.61 | 34.555 | 9.63× | — |
| `random.k8` | 36 | 95.4% | 99.1% | 4.05 | 70.375 | 4.73× | — |
| `bo.k4` | 36 | 93.0% | 96.2% | 11.26 | 54.081 | 6.15× | — |
| `bo.k8` | 36 | 95.2% | 98.7% | 7.88 | 92.938 | 3.58× | — |
| `JEPA.k4.adaptive2shot` | 36 | 97.2% | 98.7% | 4.17 | 30.771 | 10.81× | 33 (91.7%) |
| `JEPA.k8.adaptive2shot` | 36 | 98.9% | 99.7% | 1.80 | 61.746 | 5.39× | 36 (100.0%) |
| `JEPA.selective.adaptive2shot` | 36 | 97.1% | 98.8% | 3.87 | 30.942 | 10.75× | 30 (83.3%) |

| Comparison | Pairs | Mean oracle Δ (pp) | Paired bootstrap 95% CI | Wilcoxon p |
|---|---:|---:|---:|---:|
| `JEPA.k4.0shot` vs `JEPA.k4.2shot` | 36 | 0.1261 | [-0.9256, 1.2148] | 0.870 |
| `JEPA.k4.0shot` vs `bo.k4` | 36 | 3.6673 | [1.3366, 6.3788] | 0.0086 |
| `JEPA.k4.0shot` vs `random.k4` | 36 | 4.5991 | [1.8792, 7.7121] | 0.0046 |
| `JEPA.k4.adaptive2shot` vs `JEPA.k4.2shot` | 36 | 0.6011 | [-0.0150, 1.2930] | 0.104 |
| `JEPA.k4.adaptive2shot` vs `bo.k4` | 36 | 4.1423 | [1.6486, 6.9662] | 0.0046 |
| `JEPA.k4.adaptive2shot` vs `random.k4` | 36 | 5.0741 | [2.6282, 7.9613] | 0.0005 |
| `JEPA.k8.adaptive2shot` vs `bo.k8` | 36 | 3.6211 | [1.4600, 5.9200] | 0.0021 |
| `JEPA.k8.adaptive2shot` vs `random.k8` | 36 | 3.4991 | [0.9867, 6.6602] | 0.0059 |
| `JEPA.selective.adaptive2shot` vs `bo.k8` | 36 | 1.8887 | [0.1828, 3.7289] | 0.112 |
| `JEPA.selective.adaptive2shot` vs `random.k8` | 36 | 1.7667 | [-0.6575, 4.7173] | 0.470 |

---

## Cross-Version Mechanistic Summary & Open Limitations

### What Actually Drives Live-Search & Transfer Gains (`v1 → v3.1`)

Across our live search benchmarks: in v1 on RTX 5060 Ti (`n=60`), `C_AB2_enc` (`encoder_score`) reaches **3.438×** (117.5% BEAM=4, 12.3% wall) vs `C_AB2_lat` (`latent_rollout`) at **3.074×** (105.1%, 8.2% wall) and matched `B2_AB2` at **3.297×**; on A100 (`sm_80`), `jepa_ab2_encoder_k4_cal` (**2.764×** strict / **3.200×** drift-stripped) outperforms both `jepa_ab2_latent_k4_cal` (**2.613×** / **2.765×**) and matched supervised `B2_enc` (**2.232×** / **2.874×**); with cross-GPU bad-candidate rate staying invariant for JEPA (**14.7% → 14.7%**) while degrading sharply for supervised B2 (**16.8% → 27.7%**). Live-search gains stem primarily from the JEPA transition-dynamics + SIGReg + InvDyn objectives acting as a **cross-GPU-invariant representation regularizer** (`encoder_score`, with v2.2 3-seed replication attributing the safety/bad-rate gain to the latent-dynamics predictor `P_φ`)—coupled with an operational rollout-divergence uncertainty signal (**46.2%** AURC reduction in Selective-BEAM routing). Moving to structured per-axis tokens in v3 (`AxisGraphJEPA`) eliminated post-action AST materialization during beam expansion: `axis_zero_ast_k8_cal` reaches **3.335×** (94.7% BEAM=16 / 109.8% BEAM=4) in **6.9%** BEAM=4 wall (38.1× faster than BEAM=16), and `axis_zero_ast_k4_cal` reaches **3.094×** in **5.4%** wall.

### Open Limitations

1. **v3 Phase 1 stretch gate (`≥95%` BEAM=16 at `≤5%` BEAM=4 wall):** `axis_zero_ast_k8_cal` reached 94.71% at 6.87% wall (0.29 pp below quality / +1.87 pp over wall budget).
2. **Whole-model cold-start stretch target (`<25 s`):** warm daemon reduced `llama_decode` bf16 cold start by 2.18× to **30.43 s** (including candidate NVRTC compile and GPU verification timing), still above the `<25 s` stretch target.
3. **AMD MI350X (`gfx950`) coverage:** ROCm Triton corpus (3,007/3,456 valid) and 4-GPU LOGO completed, whereas live MI350X autotuning and `DEV=AMD` Zero-AST hit the cloud budget ceiling.
4. **Live SSL vs Scratch (v3.1, 3 seeds, `n=180` pairs):** SSL leads descriptively (**1.049×**, 95% CI [0.998, 1.105], Wilcoxon `p=0.245`), which is not statistically significant at `α=0.05`.
5. **Offline vs live divergence & upstream review:** plain supervised `B2_AB2_scratch` retains lower offline `test_ood` regret than JEPA in v1/v2.1 (JEPA advantages are live/cross-GPU and uncertainty-routing), and atomic upstream tinygrad PR branches remain staged locally awaiting maintainer review.

---

## Appendix — Artifact Provenance & Integrity Manifest

Loaded **332** artifact file(s); **0** optional path(s) absent at generation time.

| Artifact Path (relative to `src/`) | SHA-256 (12-char) |
|---|---|
| `configs/target_pin.toml` | `6ec9125d4870` |
| `data/splits.json` | `0bc8124d7df8` |
| `runs/phase0/gate0_manifest.json` | `fa1e941c0cf7` |
| `runs/phase1/gate1_manifest.json` | `c6cd48a06f2c` |
| `runs/phase2/audit/final_gate2_stats.json` | `02af6f7221e3` |
| `runs/phase2/audit/phase2_n58_sensitivity.json` | `05e2225b8d0f` |
| `runs/tier2/tc_fp64_phase2.json` | `ced544d735d4` |
| `runs/phase2/gate2_manifest.json` | `59623200f996` |
| `runs/phase2/gate2_manifest_vs_b2_r0.json` | `dc4f907a70c1` |
| `runs/phase1/harvest_chunk_01.json` | `68cc3b1eb8f2` |
| `runs/phase3/a100_gate3_audit.json` | `309ac064bdbd` |
| `runs/phase3/l4_gate3_audit.json` | `c9c43007c572` |
| `runs/phase3/a100/colab_summary_a100.json` | `1f2b6b8d8b4f` |
| `runs/phase3/a100/harvest_summary_a100.json` | `aed8c2b098b2` |
| `runs/phase3/a100/search_bench_jepa_ab2_encoder_k4_cal.json` | `516c670ffa0b` |
| `runs/phase3/a100/search_bench_jepa_ab2_encoder_k4_nocal.json` | `8b18cbb082ff` |
| `runs/phase3/a100/search_bench_jepa_ab2_latent_k4_cal.json` | `7717df92fd21` |
| `runs/phase3/a100/search_bench_jepa_ab2_latent_k4_nocal.json` | `28e60055aee9` |
| `runs/phase3/a100/search_bench_supervised_ab2_encoder_k4_cal.json` | `624f2a3a49ce` |
| `runs/phase3/l4/colab_summary_l4.json` | `5a2bf4790993` |
| `runs/phase3/l4/search_bench_jepa_ab2_encoder_k4_cal.json` | `4a5361f02672` |
| `runs/phase3/l4/search_bench_jepa_ab2_encoder_k4_nocal.json` | `1861025eda69` |
| `runs/phase3/l4/search_bench_jepa_ab2_latent_k4_cal.json` | `4e5acf6a899e` |
| `runs/phase3/l4/search_bench_jepa_ab2_latent_k4_nocal.json` | `b7ef735c71dd` |
| `runs/phase3/l4/search_bench_supervised_ab2_encoder_k4_cal.json` | `842f29b9c041` |
| `runs/phase3/merge_summary.json` | `684432762880` |
| `runs/track_c/harvest_unlabeled_summary.json` | `0c5e748219b7` |
| `runs/track_c/virgin_capture_summary.json` | `db325902c871` |
| `runs/track_c/virgin_harvest_summary.json` | `e11c2256cf13` |
| `runs/track_c/abstention_analysis.json` | `217d08d4bd72` |
| `runs/track_c/consolidated/track_c_summary.json` | `319e11e749ab` |
| `runs/track_c/consolidated/virgin_eval_ledger.json` | `0c1cd5b524b7` |
| `runs/tier2/verify_screen60_combined-p1-p2-p4.json` | `aab938f72ac3` |
| `runs/tier2/verify_screen60_p1-tc-multi-reduce.json` | `16020e7e17f6` |
| `runs/tier2/verify_screen60_p2-group-reduce.json` | `c1037fb41504` |
| `runs/tier2/verify_screen60_p3-elemwise-upcast.json` | `9870d0fda707` |
| `runs/tier2/verify_screen60_p4-group-reduce-warp.json` | `403ba2de5f68` |
| `runs/tier2/verify_screen60_p5-tc-padded.json` | `4a23b0c74265` |
| `runs/tier2/verify_full_ood_combined-p1-p2-p4.json` | `8cc5438347f7` |
| `runs/tier2/verify_full_ood_combined-v2-coalesced.json` | `027bdb9c2f70` |
| `runs/tier2/verify_full_ood_p1-tc-multi-reduce.json` | `d997df9f8ea2` |
| `runs/tier2/verify_full_ood_p2-group-reduce.json` | `65205c1fb562` |
| `runs/tier2/verify_full_ood_p2-p4-coalesced.json` | `0127303d691f` |
| `runs/tier2/verify_full_ood_p2-p4-group-reduce.json` | `112d622288c2` |
| `runs/tier2/verify_full_ood_p4-group-reduce-warp.json` | `8bd4aa436f74` |
| `runs/tier2/e2e_combined-p1-p2-p4.json` | `5f2f1f922a95` |
| `runs/tier2/e2e_combined-v2-coalesced.json` | `c5b2ce3e3d83` |
| `runs/tier2/e2e_combined-v2-coalesced_ptx.json` | `afa34d61757c` |
| `runs/tier2/e2e_p1-tc-multi-reduce.json` | `69fc5f722eac` |
| `runs/tier2/e2e_p2-group-reduce.json` | `10a3d284eda5` |
| `runs/tier2/e2e_p2-p4-coalesced.json` | `85bfca423f00` |
| `runs/tier2/e2e_p2-p4-group-reduce.json` | `2e6cb77b74c9` |
| `runs/tier2/e2e_p4-group-reduce-warp.json` | `d848008e86bb` |
| `runs/tier2/outer_loop_rebaseline.json` | `1f397a4ec638` |
| `runs/tier2/tc_fp64_p1.json` | `a9e933f88a1e` |
| `runs/tier2/tc_fp64_full_ood_swiglu.json` | `22638a77c662` |
| `runs/tier2/tc_fp64_stock_baseline_5.json` | `c75a12b95816` |
| `runs/tier2/tinygrad_tc_pad_bug_report.md` | `a22e38164339` |
| `runs/tier2/tc_pad_bug/sim.json` | `10f67f825568` |
| `runs/v2/multistep/a100_v2b/ms_scratch_uniform_s42/summary.json` | `d548ef89422e` |
| `runs/v2/multistep/a100_v2b/ms_ssl_hw-upweight_s42/summary.json` | `2d13204e960e` |
| `runs/v2/multistep/a100_v2b/ms_ssl_uniform_s42/summary.json` | `75bc5aed893a` |
| `runs/v2/multistep/a100_v2b/ms_ssl_uniform_s43/summary.json` | `4c2d22874ed2` |
| `runs/v2/multistep/a100_v2b/ms_ssl_uniform_s44/summary.json` | `b1f86fb5a882` |
| `runs/v2/multistep/a100_v2b/v2_multistep_summary.json` | `284b414f33f1` |
| `runs/v2/merge_summary_3gpu.json` | `6dd8a47fe0f9` |
| `runs/v2/selective_5060ti/search_bench_jepa_ab2_enc_k4_sel_beam_q90.json` | `3da88552be7b` |
| `runs/v2/selective_5060ti/search_bench_jepa_ab2_enc_k4_sel_beam_q95.json` | `0c62163eebbe` |
| `runs/v2/selective_5060ti/search_bench_jepa_ab2_enc_k4_sel_expk8_q90.json` | `d87267c396c7` |
| `runs/v2/selective_5060ti/search_bench_jepa_ab2_enc_k4_sel_expk8_q95.json` | `0d20bd7c6959` |
| `runs/v2/selective_5060ti/search_bench_jepa_ab2_enc_k8_cal.json` | `dcd023ab4bae` |
| `runs/v2/selective_5060ti/search_bench_jepa_ab2_lat_k4_sel_beam_q90.json` | `d116290b5b23` |
| `runs/v2/selective_5060ti/search_bench_jepa_ssl_f1_s42_enc_k4_cal.json` | `2a82c26d2484` |
| `runs/v2/selective_5060ti/search_bench_jepa_ssl_f1_s42_enc_k4_sel_beam_q90.json` | `4c27b2b343b4` |
| `runs/v2/selective_5060ti/search_bench_jepa_ssl_f1_s42_enc_k4_sel_expk8_q90.json` | `d79296a45bba` |
| `runs/v2/selective_5060ti/search_bench_supervised_ab2_enc_k8_cal.json` | `babc9678a3f9` |
| `runs/v2/selective_5060ti/search_bench_v2b_ms_s42_encoder_k4_cal.json` | `7777c7d21895` |
| `runs/v2/selective_5060ti/search_bench_v2b_ms_s42_latent_k4_cal.json` | `7d748fc2d09f` |
| `runs/phase2/search_ab2/search_bench_jepa_ab2_encoder_k4_cal.json` | `2bb9a49860c1` |
| `runs/phase2/search_ab2/search_bench_supervised_ab2_encoder_k4_cal.json` | `d8cac63439ad` |
| `runs/v2/selective_5060ti/kernels_60.json` | `328526e22165` |
| `runs/v2/selective_l4/search_bench_jepa_ab2_enc_k4_sel_expk8_q90.json` | `17bd5b19fdd3` |
| `runs/v2/selective_l4/search_bench_jepa_ab2_enc_k4_sel_expk8_q95.json` | `683fffb65083` |
| `runs/v2/selective_l4/search_bench_jepa_ab2_enc_k8_cal.json` | `1d7c4769a81c` |
| `runs/v2/selective_l4/search_bench_jepa_ssl_f1_s42_enc_k4_cal.json` | `eb0eaaf57316` |
| `runs/v2/selective_l4/search_bench_jepa_ssl_f1_s42_enc_k4_sel_expk8_q90.json` | `931b9557b516` |
| `runs/v2/selective_l4/search_bench_supervised_ab2_enc_k8_cal.json` | `8a6906855bf0` |
| `runs/v2/selective_l4/search_bench_v2b_ms_s42_encoder_k4_cal.json` | `d157a70a5575` |
| `runs/v2/selective_l4/search_bench_v2b_ms_s42_latent_k4_cal.json` | `0d0e3594b9eb` |
| `runs/v2/selective_a100/search_bench_jepa_ab2_enc_k4_sel_expk8_q90.json` | `eda31b4fdc22` |
| `runs/v2/selective_a100/search_bench_jepa_ab2_enc_k4_sel_expk8_q95.json` | `77105e0f257b` |
| `runs/v2/selective_a100/search_bench_jepa_ab2_enc_k8_cal.json` | `039225f8d1d0` |
| `runs/v2/selective_a100/search_bench_jepa_ssl_f1_s42_enc_k4_cal.json` | `f0b0e56d5d84` |
| `runs/v2/selective_a100/search_bench_jepa_ssl_f1_s42_enc_k4_sel_expk8_q90.json` | `16c800cf5c06` |
| `runs/v2/selective_a100/search_bench_supervised_ab2_enc_k8_cal.json` | `d877be06f997` |
| `runs/v2/selective_a100/search_bench_v2b_ms_s42_encoder_k4_cal.json` | `a7ae06d657f8` |
| `runs/v2/selective_a100/search_bench_v2b_ms_s42_latent_k4_cal.json` | `45357ea5eacb` |
| `runs/v2/metal_transfer/metal_transfer_audit.json` | `69736aca2330` |
| `runs/v2/logo/results/sm_120+sm_80_to_sm_89_B2_AB2_s42/report.json` | `d5ab5c56fcc8` |
| `runs/v2/logo/results/sm_120+sm_80_to_sm_89_B2_AB2_s43/report.json` | `288d51991f3d` |
| `runs/v2/logo/results/sm_120+sm_80_to_sm_89_B2_AB2_s44/report.json` | `443b2d834e9d` |
| `runs/v2/logo/results/sm_120+sm_80_to_sm_89_JEPA_SSL_s42/report.json` | `bdb9994130ab` |
| `runs/v2/logo/results/sm_120+sm_80_to_sm_89_JEPA_SSL_s43/report.json` | `4f310239a52b` |
| `runs/v2/logo/results/sm_120+sm_80_to_sm_89_JEPA_SSL_s44/report.json` | `40c3861fc8e6` |
| `runs/v2/logo/results/sm_120+sm_80_to_sm_89_JEPA_scratch_s42/report.json` | `8bf4bc54b0e3` |
| `runs/v2/logo/results/sm_120+sm_80_to_sm_89_JEPA_scratch_s43/report.json` | `15e92b32551a` |
| `runs/v2/logo/results/sm_120+sm_80_to_sm_89_JEPA_scratch_s44/report.json` | `12b154e22532` |
| `runs/v2/logo/results/sm_120+sm_89_to_sm_80_B2_AB2_s42/report.json` | `2289b533fdb4` |
| `runs/v2/logo/results/sm_120+sm_89_to_sm_80_B2_AB2_s43/report.json` | `de014cc5d736` |
| `runs/v2/logo/results/sm_120+sm_89_to_sm_80_B2_AB2_s44/report.json` | `49be2b3229c9` |
| `runs/v2/logo/results/sm_120+sm_89_to_sm_80_JEPA_SSL_s42/report.json` | `6056f48ed5de` |
| `runs/v2/logo/results/sm_120+sm_89_to_sm_80_JEPA_SSL_s43/report.json` | `158f0c4b09a1` |
| `runs/v2/logo/results/sm_120+sm_89_to_sm_80_JEPA_SSL_s44/report.json` | `a29c50d54be1` |
| `runs/v2/logo/results/sm_120+sm_89_to_sm_80_JEPA_scratch_s42/report.json` | `d607e6a1c6d4` |
| `runs/v2/logo/results/sm_120+sm_89_to_sm_80_JEPA_scratch_s43/report.json` | `2b635d82d438` |
| `runs/v2/logo/results/sm_120+sm_89_to_sm_80_JEPA_scratch_s44/report.json` | `0f29f10d8835` |
| `runs/v2/logo/results/sm_120_to_sm_80_B2_AB2_s42/report.json` | `bb18bccb5ef7` |
| `runs/v2/logo/results/sm_120_to_sm_80_B2_AB2_s43/report.json` | `d43b5e9a8fb2` |
| `runs/v2/logo/results/sm_120_to_sm_80_B2_AB2_s44/report.json` | `0e274e7351b7` |
| `runs/v2/logo/results/sm_120_to_sm_80_JEPA_SSL_s42/report.json` | `4a2670736baf` |
| `runs/v2/logo/results/sm_120_to_sm_80_JEPA_SSL_s43/report.json` | `65d7b43d028d` |
| `runs/v2/logo/results/sm_120_to_sm_80_JEPA_SSL_s44/report.json` | `3b0fed6e655a` |
| `runs/v2/logo/results/sm_120_to_sm_80_JEPA_scratch_s42/report.json` | `3ef7e80a7c17` |
| `runs/v2/logo/results/sm_120_to_sm_80_JEPA_scratch_s43/report.json` | `c2f9e73d984a` |
| `runs/v2/logo/results/sm_120_to_sm_80_JEPA_scratch_s44/report.json` | `6acd700cd59c` |
| `runs/v2/logo/results/sm_120_to_sm_89_B2_AB2_s42/report.json` | `9c6fd53d1c32` |
| `runs/v2/logo/results/sm_120_to_sm_89_B2_AB2_s43/report.json` | `23bec55642a3` |
| `runs/v2/logo/results/sm_120_to_sm_89_B2_AB2_s44/report.json` | `4eaa725ec3bb` |
| `runs/v2/logo/results/sm_120_to_sm_89_JEPA_SSL_s42/report.json` | `8901e319d992` |
| `runs/v2/logo/results/sm_120_to_sm_89_JEPA_SSL_s43/report.json` | `044c59b72d68` |
| `runs/v2/logo/results/sm_120_to_sm_89_JEPA_SSL_s44/report.json` | `9cf12021e1bb` |
| `runs/v2/logo/results/sm_120_to_sm_89_JEPA_scratch_s42/report.json` | `33c8bf7e72ed` |
| `runs/v2/logo/results/sm_120_to_sm_89_JEPA_scratch_s43/report.json` | `12eaf2b1a891` |
| `runs/v2/logo/results/sm_120_to_sm_89_JEPA_scratch_s44/report.json` | `c012f2acce6d` |
| `runs/v2/logo/results/comparisons.json` | `2128cfffa226` |
| `runs/v2/round3/verify_full_ood_r3ac-combined.json` | `42a6d4a09231` |
| `runs/v2/round3/verify_full_ood_v2-r3-metal-safe.json` | `8f5f0231c238` |
| `runs/v2/round3/tc_fp64_v2-r3-metal-safe.json` | `ec80c7acbea1` |
| `runs/v2/round3/tc_fp64_v2-r3-metal-safe_b2be1bf40ef2.json` | `7275b77e759b` |
| `runs/v2/round3/e2e_vs_stock_v2-r3-metal-safe_cuda.json` | `8ccad2a6995c` |
| `runs/v2/round3/e2e_vs_stock_v2-r3-metal-safe_ptx.json` | `11af98d87f61` |
| `runs/v2/tier2_e2e/a100/colab_summary_a100.json` | `87a638585c15` |
| `runs/v2/tier2_e2e/a100/e2e_combined-v2-coalesced_a100.json` | `8a4c77d3e26b` |
| `runs/v2/tier2_e2e/a100/e2e_p1-tc-multi-reduce_a100.json` | `cb5c8057a81a` |
| `runs/v2/tier2_e2e/a100/e2e_p2-p4-coalesced_a100.json` | `307b7538c8dd` |
| `runs/v2/tier2_e2e/a100/e2e_v2-r3-metal-safe_a100.json` | `a533053011e6` |
| `runs/v2/tier2_e2e/a100/upstream_tests_combined-v2-coalesced_a100.json` | `99299fc245a3` |
| `runs/v2/tier2_e2e/a100/upstream_tests_master_a100.json` | `96ec1f7813ed` |
| `runs/v2/tier2_e2e/a100/upstream_tests_v2-r3-metal-safe_a100.json` | `e53d89d2bce1` |
| `runs/v2/tier2_e2e/l4/colab_summary_l4.json` | `e1d37069a098` |
| `runs/v2/tier2_e2e/l4/e2e_combined-v2-coalesced_l4.json` | `526e2e10625d` |
| `runs/v2/tier2_e2e/l4/e2e_p1-tc-multi-reduce_l4.json` | `64ded5878dee` |
| `runs/v2/tier2_e2e/l4/e2e_p2-p4-coalesced_l4.json` | `d4a3a8f37f24` |
| `runs/v2/tier2_e2e/l4/e2e_v2-r3-metal-safe_l4.json` | `ea921081648e` |
| `runs/v2/tier2_e2e/l4/upstream_tests_combined-v2-coalesced_l4.json` | `8c06ed51791e` |
| `runs/v2/tier2_e2e/l4/upstream_tests_master_l4.json` | `d8e85a1c54d2` |
| `runs/v2/tier2_e2e/l4/upstream_tests_v2-r3-metal-safe_l4.json` | `4c645cfd3a9b` |
| `runs/v2/metal/metal_device.json` | `dbcca7dd4ca4` |
| `runs/v2/metal/metal_e2e.json` | `1590c15b30af` |
| `runs/v2/metal/metal_e2e_bf16_supplementary.json` | `804b2525b2a2` |
| `runs/v2/metal/metal_e2e_v2_r3_metal_safe.json` | `f1bb478754df` |
| `runs/v2/metal/metal_upstream_tests.json` | `74b29ca94eea` |
| `runs/v21/causal/results/virgin_eval_ledger_v21_h1.json` | `abf7f817fab1` |
| `runs/track_c/g4_f100/virgin_eval_ledger.json` | `25cc87e8ef35` |
| `runs/track_c/g4_f100/sweep/B2_AB2_scratch_f1_s42/summary.json` | `1197f859f231` |
| `runs/track_c/g4_f100/sweep/B2_AB2_scratch_f1_s42/eval_preds_B2_AB2_scratch_f1_s42.json` | `d6a4061b0ad4` |
| `runs/track_c/g4_f100/final_eval/B2_AB2_scratch_f1_s42/virgin_eval_B2_AB2_scratch_f1_s42.json` | `d71f29711083` |
| `runs/track_c/g4_f100/final_eval/B2_AB2_scratch_f1_s42/eval_preds_virgin_B2_AB2_scratch_f1_s42.json` | `b69b445c0785` |
| `runs/track_c/g4_f100/sweep/B2_AB2_scratch_f1_s43/summary.json` | `b989c4731d74` |
| `runs/track_c/g4_f100/sweep/B2_AB2_scratch_f1_s43/eval_preds_B2_AB2_scratch_f1_s43.json` | `b9d12b1e7f13` |
| `runs/track_c/g4_f100/final_eval/B2_AB2_scratch_f1_s43/virgin_eval_B2_AB2_scratch_f1_s43.json` | `952aa6765eb9` |
| `runs/track_c/g4_f100/final_eval/B2_AB2_scratch_f1_s43/eval_preds_virgin_B2_AB2_scratch_f1_s43.json` | `5acd9be6a1d5` |
| `runs/track_c/g4_f100/sweep/B2_AB2_scratch_f1_s44/summary.json` | `15c2ede7400b` |
| `runs/track_c/g4_f100/sweep/B2_AB2_scratch_f1_s44/eval_preds_B2_AB2_scratch_f1_s44.json` | `d85a66843a4e` |
| `runs/track_c/g4_f100/final_eval/B2_AB2_scratch_f1_s44/virgin_eval_B2_AB2_scratch_f1_s44.json` | `4c1c9ec5b420` |
| `runs/track_c/g4_f100/final_eval/B2_AB2_scratch_f1_s44/eval_preds_virgin_B2_AB2_scratch_f1_s44.json` | `8a71b3d72e45` |
| `runs/track_c/g4_f100/sweep/JEPA_scratch_f1_s42/summary.json` | `050774b2d4a2` |
| `runs/track_c/g4_f100/sweep/JEPA_scratch_f1_s42/eval_preds_JEPA_scratch_f1_s42.json` | `cb38230f64cf` |
| `runs/track_c/g4_f100/final_eval/JEPA_scratch_f1_s42/virgin_eval_JEPA_scratch_f1_s42.json` | `0bad777673ca` |
| `runs/track_c/g4_f100/final_eval/JEPA_scratch_f1_s42/eval_preds_virgin_JEPA_scratch_f1_s42.json` | `d3baebaf3366` |
| `runs/track_c/g4_f100/sweep/JEPA_scratch_f1_s43/summary.json` | `8673a15ae7f0` |
| `runs/track_c/g4_f100/sweep/JEPA_scratch_f1_s43/eval_preds_JEPA_scratch_f1_s43.json` | `bc4f407d41b5` |
| `runs/track_c/g4_f100/final_eval/JEPA_scratch_f1_s43/virgin_eval_JEPA_scratch_f1_s43.json` | `ebe9a899dd44` |
| `runs/track_c/g4_f100/final_eval/JEPA_scratch_f1_s43/eval_preds_virgin_JEPA_scratch_f1_s43.json` | `89a495f77e04` |
| `runs/track_c/g4_f100/sweep/JEPA_scratch_f1_s44/summary.json` | `821471e161a0` |
| `runs/track_c/g4_f100/sweep/JEPA_scratch_f1_s44/eval_preds_JEPA_scratch_f1_s44.json` | `75131b593b2e` |
| `runs/track_c/g4_f100/final_eval/JEPA_scratch_f1_s44/virgin_eval_JEPA_scratch_f1_s44.json` | `ff7e73319a12` |
| `runs/track_c/g4_f100/final_eval/JEPA_scratch_f1_s44/eval_preds_virgin_JEPA_scratch_f1_s44.json` | `77fc10cc1614` |
| `runs/v21/causal/results/B2_AB2_SIGReg_f1_s42/summary.json` | `957e3fc191a1` |
| `runs/v21/causal/results/B2_AB2_SIGReg_f1_s42/eval_preds_B2_AB2_SIGReg_f1_s42.json` | `62de51e531e9` |
| `runs/v21/causal/results/B2_AB2_SIGReg_f1_s42/virgin_eval.json` | `e65993a4d2e2` |
| `runs/v21/causal/results/B2_AB2_SIGReg_f1_s42/eval_preds_virgin_B2_AB2_SIGReg_f1_s42.json` | `7e232b2c9a3e` |
| `runs/v21/causal/results/B2_AB2_SIGReg_f1_s43/summary.json` | `64b36ed7cd86` |
| `runs/v21/causal/results/B2_AB2_SIGReg_f1_s43/eval_preds_B2_AB2_SIGReg_f1_s43.json` | `67201e279511` |
| `runs/v21/causal/results/B2_AB2_SIGReg_f1_s43/virgin_eval.json` | `5353bcae41ee` |
| `runs/v21/causal/results/B2_AB2_SIGReg_f1_s43/eval_preds_virgin_B2_AB2_SIGReg_f1_s43.json` | `84f1a9055f05` |
| `runs/v21/causal/results/B2_AB2_SIGReg_f1_s44/summary.json` | `0f2411e6be40` |
| `runs/v21/causal/results/B2_AB2_SIGReg_f1_s44/eval_preds_B2_AB2_SIGReg_f1_s44.json` | `eca28772034f` |
| `runs/v21/causal/results/B2_AB2_SIGReg_f1_s44/virgin_eval.json` | `e24f1821d445` |
| `runs/v21/causal/results/B2_AB2_SIGReg_f1_s44/eval_preds_virgin_B2_AB2_SIGReg_f1_s44.json` | `9fbdaee7bd2d` |
| `runs/v21/causal/results/JEPA_noInvDyn_f1_s42/summary.json` | `ad55cf72ad7f` |
| `runs/v21/causal/results/JEPA_noInvDyn_f1_s42/eval_preds_JEPA_noInvDyn_f1_s42.json` | `f14cd2348694` |
| `runs/v21/causal/results/JEPA_noInvDyn_f1_s42/virgin_eval.json` | `e963bba59053` |
| `runs/v21/causal/results/JEPA_noInvDyn_f1_s42/eval_preds_virgin_JEPA_noInvDyn_f1_s42.json` | `086575e58885` |
| `runs/v21/causal/results/JEPA_noInvDyn_f1_s43/summary.json` | `dd3128ea9838` |
| `runs/v21/causal/results/JEPA_noInvDyn_f1_s43/eval_preds_JEPA_noInvDyn_f1_s43.json` | `0e8c7166bbdf` |
| `runs/v21/causal/results/JEPA_noInvDyn_f1_s43/virgin_eval.json` | `eda0b10886be` |
| `runs/v21/causal/results/JEPA_noInvDyn_f1_s43/eval_preds_virgin_JEPA_noInvDyn_f1_s43.json` | `13aacce9b436` |
| `runs/v21/causal/results/JEPA_noInvDyn_f1_s44/summary.json` | `2854d5acbd09` |
| `runs/v21/causal/results/JEPA_noInvDyn_f1_s44/eval_preds_JEPA_noInvDyn_f1_s44.json` | `814b359243e1` |
| `runs/v21/causal/results/JEPA_noInvDyn_f1_s44/virgin_eval.json` | `6b887062d470` |
| `runs/v21/causal/results/JEPA_noInvDyn_f1_s44/eval_preds_virgin_JEPA_noInvDyn_f1_s44.json` | `39ab2c158b05` |
| `runs/v21/causal/results/JEPA_noSIGReg_f1_s42/summary.json` | `1f70e8cf6ad4` |
| `runs/v21/causal/results/JEPA_noSIGReg_f1_s42/eval_preds_JEPA_noSIGReg_f1_s42.json` | `9be841e03f69` |
| `runs/v21/causal/results/JEPA_noSIGReg_f1_s42/virgin_eval.json` | `e99118097605` |
| `runs/v21/causal/results/JEPA_noSIGReg_f1_s42/eval_preds_virgin_JEPA_noSIGReg_f1_s42.json` | `03c68519994d` |
| `runs/v21/causal/results/JEPA_noSIGReg_f1_s43/summary.json` | `27b69bf4a2f7` |
| `runs/v21/causal/results/JEPA_noSIGReg_f1_s43/eval_preds_JEPA_noSIGReg_f1_s43.json` | `54522f0bee70` |
| `runs/v21/causal/results/JEPA_noSIGReg_f1_s43/virgin_eval.json` | `e7f001f1af38` |
| `runs/v21/causal/results/JEPA_noSIGReg_f1_s43/eval_preds_virgin_JEPA_noSIGReg_f1_s43.json` | `a30c7b8a7fdc` |
| `runs/v21/causal/results/JEPA_noSIGReg_f1_s44/summary.json` | `b4364876c42e` |
| `runs/v21/causal/results/JEPA_noSIGReg_f1_s44/eval_preds_JEPA_noSIGReg_f1_s44.json` | `ba5b55075541` |
| `runs/v21/causal/results/JEPA_noSIGReg_f1_s44/virgin_eval.json` | `86e452a71ec5` |
| `runs/v21/causal/results/JEPA_noSIGReg_f1_s44/eval_preds_virgin_JEPA_noSIGReg_f1_s44.json` | `78bd574eb763` |
| `runs/v21/live_transfer/l4/search_bench_b2_sigreg_s42_enc_k4_cal.json` | `d95dc5a0795f` |
| `runs/v21/live_transfer/l4/search_bench_jepa_noinvdyn_s42_enc_k4_cal.json` | `82042f8d967f` |
| `runs/v21/live_transfer/l4/search_bench_jepa_nosigreg_s42_enc_k4_cal.json` | `1d3965caa3f3` |
| `runs/v21/live_transfer/l4/colab_summary_v21_live_l4.json` | `9e4083d38a7f` |
| `runs/v21/live_transfer/a100/search_bench_b2_sigreg_s42_enc_k4_cal.json` | `c5f58121b1ef` |
| `runs/v21/live_transfer/a100/search_bench_jepa_noinvdyn_s42_enc_k4_cal.json` | `27ef4755e4b8` |
| `runs/v21/live_transfer/a100/search_bench_jepa_nosigreg_s42_enc_k4_cal.json` | `5f5298389f57` |
| `runs/v21/live_transfer/a100/colab_summary_v21_live_a100.json` | `06c6c8191543` |
| `runs/v21/live_transfer/t4/beam4_cache_t4.json` | `4833d562c4da` |
| `runs/v21/h2_ensemble/ensemble_uncertainty.json` | `235df7378c0c` |
| `runs/v21/h2_live/search_bench_b2_ens5_k4_cal.json` | `841c0f85c931` |
| `runs/v21/h2_live/search_bench_b2_ens5_k4_sel_expk8_q90.json` | `7b0f0c1b9db3` |
| `runs/v21/h2_live/search_bench_b2_ens5_k4_sel_expk8_q95.json` | `e4024fe58051` |
| `runs/v21/h2_live/search_bench_jepa_ab2_enc_k4_sel_beam_matchedh_lin_q90.json` | `b774e56a2172` |
| `runs/v21/h2_live/search_bench_jepa_ab2_enc_k4_sel_beam_matchedh_sqrt_q90.json` | `0ee80b597301` |
| `runs/v21/h2_live/search_bench_jepa_ab2_enc_k4_sel_beam_perstep_q90.json` | `12a20b0909ff` |
| `runs/v21/b1_live/search_bench_b1_lgbm_k4_cal.json` | `c629f947ae32` |
| `runs/v21/b1_live/search_bench_b1_lgbm_k4_nocal.json` | `fe9efada0171` |
| `runs/phase2/search/beam4_cache_60.json` | `efe2087b569d` |
| `runs/v21/h3_rsi_closure/beam4_cache_r3_60.json` | `f981172d5004` |
| `runs/v21/h3_rsi_closure/search_bench_jepa_ab2_r3_enc_k4_cal.json` | `cc49acf12d3c` |
| `runs/v21/h3_rsi_closure/search_bench_jepa_ab2_r3_enc_k4_sel_expk8_q90.json` | `7f4bb8b598e4` |
| `runs/v21/h3_rsi_closure/search_bench_supervised_ab2_r3_enc_k4_cal.json` | `e0be9d92a2ab` |
| `runs/v21/tier2_patches/patches_manifest.json` | `21fde348d4f5` |
| `runs/v21/h4_pr1_fix_manifest.json` | `5a372c0df55a` |
| `runs/v21/h4_code_manifest.json` | `48d5ae3324fc` |
| `runs/v21/real_model_e2e/real_e2e_pr1-coalesced-group-reduce_cuda.json` | `3d1a0dea6e78` |
| `runs/v21/real_model_e2e/real_e2e_pr2-tc-multi-reduce_cuda.json` | `36653dc62ce3` |
| `runs/v21/real_model_e2e/real_e2e_pr3-tc-padded-fallback_cuda.json` | `c2284a9ae166` |
| `runs/v21/real_model_e2e/real_e2e_v21-r3-cap-guarded_cuda.json` | `ee9b5c20cf8b` |
| `runs/v21/tier2_e2e/t4/e2e_real_pr1-coalesced-group-reduce_fp32_t4.json` | `bfaa50f1b64b` |
| `runs/v21/tier2_e2e/t4/e2e_real_pr2-tc-multi-reduce_fp32_t4.json` | `f79cd56e7c58` |
| `runs/v21/tier2_e2e/t4/e2e_real_pr3-tc-padded-fallback_fp32_t4.json` | `2789a6a1ac1d` |
| `runs/v21/tier2_e2e/t4/e2e_real_v21-r3-cap-guarded_fp32_t4.json` | `986816e9de45` |
| `runs/v21/tier2_e2e/t4/upstream_tests_master_t4.json` | `40fe66cacec4` |
| `runs/v21/tier2_e2e/t4/upstream_tests_v21-r3-cap-guarded_t4.json` | `4f681f2dfa5d` |
| `runs/v21/tier2_e2e/t4_final/e2e_real_pr1-coalesced-group-reduce_fp16_t4_final.json` | `1ba8ce2fc23a` |
| `runs/v21/tier2_e2e/t4_final/e2e_real_pr1-coalesced-group-reduce_fp32_t4_final.json` | `f905b7329947` |
| `runs/v21/tier2_e2e/t4_final/e2e_real_v21-r3-cap-guarded_fp16_t4_final.json` | `0a256a70335e` |
| `runs/v21/tier2_e2e/t4_final/e2e_real_v21-r3-cap-guarded_fp32_t4_final.json` | `f5adbaa08fd0` |
| `runs/v21/tier2_e2e/t4_final/upstream_tests_master_t4_final.json` | `b46e59a2cf01` |
| `runs/v21/tier2_e2e/t4_final/upstream_tests_v21-r3-cap-guarded_t4_final.json` | `f4e5b00c5de2` |
| `runs/v21/metal/metal_e2e_v21_cap_guarded_final.json` | `8af3b3b3e1fe` |
| `runs/v21/metal/metal_upstream_tests_v21_cap_guarded_final.json` | `92173473fb3c` |
| `runs/tier2/baseline_heur_cache_full881.json` | `3f4739c46419` |
| `runs/v21/verify_final/verify_v21-r3-cap-guarded_full881.json` | `5d26fe51ac0b` |
| `runs/v21/verify_final/verify_pr1-coalesced-group-reduce_full881.json` | `45a365234143` |
| `runs/v21/verify_final/verify_pr1-coalesced-group-reduce_full_ood.json` | `2acda279c752` |
| `runs/v21/verify_final/verify_v21-r3-cap-guarded_full_ood.json` | `cfe0930bbd3f` |
| `runs/v22/related_work_audit.json` | `149399afd4f7` |
| `runs/v21/v21_consolidated_summary.json` | `e3beb2f738a1` |
| `runs/v22/h1_3seed_ckpts_staging/ckpts_manifest.json` | `c1b7ed0e3e8d` |
| `runs/v22/h1_3seed_live/l4/colab_summary_v22_h1_3seed_l4.json` | `041a82517bfd` |
| `runs/v22/h1_3seed_live/l4/search_bench_b2_scratch_s42_enc_k4_cal.json` | `ed954bc99eaf` |
| `runs/v22/h1_3seed_live/l4/search_bench_b2_scratch_s43_enc_k4_cal.json` | `c35d44cf60e6` |
| `runs/v22/h1_3seed_live/l4/search_bench_b2_scratch_s44_enc_k4_cal.json` | `9c17f7fa1fe8` |
| `runs/v22/h1_3seed_live/l4/search_bench_b2_sigreg_s42_enc_k4_cal.json` | `14ecff7c80dc` |
| `runs/v22/h1_3seed_live/l4/search_bench_b2_sigreg_s43_enc_k4_cal.json` | `6f430ec8f26d` |
| `runs/v22/h1_3seed_live/l4/search_bench_b2_sigreg_s44_enc_k4_cal.json` | `2495c387a8ad` |
| `runs/v22/h1_3seed_live/l4/search_bench_jepa_noinvdyn_s42_enc_k4_cal.json` | `ef81e627fe93` |
| `runs/v22/h1_3seed_live/l4/search_bench_jepa_noinvdyn_s43_enc_k4_cal.json` | `b4e1977d5f5e` |
| `runs/v22/h1_3seed_live/l4/search_bench_jepa_noinvdyn_s44_enc_k4_cal.json` | `3218cceb9514` |
| `runs/v22/h1_3seed_live/l4/search_bench_jepa_nosigreg_s42_enc_k4_cal.json` | `f0e762839e86` |
| `runs/v22/h1_3seed_live/l4/search_bench_jepa_nosigreg_s43_enc_k4_cal.json` | `6434f5a083cc` |
| `runs/v22/h1_3seed_live/l4/search_bench_jepa_nosigreg_s44_enc_k4_cal.json` | `dca51d7727ae` |
| `runs/v22/h1_3seed_live/l4/search_bench_jepa_scratch_s42_enc_k4_cal.json` | `8a907b649c04` |
| `runs/v22/h1_3seed_live/l4/search_bench_jepa_scratch_s43_enc_k4_cal.json` | `423809a24244` |
| `runs/v22/h1_3seed_live/l4/search_bench_jepa_scratch_s44_enc_k4_cal.json` | `5110e7b6155f` |
| `runs/v22/h1_3seed_live/a100/colab_summary_v22_h1_3seed_a100.json` | `6665a6bafa7a` |
| `runs/v22/h1_3seed_live/a100/search_bench_b2_scratch_s42_enc_k4_cal.json` | `448a1733181f` |
| `runs/v22/h1_3seed_live/a100/search_bench_b2_scratch_s43_enc_k4_cal.json` | `2313c699368e` |
| `runs/v22/h1_3seed_live/a100/search_bench_b2_scratch_s44_enc_k4_cal.json` | `d6693f47cbe3` |
| `runs/v22/h1_3seed_live/a100/search_bench_b2_sigreg_s42_enc_k4_cal.json` | `6fc87ee90d46` |
| `runs/v22/h1_3seed_live/a100/search_bench_b2_sigreg_s43_enc_k4_cal.json` | `07caf29da0ca` |
| `runs/v22/h1_3seed_live/a100/search_bench_b2_sigreg_s44_enc_k4_cal.json` | `eaa87052a13a` |
| `runs/v22/h1_3seed_live/a100/search_bench_jepa_noinvdyn_s42_enc_k4_cal.json` | `659dbda509a1` |
| `runs/v22/h1_3seed_live/a100/search_bench_jepa_noinvdyn_s43_enc_k4_cal.json` | `65f4ffdccbd6` |
| `runs/v22/h1_3seed_live/a100/search_bench_jepa_noinvdyn_s44_enc_k4_cal.json` | `1fa8cf11fc1f` |
| `runs/v22/h1_3seed_live/a100/search_bench_jepa_nosigreg_s42_enc_k4_cal.json` | `0fe85bd1d5c3` |
| `runs/v22/h1_3seed_live/a100/search_bench_jepa_nosigreg_s43_enc_k4_cal.json` | `2197cfece965` |
| `runs/v22/h1_3seed_live/a100/search_bench_jepa_nosigreg_s44_enc_k4_cal.json` | `93b832291938` |
| `runs/v22/h1_3seed_live/a100/search_bench_jepa_scratch_s42_enc_k4_cal.json` | `70741452d737` |
| `runs/v22/h1_3seed_live/a100/search_bench_jepa_scratch_s43_enc_k4_cal.json` | `8c5c9e1b2b13` |
| `runs/v22/h1_3seed_live/a100/search_bench_jepa_scratch_s44_enc_k4_cal.json` | `96eb4d1120c4` |
| `runs/v22/cheap_uncertainty/cheap_uncertainty.json` | `aad78d7b6c48` |
| `runs/v22/v22_virgin_ledger.json` | `af7c66851949` |
| `runs/v22/live_cheap_uncert/search_bench_b2_hetero_s43_sel_expk8_q90.json` | `2b808ebcc933` |
| `runs/v22/live_cheap_uncert/search_bench_b2_mahal_s42_sel_expk8_q90.json` | `0e27a2b9d74c` |
| `runs/v22/deep_horizon_20.json` | `e598a841f774` |
| `runs/v22/deep_horizon/search_bench_v2b_ms_s42_b16_h8_latent_k4_cal.json` | `e46bfc1e6a7e` |
| `runs/v22/deep_horizon/search_bench_v2b_ms_s42_b16_h8_encoder_k4_cal.json` | `32d65b7c40a8` |
| `runs/v22/deep_horizon/search_bench_jepa_ab2_b16_h8_latent_k4_cal.json` | `60104d926ff5` |
| `runs/v22/deep_horizon/search_bench_jepa_ab2_b16_h8_encoder_k4_cal.json` | `203a0e887c83` |
| `runs/v22/pytorch_roofline.json` | `379803d4bcc4` |
| `runs/v22/whole_model_crossover.json` | `c46ea58955cf` |
| `runs/v22/whole_model_crossover_mnist_fp32.json` | `2b3ca2cd6a3b` |
| `runs/v22/t4_diag/t4_decode_diagnosis.json` | `9b1694dd941e` |
| `runs/v22/t4_diag/guard_train_val_audit.json` | `7762dbea5fa5` |
| `runs/v22/fp64_stock_4_audit.json` | `bd6a9e3d9d75` |
| `runs/v22/pr1_upstream_master_check.json` | `6b2922d49f80` |
| `runs/v22/v22_4d_scrub_manifest.json` | `4c959dd99751` |
| `runs/v22/priority2_5060ti/live_1x_same_session/search_bench_jepa_ab2_sel_expk8_q90_samesess.json` | `9b3295e9d25d` |
| `runs/v22/priority2_5060ti/live_1x_same_session/search_bench_b2_hetero_s43_sel_expk8_q90_samesess.json` | `4ec46d71c988` |
| `runs/v22/priority2_5060ti/live_1x_same_session/search_bench_b2_mahal_s42_sel_expk8_q90_samesess.json` | `8e75c3e2bd2f` |
| `runs/v22/priority2_5060ti/deep_horizon_60/search_bench_v2b_ms_s42_b16_h8_latent_k4_cal_n60.json` | `8e80baa68421` |
| `runs/v22/priority2_5060ti/deep_horizon_60/search_bench_v2b_ms_s42_b16_h8_encoder_k4_cal_n60.json` | `168f70f9b974` |
| `runs/v22/priority2_5060ti/deep_horizon_60/search_bench_jepa_ab2_b16_h8_latent_k4_cal_n60.json` | `2b6285566cbf` |
| `runs/v22/priority2_5060ti/deep_horizon_60/search_bench_jepa_ab2_b16_h8_encoder_k4_cal_n60.json` | `e6451bf49a00` |
