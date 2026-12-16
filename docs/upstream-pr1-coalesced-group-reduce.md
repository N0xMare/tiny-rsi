# PR1: coalesced group reduce

> **Status: Experimental upstream candidate — DO NOT SUBMIT YET (blocked on unresolved T4 fp16 ResNet-18 seed-0 `allclose` failure).**  
> Standalone patch: [`patches/0001-coalesced-group-reduce.patch`](../patches/0001-coalesced-group-reduce.patch) (`+20/−6` LOC in `tinygrad/codegen/opt/heuristic.py`, atop pinned `d9597fdd7bdf`).  
> **Blockers before opening an upstream PR:** (1) reproduce and resolve the Colab T4 fp16 ResNet-18 seed-0 `allclose` failure (max abs err `953334.97` fp32 loss / `535` fp16 weights), (2) rerun drift-rejected T4 decode timings under a clock-locked guard, and (3) collect standalone PR1 (not combined) A100 and L4 benchmarks.

**Draft Title:** `heuristic: group long coalesced reductions and skip matvec for small outputs`

## Draft GitHub body (refresh after blockers are cleared)

6-layer Llama-style (`dim=512, hidden_dim=1536, n_heads=8, n_kv_heads=4, ctx=256`) decode on RTX 5060 Ti: **0.968 → 0.889 ms** bf16 (`1.089×`), **1.174 → 1.094 ms** fp32 (`1.074×`). Prefill is flat (`0.999×`); 8/8 real-model `@TinyJit` geomean is **1.041×**.

Default matvec puts 16 rows in a block. With 1,024 outputs that's only 64 blocks. For small outputs and long reductions, skip matvec and let threads split the reduction instead. Try 64 threads for axes ≥1,024, then 16, then the largest legal divisor candidate in [8, 63].

Extend grouping to ≤32,768 outputs when the reduction is ≥256, loads are unit stride and the inputs aren't an outer product. Keep register tiling for 2D GEMMs. No new device tuning, tensor core changes or dtype changes. Addition order can change.

* 876/881 valid OOD kernels (RTX 5060 Ti): **1.1426×** per-kernel geometric mean vs master, **1.0012×** time-weighted (**1.0003×** median). 164 changed schedules: **2.0355×** geomean (**2.565×** time-weighted), worst **0.8896×**. Same five pre-existing stock numerical failures vs `noopt`; zero new failures; all five audited as benign rounding under widened-`fp64` reference (`0` suspected bugs).
* M1 Max: **0.9942×** over 15 block cases. T4 fp32 prefill: **0.9620×**. T4 fp16 decode rejected for clock drift. **Blocker:** T4 fp16 ResNet-18 training failed `allclose` on seed 0 (unresolved).
* Applies cleanly to `a220bd365d99`. No new `test/null` failures vs that commit.
* **AI-assisted development disclosure (tinygrad contribution policy):** Candidate heuristic design, benchmark harnesses, and code edits were developed with AI-assisted research and coding workflows; every diff line, test run, and hardware measurement must be independently reviewed, re-verified, and owned by the human submitter before opening any upstream PR.

---

## Review notes — not part of the paste

### Patch (`tinygrad/codegen/opt/heuristic.py`, +20/−6)

Exact zero-context diff, `d9597fdd7bdf..3ec15738ee92`, exported in [`patches/0001-coalesced-group-reduce.patch`](../patches/0001-coalesced-group-reduce.patch).

```diff
diff --git a/tinygrad/codegen/opt/heuristic.py b/tinygrad/codegen/opt/heuristic.py
index e71c8f42a..2f1a3fc0c 100644
--- a/tinygrad/codegen/opt/heuristic.py
+++ b/tinygrad/codegen/opt/heuristic.py
@@ -59,0 +60,5 @@ def hand_coded_optimizations(k:Scheduler) -> Scheduler:
+  # group small outputs, or medium outputs whose reduce is long and coalesced (unit-stride in every buffer referencing the axis)
+  # and not an outer product (2D GEMM): its reduce inputs index different output axes and want the UPCAST+LOCAL register tiling below
+  out_sz, red_sz = prod(k.full_shape[i] for i in k.upcastable_dims()), prod(k.full_shape[i] for i in k.upcastable_dims(reduce=True))
+  small_out = resolve(out_sz <= (240 if k.ren.target.device == "QCOM" else 2048), False)
+
@@ -60,0 +66 @@ def hand_coded_optimizations(k:Scheduler) -> Scheduler:
+  # NOTE: small outputs with a long reduce skip matvec and group instead, matvec blocks of 16 rows would underfill the device
@@ -66 +72 @@ def hand_coded_optimizations(k:Scheduler) -> Scheduler:
-    if reduce_axes:=k.axes_of(AxisType.WEAK, reduce=True):
+    if (reduce_axes:=k.axes_of(AxisType.WEAK, reduce=True)) and not (small_out and resolve(red_sz >= 64*16, False)):
@@ -81 +87 @@ def hand_coded_optimizations(k:Scheduler) -> Scheduler:
-  if resolve(prod(k.full_shape[i] for i in k.upcastable_dims()) <= (240 if k.ren.target.device == "QCOM" else 2048), False):
+  if small_out or (k.ren.target.device != "QCOM" and resolve(out_sz <= 32768, False) and resolve(red_sz >= 256, False)):
@@ -83,4 +89,12 @@ def hand_coded_optimizations(k:Scheduler) -> Scheduler:
-      try:
-        k.apply_opt(Opt(OptOps.SPLIT, axis, (16, AxisType.LOCAL, True)))
-        break
-      except KernelOptError: pass
+      if not small_out and not ((idxs:=[idx for b in k.bufs if k.rngs[axis] in (idx:=b.src[1].get_idx()).ranges]) and
+                                all(any(u is k.rngs[axis] for u in idx.split_uop(Ops.ADD)) for idx in idxs) and
+                                any(all(r in i.ranges for j in idxs for r in j.ranges) for i in idxs)): continue
+      # long reductions use a 64-thread group (two full warps) instead of a half-warp, each thread still reduces >= 16 elements
+      # if 16 does not divide the axis, fall back to its largest divisor below 64 instead of not grouping at all
+      fallback = [x for x in range(63, 7, -1) if k.rngs[axis].src[0].divides(x) is not None][:1]
+      for amt in ([64] if resolve(k.full_shape[axis] >= 64*16, False) else []) + [16] + fallback:
+        try:
+          k.apply_opt(Opt(OptOps.SPLIT, axis, (amt, AxisType.LOCAL, True)))
+          break
+        except KernelOptError: pass
+      if k.group_for_reduces: break
```

`out_sz` and `red_sz` are products of upcastable dimensions. The matvec bypass uses total reduction size ≥1,024; the 64-thread test uses **one axis** ≥1,024. That's two CUDA warps instead of half a warp, with ≥16 elements per thread. More independent groups can keep more SMs busy. This is the rationale, not a measured occupancy counter.

Small outputs (≤2,048; QCOM ≤240) keep their existing eligibility. Only the **extension** checks strides and excludes QCOM. For each of the first three weak reduction axes, the range must appear as a bare addend in every referencing index: adjacent lanes then read adjacent elements. One index must cover the union of the ranges. `W[n,k]*x[k]` qualifies; `X[m,k]*W[n,k]` doesn't, preserving `UPCAST+LOCAL` reuse. Illegal splits fall through; the fallback tests just the largest divisor, not every smaller group. No GPU model lookup. Accumulator and output types stay unchanged.

### Measurements

Speedup = stock / patched median step time; >1 is faster. Geometric means use valid rows only. Base `d9597fdd7bdf`. **No standalone PR1 A100 or L4 measurement was found.** The older block runs below are context only, not evidence for this commit.

| Device | PR1 alone | Coverage / exclusions | Source |
|---|---:|---|---|
| RTX 5060 Ti `sm_120` | 1.041027× | 8/8 real-model cases; kernel suite separate | [1] |
| Colab A100 `sm_80` | — | Older `p2-p4-coalesced`: 0.998702×, 10/10 block cases | [5] |
| Colab L4 `sm_89` | — | Older `p2-p4-coalesced`: 1.000279×, 9/10; one drift rejection | [5] |
| T4 `sm_75` | 4/8 valid | fp32 prefill 0.961996×, ResNet-18 1.000768×, MNIST 1.015041×; fp16 MNIST 1.023627× | [1,2] |
| Apple M1 Max `DEV=METAL` | 0.994203× | 15/15 block cases, 7 bit-exact vs stock, 0 allclose failures; total step ratio 0.994999× | [1,6] |

**RTX real models** [1]. Median (IQR) in ms, 15 repeats after 3 warmups, 96 MiB L2 scrub, 3% drift cutoff. All eight pass dtype, allclose and JIT repeatability checks.

| Workload | Stock | PR1 | Ratio |
|---|---:|---:|---:|
| llama_decode:bf16 | 0.968448 (0.010417) | 0.888939 (0.008686) | 1.089443× |
| llama_decode:fp32 | 1.174329 (0.003466) | 1.093624 (0.009405) | 1.073796× |
| llama_prefill:bf16 | 3.772627 (0.005175) | 3.777105 (0.005279) | 0.998814× |
| llama_prefill:fp32 | 3.171974 (0.002782) | 3.175689 (0.008183) | 0.998830× |
| resnet18_train:bf16 | 132.894113 (1.073725) | 132.919650 (0.284508) | 0.999808× |
| resnet18_train:fp32 | 51.317598 (0.040294) | 51.346582 (0.027866) | 0.999436× |
| mnist_convnet_train:bf16 | 23.396122 (0.034259) | 20.912229 (0.020696) | 1.118777× |
| mnist_convnet_train:fp32 | 19.736327 (0.030981) | 18.667589 (0.021226) | 1.057251× |

**T4 final session** [1,2]. Llama fp16 decode: 2.233370 (0.082326) → 2.199467 (0.069008) ms, **1.015414× rejected**, allclose, max output error 0. Also drift-rejected: fp32 decode and fp16 prefill. The valid 0.850× fp16 decode result is for the combined patch, not PR1. Six offline traces showed identical PR1/combined schedules and replay keys; they don't establish a timing cause. Separately, fp16 ResNet-18 seed 0 failed both fp32 loss and fp16 weight checks (max absolute errors 953334.9734 and 535); seed 1 passed. Don't attribute this to rounding without a reproducer.

**Numerics** [1,3,4]. E2E `(atol, rtol)` vs stock: fp32 `(0.001, 0.001)`, fp16 `(0.05, 0.02)`, bf16 `(0.25, 0.05)`. The five-seed kernel check instead compares to `noopt`: fp32/fp64 `(1e-4, 1e-3)`, fp16/bf16 `(0.01, 0.01)`, integers/bools exact; half-input TC schedules use the corresponding relaxed half tolerances above. Output slots, sizes and dtypes must match.

* RTX, 881 held-out kernels, no early exit: 876 valid, per-kernel geomean **1.142563×** (95% CI 1.107942–1.180993), **time-weighted 1.001179×**, **median 1.000250×**. 712 unchanged; 164 changed (changed-only geomean 2.0355×, time-weighted 2.5652×); 24/164 changed below 1×, worst `4dd6cdfe8da0` at 0.889600×.
* **Gate failed** (`patch_accepted=false`): 5/881 invalid, all pre-existing stock failures, zero new. One previously audited (`9aba354b7e57`) plus four widened-`fp64` follow-ups (seeds 0, 1, 2; 4/4 TC closer to reference) cover all five. The broader 70/70 benign audits (54 unique kernels, `0` suspected bugs under widened-`fp64` reference audit) and 15/15 audited combined-patch invalids are not PR1 sample counts. Audits don't override the gate.

### Compatibility and tests

**Upstream snapshot, 2026-12-14** [3,7]. `tinygrad/master` at `a220bd365d99` was 17 commits ahead; none touched `codegen/opt`. Same `heuristic.py` blob `e71c8f42a`. `git apply --check`, three-way check and `git am` clean, no offset or conflicts; result `2f1a3fc0c` matches PR1.

Run on both trees in separate test environments (Python 3.12.16, pytest 9.2.0). From the repo root, set `TREE` to the disposable checkout and `PY` to its test interpreter. These reproduce the recorded pytest invocations with paths parameterized:

```sh
for dev in NULL NULL:CUDA:sm_75 NULL:CUDA:sm_120; do
  nix develop . --command env PYTHONPATH="$TREE" SPEC=2 DEV="$dev" CUDA_VISIBLE_DEVICES= \
    bash -c 'cd "$1" && "$2" -m pytest -q test/null/test_linearizer.py test/null/test_linearizer_failures.py test/null/test_process_replay.py' _ "$TREE" "$PY"
done
nix develop . --command env PYTHONPATH="$TREE" SPEC=2 DEV=NULL CUDA_VISIBLE_DEVICES= \
  bash -c 'cd "$1" && "$2" -m pytest -q test/null' _ "$TREE" "$PY"
```

| Suite | Stock and PR1, each | Delta |
|---|---|---|
| Core, per renderer | 17 passed, 1 failed, 1 xfailed | Same `test_upcast_with_locals` failure: LLVM unavailable |
| Full `test/null` | 1,323 passed, 45 failed, 39 errors, 51 skipped, 16 xfailed | Same 84 failures/errors: missing dependencies, libraries, network certificates and host builds |

**Pinned PR1** [4]: 32 OK on each tree out of 43 patch test records, limited imports in the minimal environment. Offline `sm_120` replay audit: 2,201 kernels, 476 changed schedules, zero crashes, nondeterminism, `noopt` or unchanged-schedule render mismatches. This was an **analogue**, not a recorded `ASSERT_PROCESS_REPLAY=1` run.

**T4 runtime coverage, not PR1 solo** [8]: stock and `v21-r3-cap-guarded` each passed 447/455, 8 skipped, zero failures. `test/runtime/test_ops.py` 369 passed/4 skipped; runtime `test_linearizer.py` 14/1. `test/null/test_linearizer.py` 13/1 and `test/null/test_process_replay.py` 4/0 each on NULL and CUDA. Colab worker command from each checkout (`path` = suite above, `xml` = report file, separate test interpreter):

```sh
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1 CACHELEVEL=0
# runtime suites
DEV=CUDA "$PY" -m pytest "$path" -q -rfE -p no:cacheprovider -n 4 --junitxml="$xml"
# null suites
SPEC=2 CUDA_VISIBLE_DEVICES= DEV=NULL "$PY" -m pytest "$path" -q -rfE -p no:cacheprovider --junitxml="$xml"
DEV=CUDA "$PY" -m pytest "$path" -q -rfE -p no:cacheprovider --junitxml="$xml"
```

### Human submission checklist

- [ ] **Blocker (mandatory before any PR):** Reproduce and resolve the T4 fp16 ResNet-18 seed-0 `allclose` failure. Rerun drift-rejected T4 timings under the GPU guard. Obtain solo PR1 A100/L4 results before claiming datacenter coverage.
- [ ] Fork `tinygrad/tinygrad` on GitHub. In a **separate clone** of that fork, apply [`patches/0001-coalesced-group-reduce.patch`](../patches/0001-coalesced-group-reduce.patch):

```sh
git remote add upstream https://github.com/tinygrad/tinygrad.git
git fetch upstream master
git switch -c coalesced-group-reduce upstream/master
git am /path/to/tiny-rsi/patches/0001-coalesced-group-reduce.patch
git diff --check upstream/master...HEAD
git diff --numstat upstream/master...HEAD
git log --oneline upstream/master..HEAD
```

- [ ] Confirm one commit, `20 6 tinygrad/codegen/opt/heuristic.py` only. Inspect every line manually (keeping the AI-assisted disclosure per tinygrad's contribution policy): no `src/`, generated files, ML dependencies, new imports or environment knobs.
- [ ] Recheck current upstream vs PR1 alone: NULL commands above, CUDA runtime suites and upstream process replay. Use the flake locally, isolated test environments and exclusive GPU access. Update results; don't report combined tests as solo.
- [ ] **Human only**, after review: verify `origin` is the fork, then `git push -u origin coalesced-group-reduce`. Open against `tinygrad/tinygrad:master` with the title and body above, refreshed for reruns.

### Evidence index

Relative to `src/runs/`; `PR1` denotes `pr1-coalesced-group-reduce`.

1. `v21/v21_consolidated_summary.json` → `h4.{patches,real_model_5060ti,t4.t4_final,metal,verify_881.full881}`
2. `v22/t4_diag/t4_decode_diagnosis.json` → `t4_numbers.rows`, `verdict`
3. `v22/v22_consolidated_summary.json` → `v22_4_hardening.{fp64,pr1_upstream,t4}`
4. `v21/verify_final/verify_PR1_full881.json` → `gates`
5. `v2/tier2_e2e/<gpu>/e2e_p2-p4-coalesced_<gpu>.json` → `rows` (`a100`, `l4`)
6. `v21/metal/metal_e2e_v21_cap_guarded_final.json`; device inventory `v2/metal/metal_device.json`
7. `v22/pr1_upstream_master_check.json` → `apply`, `tests`, `summary`
8. `v21/tier2_e2e/t4_final/upstream_tests_{master,v21-r3-cap-guarded}_t4_final.json` → `suites`; invocation in `src/scripts/colab_v21_tier2_worker.py`.
