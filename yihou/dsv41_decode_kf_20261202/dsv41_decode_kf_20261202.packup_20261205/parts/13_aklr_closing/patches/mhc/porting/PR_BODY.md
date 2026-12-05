perf(sglang): DeepSeek-V4.1's mHC boundary and the norm after it as one op at decode rows

> DRAFT. CPU checks only so far; every GPU check is listed under **Not run** with its command.

## Since 753e5461 (head ddc56a8e)

**Kernel: KernelForge round 3.** `impls/triton/.../302dc22940e43d78.json` -> `c422fca7236c2788.json`: the same two
launches, `boundary.py` + `kernel.py` ported from KernelForge round 3 (HEAD 3391e7d over round 2's 9c51a1a, the
source of 302dc229) as round 2 was: launch 1 is round 3's `_hc_boundary_partials` without SGLang's prefill regime;
`kernel.py` is round 3's K2 with `run` writing into the op's outputs. Round 3 changes launch 1's per-M routes and K2
(a kernarg-window variant `kw`, whole row blocks of norm tiles per XCD at M 96 / 156 / 192, `v_rsq` rstd at 11 M
(not bitwise, <= 1 ulp of rstd), an interleaved ysq strip at M 18..48, per-M LLVM scheduler strategies, one role per
XCD at M 132). One part is not ported: round 3's `kw2` writes pre / post / comb into the tail of its own ysq scratch;
here they are the caller's tensors, so the `kw2` M run `kw` (M 144, `kw`'s skip, runs the canonical K2), and
`W_LATE` (M 36 / 42) was timed on `kw2`, not on `kw`. Round 3's own re-measure (outside AKLR, its gate, against
SGLang 1.0 nightly's pair): 2.04x / 2.03x; the ported kernel is not measured, and without `kw2` it is not the kernel
round 3 timed.

**Coverage fix (rows 84 / 144 / 180).** The combined validation on MI355X (`aklr validate`, 3 trials per workload)
demoted three workloads as `numeric_mismatch`; the c320 run on the 0.5.23 image then logged them `inaccurate` and
served the other 18 rows 6..240:

| n_tokens | output outside its bound | violation fraction | peak / bound |
|---|---|---|---|
| 84 | `y` (trial 1) | 2.33e-06 (1 element) | 1.05 |
| 144 | `pre_out`, `post_out` (trial 0) | 0.00174 each (1 of 576) | 1.63 / 1.18 |
| 180 | `y` (trial 0) | 1.09e-06 (1 element) | 2.32 |

The bench seeds its inputs per workload, so the same rows fail on every run. What the three share: launch 1
compiles with FMA contraction there (K-split at M 49..84, persist (4, 1, 1) at M 97..192, persist2 at 240; its own
comment: the hc_post chain and the y fold become `v_fma`); all 9 M without it passed (6..48, 96), 3 of the 12 with it
failed.
`ROW_XCD` is not it: a bijection of K2's rows (bitwise), and M 84 is not in its set. A CPU emulation (not committed)
of the contracted hc_post chain on N(0, 1) inputs gives 1-ulp `residual_out` flips at ~3.9e-5 per element and `y`
outside its bound at ~8e-8 per element (one in 12.9 M), about the two `y` failures the validation saw; the same
emulation with the two-term bf16 split of `hc_fn` does not reach 1.63x on pre / post (max 0.99x), so the M 144
mechanism is not established. Change: `_HC_BOUNDARY_NO_FMA_M = (84, 144, 180)` compiles launch 1 unfused at these
three M (unfused, the hc_post chain and the y fold round as the reference does). Whether this clears them, and what
it costs (the contraction was worth 0.06-0.10 us there), needs the next validation run; if a row still fails,
dispatch keeps it on SGLang as now. Rows past 240 (captured at graph bs > 40, `no_workload`, rarely replayed at
c320) are not added: the kernel has no measurement there.

**Still unverified on GPU**: every kernel result of c422fca7 (accuracy and speedup at all 21 workloads, Triton 3.8.0
compiling round 3's Gluon / `llvm_fn_attrs` paths), the three unfused M, and e2e. CPU checks on ddc56a8e below.


## Why

At DeepSeek-V4.1-Flash decode on SGLang (HIP), every sublayer boundary is two launches: `hc_boundary_fused_deferred`
(the pending hc_post of the sublayer output onto the 4 residual copies, the collapse by the previous pre, the split-K
mixing partials) and `rmsnorm_with_sinkhorn` on its `y` (the partials' reduce + 20-iteration sinkhorn hosted in the
RMSNorm + MXFP8 quantization launch). At verify rows (6 x graph batch) both launches are latency-bound: the norm
launch re-reads `y` for its sum of squares, and the sinkhorn row waits on partials that the first launch wrote to
another XCD's L2. AKLR routes the first launch (`_hc_boundary_partials`, `deepseek_v4_hc_boundary*@1.0`) and the
sinkhorn from 4096 rows, but at decode rows the pair stays split as SGLang splits it. This PR adds the pair as one op,
so a kernel can choose how the statistics travel between its two launches.

## Scope

- **New contract `deepseek_v4_hc_boundary_norm_mxfp8@1.0`** (package `aklr/plugins/sglang/models/deepseek_v4_hc_boundary_norm/`)
  with a reference, a baseline and one Triton schema: inputs `x, residual, post, comb, pre_prev, hc_fn, hc_scale,
  hc_base, norm_weight, rms_eps, norm_eps`, attr `sinkhorn_iters` (20); outputs `residual_out, y, pre_out, post_out,
  comb_out, x_fp8, x_scale, norm`. `hc_eps` is DeepSeek-V4's 1e-6, stated in the contract (as `hc_mult` 4 and
  `n_mix` 24 are), since a float32 `values` pin of 1e-6 cannot be stored normalized.
- **Routes (SGLang 0.5.23)**:
  - new: `sglang.kernels.ops.layernorm.mhc_boundary_hip.hc_boundary_fused_deferred` (target def
    `mhc_boundary_hip.py:713`; called at `srt/models/deepseek_common/amd/deepseek_v4_fused_mhc.py:483`, reached from
    `deepseek_v4_platform_stage.py:654,682,709`). With a pending post and a collapse, on DeepSeek-V4's constants
    (`hc_mult` 4, 20 iterations, `hc_eps` 1e-6), not under deterministic inference, it launches nothing: it returns
    SGLang's `residual_out` / `y` buffers unwritten and a `PendingBoundary` (a `HcCoefficients` subclass) holding the
    call. Otherwise `out_of_contract`, SGLang's own call.
  - extended (one route a target): `deepseek_v4_hc_sinkhorn`'s `around` route on `rmsnorm_with_sinkhorn` (target def
    `mhc_boundary_hip.py:387`; calls at `deepseek_v4_gfx95_dense.py:138,169,175`). For a pending boundary whose `y`
    is the norm's input, with `emit_fp8` and `fake_quant`, it asks the new op with the boundary's buffers and the
    norm's weight and eps; the op's result is returned as SGLang returns it (`Mxfp8Activation(q, scale), norm`) and
    the coefficients are marked materialized with the op's `pre / post / comb`. Where the op does not run (another
    norm form, another tensor, `no_workload`, `not_warmed`, ...), the boundary is launched by SGLang first
    (`PendingBoundary.flush`: SGLang's `_hc_boundary_partials` into the same buffers, so main's boundary schemas
    still serve it) and the route continues as on main. Any other reader of the coefficients (`pre` / `post` /
    `comb`, `materialize()`) flushes the same way.
- **Kernel** (`impls/triton/deepseek_v4_hc_boundary_norm_mxfp8_hc_mult4_hidden_size5120_n_mix24/c422fca7236c2788.json`,
  Triton + Gluon, `boundary.py` + `kernel.py`), from KernelForge (DeepSeek-V4.1 decode campaign, round 3 HEAD 3391e7d; see above). Two
  launches. Launch 1 is SGLang's `_hc_boundary_partials` with row-count routes added: a 4-wave Gluon kernel (one copy
  per wave) at small M, Gluon K-split / persist kernels with `hc_fn` moved to LDS behind the activation loads, 64-row +
  16-row tail blocks, the Triton kernel past them; it also writes the per-slice sums of squares of bf16(`y`), and the
  partials as 32-float lines where that layout is routed. Launch 2: one program per row for the reduce + sinkhorn
  (all partial loads issued before the first reduce; the sinkhorn after its first row normalisation one inline-asm
  DPP chain), then one program per [16, 64] / [16, 128] norm tile whose rstd comes from the slice sums, so `y` is read
  once; XCD-grouped tile and row orders. 21 workloads: `n_tokens` = 6 x graph bs for bs 1-8, 10-32 step 2, 40
  (SGLang 0.5.23's speculative-decoding capture list, `arg_groups/cuda_graph_hook.py:518-524`), i.e. 6..240 rows;
  `rms_eps = norm_eps = 1e-20` (float32-normalized) as DeepSeek-V4.1-Flash passes them.
- **Tests**: `tests/plugins/sglang/cases.py` gets the contract's small Point; `tests/plugins/sglang/models/test_hc_boundary_norm_routes.py`
  tests the route logic on stand-ins of SGLang 0.5.23 (hold, flush into the handed-out buffers, op served, op declined /
  other norm forms / other tensor).

## Tradeoffs

- The boundary route defers SGLang's launch to the norm call. Correct only if nothing reads `residual_out` / `y`
  between `hc_boundary_fused_deferred` and the next `rmsnorm_with_sinkhorn` / coefficient access. On SGLang 0.5.23
  (`deepseek_v4_platform_stage.py:603-760`, `deepseek_v4_hip.py:205-227`, `deepseek_v4_gfx95_dense.py:126-178`) every
  path from the boundary reaches the norm or a coefficient access first; a reader that does neither would see unwritten
  memory. Read from the source, not yet run on GPU.
- Launch 1's mixing dot runs on a two-term bf16 split of `hc_fn` (SGLang 0.5.23: fp32 `ieee` dot; main's
  `deepseek_v4_hc_boundary@1.0` schemas: a three-term exact split). The coefficients' bound (1e-3 abs / rel against
  the float64 reference) is set for that; whether it holds at every workload is for `aklr validate` (not run).
- `residual_out`'s bound is `y`'s bf16 bound (1e-2), not `deepseek_v4_hc_boundary_post@1.0`'s 0: some launch-1
  routes compile with fp contraction enabled (`enable_fp_fusion`), which may change the post's bits. Not measured.
- Where this op serves, main's `deepseek_v4_hc_boundary_post@1.0` schemas no longer do (the boundary is part of
  this op). The e2e ops-off column therefore runs main's boundary schemas + SGLang's norm, which is the bar.

## Verification

**Environment (CPU checks)**: head `ddc56a8ee` (first round `753e54610`), base `61fb0fce4` (AMD-AGI/AKLR main, #500); Python 3.12, torch
2.15.0+cpu, `requirements.txt` (ruff 0.15.12, pydantic 2.13.4), flydsl from PyPI; no GPU, no SGLang installed.
SGLang source read at `297e54fd` (v0.5.23, the stack image's) for call sites and route signatures.
**Gate overrides**: none.

### Contracts

```text
$ python -m aklr export check
rc=0
$ python -m aklr validate --base upstream/main --validators audit
audit: checking 1 schemas
audit: passed, findings: 0
```

Workload provenance: NOT an `AKLR_EXPORT=1` run. The row counts are SGLang 0.5.23's speculative capture list
(`generate_decode_cuda_graph_batch_sizes`) x 6 verify tokens (DSpark block 5 + 1), bs <= 40; the eps values are
DeepSeek-V4.1-Flash's `rms_norm_eps` 1e-20 (`monokernels/deepseek_v41/__init__.py:27`) and the norms' eps 1e-20
as captured on our SGLang 1.0 nightly D engine. Draft-model mHC does not take this path (its stages use
`mhc.combine` / `mix_stats` / `hc_post`). An `AKLR_EXPORT` run on the 0.5.23 recipe should replace this list
(Not run).

### Declarations

| contract | reference states | baseline calls | upstream @ commit |
|---|---|---|---|
| `deepseek_v4_hc_boundary_norm_mxfp8@1.0` (new) | the post's multiplies and adds float32 in order, rounded to bf16 (as `deepseek_v4_hc_boundary_post@1.0`'s reference); the collapse float32 in copy order, bf16; `mix`, `sq`, `r`, `pre / post / comb` and the norm's rstd float64 (as `deepseek_v4_hc_sinkhorn@1.0`'s reference with `k = hc_mult * hidden_size`, `hc_eps` 1e-6), coefficients rounded once to float32; `norm` rounded to bf16, then the per-32 fp8 e4m3 + ue8m0 quantization of that bf16 norm (as `deepseek_v4_wo_a_mxfp8@1.0`'s) | `hc_boundary_fused_deferred(x, residual, post, comb, pre_prev, hc_fn, hc_scale, hc_base, 4, iters, rms_eps, 1e-6)` then `rmsnorm_with_sinkhorn(y, norm_weight, norm_eps, coefficients, emit_fp8=True)`: the pair SGLang runs at such a boundary | SGLang 0.5.23 @ `297e54fd` |

CPU cross-check of the reference (`scripts/check_reference.py`, not committed): at the small Point and at
6 x 5120, `residual_out` / `y` equal `deepseek_v4_hc_boundary_post@1.0`'s reference bit for bit, `pre / post / comb`
match `deepseek_v4_hc_sinkhorn@1.0`'s reference on those partials to <= 2.4e-7, and the dequantized `x_fp8` is
31.2-31.5 dB SQNR against an fp32 norm.

### Kernels

| contract | schema | measured | accuracy (bound) | bench verdict: against | ratio | speedup over SGLang (written back) |
|---|---|---|---|---|---|---|
| `deepseek_v4_hc_boundary_norm_mxfp8@1.0` | `.../c422fca7` (Triton + Gluon), 6-240 rows | not run | not run | SGLang 0.5.23 pair (baseline.py) | not run | not run |

302dc229 (round 2, head 753e5461) on MI355X in the combined validation (AKLR head c5d8d2ae, stack AITER): speedup 1.687-1.984 over the SGLang pair at the 18 passing workloads, M 84 / 144 / 180 `numeric_mismatch` (above). c422fca7: not run.

Prior evidence outside AKLR (not a substitute for `aklr validate`): KernelForge's sealed re-measure of the same kernel
(HEAD 9c51a1a) against SGLang 1.0.0.dev20261201's pair (same calls as this baseline), MI355X, CUDA-graph replay,
rotated cold weights, gate min SNR >= 25 dB over the outputs: 1.784x (min 1.640x) over rows 6-120, 1.756x (min
1.694x) over rows 132-240. That baseline file is the same Python as SGLang 0.5.23's except two imports and one env
gate (`SGLANG_HIP_MHC_BOUNDARY_WIDE_TILE`); the 0.5.23 image's Triton 3.8.0 was not the Forge image's (version not
recorded), so these ratios may not carry over.

### End to end

Not run (see Not run). Planned A/B: CI's `dsv41flash-fp4-tp4` recipe (SGLang 0.5.23 image, TP4, DSpark block 5),
concurrency 1, 2, 8, 16, 32, 40 (graph bs <= 40 holds the listed rows), this PR vs this PR with
`AKLR_DISABLE=deepseek_v4_hc_boundary_norm_mxfp8@1.0`, both with the schema's validation measurements
(`AKLR_MEASURED_DIR=<validate out>`), two sweeps each; bar >= 2% (`docs/acceptance_criteria.md`).

### Code

CPU, on ddc56a8e (and 753e5461 alike): `pytest tests` **1700 passed, 368 skipped** (no GPU, no SGLang: `test_hook`'s signature checks
skip). New `test_hc_boundary_norm_routes.py`: 7 passed. `pre-commit run --files <changed>`: all hooks pass
(including `tests-scope`, `tests-layout`). Route parameters checked by AST against SGLang's defs (the
`test_every_route_takes_its_targets_parameters` rule): `hc_boundary_fused_deferred` and `rmsnorm_with_sinkhorn`
match on 0.5.23 @ `297e54fd` (and on 1.0.0.dev20261201 @ `5d521f0d2a`). Kernel sources import under Triton 3.9.0
(CPU wheel; c422fca7's too, ruff F clean); nothing compiled.

## Not run

All need an MI355X node; commands as they would be run in `stack.json`'s SGLang image with its AITER:

```bash
# 0. stack
docker run ... lmsysorg/sglang:v0.5.23-rocm10-mi35x@sha256:cff45eca86da10fbe140f85df196ef241e932bbae8036afa45942e633c3ed6c5
AITER_USE_SYSTEM_TRITON=1 pip install "amd-aiter @ git+https://github.com/ROCm/aiter.git@a6c759b1fc700cbe856ebc57770c549ac010ea3b"
pip install -e .
# 1. kernel validation (accuracy + speedup vs baseline.py, written back to the schema)
python -m aklr validate --base origin/main --validators audit,bench --out /tmp/aklr_val \
  aklr/plugins/sglang/models/deepseek_v4_hc_boundary_norm/impls/triton/*/*.json
# 2. sglang-test equivalent (route signatures against the installed SGLang, plugin tests)
pytest tests/plugins/sglang
python -m aklr validate --under aklr/plugins/sglang --validators audit,bench
# 3. workloads from the model: AKLR_EXPORT run, then compare with the committed list
AKLR_EXPORT=1 AKLR_EXPORT_DIR=/tmp/aklr_export AKLR_SGLANG_PLUGIN=1 SGLANG_PLUGINS=aklr sglang serve <recipe> ...
python -m aklr export --to /tmp/aklr_export_schemas --language triton
# 4. routes fire: expect result=served for deepseek_v4_hc_boundary_norm_mxfp8 at 6..240 rows
AKLR_TRACE=all AKLR_SGLANG_PLUGIN=1 SGLANG_PLUGINS=aklr sglang serve <recipe> ...
# 5. e2e A/B (ops on vs off), recipe benchmarks/perf/e2e_perf dsv41flash-fp4-tp4, C in 1 2 8 16 32 40
AKLR_MEASURED_DIR=/tmp/aklr_val/<measured schemas> AKLR_SGLANG_PLUGIN=1 SGLANG_PLUGINS=aklr sglang serve <recipe> ...
AKLR_DISABLE=deepseek_v4_hc_boundary_norm_mxfp8@1.0 AKLR_MEASURED_DIR=... sglang serve <recipe> ...
python3 -m infx.bench_serving.benchmark_serving ... --max-concurrency $C   # as #469's client
# 6. accuracy: GSM8K 5-shot (infx/evals/gsm8k.yaml) with the op on, no SGLANG_SIMULATE_ACC_*
```

- Which boundaries take the op on the 0.5.23 recipe is not known: the attention-side norm emits MXFP8 only where
  `wqkv_a` takes native MXFP8 (`_wqkv_a_native_consumer`), the FFN norm only under `SGLANG_HIP_FFN_NORM_MXFP8`;
  elsewhere every boundary flushes to SGLang (correct, no gain). Step 4 answers it.
- Whether Triton 3.8.0 (the 0.5.23 image) compiles the Gluon launch-1 kernels: not checked.
- The KernelForge knowledge patch for the kernel optimization book is not included.
- SGLang 1.0 nightly: the routes are declared for `0.5.23` only.

## Risk

Affects: DeepSeek-V4 / V4.1 on SGLang 0.5.23 with AKLR on, every mHC boundary that has a pending post and a collapse
(on our SGLang 1.0 nightly D engine 74 of the 80 boundaries of a verify step; not counted on 0.5.23); served only at
the 21 listed row counts whose norm emits MXFP8; elsewhere the boundary is launched by SGLang (through main's
boundary route) at the norm call instead of at the boundary call.

If wrong: wrong tokens (a coefficient, norm or residual off; or a reader of the deferred buffers the source read
missed), which validation's accuracy check, the route trace and GSM8K would show; or a slower step, which the e2e
rows bound.

Undo: `AKLR_DISABLE=deepseek_v4_hc_boundary_norm_mxfp8@1.0` turns the op off (the boundary route still defers and
flushes); `git revert` removes the deferral. No schema or measurement version changes.
