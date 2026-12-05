feat(sglang): DeepSeek-V4.1-Flash's MoE experts at EP4 through fused_moe@1.0 on SGLang 0.5.23

> **Draft.** The route extension, the Points, their unit tests and the kernel are in. The kernel is a port of a
> KernelForge result on SGLang 1.0 / AITER `581579ab` to this repository's FlyDSL kernel ABI. `091875f20`'s kernel
> has since been validated on MI355X in the 0.5.23 image by us (not CI): accurate at all 21 Points, but **19 of the
> 21 rows are below the 1.05 entry bar**, so dispatch serves only 24 and 528 rows and this PR may not clear its
> end-to-end bar (see **Since `091875f20`**). The round-3 change in `95d358ca2` is compiled only.

## Since `091875f20`

Head `95d358ca2` (one commit on top of `091875f20`, no rebase).

- **Round-3 kernel.** KernelForge's third round on this op (`43cfc93`, over round 2's `97b6aa9`, the source of
  `091875f20`) kept one change: stage 2 at 528 rows (bucket 512's bm32 / bk256 tile) runs N tile 512 instead of
  256, half the N tiles and half the A reads per M-block. Ported as `_G2_BN512_ROWS` in `kernel.py`; every other
  row's plan, and so every other row's kernel, is unchanged. KernelForge's evidence (SGLang 1.0 / AITER `581579ab`,
  cold rotated weights, graph replay, interleaved pairs): 528 rows 0.3-1.7 us faster in 6 of 6 pairs; it lost at
  168, 192 and 432 and tied at 336, so only 528 switches. Its round-3 suite geomean is 1.15x over 1-20 and 1.15x
  over 20-40 requests a rank (round 2: 1.156x / 1.140x). The schema is now `.../b542b8c7ce1bca06.json` (kernel
  sources changed, workloads unchanged). Compile-only (CPU, gfx950): the new `gemm2_a4w4_port` bm32 / bn512 /
  bk256 kernel builds at 528 rows on FlyDSL 0.4.2 and 0.4.0; the 528-row stage-1 code object is byte-identical to
  `091875f20`'s (0.4.2). Not run on a GPU.
- **GPU validation of `091875f20`** (our MI355X node, not CI; a local merge of this PR with the other four
  DeepSeek-V4.1-Flash decode PRs over main `43c6b8b4`, in the 0.5.23 image, AITER = `stack.json`'s, FlyDSL 0.5.0,
  torch 2.11.0+rocm10.0.0; `aklr validate --validators audit,bench`, 3 trials, protocol `79641a0229d579ec`, Hard
  Entry 1.05): accuracy passed at all 21 Points. Speedup over `FusedMoeBaseline`: **1.125** at 24 rows and
  **1.071** at 528 (passed); 1.019-1.045 at the 13 rows 48-480, 1.011 at 720, and 0.967-0.982 at 576, 624, 672, 768
  and 960 (`not_faster`, demoted). The round-3 change touches only 528, which already passed; the 19 demoted rows
  run the same kernels as before.
- **Serving coverage on 0.5.23** (the decode engine of a 2P1D deployment, TP4, DP attention 4, EP4, DSpark block 5,
  concurrency 320, `AKLR_TRACE=all`, the same five-PR merge): the EP4 call reached `fused_moe@1.0` at exactly the 21
  schema rows (24-960), so the trace confirms the hand-derived Points (4 DP ranks x 6 verify rows x graph bucket).
  Dispatch served 24 and 528 and declined the other 19 as `not_qualified`. Thirty more captured rows, 1056-6144
  (graph buckets above 40 requests a rank), are `no_workload` and stay on SGLang; running requests a rank stayed
  <= 40 in 97% of that run's decode steps. The workloads are kept as they are: no rows added, none dropped.
- **End to end**: in that run, all five PRs' ops on against off: +1.7% tok/s/GPU, TPOT p50 9.74 -> 9.20 ms, one
  run each (an off-vs-main pair differed by 1.0%, so the spread is about that size; not measured further).
  `fused_moe@1.0`'s share is not isolated. This PR's own bar (>= 2%, `AKLR_DISABLE=fused_moe@1.0` against on) is
  not measured; with 2 of 21 rows served it may not clear it.
- **Still unverified on a GPU**: the 528-row kernel of `95d358ca2` (accuracy, speedup), CI (`ci:gpu`), this PR's
  op alone end to end, GSM8K, and an `AKLR_EXPORT=1` export.

## Why

DeepSeek-V4.1-Flash served with expert parallelism (TP4, DP attention 4, EP4, DSpark block 5: the decode side of a
prefill/decode deployment) spends the largest share of a decode step in its routed experts: 35.9% of the step's
kernel time at 32 requests a rank (128k context, MI355X; measured on SGLang 1.0.0.dev20261201, not on 0.5.23).
AKLR does not reach that call today: `dsv4_moe_experts_route` declines every call that carries SGLang's
`expert_mask`, and the AITER provider's `fused_moe@1.0` is reached only through `aiter.plugin`, which the SGLang
image's AITER does not have. So the EP4 experts run on AITER alone at every row count.

## Scope

- **`layers/moe_topk/dsv4_moe_experts_route.py`**: the route also takes the expert-parallel call of
  `AiterRunnerCore.run` for DeepSeek-V4.1-Flash at EP4: hidden 5120, 96 local of 384 routed experts, top 6, an
  `int32` expert mask over the 384, everything else as the rank-local call it already takes (MXFP4 experts with
  interleaved gate/up, clamped SwiGLU 10, bf16 tokens aiter quantizes to MXFP8, no bias, no dispatcher scale, no
  arena output). SGLang 0.5.23 does not fuse the shared expert under expert parallelism
  (`DeepseekV4ForCausalLM.shared_experts_fusion_disable_reason`, `deepseek_v4.py:4876-4882`), so the call holds the
  routed experts alone. The mask goes to `fused_moe@1.0` as its `expert_mask`. Rank-local calls are unchanged;
  other EP sizes, DSpark's draft experts under EP (32 of 128, top 3), MORI's EP fields (`num_local_tokens`,
  a dispatcher's `a1_scale`) and the rest stay on SGLang.
- **New `fused_moe@1.0` schema** (`fused_moe_interleave_has_expert_mask_has_swiglu_limit_gate_up_interleaved_model_dim5120_n_experts96_topk6_inter_dim2304_global_experts384/b542b8c7ce1bca06.json`)
  with its FlyDSL kernel, at the 21 decode row counts of 1 to 40 requests a rank: SGLang 0.5.23's decode
  graph buckets under speculative decoding up to 40 (1-8, 10-32 by 2, 40; `cuda_graph_hook.py:518-525`) x 6 DSpark
  verify rows x 4 DP-attention ranks, each rank padded to the bucket: 24, 48, ..., 192, 240, 288, ..., 768, 960.
- **Kernel** (`kernel.py::run`, `requires: {"flydsl": ">=0.4.0"}`, no AITER import): KernelForge's DeepSeek-V4.1
  EP4 A8W4 decode path in three FlyDSL launches: a prologue (routing sort in LDS, `out` zeroing and the MXFP8
  activation quant by token in one launch, `compile_dsv41_sort_zero`); stage 1 with per-row tiles (t32x64 k-split 2
  at 24-48 rows, t32x128 3 waves at 72-528, t64x256 / t64x128 at 576-960) reading A scales by token, an
  XCD-padded grid, a per-M-block w1 cache policy and a uniform w1 descriptor; stage 2 (AITER's `gemm2_a4w4_port`)
  with an XCD-chunked tile order, per-row BN/BK and, on five rows, a neighbour-aware w2 cache policy
  (`mxfp4_moe_gemm2_bpol`). `kernel.py` holds the per-row plan: the AITER `fused_moe` dispatch of the KernelForge
  tree for these rows (its tuned rows of `dsv41_fp8fp4_tuned_fmoe.csv` with the KernelForge overrides), written as
  tables, and the launch sequence of `fused_moe_2stages` for them. The other 17 sources are AITER `581579ab` FlyDSL
  modules (the three KernelForge edited as KernelForge left them) vendored beside it with relative imports, as
  `fused_moe_interleave_..._model_dim4096_n_experts32_..._global_experts256/bf632f3d14712f5c.json` does, plus
  `aiter_stubs.py` for the four AITER names they read. Edits to them for the source audit (SA1, SA3), each
  checked to leave every compiled code object byte-identical (see **Kernels**): the unused stage-2 builder of
  `mixed_moe_gemm_2stage_common.py` and the unused body of `mxfp4_gemm2.py` dropped; stage 1's per-iteration state,
  rebound with `nonlocal`, held in one namespace; a `global` flag in `kernels_common.py` a dict entry; one
  `ndarray.tolist()` in `tensor_shim.py` a comprehension. AITER's environment switches the copied modules read
  (`MXFP4_G2_*`, `AITER_FLYDSL_KERNARG_PRELOAD*`, `AITER_FLYDSL_MOE_EXPERT_SCHEDULING_MODE`) are left as AITER reads
  them; KernelForge ran with their defaults.
- **Tests**: `tests/plugins/sglang/layers/moe_topk/test_dsv4_moe_experts_route.py`, the route on stand-ins of
  SGLang 0.5.23's aiter runner (no GPU): the EP4 call reaches the op with the mask, the rank-local call without one,
  six other calls stay on SGLang.
- No contract, reference or baseline change; no benchmark configuration change.

Test seams (`aklr:tdd`): the route's public target as `hook.routes()` declares it, called with SGLang-shaped
inputs; the op replaced by a recorder. Catches which calls are taken and what the op receives; misses everything
the op and its kernel do (validation's to show).

## Tradeoffs

- The route now takes an expert-parallel call. Until CI writes the measurements of the new schema, dispatch serves
  none of its Points and every such call falls back to SGLang inside the route (`fallback_reason`).
- The kernel reads `w1`, `w2` and their scales in the layout AITER `581579ab`'s `fused_moe` reads (the KernelForge
  incumbent), which is the layout this contract's `gate_up_interleaved` variant names; that SGLang 0.5.23 hands this
  layout at EP4 is read from the code (the route's rank-local call already relies on it), not run.
- 528 rows run bucket 512's tiles and 24 rows bucket 64's, as the KernelForge dispatch does; rows the schema does not
  list stay on SGLang.
- The Points assume each DP rank pads its verify rows to the graph bucket before the expert-parallel gather
  (rows = 4 x 6 x bucket). That is what SGLang 1.0.0.dev20261201 does on our deployment (measured there); on 0.5.23
  the decode engine's `AKLR_TRACE=all` log shows the EP4 call at exactly these 21 rows (see **Since `091875f20`**);
  no `AKLR_EXPORT=1` export has run.
- Stage 2 sums each token's routes with bf16 atomics (as AITER's incumbent does), so results are bounded, not
  bitwise; the contract's `MOE_MXFP4_SNR` bound applies.

## Verification

**Environment**: head `95d358ca2` (route `82bbe0408` + kernel `091875f20` + round-3 `95d358ca2`), base
`61fb0fce4` (main, 2026-12-04); CPU
only (Python 3.12, torch 2.15.0+cpu; FlyDSL 0.4.2 and, in a second environment, 0.4.0, both compile-only; no
SGLang, no AITER). Target image for the GPU steps:
`lmsysorg/sglang:v0.5.23-rocm10-mi35x@sha256:cff45eca86da10fbe140f85df196ef241e932bbae8036afa45942e633c3ed6c5`
(SGLang 0.5.23 at `297e54fd`, the image's AITER `285579b6`; `stack.json` AITER `a6c759b1` for `aiter-test`).
**Gate overrides**: none.

### Contracts

```text
$ python -m aklr export check
rc=0
```

Workloads: hand-derived (see Tradeoffs) from SGLang 0.5.23's decode capture list and the deployment (TP4, DP
attention 4, EP4 with the standard dispatcher, DSpark block 5, `max(B/rank) = 40`); to be replaced by the
`AKLR_EXPORT=1` export of that server before review. The 0.5.23 decode engine's trace shows the EP4 call at
exactly these 21 rows (see **Since `091875f20`**).

### Declarations

None changed. The schema is `fused_moe@1.0`'s: reference `FusedMoeReference` (unrounded bf16 activations under
`gate_mode = interleave`), baseline `FusedMoeBaseline` = AITER's `fused_moe` with `AITER_BF16_FP8_MOE_BOUND=0`
(MXFP8 activations at every row count), the call SGLang 0.5.23's `AiterRunnerCore.run` makes
(`moe_runner/aiter.py:316-336`) with `expert_mask = dispatcher.expert_mask_gpu` (`mxfp4.py:1788`). AITER
`285579b6` (the image's) carries the same tuned rows for this shape as `581579ab` (`dsv41_fp8_tuned_fmoe.csv`).

### Kernels

```text
$ python -m aklr validate --validators audit --base upstream/main <the schema>
audit: passed, findings: 0
```

`bench` (accuracy, speedup): `091875f20`'s kernel on MI355X, not CI, in **Since `091875f20`**; `95d358ca2`'s
528-row change not run. KernelForge evidence for this kernel (not `aklr validate`; the
production AITER `fused_moe` on SGLang 1.0.0.dev20261201 / AITER `581579ab` as the incumbent, cold rotated
weights, CUDA-graph replay, MI355X): geomean speedup **1.156x** over 1-20 requests a rank and **1.140x** over
20-40, every case correct at the 30 dB SNR gate (round 3: 1.15x / 1.15x). Against this contract's baseline in the
0.5.23 image `aklr validate` measured 1.019-1.125 at 16 rows and 0.967-0.982 at 5 (above).

Compile-only (`COMPILE_ONLY=1 ARCH=gfx950`, CPU placeholder tensors, `torch.cuda.current_stream` stubbed in the
harness): `run` built every launch at all 21 Points on FlyDSL 0.4.2 and on 0.4.0 (39 gfx950 code objects: the
prologue at each of the 21 rows, 6 stage-1 and 12 stage-2 kernels). The code objects built from the audited sources
are byte-identical to those built from the unedited vendored modules (sha256 of each `gpu.binary`, 0.4.2). This
shows the kernel compiles and that the audit edits change no kernel; it shows nothing about results or speed.
`95d358ca2`: 528 rows rebuilt on 0.4.2 and 0.4.0 (stage 2 now bm32 / bn512 / bk256; stage 1 byte-identical);
`aklr validate --validators audit --base upstream/main` on `b542b8c7ce1bca06.json`: passed, findings 0.

### End to end

This PR's op alone: not run (see below; the five-PR on/off pair is in **Since `091875f20`**). The bar for this
route ("handles more cases") is >= 2% with
`AKLR_DISABLE=fused_moe@1.0` (ops off) against on, all else equal.

### Code

`pytest tests/plugins/aiter tests/plugins/sglang tests/core` (CPU, FlyDSL 0.4.2 installed): **1198 passed, 343
skipped**. The new route test went red on main's route (the
EP4 call declined) before the change and green after. `pre-commit run` on the changed files: all hooks passed
(ruff check/format, tests layout, tests scope, book lint); on the kernel commit's schema file: all hooks passed
(it is 494 KiB, under `check-added-large-files`' 500). At `95d358ca2` (CPU, FlyDSL 0.4.2): `python -m aklr export
check` rc=0; the same pytest run 1198 passed, 343 skipped; `pre-commit run` on the renamed schema: all hooks passed
(494 KiB). CI: not run (needs `ci:gpu` from a maintainer).

## Not run

- **The kernel on a GPU** (`95d358ca2`; `091875f20` ran on our node, not in CI): accuracy against
  `FusedMoeReference` and speedup against `FusedMoeBaseline` at the 21 Points, in CI; `95d358ca2`'s 528-row
  kernel has only been compiled. On MI355X:

  ```bash
  # in lmsysorg/sglang:v0.5.23-rocm10-mi35x@sha256:cff45eca86da10fbe140f85df196ef241e932bbae8036afa45942e633c3ed6c5
  pip install -e . --no-deps
  python -m aklr validate --base origin/main --validators audit,bench --num-trials 3 \
    aklr/plugins/aiter/provider/fused_moe/impls/flydsl/fused_moe_interleave_has_expert_mask_has_swiglu_limit_gate_up_interleaved_model_dim5120_n_experts96_topk6_inter_dim2304_global_experts384/*.json
  # aiter-test's environment: stack.json's AITER over the image
  AITER_USE_SYSTEM_TRITON=1 pip install "amd-aiter @ git+https://github.com/ROCm/aiter.git@a6c759b1fc700cbe856ebc57770c549ac010ea3b"
  python -m aklr validate --base origin/main --under aklr/plugins/aiter --validators audit,bench
  ```

- **`sglang-test`** in the image above: `python -m pytest tests/plugins/sglang` (incl. `test_hook.py`, which checks
  the route's parameters against the installed 0.5.23) and `python -m aklr validate --under aklr/plugins/sglang`.
- **Points export** on 0.5.23 (replaces the hand-derived 21 rows):

  ```bash
  AKLR_EXPORT=1 AKLR_EXPORT_DIR=/abs/aklr_export AKLR_SGLANG_PLUGIN=1 SGLANG_PLUGINS=aklr <server below>
  # drive 1..40 requests a rank, then
  python -m aklr export --from /abs/aklr_export --to /abs/aklr_export --language flydsl
  ```

- **End to end** (>= 2%, ops off vs on, same head, means of two sweeps), DeepSeek-V4.1-Flash at TP4, DP attention 4,
  EP4, DSpark block 5 on SGLang 0.5.23, concurrency 16, 64, 128 and 160 (1-40 requests a rank), 8k in / 1k out:

  ```bash
  # on: AKLR_DISABLE=0 AKLR_SGLANG_PLUGIN=1 AKLR_AITER_PLUGIN=1; ops off adds AKLR_DISABLE=fused_moe@1.0
  SGLANG_PLUGINS=aklr AKLR_TRACE=all HF_HUB_OFFLINE=1 \
  sglang serve --trust-remote-code --model-path <DeepSeek-V4.1-Flash> \
    --served-model-name deepseek-ai/DeepSeek-V4.1-Flash --tp 4 --enable-dp-attention --dp-size 4 --ep-size 4 \
    --speculative-algorithm DSPARK --speculative-dspark-block-size 5 --fp8-gemm-backend aiter \
    --cuda-graph-max-bs-decode 40 --max-running-requests 160 --mem-fraction-static 0.85 \
    --host 127.0.0.1 --port 30000
  # client, C in 16 64 128 160
  python3 -m infx.bench_serving.benchmark_serving --backend vllm --base-url http://127.0.0.1:30000 \
    --model deepseek-ai/DeepSeek-V4.1-Flash --tokenizer <DeepSeek-V4.1-Flash> --trust-remote-code \
    --dataset-name random --random-input-len 8192 --random-output-len 1024 --random-range-ratio 1.0 \
    --seed $C --num-prompts $(( 10 * C > 300 ? 10 * C : 300 )) --max-concurrency $C --request-rate inf \
    --ignore-eos --num-warmups $((2 * C)) --percentile-metrics ttft,tpot,itl,e2el
  ```

  The server flags are this PR's reading of the deployment on 0.5.23 and are not yet run there;
  `AKLR_TRACE=all` should show `result=served` for `fused_moe@1.0` at the listed rows once the kernel is measured.
- **Accuracy**: GSM8K 5-shot (InferenceX `infx/evals/gsm8k.yaml`) on the EP4 server, this PR vs main.
- Rows above 960 (prefill on a colocated server, larger buckets), EP sizes other than 4, the DSpark draft's
  experts and SGLang 1.0: not served by this PR.

## Risk

Affects: DeepSeek-V4.1-Flash on SGLang 0.5.23 with AKLR on, served with expert parallelism over four ranks through
SGLang's standard dispatcher, at the 21 decode row counts once their kernel is measured. In this revision no call
changes outcome until CI has measured the schema's Points; after that, the EP4 decode calls at those rows run
this kernel where its measured speedup clears `AKLR_MIN_SPEEDUP`.

If wrong: wrong tokens from the kernel (validation's accuracy check and GSM8K would show it; accuracy passed at the
21 Points for `091875f20` on our node, not yet for `95d358ca2`'s 528-row kernel; GSM8K has not run); a call the route
should not take (another model or EP size) is excluded by the shape, mask and field checks the unit tests cover.

Undo: `AKLR_DSV4_MOE_EXPERTS=0` (the whole route) or `AKLR_DISABLE=fused_moe@1.0`; otherwise `git revert`. No
schema or measurement version change.
