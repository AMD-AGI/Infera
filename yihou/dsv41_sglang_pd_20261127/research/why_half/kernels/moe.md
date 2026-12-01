# Routed MoE: vLLM a4w4 vs SGLang a8w4 on DSv4.1-Flash prefill (MI355X), 2026-11-29

Tags: [FH] = I read the code line / trace / file named; [2H] = arithmetic, inference, or second-hand (incl. tuner-CSV
numbers, which are aiter's recorded timings, not our measurements). Constraints carried: HiCache ON, Mooncake KV; nothing
below touches KV transfer or MoRI. WebSearch was unavailable in this agent (org policy error), so upstream state is from the
local sglang clone (origin/main fetched 2026-11-20) only.

Scripts (new, this dir): `scripts/moeseq.py` (kernel sequence around each MoE call), `scripts/moe_layer_times.py`
(per-step mean us of stage1/stage2/quant/sort/gating). Outputs: `scripts/{sgl_tp0,vllm_dp1}_seq_full.txt`,
`scripts/{sgl_tp0,vllm_dp0,vllm_dp1}_moe_layers.txt`.

## 0. Summary
- vLLM P runs aiter `fused_moe` with `quant_dtype_a=fp4x2` + SEPARATED gate/up -> aiter routes the `flydsl_mxmoe_g1_a4w4_*`
  kernel names to the "MXFP4 a4w4 FlyDSL port" (`gemm1_a4w4_port_fp4_...` / `gemm2_a4w4_port_...`). MoE is tensor-parallel
  (TP2, inter 1152/rank, all 384 experts), no expert_mask. One fp4 input quant per layer; stage 1 emits fp4 for stage 2.
- SGLang P runs aiter `fused_moe` a8w4 (fp8 act, INTERLEAVE) under EP4 (96 local experts, inter 2304, M = 65,536 gathered
  rows). The token=32768 lookup tier has no tuned a8w4 row -> "2stage default" `mfma_moe1_..._bf16` + `mfma_moe2_...`, plus
  TWO separate fp8 quants per layer (input 210 us + intermediate 444 us), plus router GEMM/top-k on the gathered rows.
- Gap per full 16k step at matched load: ~+30 to +40 ms (GEMM +18..+26, quant +11, sort/gating +4, router on gathered rows
  +3, tail -2..-4) [2H, two estimation methods, section 3]. Measured unmatched: +57.
- Cheapest port: `SGLANG_USE_AITER_MOE_GU_ITLV=0` on the P leg probably already selects a4w4 in our image (loader shuffles
  SEPARATED, runner passes SEPARATED, aiter resolves Silu+SEPARATED -> fp4x2), using the tuned E=96 a4w4 rows
  (`flydsl_moe1_afp4_wfp4_*`, NOT the port, which refuses expert_mask). Unverified end to end; needs op bench + boot check.
- Exact vLLM kernels (port) cannot run under SGLang's EP4 in this aiter (raises NotImplementedError with expert_mask);
  using them would need MoE-TP in SGLang (a comm-topology change) and the tuner CSV says the TP4 shape is slower.

## 1. vLLM implementation
### 1.1 Selection path (code) [FH, vLLM 7a62ca0 at `dsv41_vllm_pd_20261119/source/vllm`]
- Env `VLLM_ROCM_USE_AITER_MOE_A4W4_DSV4=1` set on the P leg only (`debug/llying_fb00ff0/raw_pd1p1d-c704-r4-hipvmm-1124T2201_prefill.cmd`,
  plus `VLLM_ROCM_USE_AITER=1 VLLM_ROCM_USE_AITER_MOE=1 --moe-backend aiter`); D stays a8w4 because mono_decode refuses a4w4
  (`vllm/models/deepseek_v41/amd/mono_decode.py:318-319`).
- `vllm/envs.py:1414`; `FusedMoEConfig.__post_init__` `vllm/model_executor/layers/fused_moe/config.py:1449-1470`: only for
  model_type deepseek_v41(_text) (:1334), requires aiter `fused_moe(quant_dtype_a=...)` ("ROCm/aiter#5439+", probe
  `vllm/_aiter_ops.py:3012-3022`), sets `use_mxfp4_w4a4_dsv4=True`.
- Weight layout: `vllm/model_executor/layers/quantization/mxfp4.py:936` -> `fused_moe/oracle/mxfp4.py:1869-1900`
  `shuffle_weight/shuffle_scale(is_guinterleave=False)` (comment: "INTERLEAVE + fp4x2 has no tuned kernel and produces
  garbage output"); also sets `AITER_BF16_FP8_MOE_BOUND=0` (:1860, for the interleaved a8w4 path).
- Call: `fused_moe/experts/rocm_aiter_moe.py:342-352` returns `gate_mode_override=SEPARATED, q_dtype_a=fp4x2, bias1/2`;
  `_aiter_ops.py:389-412` passes `quant_dtype_a` + `swiglu_limit` into `aiter.fused_moe.fused_moe`.
- Prepare/finalize: MoE TP over the 2 DP ranks (AllGather + ReduceScatter, `all2all_backend="allgather_reducescatter"`);
  routing (`vllm::moe::topkGatingSoftplusSqrt<6,384,...>`) runs on LOCAL rows before the AG (trace order below); AG wire is
  bf16 because the aiter MXFP4 MoE declares `expects_unquantized_inputs = True` (llying `EXPERIMENT.zh-CN.md:803`) [FH doc].
- aiter in the vLLM image: image `infera-vllm-dsv41:054985cc1e03-nightly-9c1d45c2` (llying `EXPERIMENT.zh-CN.md:18`);
  base nightly-9c1d45c2 records `AITER_BRANCH: v0.1.29` (`dsv41_vllm_pd_20261119/research/colleagues/llying_20261120/.../00-pull-inspect/image.txt`)
  [FH]. Whether the kit replaced aiter on top: not checked (vLLM `docker/Dockerfile.rocm:612` has an "AITER nightly" replace step).
- aiter routing of a4w4 kernel names to the port [FH local aiter 5ce8f6218 `aiter/fused_moe.py:1969-1989`,
  `aiter/ops/flydsl/mxfp4_kname.py:84-87`; same structure in the SGLang image's aiter 285579b62 per grep
  `research/aiter_read/out1.txt` lines 1794-1828, 3952]: kernelName starting `flydsl_mxmoe_g` -> `_mxfp4_a4w4_stage1_fw` /
  `_mxfp4_a4w4_stage2_fw`, `fuse_quant="fp4"`, `output_aux=True` (adaptive sort emits m_indices/reverse_sorted).

### 1.2 Kernels and times (vLLM trace, `comm/vllm_traces/`, 2 ranks) [FH: `scripts/vllm_dp1_seq_full.txt`, `*_moe_layers.txt`]
Per full layer, DP1 step "execute_context_6(14712)" with peer DP0 at 6,957 tokens => gathered M ~21,669:
| kernel | us |
|---|---|
| router GEMM `Cijk_..._MT192x128x64` (local rows, counted as dense) | 79-83 |
| `vllm::moe::topkGatingSoftplusSqrt<6,384,4,8,64>` (local) | 51-56 |
| AG `ncclDevKernel_Generic_1` | 2,693 |
| `opus_moe_sorting` P0/P1/P23 + clear | 5+5+5+50-54 |
| `dynamic_per_group_scaled_quant<bf16, opus::fp4_t>` (input, once) | 68-70 |
| `mxfp4_moe_sort_kernel<256,32,24,32>` (scale sort) | 28-29 |
| `gemm1_a4w4_port_fp4_h5120_i1152_ne384_bm128_cached_sep_xcd2_es2` | 883-903 |
| `gemm2_a4w4_port_hmax8192_imax1152_bm128_bn128_bk128_atomic_bhoist_apf_spart4x2_bf16lds_v2_biasabi7` | 1,172-1,214 |
| RS | 2,709-2,729 |
No intermediate quant kernel: stage 1 writes fp4 (`_fp4` in the name, `fuse_quant="fp4"`).

Full-layer stage1+stage2 vs gathered M (pairing DP1 16k steps with the DP0 step at the same t0 in `comm/V_K5/k5.out`) [FH
times, 2H pairing]: M~16,384 (peer idle) 746+912 = 1,658 us; 19,132: 1,889; 21,669: 2,086; 27,420: 1,084+1,471 = 2,555.
Linear fit ~81 us per 1k gathered rows -> ~2.99 ms at M = 32,768 [2H, 20% beyond the measured range].
Cross-check with the tuner CSV shipped in the SGLang image's aiter, same shape (5120, 1152, E=384, topk 6, a4w4,
`flydsl_mxmoe_g1_a4w4_*` + `flydsl_moe2_layout_afp4_*`): 16384 -> 1,847 us, 32768 -> 3,253 us
(`research/aiter_read/out3.txt:221-224`) [2H numbers]. The engine port is ~8-10% under the CSV at equal M.
Per step (DP1 mean of 10 16k steps): MoE GEMM full 42.1 + tail 6.0, sort+gating 3.6, quant 1.5 ms (`comm/E_noncomm_gap.md` §1).

## 2. SGLang implementation
### 2.1 Selection path (code) [FH, image commit 6be0d75 at `debug/sglang_6be0d75/python/sglang/`]
- `srt/models/deepseek_v4.py:3270-3272`: `self.mlp.experts.fp8_activations = config.model_type == "deepseek_v41"` under
  `_use_aiter`. Still present on upstream origin/main 2026-11-20 (`deepseek_v4.py:3290`) [FH local clone].
- Weight load `srt/layers/quantization/fp8.py:2038-2167`: `gu_intv = SGLANG_USE_AITER_MOE_GU_ITLV` (default True,
  `srt/environ.py:1094`); pads inter to 128, `shuffle_scale(..., gu_intv, ...)`, `shuffle_weight(is_guinterleave=gu_intv)`.
- Runner `srt/layers/moe/moe_runner/aiter.py:228-247`: with swiglu_limit>0 on gfx95, gate_mode = INTERLEAVE if
  `gate_up_interleaved and GU_ITLV` else SEPARATED; :316-327 adds `quant_dtype_a=fp8` only when gate_mode is INTERLEAVE.
- aiter `resolve_activation_dtype` (285579b62, `aiter/fused_moe.py:999-1079`, text in `research/aiter_read/out2.txt:1-80`)
  [FH]: per_1x32 fp4 weights: Swiglu+SEPARATED -> bf16/fp4 by M; Swiglu or INTERLEAVE -> fp8 on gfx950 when
  M >= AITER_BF16_FP8_MOE_BOUND (256); else (Silu+SEPARATED) -> fp4x2. Our call logs act_type Silu
  (`research/aiter_moe_tuning.md` §1), so a8w4 here comes from INTERLEAVE.
- Gather: `srt/models/deepseek_common/moe_transport.py:174-187` gathers hidden (`dp_gather_replicate`) BEFORE the MoE, so the
  router GEMM + top-k run on all 65,536 gathered rows; the shared expert runs on local rows before the gather (:159-181) [FH].
- aiter lookup: M = 65,536 -> token tier 32768; no tuned a8w4 row for (5120, 2304, E=96, topk 6) at 32768 -> "2stage
  default" (`research/aiter_moe_tuning.md` §1-2) [FH that file].

### 2.2 Kernels and times (SGLang trace `traces_v3190/`, rank 0, step 2) [FH: `scripts/sgl_tp0_seq_full.txt`]
Per full layer (M = 65,536 gathered, EP4):
| kernel | us |
|---|---|
| AG | 3,159-3,338 |
| router GEMM `Cijk_Alik_Bljk_BBS_BH_Bias_..._MT384x128x64` on gathered rows [2H: identified by position, n=384 not checked] | 215-218 |
| `aiter::topk_gating_kernel_opt<bf16,bf16,384,true,0>` (gathered rows) | 76 |
| `opus_moe_sorting` clear/P0/P1/P23 (expert-mask variant `<...,16,true,false,true>`) | 6+6+10+176-179 |
| `dynamic_per_group_scaled_quant<bf16, fp8>` (input) | 210-212 |
| `mxfp4_moe_sort_kernel<256,32,24,32>` | 26-28 |
| `mfma_moe1_silu_mul_afp8_wfp4_bf16_t64x128x256_pm1_async_gui_v33` (writes bf16) | 2,365-2,722 |
| `dynamic_per_group_scaled_quant<bf16, fp8>` (intermediate) | 444 |
| `mxfp4_moe_sort_kernel<256,32,16,32>` | 20-23 |
| `mfma_moe2_afp8_wfp4_bf16_cshuffle_t64x128x256_vscale_fix3_fp4opt_v1_pm1_abuffer` | 1,549-1,780 |
| RS | 3,318-4,463 |
Per-step means over 7 steps (`scripts/sgl_tp0_moe_layers.txt`): stage1 2,586 us, stage2 1,690 us per full layer. Decoder
tail (bounded replay, 128-token tails): `mfma_moe1_..._fp8_t32x128x256_pm1_fp8q_sort_...` 118-138 us (quant+sort fused) +
`gemm2_a4w4_port_hmax8192_imax2304_bm32_nt_atomic_a8_...` 64-77 us, i.e. the port family's a8 stage 2 already runs in this
image. The "60 quant calls x 219 us" (E §2) = 20 x 210 (input) + 20 x 444 (intermediate) + 20 x ~5 (tail) [FH; resolves E's
open question on which tensors].
Per step: MoE GEMM full 85.5 + tail 4.3, sort+gating 7.2, quant 13.1 ms (E §1); + router GEMM ~4.3 ms.

## 3. Gap per 16k step, matched load
Matching rule [2H arithmetic]: per-rank routed FLOPs = 2 x rows x topk x (5120 x 2I_rank + I_rank x 5120) x experts-share.
vLLM TP2 at gathered M: M x 6 x 3 x 5120 x 1152 x 2; SGLang EP4: (65,536 x 6 / 4) x 3 x 5120 x 2304 x 2. Equal when vLLM
gathered M = 32,768 (both ranks at 16k), assuming uniform routing (E §2 notes EP4 imbalance is small). The profiled vLLM
steps had peer 0-11,036 tokens (mean 4.99k, COMM §2), so vLLM must be extrapolated.

| item, ms/step | SGLang | vLLM matched (A: per-layer fit) | vLLM matched (B: COMM K5 bucket fit) | gap |
|---|---|---|---|---|
| MoE GEMM full (20 layers) + tail | 85.5 + 4.3 | 59.8 + ~6-9 | 78.5 incl. sort/gating/tail | +18..+26 |
| MoE quant | 13.1 | ~2.2 (90 us x 32768/27420 x 20) | ~1.5-2 | +11 |
| sort + gating | 7.2 | ~3-4.5 | (in 78.5) | +3..+4 |
| router GEMM on gathered vs local rows | ~4.3 | ~1.1-1.6 (local 16k) | | +3 |
| **routed-MoE path total** | ~114 | ~73-79 | ~82 | **~+30 to +40** |
All vLLM-matched values [2H]; A extrapolates 27.4k -> 32.8k; B is COMM.md's linear fit outside its range.

Equal-work reference points from tuner CSVs in the SGLang image's aiter [2H numbers; `out3.txt`]:
- SGLang EP4 shape (5120, 2304, E=96, topk 6) at token 16384 = same work as our M=65,536 EP call:
  a4w4 2,469 us (`flydsl_moe1_afp4_wfp4_bf16_t64x128x256_w4_bnt0_xcd4_fp4` + `flydsl_moe2_layout_afp4_..._t64x256x128_atomic_sbm64`);
  a8w4 3,114 us (`flydsl_moe1_afp8_wfp4_bf16_t128x256x256_w3_bnt0_gui_fp8` + `flydsl_moe2_layout_afp8_..._sbm128`).
- vLLM TP2 shape (5120, 1152, E=384) at 32768: a4w4 3,253, a8w4 4,086.
- TP4 shape (5120, 640 padded, E=384) at 32768: a4w4 2,336 -> ~4.7 ms at 65,536 [2H x2].
- SGLang today (measured): 4,276 us GEMM + 654 us quant = 4.93 ms.
Reading [2H]: per FLOP, the EP4 shape is the cheapest of these in the CSV, so EP4 + a4w4 could land at or below vLLM's MoE
time; this is a hypothesis until the op bench in section 4 runs.

## 4. Port options into SGLang
Common test plan: (a) op microbench in the SGLang image, aiter `fused_moe` with the real DSv4.1 layer-0 weights
(or random mxfp4 with the same shuffle), x = 65,536 x 5120 bf16, topk_ids from a real router dump (or uniform over 384 with
expert_mask for rank 0's 96), swiglu_limit from config, warm 5 / iters 50; record us per kernel with rocprof and check
output vs a bf16 dequant reference (rel err) - vLLM's own a4w4 at its shape (M=32,768, E=384, I=1152, no mask) as the
second reference. (b) single-node same-node e2e A/B on the P leg at c768 (memory: tune at c768), HiCache ON, P log must show
`[fused_moe] using 2stage (kernelName1=...)` with the expected names; compare P full-step p50 and AgentX tok/s/GPU.

### O1. a4w4 under EP4 via env (no code change) - first choice to try
- How: P leg only `SGLANG_USE_AITER_MOE_GU_ITLV=0`. Loader then shuffles weights/scales SEPARATED
  (`fp8.py:2039, 2125-2163`), runner sets gate_mode SEPARATED (`moe_runner/aiter.py:236-246`), the fp8 override at
  :316-327 is skipped (it only fires for INTERLEAVE), and aiter resolves Silu+SEPARATED -> fp4x2 [FH code; end-to-end
  behaviour 2H]. Lookup at token=32768 picks the shipped E=96 a4w4 row (`flydsl_moe1_afp4_wfp4_bf16_t128x128x256_w2_bnt0_xcd4_fp4`,
  tuned for 2x our work, us=4,632) - not the port, so expert_mask is not refused [2H: port routing needs `flydsl_mxmoe_g*`].
  Optionally make `fp8_activations` False for V4.1 when GU_ITLV=0 (deepseek_v4.py:3272) for clarity; not required by the read.
- Availability: tuned E=96 topk 6 a4w4 rows for tokens 1..32768 in `aiter/configs/model_configs/dsv41_fp4_tuned_fmoe.csv`
  of aiter 285579b62 (`out3.txt:233-237`, `out9.txt`) [FH file content].
- Expected [hypothesis, 2H]: stage1+2 4.28 -> ~2.3-2.5 ms, quant 0.65 -> ~0.15-0.2 (one fp4 input quant at 65,536 rows,
  vLLM 90 us at 27k), i.e. ~2.4 ms/layer x 20 = up to ~45-50 ms/step; floor of the claim is the op bench.
- Effort: env flag + boot + bench (hours).
- Risk: numerics change a8w4 -> a4w4 (user decision; llying's vLLM a4w4 passed gsm8k 0.965 and needle 16k/64k/128k,
  `EXPERIMENT.zh-CN.md:756`, i.e. same as a8w4 there [FH doc]); swiglu clamp on the non-port `flydsl_moe1_afp4` path in
  285579b62 not read (aiter `fused_moe.py:4817-4822` threads `swiglu_limit` to stage 1 per grep `out5.txt` [FH grep only]);
  `_flydsl_mxfp4_layout_is_compatible` (`out5.txt` 3302-3305) needs `w1.gate_up_interleave` False with SEPARATED - SGLang
  sets `layer._aiter_gate_up_interleaved` only on other branches (fp8.py:2255/2316/2328), so a None value's handling is
  unknown; FlyDSL JIT compile on first use (llying lost ~3 min to a `gemm1_a4w4_port` JIT stall in AgentX warm-up,
  `EXPERIMENT.zh-CN.md:756`) -> warm with 1k-64k prompts before the scored window; D leg must keep GU_ITLV default (decode
  a8w4 rows / graphs); decoder tail (bounded replay, M=512 gathered) switches to small-M a4w4 rows too (tuned 1..512 exist).
  HiCache / Mooncake: not touched (MoE weights are not transferred) [2H].

### O2. Keep a8w4, add the missing token=32768 a8w4 row (no numerics change)
- How: per `research/aiter_moe_tuning.md` §5: either (a) tune (5120, 2304, 96, 6, fp8, fp4x2, per_1x32) at 32768 (+131072)
  with `gemm_moe_tune.py` and bind-mount the CSV into `srt/utils/aiter_tuned_configs/fmoe/` (in-tree table, adds keys aiter
  lacks), or (b) zero-tuning variant: copy the shipped token=16384 row's kernels (equal work to our EP call) as a token=32768
  row. Either way stage 1 becomes `flydsl_moe1_afp8_wfp4_bf16_*_gui_fp8`, whose `_fp8` suffix suggests fused output quant
  (drops the 444 us intermediate quant) [2H from names].
- Availability: kernels exist in 285579b62 (used by the shipped rows) [FH CSV]. Why 32768 has no tuned row although it is in
  `dsv41_fp8_untuned_fmoe.csv`: unknown (failed/timeout in their tuning?) - the bench must check M=65,536 runs and is correct.
- Expected [2H]: 4.28 + 0.65 -> ~3.1 + 0.21 => ~1.6 ms/layer, ~30-35 ms/step.
- Effort: (b) minutes + bench; (a) a tuning run on 4 GPUs (time unknown). Risk: low numerics risk; kernel tuned for
  token=16384 at M=65,536 rows may differ in sort buffer sizing (bench it).

### O3. Run vLLM's exact kernels (MXFP4 a4w4 port) in SGLang
- How: requires no expert_mask, i.e. SGLang MoE-TP (`--moe-dense-tp`-style TP over the 4 ranks, inter 576 padded to 640)
  instead of EP4; aiter refuses the port with expert_mask (`aiter/fused_moe.py:704-712` local; 285579b62 grep lines
  1821-1828: "MXFP4 a4w4 FlyDSL port does not support expert-parallel yet") [FH].
- Expected: CSV says TP4 shape ~4.7 ms/layer at our work vs EP4 a4w4 ~2.5 [2H] -> worse; also changes comm (RS instead of
  EP combine; COMM lens). Not recommended unless the O1 bench disagrees.

### O4. Route on local rows before the gather (as vLLM does)
- How: in `moe_transport.py` (gather at :174-187) compute `self.gate` + `self.topk` on `local_hidden_states` and all-gather
  topk_ids/topk_weights with the hidden (vLLM's AG carries hidden + ids + weights). Needs DeepseekV2MoE forward plumbing
  (`deepseek_v2.py:1363-1430`) and hash-routed layers' input_ids path.
- Expected [2H]: router GEMM 218 -> ~55 us and top-k 76 -> ~20 us per layer, ~4-5 ms/step; adds 2 small AGs (ids 16k x 6 x
  4 B, weights) - net to be measured. Effort: medium code change. Risk: hash routing / vision bias (`vl_correction_bias`)
  paths, bounded replay tail.

### O5. Quantize before the all-gather (fp8 / fp4 wire)
- SGLang has `SGLANG_ENABLE_DP_GATHER_FP8` (comm lens, `comm/B_vllm_comm_and_aligned_buckets.md:200`). With a8w4 the input
  quant would then run on 16k local rows; whether aiter `fused_moe` accepts pre-quantized fp8 with per_1x32 e8m0 scales is
  not shown (`resolve_activation_dtype` passthrough is coded only for per_1x128) [FH out2.txt]. Owned by the comm lens;
  listed for interaction only.

### O6. MoE all-to-all libraries (MoRI-EP, aiter MegaMoE) - user decision, not assumed
- Would replace AG/RS + masked sort with dispatch/combine (and fp4/fp8 dispatch; vLLM `rocm_aiter_moe.py` accepts
  "Pre-quantized MXFP4 from MoRI dispatch"). llying measured EP2 + aiter_mega_moe on vLLM P at 487 ms vs 361 ms TP-MoE
  (+35%, `EXPERIMENT.zh-CN.md:766, 800`) [FH doc]. Flagged only.

## 5. Open questions (with the measurement that settles each)
1. Does `SGLANG_USE_AITER_MOE_GU_ITLV=0` really yield a4w4 at boot with correct output? -> P log `[fused_moe] using 2stage
   (... q_dtype_a=fp4x2 ...)` + op bench rel-err vs bf16 reference + a short accuracy smoke (user decides on a gate).
2. True a4w4 / tuned-a8w4 time at our EP call (M=65,536, mask 96/384, real routing) -> op bench O1/O2; the CSV numbers are
   for unmasked token counts.
3. vLLM MoE at true matched load (both ranks 16k) -> a vLLM P profile with balanced DP, or the vLLM op at M=32,768.
4. Is the `Cijk_..._MT384x128x64` kernel the router (N=384)? -> record_shapes profile or the hipBLASLt log.
5. Which aiter the vLLM image actually ran (v0.1.29 base vs kit/nightly overlay)? -> `pip show amd-aiter` in that image.
6. Why aiter's dsv41 a8w4 tuning skipped token=32768 -> aiter PR #6125/#5967 history (not reachable here: no web).
7. Newer upstream SGLang DSv4 ROCm MoE work after 2026-11-20 -> needs a fetch / web search (unavailable in this agent).

### O1 result (2026-11-29 14:25Z, first-hand) - a4w4 via SGLANG_USE_AITER_MOE_GU_ITLV=0 is SLOWER as tuned today
- e2e same job v3-248 (336822): s12-v3248b-base 207,539.2 vs s12-v3248b-a4w4 193,164.5 (-6.9%, inside the 13.9% repeat spread).
- P traces, 8 x 16,384-token EXTEND steps each (scripts/analysis/moecmp.py): MoE kernels base 94.3 / 91.7 ms/step (TP0/TP1:
  moe1 afp8 51.8 + moe2 34.0) vs a4w4 129.4 / 134.8 ms/step (moe1 afp4 t128x128x256 ~120 + moe2 ~1.2); step 491 -> 539 ms (TP0).
- P log: a4w4 picks the tuned row for tier token=32768 (`flydsl_moe1_afp4_wfp4_bf16_t128x128x256_w2_bnt0_xcd4_fp4` +
  `flydsl_moe2_layout_afp4_..._t128x128x256_atomic_sbm128`); base (a8w4) has no tuned row at 32768 -> heuristic FlyDSL fallback
  `flydsl_moe1_afp8_wfp4_bf16_t64x128x256_w4...`. FlyDSL kernels show as `mfma_moe1_*` / `mfma_moe2_*` in the trace.
- So the O1 expectation (-45..-50 ms/step) is refuted for the shipped tuning. Open: the real per-rank MoE M under EP4+DPA
  (65,536 gathered rows) vs the 32768 lookup tier; whether retuning a4w4 for (M=65,536, E=96, I=2304, topk 6) or trying the
  token-16384 row (t64x128x256_w4, CSV 2,469 us) beats a8w4. Needs an op bench before any further e2e run.
