# LENS E - non-comm per-step gap, SGLang P vs vLLM P (DSv4.1-Flash, MI355X), 2026-11-29

Tags: [FH] = I read the trace / code line / file named; [2H] = arithmetic, inference or second-hand.
Constraint carried: SGLang HiCache stays ON; nothing below touches it. KV transfer stays Mooncake.

## 0. Inputs and method
- SGLang P: `research/why_half/traces_v3190/*TP-{0..3}*` (4 DP ranks; TP4 DPA4 EP4, moe a2a none, bounded replay ON,
  16,384 tok/rank/step). Steady steps 2-6 (rank 3: its 6 steps < 1.5 s) [FH].
- vLLM P: our repro of llying R5 c640 (`pd1p1d-c640-r4-a4w4p-1124T1544/trace-p/`, 2 ranks, DP2 x MoE-TP2, a4w4 prefill
  MoE), streamed into `comm/vllm_traces/` (fetched by LENS B; reused). Steps = GPU annotation
  `execute_context_N(T>=16000)_generation_0(0)` with dur > 100 ms (DP0 3 steps, DP1 10 steps) [FH].
- Scripts: `comm/E_scripts/kdump.py` (per-kernel ms/step, calls/step, us/call), `comm/E_scripts/ebucket.py` (one regex
  set for both engines). Outputs: `comm/E_scripts/{sgl_tp0..3,vllm_dp0,vllm_dp1}.txt`, `comm/E_scripts/buckets.txt`.
- Both engines run 16,384 query tokens per GPU per full step; 20 "full" calls/step of MoE and sparse MLA = encoder
  layers L0-19 on every token; ~20 small calls = decoder layers L20-39 on 128-token tails (bounded replay) [FH call
  counts; layer map from L5_model.md:48-56].

## 1. Bucket table, ms per full 16k step (same regex both engines) [FH: buckets.txt]

| bucket | SGL r0 | r1 | r2 | r3 | vLLM DP0 | DP1 | gap (r0 - DP1) |
|---|---|---|---|---|---|---|---|
| comm (nccl Generic_1) | 175.8 | 163.5 | 179.6 | 199.0 | 124.0 | 124.5 | +51 |
| routed MoE GEMM, full layers | 85.5 | 82.1 | 87.4 | 84.2 | 38.6 | 42.1 | +43 |
| routed MoE GEMM, decoder tail | 4.3 | 4.1 | 4.2 | 4.3 | 8.8 | 6.0 | -2 |
| MoE sort + gating | 7.2 | 6.9 | 7.2 | 7.1 | 3.7 | 3.6 | +4 |
| MoE activation quant | 13.1 | 13.0 | 13.3 | 13.0 | 1.3 | 1.5 | +12 |
| sparse MLA | 71.2 | 72.2 | 72.3 | 71.3 | 23.2 | 22.5 | +49 |
| indexer (logits + top-k) | 35.8 | 51.2 | 27.5 | 17.3 | 16.0 | 8.8 | +27 (context confound, §5) |
| mHC | 33.4 | 33.0 | 34.2 | 33.2 | 18.5 | 18.6 | +15 |
| dense GEMM (wq/wkv/wo/shared/bmm) | 58.7 | 59.0 | 59.2 | 59.5 | 59.0 | 58.0 | +1 |
| KV write / rope | 8.2 | 8.1 | 8.4 | 8.2 | 8.0 | 7.8 | 0 |
| other quant | 4.9 | 4.7 | 5.1 | 4.7 | 1.1 | 1.1 | +4 |
| engram | 5.4 | 5.3 | 5.4 | 5.4 | 4.7 | 4.7 | +1 |
| silu + other | 8.3 | 8.7 | 8.6 | 7.4 | 8.5 | 8.0 | 0 |
| **kernel sum** | 511.6 | 511.8 | 512.4 | 514.6 | 315.3 | 307.2 | **+204** |
| non-comm sum | 335.8 | 348.3 | 332.8 | 315.6 | 191.3 | 182.7 | +153 |

Non-comm gap ~153 ms/step = routed MoE path ~57 + sparse MLA ~49 + indexer ~27 + mHC ~15 + other quant ~4 [2H sums].
Dense GEMM, KV write, engram are at parity (within 1 ms) [FH].

Rank-skew observation [FH numbers, 2H reading]: indexer + comm per SGLang rank = 211.6 / 214.7 / 207.1 / 216.3 ms, nearly
constant, while indexer alone ranges 17-51 ms with per-rank context (c_sk at step end: r3 22-87k, r2 169-234k, r0 230-296k,
r1 335-401k tokens; step annotations). The rank with the most compute (r1, 348 ms) has the least comm (163.5 ms), and
348.3 + 163.5 = 511.8 = step. So up to ~36 ms of r3's comm is waiting for r1's longer-context indexer; the pure collective
time is <= ~163 ms/step. A per-collective min/max-over-ranks alignment (LENS B) would settle it.

## 2. Routed MoE (+57 ms incl. quant/sort)

Kernels per full layer [FH kdump]:
- SGLang (a8w4, EP4, M = 65,536 gathered rows, 96 local experts, full inter 2304):
  `mfma_moe1_silu_mul_afp8_wfp4_bf16_t64x128x256_pm1_async_gui_v33` 2.59 ms + `mfma_moe2_afp8_wfp4_bf16_cshuffle_t64x128x256
  _vscale_fix3_fp4opt_v1_pm1_abuffer` 1.68 ms = 4.27 ms; plus `aiter::dynamic_per_group_scaled_quant<bf16, fp8>` 60 calls
  x 219 us = 13.1 ms/step; `opus_moe_sorting` P23 40 calls x 99 us.
- vLLM (a4w4, MoE-TP2, M = 32,768 gathered rows, 384 experts, inter 1152 per rank):
  `gemm1_a4w4_port_fp4_h5120_i1152_ne384_bm128_cached_sep_xcd2_es2` 0.85-0.91 ms + `gemm2_a4w4_port_hmax8192_imax1152_bm128
  _bn128_bk128_atomic_..._v2_biasabi7` 1.08-1.19 ms = ~2.0-2.1 ms; fp4 input quant `dynamic_per_group_scaled_quant<bf16,
  opus::fp4_t>` 30-40 calls x 48 us; sorting P23 30 calls x 45 us.
- Per-rank routed FLOPs per full layer are equal [2H]: SGLang 65,536 x 6 / 4 = 98,304 token-expert pairs x full expert;
  vLLM 32,768 x 6 = 196,608 pairs x half expert -> 2 x 98,304 x 35.39M = ~6.96 TFLOP either way. Achieved: SGLang ~1.63
  PFLOP/s, vLLM ~3.3 PFLOP/s -> the GEMM gap is ~2.0x per FLOP [2H]. EP4 load imbalance is small here: MoE GEMM per rank
  82.1-87.4 ms (max/min 1.065) [FH].
- Why (code): SGLang forces MXFP8 activations for V4.1 routed experts: `srt/models/deepseek_v4.py:3270-3272`
  (`self.mlp.experts.fp8_activations = config.model_type == "deepseek_v41"`), consumed at
  `srt/layers/moe/moe_runner/aiter.py:316-327` (`quant_dtype_a = fp8`, INTERLEAVE gate/up only) [FH]. The M=65,536 call
  maps to aiter's token=32768 tier, which has no tuned a8w4 row -> "2stage default" (`research/aiter_moe_tuning.md` §1-2,
  p0 log) [FH that file]. The default stage-1 kernel writes bf16 (`..._bf16_t64...` in the name), so a separate fp8 quant
  pass is needed before stage 2; the tuned tail kernel `mfma_moe1_..._fp8_t32x128x256_pm1_fp8q_sort_...` fuses quant+sort
  into stage 1 [FH names; 2H reading]. Which 3 tensors per layer the 60 quant calls cover is not resolved (needs a
  record_shapes trace).
- vLLM: a4w4 'port' kernels, stage 1 emits fp4 for stage 2 (`gemm1_a4w4_port_fp4...`), input quantized once at 48 us/call
  - consistent with quantizing the 16,384 local rows before the all-gather rather than the 32,768 gathered rows [2H from
  bytes/time; to confirm in vLLM's MoE prepare path - relevant to LENS B since it shrinks AG bytes].
- Options to close (none measured end to end):
  1. a4w4 in SGLang: stop forcing `fp8_activations` for V4.1 so aiter resolves fp4x2 activations (needs SEPARATED weight
     layout, `aiter_moe_tuning.md` §4); tuned a4w4 rows already ship for expert=96 topk=6 tokens 1..32768
     (`dsv41_fp4_tuned_fmoe.csv`, second-hand CSV numbers). llying runs a4w4 on vLLM P; SGLang accuracy with a4w4 not
     checked (perf phase: no correctness gate, but it is a model-numerics change the user should know about).
  2. Keep a8w4 but tune token=32768 (and 131072) rows (`aiter_moe_tuning.md` §5) so a fused-quant stage-1 kernel is picked.
     Upper bound of this option vs a4w4: unknown (needs the per-op bench below).
  3. Per-op A/B before e2e: aiter `fused_moe` at M=65,536, E=96 local, inter 2304, topk 6: default a8w4 vs tuned a8w4 vs
     a4w4 (flydsl `afp4_wfp4`), with a realistic topk_ids distribution; compare to vLLM's 2.0 ms at its own shape.

## 3. Sparse MLA (+49 ms)

- SGLang: `opus_mla_v4_prefill_a16w16_16mx8_32nx1_kernel` 20 calls x 3.52-3.58 ms = 70-72 ms/step, per-call time flat
  across ranks whose context differs 6x (r3 3.52 ms, r1 3.57 ms) [FH]; plus fallback `_sparse_mla_..._FMT_FP8_DSV4_MLA`
  (flash_mla triton, tail layers) 20 x 37 us; `_dequantize_k_cache_paged_kernel` 23 x 14 us.
- vLLM: aiter Gluon `_sparse_mla_fp8_BLOCK_H_64_ROPE_TAIL_0_LAZY_LOG2_8_ADDR64_1_HEAD_BLOCKS_1` 20-24 calls x 0.93 ms
  (DP0 40 calls x 0.58 ms, 3-request steps) = 22-23 ms/step [FH].
- Per full layer ~1.4 TFLOP (16,384 q x 64 heads x (128 SWA + 512 top-k) x (576+512) x 2) [2H, L5 §2 shapes]: OPUS a16w16
  ~0.39 PFLOP/s vs Gluon fp8 ~1.5 PFLOP/s -> 3.8x per call [2H].
- Why (code):
  - SGLang (`SGLANG_OPT_HIP_OPUS_SPARSE_PREFILL=true`, s3_pd_lib env) takes `_forward_prefill_opus`
    (`srt/layers/attention/deepseek_v4_backend_hip_radix.py:3106-3224`): dequantizes the layer's SWA rows and the
    compressed history from the V4 packed fp8 record into bf16 workspaces (`dequantize_k_cache_paged_dsv4`, :3196-3203,
    :3240-3247), then calls `opus_sparse_prefill` -> `aiter.ops.pa_sparse_prefill_opus.pa_sparse_prefill_opus` with bf16 q
    and bf16 kv (`kernels/ops/attention/dsv4/opus_sparse_prefill_hip.py:72-101`); inverse RoPE afterwards
    (`_apply_inverse_rope`, :3221-3222) - the separate `aiter::inverse_rope_group_quant` costs 6.1 ms/step [FH].
  - vLLM: `vllm/models/deepseek_v41/amd/rocm.py:1540-1575` -> `_plain_fp8_sparse_mla`
    (`vllm/models/deepseek_v4/amd/rocm.py:184-226`): `triton_sparse_mla_fwd(..., dot_precision="fp8",
    qk_rope_head_dim=0, inv_rope_positions=..., out_mxfp8=...)` on plain per-tensor fp8 KV rows read in place; the store
    applies inverse RoPE and writes MXFP8 for wo_a (no separate quant) [FH]. Precondition: KV cache dtype plain fp8_e4m3
    (`rocm.py:627`) and VLLM_ROCM_USE_AITER_TRITON_SPARSE_MLA (`vllm/_aiter_ops.py:2708-2723`) [FH].
  - Precision differs: vLLM does the QK/PV dots in fp8, SGLang in bf16. Accuracy effect not measured.
- aiter alternatives present in an aiter copy (the vLLM-image dump under `dsv41_kf_20261120/decode_top4/source/.../aiter`;
  presence in the SGLang image's aiter is NOT checked) [FH that copy]:
  1. `aiter.ops.mla_sparse_prefill.mla_sparse_prefill_v4` / `pa_sparse_prefill_fp8_opus` -> `opus_mla_v4_prefill_a8w8
     _gfx950_fwd`: fp8 NoPE + E8M0 scales + bf16 RoPE, i.e. SGLang's existing V4 record, no bf16 dequant
     (`aiter/ops/mla_sparse_prefill.py:1-40, 170-215`).
  2. `mla_sparse_prefill_v41` -> `opus_mla_v41_prefill_a8w4_gfx950_fwd` for the V4.1 KV layout (890 B, available on
     gfx950 per L5 K9 but not used by SGLang).
  3. vLLM's Gluon `_sparse_mla_fp8` (`aiter/ops/triton/attention/sparse_mla.py`): flat bf16 / fp8_scalar / fp8_dsv32
     records only; packed fp8_dsv4_mla routes to `pa_decode_sparse` (lines 81-118) - so adopting it means a plain-fp8 KV
     pool in SGLang (a KV format change that also changes the Mooncake KV bytes/record).
  4. Cheap A/B already in tree: `SGLANG_OPT_HIP_OPUS_SPARSE_PREFILL=false` -> flash_mla triton fp8_dsv4 path
     (`deepseek_v4_backend_hip_radix.py:3326-3466`); its full-chunk speed is unknown.
  Per-op bench needed: options 1/2/4 vs current at 16,384 q, top-k 512 + SWA 128, ratio-2 layers.

## 4. mHC (+15 ms)

- SGLang: `sglang::mhc_boundary_hip::hc_boundary_prefill_kernel<true>` 38 x 580 us = 22.1 ms, `_rmsnorm_sinkhorn_kernel`
  81 x 108 us = 8.7 ms, `_hc_boundary_partial_kernel` 42 x 38 us = 1.6 ms, `aiter::mhc_post_kernel` 2 x 259 us -> 33 ms,
  165 launches/step [FH].
- vLLM: aiter `mega_mhc_kernel<5120,11,...>` 38 x ~425 us = 16.2 ms + tail variants + `mhc_post` -> 18.5 ms, 77-85
  launches [FH]. Per seam ~800 us (SGLang boundary + sinkhorn) vs ~425 us (one launch) [2H].
- Why (code): SGLang's mega path is CUDA-only: `_can_use_mega_mhc` requires `SGLANG_OPT_DSV41_MEGA_MHC_PREFILL` AND
  `get_platform().is_sm100` (`srt/models/deepseek_v4_mhc.py:705-710`), calling `deep_gemm.mega_mhc`
  (`kernels/ops/layernorm/mhc_mega.py:53`); on gfx950 it uses `mhc_boundary_hip` (`mhc_boundary_hip.py:589-652`) [FH].
  vLLM uses `aiter.ops.mega_mhc` (`vllm/_aiter_ops.py:5495-5505, 5678-5690`), gated at
  `vllm/models/deepseek_v41/amd/model.py:334-339`; it also emits MXFP8 for the next GEMM (`attn_seam_mxfp8`,
  `ffn_seam_mxfp8`, :365-376), which is consistent with vLLM's other-quant bucket being 1.1 vs 4.9 ms (SGLang
  `_mxfp8_quant_kernel` 42 x 76 us) [FH code; 2H link].
- Option: port the aiter mega_mhc call (pack fn at load, per-stream scratch) into SGLang's `_post_fusion` HIP branch.
  Gain bound ~15 ms + ~3 ms quant per step [2H]; check `import aiter.ops.mega_mhc` in the SGLang image first.

## 5. Indexer (+27 ms on r0, but context-confounded)

- SGLang: aiter FlyDSL `pa_mqa_logits_fp4_prefill_kernel_0` 9-18.6 calls x 1.36-2.04 ms (12.2-38.0 ms/step) + sglang
  `topk_mode_1::topk_main_kernel` 4.5-12.8 ms; caller `kernels/ops/attention/dsv4/fp4_indexer_hip.py:391, 638-719` [FH].
- vLLM: aiter Triton `_pa_mqa_logits_mxfp4_kernel_..._PRESHUFFLE_1` 16-25 calls x 0.36-0.38 ms (5.7-9.5 ms) +
  `radix_topk_one_block_decode_mixed_k512` 2.8-5.1 ms [FH]. vLLM caller not traced (open).
- Indexer work grows with context; SGLang's capture has 22k-401k-token contexts by rank, vLLM's per-step context is not in
  its trace. A linear fit over the 4 SGLang ranks gives ~8 ms + ~0.08 ms per 1k context [2H, 4 points]; at ~125k/request
  (vLLM steplog ctx_sum 340-356k over 2.7-2.8 req, L3 - different definition) that is ~18 ms vs vLLM 9-16 ms -> no claim
  that SGLang's indexer kernel is slower until a matched-context per-op bench (FlyDSL fp4 prefill vs Triton mxfp4 +
  radix top-k) is run.
- Via rank skew (§1) the indexer of the longest-context rank sets the step: reducing indexer cost or balancing context
  across DP ranks shortens the step even though it shows up as "comm" on the other ranks [2H].

## 6. Ranked levers (expected bounds are 2H arithmetic, nothing measured e2e)
1. Routed MoE a4w4 (or tuned a8w4 at the 32768 tier with fused quant): up to ~57 ms/step.
2. Sparse MLA fp8 prefill (aiter OPUS a8w8 v4 / a8w4 v41, or Gluon fp8 with plain-fp8 KV) + fused inverse RoPE / MXFP8
   out: up to ~49 + 6 ms/step.
3. aiter mega_mhc on gfx950: up to ~15 + 3 ms/step.
4. Indexer: matched-context per-op bench first; DP-rank context balance attacks the skew wait.
None of these is MoRI or a KV-engine change; option 2.3 (plain-fp8 KV pool) changes the KV record format that Mooncake
moves and needs user discussion.

## 7. Open questions / measurements
- Which tensors the 60 fp8 quant calls/step cover (record_shapes P trace).
- Whether the SGLang image's aiter has `mega_mhc`, `mla_sparse_prefill_v4` (a8w8), `mla_sparse_prefill_v41`.
- Per-op benches: §2 item 3, §3 list, §5 indexer at matched context.
- vLLM per-step context (needed to normalise the indexer).
- Accuracy of a4w4 routed MoE and fp8-dot sparse MLA in SGLang (user decision; perf phase skips gates).
