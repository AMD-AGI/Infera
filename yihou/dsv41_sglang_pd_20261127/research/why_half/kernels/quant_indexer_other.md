# Quant, indexer and the rest: vLLM vs SGLang P (DSv4.1-Flash, MI355X), 2026-11-29

Tags: [FH] = I read the trace / code line / file named; [2H] = arithmetic, fit, extrapolation or inference.
Scope: activation quant (MoE fp8/fp4 input + intermediate, dense MXFP8), DSA indexer (logits, top-k, schedule/aux),
silu_and_mul, top-k gating, MoE sort, page-table/metadata kernels. Sparse-MLA's `inverse_rope_group_quant` belongs to the
sparse-MLA category; the router GEMM belongs to dense GEMM (listed here only because it is a gating-placement effect).
Constraints carried: HiCache stays ON, KV transfer stays Mooncake, nothing here is MoRI / MoRI-EP.

## 0. Inputs and method
- Traces: SGLang P `traces_v3190/*` (4 ranks, 1 request x 16,384 tokens per step, context in the step annotation
  `c_sk`); vLLM P `comm/vllm_traces/dp{0,1}*` (2 ranks). [FH]
- vLLM context per step: from the run's step log on crusoe NFS
  `/shared_nfs/yihou/.../pd1p1d-c640-r4-a4w4p-1124T1544/steplog-p/steps-r{0,1}-52{1,2}.csv` (`ctx_sum` = computed
  tokens before the step). The 10 full steps of the dp1 trace match r1 rows 1795543366.522-369.141 one-to-one by
  (reqs, toks); 8 of them are one request with 16,384 tokens and ctx 2,847 -> 117,535 (one prompt chunked through)
  [FH]. These are directly comparable to SGLang's single-request steps.
- Effective context E = mean key position of the step's query rows: SGLang `c_sk - 8192`, vLLM `ctx_sum + 8192` [2H def].
- vLLM's MoE peer: during dp1's single-request steps, rank 0 ran 4,032 / 7,295 / 3,940 / 6 (dummy) / 2,748 / 6 / 6,750 /
  8,768 tokens (steplog r0) [FH], so vLLM's gathered MoE M was 16,390-25,152 rows, not 32,768.
- Scripts (new, this dir): `scripts/idx_steps.py` (per-step group times + context), `scripts/parent_ops.py` (kernel ->
  launching CPU op via correlation id). Outputs: `scripts/idx_steps_{sglang,vllm_dp0,vllm_dp1}.txt`.

## 1. Per-step table (ms per full 16k step) [FH idx_steps_*.txt; fits 2H]

| group | SGLang (28 bs=1 steps, 4 ranks) | vLLM dp1 (8 single-req steps) | matched gap | how matched |
|---|---|---|---|---|
| indexer logits | -2.07 + 0.1155*E(k) (r=0.996); low-ctx r3: 0.07 + 0.102*E | 0.15 + 0.0832*E (r=1.000) | +1.0 @60k, +1.5 @79k | same E, single request, both measured (r3 13-79k vs dp1 11-126k) |
| indexer top-k | 0.34 + 0.0358*E; r3: 0.81 + 0.0341*E | 0.86 + 0.0280*E | +0.3 @60k, +0.4 @79k | same |
| indexer aux (q pack, schedule, page-table pad, compaction) | 0.16 + 0.0093*E (r3); 1.4-2.1 at E>190k | 0.42 flat | +0.3 @60k, ~+1 @240k | same |
| indexer total | | | **+1.6 @60k, +2.3 @79k; ~+6-8 @240k** | >126k = vLLM extrapolated [2H] |
| MoE activation quant `dynamic_per_group_scaled_quant` | 13.11 (12.93-13.33, flat) | 0.95-1.76, = 0.95 + 0.0925/1k peer rows | **+10.6** | vLLM linear in its gathered rows, evaluated at 32,768 rows = 2.47 [2H] |
| MoE sort (opus P0/P1/P23 + mxfp4_moe_sort) | 5.41 | 1.72-2.83, = 1.73 + 0.126/1k peer rows | **+1.6** | same, 3.8 at 32,768 rows [2H] |
| dense-input MXFP8 quant (+rmsnorm fake-quant, scale relayout) | 4.53 | 3.07 | **+1.5** | not load dependent (16,384 local rows both) |
| silu_and_mul (shared expert) | 1.66 | 0.95 | **+0.7** | same |
| top-k gating | 1.67 | 1.34 | **+0.3** | SGLang gates 65,536 gathered rows, vLLM 16,384 local rows (sec. 5) |
| page-table / metadata / small torch ops | 3.87 (3.3-4.6, grows slightly with E) | 1.27 | **+2.6** | same |
| **sum (this category)** | | | **~+19 @60-80k** (of which MoE quant+sort ~12 also sit in the routed-MoE category) | |

The E_noncomm_gap "indexer +27 ms" was rank 0 at E~240k against vLLM at a different context: at matched single-request
context the indexer gap is 1.6-2.3 ms at 60-80k [2H on FH]. Above 126k only SGLang is measured.
Note: LENS E's `quant_other` vLLM 1.1 ms missed vLLM's dense quant kernel, which is named `_kernel.kd` (131 calls/step,
22.7 us, launched under `vllm::rocm_mxfp8_block32_gemm_quant`, [FH parent_ops on dp1]); with it vLLM's dense quant is
3.07 ms and the real gap is +1.5, not +4.

## 2. Indexer

### 2.1 vLLM [FH]
- Selection: `--attention-config {"indexer_kv_dtype":"mxfp4","indexer_sparse_logits":true}` (prefill.cmd) ->
  `DeepseekV41RocmMxfp4IndexerBackend` (`vllm/models/deepseek_v41/attention.py:1353,1411-1415`).
- Logits: `aiter.ops.triton.attention.pa_mqa_logits_mxfp4.paged_mxfp4_mqa_logits` (`vllm/v1/attention/ops/
  rocm_paged_mxfp4_indexer.py:59-64, 635-676`), which on gfx950 imports the Gluon kernel
  `aiter/ops/triton/_gluon_kernels/gfx950/attention/pa_mqa_logits_mxfp4.py` (vLLM-image aiter 0.1.29,
  `dsv41_kf_20261120/decode_top4/source/.../aiter/ops/triton/attention/pa_mqa_logits_mxfp4.py:12`). Trace name
  `_pa_mqa_logits_mxfp4_kernel_NUM_HEADS_32_HEAD_SIZE_128_PAGE_SIZE_64_BLOCK_KV_64_BLOCK_M_3_PRESHUFFLE_1_GATHER_0...`,
  ~360-380 us/call. Reads the preshuffled paged K in place, one launch per chunk; chunk rows sized by
  `VLLM_SPARSE_INDEXER_MAX_LOGITS_MB` = 512 (`vllm/envs.py:63`), split in `split_prefill_chunks`
  (`backends/mla/rocm_paged_mxfp4_indexer.py:257-290`).
- Top-k: `aiter.ops.topk.top_k_per_row_decode` for rows >= 128 (`ops/rocm_paged_mxfp4_indexer.py:445-483`) -> FlyDSL
  `radix_topk_one_block` (aiter `ops/topk.py:1311`, `ops/flydsl/kernels/topk/radix_topk_one_block.py`); trace
  `radix_topk_one_block_decode_mixed_k512_b1024_w64_v0_s0`, 127-139 us/call.
- K store / Q quant: aiter `k_norm_rope_mxfp4_cache` and `q_rope_mxfp4_quant` (`ops/rocm_paged_mxfp4_indexer.py:133-200`);
  `_q_rope_mxfp4_quant_kernel` ~0.1 ms/step.
- Candidate consumers (L24-36, tail rows only): gather path `GATHER_1` logits + `_remap_compact_topk` (<0.3 ms/step).

### 2.2 SGLang [FH]
- `srt/layers/attention/dsv4/low_ratio_backend_hip.py:491-740` (`low_ratio_index_topk_hip_extend`): per chunk of
  `logits_rows_per_chunk` rows (`SGLANG_DSV4_FP4_LOGITS_BUDGET_MB` = 2048, `srt/environ.py:1231`) ->
  `aiter_fp4_paged_mqa_logits` (`kernels/ops/attention/dsv4/fp4_indexer_hip.py:538-735`) -> aiter FlyDSL
  `flydsl_pa_mqa_logits_fp4_prefill` (trace `pa_mqa_logits_fp4_prefill_kernel_0`, 1.36-2.04 ms/call) ->
  `topk_transform_paged_hip` (JIT `kernels/jit/csrc/deepseek_v4/topk_v2.cuh`, `topk_main_kernel<false,2,PAGE_TABLE>`:
  top-k fused with the page-table translation).
- Only the first chunk uses the prepared workspace (`prefill_workspace=prefill_workspace if rows.start == 0 else None`,
  low_ratio_backend_hip.py:619); later chunks rebuild the schedule (`build_prefill_schedule` ->
  `_prefill_schedule_prep_kernel`, `_pad_page_table_kernel`, fp4_indexer_hip.py:672-697) - this is the context-growing
  part of "aux".
- Index-K pool: split payload/scale MXFP4, page 64, row-group page-8 layout with `SGLANG_HIP_DSV41_INDEX_K_PAGE8=1`
  (model_structure_impl.md:131) - not vLLM's preshuffled layout.

### 2.3 Reading
Per unit of context SGLang's logits kernel is ~1.23x (low-ctx fit) to 1.39x (all-rank fit) slower and its top-k
~1.22-1.28x slower than vLLM's [2H on FH fits]. The step counts also differ: at E 60-80k SGLang issues 11 logits calls,
vLLM 20-23 (smaller chunks) [FH]. Whether vLLM's smaller logits tiles help top-k through cache residency is not measured.

## 3. MoE activation quant and sort (structure, overlaps routed-MoE category)
Per full layer, SGLang [FH kernel sequence, rank 0 step 3]: router GEMM after the all-gather (`Cijk_..MT384x128`
208 us) -> `topk_gating_kernel_opt` 75 us -> opus sort (P23 180 us) -> fp8 quant of the gathered input 203 us ->
`mfma_moe1_silu_mul_afp8_wfp4_bf16_t64x128x256` 2,822 us (bf16 out) -> fp8 quant of the intermediate 442 us ->
`mfma_moe2_afp8_wfp4_bf16...` 1,828 us. Two quant launches per full layer (40) + tail layers' (20, tuned
`..._fp8q_sort_...` stage 1 fuses quant) = 60/step [FH parent `aiter::fused_moe_ > aiter::dynamic_per_group_scaled_quant`].
vLLM [FH]: router GEMM (79 us) and `topkGatingSoftplusSqrt` (56 us, `_moe_C::topk_softplus_sqrt`) BEFORE the all-gather on
16,384 local rows -> sort P23 43 us -> one fp4 quant `dynamic_per_group_scaled_quant<bf16, opus::fp4_t>` 47 us ->
`gemm1_a4w4_port_fp4...` (emits fp4 for stage 2, no second quant) -> `gemm2_a4w4_port...`.
Causes (code): SGLang forces MXFP8 activations for V4.1 (`srt/models/deepseek_v4.py:3270-3272`); M=65,536 lands in aiter's
token=32768 tier which has no tuned a8w4 row -> default stage 1 with bf16 output (research/aiter_moe_tuning.md sec. 1)
[FH that file]. Every EP4 rank quantizes and sorts all 65,536 gathered rows (4x its own rows); vLLM MoE-TP2 handles its
gathered 16k-32k rows.
SGLang's sort template is `MoeSortingProblemMp<int,float,uchar,16,true,false,true>` vs vLLM `<...,16,false,false,true>`
[FH kernel names]; what the differing flag selects was not read.

## 4. Dense MXFP8 quant, silu, gating, metadata

- Dense quant. vLLM: `mxfp8_e4m3_quantize` Triton `_kernel`, tile [BLOCK_M=4, BLOCK_K=512], num_warps 2
  (`vllm/model_executor/layers/quantization/utils/mxfp8_utils.py:116-216`), called by `rocm_mxfp8_block32_gemm_quant`
  (`kernels/linear/mxfp8/rocm_block32_gemm.py:978-1043`); 3 launches per full layer (12/68/43 us); the attention-seam
  and FFN-seam quants are fused into `mega_mhc` and silu. SGLang: `_mxfp8_quant_kernel`
  (`kernels/ops/quantization/mxfp8_quant.py:19-59`) launched by `mxfp8_amd_gfx95.py:_mxfp8_e4m3_quantize_triton` with
  grid (M/64, K/32), i.e. a [64 rows x 32 cols] tile per program; 141-172 us for the [16384, 8192] wo_b input vs vLLM's
  68-73 us for the same tensor [FH sequence] (~1.8 vs ~3.8 TB/s, 2H). Plus `_scale_layout_kernel` 105 calls x 6 us
  (separate relayout for the FlyDSL GEMM, `kernels/ops/gemm/mxfp8_flydsl_gfx95.py:449-485`) and
  `_rmsnorm_fake_quant_fp8_kernel` 40 x 18 us.
- silu. vLLM `_silu_and_mul_mxfp8_kernel` (`vllm/models/deepseek_v4/amd/silu_and_mul_mxfp8.py:22-110`; M>4096 ->
  BLOCK_M 32, BLOCK_N 256, 8 warps), 43 us on the full layer. SGLang `_silu_and_mul_clamp_kernel`
  (`kernels/ops/activation/silu_and_mul_clamp_hip.py`, grid = one row x BLOCK_I per program, fp8-grid epilogue), 76 us
  [FH]. Both fuse the down-proj input quant (no quant launch between silu and the k2304 GEMM in either trace) [FH].
- Gating. SGLang aiter `topk_gating_kernel_opt<bf16,bf16,384,true,0>` (`aiter::topk_gating_fwd`) on 65,536 gathered rows
  75 us; vLLM `vllm::moe::topkGatingSoftplusSqrt<6,384,...>` on 16,384 local rows 56 us [FH]. Per row SGLang's kernel is
  faster; the cost is placement after the gather (same for the router GEMM: 208 vs 79 us, dense bucket).
- Metadata. SGLang 3.3-4.6 ms: `aten::masked_fill_` (manual-unroll elementwise, 40/step x 35 us = 1.41 ms) preceded by
  `aten::arange` + `aten::ge` (rows >= n pattern, 40 x 8.4 us), `write_req_to_token_pool_triton` 0.43, DtoD memcpy 0.24,
  fills/arange/repeat_interleave ~0.5, small V4 metadata kernels (`_init_compressed_attn_metadata`,
  `_combine_topk_swa_indices`, `_combined_to_csr`, `_build_swa_token_ids`, `_page_table_from_req_to_token`) ~0.5 [FH].
  vLLM 1.2-1.3 ms. The masked_fill source is not identified (no Python stack in the trace; grep of DSv4/MoE code did not
  find a matching broadcast masked_fill_).

## 5. Port options into SGLang (none measured; expected ms are hypotheses [2H])

| # | option | how (SGLang file / aiter op / env) | availability in SGLang image (aiter 285579b) | expected ms/step | effort | risk | test |
|---|---|---|---|---|---|---|---|
| Q1 | Dense MXFP8 quant: vLLM tiling | rewrite `_mxfp8_quant_kernel` / `_mxfp8_e4m3_quantize_triton` (`kernels/ops/quantization/mxfp8_quant.py`, `mxfp8_amd_gfx95.py`) to the [4 x 512] tile, 2 warps; keep SGLang's scale math (ceil-log2, clamp); optionally write the `mxfp8_scale_layout` words in the same kernel | pure Triton, no aiter dependency | 1.5-2.2 (quant ~3.2 -> ~1.5, scale relayout 0.6) | S | low; bit-exactness check vs current (SGLang divides by `exp2(sb-127)`, vLLM multiplies by `exp2(127-sb)`: equal for normal sb, vLLM notes sb=0 gives NaN in the divide form) | op bench [16384,8192] + [16384,1024/5120] vs current, byte-compare; e2e A/B |
| Q2 | silu tiling | `silu_and_mul_clamp_triton`: 2D tile (BLOCK_M 32, BLOCK_N 256, 8 warps for M>4096) as vLLM `_config`; keep `fp8_grid_quant` epilogue | Triton | ~0.7 | S | low (same math) | op bench M=16384, D=2304 |
| Q3 | Indexer schedule reuse | build the prefill schedule/padded table once per forward per ratio and slice per chunk instead of rebuilding for chunks with rows.start>0 (`low_ratio_backend_hip.py:619`, `fp4_indexer_hip.py:672-697`); also pick up upstream `04af670a31` (#50512, slot gather once per forward, after 6be0d75) | SGLang-only | 0.3-1.5 (grows with E) | S-M | low-med (CUDA-graph rules in the workspace docstring) | per-step aux time at E 60k/240k |
| Q4 | Logits budget A/B | `SGLANG_DSV4_FP4_LOGITS_BUDGET_MB` 2048 -> 512 (vLLM's value) / 256 | env only | unknown (more launches vs smaller logits buffer between logits and top-k) | XS | low | per-step indexer time, same node |
| Q5 | Indexer top-k -> aiter radix | call `aiter.ops.topk.top_k_per_row_decode` (FlyDSL `radix_topk_one_block`) on SGLang's fp32 logits, then a page-translation kernel (today fused in `topk_transform_paged_hip`) | presence in 285579b NOT checked (vLLM image 0.1.29 has it) | 0.3-0.4 @60-80k, ~1.3 @240k (2H, before adding the translation pass) | M | med: translation + SWA combine must match topk_v2 output exactly | op bench at 16k rows, widths 30k/120k |
| Q6 | Indexer logits -> vLLM Gluon kernel | switch index-K writer to aiter `k_norm_rope_mxfp4_cache` (preshuffled `cache_format` layout) and logits to `paged_mxfp4_mqa_logits`; or a FlyDSL prefill-kernel update if a newer aiter has one | NOT checked in 285579b | ~1.0-1.5 @60-80k, ~5.6 @240k (2H) | L | high: index-K pool layout changes for P, D (rowgroup decode kernel), HiCache host pool and the Mooncake transfer record -> needs user discussion | op bench vs FlyDSL at E 30/60/120/240k, then e2e |
| Q7 | MoE intermediate quant | tuned a8w4 row for token tier 32768 (+131072) so stage 1 is a fused-quant (`..._fp8q_sort_...`) kernel, or a4w4 (stage 1 emits fp4) - see research/aiter_moe_tuning.md sec. 4-5 and the routed-MoE report | tuner and a4w4 rows exist in 285579b [FH that file] | up to ~8.8 (20 x 442 us) | M | a4w4 = numerics change (user decision) | fused_moe op bench M=65,536, E=96, topk 6 |
| Q8 | MoE input quant before the gather | quantize the 16,384 local rows to MXFP8 before `dp_gather_replicate` and feed the gathered fp8+e8m0 into fused_moe. Existing `SGLANG_ENABLE_DP_GATHER_FP8` (`srt/layers/dp_attention.py:765-800`) uses per-token-group fp32 scales and dequantizes back to bf16, so it does not remove the MoE quant | whether aiter fused_moe (285579b) accepts a pre-quantized per_1x32 activation: NOT checked | up to ~3 of the 4.1 ms input quant (+ AG bytes, comm category) | M-L | med (scale layout, EP padding) | op bench + e2e |
| Q9 | Gate before gather | run router GEMM + topk gating on local rows and gather topk ids/weights with the hidden (vLLM order) in `MoeRowTransport` (`srt/models/deepseek_common/moe_transport.py:99-220`) | SGLang-only | ~1.2 gating + ~2.6 router GEMM (dense bucket) | M | med (EP/TBO paths, DSpark tail rows) | e2e A/B |
| Q10 | MoE sort | find what drives P23 180 us at 65,536 rows vs 43 us at ~21k (template flag, EP local-expert mask); aiter sort config | aiter | <=1.6 | M | low | op bench `moe_sorting_opus_fwd` at M=65,536 with/without local mask |
| Q11 | Metadata masked_fill | locate (with_stack profile, 2 steps) and fuse/remove the per-layer `arange/ge/masked_fill_` | SGLang-only | <=1.75 | S once found | low | per-step meta time |

Upstream SGLang after the image commit, relevant here [FH `git log` in /home/yihou/dev/git.16-19/sglang]: 04af670a31
(#50512, low-ratio extend slot gather once per forward, AMD), 56e38dfe0f (#49476 topk_v2 dynamic smem fix), 84ee24c97d
(#49102 bf16 MQA logits for the prefill indexer, DSA/CUDA path), 87f393c249 (#48064 AMD dsv4 aiter sparse prefill, fp8
wo_a, mxfp8_128 GEMM - other categories), 8d72d2ea11 (#50997 gfx950 FP4 index-K + DCP top-k for Kimi-K3.1, FlyDSL
rowgroup/prefill kernels). None ports vLLM's Gluon logits or radix top-k into the DSv4 path (from file lists; not
read line by line).

Test protocol for every option: (1) op microbench at the 16k-row shape in the SGLang image (E = 30/60/120/240k for the
indexer), compared with the current kernel and, where the kernel exists, vLLM's; (2) single-node e2e A/B on the same
node, same config, HiCache ON, c768 (memory: tune at c768); report per-step group time from a profile plus throughput.

## 6. Open questions / measurements that would settle them
1. Which of `aiter.ops.triton.attention.pa_mqa_logits_mxfp4`, `aiter.ops.topk.top_k_per_row_decode` (FlyDSL radix),
   `k_norm_rope_mxfp4_cache`, `q_rope_mxfp4_quant`, pre-quantized per_1x32 input to `fused_moe` exist in the SGLang
   image's aiter 285579b: one `python -c "import ..."` + `inspect.signature` run in the image.
2. Indexer gap above E = 126k: vLLM single-request steps at E >= 126k are not in the trace; an op bench at matched
   (rows, width) settles it.
3. Source of the SGLang per-layer `arange/ge/masked_fill_` (1.75 ms/step): a 2-step profile with `with_stack`.
4. Rows covered by vLLM's fp4 MoE quant (16,384 local vs gathered): 47 us for 32,768 x 5120 bf16 would exceed HBM
   bandwidth without cache help; a record_shapes vLLM trace settles it.
5. What the differing `MoeSortingProblemMp` template flag is and why SGLang's P23 is 4x slower at ~3x rows.
6. Rank skew: SGLang ranks' E per step differ 13k-606k; the slowest rank's indexer sets the step via collectives
   (E_noncomm_gap sec. 1). Balancing context across DP ranks is a scheduling question outside kernel ports.
