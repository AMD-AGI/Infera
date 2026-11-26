# dsv41_flash MTP decode profile (vLLM)

2026-11-25 16:17 UTC

## Summary

| metric       | value         | note                                                                                                                                                                                                                                                                                                                |
|--------------|---------------|---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| forward time | 96.564 ms     | target verify forward + logits (6 query tokens/request) and the DSpark drafter (all drafts accepted, vLLM bench forward's DraftBench), each under its own graph, summed. Not the whole step: sampling / rejection and the runner's CPU work are visible only under --full-step (run automatically after this pass). |
| roll-up      | 90.328 ms     | sum of the per-op leaf rows below + the draft model row                                                                                                                                                                                                                                                             |
| ratio        | 0.935         | roll-up / forward time; agreement does not prove coverage                                                                                                                                                                                                                                                           |
| throughput   | 16211.6 tok/s | at CONC 446, accept len 3.51 from the speculative config (synthetic, as the server)                                                                                                                                                                                                                                 |
| ITL          | 27.511 ms     | forward time / accept len -- a floor, the non-forward part is not counted                                                                                                                                                                                                                                           |

## Top kernels -- one step

| rank | API                                                                                                     | ms     | Kineto ms | share | calls | collective | target | hottest kernel                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     |
|------|---------------------------------------------------------------------------------------------------------|--------|-----------|-------|-------|------------|--------|------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| 1    | `aiter::fused_moe_ → aiter.ops.flydsl.kernels.tensor_shim._run_compiled:318`                            | 27.875 | 28.269    | 30.9% | 80    |            | yes    | `mfma_moe1_silu_mul_afp8_wfp4_fp8_t64x128x256_pm1_fp8q_sort_async_gui_v2out_v33.kd`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                |
| 2    | `vllm::moe_forward_shared → vllm.distributed.device_communicators.pynccl_wrapper.ncclReduceScatter:548` | 11.813 | 11.813    | 13.1% | 40    | yes        |        | `ncclDevKernel_Generic_1(ncclDevKernelArgsStorage<4096ul>) [clone .kd]`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                            |
| 3    | `vllm::moe_forward_shared → vllm.distributed.device_communicators.pynccl_wrapper.ncclGroupEnd:645`      | 11.394 | 11.394    | 12.6% | 40    | yes        |        | `ncclDevKernel_Generic_1(ncclDevKernelArgsStorage<4096ul>) [clone .kd]`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                            |
| 4    | `aiter::gemm_a8w8_blockscale_bpreshuffle → aiter.ops.flydsl.kernels.tensor_shim._run_compiled:318`      | 5.889  | 5.698     | 6.5%  | 130   |            | yes    | `flydsl_bpreshuffle_mxfp8_8w_256x256x128_F8_F8_B16_4x8_row_wb32x32_k1280.kd`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       |
| 5    | `aiter.ops.triton.attention.sparse_mla._sparse_mla_fwd_gfx950_fp8:495`                                  | 4.234  | 4.292     | 4.7%  | 40    |            | yes    | `_sparse_mla_fp8_BLOCK_H_64_ROPE_TAIL_0_LAZY_LOG2_8_ADDR64_1_HEAD_BLOCKS_1.kd`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     |
| 6    | `aiter.ops.mega_mhc.mega_mhc:384 → aiter::_mega_mhc_stream_h5120`                                       | 3.872  | 5.508     | 4.3%  | 119   |            | yes    | `_ZN5aiter12_GLOBAL__N_115mega_mhc_kernelILi5120ELi10ELb0ELb1ELb0ELi16ELi0ELi2EEEvPKDF16bS3_PKfS5_S5_S3_iiPDF16bPfS7_S6_PhS8_S7_S5_S5_S3_S7_Pjifffffi.kd`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          |
| 7    | `aiter.ops.triton.attention.pa_mqa_logits_mxfp4.paged_mxfp4_mqa_logits:447`                             | 3.595  | 3.677     | 4.0%  | 8     |            | yes    | `_pa_mqa_logits_mxfp4_kernel_NUM_HEADS_32_HEAD_SIZE_128_PAGE_SIZE_128_BLOCK_KV_64_BLOCK_M_1_PRESHUFFLE_1_GATHER_1_BSCORE_0_BSCORE_BLOCK_8_DEPTH_2_UNROLL_1_M_CHUNK_0_MFMA_NONK_DIM_32_NUM_WARPS_1_HAS_KV_SPLIT_1_FOLD_ASM_0_RELU_ADD_0.kd`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         |
| 8    | `aiter::gemm_a8w8_blockscale_bpreshuffle → aiter.ops.flydsl.batched_gemm_a8w8_gfx950._launch:295`       | 3.467  | 3.501     | 3.8%  | 80    |            | yes    | `bmm_a8w8_mxscale_t128x256x128_w1x4_nb4_sk1_bd2_xcd_b1_s32_32x32.kd`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                               |
| 9    | `aiter::batched_gemm_a8w8_mxscale_bpreshuffle → aiter.ops.flydsl.batched_gemm_a8w8_gfx950._launch:295`  | 1.912  | 1.956     | 2.1%  | 40    |            |        | `bmm_a8w8_mxscale_t192x256x128_w1x4_nb4_sk1_bd2_xcd_b8_s32_32x32.kd`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                               |
| 10   | `aiter.tuned_gemm.torch_gemm:602 → aten::mm`                                                            | 1.321  | 1.512     | 1.5%  | 1     |            |        | `Cijk_Alik_Bljk_BBS_BH_Bias_HA_S_SAV_UserArgs_MT448x192x64_MI16x16x1_SN_LDSB0_AFC0_AG0_AGGSUA0_AGNTAB0_AFEM1_AFEM1_ASEM1_BL1_BS1_CD1_1_CLR1_CLS0_CADS0_DTLA0_DTLB0_DTLM0_DTVA0_DTVB0_DTVMXSA0_DTVMXSB0_DTVSM0_DPLB0_EPS0_ELFLR0_EMLLn1_FDSI0_GRPM1_GRVWA8_GRVWB8_GSU0_GSUAMB_GLS0_HPLR0_ISA950_ICIW0_IU1_K1_LDSTI0_LBSPPA0_LBSPPB0_LBSPPMXSA0_LBSPPMXSB0_LBSPPM0_LPA0_LPB0_LPMXSA0_LPMXSB0_LPM0_LRVWn1_LWPMn1_MIAV0_MIWT14_6_MXLIBL_MXSFNS_MO40_MGRIPM1_NTn1_NTA0_NTB0_NTC0_NTD0_NTE0_NTMXSA0_NTMXSB0_NTM0_NTWS0_NVn1_NVA0_NVB0_NVC0_NVD0_NVE0_NVMXSA0_NVMXSB0_NVM0_NVWS0_NEPBS0_NLCA1_NLCB1_ONLL1_PAP0_PGL0_PGR2_PLR1_PKA0_SGROB0_SIA3_SS0_SPO0_SRVW0_SSO0_SVW4_SK5_SKFTR0_SKFDPO0_SKWS0_SKXCCM0_SNLL0_SIP1_SGRO0_TDMI0_TDMIM0_TDMS0_TIN0_THn1_THA0_THB0_THC0_THD0_THE0_THMXSA0_THMXSB0_THM0_THWS0_TLDS1_TLDSMn1_ULSGRO0_USL0_USLMX0_UDFMAC0_UIOFGRO0_UPLRP0_USFGRO0_USI1_VSn1_VWA1_VWB1_WSGRA0_WSGRB0_WS64_WG32_8_1_WGMXCCn1.kd` |

Kineto ms of each timed leaf row scaled to its graph time (factors 0.24..1.07, 1 collective-heavy row(s) clamped); collectives take the row's residual. Targets are the top 5 non-collective groups plus ties.

## Config

| item        | value                                                                                                                                                                                                                                                                                                                                                                                                                                       |
|-------------|---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| model       | `DeepseekV41ForCausalLM`  /models/DeepSeek-V4.1-Flash                                                                                                                                                                                                                                                                                                                                                                                       |
| layers      | 40 layers -- moe+c0 1 (0), moe+c0+engram 1 (1), moe+c2+kvsrc+indexer 2 (2,8), moe+c2 15 (3-7,9-13,15-19), moe+c2+kvsrc+indexer+engram 1 (14), moe+c1+kvsrc+indexer+late 1 (20), moe+c1+late 15 (21-23,25-27,29-31,33-35,37-39), moe+c1+indexer+late 4 (24,28,32,36)                                                                                                                                                                         |
| parallel    | TP 1, DP 2 (attention per DP rank), MoE experts TP-sharded 2 ways over DP x TP (naive DP dispatch/combine)                                                                                                                                                                                                                                                                                                                                  |
| batch       | CONC 446, 223 requests per DP rank x 6 query tokens = 1338 tokens/rank                                                                                                                                                                                                                                                                                                                                                                      |
| context     | ISL 173,000 per request                                                                                                                                                                                                                                                                                                                                                                                                                     |
| KV setup    | synthetic: vLLM bench forward's batch builder (no scheduler), disjoint blocks per request, random bytes < 0x7C in the case's blocks, no prefill forward                                                                                                                                                                                                                                                                                     |
| routing     | seeded balanced (AKLR draw, seed 1234) injected as router logits, correction bias zeroed                                                                                                                                                                                                                                                                                                                                                    |
| kv dtype    | `fp8_e4m3`                                                                                                                                                                                                                                                                                                                                                                                                                                  |
| spec        | dspark, 5 draft tokens; verify rows of 1+5 query tokens. The per-op rows are the target verify forward; the drafter is one `draft model` row.                                                                                                                                                                                                                                                                                               |
| weights     | `auto` load, quant `DeepseekV4FP8Config`                                                                                                                                                                                                                                                                                                                                                                                                    |
| env         | `AITER_ASM_DIR=/usr/local/lib/python3.12/dist-packages/aiter_meta/hsa/`, `AITER_BF16_FP8_MOE_BOUND=0`, `AITER_GPU_ARCHS=gfx950`, `AITER_JIT_DIR=/cache/aiter_jit`, `AITER_ROCM_ARCH=gfx942;gfx950`, `AITER_SITUV2_A4W4=1`, `AITER_TRITON_LOG_LEVEL=ERROR`, `VLLM_ROCM_QUICK_REDUCE_QUANTIZATION=NONE`, `VLLM_ROCM_USE_AITER=1`, `VLLM_ROCM_USE_AITER_MOE=1`, `VLLM_ROCM_USE_AITER_TRITON_SPARSE_MLA=True`, `VLLM_USE_BREAKABLE_CUDAGRAPH=1` |
| measurement | 10 graph replays per op; 20 calls per graph, more for a weight small enough to rotate over the 512 MB buffer, max over ranks                                                                                                                                                                                                                                                                                                                |

## Versions

| component | version                              |
|-----------|--------------------------------------|
| bench     | no git files-sha256 9f72fd5325b95512 |
| vllm      | 0.34.0rc1.dev897+g9c1d45c21          |
| aiter     | unknown                              |
| torch     | 2.13.0+rocm10.0.0                    |
| rocm      | 7.15.26333                           |
| triton    | 3.8.0                                |
| flydsl    | 0.4.2                                |
| tilelang  | 0.1.10                               |
| aklr      | absent                               |

## Memory, per rank

| component                                  | layers | block | dtype         | GB      |
|--------------------------------------------|--------|-------|---------------|---------|
| group 0 `MLAAttentionSpec`                 | 11     | 32    | float8_e4m3fn | 1195.71 |
| group 1 `MLAAttentionSpec`                 | 11     | 32    | float8_e4m3fn | 1195.71 |
| group 2 `MLAAttentionSpec`                 | 11     | 32    | float8_e4m3fn | 1195.71 |
| group 3 `MLAAttentionSpec`                 | 10     | 32    | float8_e4m3fn | 1087.01 |
| group 4 `MLAAttentionSpec`                 | 8      | 128   | float8_e4m3fn | 869.61  |
| group 5 `AttentionSpec`                    | 3      | 8     | float32       | 326.10  |
| **kv total** (storage, groups may alias)   |        |       |               | 5869.86 |
| weights on device                          |        |       |               | 151.19  |
| weights on host (Engram cpu_offload table) |        |       |               | 188.83  |
| **HBM**                                    |        |       |               | 287.98  |

- `--gpu-memory-utilization 0.95`; KV block pool 626,271 blocks (block ids shared by all groups)
- this case allocates 306,180 block ids, 48.9% of the pool
- KV bytes filled for the case: float8_e4m3fn 46.74 GB, uint8 6.11 GB, float32 0.02 GB

## Hotspots -- one step, all layers

| op / kernel | ms/step | share | kernel calls/step | profile GPU ms/step | % of module GPU | Python / dispatcher API |
| --- | --- | --- | --- | --- | --- | --- |
| `mlp.experts.<rest> :: top-k routing, DP dispatch all-gather, routed MXFP4 experts, combine reduce-scatter` | 53.316 | 59.0% |  |  |  |  |
|   ↳ `mfma_moe1_silu_mul_afp8_wfp4_fp8_t64x128x256_pm1_fp8q_sort_async_gui_v2out_v33.kd` |  |  | 40 | 18.198 | 33.86% | `aiter::fused_moe_ → aiter.ops.flydsl.kernels.tensor_shim._run_compiled:318` |
|   ↳ `ncclDevKernel_Generic_1(ncclDevKernelArgsStorage<4096ul>) [clone .kd]` |  |  | 40 | 11.813 | 21.98% | `vllm::moe_forward_shared → vllm.distributed.device_communicators.pynccl_wrapper.ncclReduceScatter:548` |
|   ↳ `ncclDevKernel_Generic_1(ncclDevKernelArgsStorage<4096ul>) [clone .kd]` |  |  | 40 | 11.394 | 21.20% | `vllm::moe_forward_shared → vllm.distributed.device_communicators.pynccl_wrapper.ncclGroupEnd:645` |
|   ↳ `gemm2_a4w4_port_hmax8192_imax1152_bm64_bn256_bk128_nt_atomic_a8_bhoist_apf_spart4x2_bf16lds_v2_biasabi7.kd` |  |  | 40 | 10.071 | 18.74% | `aiter::fused_moe_ → aiter.ops.flydsl.kernels.tensor_shim._run_compiled:318` |
|   ↳ `void vllm::moe::topkGatingSoftplusSqrt<6, 384, 4, 8, 64, false, int, int, float>(float const*, bool const*, float*, int,` |  |  | 40 | 0.633 | 1.18% | `vllm._custom_ops.topk_hash_softplus_sqrt:2365 → _moe_C::topk_softplus_sqrt` |
|   ↳ `void aiter::opus_moe_sorting_entry<aiter::MoeSortingMultiPhaseKernel_P23<aiter::MoeSortingProblemMp<int, float, unsigned` |  |  | 40 | 0.403 | 0.75% | `aiter.fused_moe._moe_sorting_impl:600 → aiter::moe_sorting_opus_fwd` |
|   ↳ `_ZN5aiter37dynamic_per_group_scaled_quant_kernelIDF16bDB8_Li32ELi32ELb0ELi64ELb1ELb0ELi0ELb0ELb0ELb0ELb0ELb0ELb0EEEvPT0_` |  |  | 40 | 0.373 | 0.69% | `aiter.ops.quant.per_1x32_mx_quant_hip:512 → aiter::dynamic_per_group_scaled_quant` |
|   ↳ `void at::native::vectorized_elementwise_kernel<8, at::native::CUDAFunctor_add<c10::BFloat16>, std::array<char*, 3ul> >(i` |  |  | 40 | 0.313 | 0.58% | `vllm.model_executor.layers.fused_moe.runner.moe_runner.forward:737 → aten::add` |
|   ↳ `void aiter::mxfp4_moe_sort_kernel<256, 32, 24, 32>(unsigned char*, unsigned char*, int const*, int const*, int, int, int` |  |  | 40 | 0.219 | 0.41% | `aiter.ops.quant.fused_dynamic_mx_quant_moe_sort:1132 → aiter::mxfp4_moe_sort_hip` |
|   ↳ `void aiter::opus_moe_sorting_entry<aiter::MoeSortingMultiPhaseKernel_P0_v1<aiter::MoeSortingProblemMp<int, float, unsign` |  |  | 40 | 0.121 | 0.22% | `aiter.fused_moe._moe_sorting_impl:600 → aiter::moe_sorting_opus_fwd` |
|   ↳ `void aiter::opus_moe_sorting_entry<aiter::MoeSortingClearWorkspaceKernel<aiter::MoeSortingClearWorkspaceProblem<false, 1` |  |  | 40 | 0.104 | 0.19% | `aiter.fused_moe._moe_sorting_impl:600 → aiter::moe_sorting_opus_fwd` |
|   ↳ `void aiter::opus_moe_sorting_entry<aiter::MoeSortingMultiPhaseKernel_P1<aiter::MoeSortingProblemMp<int, float, unsigned ` |  |  | 40 | 0.101 | 0.19% | `aiter.fused_moe._moe_sorting_impl:600 → aiter::moe_sorting_opus_fwd` |
| `draft model` | 6.759 | 7.5% |  |  |  |  |
|   ↳ kernel profile unavailable |  |  |  |  |  |  |
| `attn.indexer_topk` | 4.728 | 5.2% |  |  |  |  |
|   ↳ `_pa_mqa_logits_mxfp4_kernel_NUM_HEADS_32_HEAD_SIZE_128_PAGE_SIZE_128_BLOCK_KV_64_BLOCK_M_1_PRESHUFFLE_1_GATHER_1_BSCORE_` |  |  | 4 | 1.346 | 27.83% | `aiter.ops.triton.attention.pa_mqa_logits_mxfp4.paged_mxfp4_mqa_logits:447` |
|   ↳ `_pa_mqa_logits_mxfp4_kernel_NUM_HEADS_32_HEAD_SIZE_128_PAGE_SIZE_64_BLOCK_KV_64_BLOCK_M_6_PRESHUFFLE_1_GATHER_0_BSCORE_0` |  |  | 3 | 1.317 | 27.23% | `aiter.ops.triton.attention.pa_mqa_logits_mxfp4.paged_mxfp4_mqa_logits:447` |
|   ↳ `radix_topk_one_block_decode_mixed_k512_b1024_w64_v0_s0.kd` |  |  | 8 | 1.054 | 21.80% | `aiter.ops.flydsl.kernels.tensor_shim._run_compiled:318` |
|   ↳ `_pa_mqa_logits_mxfp4_kernel_NUM_HEADS_32_HEAD_SIZE_128_PAGE_SIZE_128_BLOCK_KV_64_BLOCK_M_6_PRESHUFFLE_1_GATHER_0_BSCORE_` |  |  | 1 | 1.015 | 20.98% | `aiter.ops.triton.attention.pa_mqa_logits_mxfp4.paged_mxfp4_mqa_logits:447` |
|   ↳ `radix_topk_one_block_decode_mixed_k2048_b1024_w64_v0_s0.kd` |  |  | 1 | 0.065 | 1.35% | `aiter.ops.flydsl.kernels.tensor_shim._run_compiled:318` |
|   ↳ `void at::native::vectorized_elementwise_kernel<4, at::native::FillFunctor<int>, std::array<char*, 1ul> >(int, at::native` |  |  | 8 | 0.023 | 0.47% | `vllm.v1.attention.ops.rocm_paged_mxfp4_indexer._fill_topk_rows:464 → aten::fill_` |
|   ↳ `_remap_compact_topk_kernel.kd` |  |  | 4 | 0.016 | 0.33% | `vllm.v1.attention.ops.rocm_paged_mxfp4_indexer._remap_compact_topk:359` |
| `attn.mla` | 4.343 | 4.8% |  |  |  |  |
|   ↳ `_sparse_mla_fp8_BLOCK_H_64_ROPE_TAIL_0_LAZY_LOG2_8_ADDR64_1_HEAD_BLOCKS_1.kd` |  |  | 40 | 4.292 | 97.50% | `aiter.ops.triton.attention.sparse_mla._sparse_mla_fwd_gfx950_fp8:495` |
|   ↳ `_pack_global_topk_ragged_kernel.kd` |  |  | 8 | 0.043 | 0.97% | `vllm.models.deepseek_v41.amd.rocm._compute_global_topk_ragged_indices_and_indptr_old:248` |
|   ↳ `void rocprim::ROCPRIM_400600_NS::detail::trampoline_kernel<rocprim::ROCPRIM_400600_NS::default_config, rocprim::ROCPRIM_` |  |  | 8 | 0.027 | 0.62% | `vllm.models.deepseek_v41.amd.rocm._build_indptr_from_lengths:112 → aten::cumsum` |
|   ↳ `_compute_topk_lens_kernel.kd` |  |  | 8 | 0.023 | 0.52% | `vllm.models.deepseek_v41.amd.rocm._compute_global_topk_ragged_indices_and_indptr_old:248` |
|   ↳ `void at::native::vectorized_elementwise_kernel<4, at::native::FillFunctor<int>, std::array<char*, 1ul> >(int, at::native` |  |  | 8 | 0.017 | 0.39% | `vllm.models.deepseek_v41.amd.rocm._build_indptr_from_lengths:112 → aten::fill_` |
| `mlp.experts.shared_experts` | 3.060 | 3.4% |  |  |  |  |
|   ↳ `flydsl_mxpsh_96x256x128_F8_F8_B16_w0_x4_sk1_slrr_wb32x32_pf3.kd` |  |  | 40 | 1.655 | 55.23% | `aiter::gemm_a8w8_blockscale_bpreshuffle → aiter.ops.flydsl.kernels.tensor_shim._run_compiled:318` |
|   ↳ `flydsl_mxpsh_128x128x128_F8_F8_B16_w4_x4_sk1_slrr_wb32x32_pf3.kd` |  |  | 40 | 0.891 | 29.72% | `aiter::gemm_a8w8_blockscale_bpreshuffle → aiter.ops.flydsl.kernels.tensor_shim._run_compiled:318` |
|   ↳ `_silu_and_mul_mxfp8_kernel.kd` |  |  | 40 | 0.237 | 7.89% | `vllm.models.deepseek_v4.amd.silu_and_mul_mxfp8.silu_and_mul_mxfp8:74` |
|   ↳ `_kernel.kd` |  |  | 40 | 0.215 | 7.16% | `vllm::rocm_mxfp8_block32_gemm_quant → vllm.model_executor.layers.quantization.utils.mxfp8_utils._mxfp8_e4m3_quantize_triton:184` |
| `attn.wo_b` | 2.946 | 3.3% |  |  |  |  |
|   ↳ `bmm_a8w8_mxscale_t128x256x128_w1x4_nb4_sk1_bd2_xcd_b1_s32_32x32.kd` |  |  | 40 | 2.595 | 88.87% | `aiter::gemm_a8w8_blockscale_bpreshuffle → aiter.ops.flydsl.batched_gemm_a8w8_gfx950._launch:295` |
|   ↳ `_kernel.kd` |  |  | 40 | 0.325 | 11.13% | `vllm::rocm_mxfp8_block32_gemm_quant → vllm.model_executor.layers.quantization.utils.mxfp8_utils._mxfp8_e4m3_quantize_triton:184` |
| `attn.wq_b` | 2.937 | 3.3% |  |  |  |  |
|   ↳ `flydsl_bpreshuffle_mxfp8_8w_256x256x128_F8_F8_B16_4x8_row_wb32x32_k1280.kd` |  |  | 40 | 2.631 | 94.07% | `aiter::gemm_a8w8_blockscale_bpreshuffle → aiter.ops.flydsl.kernels.tensor_shim._run_compiled:318` |
|   ↳ `_kernel.kd` |  |  | 40 | 0.166 | 5.93% | `vllm::rocm_mxfp8_block32_gemm_quant → vllm.model_executor.layers.quantization.utils.mxfp8_utils._mxfp8_e4m3_quantize_triton:184` |
| `attn.wo_a` | 1.912 | 2.1% |  |  |  |  |
|   ↳ `bmm_a8w8_mxscale_t192x256x128_w1x4_nb4_sk1_bd2_xcd_b8_s32_32x32.kd` |  |  | 40 | 1.956 | 100.00% | `aiter::batched_gemm_a8w8_mxscale_bpreshuffle → aiter.ops.flydsl.batched_gemm_a8w8_gfx950._launch:295` |
| `mhc_attn :: mHC attention seam (post fold + pre + Sinkhorn + attn_norm, Mega-MHC)` | 1.745 | 1.9% |  |  |  |  |
|   ↳ `_ZN5aiter12_GLOBAL__N_115mega_mhc_kernelILi5120ELi10ELb1ELb1ELb0ELi16ELi0ELi2EEEvPKDF16bS3_PKfS5_S5_S3_iiPDF16bPfS7_S6_P` |  |  | 37 | 1.699 | 93.70% | `aiter.ops.mega_mhc.mega_mhc:384 → aiter::_mega_mhc_stream_h5120` |
|   ↳ `_ZN5aiter12_GLOBAL__N_115mega_mhc_kernelILi5120ELi10ELb1ELb0ELb0ELi16ELi0ELi2EEEvPKDF16bS3_PKfS5_S5_S3_iiPDF16bPfS7_S6_P` |  |  | 2 | 0.058 | 3.22% | `aiter.ops.mega_mhc.mega_mhc:384 → aiter::_mega_mhc_stream_h5120` |
|   ↳ `hc_prenorm_gemm_block_m_tilelang_kernel.kd` |  |  | 1 | 0.033 | 1.81% | `vllm::mhc_pre_delayed_tilelang → vllm.tilelang_utils.__init__.__call__:90` |
|   ↳ `mhc_pre_big_fuse_tilelang_kernel.kd` |  |  | 1 | 0.023 | 1.27% | `vllm::mhc_pre_delayed_tilelang → vllm.tilelang_utils.__init__.__call__:90` |
| `mhc_ffn :: mHC FFN seam (post fold + pre + Sinkhorn + ffn_norm, Mega-MHC)` | 1.710 | 1.9% |  |  |  |  |
|   ↳ `_ZN5aiter12_GLOBAL__N_115mega_mhc_kernelILi5120ELi10ELb0ELb1ELb0ELi16ELi0ELi2EEEvPKDF16bS3_PKfS5_S5_S3_iiPDF16bPfS7_S6_P` |  |  | 40 | 1.758 | 100.00% | `aiter.ops.mega_mhc.mega_mhc:384 → aiter::_mega_mhc_stream_h5120` |
| `logits` | 1.321 | 1.5% |  |  |  |  |
|   ↳ `Cijk_Alik_Bljk_BBS_BH_Bias_HA_S_SAV_UserArgs_MT448x192x64_MI16x16x1_SN_LDSB0_AFC0_AG0_AGGSUA0_AGNTAB0_AFEM1_AFEM1_ASEM1_` |  |  | 1 | 1.512 | 100.00% | `aiter.tuned_gemm.torch_gemm:602 → aten::mm` |
| `attn.kv_insert` | 1.276 | 1.4% |  |  |  |  |
|   ↳ `void vllm::deepseek_v4_fused_ops::fusedDeepseekV4FullCacheKernel<c10::BFloat16, true, true, false>(c10::BFloat16*, unsig` |  |  | 40 | 1.322 | 100.00% | `vllm.models.deepseek_v41.attention._fused_qnorm_rope_kv_insert:1132 → _C::fused_deepseek_v4_qnorm_rope_kv_rope_full_cache_fp8_insert` |
| `attn.wqkv_a` | 1.061 | 1.2% |  |  |  |  |
|   ↳ `bmm_a8w8_mxscale_t96x128x128_w1x4_nb4_sk1_bd2_xcd_b1_s32_32x32.kd` |  |  | 40 | 0.906 | 80.03% | `aiter::gemm_a8w8_blockscale_bpreshuffle → aiter.ops.flydsl.batched_gemm_a8w8_gfx950._launch:295` |
|   ↳ `_kernel.kd` |  |  | 40 | 0.226 | 19.97% | `vllm::rocm_mxfp8_block32_gemm_quant → vllm.model_executor.layers.quantization.utils.mxfp8_utils._mxfp8_e4m3_quantize_triton:184` |
| `mlp.experts.gate` | 0.780 | 0.9% |  |  |  |  |
|   ↳ `Cijk_Alik_Bljk_BSS_BH_Bias_S_HA_S_SAV_UserArgs_MT64x64x256_MI16x16x1_SN_LDSB1_AFC0_AG0_AGGSUA0_AGNTAB0_AFEM1_AFEM1_ASEM1` |  |  | 40 | 0.757 | 100.00% | `vllm.model_executor.layers.fused_moe.router.gate_linear.fp32_router_gemm_dispatch_impl:544 → aten::mm` |
| `engram` | 0.504 | 0.6% |  |  |  |  |
|   ↳ `flydsl_bpreshuffle_mxfp8_8w_256x256x128_F8_F8_B16_2x8_row_wb32x32_k6144.kd` |  |  | 2 | 0.411 | 83.75% | `aiter::gemm_a8w8_blockscale_bpreshuffle → aiter.ops.flydsl.kernels.tensor_shim._run_compiled:318` |
|   ↳ `_fused_engram_post_wkv_kernel.kd` |  |  | 2 | 0.066 | 13.54% | `vllm.models.deepseek_v41.common.engram._post_wkv:1972` |
|   ↳ `_kernel.kd` |  |  | 2 | 0.013 | 2.71% | `vllm::rocm_mxfp8_block32_gemm_quant → vllm.model_executor.layers.quantization.utils.mxfp8_utils._mxfp8_e4m3_quantize_triton:184` |
| `layer.<rest> :: glue between the seams (no kernel expected)` | 0.498 | 0.6% |  |  |  |  |
|   ↳ `_ZN5aiter12_GLOBAL__N_115mega_mhc_kernelILi5120ELi10ELb0ELb1ELb0ELi16ELi0ELi2EEEvPKDF16bS3_PKfS5_S5_S3_iiPDF16bPfS7_S6_P` |  |  | 40 | 1.992 | 94.45% | `aiter.ops.mega_mhc.mega_mhc:384 → aiter::_mega_mhc_stream_h5120` |
|   ↳ `void at::native::elementwise_kernel_manual_unroll<128, 8, at::native::gpu_kernel_impl_nocast<at::native::direct_copy_ker` |  |  | 1 | 0.054 | 2.56% | `vllm.models.deepseek_v41.amd.model.forward:385 → aten::copy_` |
|   ↳ `hc_prenorm_gemm_block_m_tilelang_kernel.kd` |  |  | 1 | 0.037 | 1.75% | `vllm::mhc_pre_delayed_tilelang → vllm.tilelang_utils.__init__.__call__:90` |
|   ↳ `mhc_pre_big_fuse_tilelang_kernel.kd` |  |  | 1 | 0.026 | 1.24% | `vllm::mhc_pre_delayed_tilelang → vllm.tilelang_utils.__init__.__call__:90` |
| `attn.<rest> :: attn-out alloc, stream fork/join, glue between the call sites` | 0.484 | 0.5% |  |  |  |  |
|   ↳ no exclusive GPU kernels (all in child rows) |  |  | 0 | 0.000 | n/a |  |
| `engram_lookup :: Engram host-table rows (cpu_offload) fetched from the model loop` | 0.466 | 0.5% |  |  |  |  |
|   ↳ `_engram_lookup_kernel.kd` |  |  | 2 | 0.466 | 100.00% | `vllm.models.deepseek_v41.common.engram.lookup:1324` |
| `attn.indexer` | 0.207 | 0.2% |  |  |  |  |
|   ↳ `flydsl_mxpsh_96x128x128_F8_F8_B16_w4_x4_sk1_slrr_wb32x32_pf3.kd` |  |  | 8 | 0.110 | 50.82% | `aiter::gemm_a8w8_blockscale_bpreshuffle → aiter.ops.flydsl.kernels.tensor_shim._run_compiled:318` |
|   ↳ `_q_rope_mxfp4_quant_kernel_HEAD_SIZE_128_ROPE_DIM_64_BLOCK_H_16_HAS_WEIGHTS_1.kd` |  |  | 8 | 0.046 | 21.03% | `aiter.ops.triton.rope.q_rope_mxfp4_quant.q_rope_mxfp4_quant:30` |
|   ↳ `_kernel.kd` |  |  | 8 | 0.031 | 14.32% | `vllm::rocm_mxfp8_block32_gemm_quant → vllm.model_executor.layers.quantization.utils.mxfp8_utils._mxfp8_e4m3_quantize_triton:184` |
|   ↳ `hgemm_bf16_t16x64x64x6_ks1_w1x2x1_gm0_bias0_lnt_pft_0.kd` |  |  | 4 | 0.017 | 7.87% | `aiter::gemm_a16w16 → aiter.ops.flydsl.kernels.kernels_common.run_cached:206` |
|   ↳ `_k_norm_rope_mxfp4_cache_kernel_HEAD_SIZE_128_ROPE_DIM_64_COMPRESS_RATIO_2_PRESHUFFLE_1_N_PER_TILE_32.kd` |  |  | 3 | 0.009 | 4.34% | `aiter.ops.triton.fusions.k_norm_rope_mxfp4_cache.k_norm_rope_mxfp4_cache:16` |
|   ↳ `_k_norm_rope_mxfp4_cache_kernel_HEAD_SIZE_128_ROPE_DIM_64_COMPRESS_RATIO_1_PRESHUFFLE_1_N_PER_TILE_32.kd` |  |  | 1 | 0.003 | 1.61% | `aiter.ops.triton.fusions.k_norm_rope_mxfp4_cache.k_norm_rope_mxfp4_cache:16` |
| `attn.qkv_norm` | 0.173 | 0.2% |  |  |  |  |
|   ↳ `kernel.kd` |  |  | 40 | 0.205 | 100.00% | `vllm.model_executor.warmup.jit_warmup_triton_helper.launch:327` |
| `attn.compressor_kv` | 0.114 | 0.1% |  |  |  |  |
|   ↳ `Cijk_Alik_Bljk_BSS_BH_Bias_S_HA_S_SAV_UserArgs_MT128x96x128_MI16x16x1_SN_LDSB1_AFC0_AG0_AGGSUA0_AGNTAB0_AFEM1_AFEM1_ASEM` |  |  | 3 | 0.085 | 80.29% | `vllm.models.deepseek_v4.compressor.forward:205 → aten::mm` |
|   ↳ `Cijk_Alik_Bljk_BSS_BH_Bias_S_HA_S_SAV_UserArgs_MT64x96x128_MI16x16x1_SN_LDSB1_AFC0_AG0_AGGSUA0_AGNTAB0_AFEM1_AFEM1_ASEM1` |  |  | 1 | 0.021 | 19.71% | `vllm.models.deepseek_v4.compressor.forward:205 → aten::mm` |
| `hc_post` | 0.089 | 0.1% |  |  |  |  |
|   ↳ `_ZN5aiter15mhc_post_kernelIDF16bLi4ELi4ELi1024ELb0EEEvPT_S2_S2_PfS3_iiiii.kd` |  |  | 4 | 0.088 | 100.00% | `aiter.ops.mhc.mhc_post:787 → aiter::_mhc_post` |
| `attn.indexer_w` | 0.045 | 0.1% |  |  |  |  |
|   ↳ `hgemm_bf16_t32x32x64x9_kst4_w2x2x1_gm0_bias0_lnt_pft_0.kd` |  |  | 8 | 0.050 | 100.00% | `aiter::gemm_a16w16 → aiter.ops.flydsl.kernels.kernels_common.run_cached:206` |
| `mhc_post` | 0.045 | 0.0% |  |  |  |  |
|   ↳ `_ZN5aiter15mhc_post_kernelIDF16bLi4ELi4ELi1024ELb0EEEvPT_S2_S2_PfS3_iiiii.kd` |  |  | 2 | 0.046 | 100.00% | `aiter.ops.mhc.mhc_post:787 → aiter::_mhc_post` |
| `attn.compressor` | 0.018 | 0.0% |  |  |  |  |
|   ↳ `_fused_save_compress_norm_kernel.kd` |  |  | 4 | 0.021 | 100.00% | `vllm.models.deepseek_v41.common.ops.fused_compress_quant_cache.fused_save_compress_norm:22` |
| `embed_tokens` | 0.015 | 0.0% |  |  |  |  |
|   ↳ `void at::native::vectorized_gather_kernel<16, long>(char*, char*, long*, int, long, long, long, long, bool) [clone .kd]` |  |  | 2 | 0.011 | 55.29% | `torch.nn.functional.embedding:2503 → aten::gather` |
|   ↳ `void at::native::elementwise_kernel_manual_unroll<128, 4, at::native::gpu_kernel_impl<at::native::direct_copy_kernel_cud` |  |  | 2 | 0.009 | 44.71% | `vllm.model_executor.layers.vocab_parallel_embedding.forward:527 → aten::copy_` |
| `attn.compressor_insert` | 0.010 | 0.0% |  |  |  |  |
|   ↳ `_rope_plain_insert_kernel.kd` |  |  | 4 | 0.012 | 100.00% | `vllm.models.deepseek_v41.common.ops.fused_compress_quant_cache.rope_quant_insert:384` |
| `engram_hasher` | 0.007 | 0.0% |  |  |  |  |
|   ↳ `_hash_ids_kernel.kd` |  |  | 1 | 0.008 | 100.00% | `vllm.models.deepseek_v41.common.engram.forward:445` |
| `norm` | 0.006 | 0.0% |  |  |  |  |
|   ↳ `void vllm::rms_norm_kernel<c10::BFloat16, 8, 2, true>(c10::BFloat16*, c10::BFloat16 const*, long, long, long, long, long` |  |  | 1 | 0.007 | 100.00% | `vllm.kernels.vllm_c.rms_norm:23 → _C::rms_norm` |
| `input_layernorm` | 0.006 | 0.0% |  |  |  |  |
|   ↳ `void vllm::rms_norm_kernel<c10::BFloat16, 8, 2, true>(c10::BFloat16*, c10::BFloat16 const*, long, long, long, long, long` |  |  | 1 | 0.007 | 100.00% | `vllm.kernels.vllm_c.rms_norm:23 → _C::rms_norm` |
| `engram_gather` | 0.000 | 0.0% |  |  |  |  |
|   ↳ **Incomplete kernel profile: global: RuntimeError: Kineto needs one module scope and GPU kernel/copy events** |  |  |  |  |  |  |
|   ↳ kernel profile unavailable |  |  |  |  |  |  |
| `mlp.<rest> :: reshape (no kernel expected)` | -0.251 | -0.3% |  |  |  |  |
|   ↳ no exclusive GPU kernels (all in child rows) |  |  | 0 | 0.000 | n/a |  |

Leaf rows only, so the shares add to 100%. A `<rest>` row is its parent minus the children listed under it (a difference of two measurements; it can read negative, do not act on small ones). Globals are multiplied by their calls per step (e.g. `hc_post` also runs for the DSpark aux hidden states).

Indented rows: the top Kineto GPU kernels of rank 0's standalone eager replay of the row (one sample per layer kind x its layer count), children with their own rows excluded. ms/step and share are graph timings; the profile columns are diagnostic.

## Per layer kind -- one step

### moe+c0 -- x1 layers

| op                                                                                                                | ms/call | ms/step |
|-------------------------------------------------------------------------------------------------------------------|---------|---------|
| `layer`                                                                                                           | 1.913   | 1.913   |
| `  input_layernorm`                                                                                               | 0.006   | 0.006   |
| `  mhc_attn :: mHC attention seam (post fold + pre + Sinkhorn + attn_norm, Mega-MHC)`                             | 0.055   | 0.055   |
| `  attn`                                                                                                          | 0.313   | 0.313   |
| `    attn.wqkv_a`                                                                                                 | 0.027   | 0.027   |
| `    attn.qkv_norm`                                                                                               | 0.004   | 0.004   |
| `    attn.wq_b`                                                                                                   | 0.072   | 0.072   |
| `    attn.kv_insert`                                                                                              | 0.032   | 0.032   |
| `    attn.mla`                                                                                                    | 0.046   | 0.046   |
| `    attn.wo_a`                                                                                                   | 0.049   | 0.049   |
| `    attn.wo_b`                                                                                                   | 0.075   | 0.075   |
| `    attn.<rest> :: attn-out alloc, stream fork/join, glue between the call sites`                                | 0.008   | 0.008   |
| `  mhc_ffn :: mHC FFN seam (post fold + pre + Sinkhorn + ffn_norm, Mega-MHC)`                                     | 0.043   | 0.043   |
| `  mlp`                                                                                                           | 1.421   | 1.421   |
| `    mlp.experts`                                                                                                 | 1.403   | 1.403   |
| `      mlp.experts.gate`                                                                                          | 0.019   | 0.019   |
| `      mlp.experts.shared_experts`                                                                                | 0.076   | 0.076   |
| `      mlp.experts.<rest> :: top-k routing, DP dispatch all-gather, routed MXFP4 experts, combine reduce-scatter` | 1.308   | 1.308   |
| `    mlp.<rest> :: reshape (no kernel expected)`                                                                  | 0.018   | 0.018   |
| `  layer.<rest> :: glue between the seams (no kernel expected)`                                                   | 0.076   | 0.076   |

### moe+c0+engram -- x1 layers

| op                                                                                                                | ms/call | ms/step |
|-------------------------------------------------------------------------------------------------------------------|---------|---------|
| `layer`                                                                                                           | 2.083   | 2.083   |
| `  engram`                                                                                                        | 0.252   | 0.252   |
| `  mhc_attn :: mHC attention seam (post fold + pre + Sinkhorn + attn_norm, Mega-MHC)`                             | 0.028   | 0.028   |
| `  mhc_post`                                                                                                      | 0.022   | 0.022   |
| `  attn`                                                                                                          | 0.314   | 0.314   |
| `    attn.wqkv_a`                                                                                                 | 0.027   | 0.027   |
| `    attn.qkv_norm`                                                                                               | 0.004   | 0.004   |
| `    attn.wq_b`                                                                                                   | 0.074   | 0.074   |
| `    attn.kv_insert`                                                                                              | 0.032   | 0.032   |
| `    attn.mla`                                                                                                    | 0.046   | 0.046   |
| `    attn.wo_a`                                                                                                   | 0.048   | 0.048   |
| `    attn.wo_b`                                                                                                   | 0.075   | 0.075   |
| `    attn.<rest> :: attn-out alloc, stream fork/join, glue between the call sites`                                | 0.009   | 0.009   |
| `  mhc_ffn :: mHC FFN seam (post fold + pre + Sinkhorn + ffn_norm, Mega-MHC)`                                     | 0.043   | 0.043   |
| `  mlp`                                                                                                           | 1.407   | 1.407   |
| `    mlp.experts`                                                                                                 | 1.436   | 1.436   |
| `      mlp.experts.gate`                                                                                          | 0.019   | 0.019   |
| `      mlp.experts.shared_experts`                                                                                | 0.076   | 0.076   |
| `      mlp.experts.<rest> :: top-k routing, DP dispatch all-gather, routed MXFP4 experts, combine reduce-scatter` | 1.341   | 1.341   |
| `    mlp.<rest> :: reshape (no kernel expected)`                                                                  | -0.028  | -0.028  |
| `  layer.<rest> :: glue between the seams (no kernel expected)`                                                   | 0.016   | 0.016   |
| `engram_lookup :: Engram host-table rows (cpu_offload) fetched from the model loop`                               | 0.233   | 0.233   |

### moe+c2+kvsrc+indexer -- x2 layers

| op                                                                                                                | ms/call | ms/step |
|-------------------------------------------------------------------------------------------------------------------|---------|---------|
| `layer`                                                                                                           | 2.585   | 5.170   |
| `  mhc_attn :: mHC attention seam (post fold + pre + Sinkhorn + attn_norm, Mega-MHC)`                             | 0.044   | 0.088   |
| `  attn`                                                                                                          | 1.059   | 2.119   |
| `    attn.wqkv_a`                                                                                                 | 0.027   | 0.053   |
| `    attn.compressor_kv`                                                                                          | 0.031   | 0.061   |
| `    attn.indexer_w`                                                                                              | 0.006   | 0.011   |
| `    attn.qkv_norm`                                                                                               | 0.004   | 0.009   |
| `    attn.wq_b`                                                                                                   | 0.072   | 0.144   |
| `    attn.kv_insert`                                                                                              | 0.032   | 0.063   |
| `    attn.compressor`                                                                                             | 0.005   | 0.010   |
| `    attn.compressor_insert`                                                                                      | 0.002   | 0.005   |
| `    attn.indexer`                                                                                                | 0.028   | 0.056   |
| `    attn.indexer_topk`                                                                                           | 0.605   | 1.211   |
| `    attn.mla`                                                                                                    | 0.117   | 0.234   |
| `    attn.wo_a`                                                                                                   | 0.048   | 0.097   |
| `    attn.wo_b`                                                                                                   | 0.073   | 0.147   |
| `    attn.<rest> :: attn-out alloc, stream fork/join, glue between the call sites`                                | 0.009   | 0.017   |
| `  mhc_ffn :: mHC FFN seam (post fold + pre + Sinkhorn + ffn_norm, Mega-MHC)`                                     | 0.043   | 0.085   |
| `  mlp`                                                                                                           | 1.408   | 2.816   |
| `    mlp.experts`                                                                                                 | 1.453   | 2.905   |
| `      mlp.experts.gate`                                                                                          | 0.020   | 0.039   |
| `      mlp.experts.shared_experts`                                                                                | 0.076   | 0.153   |
| `      mlp.experts.<rest> :: top-k routing, DP dispatch all-gather, routed MXFP4 experts, combine reduce-scatter` | 1.357   | 2.713   |
| `    mlp.<rest> :: reshape (no kernel expected)`                                                                  | -0.044  | -0.089  |
| `  layer.<rest> :: glue between the seams (no kernel expected)`                                                   | 0.030   | 0.061   |

### moe+c2 -- x15 layers

| op                                                                                                                | ms/call | ms/step |
|-------------------------------------------------------------------------------------------------------------------|---------|---------|
| `layer`                                                                                                           | 1.893   | 28.390  |
| `  mhc_attn :: mHC attention seam (post fold + pre + Sinkhorn + attn_norm, Mega-MHC)`                             | 0.044   | 0.660   |
| `  attn`                                                                                                          | 0.376   | 5.636   |
| `    attn.wqkv_a`                                                                                                 | 0.027   | 0.398   |
| `    attn.qkv_norm`                                                                                               | 0.004   | 0.065   |
| `    attn.wq_b`                                                                                                   | 0.072   | 1.084   |
| `    attn.kv_insert`                                                                                              | 0.032   | 0.477   |
| `    attn.mla`                                                                                                    | 0.105   | 1.580   |
| `    attn.wo_a`                                                                                                   | 0.048   | 0.716   |
| `    attn.wo_b`                                                                                                   | 0.073   | 1.101   |
| `    attn.<rest> :: attn-out alloc, stream fork/join, glue between the call sites`                                | 0.014   | 0.215   |
| `  mhc_ffn :: mHC FFN seam (post fold + pre + Sinkhorn + ffn_norm, Mega-MHC)`                                     | 0.043   | 0.642   |
| `  mlp`                                                                                                           | 1.427   | 21.411  |
| `    mlp.experts`                                                                                                 | 1.450   | 21.749  |
| `      mlp.experts.gate`                                                                                          | 0.020   | 0.297   |
| `      mlp.experts.shared_experts`                                                                                | 0.077   | 1.156   |
| `      mlp.experts.<rest> :: top-k routing, DP dispatch all-gather, routed MXFP4 experts, combine reduce-scatter` | 1.353   | 20.296  |
| `    mlp.<rest> :: reshape (no kernel expected)`                                                                  | -0.023  | -0.338  |
| `  layer.<rest> :: glue between the seams (no kernel expected)`                                                   | 0.003   | 0.041   |

### moe+c2+kvsrc+indexer+engram -- x1 layers

| op                                                                                                                | ms/call | ms/step |
|-------------------------------------------------------------------------------------------------------------------|---------|---------|
| `layer`                                                                                                           | 2.823   | 2.823   |
| `  engram`                                                                                                        | 0.252   | 0.252   |
| `  mhc_attn :: mHC attention seam (post fold + pre + Sinkhorn + attn_norm, Mega-MHC)`                             | 0.028   | 0.028   |
| `  mhc_post`                                                                                                      | 0.023   | 0.023   |
| `  attn`                                                                                                          | 1.059   | 1.059   |
| `    attn.wqkv_a`                                                                                                 | 0.027   | 0.027   |
| `    attn.compressor_kv`                                                                                          | 0.031   | 0.031   |
| `    attn.indexer_w`                                                                                              | 0.006   | 0.006   |
| `    attn.qkv_norm`                                                                                               | 0.004   | 0.004   |
| `    attn.wq_b`                                                                                                   | 0.073   | 0.073   |
| `    attn.kv_insert`                                                                                              | 0.032   | 0.032   |
| `    attn.compressor`                                                                                             | 0.005   | 0.005   |
| `    attn.compressor_insert`                                                                                      | 0.002   | 0.002   |
| `    attn.indexer`                                                                                                | 0.028   | 0.028   |
| `    attn.indexer_topk`                                                                                           | 0.608   | 0.608   |
| `    attn.mla`                                                                                                    | 0.120   | 0.120   |
| `    attn.wo_a`                                                                                                   | 0.048   | 0.048   |
| `    attn.wo_b`                                                                                                   | 0.073   | 0.073   |
| `    attn.<rest> :: attn-out alloc, stream fork/join, glue between the call sites`                                | 0.003   | 0.003   |
| `  mhc_ffn :: mHC FFN seam (post fold + pre + Sinkhorn + ffn_norm, Mega-MHC)`                                     | 0.043   | 0.043   |
| `  mlp`                                                                                                           | 1.400   | 1.400   |
| `    mlp.experts`                                                                                                 | 1.435   | 1.435   |
| `      mlp.experts.gate`                                                                                          | 0.020   | 0.020   |
| `      mlp.experts.shared_experts`                                                                                | 0.076   | 0.076   |
| `      mlp.experts.<rest> :: top-k routing, DP dispatch all-gather, routed MXFP4 experts, combine reduce-scatter` | 1.340   | 1.340   |
| `    mlp.<rest> :: reshape (no kernel expected)`                                                                  | -0.035  | -0.035  |
| `  layer.<rest> :: glue between the seams (no kernel expected)`                                                   | 0.017   | 0.017   |
| `engram_lookup :: Engram host-table rows (cpu_offload) fetched from the model loop`                               | 0.233   | 0.233   |

### moe+c1+kvsrc+indexer+late -- x1 layers

| op                                                                                                                | ms/call | ms/step |
|-------------------------------------------------------------------------------------------------------------------|---------|---------|
| `layer`                                                                                                           | 3.279   | 3.279   |
| `  mhc_attn :: mHC attention seam (post fold + pre + Sinkhorn + attn_norm, Mega-MHC)`                             | 0.044   | 0.044   |
| `  attn`                                                                                                          | 1.798   | 1.798   |
| `    attn.wqkv_a`                                                                                                 | 0.027   | 0.027   |
| `    attn.compressor_kv`                                                                                          | 0.022   | 0.022   |
| `    attn.indexer_w`                                                                                              | 0.006   | 0.006   |
| `    attn.qkv_norm`                                                                                               | 0.004   | 0.004   |
| `    attn.wq_b`                                                                                                   | 0.074   | 0.074   |
| `    attn.kv_insert`                                                                                              | 0.031   | 0.031   |
| `    attn.compressor`                                                                                             | 0.002   | 0.002   |
| `    attn.compressor_insert`                                                                                      | 0.002   | 0.002   |
| `    attn.indexer`                                                                                                | 0.028   | 0.028   |
| `    attn.indexer_topk`                                                                                           | 1.354   | 1.354   |
| `    attn.mla`                                                                                                    | 0.122   | 0.122   |
| `    attn.wo_a`                                                                                                   | 0.048   | 0.048   |
| `    attn.wo_b`                                                                                                   | 0.074   | 0.074   |
| `    attn.<rest> :: attn-out alloc, stream fork/join, glue between the call sites`                                | 0.002   | 0.002   |
| `  mhc_ffn :: mHC FFN seam (post fold + pre + Sinkhorn + ffn_norm, Mega-MHC)`                                     | 0.043   | 0.043   |
| `  mlp`                                                                                                           | 1.408   | 1.408   |
| `    mlp.experts`                                                                                                 | 1.409   | 1.409   |
| `      mlp.experts.gate`                                                                                          | 0.019   | 0.019   |
| `      mlp.experts.shared_experts`                                                                                | 0.077   | 0.077   |
| `      mlp.experts.<rest> :: top-k routing, DP dispatch all-gather, routed MXFP4 experts, combine reduce-scatter` | 1.313   | 1.313   |
| `    mlp.<rest> :: reshape (no kernel expected)`                                                                  | -0.001  | -0.001  |
| `  layer.<rest> :: glue between the seams (no kernel expected)`                                                   | -0.013  | -0.013  |

### moe+c1+late -- x15 layers

| op                                                                                                                | ms/call | ms/step |
|-------------------------------------------------------------------------------------------------------------------|---------|---------|
| `layer`                                                                                                           | 1.905   | 28.571  |
| `  mhc_attn :: mHC attention seam (post fold + pre + Sinkhorn + attn_norm, Mega-MHC)`                             | 0.044   | 0.664   |
| `  attn`                                                                                                          | 0.381   | 5.711   |
| `    attn.wqkv_a`                                                                                                 | 0.026   | 0.396   |
| `    attn.qkv_norm`                                                                                               | 0.004   | 0.065   |
| `    attn.wq_b`                                                                                                   | 0.075   | 1.123   |
| `    attn.kv_insert`                                                                                              | 0.032   | 0.481   |
| `    attn.mla`                                                                                                    | 0.113   | 1.702   |
| `    attn.wo_a`                                                                                                   | 0.048   | 0.715   |
| `    attn.wo_b`                                                                                                   | 0.074   | 1.109   |
| `    attn.<rest> :: attn-out alloc, stream fork/join, glue between the call sites`                                | 0.008   | 0.119   |
| `  mhc_ffn :: mHC FFN seam (post fold + pre + Sinkhorn + ffn_norm, Mega-MHC)`                                     | 0.043   | 0.640   |
| `  mlp`                                                                                                           | 1.423   | 21.344  |
| `    mlp.experts`                                                                                                 | 1.407   | 21.112  |
| `      mlp.experts.gate`                                                                                          | 0.019   | 0.290   |
| `      mlp.experts.shared_experts`                                                                                | 0.076   | 1.138   |
| `      mlp.experts.<rest> :: top-k routing, DP dispatch all-gather, routed MXFP4 experts, combine reduce-scatter` | 1.312   | 19.684  |
| `    mlp.<rest> :: reshape (no kernel expected)`                                                                  | 0.015   | 0.232   |
| `  layer.<rest> :: glue between the seams (no kernel expected)`                                                   | 0.014   | 0.211   |

### moe+c1+indexer+late -- x4 layers

| op                                                                                                                | ms/call | ms/step |
|-------------------------------------------------------------------------------------------------------------------|---------|---------|
| `layer`                                                                                                           | 2.359   | 9.435   |
| `  mhc_attn :: mHC attention seam (post fold + pre + Sinkhorn + attn_norm, Mega-MHC)`                             | 0.044   | 0.177   |
| `  attn`                                                                                                          | 0.826   | 3.302   |
| `    attn.wqkv_a`                                                                                                 | 0.027   | 0.106   |
| `    attn.indexer_w`                                                                                              | 0.006   | 0.023   |
| `    attn.qkv_norm`                                                                                               | 0.004   | 0.017   |
| `    attn.wq_b`                                                                                                   | 0.073   | 0.292   |
| `    attn.kv_insert`                                                                                              | 0.032   | 0.128   |
| `    attn.indexer`                                                                                                | 0.023   | 0.094   |
| `    attn.indexer_topk`                                                                                           | 0.389   | 1.554   |
| `    attn.mla`                                                                                                    | 0.123   | 0.493   |
| `    attn.wo_a`                                                                                                   | 0.048   | 0.191   |
| `    attn.wo_b`                                                                                                   | 0.073   | 0.292   |
| `    attn.<rest> :: attn-out alloc, stream fork/join, glue between the call sites`                                | 0.028   | 0.111   |
| `  mhc_ffn :: mHC FFN seam (post fold + pre + Sinkhorn + ffn_norm, Mega-MHC)`                                     | 0.043   | 0.171   |
| `  mlp`                                                                                                           | 1.424   | 5.697   |
| `    mlp.experts`                                                                                                 | 1.427   | 5.706   |
| `      mlp.experts.gate`                                                                                          | 0.019   | 0.076   |
| `      mlp.experts.shared_experts`                                                                                | 0.077   | 0.309   |
| `      mlp.experts.<rest> :: top-k routing, DP dispatch all-gather, routed MXFP4 experts, combine reduce-scatter` | 1.330   | 5.321   |
| `    mlp.<rest> :: reshape (no kernel expected)`                                                                  | -0.002  | -0.010  |
| `  layer.<rest> :: glue between the seams (no kernel expected)`                                                   | 0.022   | 0.088   |

## Roll-up -- one step

| op                                        | x  | ms/call | ms/step |
|-------------------------------------------|----|---------|---------|
| moe+c0 layer                              | 1  | 1.913   | 1.913   |
| moe+c0+engram layer                       | 1  | 2.083   | 2.083   |
| moe+c0+engram engram_lookup               | 1  | 0.233   | 0.233   |
| moe+c2+kvsrc+indexer layer                | 2  | 2.585   | 5.170   |
| moe+c2 layer                              | 15 | 1.893   | 28.390  |
| moe+c2+kvsrc+indexer+engram layer         | 1  | 2.823   | 2.823   |
| moe+c2+kvsrc+indexer+engram engram_lookup | 1  | 0.233   | 0.233   |
| moe+c1+kvsrc+indexer+late layer           | 1  | 3.279   | 3.279   |
| moe+c1+late layer                         | 15 | 1.905   | 28.571  |
| moe+c1+indexer+late layer                 | 4  | 2.359   | 9.435   |
| embed_tokens                              | 2  | 0.008   | 0.015   |
| engram_hasher                             | 1  | 0.007   | 0.007   |
| engram_gather                             | 1  | 0.000   | 0.000   |
| hc_post                                   | 4  | 0.022   | 0.089   |
| norm                                      | 1  | 0.006   | 0.006   |
| logits                                    | 1  | 1.321   | 1.321   |

## Draft model -- per op

| draft op                     | ms/call | % of the draft model row |
|------------------------------|---------|--------------------------|
| `layer`                      | 1.342   | 19.9%                    |
| `mlp.experts`                | 0.973   | 14.4%                    |
| `mlp`                        | 0.971   | 14.4%                    |
| `attn`                       | 0.284   | 4.2%                     |
| `mlp.experts.shared_experts` | 0.067   | 1.0%                     |
| `attn.wo_b`                  | 0.063   | 0.9%                     |
| `attn.wq_b`                  | 0.063   | 0.9%                     |
| `attn.mla`                   | 0.050   | 0.7%                     |
| `attn.wo_a`                  | 0.046   | 0.7%                     |
| `mhc_ffn`                    | 0.041   | 0.6%                     |
| `attn.kv_insert`             | 0.027   | 0.4%                     |
| `mhc_attn`                   | 0.026   | 0.4%                     |
| `attn.wqkv_a`                | 0.022   | 0.3%                     |
| `mlp.experts.gate`           | 0.015   | 0.2%                     |
| `attn.qkv_norm`              | 0.004   | 0.1%                     |

The `draft model` row is the drafter's propose (all draft forwards of one step) timed under one graph (6.759 ms), not this table; these rows are one call each of the first draft layer's ops.

## Coverage

| layer kind                  | hook / call site not called | possible containing row |
|-----------------------------|-----------------------------|-------------------------|
| moe+c0                      | post_attention_layernorm    | layer.<rest>            |
| moe+c0                      | mhc_post                    | layer.<rest>            |
| moe+c0+engram               | input_layernorm             | layer.<rest>            |
| moe+c0+engram               | post_attention_layernorm    | layer.<rest>            |
| moe+c2+kvsrc+indexer        | input_layernorm             | layer.<rest>            |
| moe+c2+kvsrc+indexer        | post_attention_layernorm    | layer.<rest>            |
| moe+c2+kvsrc+indexer        | mhc_post                    | layer.<rest>            |
| moe+c2                      | input_layernorm             | layer.<rest>            |
| moe+c2                      | post_attention_layernorm    | layer.<rest>            |
| moe+c2                      | mhc_post                    | layer.<rest>            |
| moe+c2+kvsrc+indexer+engram | input_layernorm             | layer.<rest>            |
| moe+c2+kvsrc+indexer+engram | post_attention_layernorm    | layer.<rest>            |
| moe+c1+kvsrc+indexer+late   | input_layernorm             | layer.<rest>            |
| moe+c1+kvsrc+indexer+late   | post_attention_layernorm    | layer.<rest>            |
| moe+c1+kvsrc+indexer+late   | mhc_post                    | layer.<rest>            |
| moe+c1+late                 | input_layernorm             | layer.<rest>            |
| moe+c1+late                 | post_attention_layernorm    | layer.<rest>            |
| moe+c1+late                 | mhc_post                    | layer.<rest>            |
| moe+c1+indexer+late         | input_layernorm             | layer.<rest>            |
| moe+c1+indexer+late         | post_attention_layernorm    | layer.<rest>            |
| moe+c1+indexer+late         | mhc_post                    | layer.<rest>            |

Hooked but never called during the recording forward: this layer kind does not run that op, or a fused kernel does the work without going through the module (vLLM DSv4.1 on gfx950: the Mega-MHC seam applies attn_norm / ffn_norm itself; the ROCm attention reads the preshuffled fused_wqa_wkv / wo_b weights directly, timed through their call sites instead).

## Operator shapes

`/out/iterations/shapeA_u173k_c446_r2/aklr_export/rank0/operator_shapes.conc446.json` (schema tool2-operator-shapes/1; per row: args, weights, derived M/N/K / experts / heads, calls and ms per step, top kernels)
