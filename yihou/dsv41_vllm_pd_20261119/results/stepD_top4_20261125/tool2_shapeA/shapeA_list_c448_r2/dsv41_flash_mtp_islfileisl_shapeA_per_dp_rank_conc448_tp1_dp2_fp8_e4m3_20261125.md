# dsv41_flash MTP decode profile (vLLM)

2026-11-25 16:17 UTC

## Summary

| metric       | value         | note                                                                                                                                                                                                                                                                                                                |
|--------------|---------------|---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| forward time | 97.363 ms     | target verify forward + logits (6 query tokens/request) and the DSpark drafter (all drafts accepted, vLLM bench forward's DraftBench), each under its own graph, summed. Not the whole step: sampling / rejection and the runner's CPU work are visible only under --full-step (run automatically after this pass). |
| roll-up      | 91.675 ms     | sum of the per-op leaf rows below + the draft model row                                                                                                                                                                                                                                                             |
| ratio        | 0.942         | roll-up / forward time; agreement does not prove coverage                                                                                                                                                                                                                                                           |
| throughput   | 16150.7 tok/s | at CONC 448, accept len 3.51 from the speculative config (synthetic, as the server)                                                                                                                                                                                                                                 |
| ITL          | 27.739 ms     | forward time / accept len -- a floor, the non-forward part is not counted                                                                                                                                                                                                                                           |

## Top kernels -- one step

| rank | API                                                                                                     | ms     | Kineto ms | share | calls | collective | target | hottest kernel                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     |
|------|---------------------------------------------------------------------------------------------------------|--------|-----------|-------|-------|------------|--------|------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| 1    | `aiter::fused_moe_ → aiter.ops.flydsl.kernels.tensor_shim._run_compiled:318`                            | 25.189 | 28.484    | 27.5% | 80    |            | yes    | `mfma_moe1_silu_mul_afp8_wfp4_fp8_t64x128x256_pm1_fp8q_sort_async_gui_v2out_v33.kd`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                |
| 2    | `vllm::moe_forward_shared → vllm.distributed.device_communicators.pynccl_wrapper.ncclGroupEnd:645`      | 13.345 | 13.345    | 14.6% | 40    | yes        |        | `ncclDevKernel_Generic_1(ncclDevKernelArgsStorage<4096ul>) [clone .kd]`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                            |
| 3    | `vllm::moe_forward_shared → vllm.distributed.device_communicators.pynccl_wrapper.ncclReduceScatter:548` | 12.878 | 12.878    | 14.0% | 40    | yes        |        | `ncclDevKernel_Generic_1(ncclDevKernelArgsStorage<4096ul>) [clone .kd]`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                            |
| 4    | `aiter::gemm_a8w8_blockscale_bpreshuffle → aiter.ops.flydsl.kernels.tensor_shim._run_compiled:318`      | 5.893  | 5.793     | 6.4%  | 130   |            | yes    | `flydsl_bpreshuffle_mxfp8_8w_256x256x128_F8_F8_B16_4x8_row_wb32x32_k1280.kd`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       |
| 5    | `aiter.ops.mega_mhc.mega_mhc:384 → aiter::_mega_mhc_stream_h5120`                                       | 4.521  | 5.503     | 4.9%  | 119   |            | yes    | `_ZN5aiter12_GLOBAL__N_115mega_mhc_kernelILi5120ELi10ELb0ELb1ELb0ELi16ELi0ELi2EEEvPKDF16bS3_PKfS5_S5_S3_iiPDF16bPfS7_S6_PhS8_S7_S5_S5_S3_S7_Pjifffffi.kd`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          |
| 6    | `aiter.ops.triton.attention.sparse_mla._sparse_mla_fwd_gfx950_fp8:495`                                  | 4.318  | 4.336     | 4.7%  | 40    |            | yes    | `_sparse_mla_fp8_BLOCK_H_64_ROPE_TAIL_0_LAZY_LOG2_8_ADDR64_1_HEAD_BLOCKS_1.kd`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     |
| 7    | `aiter.ops.triton.attention.pa_mqa_logits_mxfp4.paged_mxfp4_mqa_logits:447`                             | 3.700  | 3.745     | 4.0%  | 8     |            | yes    | `_pa_mqa_logits_mxfp4_kernel_NUM_HEADS_32_HEAD_SIZE_128_PAGE_SIZE_128_BLOCK_KV_64_BLOCK_M_1_PRESHUFFLE_1_GATHER_1_BSCORE_0_BSCORE_BLOCK_8_DEPTH_2_UNROLL_1_M_CHUNK_0_MFMA_NONK_DIM_32_NUM_WARPS_1_HAS_KV_SPLIT_1_FOLD_ASM_0_RELU_ADD_0.kd`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         |
| 8    | `aiter::gemm_a8w8_blockscale_bpreshuffle → aiter.ops.flydsl.batched_gemm_a8w8_gfx950._launch:295`       | 3.544  | 3.589     | 3.9%  | 80    |            | yes    | `bmm_a8w8_mxscale_t128x256x128_w1x4_nb4_sk1_bd2_xcd_b1_s32_32x32.kd`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                               |
| 9    | `aiter::batched_gemm_a8w8_mxscale_bpreshuffle → aiter.ops.flydsl.batched_gemm_a8w8_gfx950._launch:295`  | 1.932  | 1.986     | 2.1%  | 40    |            |        | `bmm_a8w8_mxscale_t192x256x128_w1x4_nb4_sk1_bd2_xcd_b8_s32_32x32.kd`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                               |
| 10   | `aiter.tuned_gemm.torch_gemm:602 → aten::mm`                                                            | 1.331  | 1.514     | 1.5%  | 1     |            |        | `Cijk_Alik_Bljk_BBS_BH_Bias_HA_S_SAV_UserArgs_MT448x192x64_MI16x16x1_SN_LDSB0_AFC0_AG0_AGGSUA0_AGNTAB0_AFEM1_AFEM1_ASEM1_BL1_BS1_CD1_1_CLR1_CLS0_CADS0_DTLA0_DTLB0_DTLM0_DTVA0_DTVB0_DTVMXSA0_DTVMXSB0_DTVSM0_DPLB0_EPS0_ELFLR0_EMLLn1_FDSI0_GRPM1_GRVWA8_GRVWB8_GSU0_GSUAMB_GLS0_HPLR0_ISA950_ICIW0_IU1_K1_LDSTI0_LBSPPA0_LBSPPB0_LBSPPMXSA0_LBSPPMXSB0_LBSPPM0_LPA0_LPB0_LPMXSA0_LPMXSB0_LPM0_LRVWn1_LWPMn1_MIAV0_MIWT14_6_MXLIBL_MXSFNS_MO40_MGRIPM1_NTn1_NTA0_NTB0_NTC0_NTD0_NTE0_NTMXSA0_NTMXSB0_NTM0_NTWS0_NVn1_NVA0_NVB0_NVC0_NVD0_NVE0_NVMXSA0_NVMXSB0_NVM0_NVWS0_NEPBS0_NLCA1_NLCB1_ONLL1_PAP0_PGL0_PGR2_PLR1_PKA0_SGROB0_SIA3_SS0_SPO0_SRVW0_SSO0_SVW4_SK5_SKFTR0_SKFDPO0_SKWS0_SKXCCM0_SNLL0_SIP1_SGRO0_TDMI0_TDMIM0_TDMS0_TIN0_THn1_THA0_THB0_THC0_THD0_THE0_THMXSA0_THMXSB0_THM0_THWS0_TLDS1_TLDSMn1_ULSGRO0_USL0_USLMX0_UDFMAC0_UIOFGRO0_UPLRP0_USFGRO0_USI1_VSn1_VWA1_VWB1_WSGRA0_WSGRB0_WS64_WG32_8_1_WGMXCCn1.kd` |

Kineto ms of each timed leaf row scaled to its graph time (factors 0.52..1.14, 1 collective-heavy row(s) clamped); collectives take the row's residual. Targets are the top 5 non-collective groups plus ties.

## Config

| item        | value                                                                                                                                                                                                                                                                                                                                                                                                                                       |
|-------------|---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| model       | `DeepseekV41ForCausalLM`  /models/DeepSeek-V4.1-Flash                                                                                                                                                                                                                                                                                                                                                                                       |
| layers      | 40 layers -- moe+c0 1 (0), moe+c0+engram 1 (1), moe+c2+kvsrc+indexer 2 (2,8), moe+c2 15 (3-7,9-13,15-19), moe+c2+kvsrc+indexer+engram 1 (14), moe+c1+kvsrc+indexer+late 1 (20), moe+c1+late 15 (21-23,25-27,29-31,33-35,37-39), moe+c1+indexer+late 4 (24,28,32,36)                                                                                                                                                                         |
| parallel    | TP 1, DP 2 (attention per DP rank), MoE experts TP-sharded 2 ways over DP x TP (naive DP dispatch/combine)                                                                                                                                                                                                                                                                                                                                  |
| batch       | CONC 448, 224 requests per DP rank x 6 query tokens = 1344 tokens/rank                                                                                                                                                                                                                                                                                                                                                                      |
| context     | per-request list `../presets/isl_shapeA_per_dp_rank.txt`: mean 174,338, 106,822..829,824                                                                                                                                                                                                                                                                                                                                                    |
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
| group 0 `MLAAttentionSpec`                 | 11     | 32    | float8_e4m3fn | 1195.24 |
| group 1 `MLAAttentionSpec`                 | 11     | 32    | float8_e4m3fn | 1195.24 |
| group 2 `MLAAttentionSpec`                 | 11     | 32    | float8_e4m3fn | 1195.24 |
| group 3 `MLAAttentionSpec`                 | 10     | 32    | float8_e4m3fn | 1086.58 |
| group 4 `MLAAttentionSpec`                 | 8      | 128   | float8_e4m3fn | 869.27  |
| group 5 `AttentionSpec`                    | 3      | 8     | float32       | 325.97  |
| **kv total** (storage, groups may alias)   |        |       |               | 5867.54 |
| weights on device                          |        |       |               | 151.19  |
| weights on host (Engram cpu_offload table) |        |       |               | 188.83  |
| **HBM**                                    |        |       |               | 287.98  |

- `--gpu-memory-utilization 0.95`; KV block pool 626,024 blocks (block ids shared by all groups)
- this case allocates 310,263 block ids, 49.6% of the pool
- KV bytes filled for the case: float8_e4m3fn 47.36 GB, uint8 6.19 GB, float32 0.02 GB

## Hotspots -- one step, all layers

| op / kernel | ms/step | share | kernel calls/step | profile GPU ms/step | % of module GPU | Python / dispatcher API |
| --- | --- | --- | --- | --- | --- | --- |
| `mlp.experts.<rest> :: top-k routing, DP dispatch all-gather, routed MXFP4 experts, combine reduce-scatter` | 53.459 | 58.3% |  |  |  |  |
|   ↳ `mfma_moe1_silu_mul_afp8_wfp4_fp8_t64x128x256_pm1_fp8q_sort_async_gui_v2out_v33.kd` |  |  | 40 | 18.593 | 32.61% | `aiter::fused_moe_ → aiter.ops.flydsl.kernels.tensor_shim._run_compiled:318` |
|   ↳ `ncclDevKernel_Generic_1(ncclDevKernelArgsStorage<4096ul>) [clone .kd]` |  |  | 40 | 13.345 | 23.40% | `vllm::moe_forward_shared → vllm.distributed.device_communicators.pynccl_wrapper.ncclGroupEnd:645` |
|   ↳ `ncclDevKernel_Generic_1(ncclDevKernelArgsStorage<4096ul>) [clone .kd]` |  |  | 40 | 12.878 | 22.58% | `vllm::moe_forward_shared → vllm.distributed.device_communicators.pynccl_wrapper.ncclReduceScatter:548` |
|   ↳ `gemm2_a4w4_port_hmax8192_imax1152_bm64_bn256_bk128_nt_atomic_a8_bhoist_apf_spart4x2_bf16lds_v2_biasabi7.kd` |  |  | 40 | 9.891 | 17.35% | `aiter::fused_moe_ → aiter.ops.flydsl.kernels.tensor_shim._run_compiled:318` |
|   ↳ `void vllm::moe::topkGatingSoftplusSqrt<6, 384, 4, 8, 64, false, int, int, float>(float const*, bool const*, float*, int,` |  |  | 40 | 0.654 | 1.15% | `vllm._custom_ops.topk_hash_softplus_sqrt:2365 → _moe_C::topk_softplus_sqrt` |
|   ↳ `void aiter::opus_moe_sorting_entry<aiter::MoeSortingMultiPhaseKernel_P23<aiter::MoeSortingProblemMp<int, float, unsigned` |  |  | 40 | 0.412 | 0.72% | `aiter.fused_moe._moe_sorting_impl:600 → aiter::moe_sorting_opus_fwd` |
|   ↳ `_ZN5aiter37dynamic_per_group_scaled_quant_kernelIDF16bDB8_Li32ELi32ELb0ELi64ELb1ELb0ELi0ELb0ELb0ELb0ELb0ELb0ELb0EEEvPT0_` |  |  | 40 | 0.369 | 0.65% | `aiter.ops.quant.per_1x32_mx_quant_hip:512 → aiter::dynamic_per_group_scaled_quant` |
|   ↳ `void at::native::vectorized_elementwise_kernel<8, at::native::CUDAFunctor_add<c10::BFloat16>, std::array<char*, 3ul> >(i` |  |  | 40 | 0.306 | 0.54% | `vllm.model_executor.layers.fused_moe.runner.moe_runner.forward:737 → aten::add` |
|   ↳ `void aiter::mxfp4_moe_sort_kernel<256, 32, 24, 32>(unsigned char*, unsigned char*, int const*, int const*, int, int, int` |  |  | 40 | 0.240 | 0.42% | `aiter.ops.quant.fused_dynamic_mx_quant_moe_sort:1132 → aiter::mxfp4_moe_sort_hip` |
|   ↳ `void aiter::opus_moe_sorting_entry<aiter::MoeSortingMultiPhaseKernel_P0_v1<aiter::MoeSortingProblemMp<int, float, unsign` |  |  | 40 | 0.131 | 0.23% | `aiter.fused_moe._moe_sorting_impl:600 → aiter::moe_sorting_opus_fwd` |
|   ↳ `void aiter::opus_moe_sorting_entry<aiter::MoeSortingMultiPhaseKernel_P1<aiter::MoeSortingProblemMp<int, float, unsigned ` |  |  | 40 | 0.112 | 0.20% | `aiter.fused_moe._moe_sorting_impl:600 → aiter::moe_sorting_opus_fwd` |
|   ↳ `void aiter::opus_moe_sorting_entry<aiter::MoeSortingClearWorkspaceKernel<aiter::MoeSortingClearWorkspaceProblem<false, 1` |  |  | 40 | 0.090 | 0.16% | `aiter.fused_moe._moe_sorting_impl:600 → aiter::moe_sorting_opus_fwd` |
| `draft model` | 6.782 | 7.4% |  |  |  |  |
|   ↳ kernel profile unavailable |  |  |  |  |  |  |
| `attn.indexer_topk` | 4.979 | 5.4% |  |  |  |  |
|   ↳ `_pa_mqa_logits_mxfp4_kernel_NUM_HEADS_32_HEAD_SIZE_128_PAGE_SIZE_128_BLOCK_KV_64_BLOCK_M_1_PRESHUFFLE_1_GATHER_1_BSCORE_` |  |  | 4 | 1.351 | 26.81% | `aiter.ops.triton.attention.pa_mqa_logits_mxfp4.paged_mxfp4_mqa_logits:447` |
|   ↳ `_pa_mqa_logits_mxfp4_kernel_NUM_HEADS_32_HEAD_SIZE_128_PAGE_SIZE_64_BLOCK_KV_64_BLOCK_M_6_PRESHUFFLE_1_GATHER_0_BSCORE_0` |  |  | 3 | 1.320 | 26.21% | `aiter.ops.triton.attention.pa_mqa_logits_mxfp4.paged_mxfp4_mqa_logits:447` |
|   ↳ `radix_topk_one_block_decode_mixed_k512_b1024_w64_v0_s0.kd` |  |  | 8 | 1.188 | 23.57% | `aiter.ops.flydsl.kernels.tensor_shim._run_compiled:318` |
|   ↳ `_pa_mqa_logits_mxfp4_kernel_NUM_HEADS_32_HEAD_SIZE_128_PAGE_SIZE_128_BLOCK_KV_64_BLOCK_M_6_PRESHUFFLE_1_GATHER_0_BSCORE_` |  |  | 1 | 1.073 | 21.30% | `aiter.ops.triton.attention.pa_mqa_logits_mxfp4.paged_mxfp4_mqa_logits:447` |
|   ↳ `radix_topk_one_block_decode_mixed_k2048_b1024_w64_v0_s0.kd` |  |  | 1 | 0.071 | 1.41% | `aiter.ops.flydsl.kernels.tensor_shim._run_compiled:318` |
|   ↳ `void at::native::vectorized_elementwise_kernel<4, at::native::FillFunctor<int>, std::array<char*, 1ul> >(int, at::native` |  |  | 8 | 0.019 | 0.39% | `vllm.v1.attention.ops.rocm_paged_mxfp4_indexer._fill_topk_rows:464 → aten::fill_` |
|   ↳ `_remap_compact_topk_kernel.kd` |  |  | 4 | 0.016 | 0.32% | `vllm.v1.attention.ops.rocm_paged_mxfp4_indexer._remap_compact_topk:359` |
| `attn.mla` | 4.423 | 4.8% |  |  |  |  |
|   ↳ `_sparse_mla_fp8_BLOCK_H_64_ROPE_TAIL_0_LAZY_LOG2_8_ADDR64_1_HEAD_BLOCKS_1.kd` |  |  | 40 | 4.336 | 97.63% | `aiter.ops.triton.attention.sparse_mla._sparse_mla_fwd_gfx950_fp8:495` |
|   ↳ `_pack_global_topk_ragged_kernel.kd` |  |  | 8 | 0.038 | 0.86% | `vllm.models.deepseek_v41.amd.rocm._compute_global_topk_ragged_indices_and_indptr_old:248` |
|   ↳ `void rocprim::ROCPRIM_400600_NS::detail::trampoline_kernel<rocprim::ROCPRIM_400600_NS::default_config, rocprim::ROCPRIM_` |  |  | 8 | 0.029 | 0.66% | `vllm.models.deepseek_v41.amd.rocm._build_indptr_from_lengths:112 → aten::cumsum` |
|   ↳ `_compute_topk_lens_kernel.kd` |  |  | 8 | 0.022 | 0.50% | `vllm.models.deepseek_v41.amd.rocm._compute_global_topk_ragged_indices_and_indptr_old:248` |
|   ↳ `void at::native::vectorized_elementwise_kernel<4, at::native::FillFunctor<int>, std::array<char*, 1ul> >(int, at::native` |  |  | 8 | 0.016 | 0.36% | `vllm.models.deepseek_v41.amd.rocm._build_indptr_from_lengths:112 → aten::fill_` |
| `mlp.experts.shared_experts` | 3.067 | 3.3% |  |  |  |  |
|   ↳ `flydsl_mxpsh_96x256x128_F8_F8_B16_w0_x4_sk1_slrr_wb32x32_pf3.kd` |  |  | 40 | 1.677 | 55.60% | `aiter::gemm_a8w8_blockscale_bpreshuffle → aiter.ops.flydsl.kernels.tensor_shim._run_compiled:318` |
|   ↳ `flydsl_mxpsh_128x128x128_F8_F8_B16_w4_x4_sk1_slrr_wb32x32_pf3.kd` |  |  | 40 | 0.907 | 30.07% | `aiter::gemm_a8w8_blockscale_bpreshuffle → aiter.ops.flydsl.kernels.tensor_shim._run_compiled:318` |
|   ↳ `_silu_and_mul_mxfp8_kernel.kd` |  |  | 40 | 0.244 | 8.09% | `vllm.models.deepseek_v4.amd.silu_and_mul_mxfp8.silu_and_mul_mxfp8:74` |
|   ↳ `_kernel.kd` |  |  | 40 | 0.188 | 6.24% | `vllm::rocm_mxfp8_block32_gemm_quant → vllm.model_executor.layers.quantization.utils.mxfp8_utils._mxfp8_e4m3_quantize_triton:184` |
| `attn.wo_b` | 2.943 | 3.2% |  |  |  |  |
|   ↳ `bmm_a8w8_mxscale_t128x256x128_w1x4_nb4_sk1_bd2_xcd_b1_s32_32x32.kd` |  |  | 40 | 2.670 | 90.92% | `aiter::gemm_a8w8_blockscale_bpreshuffle → aiter.ops.flydsl.batched_gemm_a8w8_gfx950._launch:295` |
|   ↳ `_kernel.kd` |  |  | 40 | 0.267 | 9.08% | `vllm::rocm_mxfp8_block32_gemm_quant → vllm.model_executor.layers.quantization.utils.mxfp8_utils._mxfp8_e4m3_quantize_triton:184` |
| `attn.wq_b` | 2.924 | 3.2% |  |  |  |  |
|   ↳ `flydsl_bpreshuffle_mxfp8_8w_256x256x128_F8_F8_B16_4x8_row_wb32x32_k1280.kd` |  |  | 40 | 2.675 | 93.37% | `aiter::gemm_a8w8_blockscale_bpreshuffle → aiter.ops.flydsl.kernels.tensor_shim._run_compiled:318` |
|   ↳ `_kernel.kd` |  |  | 40 | 0.190 | 6.63% | `vllm::rocm_mxfp8_block32_gemm_quant → vllm.model_executor.layers.quantization.utils.mxfp8_utils._mxfp8_e4m3_quantize_triton:184` |
| `attn.wo_a` | 1.932 | 2.1% |  |  |  |  |
|   ↳ `bmm_a8w8_mxscale_t192x256x128_w1x4_nb4_sk1_bd2_xcd_b8_s32_32x32.kd` |  |  | 40 | 1.986 | 100.00% | `aiter::batched_gemm_a8w8_mxscale_bpreshuffle → aiter.ops.flydsl.batched_gemm_a8w8_gfx950._launch:295` |
| `mhc_attn :: mHC attention seam (post fold + pre + Sinkhorn + attn_norm, Mega-MHC)` | 1.803 | 2.0% |  |  |  |  |
|   ↳ `_ZN5aiter12_GLOBAL__N_115mega_mhc_kernelILi5120ELi10ELb1ELb1ELb0ELi16ELi0ELi2EEEvPKDF16bS3_PKfS5_S5_S3_iiPDF16bPfS7_S6_P` |  |  | 37 | 1.712 | 93.79% | `aiter.ops.mega_mhc.mega_mhc:384 → aiter::_mega_mhc_stream_h5120` |
|   ↳ `_ZN5aiter12_GLOBAL__N_115mega_mhc_kernelILi5120ELi10ELb1ELb0ELb0ELi16ELi0ELi2EEEvPKDF16bS3_PKfS5_S5_S3_iiPDF16bPfS7_S6_P` |  |  | 2 | 0.059 | 3.21% | `aiter.ops.mega_mhc.mega_mhc:384 → aiter::_mega_mhc_stream_h5120` |
|   ↳ `hc_prenorm_gemm_block_m_tilelang_kernel.kd` |  |  | 1 | 0.032 | 1.74% | `vllm::mhc_pre_delayed_tilelang → vllm.tilelang_utils.__init__.__call__:90` |
|   ↳ `mhc_pre_big_fuse_tilelang_kernel.kd` |  |  | 1 | 0.023 | 1.25% | `vllm::mhc_pre_delayed_tilelang → vllm.tilelang_utils.__init__.__call__:90` |
| `mhc_ffn :: mHC FFN seam (post fold + pre + Sinkhorn + ffn_norm, Mega-MHC)` | 1.747 | 1.9% |  |  |  |  |
|   ↳ `_ZN5aiter12_GLOBAL__N_115mega_mhc_kernelILi5120ELi10ELb0ELb1ELb0ELi16ELi0ELi2EEEvPKDF16bS3_PKfS5_S5_S3_iiPDF16bPfS7_S6_P` |  |  | 40 | 1.756 | 100.00% | `aiter.ops.mega_mhc.mega_mhc:384 → aiter::_mega_mhc_stream_h5120` |
| `logits` | 1.331 | 1.5% |  |  |  |  |
|   ↳ `Cijk_Alik_Bljk_BBS_BH_Bias_HA_S_SAV_UserArgs_MT448x192x64_MI16x16x1_SN_LDSB0_AFC0_AG0_AGGSUA0_AGNTAB0_AFEM1_AFEM1_ASEM1_` |  |  | 1 | 1.514 | 100.00% | `aiter.tuned_gemm.torch_gemm:602 → aten::mm` |
| `attn.kv_insert` | 1.290 | 1.4% |  |  |  |  |
|   ↳ `void vllm::deepseek_v4_fused_ops::fusedDeepseekV4FullCacheKernel<c10::BFloat16, true, true, false>(c10::BFloat16*, unsig` |  |  | 40 | 1.329 | 100.00% | `vllm.models.deepseek_v41.attention._fused_qnorm_rope_kv_insert:1132 → _C::fused_deepseek_v4_qnorm_rope_kv_rope_full_cache_fp8_insert` |
| `layer.<rest> :: glue between the seams (no kernel expected)` | 1.078 | 1.2% |  |  |  |  |
|   ↳ `_ZN5aiter12_GLOBAL__N_115mega_mhc_kernelILi5120ELi10ELb0ELb1ELb0ELi16ELi0ELi2EEEvPKDF16bS3_PKfS5_S5_S3_iiPDF16bPfS7_S6_P` |  |  | 40 | 1.977 | 95.15% | `aiter.ops.mega_mhc.mega_mhc:384 → aiter::_mega_mhc_stream_h5120` |
|   ↳ `void at::native::elementwise_kernel_manual_unroll<128, 8, at::native::gpu_kernel_impl_nocast<at::native::direct_copy_ker` |  |  | 1 | 0.047 | 2.27% | `vllm.models.deepseek_v41.amd.model.forward:385 → aten::copy_` |
|   ↳ `hc_prenorm_gemm_block_m_tilelang_kernel.kd` |  |  | 1 | 0.031 | 1.48% | `vllm::mhc_pre_delayed_tilelang → vllm.tilelang_utils.__init__.__call__:90` |
|   ↳ `mhc_pre_big_fuse_tilelang_kernel.kd` |  |  | 1 | 0.023 | 1.11% | `vllm::mhc_pre_delayed_tilelang → vllm.tilelang_utils.__init__.__call__:90` |
| `attn.wqkv_a` | 1.055 | 1.2% |  |  |  |  |
|   ↳ `bmm_a8w8_mxscale_t96x128x128_w1x4_nb4_sk1_bd2_xcd_b1_s32_32x32.kd` |  |  | 40 | 0.919 | 82.30% | `aiter::gemm_a8w8_blockscale_bpreshuffle → aiter.ops.flydsl.batched_gemm_a8w8_gfx950._launch:295` |
|   ↳ `_kernel.kd` |  |  | 40 | 0.198 | 17.70% | `vllm::rocm_mxfp8_block32_gemm_quant → vllm.model_executor.layers.quantization.utils.mxfp8_utils._mxfp8_e4m3_quantize_triton:184` |
| `mlp.experts.gate` | 0.767 | 0.8% |  |  |  |  |
|   ↳ `Cijk_Alik_Bljk_BSS_BH_Bias_S_HA_S_SAV_UserArgs_MT64x64x256_MI16x16x1_SN_LDSB1_AFC0_AG0_AGGSUA0_AGNTAB0_AFEM1_AFEM1_ASEM1` |  |  | 40 | 0.744 | 100.00% | `vllm.model_executor.layers.fused_moe.router.gate_linear.fp32_router_gemm_dispatch_impl:544 → aten::mm` |
| `attn.<rest> :: attn-out alloc, stream fork/join, glue between the call sites` | 0.524 | 0.6% |  |  |  |  |
|   ↳ no exclusive GPU kernels (all in child rows) |  |  | 0 | 0.000 | n/a |  |
| `engram` | 0.507 | 0.6% |  |  |  |  |
|   ↳ `flydsl_bpreshuffle_mxfp8_8w_256x256x128_F8_F8_B16_2x8_row_wb32x32_k6144.kd` |  |  | 2 | 0.423 | 84.04% | `aiter::gemm_a8w8_blockscale_bpreshuffle → aiter.ops.flydsl.kernels.tensor_shim._run_compiled:318` |
|   ↳ `_fused_engram_post_wkv_kernel.kd` |  |  | 2 | 0.068 | 13.51% | `vllm.models.deepseek_v41.common.engram._post_wkv:1972` |
|   ↳ `_kernel.kd` |  |  | 2 | 0.012 | 2.45% | `vllm::rocm_mxfp8_block32_gemm_quant → vllm.model_executor.layers.quantization.utils.mxfp8_utils._mxfp8_e4m3_quantize_triton:184` |
| `engram_lookup :: Engram host-table rows (cpu_offload) fetched from the model loop` | 0.487 | 0.5% |  |  |  |  |
|   ↳ `_engram_lookup_kernel.kd` |  |  | 2 | 0.459 | 100.00% | `vllm.models.deepseek_v41.common.engram.lookup:1324` |
| `attn.indexer` | 0.207 | 0.2% |  |  |  |  |
|   ↳ `flydsl_mxpsh_96x128x128_F8_F8_B16_w4_x4_sk1_slrr_wb32x32_pf3.kd` |  |  | 8 | 0.110 | 53.30% | `aiter::gemm_a8w8_blockscale_bpreshuffle → aiter.ops.flydsl.kernels.tensor_shim._run_compiled:318` |
|   ↳ `_q_rope_mxfp4_quant_kernel_HEAD_SIZE_128_ROPE_DIM_64_BLOCK_H_16_HAS_WEIGHTS_1.kd` |  |  | 8 | 0.042 | 20.19% | `aiter.ops.triton.rope.q_rope_mxfp4_quant.q_rope_mxfp4_quant:30` |
|   ↳ `_kernel.kd` |  |  | 8 | 0.027 | 13.29% | `vllm::rocm_mxfp8_block32_gemm_quant → vllm.model_executor.layers.quantization.utils.mxfp8_utils._mxfp8_e4m3_quantize_triton:184` |
|   ↳ `hgemm_bf16_t16x64x64x6_ks1_w1x2x1_gm0_bias0_lnt_pft_0.kd` |  |  | 4 | 0.016 | 7.54% | `aiter::gemm_a16w16 → aiter.ops.flydsl.kernels.kernels_common.run_cached:206` |
|   ↳ `_k_norm_rope_mxfp4_cache_kernel_HEAD_SIZE_128_ROPE_DIM_64_COMPRESS_RATIO_2_PRESHUFFLE_1_N_PER_TILE_32.kd` |  |  | 3 | 0.009 | 4.29% | `aiter.ops.triton.fusions.k_norm_rope_mxfp4_cache.k_norm_rope_mxfp4_cache:16` |
|   ↳ `_k_norm_rope_mxfp4_cache_kernel_HEAD_SIZE_128_ROPE_DIM_64_COMPRESS_RATIO_1_PRESHUFFLE_1_N_PER_TILE_32.kd` |  |  | 1 | 0.003 | 1.40% | `aiter.ops.triton.fusions.k_norm_rope_mxfp4_cache.k_norm_rope_mxfp4_cache:16` |
| `attn.qkv_norm` | 0.174 | 0.2% |  |  |  |  |
|   ↳ `kernel.kd` |  |  | 40 | 0.196 | 100.00% | `vllm.model_executor.warmup.jit_warmup_triton_helper.launch:327` |
| `attn.compressor_kv` | 0.111 | 0.1% |  |  |  |  |
|   ↳ `Cijk_Alik_Bljk_BSS_BH_Bias_S_HA_S_SAV_UserArgs_MT128x224x64_MI16x16x1_SN_LDSB1_AFC0_AG0_AGGSUA0_AGNTAB0_AFEM1_AFEM1_ASEM` |  |  | 3 | 0.068 | 61.62% | `vllm.models.deepseek_v4.compressor.forward:205 → aten::mm` |
|   ↳ `Cijk_SS_BiasS_HAS_ScaleAlphaVec_PostGSU8_VW4.kd` |  |  | 3 | 0.021 | 19.44% | `vllm.models.deepseek_v4.compressor.forward:205 → aten::mm` |
|   ↳ `Cijk_Alik_Bljk_BSS_BH_Bias_S_HA_S_SAV_UserArgs_MT64x96x128_MI16x16x1_SN_LDSB1_AFC0_AG0_AGGSUA0_AGNTAB0_AFEM1_AFEM1_ASEM1` |  |  | 1 | 0.021 | 18.93% | `vllm.models.deepseek_v4.compressor.forward:205 → aten::mm` |
| `hc_post` | 0.089 | 0.1% |  |  |  |  |
|   ↳ `_ZN5aiter15mhc_post_kernelIDF16bLi4ELi4ELi1024ELb0EEEvPT_S2_S2_PfS3_iiiii.kd` |  |  | 4 | 0.085 | 100.00% | `aiter.ops.mhc.mhc_post:787 → aiter::_mhc_post` |
| `mhc_post` | 0.049 | 0.1% |  |  |  |  |
|   ↳ `_ZN5aiter15mhc_post_kernelIDF16bLi4ELi4ELi1024ELb0EEEvPT_S2_S2_PfS3_iiiii.kd` |  |  | 2 | 0.043 | 100.00% | `aiter.ops.mhc.mhc_post:787 → aiter::_mhc_post` |
| `attn.indexer_w` | 0.045 | 0.0% |  |  |  |  |
|   ↳ `hgemm_bf16_t32x32x64x9_kst4_w2x2x1_gm0_bias0_lnt_pft_0.kd` |  |  | 8 | 0.046 | 100.00% | `aiter::gemm_a16w16 → aiter.ops.flydsl.kernels.kernels_common.run_cached:206` |
| `attn.compressor` | 0.019 | 0.0% |  |  |  |  |
|   ↳ `_fused_save_compress_norm_kernel.kd` |  |  | 4 | 0.021 | 100.00% | `vllm.models.deepseek_v41.common.ops.fused_compress_quant_cache.fused_save_compress_norm:22` |
| `embed_tokens` | 0.016 | 0.0% |  |  |  |  |
|   ↳ `void at::native::vectorized_gather_kernel<16, long>(char*, char*, long*, int, long, long, long, long, bool) [clone .kd]` |  |  | 2 | 0.010 | 59.01% | `torch.nn.functional.embedding:2503 → aten::gather` |
|   ↳ `void at::native::elementwise_kernel_manual_unroll<128, 4, at::native::gpu_kernel_impl<at::native::direct_copy_kernel_cud` |  |  | 2 | 0.007 | 40.99% | `vllm.model_executor.layers.vocab_parallel_embedding.forward:527 → aten::copy_` |
| `attn.compressor_insert` | 0.010 | 0.0% |  |  |  |  |
|   ↳ `_rope_plain_insert_kernel.kd` |  |  | 4 | 0.011 | 100.00% | `vllm.models.deepseek_v41.common.ops.fused_compress_quant_cache.rope_quant_insert:384` |
| `engram_hasher` | 0.007 | 0.0% |  |  |  |  |
|   ↳ `_hash_ids_kernel.kd` |  |  | 1 | 0.007 | 100.00% | `vllm.models.deepseek_v41.common.engram.forward:445` |
| `norm` | 0.006 | 0.0% |  |  |  |  |
|   ↳ `void vllm::rms_norm_kernel<c10::BFloat16, 8, 2, true>(c10::BFloat16*, c10::BFloat16 const*, long, long, long, long, long` |  |  | 1 | 0.007 | 100.00% | `vllm.kernels.vllm_c.rms_norm:23 → _C::rms_norm` |
| `input_layernorm` | 0.006 | 0.0% |  |  |  |  |
|   ↳ `void vllm::rms_norm_kernel<c10::BFloat16, 8, 2, true>(c10::BFloat16*, c10::BFloat16 const*, long, long, long, long, long` |  |  | 1 | 0.007 | 100.00% | `vllm.kernels.vllm_c.rms_norm:23 → _C::rms_norm` |
| `engram_gather` | 0.000 | 0.0% |  |  |  |  |
|   ↳ **Incomplete kernel profile: global: RuntimeError: Kineto needs one module scope and GPU kernel/copy events** |  |  |  |  |  |  |
|   ↳ kernel profile unavailable |  |  |  |  |  |  |
| `mlp.<rest> :: reshape (no kernel expected)` | -0.162 | -0.2% |  |  |  |  |
|   ↳ no exclusive GPU kernels (all in child rows) |  |  | 0 | 0.000 | n/a |  |

Leaf rows only, so the shares add to 100%. A `<rest>` row is its parent minus the children listed under it (a difference of two measurements; it can read negative, do not act on small ones). Globals are multiplied by their calls per step (e.g. `hc_post` also runs for the DSpark aux hidden states).

Indented rows: the top Kineto GPU kernels of rank 0's standalone eager replay of the row (one sample per layer kind x its layer count), children with their own rows excluded. ms/step and share are graph timings; the profile columns are diagnostic.

## Per layer kind -- one step

### moe+c0 -- x1 layers

| op                                                                                                                | ms/call | ms/step |
|-------------------------------------------------------------------------------------------------------------------|---------|---------|
| `layer`                                                                                                           | 1.931   | 1.931   |
| `  input_layernorm`                                                                                               | 0.006   | 0.006   |
| `  mhc_attn :: mHC attention seam (post fold + pre + Sinkhorn + attn_norm, Mega-MHC)`                             | 0.054   | 0.054   |
| `  attn`                                                                                                          | 0.316   | 0.316   |
| `    attn.wqkv_a`                                                                                                 | 0.026   | 0.026   |
| `    attn.qkv_norm`                                                                                               | 0.004   | 0.004   |
| `    attn.wq_b`                                                                                                   | 0.073   | 0.073   |
| `    attn.kv_insert`                                                                                              | 0.032   | 0.032   |
| `    attn.mla`                                                                                                    | 0.047   | 0.047   |
| `    attn.wo_a`                                                                                                   | 0.050   | 0.050   |
| `    attn.wo_b`                                                                                                   | 0.074   | 0.074   |
| `    attn.<rest> :: attn-out alloc, stream fork/join, glue between the call sites`                                | 0.010   | 0.010   |
| `  mhc_ffn :: mHC FFN seam (post fold + pre + Sinkhorn + ffn_norm, Mega-MHC)`                                     | 0.043   | 0.043   |
| `  mlp`                                                                                                           | 1.459   | 1.459   |
| `    mlp.experts`                                                                                                 | 1.453   | 1.453   |
| `      mlp.experts.gate`                                                                                          | 0.019   | 0.019   |
| `      mlp.experts.shared_experts`                                                                                | 0.076   | 0.076   |
| `      mlp.experts.<rest> :: top-k routing, DP dispatch all-gather, routed MXFP4 experts, combine reduce-scatter` | 1.358   | 1.358   |
| `    mlp.<rest> :: reshape (no kernel expected)`                                                                  | 0.006   | 0.006   |
| `  layer.<rest> :: glue between the seams (no kernel expected)`                                                   | 0.052   | 0.052   |

### moe+c0+engram -- x1 layers

| op                                                                                                                | ms/call | ms/step |
|-------------------------------------------------------------------------------------------------------------------|---------|---------|
| `layer`                                                                                                           | 2.165   | 2.165   |
| `  engram`                                                                                                        | 0.253   | 0.253   |
| `  mhc_attn :: mHC attention seam (post fold + pre + Sinkhorn + attn_norm, Mega-MHC)`                             | 0.029   | 0.029   |
| `  mhc_post`                                                                                                      | 0.022   | 0.022   |
| `  attn`                                                                                                          | 0.316   | 0.316   |
| `    attn.wqkv_a`                                                                                                 | 0.026   | 0.026   |
| `    attn.qkv_norm`                                                                                               | 0.004   | 0.004   |
| `    attn.wq_b`                                                                                                   | 0.072   | 0.072   |
| `    attn.kv_insert`                                                                                              | 0.033   | 0.033   |
| `    attn.mla`                                                                                                    | 0.046   | 0.046   |
| `    attn.wo_a`                                                                                                   | 0.048   | 0.048   |
| `    attn.wo_b`                                                                                                   | 0.074   | 0.074   |
| `    attn.<rest> :: attn-out alloc, stream fork/join, glue between the call sites`                                | 0.012   | 0.012   |
| `  mhc_ffn :: mHC FFN seam (post fold + pre + Sinkhorn + ffn_norm, Mega-MHC)`                                     | 0.043   | 0.043   |
| `  mlp`                                                                                                           | 1.426   | 1.426   |
| `    mlp.experts`                                                                                                 | 1.424   | 1.424   |
| `      mlp.experts.gate`                                                                                          | 0.019   | 0.019   |
| `      mlp.experts.shared_experts`                                                                                | 0.076   | 0.076   |
| `      mlp.experts.<rest> :: top-k routing, DP dispatch all-gather, routed MXFP4 experts, combine reduce-scatter` | 1.329   | 1.329   |
| `    mlp.<rest> :: reshape (no kernel expected)`                                                                  | 0.001   | 0.001   |
| `  layer.<rest> :: glue between the seams (no kernel expected)`                                                   | 0.075   | 0.075   |
| `engram_lookup :: Engram host-table rows (cpu_offload) fetched from the model loop`                               | 0.256   | 0.256   |

### moe+c2+kvsrc+indexer -- x2 layers

| op                                                                                                                | ms/call | ms/step |
|-------------------------------------------------------------------------------------------------------------------|---------|---------|
| `layer`                                                                                                           | 2.643   | 5.287   |
| `  mhc_attn :: mHC attention seam (post fold + pre + Sinkhorn + attn_norm, Mega-MHC)`                             | 0.046   | 0.092   |
| `  attn`                                                                                                          | 1.100   | 2.200   |
| `    attn.wqkv_a`                                                                                                 | 0.026   | 0.052   |
| `    attn.compressor_kv`                                                                                          | 0.030   | 0.060   |
| `    attn.indexer_w`                                                                                              | 0.006   | 0.011   |
| `    attn.qkv_norm`                                                                                               | 0.004   | 0.009   |
| `    attn.wq_b`                                                                                                   | 0.073   | 0.145   |
| `    attn.kv_insert`                                                                                              | 0.032   | 0.064   |
| `    attn.compressor`                                                                                             | 0.006   | 0.011   |
| `    attn.compressor_insert`                                                                                      | 0.002   | 0.005   |
| `    attn.indexer`                                                                                                | 0.029   | 0.057   |
| `    attn.indexer_topk`                                                                                           | 0.627   | 1.253   |
| `    attn.mla`                                                                                                    | 0.121   | 0.243   |
| `    attn.wo_a`                                                                                                   | 0.048   | 0.097   |
| `    attn.wo_b`                                                                                                   | 0.073   | 0.147   |
| `    attn.<rest> :: attn-out alloc, stream fork/join, glue between the call sites`                                | 0.023   | 0.046   |
| `  mhc_ffn :: mHC FFN seam (post fold + pre + Sinkhorn + ffn_norm, Mega-MHC)`                                     | 0.043   | 0.087   |
| `  mlp`                                                                                                           | 1.440   | 2.880   |
| `    mlp.experts`                                                                                                 | 1.457   | 2.914   |
| `      mlp.experts.gate`                                                                                          | 0.019   | 0.038   |
| `      mlp.experts.shared_experts`                                                                                | 0.076   | 0.151   |
| `      mlp.experts.<rest> :: top-k routing, DP dispatch all-gather, routed MXFP4 experts, combine reduce-scatter` | 1.362   | 2.724   |
| `    mlp.<rest> :: reshape (no kernel expected)`                                                                  | -0.017  | -0.034  |
| `  layer.<rest> :: glue between the seams (no kernel expected)`                                                   | 0.014   | 0.028   |

### moe+c2 -- x15 layers

| op                                                                                                                | ms/call | ms/step |
|-------------------------------------------------------------------------------------------------------------------|---------|---------|
| `layer`                                                                                                           | 1.918   | 28.766  |
| `  mhc_attn :: mHC attention seam (post fold + pre + Sinkhorn + attn_norm, Mega-MHC)`                             | 0.046   | 0.688   |
| `  attn`                                                                                                          | 0.380   | 5.699   |
| `    attn.wqkv_a`                                                                                                 | 0.027   | 0.399   |
| `    attn.qkv_norm`                                                                                               | 0.004   | 0.065   |
| `    attn.wq_b`                                                                                                   | 0.074   | 1.103   |
| `    attn.kv_insert`                                                                                              | 0.033   | 0.488   |
| `    attn.mla`                                                                                                    | 0.109   | 1.642   |
| `    attn.wo_a`                                                                                                   | 0.049   | 0.730   |
| `    attn.wo_b`                                                                                                   | 0.073   | 1.097   |
| `    attn.<rest> :: attn-out alloc, stream fork/join, glue between the call sites`                                | 0.012   | 0.175   |
| `  mhc_ffn :: mHC FFN seam (post fold + pre + Sinkhorn + ffn_norm, Mega-MHC)`                                     | 0.044   | 0.659   |
| `  mlp`                                                                                                           | 1.428   | 21.421  |
| `    mlp.experts`                                                                                                 | 1.426   | 21.394  |
| `      mlp.experts.gate`                                                                                          | 0.019   | 0.289   |
| `      mlp.experts.shared_experts`                                                                                | 0.077   | 1.153   |
| `      mlp.experts.<rest> :: top-k routing, DP dispatch all-gather, routed MXFP4 experts, combine reduce-scatter` | 1.330   | 19.953  |
| `    mlp.<rest> :: reshape (no kernel expected)`                                                                  | 0.002   | 0.027   |
| `  layer.<rest> :: glue between the seams (no kernel expected)`                                                   | 0.020   | 0.299   |

### moe+c2+kvsrc+indexer+engram -- x1 layers

| op                                                                                                                | ms/call | ms/step |
|-------------------------------------------------------------------------------------------------------------------|---------|---------|
| `layer`                                                                                                           | 2.892   | 2.892   |
| `  engram`                                                                                                        | 0.253   | 0.253   |
| `  mhc_attn :: mHC attention seam (post fold + pre + Sinkhorn + attn_norm, Mega-MHC)`                             | 0.028   | 0.028   |
| `  mhc_post`                                                                                                      | 0.027   | 0.027   |
| `  attn`                                                                                                          | 1.100   | 1.100   |
| `    attn.wqkv_a`                                                                                                 | 0.026   | 0.026   |
| `    attn.compressor_kv`                                                                                          | 0.030   | 0.030   |
| `    attn.indexer_w`                                                                                              | 0.006   | 0.006   |
| `    attn.qkv_norm`                                                                                               | 0.004   | 0.004   |
| `    attn.wq_b`                                                                                                   | 0.074   | 0.074   |
| `    attn.kv_insert`                                                                                              | 0.032   | 0.032   |
| `    attn.compressor`                                                                                             | 0.006   | 0.006   |
| `    attn.compressor_insert`                                                                                      | 0.002   | 0.002   |
| `    attn.indexer`                                                                                                | 0.028   | 0.028   |
| `    attn.indexer_topk`                                                                                           | 0.623   | 0.623   |
| `    attn.mla`                                                                                                    | 0.121   | 0.121   |
| `    attn.wo_a`                                                                                                   | 0.048   | 0.048   |
| `    attn.wo_b`                                                                                                   | 0.073   | 0.073   |
| `    attn.<rest> :: attn-out alloc, stream fork/join, glue between the call sites`                                | 0.027   | 0.027   |
| `  mhc_ffn :: mHC FFN seam (post fold + pre + Sinkhorn + ffn_norm, Mega-MHC)`                                     | 0.044   | 0.044   |
| `  mlp`                                                                                                           | 1.394   | 1.394   |
| `    mlp.experts`                                                                                                 | 1.402   | 1.402   |
| `      mlp.experts.gate`                                                                                          | 0.019   | 0.019   |
| `      mlp.experts.shared_experts`                                                                                | 0.077   | 0.077   |
| `      mlp.experts.<rest> :: top-k routing, DP dispatch all-gather, routed MXFP4 experts, combine reduce-scatter` | 1.307   | 1.307   |
| `    mlp.<rest> :: reshape (no kernel expected)`                                                                  | -0.009  | -0.009  |
| `  layer.<rest> :: glue between the seams (no kernel expected)`                                                   | 0.046   | 0.046   |
| `engram_lookup :: Engram host-table rows (cpu_offload) fetched from the model loop`                               | 0.231   | 0.231   |

### moe+c1+kvsrc+indexer+late -- x1 layers

| op                                                                                                                | ms/call | ms/step |
|-------------------------------------------------------------------------------------------------------------------|---------|---------|
| `layer`                                                                                                           | 3.424   | 3.424   |
| `  mhc_attn :: mHC attention seam (post fold + pre + Sinkhorn + attn_norm, Mega-MHC)`                             | 0.046   | 0.046   |
| `  attn`                                                                                                          | 1.871   | 1.871   |
| `    attn.wqkv_a`                                                                                                 | 0.026   | 0.026   |
| `    attn.compressor_kv`                                                                                          | 0.022   | 0.022   |
| `    attn.indexer_w`                                                                                              | 0.006   | 0.006   |
| `    attn.qkv_norm`                                                                                               | 0.004   | 0.004   |
| `    attn.wq_b`                                                                                                   | 0.072   | 0.072   |
| `    attn.kv_insert`                                                                                              | 0.032   | 0.032   |
| `    attn.compressor`                                                                                             | 0.002   | 0.002   |
| `    attn.compressor_insert`                                                                                      | 0.002   | 0.002   |
| `    attn.indexer`                                                                                                | 0.029   | 0.029   |
| `    attn.indexer_topk`                                                                                           | 1.412   | 1.412   |
| `    attn.mla`                                                                                                    | 0.125   | 0.125   |
| `    attn.wo_a`                                                                                                   | 0.049   | 0.049   |
| `    attn.wo_b`                                                                                                   | 0.074   | 0.074   |
| `    attn.<rest> :: attn-out alloc, stream fork/join, glue between the call sites`                                | 0.015   | 0.015   |
| `  mhc_ffn :: mHC FFN seam (post fold + pre + Sinkhorn + ffn_norm, Mega-MHC)`                                     | 0.043   | 0.043   |
| `  mlp`                                                                                                           | 1.432   | 1.432   |
| `    mlp.experts`                                                                                                 | 1.427   | 1.427   |
| `      mlp.experts.gate`                                                                                          | 0.019   | 0.019   |
| `      mlp.experts.shared_experts`                                                                                | 0.076   | 0.076   |
| `      mlp.experts.<rest> :: top-k routing, DP dispatch all-gather, routed MXFP4 experts, combine reduce-scatter` | 1.332   | 1.332   |
| `    mlp.<rest> :: reshape (no kernel expected)`                                                                  | 0.005   | 0.005   |
| `  layer.<rest> :: glue between the seams (no kernel expected)`                                                   | 0.033   | 0.033   |

### moe+c1+late -- x15 layers

| op                                                                                                                | ms/call | ms/step |
|-------------------------------------------------------------------------------------------------------------------|---------|---------|
| `layer`                                                                                                           | 1.924   | 28.859  |
| `  mhc_attn :: mHC attention seam (post fold + pre + Sinkhorn + attn_norm, Mega-MHC)`                             | 0.046   | 0.683   |
| `  attn`                                                                                                          | 0.381   | 5.718   |
| `    attn.wqkv_a`                                                                                                 | 0.026   | 0.393   |
| `    attn.qkv_norm`                                                                                               | 0.004   | 0.066   |
| `    attn.wq_b`                                                                                                   | 0.073   | 1.092   |
| `    attn.kv_insert`                                                                                              | 0.032   | 0.480   |
| `    attn.mla`                                                                                                    | 0.113   | 1.702   |
| `    attn.wo_a`                                                                                                   | 0.048   | 0.717   |
| `    attn.wo_b`                                                                                                   | 0.074   | 1.108   |
| `    attn.<rest> :: attn-out alloc, stream fork/join, glue between the call sites`                                | 0.011   | 0.161   |
| `  mhc_ffn :: mHC FFN seam (post fold + pre + Sinkhorn + ffn_norm, Mega-MHC)`                                     | 0.044   | 0.655   |
| `  mlp`                                                                                                           | 1.426   | 21.386  |
| `    mlp.experts`                                                                                                 | 1.432   | 21.479  |
| `      mlp.experts.gate`                                                                                          | 0.019   | 0.286   |
| `      mlp.experts.shared_experts`                                                                                | 0.077   | 1.153   |
| `      mlp.experts.<rest> :: top-k routing, DP dispatch all-gather, routed MXFP4 experts, combine reduce-scatter` | 1.336   | 20.040  |
| `    mlp.<rest> :: reshape (no kernel expected)`                                                                  | -0.006  | -0.093  |
| `  layer.<rest> :: glue between the seams (no kernel expected)`                                                   | 0.028   | 0.417   |

### moe+c1+indexer+late -- x4 layers

| op                                                                                                                | ms/call | ms/step |
|-------------------------------------------------------------------------------------------------------------------|---------|---------|
| `layer`                                                                                                           | 2.409   | 9.634   |
| `  mhc_attn :: mHC attention seam (post fold + pre + Sinkhorn + attn_norm, Mega-MHC)`                             | 0.046   | 0.184   |
| `  attn`                                                                                                          | 0.854   | 3.416   |
| `    attn.wqkv_a`                                                                                                 | 0.026   | 0.106   |
| `    attn.indexer_w`                                                                                              | 0.006   | 0.023   |
| `    attn.qkv_norm`                                                                                               | 0.004   | 0.017   |
| `    attn.wq_b`                                                                                                   | 0.073   | 0.293   |
| `    attn.kv_insert`                                                                                              | 0.032   | 0.129   |
| `    attn.indexer`                                                                                                | 0.023   | 0.093   |
| `    attn.indexer_topk`                                                                                           | 0.423   | 1.691   |
| `    attn.mla`                                                                                                    | 0.124   | 0.497   |
| `    attn.wo_a`                                                                                                   | 0.049   | 0.194   |
| `    attn.wo_b`                                                                                                   | 0.074   | 0.295   |
| `    attn.<rest> :: attn-out alloc, stream fork/join, glue between the call sites`                                | 0.020   | 0.078   |
| `  mhc_ffn :: mHC FFN seam (post fold + pre + Sinkhorn + ffn_norm, Mega-MHC)`                                     | 0.043   | 0.174   |
| `  mlp`                                                                                                           | 1.434   | 5.734   |
| `    mlp.experts`                                                                                                 | 1.450   | 5.798   |
| `      mlp.experts.gate`                                                                                          | 0.019   | 0.077   |
| `      mlp.experts.shared_experts`                                                                                | 0.077   | 0.306   |
| `      mlp.experts.<rest> :: top-k routing, DP dispatch all-gather, routed MXFP4 experts, combine reduce-scatter` | 1.354   | 5.415   |
| `    mlp.<rest> :: reshape (no kernel expected)`                                                                  | -0.016  | -0.064  |
| `  layer.<rest> :: glue between the seams (no kernel expected)`                                                   | 0.032   | 0.127   |

## Roll-up -- one step

| op                                        | x  | ms/call | ms/step |
|-------------------------------------------|----|---------|---------|
| moe+c0 layer                              | 1  | 1.931   | 1.931   |
| moe+c0+engram layer                       | 1  | 2.165   | 2.165   |
| moe+c0+engram engram_lookup               | 1  | 0.256   | 0.256   |
| moe+c2+kvsrc+indexer layer                | 2  | 2.643   | 5.287   |
| moe+c2 layer                              | 15 | 1.918   | 28.766  |
| moe+c2+kvsrc+indexer+engram layer         | 1  | 2.892   | 2.892   |
| moe+c2+kvsrc+indexer+engram engram_lookup | 1  | 0.231   | 0.231   |
| moe+c1+kvsrc+indexer+late layer           | 1  | 3.424   | 3.424   |
| moe+c1+late layer                         | 15 | 1.924   | 28.859  |
| moe+c1+indexer+late layer                 | 4  | 2.409   | 9.634   |
| embed_tokens                              | 2  | 0.008   | 0.016   |
| engram_hasher                             | 1  | 0.007   | 0.007   |
| engram_gather                             | 1  | 0.000   | 0.000   |
| hc_post                                   | 4  | 0.022   | 0.089   |
| norm                                      | 1  | 0.006   | 0.006   |
| logits                                    | 1  | 1.331   | 1.331   |

## Draft model -- per op

| draft op                     | ms/call | % of the draft model row |
|------------------------------|---------|--------------------------|
| `layer`                      | 1.352   | 19.9%                    |
| `mlp.experts`                | 1.000   | 14.7%                    |
| `mlp`                        | 0.978   | 14.4%                    |
| `attn`                       | 0.287   | 4.2%                     |
| `mlp.experts.shared_experts` | 0.068   | 1.0%                     |
| `attn.wo_b`                  | 0.064   | 0.9%                     |
| `attn.wq_b`                  | 0.063   | 0.9%                     |
| `attn.mla`                   | 0.050   | 0.7%                     |
| `attn.wo_a`                  | 0.046   | 0.7%                     |
| `mhc_ffn`                    | 0.042   | 0.6%                     |
| `attn.kv_insert`             | 0.028   | 0.4%                     |
| `mhc_attn`                   | 0.026   | 0.4%                     |
| `attn.wqkv_a`                | 0.022   | 0.3%                     |
| `mlp.experts.gate`           | 0.015   | 0.2%                     |
| `attn.qkv_norm`              | 0.004   | 0.1%                     |

The `draft model` row is the drafter's propose (all draft forwards of one step) timed under one graph (6.782 ms), not this table; these rows are one call each of the first draft layer's ops.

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

`/out/iterations/shapeA_list_c448_r2/aklr_export/rank0/operator_shapes.conc448.json` (schema tool2-operator-shapes/1; per row: args, weights, derived M/N/K / experts / heads, calls and ms per step, top kernels)
