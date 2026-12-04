# DeepSeek-V41-Flash MTP decode profile

2026-12-02 17:24 UTC

## Summary

| metric       | value         | note                                                                                                                                                                                                                                                                                           |
|--------------|---------------|------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| forward time | 34.362 ms     | every model forward of one DSPARK step (draft proposal forward(s) and the target verify), each timed in place under its own graph and summed. Not the whole step: sampling, accept/reject and bookkeeping between them are only visible under --full-step (run automatically after this pass). |
| roll-up      | 34.207 ms     | sum of the per-op leaf rows below + the draft model row                                                                                                                                                                                                                                        |
| ratio        | 0.995         | roll-up / forward time; agreement does not prove coverage or numerical correctness; the draft is one row in both                                                                                                                                                                               |
| throughput   | 16343.9 tok/s | at CONC 160, accept len 3.51 from SGLANG_SIMULATE_ACC_LEN -- an assumption the server is also run under, not something measured here                                                                                                                                                           |
| ITL          | 9.790 ms      | forward time / accept len, per request -- a floor, the non-forward part is not counted                                                                                                                                                                                                         |

## Top kernels -- one step

| rank | API                                                                                                            | ms     | Kineto ms | share | calls | collective | target | hottest kernel                                                                                                                                                                                                                                                                                                                                                                                                       |
|------|----------------------------------------------------------------------------------------------------------------|--------|-----------|-------|-------|------------|--------|----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| 1    | `aiter::fused_moe_ → aiter.ops.flydsl.kernels.tensor_shim._run_compiled:318`                                   | 11.715 | 11.488    | 34.2% | 80    |            | yes    | `mfma_moe1_silu_mul_afp8_wfp4_fp8_t64x256x256_pm1_fp8q_sort_async_gui_v2out_v33`                                                                                                                                                                                                                                                                                                                                     |
| 2    | `aiter::gemm_a8w8_blockscale → aiter.ops.triton.gemm.basic.gemm_afp8wfp8.gemm_afp8wfp8:123`                    | 5.531  | 6.074     | 16.2% | 330   |            | yes    | `_gemm_afp8wfp8_kernel_BLOCK_SIZE_M_64_BLOCK_SIZE_N_64_BLOCK_SIZE_K_256_GROUP_SIZE_M_1_A_SCALE_K_GROUP_32_B_SCALE_N_GROUP_32_B_SCALE_K_GROUP_32_FUSED_SPLITS_1_N_FIRST_1_num_warps_4_num_stages_2_waves_per_eu_0_matrix_instr_nonkdim_16_cache_modifier_NONE_NUM_KSPLIT_1_SPLITK_BLOCK_SIZE_5120`                                                                                                                    |
| 3    | `sglang.srt.distributed.device_communicators.pynccl_wrapper.ncclGroupEnd:677`                                  | 4.852  | 8.118     | 14.2% | 40    | yes        |        | `ncclDevKernel_Generic_1(ncclDevKernelArgsStorage<4096ul>)`                                                                                                                                                                                                                                                                                                                                                          |
| 4    | `sglang::reg_all_gather_into_tensor → aiter.dist.device_communicators.custom_all_reduce.all_gather_unreg:2531` | 2.890  | 4.836     | 8.4%  | 80    | yes        |        | `void aiter::allgather_vec<std::bfloat16_t, 4>(aiter::RankData*, aiter::RankSignals, aiter::Signal*, std::bfloat16_t*, int, int)`                                                                                                                                                                                                                                                                                    |
| 5    | `aiter.ops.triton.attention.pa_decode_sparse._pa_decode_sparse_gfx950_gluon:731`                               | 2.356  | 2.805     | 6.9%  | 40    |            | yes    | `_sparse_mla_BLOCK_M_32_BLOCK_K_64_HEAD_SIZE_512_SPLIT_K_0_MAIN_FMT_FP8_DSV4_MLA_ROPE_SEPARATE_0`                                                                                                                                                                                                                                                                                                                    |
| 6    | `sglang.kernels.ops.layernorm.mhc_boundary_hip._hc_boundary_partials:622`                                      | 0.878  | 1.307     | 2.6%  | 80    |            | yes    | `_hc_boundary_partial_kernel`                                                                                                                                                                                                                                                                                                                                                                                        |
| 7    | `aiter.fused_moe._moe_sorting_impl:600 → aiter::moe_sorting_opus_fwd`                                          | 0.558  | 0.547     | 1.6%  | 80    |            | yes    | `void aiter::opus_moe_sorting_entry<aiter::MoeSortingMultiPhaseKernel_P23<aiter::MoeSortingProblemMp<int, float, unsigned char, 16, true, false, true> >, aiter::MoeSortingMultiPhaseKernel_P23<aiter::MoeSortingProblemMp<int, float, unsigned char, 16, true, false, true> >::Kargs>(aiter::MoeSortingMultiPhaseKernel_P23<aiter::MoeSortingProblemMp<int, float, unsigned char, 16, true, false, true> >::Kargs)` |
| 8    | `aiter::gemm_a16w16 → aiter.ops.flydsl.kernels.kernels_common.run_cached:206`                                  | 0.536  | 0.522     | 1.6%  | 48    |            | yes    | `hgemm_bf16_t64x96x64x4_kst4_w2x2x1_gm0_bias0_lnt_pft_0`                                                                                                                                                                                                                                                                                                                                                             |
| 9    | `aiter::batched_gemm_a8w8_mxscale_bpreshuffle → aiter.ops.flydsl.batched_gemm_a8w8_gfx950._launch:295`         | 0.532  | 0.634     | 1.6%  | 40    |            | yes    | `bmm_a8w8_mxscale_t128x64x128_w2x2_nb4_sk1_xcd_b8_s32_32x32`                                                                                                                                                                                                                                                                                                                                                         |
| 10   | `sglang.kernels.ops.layernorm.mhc_boundary_hip.rmsnorm_with_sinkhorn:388`                                      | 0.503  | 0.749     | 1.5%  | 80    |            | yes    | `_rmsnorm_sinkhorn_kernel`                                                                                                                                                                                                                                                                                                                                                                                           |

Kineto ms of each timed leaf row scaled to its graph time (factors 0.67..1.19, 2 collective-heavy row(s) clamped); collectives take the row's residual. Targets are the top 5 non-collective groups plus ties.

## Config

| item        | value                                                                                                                                                                                                                                                                 |
|-------------|-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| model       | `DeepseekV4ForCausalLM`  /models/DeepSeek-V4.1-Flash                                                                                                                                                                                                                  |
| layers      | 40 layers -- moe+c0 1 (0), moe+c0+engram 1 (1), moe+c2+kvsrc+indexer 2 (2,8), moe+c2 15 (3-7,9-13,15-19), moe+c2+kvsrc+indexer+engram 1 (14), moe+c1+kvsrc+indexer+late 1 (20), moe+c1+late 15 (21-23,25-27,29-31,33-35,37-39), moe+c1+indexer+late 4 (24,28,32,36)   |
| parallel    | TP 4, attn-DP 4, attn-TP 1, MoE-EP 4                                                                                                                                                                                                                                  |
| batch       | CONC 160, 40 requests per rank                                                                                                                                                                                                                                        |
| context     | ISL 4096 per request                                                                                                                                                                                                                                                  |
| KV setup    | synthetic: native full allocation of the ISL context, random KV bytes (no prefill forward), target + draft pools                                                                                                                                                      |
| routing     | seeded balanced (seed 1234) on every MoE layer, hash layers included                                                                                                                                                                                                  |
| kv dtype    | `fp8_e4m3`                                                                                                                                                                                                                                                            |
| spec        | DSPARK, block 5, 6 verify tokens; simulated acceptance 3.51 (match-expected). One step is the draft proposal, the target verify and the accept/commit -- the per-op rows below are the verify's share, measured on the target stack only; the draft model is one row. |
| weights     | `auto` load, fp8 block 32x32 quantized, experts fp4, bfloat16 elsewhere                                                                                                                                                                                               |
| measurement | 10 graph replays per op; 20 calls per graph, more for a weight small enough to rotate over the 512 MB buffer, max over ranks (EP)                                                                                                                                     |

## Versions

| component | version                                        |
|-----------|------------------------------------------------|
| bench     | no git files-sha256 4003f038f5a5               |
| sglang    | 1.0.0.dev20261201+g5d521f0d2a 5d521f0d2a+dirty |
| aiter     | 581579ab5+dirty                                |
| torch     | 2.11.0+rocm10.0.0                              |
| rocm      | 7.15.26333                                     |
| triton    | 3.8.0                                          |
| flydsl    | 0.4.2                                          |
| tilelang  | 0.1.12+cuda.git2d63708c                        |
| aklr      | absent                                         |

## Memory, per rank

| component                              | buffers | B/tok/buffer | B/tok | GB     |
|----------------------------------------|---------|--------------|-------|--------|
| swa_kv_pool                            | 40      | 3            | 104   | 8.64   |
| kv_pools[1]                            | 1       | 585          | 585   | 48.44  |
| kv_pools[2]                            | 3       | 293          | 878   | 72.66  |
| index_pools[1]                         | 2       | 34           | 68    | 5.63   |
| index_pools[2]                         | 6       | 17           | 102   | 8.45   |
| **kv total**                           |         |              | 1737  | 143.82 |
| weights (target + draft)               |         |              |       | 85.71  |
| **HBM**                                |         |              |       | 287.98 |
| host-resident params/buffers (not HBM) |         |              |       | 47.21  |

- **capacity 355,633,152 full-KV tokens cluster-wide** = 88,908,288 per rank x 4 DP ranks = 86,824 requests at ISL 4096
- native pools: full KV 88,908,288, SWA 396,288, request slots 256; the B/tok columns divide every buffer by the full-KV token capacity (SWA holds its own, smaller count)
- `--mem-fraction-static 0.84` caps weights + kv at 242 GB of the 288 GB HBM; this run lands at 230 GB
- this run uses 163,840 context tokens, 0.2% of this rank's full-KV pool
- EP 4: this rank holds 96 routed experts at full intermediate width

## Hotspots -- one step, all layers

| op / kernel | ms/step | share | kernel calls/step | profile GPU ms/step | % of module GPU | Python / dispatcher API |
| --- | --- | --- | --- | --- | --- | --- |
| `mlp.experts` | 12.649 | 37.0% |  |  |  |  |
|   ↳ `mfma_moe1_silu_mul_afp8_wfp4_fp8_t64x256x256_pm1_fp8q_sort_async_gui_v2out_v33` |  |  | 40 | 7.663 | 61.79% | `aiter::fused_moe_ → aiter.ops.flydsl.kernels.tensor_shim._run_compiled:318` |
|   ↳ `gemm2_a4w4_port_hmax8192_imax2304_bm64_bn256_bk128_nt_atomic_a8_bhoist_apf_spart4x2_bf16lds_v2_biasabi7` |  |  | 40 | 3.825 | 30.84% | `aiter::fused_moe_ → aiter.ops.flydsl.kernels.tensor_shim._run_compiled:318` |
|   ↳ `void aiter::opus_moe_sorting_entry<aiter::MoeSortingMultiPhaseKernel_P23<aiter::MoeSortingProblemMp<int, float, unsigned char, 16, true, false, true> >, aiter::MoeSortingMultiPhaseKernel_P23<aiter::MoeSortingProblemMp<int, float, unsigned char, 16, true, false, true> >::Kargs>(aiter::MoeSortingMultiPhaseKernel_P23<aiter::MoeSortingProblemMp<int, float, unsigned char, 16, true, false, true> >::Kargs)` |  |  | 40 | 0.312 | 2.51% | `aiter.fused_moe._moe_sorting_impl:600 → aiter::moe_sorting_opus_fwd` |
|   ↳ `void aiter::opus_moe_sorting_entry<aiter::MoeSortingMultiPhaseKernel_P0_v2<aiter::MoeSortingProblemMp<int, float, unsigned char, 4, true, false, true> >, aiter::MoeSortingMultiPhaseKernel_P0_v2<aiter::MoeSortingProblemMp<int, float, unsigned char, 4, true, false, true> >::Kargs>(aiter::MoeSortingMultiPhaseKernel_P0_v2<aiter::MoeSortingProblemMp<int, float, unsigned char, 4, true, false, true> >::Kargs)` |  |  | 40 | 0.236 | 1.90% | `aiter.fused_moe._moe_sorting_impl:600 → aiter::moe_sorting_opus_fwd` |
|   ↳ `_ZN5aiter37dynamic_per_group_scaled_quant_kernelIDF16bDB8_Li32ELi32ELb0ELi64ELb1ELb0ELi0ELb0ELb0ELb0ELb0ELb0ELb0EEEvPT0_PfPKT_PKfliilPKiill` |  |  | 40 | 0.214 | 1.72% | `aiter.ops.quant.per_1x32_mx_quant_hip:512 → aiter::dynamic_per_group_scaled_quant` |
|   ↳ `void aiter::mxfp4_moe_sort_kernel<256, 32, 24, 32>(unsigned char*, unsigned char*, int const*, int const*, int, int, int, int, int)` |  |  | 40 | 0.154 | 1.24% | `aiter.ops.quant.fused_dynamic_mx_quant_moe_sort:1132 → aiter::mxfp4_moe_sort_hip` |
| `layer.<rest> :: mHC boundary (hc_post+hc_pre+norms, fused)+row transport+collectives` | 10.924 | 31.9% |  |  |  |  |
|   ↳ `ncclDevKernel_Generic_1(ncclDevKernelArgsStorage<4096ul>)` |  |  | 40 | 8.118 | 45.88% | `sglang.srt.distributed.device_communicators.pynccl_wrapper.ncclGroupEnd:677` |
|   ↳ `void aiter::allgather_vec<std::bfloat16_t, 4>(aiter::RankData*, aiter::RankSignals, aiter::Signal*, std::bfloat16_t*, int, int)` |  |  | 40 | 4.676 | 26.43% | `sglang::reg_all_gather_into_tensor → aiter.dist.device_communicators.custom_all_reduce.all_gather_unreg:2531` |
|   ↳ `_hc_boundary_partial_kernel` |  |  | 80 | 1.307 | 7.39% | `sglang.kernels.ops.layernorm.mhc_boundary_hip._hc_boundary_partials:622` |
|   ↳ `_gemm_afp8wfp8_kernel_BLOCK_SIZE_M_64_BLOCK_SIZE_N_64_BLOCK_SIZE_K_256_GROUP_SIZE_M_1_A_SCALE_K_GROUP_32_B_SCALE_N_GROUP_32_B_SCALE_K_GROUP_32_FUSED_SPLITS_1_N_FIRST_1_num_warps_4_num_stages_2_waves_per_eu_0_matrix_instr_nonkdim_16_cache_modifier_NONE_NUM_KSPLIT_1_SPLITK_BLOCK_SIZE_5120` |  |  | 40 | 1.061 | 5.99% | `aiter::gemm_a8w8_blockscale → aiter.ops.triton.gemm.basic.gemm_afp8wfp8.gemm_afp8wfp8:123` |
|   ↳ `_rmsnorm_sinkhorn_kernel` |  |  | 80 | 0.749 | 4.23% | `sglang.kernels.ops.layernorm.mhc_boundary_hip.rmsnorm_with_sinkhorn:388` |
|   ↳ `_gemm_afp8wfp8_kernel_BLOCK_SIZE_M_64_BLOCK_SIZE_N_64_BLOCK_SIZE_K_256_GROUP_SIZE_M_1_A_SCALE_K_GROUP_32_B_SCALE_N_GROUP_32_B_SCALE_K_GROUP_32_FUSED_SPLITS_1_N_FIRST_1_num_warps_4_num_stages_2_waves_per_eu_0_matrix_instr_nonkdim_16_cache_modifier_NONE_NUM_KSPLIT_1_SPLITK_BLOCK_SIZE_2304` |  |  | 40 | 0.608 | 3.44% | `aiter::gemm_a8w8_blockscale → aiter.ops.triton.gemm.basic.gemm_afp8wfp8.gemm_afp8wfp8:123` |
|   ↳ `void at::native::elementwise_kernel_manual_unroll<128, 4, at::native::gpu_kernel_impl<at::native::(anonymous namespace)::CompareFunctor<long> >(at::TensorIteratorBase&, at::native::(anonymous namespace)::CompareFunctor<long> const&)::{lambda(int, bool)#2}>(int, at::native::gpu_kernel_impl<at::native::(anonymous namespace)::CompareFunctor<long> >(at::TensorIteratorBase&, at::native::(anonymous namespace)::CompareFunctor<long> const&)::{lambda(int, bool)#2})` |  |  | 40 | 0.399 | 2.26% | `sglang.srt.models.deepseek_common.moe_transport._mask_dp_pad_rows:72 → aten::ge` |
|   ↳ `void at::native::elementwise_kernel_manual_unroll<128, 8, at::native::gpu_kernel_impl_nocast<at::native::(anonymous namespace)::masked_fill_kernel(at::TensorIterator&, c10::Scalar const&)::{lambda()#1}::operator()() const::{lambda()#12}::operator()() const::{lambda(c10::BFloat16, bool)#1}>(at::TensorIteratorBase&, at::native::(anonymous namespace)::masked_fill_kernel(at::TensorIterator&, c10::Scalar const&)::{lambda()#1}::operator()() const::{lambda()#12}::operator()() const::{lambda(c10::BFloat16, bool)#1} const&)::{lambda(int, bool)#1}>(int, at::native::gpu_kernel_impl_nocast<at::native::(anonymous namespace)::masked_fill_kernel(at::TensorIterator&, c10::Scalar const&)::{lambda()#1}::operator()() const::{lambda()#12}::operator()() const::{lambda(c10::BFloat16, bool)#1}>(at::TensorIteratorBase&, at::native::(anonymous namespace)::masked_fill_kernel(at::TensorIterator&, c10::Scalar const&)::{lambda()#1}::operator()() const::{lambda()#12}::operator()() const::{lambda(c10::BFloat16, bool)#1} const&)::{lambda(int, bool)#1})` |  |  | 40 | 0.219 | 1.24% | `sglang.srt.models.deepseek_common.moe_transport._mask_dp_pad_rows:72 → aten::masked_fill_` |
|   ↳ `Memcpy DtoD (Device -> Device)` |  |  | 40 | 0.160 | 0.90% | `sglang::reg_all_gather_into_tensor → aiter.dist.device_communicators.custom_all_reduce.all_gather_unreg:2531` |
|   ↳ `_silu_and_mul_clamp_kernel` |  |  | 40 | 0.155 | 0.87% | `sglang.kernels.ops.activation.silu_and_mul_clamp_hip.silu_and_mul_clamp_triton:79` |
|   ↳ `void at::native::vectorized_elementwise_kernel<8, at::native::CUDAFunctor_add<c10::BFloat16>, std::array<char*, 3ul> >(int, at::native::CUDAFunctor_add<c10::BFloat16>, std::array<char*, 3ul>)` |  |  | 40 | 0.154 | 0.87% | `sglang.srt.models.deepseek_common.moe_transport.return_output:227 → aten::add` |
|   ↳ `void (anonymous namespace)::elementwise_kernel_with_index_grid_stride<int, at::native::arange_cuda_out(c10::Scalar const&, c10::Scalar const&, c10::Scalar const&, at::Tensor&)::{lambda()#1}::operator()() const::{lambda()#4}::operator()() const::{lambda(long)#1}>(int, at::native::arange_cuda_out(c10::Scalar const&, c10::Scalar const&, c10::Scalar const&, at::Tensor&)::{lambda()#1}::operator()() const::{lambda()#4}::operator()() const::{lambda(long)#1}, function_traits<at::native::arange_cuda_out(c10::Scalar const&, c10::Scalar const&, c10::Scalar const&, at::Tensor&)::{lambda()#1}::operator()() const::{lambda()#4}::operator()() const::{lambda(long)#1}>::result_type*)` |  |  | 40 | 0.078 | 0.44% | `sglang.srt.models.deepseek_common.moe_transport._mask_dp_pad_rows:72 → aten::arange` |
|   ↳ `void at::native::elementwise_kernel_manual_unroll<128, 8, at::native::gpu_kernel_impl_nocast<at::native::direct_copy_kernel_cuda(at::TensorIteratorBase&)::{lambda()#3}::operator()() const::{lambda()#12}::operator()() const::{lambda(c10::BFloat16)#1}>(at::TensorIteratorBase&, at::native::direct_copy_kernel_cuda(at::TensorIteratorBase&)::{lambda()#3}::operator()() const::{lambda()#12}::operator()() const::{lambda(c10::BFloat16)#1} const&)::{lambda(int, bool)#1}>(int, at::native::gpu_kernel_impl_nocast<at::native::direct_copy_kernel_cuda(at::TensorIteratorBase&)::{lambda()#3}::operator()() const::{lambda()#12}::operator()() const::{lambda(c10::BFloat16)#1}>(at::TensorIteratorBase&, at::native::direct_copy_kernel_cuda(at::TensorIteratorBase&)::{lambda()#3}::operator()() const::{lambda()#12}::operator()() const::{lambda(c10::BFloat16)#1} const&)::{lambda(int, bool)#1})` |  |  | 1 | 0.006 | 0.03% | `sglang.srt.models.deepseek_common.amd.deepseek_v4_fused_mhc.hc_boundary:478 → aten::copy_` |
|   ↳ `void aiter::mhc_post_kernel<std::bfloat16_t, 4, 4, 1024, false>(std::bfloat16_t*, std::bfloat16_t*, std::bfloat16_t*, float*, float*, int, int, int, int, int)` |  |  | 1 | 0.005 | 0.03% | `aiter.ops.mhc.mhc_post:787 → aiter::_mhc_post` |
| `attn.<rest> :: q/kv norm+rope+wo_a (fused)+kv write+sparse attn kernel` | 3.590 | 10.5% |  |  |  |  |
|   ↳ `_sparse_mla_BLOCK_M_32_BLOCK_K_64_HEAD_SIZE_512_SPLIT_K_0_MAIN_FMT_FP8_DSV4_MLA_ROPE_SEPARATE_0` |  |  | 40 | 2.805 | 65.65% | `aiter.ops.triton.attention.pa_decode_sparse._pa_decode_sparse_gfx950_gluon:731` |
|   ↳ `bmm_a8w8_mxscale_t128x64x128_w2x2_nb4_sk1_xcd_b8_s32_32x32` |  |  | 40 | 0.634 | 14.83% | `aiter::batched_gemm_a8w8_mxscale_bpreshuffle → aiter.ops.flydsl.batched_gemm_a8w8_gfx950._launch:295` |
|   ↳ `void sglang::fused_k_norm_rope_flashmla<__hip_bfloat16, 512l, 64l, long, 8, (sglang::deepseek_v4::KVLayout)0, false, true>(sglang::FusedKNormRopeFlashMLAParams)` |  |  | 40 | 0.334 | 7.82% | `sglang.kernels.ops.attention.dsv4.norm_rope.fused_k_norm_rope_flashmla:304` |
|   ↳ `_ZN5aiter31inverse_rope_group_quant_kernelIDF16bDF16bLi512ELi64ELi32ELi8ELi2ELNS_11ScaleLayoutE0ELNS_9TierOrderE0ELb0ELb0EEEvPKT_PDB8_PhPKlPKT0_SD_iiiiiillliiibbii` |  |  | 40 | 0.316 | 7.39% | `aiter.ops.inverse_rope_group_quant.inverse_rope_group_quant:91 → aiter::_inverse_rope_group_quant_kernel` |
|   ↳ `_rmsnorm_fake_quant_fp8_kernel` |  |  | 40 | 0.157 | 3.67% | `sglang.kernels.ops.layernorm.rmsnorm_fake_quant_amd_gfx95.rmsnorm_fake_quant_fp8:160` |
|   ↳ `_mask_indices_by_length_kernel` |  |  | 8 | 0.028 | 0.65% | `sglang.kernels.ops.attention.dsv4.attn_glue_hip.mask_indices_by_length:57` |
| `draft model` | 1.824 | 5.3% |  |  |  |  |
|   ↳ kernel profile unavailable |  |  |  |  |  |  |
| `mlp.shared_experts` | 1.565 | 4.6% |  |  |  |  |
|   ↳ `_gemm_afp8wfp8_kernel_BLOCK_SIZE_M_64_BLOCK_SIZE_N_64_BLOCK_SIZE_K_256_GROUP_SIZE_M_1_A_SCALE_K_GROUP_32_B_SCALE_N_GROUP_32_B_SCALE_K_GROUP_32_FUSED_SPLITS_1_N_FIRST_1_num_warps_4_num_stages_2_waves_per_eu_0_matrix_instr_nonkdim_16_cache_modifier_NONE_NUM_KSPLIT_1_SPLITK_BLOCK_SIZE_5120` |  |  | 40 | 0.991 | 57.78% | `aiter::gemm_a8w8_blockscale → aiter.ops.triton.gemm.basic.gemm_afp8wfp8.gemm_afp8wfp8:123` |
|   ↳ `_gemm_afp8wfp8_kernel_BLOCK_SIZE_M_64_BLOCK_SIZE_N_64_BLOCK_SIZE_K_256_GROUP_SIZE_M_1_A_SCALE_K_GROUP_32_B_SCALE_N_GROUP_32_B_SCALE_K_GROUP_32_FUSED_SPLITS_1_N_FIRST_1_num_warps_4_num_stages_2_waves_per_eu_0_matrix_instr_nonkdim_16_cache_modifier_NONE_NUM_KSPLIT_1_SPLITK_BLOCK_SIZE_2304` |  |  | 40 | 0.585 | 34.14% | `aiter::gemm_a8w8_blockscale → aiter.ops.triton.gemm.basic.gemm_afp8wfp8.gemm_afp8wfp8:123` |
|   ↳ `_silu_and_mul_clamp_kernel` |  |  | 40 | 0.139 | 8.08% | `sglang.kernels.ops.activation.silu_and_mul_clamp_hip.silu_and_mul_clamp_triton:79` |
| `attn.wo_b` | 1.505 | 4.4% |  |  |  |  |
|   ↳ `_gemm_afp8wfp8_kernel_BLOCK_SIZE_M_128_BLOCK_SIZE_N_128_BLOCK_SIZE_K_256_GROUP_SIZE_M_1_A_SCALE_K_GROUP_32_B_SCALE_N_GROUP_32_B_SCALE_K_GROUP_32_FUSED_SPLITS_1_N_FIRST_1_num_warps_8_num_stages_2_waves_per_eu_2_matrix_instr_nonkdim_16_cache_modifier_NONE_NUM_KSPLIT_2_SPLITK_BLOCK_SIZE_4096` |  |  | 40 | 1.145 | 76.73% | `aiter::gemm_a8w8_blockscale → aiter.ops.triton.gemm.basic.gemm_afp8wfp8.gemm_afp8wfp8:123` |
|   ↳ `_mxfp8_quant_kernel` |  |  | 40 | 0.198 | 13.24% | `sglang.kernels.ops.quantization.mxfp8_amd_gfx95._mxfp8_e4m3_quantize_triton:63` |
|   ↳ `_gemm_afp8wfp8_reduce_kernel_BLOCK_SIZE_M_32_BLOCK_SIZE_N_32_ACTUAL_KSPLIT_2_MAX_KSPLIT_2_ADD_BIAS_0_activation_NONE_use_activation_0` |  |  | 40 | 0.150 | 10.03% | `aiter::gemm_a8w8_blockscale → aiter.ops.triton.gemm.basic.gemm_afp8wfp8.gemm_afp8wfp8:123` |
| `attn.wq_b` | 0.998 | 2.9% |  |  |  |  |
|   ↳ `_gemm_afp8wfp8_kernel_BLOCK_SIZE_M_128_BLOCK_SIZE_N_128_BLOCK_SIZE_K_128_GROUP_SIZE_M_1_A_SCALE_K_GROUP_32_B_SCALE_N_GROUP_32_B_SCALE_K_GROUP_32_FUSED_SPLITS_1_N_FIRST_1_num_warps_8_num_stages_2_waves_per_eu_0_matrix_instr_nonkdim_32_cache_modifier_NONE_NUM_KSPLIT_1_SPLITK_BLOCK_SIZE_1280` |  |  | 40 | 0.836 | 100.00% | `aiter::gemm_a8w8_blockscale → aiter.ops.triton.gemm.basic.gemm_afp8wfp8.gemm_afp8wfp8:123` |
| `attn.wqkv_a` | 0.510 | 1.5% |  |  |  |  |
|   ↳ `_gemm_afp8wfp8_kernel_BLOCK_SIZE_M_64_BLOCK_SIZE_N_64_BLOCK_SIZE_K_512_GROUP_SIZE_M_1_A_SCALE_K_GROUP_32_B_SCALE_N_GROUP_32_B_SCALE_K_GROUP_32_FUSED_SPLITS_2_N_FIRST_0_num_warps_4_num_stages_2_waves_per_eu_0_matrix_instr_nonkdim_16_cache_modifier_NONE_NUM_KSPLIT_2_SPLITK_BLOCK_SIZE_2560` |  |  | 40 | 0.482 | 100.00% | `aiter::gemm_a8w8_blockscale → aiter.ops.triton.gemm.basic.gemm_afp8wfp8.gemm_afp8wfp8:123` |
| `mlp.gate` | 0.497 | 1.5% |  |  |  |  |
|   ↳ `hgemm_bf16_t64x96x64x4_kst4_w2x2x1_gm0_bias0_lnt_pft_0` |  |  | 40 | 0.477 | 100.00% | `aiter::gemm_a16w16 → aiter.ops.flydsl.kernels.kernels_common.run_cached:206` |
| `attn.sources :: kv-source compressor + indexer (backend forward_low_ratio_sources)` | 0.405 | 1.2% |  |  |  |  |
|   ↳ `pa_mqa_logits_fp4_rowgroup_kernel_0` |  |  | 8 | 0.088 | 18.73% | `aiter.ops.flydsl.kernels.tensor_shim._run_compiled:318` |
|   ↳ `void sglang::topk_mode_1::topk_main_kernel<false, 0, (sglang::topk_mode_1::TopKMode)2>(sglang::topk_mode_1::TopKPagedParams)` |  |  | 8 | 0.069 | 14.82% | `sglang.kernels.ops.attention.dsv4.topk.topk_transform_paged_v2:327` |
|   ↳ `_gemm_afp8wfp8_kernel_BLOCK_SIZE_M_64_BLOCK_SIZE_N_64_BLOCK_SIZE_K_512_GROUP_SIZE_M_1_A_SCALE_K_GROUP_32_B_SCALE_N_GROUP_32_B_SCALE_K_GROUP_32_FUSED_SPLITS_1_N_FIRST_1_num_warps_4_num_stages_2_waves_per_eu_1_matrix_instr_nonkdim_32_cache_modifier_CG_NUM_KSPLIT_1_SPLITK_BLOCK_SIZE_1536` |  |  | 8 | 0.069 | 14.77% | `aiter::gemm_a8w8_blockscale → aiter.ops.triton.gemm.basic.gemm_afp8wfp8.gemm_afp8wfp8:123` |
|   ↳ `_index_q_rope_pack_kernel` |  |  | 8 | 0.049 | 10.39% | `sglang.kernels.ops.attention.dsv4.fp4_indexer_hip.index_q_rope_pack_flydsl:1071` |
|   ↳ `hgemm_bf16_t32x32x64x9_kst4_w2x1x1_gm0_bias0_lnt_pft_0` |  |  | 8 | 0.045 | 9.68% | `aiter::gemm_a16w16 → aiter.ops.flydsl.kernels.kernels_common.run_cached:206` |
|   ↳ `Cijk_Alik_Bljk_BSS_BH_Bias_S_HA_S_SAV_UserArgs_MT32x32x512_MI16x16x1_SN_LDSB1_AFC0_AG0_AGGSUA0_AGNTAB0_AFEM1_AFEM1_ASEM1_BL1_BS1_CD1_1_CLR1_CLS0_CADS0_DTLA0_DTLB0_DTLM0_DTVA0_DTVB0_DTVMXSA0_DTVMXSB0_DTVSM0_DPLB0_EPS0_ELFLR0_EMLLn1_FDSI0_GRPM1_GRVWA8_GRVWB8_GSU0_GSUAMB_GLS0_HPLR0_ISA950_ICIW0_IU1_K1_LDSTI0_LBSPPA1024_LBSPPB1024_LBSPPMXSA0_LBSPPMXSB0_LBSPPM0_LPA16_LPB16_LPMXSA0_LPMXSB0_LPM0_LRVW8_LWPMn1_MIAV0_MIWT1_1_MXLIBL_MXSFNS_MO40_MGRIPM3_NTn1_NTA0_NTB0_NTC0_NTD0_NTE0_NTMXSA0_NTMXSB0_NTM0_NTWS0_NVn1_NVA0_NVB0_NVC0_NVD0_NVE0_NVMXSA0_NVMXSB0_NVM0_NVWS0_NEPBS0_NLCA1_NLCB1_ONLL1_PAP0_PGL0_PGR2_PLR1_PKA1_SGROB0_SIA3_SS1_SPO0_SRVW0_SSO0_SVW1_SK5_SKFTR0_SKFDPO0_SKWS0_SKXCCM0_SNLL0_SIP1_SGRO0_TDMI0_TDMIM0_TDMS0_TIN0_THn1_THA0_THB0_THC0_THD0_THE0_THMXSA0_THMXSB0_THM0_THWS0_TLDS1_TLDSM1_ULSGRO0_USL1_USLMX0_UDFMAC0_UIOFGRO0_UPLRP0_USFGRO0_USI0_VSn1_VWA1_VWB1_WSGRA0_WSGRB0_WS64_WG32_8_1_WGMXCCn1` |  |  | 3 | 0.043 | 9.16% | `sglang.kernels.ops.gemm.bf16_fp32._linear_bf16_fp32_cublas:106 → aten::mm` |
|   ↳ `void at::native::vectorized_elementwise_kernel<8, at::native::AUnaryFunctor<c10::BFloat16, c10::BFloat16, c10::BFloat16, at::native::binary_internal::MulFunctor<float> >, std::array<char*, 2ul> >(int, at::native::AUnaryFunctor<c10::BFloat16, c10::BFloat16, c10::BFloat16, at::native::binary_internal::MulFunctor<float> >, std::array<char*, 2ul>)` |  |  | 8 | 0.034 | 7.33% | `sglang.srt.layers.attention.dsv4.dsv41_sparse.head_weights:294 → aten::mul` |
|   ↳ `Cijk_Alik_Bljk_BBS_BH_Bias_HA_S_SAV_UserArgs_MT16x16x256_MI16x16x1_SN_LDSB0_AFC0_AG0_AGGSUA0_AGNTAB0_AFEM1_AFEM1_ASEM1_BL1_BS1_CD1_1_CLR1_CLS0_CADS0_DTLA1_DTLB1_DTLM0_DTVA0_DTVB0_DTVMXSA0_DTVMXSB0_DTVSM0_DPLB1_EPS0_ELFLR0_EMLLn1_FDSI0_GRPM1_GRVWA8_GRVWB8_GSU0_GSUAMB_GLS0_HPLR0_ISA950_ICIW0_IU1_K1_LDSTI0_LBSPPA1024_LBSPPB1024_LBSPPMXSA0_LBSPPMXSB0_LBSPPM0_LPA32_LPB32_LPMXSA0_LPMXSB0_LPM0_LRVWn1_LWPMn1_MIAV0_MIWT1_1_MXLIBL_MXSFNS_MO40_MGRIPM1_NTn1_NTA0_NTB0_NTC0_NTD0_NTE0_NTMXSA0_NTMXSB0_NTM0_NTWS0_NVn1_NVA0_NVB0_NVC0_NVD0_NVE0_NVMXSA0_NVMXSB0_NVM0_NVWS0_NEPBS12_NLCA1_NLCB1_ONLL1_PAP0_PGL0_PGR4_PLR1_PKA1_SGROB1_SIA3_SS0_SPO1_SRVW0_SSO1_SVW4_SK5_SKFTR0_SKFDPO0_SKWS0_SKXCCM0_SNLL0_SIP1_SGRO0_TDMI0_TDMIM0_TDMS0_TIN1_THn1_THA0_THB0_THC0_THD0_THE0_THMXSA0_THMXSB0_THM0_THWS0_TLDS2_TLDSMn1_ULSGRO0_USL1_USLMX0_UDFMAC0_UIOFGRO0_UPLRP0_USFGRO0_USI0_VSn1_VWA1_VWB1_WSGRA0_WSGRB0_WS64_WG16_4_1_WGMXCCn1` |  |  | 4 | 0.023 | 4.86% | `torch.nn.modules.linear.forward:130 → aten::mm` |
|   ↳ `void sglang::flash_c2_decode_kernel<(sglang::C2Mode)1, 512l, 64l, 7, long, long, (sglang::deepseek_v4::KVLayout)0, false>(sglang::Compress2DecodeParams)` |  |  | 3 | 0.014 | 2.96% | `sglang.kernels.ops.attention.dsv4.low_ratio_compress.c2_decode_norm_rope_store:135` |
|   ↳ `void sglang::flash_index_k_split_kernel<false, 128l, 64l, 64u, 2u, false, long>(sglang::IndexKSplitParams)` |  |  | 3 | 0.014 | 2.89% | `sglang.kernels.ops.attention.dsv4.fp4_indexer_rope_hip.index_k_norm_rope_pack_store_split:37` |
|   ↳ `Cijk_Alik_Bljk_BBS_BH_Bias_HA_S_SAV_UserArgs_MT32x16x1024_MI16x16x1_SN_LDSB1_AFC0_AG0_AGGSUA0_AGNTAB0_AFEM1_AFEM1_ASEM1_BL1_BS1_CD1_1_CLR1_CLS0_CADS0_DTLA0_DTLB0_DTLM0_DTVA0_DTVB0_DTVMXSA0_DTVMXSB0_DTVSM0_DPLB0_EPS0_ELFLR0_EMLLn1_FDSI0_GRPM1_GRVWA8_GRVWB8_GSU0_GSUAMB_GLS0_HPLR0_ISA950_ICIW0_IU1_K1_LDSTI0_LBSPPA2048_LBSPPB2048_LBSPPMXSA0_LBSPPMXSB0_LBSPPM0_LPA16_LPB16_LPMXSA0_LPMXSB0_LPM0_LRVW8_LWPMn1_MIAV0_MIWT2_1_MXLIBL_MXSFNS_MO40_MGRIPM3_NTn1_NTA0_NTB0_NTC0_NTD0_NTE0_NTMXSA0_NTMXSB0_NTM0_NTWS0_NVn1_NVA0_NVB0_NVC0_NVD0_NVE0_NVMXSA0_NVMXSB0_NVM0_NVWS0_NEPBS0_NLCA1_NLCB1_ONLL1_PAP0_PGL0_PGR2_PLR1_PKA1_SGROB0_SIA3_SS1_SPO0_SRVW0_SSO0_SVW1_SK5_SKFTR0_SKFDPO0_SKWS0_SKXCCM0_SNLL0_SIP1_SGRO0_TDMI0_TDMIM0_TDMS0_TIN0_THn1_THA0_THB0_THC0_THD0_THE0_THMXSA0_THMXSB0_THM0_THWS0_TLDS1_TLDSM1_ULSGRO0_USL1_USLMX0_UDFMAC0_UIOFGRO0_UPLRP0_USFGRO0_USI0_VSn1_VWA1_VWB1_WSGRA0_WSGRB0_WS64_WG16_4_4_WGMXCCn1` |  |  | 1 | 0.012 | 2.57% | `torch.nn.modules.linear.forward:130 → aten::mm` |
|   ↳ `void sglang::flash_index_k_split_kernel<false, 128l, 64l, 64u, 1u, true, long>(sglang::IndexKSplitParams)` |  |  | 1 | 0.005 | 1.04% | `sglang.kernels.ops.attention.dsv4.fp4_indexer_rope_hip.index_k_norm_rope_pack_store_split:37` |
|   ↳ `void sglang::flash_c1_decode_kernel<512l, 64l, 8, long, long, (sglang::deepseek_v4::KVLayout)0, false>(sglang::Compress1DecodeParams)` |  |  | 1 | 0.004 | 0.80% | `sglang.kernels.ops.attention.dsv4.low_ratio_compress.c1_decode_norm_rope_store:52` |
| `engram :: Engram n-gram embedding gate (runs before the layer)` | 0.389 | 1.1% |  |  |  |  |
|   ↳ `ncclDevKernel_Generic_1(ncclDevKernelArgsStorage<4096ul>)` |  |  | 2 | 0.300 | 41.91% | `torch.distributed.distributed_c10d.reduce_scatter_tensor:4562 → record_param_comms` |
|   ↳ `ncclDevKernel_Generic_1(ncclDevKernelArgsStorage<4096ul>)` |  |  | 2 | 0.172 | 24.12% | `torch.distributed.distributed_c10d.all_gather_into_tensor:4090 → record_param_comms` |
|   ↳ `_gemm_afp8wfp8_kernel_BLOCK_SIZE_M_128_BLOCK_SIZE_N_128_BLOCK_SIZE_K_128_GROUP_SIZE_M_1_A_SCALE_K_GROUP_32_B_SCALE_N_GROUP_32_B_SCALE_K_GROUP_32_FUSED_SPLITS_1_N_FIRST_1_num_warps_4_num_stages_2_waves_per_eu_0_matrix_instr_nonkdim_16_cache_modifier_NONE_NUM_KSPLIT_1_SPLITK_BLOCK_SIZE_6144` |  |  | 2 | 0.147 | 20.53% | `aiter::gemm_a8w8_blockscale → aiter.ops.triton.gemm.basic.gemm_afp8wfp8.gemm_afp8wfp8:123` |
|   ↳ `_engram_gather_kernel` |  |  | 2 | 0.062 | 8.68% | `sglang.kernels.ops.embeddings.engram_gather.engram_gather:129` |
|   ↳ `_engram_gate_kernel` |  |  | 2 | 0.020 | 2.84% | `sglang.kernels.ops.embeddings.engram_gate.fused_engram_gate:49` |
|   ↳ `_mxfp8_quant_kernel` |  |  | 2 | 0.008 | 1.11% | `sglang.kernels.ops.quantization.mxfp8_amd_gfx95._mxfp8_e4m3_quantize_triton:63` |
|   ↳ `Memcpy DtoD (Device -> Device)` |  |  | 2 | 0.006 | 0.81% | `sglang.srt.layers.engram._dp_global_buffer_lookup:1730 → aten::copy_` |
| `logits` | 0.332 | 1.0% |  |  |  |  |
|   ↳ `Cijk_Alik_Bljk_BBS_BH_Bias_HA_S_SAV_UserArgs_MT256x240x64_MI16x16x1_SN_LDSB0_AFC0_AG0_AGGSUA0_AGNTAB0_AFEM1_AFEM1_ASEM1_BL1_BS1_CD1_1_CLR0_CLS0_CADS0_DTLA1_DTLB1_DTLM0_DTVA0_DTVB0_DTVMXSA0_DTVMXSB0_DTVSM0_DPLB0_EPS0_ELFLR0_EMLLn1_FDSI0_GRPM1_GRVWA8_GRVWB2_GSU0_GSUAMB_GLS0_HPLR0_ISA950_ICIW0_IU1_K1_LDSTI0_LBSPPA1024_LBSPPB256_LBSPPMXSA0_LBSPPMXSB0_LBSPPM0_LPA16_LPB16_LPMXSA0_LPMXSB0_LPM0_LRVW8_LWPMn1_MIAV0_MIWT4_15_MXLIBL_MXSFNS_MO40_MGRIPM1_NTn1_NTA4_NTB0_NTC6_NTD4_NTE0_NTMXSA0_NTMXSB0_NTM0_NTWS0_NVn1_NVA0_NVB0_NVC0_NVD0_NVE0_NVMXSA0_NVMXSB0_NVM0_NVWS0_NEPBS0_NLCA1_NLCB1_ONLL1_PAP0_PGL0_PGR2_PLR1_PKA1_SGROB0_SIA3_SS1_SPO1_SRVW0_SSO1_SVW4_SK5_SKFTR0_SKFDPO0_SKWS0_SKXCCM0_SNLL0_SIP1_SGRO0_TDMI0_TDMIM0_TDMS0_TIN0_THn1_THA0_THB0_THC0_THD0_THE0_THMXSA0_THMXSB0_THM0_THWS0_TLDS1_TLDSM1_ULSGRO0_USL1_USLMX0_UDFMAC0_UIOFGRO0_UPLRP0_USFGRO0_USI0_VSn1_VWA4_VWB1_WSGRA0_WSGRB0_WS64_WG64_4_1_WGMXCCn1` |  |  | 1 | 0.293 | 91.15% | `sglang.srt.layers.logits_processor._compute_lm_head:1426 → aten::mm` |
|   ↳ `void at::native::vectorized_elementwise_kernel<4, at::native::bfloat16tofloat32_copy_kernel_cuda(at::TensorIteratorBase&)::{lambda(c10::BFloat16)#1}, std::array<char*, 2ul> >(int, at::native::bfloat16tofloat32_copy_kernel_cuda(at::TensorIteratorBase&)::{lambda(c10::BFloat16)#1}, std::array<char*, 2ul>)` |  |  | 1 | 0.028 | 8.85% | `sglang.srt.layers.logits_processor._copy_logits_to_buffer:1640 → aten::copy_` |
| `mlp.topk` | 0.211 | 0.6% |  |  |  |  |
|   ↳ `void aiter::topk_gating_kernel_opt<hip_bfloat16, hip_bfloat16, 384, true, 0>(hip_bfloat16 const*, hip_bfloat16 const*, float*, int*, unsigned long, int, int, float, int, int, int const*)` |  |  | 40 | 0.247 | 100.00% | `aiter.ops.topk.topk_gating:165 → aiter::topk_gating_fwd` |
| `engram_hasher` | 0.005 | 0.0% |  |  |  |  |
|   ↳ `_engram_hash_kernel` |  |  | 1 | 0.006 | 100.00% | `sglang.kernels.ops.embeddings.engram_hash._launch_hash_kernel:223` |
| `norm` | 0.003 | 0.0% |  |  |  |  |
|   ↳ `void aiter::add_rmsnorm_quant_kernel<std::bfloat16_t, std::bfloat16_t, 256, 24, false, false, true, 1, false>(std::bfloat16_t*, std::bfloat16_t*, float*, std::bfloat16_t*, std::bfloat16_t*, std::bfloat16_t*, double, bool, int, int, int, int, int, int, int, bool, bool)` |  |  | 1 | 0.004 | 100.00% | `aiter.ops.rmsnorm._rms_norm_fwd_dispatch:409 → aiter::rmsnorm` |
| `hc_head :: final mHC combine` | 0.003 | 0.0% |  |  |  |  |
|   ↳ `_mhc_combine_kernel` |  |  | 1 | 0.003 | 100.00% | `sglang.kernels.ops.layernorm.mhc.mhc_combine:2793` |
| `embed_tokens` | 0.002 | 0.0% |  |  |  |  |
|   ↳ `void at::native::vectorized_gather_kernel<16, long>(char*, char*, long*, int, long, long, long, long, bool)` |  |  | 1 | 0.003 | 100.00% | `torch.nn.functional.embedding:2455 → aten::gather` |
| `mlp.<rest> :: shared+routed add, post-expert collective` | -1.205 | -3.5% |  |  |  |  |
|   ↳ no exclusive GPU kernels (all in child rows) |  |  | 0 | 0.000 | n/a |  |

Leaf rows only, so the shares add to 100%. A `<rest>` row is its parent minus the children listed under it, and the `::` tag names the work that lands there -- inline code and fused kernels with no module to hook. It is a difference of two measurements rather than a measurement, so any error in the parent or in any child lands in it at full size and reversed sign: a `<rest>` small next to its parent is mostly that error, and can read negative. 

Indented rows list **all** Kineto GPU kernels/copies from rank 0's standalone module replays (one eager sample per layer kind, multiplied by its layer count; globals once). Kernel percentages sum to 100% **within each module**. Parent `<rest>` samples exclude separately measured children through module hooks. The API column comes from the kernel's Kineto runtime correlation, nearest recorded Python frame, and dispatcher external ID. ms/step and share are graph timings; the profile columns are diagnostic.

Packages these APIs were loaded from: `aiter` = `/sgl-workspace/aiter/aiter`, `sglang` = `/sgl-workspace/sglang/python/sglang`, `torch` = `/opt/venv/lib/python3.12/site-packages/torch`.

## Per layer kind -- one step

### moe+c0 -- x1 layers

| op                                                                                       | ms/call | ms/step |
|------------------------------------------------------------------------------------------|---------|---------|
| `layer`                                                                                  | 0.728   | 0.728   |
| `  attn`                                                                                 | 0.113   | 0.113   |
| `    attn.wqkv_a`                                                                        | 0.013   | 0.013   |
| `    attn.wq_b`                                                                          | 0.025   | 0.025   |
| `    attn.wo_b`                                                                          | 0.038   | 0.038   |
| `    attn.<rest> :: q/kv norm+rope+wo_a (fused)+kv write+sparse attn kernel`             | 0.038   | 0.038   |
| `  mlp`                                                                                  | 0.324   | 0.324   |
| `    mlp.gate`                                                                           | 0.012   | 0.012   |
| `    mlp.topk`                                                                           | 0.005   | 0.005   |
| `    mlp.experts`                                                                        | 0.307   | 0.307   |
| `    mlp.shared_experts`                                                                 | 0.039   | 0.039   |
| `    mlp.<rest> :: shared+routed add, post-expert collective`                            | -0.039  | -0.039  |
| `  layer.<rest> :: mHC boundary (hc_post+hc_pre+norms, fused)+row transport+collectives` | 0.291   | 0.291   |

### moe+c0+engram -- x1 layers

| op                                                                                       | ms/call | ms/step |
|------------------------------------------------------------------------------------------|---------|---------|
| `layer`                                                                                  | 0.723   | 0.723   |
| `  attn`                                                                                 | 0.114   | 0.114   |
| `    attn.wqkv_a`                                                                        | 0.013   | 0.013   |
| `    attn.wq_b`                                                                          | 0.025   | 0.025   |
| `    attn.wo_b`                                                                          | 0.038   | 0.038   |
| `    attn.<rest> :: q/kv norm+rope+wo_a (fused)+kv write+sparse attn kernel`             | 0.038   | 0.038   |
| `  mlp`                                                                                  | 0.326   | 0.326   |
| `    mlp.gate`                                                                           | 0.012   | 0.012   |
| `    mlp.topk`                                                                           | 0.005   | 0.005   |
| `    mlp.experts`                                                                        | 0.307   | 0.307   |
| `    mlp.shared_experts`                                                                 | 0.039   | 0.039   |
| `    mlp.<rest> :: shared+routed add, post-expert collective`                            | -0.038  | -0.038  |
| `  layer.<rest> :: mHC boundary (hc_post+hc_pre+norms, fused)+row transport+collectives` | 0.283   | 0.283   |
| `engram :: Engram n-gram embedding gate (runs before the layer)`                         | 0.195   | 0.195   |

### moe+c2+kvsrc+indexer -- x2 layers

| op                                                                                       | ms/call | ms/step |
|------------------------------------------------------------------------------------------|---------|---------|
| `layer`                                                                                  | 0.857   | 1.715   |
| `  attn`                                                                                 | 0.238   | 0.477   |
| `    attn.wqkv_a`                                                                        | 0.013   | 0.025   |
| `    attn.wq_b`                                                                          | 0.025   | 0.050   |
| `    attn.wo_b`                                                                          | 0.038   | 0.075   |
| `    attn.sources :: kv-source compressor + indexer (backend forward_low_ratio_sources)` | 0.061   | 0.123   |
| `    attn.<rest> :: q/kv norm+rope+wo_a (fused)+kv write+sparse attn kernel`             | 0.102   | 0.204   |
| `  mlp`                                                                                  | 0.334   | 0.668   |
| `    mlp.gate`                                                                           | 0.012   | 0.025   |
| `    mlp.topk`                                                                           | 0.005   | 0.011   |
| `    mlp.experts`                                                                        | 0.309   | 0.619   |
| `    mlp.shared_experts`                                                                 | 0.039   | 0.078   |
| `    mlp.<rest> :: shared+routed add, post-expert collective`                            | -0.032  | -0.064  |
| `  layer.<rest> :: mHC boundary (hc_post+hc_pre+norms, fused)+row transport+collectives` | 0.285   | 0.570   |

### moe+c2 -- x15 layers

| op                                                                                       | ms/call | ms/step |
|------------------------------------------------------------------------------------------|---------|---------|
| `layer`                                                                                  | 0.782   | 11.729  |
| `  attn`                                                                                 | 0.167   | 2.504   |
| `    attn.wqkv_a`                                                                        | 0.013   | 0.191   |
| `    attn.wq_b`                                                                          | 0.025   | 0.380   |
| `    attn.wo_b`                                                                          | 0.038   | 0.564   |
| `    attn.<rest> :: q/kv norm+rope+wo_a (fused)+kv write+sparse attn kernel`             | 0.091   | 1.368   |
| `  mlp`                                                                                  | 0.347   | 5.205   |
| `    mlp.gate`                                                                           | 0.012   | 0.186   |
| `    mlp.topk`                                                                           | 0.005   | 0.079   |
| `    mlp.experts`                                                                        | 0.314   | 4.704   |
| `    mlp.shared_experts`                                                                 | 0.039   | 0.586   |
| `    mlp.<rest> :: shared+routed add, post-expert collective`                            | -0.023  | -0.351  |
| `  layer.<rest> :: mHC boundary (hc_post+hc_pre+norms, fused)+row transport+collectives` | 0.268   | 4.021   |

### moe+c2+kvsrc+indexer+engram -- x1 layers

| op                                                                                       | ms/call | ms/step |
|------------------------------------------------------------------------------------------|---------|---------|
| `layer`                                                                                  | 0.852   | 0.852   |
| `  attn`                                                                                 | 0.228   | 0.228   |
| `    attn.wqkv_a`                                                                        | 0.013   | 0.013   |
| `    attn.wq_b`                                                                          | 0.024   | 0.024   |
| `    attn.wo_b`                                                                          | 0.038   | 0.038   |
| `    attn.sources :: kv-source compressor + indexer (backend forward_low_ratio_sources)` | 0.061   | 0.061   |
| `    attn.<rest> :: q/kv norm+rope+wo_a (fused)+kv write+sparse attn kernel`             | 0.092   | 0.092   |
| `  mlp`                                                                                  | 0.336   | 0.336   |
| `    mlp.gate`                                                                           | 0.012   | 0.012   |
| `    mlp.topk`                                                                           | 0.005   | 0.005   |
| `    mlp.experts`                                                                        | 0.319   | 0.319   |
| `    mlp.shared_experts`                                                                 | 0.039   | 0.039   |
| `    mlp.<rest> :: shared+routed add, post-expert collective`                            | -0.040  | -0.040  |
| `  layer.<rest> :: mHC boundary (hc_post+hc_pre+norms, fused)+row transport+collectives` | 0.289   | 0.289   |
| `engram :: Engram n-gram embedding gate (runs before the layer)`                         | 0.195   | 0.195   |

### moe+c1+kvsrc+indexer+late -- x1 layers

| op                                                                                       | ms/call | ms/step |
|------------------------------------------------------------------------------------------|---------|---------|
| `layer`                                                                                  | 0.855   | 0.855   |
| `  attn`                                                                                 | 0.226   | 0.226   |
| `    attn.wqkv_a`                                                                        | 0.013   | 0.013   |
| `    attn.wq_b`                                                                          | 0.025   | 0.025   |
| `    attn.wo_b`                                                                          | 0.038   | 0.038   |
| `    attn.sources :: kv-source compressor + indexer (backend forward_low_ratio_sources)` | 0.062   | 0.062   |
| `    attn.<rest> :: q/kv norm+rope+wo_a (fused)+kv write+sparse attn kernel`             | 0.089   | 0.089   |
| `  mlp`                                                                                  | 0.337   | 0.337   |
| `    mlp.gate`                                                                           | 0.012   | 0.012   |
| `    mlp.topk`                                                                           | 0.005   | 0.005   |
| `    mlp.experts`                                                                        | 0.319   | 0.319   |
| `    mlp.shared_experts`                                                                 | 0.039   | 0.039   |
| `    mlp.<rest> :: shared+routed add, post-expert collective`                            | -0.038  | -0.038  |
| `  layer.<rest> :: mHC boundary (hc_post+hc_pre+norms, fused)+row transport+collectives` | 0.292   | 0.292   |

### moe+c1+late -- x15 layers

| op                                                                                       | ms/call | ms/step |
|------------------------------------------------------------------------------------------|---------|---------|
| `layer`                                                                                  | 0.782   | 11.727  |
| `  attn`                                                                                 | 0.167   | 2.500   |
| `    attn.wqkv_a`                                                                        | 0.013   | 0.192   |
| `    attn.wq_b`                                                                          | 0.025   | 0.374   |
| `    attn.wo_b`                                                                          | 0.038   | 0.564   |
| `    attn.<rest> :: q/kv norm+rope+wo_a (fused)+kv write+sparse attn kernel`             | 0.091   | 1.371   |
| `  mlp`                                                                                  | 0.343   | 5.142   |
| `    mlp.gate`                                                                           | 0.012   | 0.186   |
| `    mlp.topk`                                                                           | 0.005   | 0.079   |
| `    mlp.experts`                                                                        | 0.320   | 4.794   |
| `    mlp.shared_experts`                                                                 | 0.039   | 0.587   |
| `    mlp.<rest> :: shared+routed add, post-expert collective`                            | -0.034  | -0.505  |
| `  layer.<rest> :: mHC boundary (hc_post+hc_pre+norms, fused)+row transport+collectives` | 0.272   | 4.085   |

### moe+c1+indexer+late -- x4 layers

| op                                                                                       | ms/call | ms/step |
|------------------------------------------------------------------------------------------|---------|---------|
| `layer`                                                                                  | 0.830   | 3.320   |
| `  attn`                                                                                 | 0.212   | 0.847   |
| `    attn.wqkv_a`                                                                        | 0.013   | 0.051   |
| `    attn.wq_b`                                                                          | 0.024   | 0.097   |
| `    attn.wo_b`                                                                          | 0.038   | 0.152   |
| `    attn.sources :: kv-source compressor + indexer (backend forward_low_ratio_sources)` | 0.040   | 0.160   |
| `    attn.<rest> :: q/kv norm+rope+wo_a (fused)+kv write+sparse attn kernel`             | 0.097   | 0.388   |
| `  mlp`                                                                                  | 0.345   | 1.379   |
| `    mlp.gate`                                                                           | 0.012   | 0.050   |
| `    mlp.topk`                                                                           | 0.005   | 0.021   |
| `    mlp.experts`                                                                        | 0.320   | 1.280   |
| `    mlp.shared_experts`                                                                 | 0.039   | 0.157   |
| `    mlp.<rest> :: shared+routed add, post-expert collective`                            | -0.032  | -0.128  |
| `  layer.<rest> :: mHC boundary (hc_post+hc_pre+norms, fused)+row transport+collectives` | 0.273   | 1.094   |

## Roll-up -- one step

| op                                 | x  | ms/call | ms/step |
|------------------------------------|----|---------|---------|
| moe+c0 layer                       | 1  | 0.728   | 0.728   |
| moe+c0+engram layer                | 1  | 0.723   | 0.723   |
| moe+c0+engram engram               | 1  | 0.195   | 0.195   |
| moe+c2+kvsrc+indexer layer         | 2  | 0.857   | 1.715   |
| moe+c2 layer                       | 15 | 0.782   | 11.729  |
| moe+c2+kvsrc+indexer+engram layer  | 1  | 0.852   | 0.852   |
| moe+c2+kvsrc+indexer+engram engram | 1  | 0.195   | 0.195   |
| moe+c1+kvsrc+indexer+late layer    | 1  | 0.855   | 0.855   |
| moe+c1+late layer                  | 15 | 0.782   | 11.727  |
| moe+c1+indexer+late layer          | 4  | 0.830   | 3.320   |
| embed_tokens                       | 1  | 0.002   | 0.002   |
| engram_hasher                      | 1  | 0.005   | 0.005   |
| hc_head                            | 1  | 0.003   | 0.003   |
| norm                               | 1  | 0.003   | 0.003   |
| logits                             | 1  | 0.332   | 0.332   |

## Draft model -- per op

| draft op                      | ms/call | % of the draft model row |
|-------------------------------|---------|--------------------------|
| `s0.attn`                     | 0.163   | 8.9%                     |
| `s1.attn`                     | 0.163   | 8.9%                     |
| `s2.attn`                     | 0.162   | 8.9%                     |
| `s1.mlp`                      | 0.140   | 7.7%                     |
| `s0.mlp`                      | 0.140   | 7.7%                     |
| `s2.mlp`                      | 0.139   | 7.6%                     |
| `s1.mlp.experts`              | 0.130   | 7.1%                     |
| `s0.mlp.experts`              | 0.129   | 7.1%                     |
| `s2.mlp.experts`              | 0.129   | 7.1%                     |
| `s0.main_proj`                | 0.062   | 3.4%                     |
| `s1.mlp.shared_experts`       | 0.041   | 2.2%                     |
| `s2.mlp.shared_experts`       | 0.041   | 2.2%                     |
| `s0.mlp.shared_experts`       | 0.041   | 2.2%                     |
| `s0.attn.wo_b`                | 0.037   | 2.0%                     |
| `s1.attn.wo_b`                | 0.037   | 2.0%                     |
| `s2.attn.wo_b`                | 0.036   | 2.0%                     |
| `s2.attn.wq_b`                | 0.026   | 1.4%                     |
| `s0.attn.wq_b`                | 0.025   | 1.4%                     |
| `s1.attn.wq_b`                | 0.025   | 1.4%                     |
| `s0.attn.wq_a`                | 0.020   | 1.1%                     |
| `s2.attn.wq_a`                | 0.020   | 1.1%                     |
| `s1.attn.wq_a`                | 0.020   | 1.1%                     |
| `s2.attn.wkv`                 | 0.012   | 0.6%                     |
| `s0.attn.wkv`                 | 0.012   | 0.6%                     |
| `s1.attn.wkv`                 | 0.012   | 0.6%                     |
| `s0.mlp.gate`                 | 0.007   | 0.4%                     |
| `s1.mlp.gate`                 | 0.007   | 0.4%                     |
| `s2.mlp.gate`                 | 0.007   | 0.4%                     |
| `s0.mlp.topk`                 | 0.003   | 0.2%                     |
| `s1.mlp.topk`                 | 0.003   | 0.2%                     |
| `s2.mlp.topk`                 | 0.003   | 0.2%                     |
| `s0.main_norm`                | 0.003   | 0.1%                     |
| `s0.input_layernorm`          | 0.003   | 0.1%                     |
| `s2.input_layernorm`          | 0.003   | 0.1%                     |
| `s1.input_layernorm`          | 0.003   | 0.1%                     |
| `s1.post_attention_layernorm` | 0.003   | 0.1%                     |
| `s0.post_attention_layernorm` | 0.003   | 0.1%                     |
| `s2.norm`                     | 0.003   | 0.1%                     |
| `s2.post_attention_layernorm` | 0.003   | 0.1%                     |
| `embed_tokens`                | 0.002   | 0.1%                     |

The `draft model` row in the roll-up is the draft forward(s) of one step timed in place under their own graphs (1.824 ms), not this table: the draft is not decomposed into the roll-up (the glm52 port keeps it one row too). These per-op rows are one call each, for ranking inside the draft.

## Coverage

| layer kind                  | hook not called          | possible containing row                            |
|-----------------------------|--------------------------|----------------------------------------------------|
| draft                       | markov_head              | unattributed (no parent residual)                  |
| draft                       | s0.attn.wo_a             | unattributed (no parent residual)                  |
| draft                       | s1.attn.wo_a             | unattributed (no parent residual)                  |
| draft                       | s2.attn.wo_a             | unattributed (no parent residual)                  |
| moe+c0+engram               | attn.wo_a                | attn.<rest>                                        |
| moe+c0+engram               | input_layernorm          | layer.<rest>                                       |
| moe+c0+engram               | post_attention_layernorm | layer.<rest>                                       |
| moe+c0                      | attn.wo_a                | attn.<rest>                                        |
| moe+c0                      | input_layernorm          | layer.<rest>                                       |
| moe+c0                      | post_attention_layernorm | layer.<rest>                                       |
| moe+c1+indexer+late         | attn.indexer             | attn.sources (timed through the backend call site) |
| moe+c1+indexer+late         | attn.wo_a                | attn.<rest>                                        |
| moe+c1+indexer+late         | input_layernorm          | layer.<rest>                                       |
| moe+c1+indexer+late         | post_attention_layernorm | layer.<rest>                                       |
| moe+c1+kvsrc+indexer+late   | attn.compressor          | attn.sources (timed through the backend call site) |
| moe+c1+kvsrc+indexer+late   | attn.indexer             | attn.sources (timed through the backend call site) |
| moe+c1+kvsrc+indexer+late   | attn.wo_a                | attn.<rest>                                        |
| moe+c1+kvsrc+indexer+late   | input_layernorm          | layer.<rest>                                       |
| moe+c1+kvsrc+indexer+late   | post_attention_layernorm | layer.<rest>                                       |
| moe+c1+late                 | attn.wo_a                | attn.<rest>                                        |
| moe+c1+late                 | input_layernorm          | layer.<rest>                                       |
| moe+c1+late                 | post_attention_layernorm | layer.<rest>                                       |
| moe+c2+kvsrc+indexer+engram | attn.compressor          | attn.sources (timed through the backend call site) |
| moe+c2+kvsrc+indexer+engram | attn.indexer             | attn.sources (timed through the backend call site) |
| moe+c2+kvsrc+indexer+engram | attn.wo_a                | attn.<rest>                                        |
| moe+c2+kvsrc+indexer+engram | input_layernorm          | layer.<rest>                                       |
| moe+c2+kvsrc+indexer+engram | post_attention_layernorm | layer.<rest>                                       |
| moe+c2+kvsrc+indexer        | attn.compressor          | attn.sources (timed through the backend call site) |
| moe+c2+kvsrc+indexer        | attn.indexer             | attn.sources (timed through the backend call site) |
| moe+c2+kvsrc+indexer        | attn.wo_a                | attn.<rest>                                        |
| moe+c2+kvsrc+indexer        | input_layernorm          | layer.<rest>                                       |
| moe+c2+kvsrc+indexer        | post_attention_layernorm | layer.<rest>                                       |
| moe+c2                      | attn.wo_a                | attn.<rest>                                        |
| moe+c2                      | input_layernorm          | layer.<rest>                                       |
| moe+c2                      | post_attention_layernorm | layer.<rest>                                       |

Hooked but never called during the recording forward. A name is missing either because this layer kind does not run that op, or because a fused kernel reads the module's weight directly (DSv4.1 on gfx950: the mHC boundary kernel applies `input_layernorm` / `post_attention_layernorm` itself). A parent residual can contain this work; missing globals are not covered by layer residuals.

## Not replayable

| layer kind | op         | its ms now sits in    | why it could not be replayed                                                                                |
|------------|------------|-----------------------|-------------------------------------------------------------------------------------------------------------|
| draft      | `s0.layer` | the `draft model` row | RuntimeError: The size of tensor a (240) must match the size of tensor b (200) at non-singleton dimension 0 |
| draft      | `s1.layer` | the `draft model` row | RuntimeError: The size of tensor a (240) must match the size of tensor b (200) at non-singleton dimension 0 |
| draft      | `s2.layer` | the `draft model` row | RuntimeError: The size of tensor a (240) must match the size of tensor b (200) at non-singleton dimension 0 |

These ops ran in the recording forward, so their cost is real and is in the parent row; what is missing is the row that would separate it out. Read the named `<rest>` row as an upper bound, not a measurement.
