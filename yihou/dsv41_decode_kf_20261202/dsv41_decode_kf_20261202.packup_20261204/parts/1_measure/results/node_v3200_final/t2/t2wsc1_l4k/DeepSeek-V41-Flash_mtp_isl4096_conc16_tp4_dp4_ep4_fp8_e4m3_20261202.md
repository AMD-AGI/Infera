# DeepSeek-V41-Flash MTP decode profile

2026-12-02 18:39 UTC

## Summary

| metric       | value        | note                                                                                                                                                                                                                                                                                           |
|--------------|--------------|------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| forward time | 19.359 ms    | every model forward of one DSPARK step (draft proposal forward(s) and the target verify), each timed in place under its own graph and summed. Not the whole step: sampling, accept/reject and bookkeeping between them are only visible under --full-step (run automatically after this pass). |
| roll-up      | 19.163 ms    | sum of the per-op leaf rows below + the draft model row                                                                                                                                                                                                                                        |
| ratio        | 0.990        | roll-up / forward time; agreement does not prove coverage or numerical correctness; the draft is one row in both                                                                                                                                                                               |
| throughput   | 2900.9 tok/s | at CONC 16, accept len 3.51 from SGLANG_SIMULATE_ACC_LEN -- an assumption the server is also run under, not something measured here                                                                                                                                                            |
| ITL          | 5.515 ms     | forward time / accept len, per request -- a floor, the non-forward part is not counted                                                                                                                                                                                                         |

## Top kernels -- one step

| rank | API                                                                                                             | ms    | Kineto ms | share | calls | collective | target | hottest kernel                                                                                                                                                                                                                                                                                                                                                                            |
|------|-----------------------------------------------------------------------------------------------------------------|-------|-----------|-------|-------|------------|--------|-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| 1    | `aiter::fused_moe_ → aiter.ops.flydsl.kernels.tensor_shim._run_compiled:318`                                    | 8.412 | 8.135     | 43.9% | 80    |            | yes    | `mfma_moe1_silu_mul_afp8_wfp4_fp8_t32x128x256_pm1_fp8q_sort_async_gui_v2out_v33`                                                                                                                                                                                                                                                                                                          |
| 2    | `aiter::gemm_a8w8_blockscale → aiter.ops.triton.gemm.basic.gemm_afp8wfp8.gemm_afp8wfp8:123`                     | 2.251 | 2.823     | 11.7% | 290   |            | yes    | `_gemm_afp8wfp8_kernel_BLOCK_SIZE_M_32_BLOCK_SIZE_N_32_BLOCK_SIZE_K_256_GROUP_SIZE_M_1_A_SCALE_K_GROUP_32_B_SCALE_N_GROUP_32_B_SCALE_K_GROUP_32_FUSED_SPLITS_5_N_FIRST_0_num_warps_4_num_stages_2_waves_per_eu_0_matrix_instr_nonkdim_16_cache_modifier_CG_NUM_KSPLIT_5_SPLITK_BLOCK_SIZE_1024`                                                                                           |
| 3    | `sglang.srt.distributed.device_communicators.pynccl_wrapper.ncclGroupEnd:677`                                   | 1.517 | 15.047    | 7.9%  | 40    | yes        |        | `ncclDevKernel_Generic_1(ncclDevKernelArgsStorage<4096ul>)`                                                                                                                                                                                                                                                                                                                               |
| 4    | `sglang::reg_all_gather_into_tensor → aiter.dist.device_communicators.custom_all_reduce.all_gather_unreg:2531`  | 1.048 | 10.392    | 5.5%  | 80    | yes        |        | `void aiter::allgather_vec<std::bfloat16_t, 4>(aiter::RankData*, aiter::RankSignals, aiter::Signal*, std::bfloat16_t*, int, int)`                                                                                                                                                                                                                                                         |
| 5    | `aiter.fused_moe._moe_sorting_impl:600 → aiter::moe_sorting_opus_fwd`                                           | 0.811 | 0.785     | 4.2%  | 80    |            | yes    | `void aiter::opus_moe_sorting_entry<aiter::MoeSortingMultiPhaseKernel_P0_v2<aiter::MoeSortingProblemMp<int, float, int, 1, true, false, true> >, aiter::MoeSortingMultiPhaseKernel_P0_v2<aiter::MoeSortingProblemMp<int, float, int, 1, true, false, true> >::Kargs>(aiter::MoeSortingMultiPhaseKernel_P0_v2<aiter::MoeSortingProblemMp<int, float, int, 1, true, false, true> >::Kargs)` |
| 6    | `aiter.ops.triton.attention.pa_decode_sparse._pa_decode_sparse_gfx950_gluon:731`                                | 0.639 | 0.723     | 3.3%  | 40    |            | yes    | `_sparse_mla_BLOCK_M_32_BLOCK_K_64_HEAD_SIZE_512_SPLIT_K_1_MAIN_FMT_FP8_DSV4_MLA_ROPE_SEPARATE_0`                                                                                                                                                                                                                                                                                         |
| 7    | `sglang.kernels.ops.layernorm.mhc_boundary_hip._hc_boundary_partials:622`                                       | 0.488 | 0.774     | 2.5%  | 80    |            | yes    | `_hc_boundary_partial_kernel`                                                                                                                                                                                                                                                                                                                                                             |
| 8    | `sglang.kernels.ops.layernorm.mhc_boundary_hip.rmsnorm_with_sinkhorn:388`                                       | 0.380 | 0.602     | 2.0%  | 80    |            |        | `_rmsnorm_sinkhorn_kernel`                                                                                                                                                                                                                                                                                                                                                                |
| 9    | `aiter.ops.opus.gemm_op_a8w8._launch_bmm_a8w8_mxscale_opus:711 → aiter::_opus_gemm_a8w8_mxscale_bmm_launch_raw` | 0.321 | 0.363     | 1.7%  | 40    |            |        | `_Z38gemm_a8w8_mxscale_flatmm_splitk_kernelI62opus_gemm_a8w8_mxscale_flatmm_splitk_bpreshuffle_traits_gfx950ILi256EN4opus3seqIJLi32ELi32ELi256EEEENS1_5tupleIJDB8_S5_ffhEEENS2_IJLi16ELi16ELi4EEEENS2_IJLi1ELi32ELi32EEEELi2ELb0ELb0ELb0EEDF16bLb0ELb0ELb1ELb0ELb0EEv35opus_gemm_scale_splitk_kargs_gfx950`                                                                               |
| 10   | `sglang.kernels.ops.attention.dsv4.norm_rope.fused_k_norm_rope_flashmla:304`                                    | 0.278 | 0.315     | 1.5%  | 40    |            |        | `void sglang::fused_k_norm_rope_flashmla<__hip_bfloat16, 512l, 64l, long, 8, (sglang::deepseek_v4::KVLayout)0, false, true>(sglang::FusedKNormRopeFlashMLAParams)`                                                                                                                                                                                                                        |

Kineto ms of each timed leaf row scaled to its graph time (factors 0.63..1.03, 2 collective-heavy row(s) clamped); collectives take the row's residual. Targets are the top 5 non-collective groups plus ties.

## Config

| item        | value                                                                                                                                                                                                                                                                 |
|-------------|-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| model       | `DeepseekV4ForCausalLM`  /models/DeepSeek-V4.1-Flash                                                                                                                                                                                                                  |
| layers      | 40 layers -- moe+c0 1 (0), moe+c0+engram 1 (1), moe+c2+kvsrc+indexer 2 (2,8), moe+c2 15 (3-7,9-13,15-19), moe+c2+kvsrc+indexer+engram 1 (14), moe+c1+kvsrc+indexer+late 1 (20), moe+c1+late 15 (21-23,25-27,29-31,33-35,37-39), moe+c1+indexer+late 4 (24,28,32,36)   |
| parallel    | TP 4, attn-DP 4, attn-TP 1, MoE-EP 4                                                                                                                                                                                                                                  |
| batch       | CONC 16, 4 requests per rank                                                                                                                                                                                                                                          |
| context     | ISL 4096 per request                                                                                                                                                                                                                                                  |
| KV setup    | synthetic: native full allocation of the ISL context, random KV bytes (no prefill forward), target + draft pools                                                                                                                                                      |
| routing     | seeded balanced (seed 1234) on every MoE layer, hash layers included                                                                                                                                                                                                  |
| kv dtype    | `fp8_e4m3`                                                                                                                                                                                                                                                            |
| spec        | DSPARK, block 5, 6 verify tokens; simulated acceptance 3.51 (match-expected). One step is the draft proposal, the target verify and the accept/commit -- the per-op rows below are the verify's share, measured on the target stack only; the draft model is one row. |
| weights     | `auto` load, fp8 block 32x32 quantized, experts fp4, bfloat16 elsewhere                                                                                                                                                                                               |
| measurement | 20 graph replays per op; 20 calls per graph, more for a weight small enough to rotate over the 512 MB buffer, max over ranks (EP)                                                                                                                                     |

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
- this run uses 16,384 context tokens, 0.0% of this rank's full-KV pool
- EP 4: this rank holds 96 routed experts at full intermediate width

## Hotspots -- one step, all layers

| op / kernel | ms/step | share | kernel calls/step | profile GPU ms/step | % of module GPU | Python / dispatcher API |
| --- | --- | --- | --- | --- | --- | --- |
| `mlp.experts` | 9.464 | 49.4% |  |  |  |  |
|   ↳ `mfma_moe1_silu_mul_afp8_wfp4_fp8_t32x128x256_pm1_fp8q_sort_async_gui_v2out_v33` |  |  | 40 | 5.430 | 59.32% | `aiter::fused_moe_ → aiter.ops.flydsl.kernels.tensor_shim._run_compiled:318` |
|   ↳ `gemm2_a4w4_port_hmax8192_imax2304_bm32_nt_atomic_a8_bhoist_apf_spart4x2_bf16lds_v2_biasabi7` |  |  | 40 | 2.706 | 29.56% | `aiter::fused_moe_ → aiter.ops.flydsl.kernels.tensor_shim._run_compiled:318` |
|   ↳ `void aiter::opus_moe_sorting_entry<aiter::MoeSortingMultiPhaseKernel_P0_v2<aiter::MoeSortingProblemMp<int, float, int, 1, true, false, true> >, aiter::MoeSortingMultiPhaseKernel_P0_v2<aiter::MoeSortingProblemMp<int, float, int, 1, true, false, true> >::Kargs>(aiter::MoeSortingMultiPhaseKernel_P0_v2<aiter::MoeSortingProblemMp<int, float, int, 1, true, false, true> >::Kargs)` |  |  | 40 | 0.607 | 6.64% | `aiter.fused_moe._moe_sorting_impl:600 → aiter::moe_sorting_opus_fwd` |
|   ↳ `_ZN5aiter30fused_mx_quant_moe_sort_kernelIDF16bDB8_Li256ELi32EEEvPT0_PhPKT_PKiS9_PKfiiiiiiiiib` |  |  | 40 | 0.233 | 2.55% | `aiter.ops.quant.fused_dynamic_mx_quant_moe_sort:1132 → aiter::fused_dynamic_mx_quant_moe_sort_hip_bounded` |
|   ↳ `void aiter::opus_moe_sorting_entry<aiter::MoeSortingMultiPhaseKernel_P23<aiter::MoeSortingProblemMp<int, float, int, 1, true, false, true> >, aiter::MoeSortingMultiPhaseKernel_P23<aiter::MoeSortingProblemMp<int, float, int, 1, true, false, true> >::Kargs>(aiter::MoeSortingMultiPhaseKernel_P23<aiter::MoeSortingProblemMp<int, float, int, 1, true, false, true> >::Kargs)` |  |  | 40 | 0.177 | 1.94% | `aiter.fused_moe._moe_sorting_impl:600 → aiter::moe_sorting_opus_fwd` |
| `layer.<rest> :: mHC boundary (hc_post+hc_pre+norms, fused)+row transport+collectives` | 4.334 | 22.6% |  |  |  |  |
|   ↳ `ncclDevKernel_Generic_1(ncclDevKernelArgsStorage<4096ul>)` |  |  | 40 | 15.047 | 53.27% | `sglang.srt.distributed.device_communicators.pynccl_wrapper.ncclGroupEnd:677` |
|   ↳ `void aiter::allgather_vec<std::bfloat16_t, 4>(aiter::RankData*, aiter::RankSignals, aiter::Signal*, std::bfloat16_t*, int, int)` |  |  | 40 | 10.250 | 36.29% | `sglang::reg_all_gather_into_tensor → aiter.dist.device_communicators.custom_all_reduce.all_gather_unreg:2531` |
|   ↳ `_hc_boundary_partial_kernel` |  |  | 80 | 0.774 | 2.74% | `sglang.kernels.ops.layernorm.mhc_boundary_hip._hc_boundary_partials:622` |
|   ↳ `_rmsnorm_sinkhorn_kernel` |  |  | 80 | 0.602 | 2.13% | `sglang.kernels.ops.layernorm.mhc_boundary_hip.rmsnorm_with_sinkhorn:388` |
|   ↳ `_gemm_afp8wfp8_kernel_BLOCK_SIZE_M_32_BLOCK_SIZE_N_32_BLOCK_SIZE_K_256_GROUP_SIZE_M_1_A_SCALE_K_GROUP_32_B_SCALE_N_GROUP_32_B_SCALE_K_GROUP_32_FUSED_SPLITS_5_N_FIRST_0_num_warps_4_num_stages_2_waves_per_eu_0_matrix_instr_nonkdim_16_cache_modifier_CG_NUM_KSPLIT_5_SPLITK_BLOCK_SIZE_1024` |  |  | 40 | 0.414 | 1.46% | `aiter::gemm_a8w8_blockscale → aiter.ops.triton.gemm.basic.gemm_afp8wfp8.gemm_afp8wfp8:123` |
|   ↳ `_gemm_afp8wfp8_kernel_BLOCK_SIZE_M_32_BLOCK_SIZE_N_64_BLOCK_SIZE_K_256_GROUP_SIZE_M_1_A_SCALE_K_GROUP_32_B_SCALE_N_GROUP_32_B_SCALE_K_GROUP_32_FUSED_SPLITS_3_N_FIRST_0_num_warps_4_num_stages_3_waves_per_eu_0_matrix_instr_nonkdim_16_cache_modifier_NONE_NUM_KSPLIT_3_SPLITK_BLOCK_SIZE_768` |  |  | 40 | 0.317 | 1.12% | `aiter::gemm_a8w8_blockscale → aiter.ops.triton.gemm.basic.gemm_afp8wfp8.gemm_afp8wfp8:123` |
|   ↳ `void at::native::elementwise_kernel_manual_unroll<128, 8, at::native::gpu_kernel_impl_nocast<at::native::(anonymous namespace)::masked_fill_kernel(at::TensorIterator&, c10::Scalar const&)::{lambda()#1}::operator()() const::{lambda()#12}::operator()() const::{lambda(c10::BFloat16, bool)#1}>(at::TensorIteratorBase&, at::native::(anonymous namespace)::masked_fill_kernel(at::TensorIterator&, c10::Scalar const&)::{lambda()#1}::operator()() const::{lambda()#12}::operator()() const::{lambda(c10::BFloat16, bool)#1} const&)::{lambda(int, bool)#1}>(int, at::native::gpu_kernel_impl_nocast<at::native::(anonymous namespace)::masked_fill_kernel(at::TensorIterator&, c10::Scalar const&)::{lambda()#1}::operator()() const::{lambda()#12}::operator()() const::{lambda(c10::BFloat16, bool)#1}>(at::TensorIteratorBase&, at::native::(anonymous namespace)::masked_fill_kernel(at::TensorIterator&, c10::Scalar const&)::{lambda()#1}::operator()() const::{lambda()#12}::operator()() const::{lambda(c10::BFloat16, bool)#1} const&)::{lambda(int, bool)#1})` |  |  | 40 | 0.192 | 0.68% | `sglang.srt.models.deepseek_common.moe_transport._mask_dp_pad_rows:72 → aten::masked_fill_` |
|   ↳ `void at::native::elementwise_kernel_manual_unroll<128, 4, at::native::gpu_kernel_impl<at::native::(anonymous namespace)::CompareFunctor<long> >(at::TensorIteratorBase&, at::native::(anonymous namespace)::CompareFunctor<long> const&)::{lambda(int, bool)#2}>(int, at::native::gpu_kernel_impl<at::native::(anonymous namespace)::CompareFunctor<long> >(at::TensorIteratorBase&, at::native::(anonymous namespace)::CompareFunctor<long> const&)::{lambda(int, bool)#2})` |  |  | 40 | 0.177 | 0.63% | `sglang.srt.models.deepseek_common.moe_transport._mask_dp_pad_rows:72 → aten::ge` |
|   ↳ `Memcpy DtoD (Device -> Device)` |  |  | 40 | 0.142 | 0.50% | `sglang::reg_all_gather_into_tensor → aiter.dist.device_communicators.custom_all_reduce.all_gather_unreg:2531` |
|   ↳ `void at::native::vectorized_elementwise_kernel<8, at::native::CUDAFunctor_add<c10::BFloat16>, std::array<char*, 3ul> >(int, at::native::CUDAFunctor_add<c10::BFloat16>, std::array<char*, 3ul>)` |  |  | 40 | 0.142 | 0.50% | `sglang.srt.models.deepseek_common.moe_transport.return_output:227 → aten::add` |
|   ↳ `_silu_and_mul_clamp_kernel` |  |  | 40 | 0.113 | 0.40% | `sglang.kernels.ops.activation.silu_and_mul_clamp_hip.silu_and_mul_clamp_triton:79` |
|   ↳ `void (anonymous namespace)::elementwise_kernel_with_index_grid_stride<int, at::native::arange_cuda_out(c10::Scalar const&, c10::Scalar const&, c10::Scalar const&, at::Tensor&)::{lambda()#1}::operator()() const::{lambda()#4}::operator()() const::{lambda(long)#1}>(int, at::native::arange_cuda_out(c10::Scalar const&, c10::Scalar const&, c10::Scalar const&, at::Tensor&)::{lambda()#1}::operator()() const::{lambda()#4}::operator()() const::{lambda(long)#1}, function_traits<at::native::arange_cuda_out(c10::Scalar const&, c10::Scalar const&, c10::Scalar const&, at::Tensor&)::{lambda()#1}::operator()() const::{lambda()#4}::operator()() const::{lambda(long)#1}>::result_type*)` |  |  | 40 | 0.066 | 0.23% | `sglang.srt.models.deepseek_common.moe_transport._mask_dp_pad_rows:72 → aten::arange` |
|   ↳ `void at::native::elementwise_kernel_manual_unroll<128, 8, at::native::gpu_kernel_impl_nocast<at::native::direct_copy_kernel_cuda(at::TensorIteratorBase&)::{lambda()#3}::operator()() const::{lambda()#12}::operator()() const::{lambda(c10::BFloat16)#1}>(at::TensorIteratorBase&, at::native::direct_copy_kernel_cuda(at::TensorIteratorBase&)::{lambda()#3}::operator()() const::{lambda()#12}::operator()() const::{lambda(c10::BFloat16)#1} const&)::{lambda(int, bool)#1}>(int, at::native::gpu_kernel_impl_nocast<at::native::direct_copy_kernel_cuda(at::TensorIteratorBase&)::{lambda()#3}::operator()() const::{lambda()#12}::operator()() const::{lambda(c10::BFloat16)#1}>(at::TensorIteratorBase&, at::native::direct_copy_kernel_cuda(at::TensorIteratorBase&)::{lambda()#3}::operator()() const::{lambda()#12}::operator()() const::{lambda(c10::BFloat16)#1} const&)::{lambda(int, bool)#1})` |  |  | 1 | 0.005 | 0.02% | `sglang.srt.models.deepseek_common.amd.deepseek_v4_fused_mhc.hc_boundary:478 → aten::copy_` |
|   ↳ `void aiter::mhc_post_kernel<std::bfloat16_t, 4, 4, 1024, false>(std::bfloat16_t*, std::bfloat16_t*, std::bfloat16_t*, float*, float*, int, int, int, int, int)` |  |  | 1 | 0.003 | 0.01% | `aiter.ops.mhc.mhc_post:787 → aiter::_mhc_post` |
| `attn.<rest> :: q/kv norm+rope+wo_a (fused)+kv write+sparse attn kernel` | 1.684 | 8.8% |  |  |  |  |
|   ↳ `_sparse_mla_BLOCK_M_32_BLOCK_K_64_HEAD_SIZE_512_SPLIT_K_1_MAIN_FMT_FP8_DSV4_MLA_ROPE_SEPARATE_0` |  |  | 38 | 0.702 | 36.87% | `aiter.ops.triton.attention.pa_decode_sparse._pa_decode_sparse_gfx950_gluon:731` |
|   ↳ `_Z38gemm_a8w8_mxscale_flatmm_splitk_kernelI62opus_gemm_a8w8_mxscale_flatmm_splitk_bpreshuffle_traits_gfx950ILi256EN4opus3seqIJLi32ELi32ELi256EEEENS1_5tupleIJDB8_S5_ffhEEENS2_IJLi16ELi16ELi4EEEENS2_IJLi1ELi32ELi32EEEELi2ELb0ELb0ELb0EEDF16bLb0ELb0ELb1ELb0ELb0EEv35opus_gemm_scale_splitk_kargs_gfx950` |  |  | 40 | 0.363 | 19.06% | `aiter.ops.opus.gemm_op_a8w8._launch_bmm_a8w8_mxscale_opus:711 → aiter::_opus_gemm_a8w8_mxscale_bmm_launch_raw` |
|   ↳ `void sglang::fused_k_norm_rope_flashmla<__hip_bfloat16, 512l, 64l, long, 8, (sglang::deepseek_v4::KVLayout)0, false, true>(sglang::FusedKNormRopeFlashMLAParams)` |  |  | 40 | 0.315 | 16.53% | `sglang.kernels.ops.attention.dsv4.norm_rope.fused_k_norm_rope_flashmla:304` |
|   ↳ `_gfx_sparse_decode_reduce_kernel` |  |  | 38 | 0.184 | 9.68% | `sglang.kernels.ops.attention.sparse_decode_reduce_hip.gfx_sparse_split_reduce:78` |
|   ↳ `_rmsnorm_fake_quant_fp8_kernel` |  |  | 40 | 0.157 | 8.25% | `sglang.kernels.ops.layernorm.rmsnorm_fake_quant_amd_gfx95.rmsnorm_fake_quant_fp8:160` |
|   ↳ `_ZN5aiter31inverse_rope_group_quant_kernelIDF16bDF16bLi512ELi64ELi32ELi8ELi1ELNS_11ScaleLayoutE0ELNS_9TierOrderE0ELb0ELb0EEEvPKT_PDB8_PhPKlPKT0_SD_iiiiiillliiibbii` |  |  | 40 | 0.140 | 7.36% | `aiter.ops.inverse_rope_group_quant.inverse_rope_group_quant:91 → aiter::_inverse_rope_group_quant_kernel` |
|   ↳ `_mask_indices_by_length_kernel` |  |  | 8 | 0.023 | 1.20% | `sglang.kernels.ops.attention.dsv4.attn_glue_hip.mask_indices_by_length:57` |
|   ↳ `_sparse_mla_BLOCK_M_16_BLOCK_K_64_HEAD_SIZE_512_SPLIT_K_0_MAIN_FMT_FP8_DSV4_MLA_ROPE_SEPARATE_0` |  |  | 2 | 0.020 | 1.07% | `aiter.ops.triton.attention.pa_decode_sparse._pa_decode_sparse_gfx950_gluon:731` |
| `draft model` | 1.071 | 5.6% |  |  |  |  |
|   ↳ kernel profile unavailable |  |  |  |  |  |  |
| `mlp.shared_experts` | 0.658 | 3.4% |  |  |  |  |
|   ↳ `_gemm_afp8wfp8_kernel_BLOCK_SIZE_M_32_BLOCK_SIZE_N_32_BLOCK_SIZE_K_256_GROUP_SIZE_M_1_A_SCALE_K_GROUP_32_B_SCALE_N_GROUP_32_B_SCALE_K_GROUP_32_FUSED_SPLITS_5_N_FIRST_0_num_warps_4_num_stages_2_waves_per_eu_0_matrix_instr_nonkdim_16_cache_modifier_CG_NUM_KSPLIT_5_SPLITK_BLOCK_SIZE_1024` |  |  | 40 | 0.362 | 50.84% | `aiter::gemm_a8w8_blockscale → aiter.ops.triton.gemm.basic.gemm_afp8wfp8.gemm_afp8wfp8:123` |
|   ↳ `_gemm_afp8wfp8_kernel_BLOCK_SIZE_M_32_BLOCK_SIZE_N_64_BLOCK_SIZE_K_256_GROUP_SIZE_M_1_A_SCALE_K_GROUP_32_B_SCALE_N_GROUP_32_B_SCALE_K_GROUP_32_FUSED_SPLITS_3_N_FIRST_0_num_warps_4_num_stages_3_waves_per_eu_0_matrix_instr_nonkdim_16_cache_modifier_NONE_NUM_KSPLIT_3_SPLITK_BLOCK_SIZE_768` |  |  | 40 | 0.238 | 33.38% | `aiter::gemm_a8w8_blockscale → aiter.ops.triton.gemm.basic.gemm_afp8wfp8.gemm_afp8wfp8:123` |
|   ↳ `_silu_and_mul_clamp_kernel` |  |  | 40 | 0.112 | 15.78% | `sglang.kernels.ops.activation.silu_and_mul_clamp_hip.silu_and_mul_clamp_triton:79` |
| `attn.wo_b` | 0.575 | 3.0% |  |  |  |  |
|   ↳ `_gemm_afp8wfp8_kernel_BLOCK_SIZE_M_32_BLOCK_SIZE_N_32_BLOCK_SIZE_K_512_GROUP_SIZE_M_1_A_SCALE_K_GROUP_32_B_SCALE_N_GROUP_32_B_SCALE_K_GROUP_32_FUSED_SPLITS_3_N_FIRST_0_num_warps_4_num_stages_2_waves_per_eu_0_matrix_instr_nonkdim_16_cache_modifier_CG_NUM_KSPLIT_3_SPLITK_BLOCK_SIZE_3072` |  |  | 40 | 0.545 | 83.22% | `aiter::gemm_a8w8_blockscale → aiter.ops.triton.gemm.basic.gemm_afp8wfp8.gemm_afp8wfp8:123` |
|   ↳ `_mxfp8_quant_kernel` |  |  | 40 | 0.110 | 16.78% | `sglang.kernels.ops.quantization.mxfp8_amd_gfx95._mxfp8_e4m3_quantize_triton:63` |
| `attn.wq_b` | 0.437 | 2.3% |  |  |  |  |
|   ↳ `_gemm_afp8wfp8_packed_kernel_BLOCK_SIZE_M_32_BLOCK_SIZE_N_64_BLOCK_SIZE_K_256_K_PACK_1_A_SCALE_K_GROUP_32_B_SCALE_N_GROUP_32_B_SCALE_K_GROUP_32_SPLITK_BLOCK_SIZE_1280_FUSED_SPLITS_1_B_CACHE_MODIFIER_NONE_N_32768_K_1280_LAUNCH_OPTIONS_NUM_WARPS_4_NUM_STAGES_3_WAVES_PER_EU_0_MATRIX_INSTR_NONKDIM_16` |  |  | 40 | 0.577 | 100.00% | `aiter::gemm_a8w8_blockscale → aiter.ops.triton.gemm.basic.gemm_afp8wfp8.gemm_afp8wfp8:123` |
| `attn.sources :: kv-source compressor + indexer (backend forward_low_ratio_sources)` | 0.269 | 1.4% |  |  |  |  |
|   ↳ `void sglang::topk_mode_1::topk_main_kernel<false, 0, (sglang::topk_mode_1::TopKMode)2>(sglang::topk_mode_1::TopKPagedParams)` |  |  | 8 | 0.064 | 19.69% | `sglang.kernels.ops.attention.dsv4.topk.topk_transform_paged_v2:327` |
|   ↳ `pa_mqa_logits_fp4_rowgroup_kernel_0` |  |  | 8 | 0.059 | 18.33% | `aiter.ops.flydsl.kernels.tensor_shim._run_compiled:318` |
|   ↳ `_index_q_pack_weights_kernel` |  |  | 8 | 0.042 | 12.89% | `sglang.kernels.ops.attention.dsv4.fp4_indexer_hip.index_q_rope_pack_weights_flydsl:1119` |
|   ↳ `_gemm_afp8wfp8_packed_kernel_BLOCK_SIZE_M_32_BLOCK_SIZE_N_16_BLOCK_SIZE_K_1024_K_PACK_1_A_SCALE_K_GROUP_32_B_SCALE_N_GROUP_32_B_SCALE_K_GROUP_32_SPLITK_BLOCK_SIZE_2048_FUSED_SPLITS_1_B_CACHE_MODIFIER_NONE_N_4096_K_1280_LAUNCH_OPTIONS_NUM_WARPS_2_NUM_STAGES_3_WAVES_PER_EU_2_MATRIX_INSTR_NONKDIM_16` |  |  | 8 | 0.040 | 12.29% | `aiter::gemm_a8w8_blockscale → aiter.ops.triton.gemm.basic.gemm_afp8wfp8.gemm_afp8wfp8:123` |
|   ↳ `Cijk_Alik_Bljk_BSS_BH_Bias_S_HA_S_SAV_UserArgs_MT16x16x1024_MI16x16x1_SN_LDSB1_AFC0_AG0_AGGSUA0_AGNTAB0_AFEM1_AFEM1_ASEM1_BL1_BS1_CD1_1_CLR1_CLS0_CADS0_DTLA0_DTLB0_DTLM0_DTVA0_DTVB0_DTVMXSA0_DTVMXSB0_DTVSM0_DPLB0_EPS0_ELFLR0_EMLLn1_FDSI0_GRPM1_GRVWA8_GRVWB8_GSU0_GSUAMB_GLS0_HPLR0_ISA950_ICIW0_IU1_K1_LDSTI0_LBSPPA2048_LBSPPB2048_LBSPPMXSA0_LBSPPMXSB0_LBSPPM0_LPA16_LPB16_LPMXSA0_LPMXSB0_LPM0_LRVW8_LWPMn1_MIAV0_MIWT1_1_MXLIBL_MXSFNS_MO40_MGRIPM3_NTn1_NTA4_NTB0_NTC0_NTD0_NTE0_NTMXSA0_NTMXSB0_NTM0_NTWS0_NVn1_NVA0_NVB0_NVC0_NVD0_NVE0_NVMXSA0_NVMXSB0_NVM0_NVWS0_NEPBS0_NLCA1_NLCB1_ONLL1_PAP0_PGL0_PGR2_PLR1_PKA1_SGROB0_SIA3_SS1_SPO0_SRVW0_SSO0_SVW1_SK5_SKFTR0_SKFDPO0_SKWS0_SKXCCM0_SNLL0_SIP1_SGRO0_TDMI0_TDMIM0_TDMS0_TIN0_THn1_THA0_THB0_THC0_THD0_THE0_THMXSA0_THMXSB0_THM0_THWS0_TLDS1_TLDSM1_ULSGRO0_USL1_USLMX0_UDFMAC0_UIOFGRO0_UPLRP0_USFGRO0_USI0_VSn1_VWA1_VWB1_WSGRA0_WSGRB0_WS64_WG16_4_4_WGMXCCn1` |  |  | 3 | 0.032 | 9.81% | `sglang.kernels.ops.gemm.bf16_fp32._linear_bf16_fp32_cublas:106 → aten::mm` |
|   ↳ `_router_gemv_split_k_kernel` |  |  | 8 | 0.027 | 8.30% | `sglang.kernels.ops.gemm.router_gemv_hip.rocm_router_gemv_split_k:77` |
|   ↳ `Cijk_Alik_Bljk_BBS_BH_Bias_HA_S_SAV_UserArgs_MT16x16x256_MI16x16x1_SN_LDSB0_AFC0_AG0_AGGSUA0_AGNTAB0_AFEM1_AFEM1_ASEM1_BL1_BS1_CD1_1_CLR1_CLS0_CADS0_DTLA1_DTLB1_DTLM0_DTVA0_DTVB0_DTVMXSA0_DTVMXSB0_DTVSM0_DPLB1_EPS0_ELFLR0_EMLLn1_FDSI0_GRPM1_GRVWA8_GRVWB8_GSU0_GSUAMB_GLS0_HPLR0_ISA950_ICIW0_IU1_K1_LDSTI0_LBSPPA1024_LBSPPB1024_LBSPPMXSA0_LBSPPMXSB0_LBSPPM0_LPA32_LPB32_LPMXSA0_LPMXSB0_LPM0_LRVWn1_LWPMn1_MIAV0_MIWT1_1_MXLIBL_MXSFNS_MO40_MGRIPM1_NTn1_NTA0_NTB0_NTC0_NTD0_NTE0_NTMXSA0_NTMXSB0_NTM0_NTWS0_NVn1_NVA0_NVB0_NVC0_NVD0_NVE0_NVMXSA0_NVMXSB0_NVM0_NVWS0_NEPBS12_NLCA1_NLCB1_ONLL1_PAP0_PGL0_PGR4_PLR1_PKA1_SGROB1_SIA3_SS0_SPO1_SRVW0_SSO1_SVW4_SK5_SKFTR0_SKFDPO0_SKWS0_SKXCCM0_SNLL0_SIP1_SGRO0_TDMI0_TDMIM0_TDMS0_TIN1_THn1_THA0_THB0_THC0_THD0_THE0_THMXSA0_THMXSB0_THM0_THWS0_TLDS2_TLDSMn1_ULSGRO0_USL1_USLMX0_UDFMAC0_UIOFGRO0_UPLRP0_USFGRO0_USI0_VSn1_VWA1_VWB1_WSGRA0_WSGRB0_WS64_WG16_4_1_WGMXCCn1` |  |  | 4 | 0.018 | 5.59% | `torch.nn.modules.linear.forward:130 → aten::mm` |
|   ↳ `void sglang::flash_index_k_split_kernel<false, 128l, 64l, 64u, 2u, false, long>(sglang::IndexKSplitParams)` |  |  | 3 | 0.013 | 4.02% | `sglang.kernels.ops.attention.dsv4.fp4_indexer_rope_hip.index_k_norm_rope_pack_store_split:37` |
|   ↳ `void sglang::flash_c2_decode_kernel<(sglang::C2Mode)1, 512l, 64l, 7, long, long, (sglang::deepseek_v4::KVLayout)0, false>(sglang::Compress2DecodeParams)` |  |  | 3 | 0.011 | 3.56% | `sglang.kernels.ops.attention.dsv4.low_ratio_compress.c2_decode_norm_rope_store:135` |
|   ↳ `Cijk_Alik_Bljk_BBS_BH_Bias_HA_S_SAV_UserArgs_MT16x16x1024_MI16x16x1_SN_LDSB1_AFC0_AG0_AGGSUA0_AGNTAB0_AFEM1_AFEM1_ASEM1_BL1_BS1_CD1_1_CLR1_CLS0_CADS0_DTLA0_DTLB0_DTLM0_DTVA0_DTVB0_DTVMXSA0_DTVMXSB0_DTVSM0_DPLB0_EPS0_ELFLR0_EMLLn1_FDSI0_GRPM1_GRVWA8_GRVWB8_GSU0_GSUAMB_GLS0_HPLR0_ISA950_ICIW0_IU1_K1_LDSTI0_LBSPPA2048_LBSPPB2048_LBSPPMXSA0_LBSPPMXSB0_LBSPPM0_LPA16_LPB16_LPMXSA0_LPMXSB0_LPM0_LRVW8_LWPMn1_MIAV0_MIWT1_1_MXLIBL_MXSFNS_MO40_MGRIPM3_NTn1_NTA4_NTB0_NTC0_NTD0_NTE0_NTMXSA0_NTMXSB0_NTM0_NTWS0_NVn1_NVA0_NVB0_NVC0_NVD0_NVE0_NVMXSA0_NVMXSB0_NVM0_NVWS0_NEPBS0_NLCA1_NLCB1_ONLL1_PAP0_PGL0_PGR2_PLR1_PKA1_SGROB0_SIA3_SS1_SPO0_SRVW0_SSO0_SVW1_SK5_SKFTR0_SKFDPO0_SKWS0_SKXCCM0_SNLL0_SIP1_SGRO0_TDMI0_TDMIM0_TDMS0_TIN0_THn1_THA0_THB0_THC0_THD0_THE0_THMXSA0_THMXSB0_THM0_THWS0_TLDS1_TLDSM1_ULSGRO0_USL1_USLMX0_UDFMAC0_UIOFGRO0_UPLRP0_USFGRO0_USI0_VSn1_VWA1_VWB1_WSGRA0_WSGRB0_WS64_WG16_4_4_WGMXCCn1` |  |  | 1 | 0.010 | 3.19% | `torch.nn.modules.linear.forward:130 → aten::mm` |
|   ↳ `void sglang::flash_index_k_split_kernel<false, 128l, 64l, 64u, 1u, true, long>(sglang::IndexKSplitParams)` |  |  | 1 | 0.004 | 1.24% | `sglang.kernels.ops.attention.dsv4.fp4_indexer_rope_hip.index_k_norm_rope_pack_store_split:37` |
|   ↳ `void sglang::flash_c1_decode_kernel<512l, 64l, 8, long, long, (sglang::deepseek_v4::KVLayout)0, false>(sglang::Compress1DecodeParams)` |  |  | 1 | 0.004 | 1.10% | `sglang.kernels.ops.attention.dsv4.low_ratio_compress.c1_decode_norm_rope_store:52` |
| `attn.wqkv_a` | 0.245 | 1.3% |  |  |  |  |
|   ↳ `_gemm_afp8wfp8_kernel_BLOCK_SIZE_M_32_BLOCK_SIZE_N_64_BLOCK_SIZE_K_512_GROUP_SIZE_M_1_A_SCALE_K_GROUP_32_B_SCALE_N_GROUP_32_B_SCALE_K_GROUP_32_FUSED_SPLITS_5_N_FIRST_0_num_warps_8_num_stages_3_waves_per_eu_0_matrix_instr_nonkdim_16_cache_modifier_CG_NUM_KSPLIT_5_SPLITK_BLOCK_SIZE_1024` |  |  | 40 | 0.264 | 100.00% | `aiter::gemm_a8w8_blockscale → aiter.ops.triton.gemm.basic.gemm_afp8wfp8.gemm_afp8wfp8:123` |
| `mlp.gate` | 0.232 | 1.2% |  |  |  |  |
|   ↳ `hgemm_bf16_t32x32x64x9_kst4_w2x2x1_gm0_bias0_lnt_pft_0` |  |  | 40 | 0.226 | 100.00% | `aiter::gemm_a16w16 → aiter.ops.flydsl.kernels.kernels_common.run_cached:206` |
| `logits` | 0.210 | 1.1% |  |  |  |  |
|   ↳ `Cijk_Alik_Bljk_BBS_BH_Bias_HA_S_SAV_UserArgs_MT256x32x128_MI16x16x1_SN_LDSB1_AFC0_AG0_AGGSUA0_AGNTAB0_AFEM1_AFEM1_ASEM1_BL1_BS1_CD1_1_CLR1_CLS0_CADS0_DTLA0_DTLB0_DTLM0_DTVA0_DTVB0_DTVMXSA0_DTVMXSB0_DTVSM0_DPLB0_EPS0_ELFLR0_EMLLn1_FDSI0_GRPM1_GRVWA8_GRVWB8_GSU0_GSUAMB_GLS0_HPLR0_ISA950_ICIW0_IU1_K1_LDSTI0_LBSPPA2048_LBSPPB256_LBSPPMXSA0_LBSPPMXSB0_LBSPPM0_LPA16_LPB16_LPMXSA0_LPMXSB0_LPM0_LRVW8_LWPMn1_MIAV0_MIWT8_1_MXLIBL_MXSFNS_MO40_MGRIPM2_NTn1_NTA4_NTB0_NTC0_NTD0_NTE0_NTMXSA0_NTMXSB0_NTM0_NTWS0_NVn1_NVA0_NVB0_NVC0_NVD0_NVE0_NVMXSA0_NVMXSB0_NVM0_NVWS0_NEPBS0_NLCA1_NLCB1_ONLL1_PAP0_PGL0_PGR2_PLR1_PKA1_SGROB0_SIA3_SS1_SPO0_SRVW0_SSO0_SVW8_SK5_SKFTR0_SKFDPO0_SKWS0_SKXCCM0_SNLL0_SIP1_SGRO0_TDMI0_TDMIM0_TDMS0_TIN0_THn1_THA0_THB0_THC0_THD0_THE0_THMXSA0_THMXSB0_THM0_THWS0_TLDS1_TLDSM1_ULSGRO0_USL1_USLMX0_UDFMAC0_UIOFGRO0_UPLRP0_USFGRO0_USI0_VSn1_VWA8_VWB1_WSGRA0_WSGRB0_WS64_WG32_8_1_WGMXCCn1` |  |  | 1 | 0.206 | 97.63% | `sglang.srt.layers.logits_processor._compute_lm_head:1426 → aten::mm` |
|   ↳ `void at::native::vectorized_elementwise_kernel<4, at::native::bfloat16tofloat32_copy_kernel_cuda(at::TensorIteratorBase&)::{lambda(c10::BFloat16)#1}, std::array<char*, 2ul> >(int, at::native::bfloat16tofloat32_copy_kernel_cuda(at::TensorIteratorBase&)::{lambda(c10::BFloat16)#1}, std::array<char*, 2ul>)` |  |  | 1 | 0.005 | 2.37% | `sglang.srt.layers.logits_processor._copy_logits_to_buffer:1640 → aten::copy_` |
| `mlp.topk` | 0.182 | 0.9% |  |  |  |  |
|   ↳ `void aiter::topk_gating_kernel_opt<hip_bfloat16, hip_bfloat16, 384, true, 0>(hip_bfloat16 const*, hip_bfloat16 const*, float*, int*, unsigned long, int, int, float, int, int, int const*)` |  |  | 40 | 0.231 | 100.00% | `aiter.ops.topk.topk_gating:165 → aiter::topk_gating_fwd` |
| `engram :: Engram n-gram embedding gate (runs before the layer)` | 0.152 | 0.8% |  |  |  |  |
|   ↳ `ncclDevKernel_Generic_1(ncclDevKernelArgsStorage<4096ul>)` |  |  | 2 | 0.228 | 47.27% | `torch.distributed.distributed_c10d.reduce_scatter_tensor:4562 → record_param_comms` |
|   ↳ `ncclDevKernel_Generic_1(ncclDevKernelArgsStorage<4096ul>)` |  |  | 2 | 0.154 | 31.91% | `torch.distributed.distributed_c10d.all_gather_into_tensor:4090 → record_param_comms` |
|   ↳ `_gemm_afp8wfp8_kernel_BLOCK_SIZE_M_64_BLOCK_SIZE_N_64_BLOCK_SIZE_K_256_GROUP_SIZE_M_1_A_SCALE_K_GROUP_32_B_SCALE_N_GROUP_32_B_SCALE_K_GROUP_32_FUSED_SPLITS_1_N_FIRST_1_num_warps_4_num_stages_2_waves_per_eu_0_matrix_instr_nonkdim_32_cache_modifier_CG_NUM_KSPLIT_1_SPLITK_BLOCK_SIZE_6144` |  |  | 2 | 0.068 | 14.01% | `aiter::gemm_a8w8_blockscale → aiter.ops.triton.gemm.basic.gemm_afp8wfp8.gemm_afp8wfp8:123` |
|   ↳ `_engram_gather_kernel` |  |  | 2 | 0.012 | 2.58% | `sglang.kernels.ops.embeddings.engram_gather.engram_gather:129` |
|   ↳ `_engram_gate_kernel` |  |  | 2 | 0.009 | 1.82% | `sglang.kernels.ops.embeddings.engram_gate.fused_engram_gate:49` |
|   ↳ `_mxfp8_quant_kernel` |  |  | 2 | 0.007 | 1.49% | `sglang.kernels.ops.quantization.mxfp8_amd_gfx95._mxfp8_e4m3_quantize_triton:63` |
|   ↳ `Memcpy DtoD (Device -> Device)` |  |  | 2 | 0.004 | 0.93% | `sglang.srt.layers.engram._dp_global_buffer_lookup:1730 → aten::copy_` |
| `engram_hasher` | 0.004 | 0.0% |  |  |  |  |
|   ↳ `_engram_hash_kernel` |  |  | 1 | 0.006 | 100.00% | `sglang.kernels.ops.embeddings.engram_hash._launch_hash_kernel:223` |
| `norm` | 0.002 | 0.0% |  |  |  |  |
|   ↳ `void aiter::add_rmsnorm_quant_kernel<std::bfloat16_t, std::bfloat16_t, 256, 24, false, false, true, 1, false>(std::bfloat16_t*, std::bfloat16_t*, float*, std::bfloat16_t*, std::bfloat16_t*, std::bfloat16_t*, double, bool, int, int, int, int, int, int, int, bool, bool)` |  |  | 1 | 0.004 | 100.00% | `aiter.ops.rmsnorm._rms_norm_fwd_dispatch:409 → aiter::rmsnorm` |
| `hc_head :: final mHC combine` | 0.002 | 0.0% |  |  |  |  |
|   ↳ `_mhc_combine_kernel` |  |  | 1 | 0.003 | 100.00% | `sglang.kernels.ops.layernorm.mhc.mhc_combine:2793` |
| `embed_tokens` | 0.002 | 0.0% |  |  |  |  |
|   ↳ `void at::native::vectorized_gather_kernel<16, long>(char*, char*, long*, int, long, long, long, long, bool)` |  |  | 1 | 0.003 | 100.00% | `torch.nn.functional.embedding:2455 → aten::gather` |
| `mlp.<rest> :: shared+routed add, post-expert collective` | -0.359 | -1.9% |  |  |  |  |
|   ↳ no exclusive GPU kernels (all in child rows) |  |  | 0 | 0.000 | n/a |  |

Leaf rows only, so the shares add to 100%. A `<rest>` row is its parent minus the children listed under it, and the `::` tag names the work that lands there -- inline code and fused kernels with no module to hook. It is a difference of two measurements rather than a measurement, so any error in the parent or in any child lands in it at full size and reversed sign: a `<rest>` small next to its parent is mostly that error, and can read negative. 

Indented rows list **all** Kineto GPU kernels/copies from rank 0's standalone module replays (one eager sample per layer kind, multiplied by its layer count; globals once). Kernel percentages sum to 100% **within each module**. Parent `<rest>` samples exclude separately measured children through module hooks. The API column comes from the kernel's Kineto runtime correlation, nearest recorded Python frame, and dispatcher external ID. ms/step and share are graph timings; the profile columns are diagnostic.

Packages these APIs were loaded from: `aiter` = `/sgl-workspace/aiter/aiter`, `sglang` = `/sgl-workspace/sglang/python/sglang`, `torch` = `/opt/venv/lib/python3.12/site-packages/torch`.

## Per layer kind -- one step

### moe+c0 -- x1 layers

| op                                                                                       | ms/call | ms/step |
|------------------------------------------------------------------------------------------|---------|---------|
| `layer`                                                                                  | 0.415   | 0.415   |
| `  attn`                                                                                 | 0.058   | 0.058   |
| `    attn.wqkv_a`                                                                        | 0.006   | 0.006   |
| `    attn.wq_b`                                                                          | 0.011   | 0.011   |
| `    attn.wo_b`                                                                          | 0.014   | 0.014   |
| `    attn.<rest> :: q/kv norm+rope+wo_a (fused)+kv write+sparse attn kernel`             | 0.027   | 0.027   |
| `  mlp`                                                                                  | 0.249   | 0.249   |
| `    mlp.gate`                                                                           | 0.006   | 0.006   |
| `    mlp.topk`                                                                           | 0.005   | 0.005   |
| `    mlp.experts`                                                                        | 0.237   | 0.237   |
| `    mlp.shared_experts`                                                                 | 0.016   | 0.016   |
| `    mlp.<rest> :: shared+routed add, post-expert collective`                            | -0.014  | -0.014  |
| `  layer.<rest> :: mHC boundary (hc_post+hc_pre+norms, fused)+row transport+collectives` | 0.108   | 0.108   |

### moe+c0+engram -- x1 layers

| op                                                                                       | ms/call | ms/step |
|------------------------------------------------------------------------------------------|---------|---------|
| `layer`                                                                                  | 0.407   | 0.407   |
| `  attn`                                                                                 | 0.058   | 0.058   |
| `    attn.wqkv_a`                                                                        | 0.006   | 0.006   |
| `    attn.wq_b`                                                                          | 0.011   | 0.011   |
| `    attn.wo_b`                                                                          | 0.014   | 0.014   |
| `    attn.<rest> :: q/kv norm+rope+wo_a (fused)+kv write+sparse attn kernel`             | 0.026   | 0.026   |
| `  mlp`                                                                                  | 0.248   | 0.248   |
| `    mlp.gate`                                                                           | 0.006   | 0.006   |
| `    mlp.topk`                                                                           | 0.005   | 0.005   |
| `    mlp.experts`                                                                        | 0.237   | 0.237   |
| `    mlp.shared_experts`                                                                 | 0.016   | 0.016   |
| `    mlp.<rest> :: shared+routed add, post-expert collective`                            | -0.016  | -0.016  |
| `  layer.<rest> :: mHC boundary (hc_post+hc_pre+norms, fused)+row transport+collectives` | 0.101   | 0.101   |
| `engram :: Engram n-gram embedding gate (runs before the layer)`                         | 0.076   | 0.076   |

### moe+c2+kvsrc+indexer -- x2 layers

| op                                                                                       | ms/call | ms/step |
|------------------------------------------------------------------------------------------|---------|---------|
| `layer`                                                                                  | 0.493   | 0.987   |
| `  attn`                                                                                 | 0.122   | 0.243   |
| `    attn.wqkv_a`                                                                        | 0.006   | 0.012   |
| `    attn.wq_b`                                                                          | 0.011   | 0.022   |
| `    attn.wo_b`                                                                          | 0.014   | 0.029   |
| `    attn.sources :: kv-source compressor + indexer (backend forward_low_ratio_sources)` | 0.041   | 0.083   |
| `    attn.<rest> :: q/kv norm+rope+wo_a (fused)+kv write+sparse attn kernel`             | 0.049   | 0.097   |
| `  mlp`                                                                                  | 0.249   | 0.497   |
| `    mlp.gate`                                                                           | 0.006   | 0.012   |
| `    mlp.topk`                                                                           | 0.005   | 0.009   |
| `    mlp.experts`                                                                        | 0.236   | 0.473   |
| `    mlp.shared_experts`                                                                 | 0.016   | 0.033   |
| `    mlp.<rest> :: shared+routed add, post-expert collective`                            | -0.015  | -0.029  |
| `  layer.<rest> :: mHC boundary (hc_post+hc_pre+norms, fused)+row transport+collectives` | 0.123   | 0.246   |

### moe+c2 -- x15 layers

| op                                                                                       | ms/call | ms/step |
|------------------------------------------------------------------------------------------|---------|---------|
| `layer`                                                                                  | 0.437   | 6.558   |
| `  attn`                                                                                 | 0.073   | 1.095   |
| `    attn.wqkv_a`                                                                        | 0.006   | 0.091   |
| `    attn.wq_b`                                                                          | 0.011   | 0.163   |
| `    attn.wo_b`                                                                          | 0.014   | 0.214   |
| `    attn.<rest> :: q/kv norm+rope+wo_a (fused)+kv write+sparse attn kernel`             | 0.042   | 0.626   |
| `  mlp`                                                                                  | 0.257   | 3.853   |
| `    mlp.gate`                                                                           | 0.006   | 0.087   |
| `    mlp.topk`                                                                           | 0.005   | 0.068   |
| `    mlp.experts`                                                                        | 0.236   | 3.546   |
| `    mlp.shared_experts`                                                                 | 0.016   | 0.246   |
| `    mlp.<rest> :: shared+routed add, post-expert collective`                            | -0.006  | -0.094  |
| `  layer.<rest> :: mHC boundary (hc_post+hc_pre+norms, fused)+row transport+collectives` | 0.107   | 1.610   |

### moe+c2+kvsrc+indexer+engram -- x1 layers

| op                                                                                       | ms/call | ms/step |
|------------------------------------------------------------------------------------------|---------|---------|
| `layer`                                                                                  | 0.475   | 0.475   |
| `  attn`                                                                                 | 0.122   | 0.122   |
| `    attn.wqkv_a`                                                                        | 0.006   | 0.006   |
| `    attn.wq_b`                                                                          | 0.011   | 0.011   |
| `    attn.wo_b`                                                                          | 0.015   | 0.015   |
| `    attn.sources :: kv-source compressor + indexer (backend forward_low_ratio_sources)` | 0.041   | 0.041   |
| `    attn.<rest> :: q/kv norm+rope+wo_a (fused)+kv write+sparse attn kernel`             | 0.049   | 0.049   |
| `  mlp`                                                                                  | 0.248   | 0.248   |
| `    mlp.gate`                                                                           | 0.006   | 0.006   |
| `    mlp.topk`                                                                           | 0.005   | 0.005   |
| `    mlp.experts`                                                                        | 0.236   | 0.236   |
| `    mlp.shared_experts`                                                                 | 0.016   | 0.016   |
| `    mlp.<rest> :: shared+routed add, post-expert collective`                            | -0.015  | -0.015  |
| `  layer.<rest> :: mHC boundary (hc_post+hc_pre+norms, fused)+row transport+collectives` | 0.104   | 0.104   |
| `engram :: Engram n-gram embedding gate (runs before the layer)`                         | 0.076   | 0.076   |

### moe+c1+kvsrc+indexer+late -- x1 layers

| op                                                                                       | ms/call | ms/step |
|------------------------------------------------------------------------------------------|---------|---------|
| `layer`                                                                                  | 0.478   | 0.478   |
| `  attn`                                                                                 | 0.121   | 0.121   |
| `    attn.wqkv_a`                                                                        | 0.006   | 0.006   |
| `    attn.wq_b`                                                                          | 0.011   | 0.011   |
| `    attn.wo_b`                                                                          | 0.014   | 0.014   |
| `    attn.sources :: kv-source compressor + indexer (backend forward_low_ratio_sources)` | 0.041   | 0.041   |
| `    attn.<rest> :: q/kv norm+rope+wo_a (fused)+kv write+sparse attn kernel`             | 0.048   | 0.048   |
| `  mlp`                                                                                  | 0.248   | 0.248   |
| `    mlp.gate`                                                                           | 0.006   | 0.006   |
| `    mlp.topk`                                                                           | 0.005   | 0.005   |
| `    mlp.experts`                                                                        | 0.237   | 0.237   |
| `    mlp.shared_experts`                                                                 | 0.016   | 0.016   |
| `    mlp.<rest> :: shared+routed add, post-expert collective`                            | -0.016  | -0.016  |
| `  layer.<rest> :: mHC boundary (hc_post+hc_pre+norms, fused)+row transport+collectives` | 0.110   | 0.110   |

### moe+c1+late -- x15 layers

| op                                                                                       | ms/call | ms/step |
|------------------------------------------------------------------------------------------|---------|---------|
| `layer`                                                                                  | 0.435   | 6.522   |
| `  attn`                                                                                 | 0.073   | 1.100   |
| `    attn.wqkv_a`                                                                        | 0.006   | 0.092   |
| `    attn.wq_b`                                                                          | 0.011   | 0.164   |
| `    attn.wo_b`                                                                          | 0.014   | 0.217   |
| `    attn.<rest> :: q/kv norm+rope+wo_a (fused)+kv write+sparse attn kernel`             | 0.042   | 0.627   |
| `  mlp`                                                                                  | 0.254   | 3.812   |
| `    mlp.gate`                                                                           | 0.006   | 0.087   |
| `    mlp.topk`                                                                           | 0.005   | 0.068   |
| `    mlp.experts`                                                                        | 0.237   | 3.549   |
| `    mlp.shared_experts`                                                                 | 0.016   | 0.247   |
| `    mlp.<rest> :: shared+routed add, post-expert collective`                            | -0.009  | -0.139  |
| `  layer.<rest> :: mHC boundary (hc_post+hc_pre+norms, fused)+row transport+collectives` | 0.107   | 1.609   |

### moe+c1+indexer+late -- x4 layers

| op                                                                                       | ms/call | ms/step |
|------------------------------------------------------------------------------------------|---------|---------|
| `layer`                                                                                  | 0.470   | 1.878   |
| `  attn`                                                                                 | 0.103   | 0.413   |
| `    attn.wqkv_a`                                                                        | 0.006   | 0.025   |
| `    attn.wq_b`                                                                          | 0.011   | 0.044   |
| `    attn.wo_b`                                                                          | 0.014   | 0.057   |
| `    attn.sources :: kv-source compressor + indexer (backend forward_low_ratio_sources)` | 0.026   | 0.103   |
| `    attn.<rest> :: q/kv norm+rope+wo_a (fused)+kv write+sparse attn kernel`             | 0.046   | 0.184   |
| `  mlp`                                                                                  | 0.255   | 1.021   |
| `    mlp.gate`                                                                           | 0.006   | 0.023   |
| `    mlp.topk`                                                                           | 0.005   | 0.018   |
| `    mlp.experts`                                                                        | 0.237   | 0.949   |
| `    mlp.shared_experts`                                                                 | 0.016   | 0.066   |
| `    mlp.<rest> :: shared+routed add, post-expert collective`                            | -0.009  | -0.036  |
| `  layer.<rest> :: mHC boundary (hc_post+hc_pre+norms, fused)+row transport+collectives` | 0.111   | 0.445   |

## Roll-up -- one step

| op                                 | x  | ms/call | ms/step |
|------------------------------------|----|---------|---------|
| moe+c0 layer                       | 1  | 0.415   | 0.415   |
| moe+c0+engram layer                | 1  | 0.407   | 0.407   |
| moe+c0+engram engram               | 1  | 0.076   | 0.076   |
| moe+c2+kvsrc+indexer layer         | 2  | 0.493   | 0.987   |
| moe+c2 layer                       | 15 | 0.437   | 6.558   |
| moe+c2+kvsrc+indexer+engram layer  | 1  | 0.475   | 0.475   |
| moe+c2+kvsrc+indexer+engram engram | 1  | 0.076   | 0.076   |
| moe+c1+kvsrc+indexer+late layer    | 1  | 0.478   | 0.478   |
| moe+c1+late layer                  | 15 | 0.435   | 6.522   |
| moe+c1+indexer+late layer          | 4  | 0.470   | 1.878   |
| embed_tokens                       | 1  | 0.002   | 0.002   |
| engram_hasher                      | 1  | 0.004   | 0.004   |
| hc_head                            | 1  | 0.002   | 0.002   |
| norm                               | 1  | 0.002   | 0.002   |
| logits                             | 1  | 0.210   | 0.210   |

## Draft model -- per op

| draft op                      | ms/call | % of the draft model row |
|-------------------------------|---------|--------------------------|
| `s1.mlp`                      | 0.113   | 10.6%                    |
| `s2.mlp`                      | 0.113   | 10.6%                    |
| `s0.mlp`                      | 0.113   | 10.6%                    |
| `s2.mlp.experts`              | 0.106   | 9.9%                     |
| `s1.mlp.experts`              | 0.106   | 9.9%                     |
| `s0.mlp.experts`              | 0.105   | 9.8%                     |
| `s2.attn`                     | 0.096   | 9.0%                     |
| `s1.attn`                     | 0.096   | 8.9%                     |
| `s0.attn`                     | 0.095   | 8.9%                     |
| `s0.main_proj`                | 0.022   | 2.0%                     |
| `s0.mlp.shared_experts`       | 0.019   | 1.8%                     |
| `s1.mlp.shared_experts`       | 0.019   | 1.8%                     |
| `s2.mlp.shared_experts`       | 0.019   | 1.8%                     |
| `s2.attn.wq_a`                | 0.018   | 1.7%                     |
| `s0.attn.wq_a`                | 0.018   | 1.7%                     |
| `s1.attn.wq_a`                | 0.018   | 1.7%                     |
| `s0.attn.wo_b`                | 0.014   | 1.3%                     |
| `s1.attn.wo_b`                | 0.014   | 1.3%                     |
| `s2.attn.wo_b`                | 0.014   | 1.3%                     |
| `s0.attn.wq_b`                | 0.013   | 1.2%                     |
| `s1.attn.wq_b`                | 0.013   | 1.2%                     |
| `s2.attn.wq_b`                | 0.013   | 1.2%                     |
| `s2.attn.wkv`                 | 0.007   | 0.7%                     |
| `s1.attn.wkv`                 | 0.007   | 0.7%                     |
| `s0.attn.wkv`                 | 0.007   | 0.7%                     |
| `s0.mlp.gate`                 | 0.005   | 0.5%                     |
| `s1.mlp.gate`                 | 0.005   | 0.5%                     |
| `s2.mlp.gate`                 | 0.005   | 0.5%                     |
| `s1.mlp.topk`                 | 0.003   | 0.3%                     |
| `s0.mlp.topk`                 | 0.003   | 0.3%                     |
| `s2.mlp.topk`                 | 0.003   | 0.3%                     |
| `s1.input_layernorm`          | 0.002   | 0.2%                     |
| `s2.input_layernorm`          | 0.002   | 0.2%                     |
| `s2.norm`                     | 0.002   | 0.2%                     |
| `s0.input_layernorm`          | 0.002   | 0.2%                     |
| `s0.post_attention_layernorm` | 0.002   | 0.2%                     |
| `s0.main_norm`                | 0.002   | 0.2%                     |
| `s2.post_attention_layernorm` | 0.002   | 0.2%                     |
| `s1.post_attention_layernorm` | 0.002   | 0.2%                     |
| `embed_tokens`                | 0.002   | 0.2%                     |

The `draft model` row in the roll-up is the draft forward(s) of one step timed in place under their own graphs (1.071 ms), not this table: the draft is not decomposed into the roll-up (the glm52 port keeps it one row too). These per-op rows are one call each, for ranking inside the draft.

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

| layer kind | op         | its ms now sits in    | why it could not be replayed                                                                              |
|------------|------------|-----------------------|-----------------------------------------------------------------------------------------------------------|
| draft      | `s0.layer` | the `draft model` row | RuntimeError: The size of tensor a (24) must match the size of tensor b (20) at non-singleton dimension 0 |
| draft      | `s1.layer` | the `draft model` row | RuntimeError: The size of tensor a (24) must match the size of tensor b (20) at non-singleton dimension 0 |
| draft      | `s2.layer` | the `draft model` row | RuntimeError: The size of tensor a (24) must match the size of tensor b (20) at non-singleton dimension 0 |

These ops ran in the recording forward, so their cost is real and is in the parent row; what is missing is the row that would separate it out. Read the named `<rest>` row as an upper bound, not a measurement.
