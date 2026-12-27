# Calibrated-profiler per-step table (/var/tmp/historical-archive/source-path

Columns: ms/step = summed kernel time per step of that stage (overlap double-counts; not wall).

## pid 1216 tp_rank None: window 1496 ms, 30586 dispatches, unattributed 0 (0.0 ms), other 1700 (40.6 ms), causality violations 0
### DRAFT: 20 steps, bs median 27.0 (25-27), GPU span/step 2.5080615, kernel ms/step 2.51
| bucket | ms/step | torch ref (VERIFY bs 26) |
|---|---|---|
| dense_gemm | 1.35 |  |
| allreduce | 0.42 |  |
| misc | 0.41 |  |
| norm_rope_elem | 0.33 |  |
| _total | 2.51 | 2.41 |

| kernel | calls/step | ms/step | median us | bucket |
|---|---|---|---|---|
| `_ZN5aiter26cross_device_reduce_2stageIDF16bLi4ELb0EEEvPNS_8RankDataES2_NS_11RankSignalsEPN` | 10.0 | 0.419 | 40.4 | allreduce |
| `hgemm_bf16_128x128x64x4_SPK1_W2x2x2_BLDS1_TN_AS1_0` | 5.0 | 0.398 | 79.2 | dense_gemm |
| `_gemm_a16_w16_kernel_BLOCK_SIZE_M_128_BLOCK_SIZE_N_64_BLOCK_SIZE_K_128_GROUP_SIZE_M_4_NUM_` | 5.0 | 0.253 | 50.3 | dense_gemm |
| `_partials` | 5.0 | 0.183 | 36.9 | misc |
| `Cijk_Alik_Bljk_BBS_BH_Bias_HA_S_SAV_UserArgs_MT64x224x128_MI16x16x1_SN_LDSB1_AFC0_AFEM1_AF` | 10.0 | 0.183 | 18.2 | dense_gemm |
| `_ZN5aiter39bf16gemm_fp32bf16_tn_96x64_splitk_cleanE` | 5.0 | 0.152 | 30.3 | dense_gemm |
| `Cijk_Alik_Bljk_BBS_BH_Bias_HA_S_SAV_UserArgs_MT256x208x64_MI16x16x1_SN_LDSB1_AFC0_AFEM1_AF` | 0.7 | 0.142 | 202.7 | dense_gemm |
| `_gemm_a16_w16_kernel_BLOCK_SIZE_M_128_BLOCK_SIZE_N_64_BLOCK_SIZE_K_128_GROUP_SIZE_M_4_NUM_` | 5.0 | 0.096 | 19.0 | dense_gemm |
| `_conv_finish_add_rmsnorm_kernel` | 10.0 | 0.067 | 6.1 | norm_rope_elem |
| `Cijk_Alik_Bljk_BBS_BH_Bias_HA_S_SAV_UserArgs_MT320x192x64_MI16x16x1_SN_LDSB1_AFC0_AFEM1_AF` | 0.3 | 0.061 | 205.3 | dense_gemm |
| `_ZN2at6native32elementwise_kernel_manual_unrollILi128ELi8EZNS0_22gpu_kernel_impl_nocastIZZ` | 12.0 | 0.061 | 5.0 | norm_rope_elem |
| `_ZN2at6native32elementwise_kernel_manual_unrollILi128ELi8EZNS0_22gpu_kernel_impl_nocastIZN` | 10.0 | 0.058 | 5.8 | norm_rope_elem |
| `_conv_prepare_kernel` | 10.0 | 0.050 | 5.0 | misc |
| `Cijk_SB_BiasS_HAS_ScaleAlphaVec_PostGSU8_VW4` | 10.0 | 0.050 | 5.0 | dense_gemm |
| `_chunk_topk_kernel` | 1.0 | 0.032 | 31.8 | misc |
| `_reduce` | 5.0 | 0.030 | 6.0 | misc |
| `__amd_rocclr_copyBuffer` | 6.0 | 0.027 | 4.7 | norm_rope_elem |
| `_ZN7sgl_hip10activation18act_and_mul_kernelI14__hip_bfloat16TnPFT_RKS3_EXadL_Z4siluIS2_ES3` | 5.0 | 0.027 | 5.2 | misc |
| `_table_qk_norm_rope_kernel` | 5.0 | 0.024 | 4.9 | norm_rope_elem |
| `_ZN6sglang20store_kvcache_kernelILl256ELl256ELj32ELb0ElEEvNS_18StoreKVCacheParamsE` | 5.0 | 0.024 | 4.8 | misc |
| `_ZN2at6native29vectorized_elementwise_kernelILi4ENS0_11FillFunctorIlEESt5arrayIPcLm1EEEEvi` | 4.0 | 0.017 | 4.5 | norm_rope_elem |
| `_ZN7rocprim17ROCPRIM_400200_NS6detail17trampoline_kernelINS1_19wrapped_scan_configINS0_14d` | 3.0 | 0.014 | 4.5 | misc |
| `_ZN2at6native32elementwise_kernel_manual_unrollILi128ELi4EZNS0_15gpu_kernel_implIZZZNS0_23` | 3.0 | 0.013 | 4.6 | norm_rope_elem |
| `Cijk_Alik_Bljk_BBS_BH_Bias_HA_S_SAV_UserArgs_MT16x16x1024_MI16x16x1_SN_LDSB1_AFC0_AFEM1_AF` | 1.0 | 0.012 | 11.6 | dense_gemm |
| `_row_topk_pack_kernel` | 1.0 | 0.010 | 9.6 | misc |

### EXTEND: 1 steps, bs median 3 (3-3), GPU span/step 478.421065, kernel ms/step 502.50
| bucket | ms/step | torch ref (VERIFY bs 26) |
|---|---|---|
| allreduce | 145.28 |  |
| misc | 137.56 |  |
| dense_gemm | 84.13 |  |
| moe_mxfp4 | 67.65 |  |
| norm_rope_elem | 40.01 |  |
| moe_bf16 | 18.88 |  |
| moe_router | 4.63 |  |
| attn_other | 4.36 |  |

| kernel | calls/step | ms/step | median us | bucket |
|---|---|---|---|---|
| `_Z23ncclDevKernel_Generic_124ncclDevKernelArgsStorageILm4096EE` | 372.0 | 123.352 | 216.6 | allreduce |
| `muse_extend_fly` | 16.0 | 113.195 | 7040.0 | misc |
| `_ZN2ck35kernel_gemm_xdl_cshuffle_v3_multi_dINS_34GridwiseGemmMultiD_xdl_cshuffle_v3INS_13t` | 248.0 | 60.734 | 218.0 | dense_gemm |
| `mfma_moe1_silu_mul_afp4_wfp4_fp4_t64x128x256_pm1_fp4q_sort_async_v33` | 60.0 | 43.129 | 714.7 | moe_mxfp4 |
| `mfma_moe2_afp4_wfp4_bf16_cshuffle_t64x256x256_vscale_fix3_fp4opt_v1_persist_cu256_acc0` | 60.0 | 23.672 | 389.9 | moe_mxfp4 |
| `_ZN5aiter13allgather_vecIDF16bLi4EEEvPNS_8RankDataENS_11RankSignalsEPNS_6SignalEPT_ii` | 128.0 | 19.732 | 159.2 | allreduce |
| `_muse_extend_kernel` | 46.0 | 17.757 | 386.5 | misc |
| `_ZN2ck35kernel_gemm_xdl_cshuffle_v3_multi_dINS_34GridwiseGemmMultiD_xdl_cshuffle_v3INS_13t` | 124.0 | 17.746 | 142.8 | dense_gemm |
| `_fused_norm_residual_triton_kernel` | 124.0 | 11.056 | 89.2 | norm_rope_elem |
| `_ZN2at6native32elementwise_kernel_manual_unrollILi128ELi8EZNS0_22gpu_kernel_impl_nocastIZZ` | 310.0 | 7.705 | 23.7 | norm_rope_elem |
| `muse_moe_gate_up_mfma_flydsl` | 2.0 | 7.625 | 3812.5 | moe_bf16 |
| `muse_moe_finalize_vector_flydsl` | 62.0 | 6.144 | 98.5 | moe_bf16 |
| `muse_moe_down_mfma_flydsl` | 2.0 | 5.113 | 2556.4 | moe_bf16 |
| `Cijk_Ailk_Bljk_S_MX_B_Bias_HA_S_SAV_UserArgs_MT256x128x64_MI32x32x1_SN_LDSB1_AFC0_AFEM1_AF` | 62.0 | 4.854 | 78.7 | dense_gemm |
| `_rms_norm_gate_fwd_kernel` | 124.0 | 4.361 | 35.3 | attn_other |
| `_ZN2at6native29vectorized_elementwise_kernelILi4EZNS0_34bfloat16tofloat32_copy_kernel_cuda` | 187.0 | 4.260 | 29.8 | norm_rope_elem |
| `__amd_rocclr_copyBuffer` | 254.0 | 2.836 | 5.8 | norm_rope_elem |
| `_ZN2at6native32elementwise_kernel_manual_unrollILi128ELi4EZNS0_22gpu_kernel_impl_nocastINS` | 62.0 | 2.769 | 44.5 | norm_rope_elem |
| `_Z23rotary_embedding_kernelIN3c108BFloat16EfLb0EEvPKlPT_S5_PKT0_illliii` | 46.0 | 2.410 | 52.2 | norm_rope_elem |
| `_ZN5aiter22opus_moe_sorting_entryINS_30MoeSortingMultiPhaseKernel_P23INS_19MoeSortingProbl` | 60.0 | 2.309 | 38.3 | moe_router |
| `_quantize_rows_kernel` | 187.0 | 2.180 | 10.3 | misc |
| `_ZN2at6native13reduce_kernelILi512ELi1ENS0_8ReduceOpIN3c108BFloat16ENS0_14func_wrapper_tIS` | 62.0 | 2.025 | 32.6 | misc |
| `_ZN11quickreduceL27allreduce_prototype_twoshotINS_16AllReduceTwoshotI6__halfNS_7CodecQ8IS2` | 1.0 | 1.680 | 1679.7 | allreduce |
| `_qk_norm_kernel` | 62.0 | 1.639 | 26.5 | norm_rope_elem |
| `_ZN2at6native29vectorized_elementwise_kernelILi4EZNS0_23float8_copy_kernel_cudaERNS_18Tens` | 62.0 | 1.628 | 25.9 | norm_rope_elem |

### VERIFY: 20 steps, bs median 27.0 (25-27), GPU span/step 44.0283175, kernel ms/step 43.75
| bucket | ms/step | torch ref (VERIFY bs 26) |
|---|---|---|
| moe_mxfp4 | 13.36 | 12.66 |
| attn_full | 9.69 | 9.72 |
| dense_gemm | 8.57 | 8.51 |
| allreduce | 6.43 | 6.08 |
| moe_bf16 | 2.50 | 2.53 |
| norm_rope_elem | 1.79 | 1.8 |
| attn_swa | 1.37 | 1.36 |
| misc | 0.04 |  |
| _total | 43.75 | 42.62 |

| kernel | calls/step | ms/step | median us | bucket |
|---|---|---|---|---|
| `_expert_a4` | 120.0 | 13.056 | 96.4 | moe_mxfp4 |
| `muse_verify_fly` | 62.0 | 10.423 | 21.6 | attn_verify_fly |
| `_ZN5aiter26cross_device_reduce_2stageIDF16bLi4ELb0EEEvPNS_8RankDataES2_NS_11RankSignalsEPN` | 65.0 | 3.574 | 43.3 | allreduce |
| `muse_finalize_allreduce` | 60.0 | 2.852 | 41.0 | allreduce |
| `_joint_fp8_partial` | 62.0 | 2.100 | 33.9 | dense_gemm |
| `Cijk_Alik_Bljk_BBS_BH_Bias_HA_S_SAV_UserArgs_MT128x112x128_MI16x16x1_SN_LDSB0_AFC0_AFEM1_A` | 62.0 | 1.808 | 29.0 | dense_gemm |
| `Cijk_Alik_Bljk_BBS_BH_Bias_HA_S_SAV_UserArgs_MT192x224x64_MI16x16x1_SN_LDSB0_AFC0_AFEM1_AF` | 62.0 | 1.720 | 27.2 | dense_gemm |
| `muse_moe_gate_up_mfma_flydsl` | 2.0 | 1.657 | 827.0 | moe_bf16 |
| `_gemm_a16_w16_kernel_BLOCK_SIZE_M_128_BLOCK_SIZE_N_64_BLOCK_SIZE_K_128_GROUP_SIZE_M_4_NUM_` | 62.0 | 1.197 | 19.2 | dense_gemm |
| `_fused_norm_residual_triton_kernel` | 124.0 | 1.081 | 8.8 | norm_rope_elem |
| `Cijk_SB_BiasS_HAS_ScaleAlphaVec_PostGSU16_VW4` | 62.0 | 0.965 | 15.4 | dense_gemm |
| `muse_moe_down_mfma_flydsl` | 2.0 | 0.826 | 430.1 | moe_bf16 |
| `_joint_epilogue` | 62.0 | 0.571 | 9.1 | dense_gemm |
| `_reduce_norm_gate` | 46.0 | 0.377 | 8.1 | attn_swa |
| `_route_quant_a4` | 60.0 | 0.307 | 5.0 | moe_mxfp4 |
| `_muse_qk_rope_cache` | 62.0 | 0.302 | 4.8 | norm_rope_elem |
| `_ZN2at6native32elementwise_kernel_manual_unrollILi128ELi4EZNS0_15gpu_kernel_implIZZZNS0_23` | 62.0 | 0.297 | 4.8 | norm_rope_elem |
| `_seg_reduce` | 16.0 | 0.172 | 10.7 | attn_full |
| `Cijk_Alik_Bljk_BSS_BH_Bias_S_HA_S_SAV_UserArgs_MT256x224x64_MI16x16x1_SN_LDSB1_AFC0_AFEM1_` | 0.7 | 0.142 | 202.3 | dense_gemm |
| `_plan_kernel` | 16.0 | 0.085 | 5.2 | attn_full |
| `Cijk_Alik_Bljk_BSS_BH_Bias_S_HA_S_SAV_UserArgs_MT256x208x64_MI16x16x1_SN_LDSB1_AFC0_AFEM1_` | 0.3 | 0.063 | 211.1 | dense_gemm |
| `_ZN2at6native29vectorized_elementwise_kernelILi4EZNS0_25bfloat16_copy_kernel_cudaERNS_18Te` | 6.0 | 0.032 | 5.2 | norm_rope_elem |
| `muse_moe_finalize_vector_flydsl` | 2.0 | 0.021 | 10.5 | moe_bf16 |
| `_ZN2at6native12_GLOBAL__N_126CatArrayBatchedCopy_contigINS1_10OpaqueTypeILj2EEEjLi2ELi128E` | 1.0 | 0.017 | 17.2 | norm_rope_elem |
| `_ZN2at6native29vectorized_elementwise_kernelILi4ENS0_13AUnaryFunctorIfffNS0_15binary_inter` | 1.0 | 0.014 | 14.1 | norm_rope_elem |

## pid 1580 tp_rank None: window 1487 ms, 30593 dispatches, unattributed 0 (0.0 ms), other 1707 (35.1 ms), causality violations 0
### DRAFT: 20 steps, bs median 27.0 (25-27), GPU span/step 2.5079015, kernel ms/step 2.50
| bucket | ms/step | torch ref (VERIFY bs 26) |
|---|---|---|
| dense_gemm | 1.36 |  |
| allreduce | 0.42 |  |
| misc | 0.41 |  |
| norm_rope_elem | 0.32 |  |
| _total | 2.50 | 2.41 |

| kernel | calls/step | ms/step | median us | bucket |
|---|---|---|---|---|
| `hgemm_bf16_128x128x64x4_SPK1_W2x2x2_BLDS1_TN_AS1_0` | 5.0 | 0.408 | 81.5 | dense_gemm |
| `_ZN5aiter26cross_device_reduce_2stageIDF16bLi4ELb0EEEvPNS_8RankDataES2_NS_11RankSignalsEPN` | 10.0 | 0.403 | 38.7 | allreduce |
| `_gemm_a16_w16_kernel_BLOCK_SIZE_M_128_BLOCK_SIZE_N_64_BLOCK_SIZE_K_128_GROUP_SIZE_M_4_NUM_` | 5.0 | 0.255 | 51.0 | dense_gemm |
| `Cijk_Alik_Bljk_BBS_BH_Bias_HA_S_SAV_UserArgs_MT64x224x128_MI16x16x1_SN_LDSB1_AFC0_AFEM1_AF` | 10.0 | 0.185 | 18.5 | dense_gemm |
| `_partials` | 5.0 | 0.184 | 37.8 | misc |
| `_ZN5aiter39bf16gemm_fp32bf16_tn_96x64_splitk_cleanE` | 5.0 | 0.155 | 31.1 | dense_gemm |
| `Cijk_Alik_Bljk_BBS_BH_Bias_HA_S_SAV_UserArgs_MT256x208x64_MI16x16x1_SN_LDSB1_AFC0_AFEM1_AF` | 0.7 | 0.126 | 192.0 | dense_gemm |
| `_gemm_a16_w16_kernel_BLOCK_SIZE_M_128_BLOCK_SIZE_N_64_BLOCK_SIZE_K_128_GROUP_SIZE_M_4_NUM_` | 5.0 | 0.097 | 19.4 | dense_gemm |
| `_conv_finish_add_rmsnorm_kernel` | 10.0 | 0.066 | 6.1 | norm_rope_elem |
| `Cijk_Alik_Bljk_BBS_BH_Bias_HA_S_SAV_UserArgs_MT320x192x64_MI16x16x1_SN_LDSB1_AFC0_AFEM1_AF` | 0.3 | 0.065 | 185.1 | dense_gemm |
| `_ZN2at6native32elementwise_kernel_manual_unrollILi128ELi8EZNS0_22gpu_kernel_impl_nocastIZZ` | 12.0 | 0.058 | 4.8 | norm_rope_elem |
| `_ZN2at6native32elementwise_kernel_manual_unrollILi128ELi8EZNS0_22gpu_kernel_impl_nocastIZN` | 10.0 | 0.057 | 5.6 | norm_rope_elem |
| `Cijk_SB_BiasS_HAS_ScaleAlphaVec_PostGSU8_VW4` | 10.0 | 0.050 | 5.0 | dense_gemm |
| `_conv_prepare_kernel` | 10.0 | 0.049 | 4.9 | misc |
| `_chunk_topk_kernel` | 1.0 | 0.032 | 32.7 | misc |
| `_reduce` | 5.0 | 0.031 | 6.2 | misc |
| `__amd_rocclr_copyBuffer` | 6.0 | 0.026 | 4.5 | norm_rope_elem |
| `_ZN7sgl_hip10activation18act_and_mul_kernelI14__hip_bfloat16TnPFT_RKS3_EXadL_Z4siluIS2_ES3` | 5.0 | 0.025 | 5.1 | misc |
| `_table_qk_norm_rope_kernel` | 5.0 | 0.024 | 4.8 | norm_rope_elem |
| `_ZN6sglang20store_kvcache_kernelILl256ELl256ELj32ELb0ElEEvNS_18StoreKVCacheParamsE` | 5.0 | 0.023 | 4.6 | misc |
| `_ZN5aiter13allgather_vecIfLi4EEEvPNS_8RankDataENS_11RankSignalsEPNS_6SignalEPT_ii` | 1.0 | 0.018 | 15.8 | allreduce |
| `_ZN2at6native29vectorized_elementwise_kernelILi4ENS0_11FillFunctorIlEESt5arrayIPcLm1EEEEvi` | 4.0 | 0.017 | 4.4 | norm_rope_elem |
| `_ZN2at6native32elementwise_kernel_manual_unrollILi128ELi4EZNS0_15gpu_kernel_implIZZZNS0_23` | 3.0 | 0.013 | 4.5 | norm_rope_elem |
| `_ZN7rocprim17ROCPRIM_400200_NS6detail17trampoline_kernelINS1_19wrapped_scan_configINS0_14d` | 3.0 | 0.013 | 4.3 | misc |
| `Cijk_Alik_Bljk_BBS_BH_Bias_HA_S_SAV_UserArgs_MT16x16x1024_MI16x16x1_SN_LDSB1_AFC0_AFEM1_AF` | 1.0 | 0.012 | 11.6 | dense_gemm |

### EXTEND: 1 steps, bs median 3 (3-3), GPU span/step 478.436725, kernel ms/step 504.07
| bucket | ms/step | torch ref (VERIFY bs 26) |
|---|---|---|
| allreduce | 142.98 |  |
| misc | 139.41 |  |
| dense_gemm | 85.06 |  |
| moe_mxfp4 | 68.74 |  |
| norm_rope_elem | 40.11 |  |
| moe_bf16 | 18.72 |  |
| moe_router | 4.65 |  |
| attn_other | 4.40 |  |

| kernel | calls/step | ms/step | median us | bucket |
|---|---|---|---|---|
| `_Z23ncclDevKernel_Generic_124ncclDevKernelArgsStorageILm4096EE` | 372.0 | 121.117 | 218.4 | allreduce |
| `muse_extend_fly` | 16.0 | 115.108 | 7182.3 | misc |
| `_ZN2ck35kernel_gemm_xdl_cshuffle_v3_multi_dINS_34GridwiseGemmMultiD_xdl_cshuffle_v3INS_13t` | 248.0 | 61.491 | 221.7 | dense_gemm |
| `mfma_moe1_silu_mul_afp4_wfp4_fp4_t64x128x256_pm1_fp4q_sort_async_v33` | 60.0 | 43.854 | 716.7 | moe_mxfp4 |
| `mfma_moe2_afp4_wfp4_bf16_cshuffle_t64x256x256_vscale_fix3_fp4opt_v1_persist_cu256_acc0` | 60.0 | 24.042 | 391.3 | moe_mxfp4 |
| `_ZN5aiter13allgather_vecIDF16bLi4EEEvPNS_8RankDataENS_11RankSignalsEPNS_6SignalEPT_ii` | 128.0 | 19.543 | 157.6 | allreduce |
| `_ZN2ck35kernel_gemm_xdl_cshuffle_v3_multi_dINS_34GridwiseGemmMultiD_xdl_cshuffle_v3INS_13t` | 124.0 | 18.032 | 145.0 | dense_gemm |
| `_muse_extend_kernel` | 46.0 | 17.781 | 385.3 | misc |
| `_fused_norm_residual_triton_kernel` | 124.0 | 11.284 | 90.7 | norm_rope_elem |
| `_ZN2at6native32elementwise_kernel_manual_unrollILi128ELi8EZNS0_22gpu_kernel_impl_nocastIZZ` | 310.0 | 7.821 | 24.2 | norm_rope_elem |
| `muse_moe_gate_up_mfma_flydsl` | 2.0 | 7.600 | 3799.9 | moe_bf16 |
| `muse_moe_finalize_vector_flydsl` | 62.0 | 6.188 | 97.3 | moe_bf16 |
| `muse_moe_down_mfma_flydsl` | 2.0 | 4.930 | 2465.1 | moe_bf16 |
| `Cijk_Ailk_Bljk_S_MX_B_Bias_HA_S_SAV_UserArgs_MT256x128x64_MI32x32x1_SN_LDSB1_AFC0_AFEM1_AF` | 62.0 | 4.797 | 77.7 | dense_gemm |
| `_rms_norm_gate_fwd_kernel` | 124.0 | 4.399 | 35.4 | attn_other |
| `_ZN2at6native29vectorized_elementwise_kernelILi4EZNS0_34bfloat16tofloat32_copy_kernel_cuda` | 187.0 | 4.239 | 30.1 | norm_rope_elem |
| `_ZN2at6native32elementwise_kernel_manual_unrollILi128ELi4EZNS0_22gpu_kernel_impl_nocastINS` | 62.0 | 2.776 | 44.7 | norm_rope_elem |
| `__amd_rocclr_copyBuffer` | 254.0 | 2.770 | 5.6 | norm_rope_elem |
| `_Z23rotary_embedding_kernelIN3c108BFloat16EfLb0EEvPKlPT_S5_PKT0_illliii` | 46.0 | 2.442 | 53.1 | norm_rope_elem |
| `_ZN5aiter22opus_moe_sorting_entryINS_30MoeSortingMultiPhaseKernel_P23INS_19MoeSortingProbl` | 60.0 | 2.398 | 39.8 | moe_router |
| `_quantize_rows_kernel` | 187.0 | 2.140 | 9.9 | misc |
| `_ZN2at6native13reduce_kernelILi512ELi1ENS0_8ReduceOpIN3c108BFloat16ENS0_14func_wrapper_tIS` | 62.0 | 2.014 | 32.4 | misc |
| `_ZN11quickreduceL27allreduce_prototype_twoshotINS_16AllReduceTwoshotI6__halfNS_7CodecQ8IS2` | 1.0 | 1.706 | 1705.8 | allreduce |
| `_ZN2at6native29vectorized_elementwise_kernelILi4EZNS0_23float8_copy_kernel_cudaERNS_18Tens` | 62.0 | 1.620 | 26.1 | norm_rope_elem |
| `_qk_norm_kernel` | 62.0 | 1.589 | 25.7 | norm_rope_elem |

### VERIFY: 20 steps, bs median 27.0 (25-27), GPU span/step 43.9544865, kernel ms/step 43.67
| bucket | ms/step | torch ref (VERIFY bs 26) |
|---|---|---|
| moe_mxfp4 | 13.34 | 12.66 |
| attn_full | 10.04 | 9.72 |
| dense_gemm | 8.57 | 8.51 |
| allreduce | 5.96 | 6.08 |
| moe_bf16 | 2.56 | 2.53 |
| norm_rope_elem | 1.77 | 1.8 |
| attn_swa | 1.38 | 1.36 |
| misc | 0.04 |  |
| _total | 43.67 | 42.62 |

| kernel | calls/step | ms/step | median us | bucket |
|---|---|---|---|---|
| `_expert_a4` | 120.0 | 13.048 | 105.0 | moe_mxfp4 |
| `muse_verify_fly` | 62.0 | 10.781 | 22.2 | attn_verify_fly |
| `_ZN5aiter26cross_device_reduce_2stageIDF16bLi4ELb0EEEvPNS_8RankDataES2_NS_11RankSignalsEPN` | 65.0 | 3.128 | 42.0 | allreduce |
| `muse_finalize_allreduce` | 60.0 | 2.830 | 42.7 | allreduce |
| `_joint_fp8_partial` | 62.0 | 2.087 | 33.7 | dense_gemm |
| `Cijk_Alik_Bljk_BBS_BH_Bias_HA_S_SAV_UserArgs_MT128x112x128_MI16x16x1_SN_LDSB0_AFC0_AFEM1_A` | 62.0 | 1.825 | 29.4 | dense_gemm |
| `Cijk_Alik_Bljk_BBS_BH_Bias_HA_S_SAV_UserArgs_MT192x224x64_MI16x16x1_SN_LDSB0_AFC0_AFEM1_AF` | 62.0 | 1.732 | 27.4 | dense_gemm |
| `muse_moe_gate_up_mfma_flydsl` | 2.0 | 1.677 | 837.4 | moe_bf16 |
| `_gemm_a16_w16_kernel_BLOCK_SIZE_M_128_BLOCK_SIZE_N_64_BLOCK_SIZE_K_128_GROUP_SIZE_M_4_NUM_` | 62.0 | 1.203 | 19.4 | dense_gemm |
| `_fused_norm_residual_triton_kernel` | 124.0 | 1.086 | 8.7 | norm_rope_elem |
| `Cijk_SB_BiasS_HAS_ScaleAlphaVec_PostGSU16_VW4` | 62.0 | 0.973 | 15.4 | dense_gemm |
| `muse_moe_down_mfma_flydsl` | 2.0 | 0.864 | 431.6 | moe_bf16 |
| `_joint_epilogue` | 62.0 | 0.567 | 9.1 | dense_gemm |
| `_reduce_norm_gate` | 46.0 | 0.382 | 8.3 | attn_swa |
| `_muse_qk_rope_cache` | 62.0 | 0.290 | 4.6 | norm_rope_elem |
| `_route_quant_a4` | 60.0 | 0.289 | 4.8 | moe_mxfp4 |
| `_ZN2at6native32elementwise_kernel_manual_unrollILi128ELi4EZNS0_15gpu_kernel_implIZZZNS0_23` | 62.0 | 0.286 | 4.6 | norm_rope_elem |
| `_seg_reduce` | 16.0 | 0.173 | 10.9 | attn_full |
| `Cijk_Alik_Bljk_BSS_BH_Bias_S_HA_S_SAV_UserArgs_MT256x224x64_MI16x16x1_SN_LDSB1_AFC0_AFEM1_` | 0.7 | 0.118 | 181.4 | dense_gemm |
| `_plan_kernel` | 16.0 | 0.084 | 5.2 | attn_full |
| `Cijk_Alik_Bljk_BSS_BH_Bias_S_HA_S_SAV_UserArgs_MT256x208x64_MI16x16x1_SN_LDSB1_AFC0_AFEM1_` | 0.3 | 0.067 | 191.1 | dense_gemm |
| `_ZN2at6native29vectorized_elementwise_kernelILi4EZNS0_25bfloat16_copy_kernel_cudaERNS_18Te` | 6.0 | 0.031 | 5.1 | norm_rope_elem |
| `muse_moe_finalize_vector_flydsl` | 2.0 | 0.022 | 10.8 | moe_bf16 |
| `_ZN2at6native12_GLOBAL__N_126CatArrayBatchedCopy_contigINS1_10OpaqueTypeILj2EEEjLi2ELi128E` | 1.0 | 0.018 | 18.2 | norm_rope_elem |
| `_ZN2at6native29vectorized_elementwise_kernelILi4ENS0_13AUnaryFunctorIfffNS0_15binary_inter` | 1.0 | 0.014 | 14.1 | norm_rope_elem |

## pid 404 tp_rank None: window 1496 ms, 30586 dispatches, unattributed 0 (0.0 ms), other 1700 (40.1 ms), causality violations 0
### DRAFT: 20 steps, bs median 27.0 (25-27), GPU span/step 2.510253, kernel ms/step 2.50
| bucket | ms/step | torch ref (VERIFY bs 26) |
|---|---|---|
| dense_gemm | 1.36 |  |
| allreduce | 0.42 |  |
| misc | 0.41 |  |
| norm_rope_elem | 0.32 |  |
| _total | 2.50 | 2.41 |

| kernel | calls/step | ms/step | median us | bucket |
|---|---|---|---|---|
| `hgemm_bf16_128x128x64x4_SPK1_W2x2x2_BLDS1_TN_AS1_0` | 5.0 | 0.409 | 81.7 | dense_gemm |
| `_ZN5aiter26cross_device_reduce_2stageIDF16bLi4ELb0EEEvPNS_8RankDataES2_NS_11RankSignalsEPN` | 10.0 | 0.396 | 38.9 | allreduce |
| `_gemm_a16_w16_kernel_BLOCK_SIZE_M_128_BLOCK_SIZE_N_64_BLOCK_SIZE_K_128_GROUP_SIZE_M_4_NUM_` | 5.0 | 0.256 | 51.2 | dense_gemm |
| `Cijk_Alik_Bljk_BBS_BH_Bias_HA_S_SAV_UserArgs_MT64x224x128_MI16x16x1_SN_LDSB1_AFC0_AFEM1_AF` | 10.0 | 0.186 | 18.6 | dense_gemm |
| `_partials` | 5.0 | 0.186 | 37.8 | misc |
| `_ZN5aiter39bf16gemm_fp32bf16_tn_96x64_splitk_cleanE` | 5.0 | 0.154 | 30.8 | dense_gemm |
| `Cijk_Alik_Bljk_BBS_BH_Bias_HA_S_SAV_UserArgs_MT256x208x64_MI16x16x1_SN_LDSB1_AFC0_AFEM1_AF` | 0.7 | 0.135 | 192.5 | dense_gemm |
| `_gemm_a16_w16_kernel_BLOCK_SIZE_M_128_BLOCK_SIZE_N_64_BLOCK_SIZE_K_128_GROUP_SIZE_M_4_NUM_` | 5.0 | 0.097 | 19.4 | dense_gemm |
| `_conv_finish_add_rmsnorm_kernel` | 10.0 | 0.068 | 6.4 | norm_rope_elem |
| `_ZN2at6native32elementwise_kernel_manual_unrollILi128ELi8EZNS0_22gpu_kernel_impl_nocastIZZ` | 12.0 | 0.058 | 4.7 | norm_rope_elem |
| `_ZN2at6native32elementwise_kernel_manual_unrollILi128ELi8EZNS0_22gpu_kernel_impl_nocastIZN` | 10.0 | 0.057 | 5.6 | norm_rope_elem |
| `Cijk_Alik_Bljk_BBS_BH_Bias_HA_S_SAV_UserArgs_MT320x192x64_MI16x16x1_SN_LDSB1_AFC0_AFEM1_AF` | 0.3 | 0.055 | 183.7 | dense_gemm |
| `_conv_prepare_kernel` | 10.0 | 0.049 | 4.9 | misc |
| `Cijk_SB_BiasS_HAS_ScaleAlphaVec_PostGSU8_VW4` | 10.0 | 0.049 | 4.9 | dense_gemm |
| `_chunk_topk_kernel` | 1.0 | 0.033 | 33.1 | misc |
| `_reduce` | 5.0 | 0.031 | 6.2 | misc |
| `__amd_rocclr_copyBuffer` | 6.0 | 0.026 | 4.6 | norm_rope_elem |
| `_ZN7sgl_hip10activation18act_and_mul_kernelI14__hip_bfloat16TnPFT_RKS3_EXadL_Z4siluIS2_ES3` | 5.0 | 0.026 | 5.2 | misc |
| `_table_qk_norm_rope_kernel` | 5.0 | 0.024 | 4.7 | norm_rope_elem |
| `_ZN6sglang20store_kvcache_kernelILl256ELl256ELj32ELb0ElEEvNS_18StoreKVCacheParamsE` | 5.0 | 0.023 | 4.6 | misc |
| `_ZN5aiter13allgather_vecIfLi4EEEvPNS_8RankDataENS_11RankSignalsEPNS_6SignalEPT_ii` | 1.0 | 0.019 | 17.9 | allreduce |
| `_ZN2at6native29vectorized_elementwise_kernelILi4ENS0_11FillFunctorIlEESt5arrayIPcLm1EEEEvi` | 4.0 | 0.017 | 4.4 | norm_rope_elem |
| `_ZN2at6native32elementwise_kernel_manual_unrollILi128ELi4EZNS0_15gpu_kernel_implIZZZNS0_23` | 3.0 | 0.013 | 4.4 | norm_rope_elem |
| `_ZN7rocprim17ROCPRIM_400200_NS6detail17trampoline_kernelINS1_19wrapped_scan_configINS0_14d` | 3.0 | 0.013 | 4.3 | misc |
| `Cijk_Alik_Bljk_BBS_BH_Bias_HA_S_SAV_UserArgs_MT16x16x1024_MI16x16x1_SN_LDSB1_AFC0_AFEM1_AF` | 1.0 | 0.012 | 11.6 | dense_gemm |

### EXTEND: 1 steps, bs median 3 (3-3), GPU span/step 478.428463, kernel ms/step 504.08
| bucket | ms/step | torch ref (VERIFY bs 26) |
|---|---|---|
| allreduce | 145.72 |  |
| misc | 138.00 |  |
| dense_gemm | 84.82 |  |
| moe_mxfp4 | 67.18 |  |
| norm_rope_elem | 40.20 |  |
| moe_bf16 | 18.88 |  |
| attn_other | 4.70 |  |
| moe_router | 4.60 |  |

| kernel | calls/step | ms/step | median us | bucket |
|---|---|---|---|---|
| `_Z23ncclDevKernel_Generic_124ncclDevKernelArgsStorageILm4096EE` | 372.0 | 123.656 | 202.1 | allreduce |
| `muse_extend_fly` | 16.0 | 113.805 | 7087.8 | misc |
| `_ZN2ck35kernel_gemm_xdl_cshuffle_v3_multi_dINS_34GridwiseGemmMultiD_xdl_cshuffle_v3INS_13t` | 248.0 | 61.568 | 223.8 | dense_gemm |
| `mfma_moe1_silu_mul_afp4_wfp4_fp4_t64x128x256_pm1_fp4q_sort_async_v33` | 60.0 | 42.825 | 697.6 | moe_mxfp4 |
| `mfma_moe2_afp4_wfp4_bf16_cshuffle_t64x256x256_vscale_fix3_fp4opt_v1_persist_cu256_acc0` | 60.0 | 23.526 | 386.1 | moe_mxfp4 |
| `_ZN5aiter13allgather_vecIDF16bLi4EEEvPNS_8RankDataENS_11RankSignalsEPNS_6SignalEPT_ii` | 128.0 | 19.792 | 162.9 | allreduce |
| `_ZN2ck35kernel_gemm_xdl_cshuffle_v3_multi_dINS_34GridwiseGemmMultiD_xdl_cshuffle_v3INS_13t` | 124.0 | 17.806 | 142.7 | dense_gemm |
| `_muse_extend_kernel` | 46.0 | 17.489 | 376.3 | misc |
| `_fused_norm_residual_triton_kernel` | 124.0 | 11.189 | 89.9 | norm_rope_elem |
| `_ZN2at6native32elementwise_kernel_manual_unrollILi128ELi8EZNS0_22gpu_kernel_impl_nocastIZZ` | 310.0 | 8.158 | 24.5 | norm_rope_elem |
| `muse_moe_gate_up_mfma_flydsl` | 2.0 | 7.749 | 3874.6 | moe_bf16 |
| `muse_moe_finalize_vector_flydsl` | 62.0 | 6.109 | 96.6 | moe_bf16 |
| `muse_moe_down_mfma_flydsl` | 2.0 | 5.017 | 2508.7 | moe_bf16 |
| `Cijk_Ailk_Bljk_S_MX_B_Bias_HA_S_SAV_UserArgs_MT256x128x64_MI32x32x1_SN_LDSB1_AFC0_AFEM1_AF` | 62.0 | 4.701 | 75.9 | dense_gemm |
| `_rms_norm_gate_fwd_kernel` | 124.0 | 4.696 | 36.0 | attn_other |
| `_ZN2at6native29vectorized_elementwise_kernelILi4EZNS0_34bfloat16tofloat32_copy_kernel_cuda` | 187.0 | 4.239 | 30.0 | norm_rope_elem |
| `_ZN2at6native32elementwise_kernel_manual_unrollILi128ELi4EZNS0_22gpu_kernel_impl_nocastINS` | 62.0 | 2.772 | 44.7 | norm_rope_elem |
| `__amd_rocclr_copyBuffer` | 254.0 | 2.738 | 5.6 | norm_rope_elem |
| `_Z23rotary_embedding_kernelIN3c108BFloat16EfLb0EEvPKlPT_S5_PKT0_illliii` | 46.0 | 2.367 | 51.3 | norm_rope_elem |
| `_ZN5aiter22opus_moe_sorting_entryINS_30MoeSortingMultiPhaseKernel_P23INS_19MoeSortingProbl` | 60.0 | 2.357 | 39.0 | moe_router |
| `_quantize_rows_kernel` | 187.0 | 2.294 | 9.9 | misc |
| `_ZN2at6native13reduce_kernelILi512ELi1ENS0_8ReduceOpIN3c108BFloat16ENS0_14func_wrapper_tIS` | 62.0 | 2.021 | 32.6 | misc |
| `_ZN11quickreduceL27allreduce_prototype_twoshotINS_16AllReduceTwoshotI6__halfNS_7CodecQ8IS2` | 1.0 | 1.652 | 1652.2 | allreduce |
| `_ZN2at6native29vectorized_elementwise_kernelILi4EZNS0_23float8_copy_kernel_cudaERNS_18Tens` | 62.0 | 1.634 | 26.3 | norm_rope_elem |
| `_qk_norm_kernel` | 62.0 | 1.622 | 26.4 | norm_rope_elem |

### VERIFY: 20 steps, bs median 27.0 (25-27), GPU span/step 44.012941999999995, kernel ms/step 43.74
| bucket | ms/step | torch ref (VERIFY bs 26) |
|---|---|---|
| moe_mxfp4 | 13.30 | 12.66 |
| attn_full | 10.43 | 9.72 |
| dense_gemm | 8.70 | 8.51 |
| allreduce | 5.51 | 6.08 |
| moe_bf16 | 2.56 | 2.53 |
| norm_rope_elem | 1.79 | 1.8 |
| attn_swa | 1.42 | 1.36 |
| misc | 0.04 |  |
| _total | 43.74 | 42.62 |

| kernel | calls/step | ms/step | median us | bucket |
|---|---|---|---|---|
| `_expert_a4` | 120.0 | 12.998 | 97.7 | moe_mxfp4 |
| `muse_verify_fly` | 62.0 | 11.197 | 22.5 | attn_verify_fly |
| `muse_finalize_allreduce` | 60.0 | 2.931 | 44.0 | allreduce |
| `_ZN5aiter26cross_device_reduce_2stageIDF16bLi4ELb0EEEvPNS_8RankDataES2_NS_11RankSignalsEPN` | 65.0 | 2.575 | 37.8 | allreduce |
| `_joint_fp8_partial` | 62.0 | 2.075 | 33.5 | dense_gemm |
| `Cijk_Alik_Bljk_BBS_BH_Bias_HA_S_SAV_UserArgs_MT128x112x128_MI16x16x1_SN_LDSB0_AFC0_AFEM1_A` | 62.0 | 1.824 | 29.4 | dense_gemm |
| `Cijk_Alik_Bljk_BBS_BH_Bias_HA_S_SAV_UserArgs_MT192x224x64_MI16x16x1_SN_LDSB0_AFC0_AFEM1_AF` | 62.0 | 1.821 | 28.5 | dense_gemm |
| `muse_moe_gate_up_mfma_flydsl` | 2.0 | 1.666 | 836.3 | moe_bf16 |
| `_gemm_a16_w16_kernel_BLOCK_SIZE_M_128_BLOCK_SIZE_N_64_BLOCK_SIZE_K_128_GROUP_SIZE_M_4_NUM_` | 62.0 | 1.215 | 19.5 | dense_gemm |
| `_fused_norm_residual_triton_kernel` | 124.0 | 1.102 | 8.9 | norm_rope_elem |
| `Cijk_SB_BiasS_HAS_ScaleAlphaVec_PostGSU16_VW4` | 62.0 | 1.003 | 15.5 | dense_gemm |
| `muse_moe_down_mfma_flydsl` | 2.0 | 0.867 | 436.9 | moe_bf16 |
| `_joint_epilogue` | 62.0 | 0.573 | 9.2 | dense_gemm |
| `_reduce_norm_gate` | 46.0 | 0.395 | 8.6 | attn_swa |
| `_route_quant_a4` | 60.0 | 0.297 | 4.9 | moe_mxfp4 |
| `_muse_qk_rope_cache` | 62.0 | 0.294 | 4.7 | norm_rope_elem |
| `_ZN2at6native32elementwise_kernel_manual_unrollILi128ELi4EZNS0_15gpu_kernel_implIZZZNS0_23` | 62.0 | 0.282 | 4.5 | norm_rope_elem |
| `_seg_reduce` | 16.0 | 0.174 | 10.9 | attn_full |
| `Cijk_Alik_Bljk_BSS_BH_Bias_S_HA_S_SAV_UserArgs_MT256x224x64_MI16x16x1_SN_LDSB1_AFC0_AFEM1_` | 0.7 | 0.126 | 179.8 | dense_gemm |
| `_plan_kernel` | 16.0 | 0.085 | 5.2 | attn_full |
| `Cijk_Alik_Bljk_BSS_BH_Bias_S_HA_S_SAV_UserArgs_MT256x208x64_MI16x16x1_SN_LDSB1_AFC0_AFEM1_` | 0.3 | 0.058 | 195.4 | dense_gemm |
| `_ZN2at6native29vectorized_elementwise_kernelILi4EZNS0_25bfloat16_copy_kernel_cudaERNS_18Te` | 6.0 | 0.031 | 5.2 | norm_rope_elem |
| `muse_moe_finalize_vector_flydsl` | 2.0 | 0.022 | 10.9 | moe_bf16 |
| `_ZN2at6native12_GLOBAL__N_126CatArrayBatchedCopy_contigINS1_10OpaqueTypeILj2EEEjLi2ELi128E` | 1.0 | 0.017 | 17.3 | norm_rope_elem |
| `_ZN2at6native29vectorized_elementwise_kernelILi4ENS0_13AUnaryFunctorIfffNS0_15binary_inter` | 1.0 | 0.014 | 14.0 | norm_rope_elem |

## pid 856 tp_rank None: window 1475 ms, 30600 dispatches, unattributed 0 (0.0 ms), other 1714 (29.1 ms), causality violations 0
### DRAFT: 20 steps, bs median 27.0 (25-27), GPU span/step 2.504227, kernel ms/step 2.49
| bucket | ms/step | torch ref (VERIFY bs 26) |
|---|---|---|
| dense_gemm | 1.35 |  |
| misc | 0.41 |  |
| allreduce | 0.40 |  |
| norm_rope_elem | 0.33 |  |
| _total | 2.49 | 2.41 |

| kernel | calls/step | ms/step | median us | bucket |
|---|---|---|---|---|
| `hgemm_bf16_128x128x64x4_SPK1_W2x2x2_BLDS1_TN_AS1_0` | 5.0 | 0.415 | 83.1 | dense_gemm |
| `_ZN5aiter26cross_device_reduce_2stageIDF16bLi4ELb0EEEvPNS_8RankDataES2_NS_11RankSignalsEPN` | 10.0 | 0.377 | 37.7 | allreduce |
| `_gemm_a16_w16_kernel_BLOCK_SIZE_M_128_BLOCK_SIZE_N_64_BLOCK_SIZE_K_128_GROUP_SIZE_M_4_NUM_` | 5.0 | 0.253 | 50.5 | dense_gemm |
| `Cijk_Alik_Bljk_BBS_BH_Bias_HA_S_SAV_UserArgs_MT64x224x128_MI16x16x1_SN_LDSB1_AFC0_AFEM1_AF` | 10.0 | 0.185 | 18.5 | dense_gemm |
| `_partials` | 5.0 | 0.181 | 36.7 | misc |
| `_ZN5aiter39bf16gemm_fp32bf16_tn_96x64_splitk_cleanE` | 5.0 | 0.153 | 30.6 | dense_gemm |
| `Cijk_Alik_Bljk_BBS_BH_Bias_HA_S_SAV_UserArgs_MT256x208x64_MI16x16x1_SN_LDSB1_AFC0_AFEM1_AF` | 0.6 | 0.103 | 185.8 | dense_gemm |
| `_gemm_a16_w16_kernel_BLOCK_SIZE_M_128_BLOCK_SIZE_N_64_BLOCK_SIZE_K_128_GROUP_SIZE_M_4_NUM_` | 5.0 | 0.096 | 19.0 | dense_gemm |
| `Cijk_Alik_Bljk_BBS_BH_Bias_HA_S_SAV_UserArgs_MT320x192x64_MI16x16x1_SN_LDSB1_AFC0_AFEM1_AF` | 0.5 | 0.081 | 180.5 | dense_gemm |
| `_conv_finish_add_rmsnorm_kernel` | 10.0 | 0.066 | 6.2 | norm_rope_elem |
| `_ZN2at6native32elementwise_kernel_manual_unrollILi128ELi8EZNS0_22gpu_kernel_impl_nocastIZZ` | 12.0 | 0.061 | 4.8 | norm_rope_elem |
| `_ZN2at6native32elementwise_kernel_manual_unrollILi128ELi8EZNS0_22gpu_kernel_impl_nocastIZN` | 10.0 | 0.058 | 5.7 | norm_rope_elem |
| `_conv_prepare_kernel` | 10.0 | 0.051 | 5.1 | misc |
| `Cijk_SB_BiasS_HAS_ScaleAlphaVec_PostGSU8_VW4` | 10.0 | 0.050 | 5.0 | dense_gemm |
| `_chunk_topk_kernel` | 1.0 | 0.031 | 31.7 | misc |
| `_reduce` | 5.0 | 0.030 | 6.1 | misc |
| `__amd_rocclr_copyBuffer` | 6.0 | 0.028 | 4.7 | norm_rope_elem |
| `_ZN7sgl_hip10activation18act_and_mul_kernelI14__hip_bfloat16TnPFT_RKS3_EXadL_Z4siluIS2_ES3` | 5.0 | 0.027 | 5.3 | misc |
| `_table_qk_norm_rope_kernel` | 5.0 | 0.025 | 4.9 | norm_rope_elem |
| `_ZN6sglang20store_kvcache_kernelILl256ELl256ELj32ELb0ElEEvNS_18StoreKVCacheParamsE` | 5.0 | 0.024 | 4.8 | misc |
| `_ZN5aiter13allgather_vecIfLi4EEEvPNS_8RankDataENS_11RankSignalsEPNS_6SignalEPT_ii` | 1.0 | 0.023 | 23.1 | allreduce |
| `_ZN2at6native29vectorized_elementwise_kernelILi4ENS0_11FillFunctorIlEESt5arrayIPcLm1EEEEvi` | 4.0 | 0.019 | 4.6 | norm_rope_elem |
| `_ZN2at6native32elementwise_kernel_manual_unrollILi128ELi4EZNS0_15gpu_kernel_implIZZZNS0_23` | 3.0 | 0.014 | 4.6 | norm_rope_elem |
| `_ZN7rocprim17ROCPRIM_400200_NS6detail17trampoline_kernelINS1_19wrapped_scan_configINS0_14d` | 3.0 | 0.014 | 4.6 | misc |
| `Cijk_Alik_Bljk_BBS_BH_Bias_HA_S_SAV_UserArgs_MT16x16x1024_MI16x16x1_SN_LDSB1_AFC0_AFEM1_AF` | 1.0 | 0.012 | 11.5 | dense_gemm |

### EXTEND: 1 steps, bs median 3 (3-3), GPU span/step 478.427268, kernel ms/step 503.03
| bucket | ms/step | torch ref (VERIFY bs 26) |
|---|---|---|
| allreduce | 146.72 |  |
| misc | 139.53 |  |
| dense_gemm | 84.76 |  |
| moe_mxfp4 | 65.96 |  |
| norm_rope_elem | 40.09 |  |
| moe_bf16 | 16.97 |  |
| moe_router | 4.65 |  |
| attn_other | 4.35 |  |

| kernel | calls/step | ms/step | median us | bucket |
|---|---|---|---|---|
| `_Z23ncclDevKernel_Generic_124ncclDevKernelArgsStorageILm4096EE` | 372.0 | 124.840 | 208.6 | allreduce |
| `muse_extend_fly` | 16.0 | 115.038 | 7186.4 | misc |
| `_ZN2ck35kernel_gemm_xdl_cshuffle_v3_multi_dINS_34GridwiseGemmMultiD_xdl_cshuffle_v3INS_13t` | 248.0 | 61.232 | 221.1 | dense_gemm |
| `mfma_moe1_silu_mul_afp4_wfp4_fp4_t64x128x256_pm1_fp4q_sort_async_v33` | 60.0 | 42.136 | 706.7 | moe_mxfp4 |
| `mfma_moe2_afp4_wfp4_bf16_cshuffle_t64x256x256_vscale_fix3_fp4opt_v1_persist_cu256_acc0` | 60.0 | 22.978 | 385.1 | moe_mxfp4 |
| `_ZN5aiter13allgather_vecIDF16bLi4EEEvPNS_8RankDataENS_11RankSignalsEPNS_6SignalEPT_ii` | 128.0 | 19.623 | 159.4 | allreduce |
| `_ZN2ck35kernel_gemm_xdl_cshuffle_v3_multi_dINS_34GridwiseGemmMultiD_xdl_cshuffle_v3INS_13t` | 124.0 | 17.925 | 144.1 | dense_gemm |
| `_muse_extend_kernel` | 46.0 | 17.912 | 387.1 | misc |
| `_fused_norm_residual_triton_kernel` | 124.0 | 11.115 | 89.5 | norm_rope_elem |
| `_ZN2at6native32elementwise_kernel_manual_unrollILi128ELi8EZNS0_22gpu_kernel_impl_nocastIZZ` | 310.0 | 7.782 | 23.8 | norm_rope_elem |
| `muse_moe_gate_up_mfma_flydsl` | 2.0 | 6.600 | 3300.1 | moe_bf16 |
| `muse_moe_finalize_vector_flydsl` | 62.0 | 6.055 | 96.0 | moe_bf16 |
| `Cijk_Ailk_Bljk_S_MX_B_Bias_HA_S_SAV_UserArgs_MT256x128x64_MI32x32x1_SN_LDSB1_AFC0_AFEM1_AF` | 62.0 | 4.827 | 78.0 | dense_gemm |
| `_rms_norm_gate_fwd_kernel` | 124.0 | 4.352 | 35.3 | attn_other |
| `muse_moe_down_mfma_flydsl` | 2.0 | 4.310 | 2155.2 | moe_bf16 |
| `_ZN2at6native29vectorized_elementwise_kernelILi4EZNS0_34bfloat16tofloat32_copy_kernel_cuda` | 187.0 | 4.243 | 29.8 | norm_rope_elem |
| `__amd_rocclr_copyBuffer` | 254.0 | 2.814 | 5.8 | norm_rope_elem |
| `_ZN2at6native32elementwise_kernel_manual_unrollILi128ELi4EZNS0_22gpu_kernel_impl_nocastINS` | 62.0 | 2.762 | 44.5 | norm_rope_elem |
| `_Z23rotary_embedding_kernelIN3c108BFloat16EfLb0EEvPKlPT_S5_PKT0_illliii` | 46.0 | 2.417 | 52.3 | norm_rope_elem |
| `_ZN5aiter22opus_moe_sorting_entryINS_30MoeSortingMultiPhaseKernel_P23INS_19MoeSortingProbl` | 60.0 | 2.308 | 38.4 | moe_router |
| `_quantize_rows_kernel` | 187.0 | 2.157 | 10.2 | misc |
| `_ZN2at6native13reduce_kernelILi512ELi1ENS0_8ReduceOpIN3c108BFloat16ENS0_14func_wrapper_tIS` | 62.0 | 2.027 | 32.6 | misc |
| `_ZN11quickreduceL27allreduce_prototype_twoshotINS_16AllReduceTwoshotI6__halfNS_7CodecQ8IS2` | 1.0 | 1.678 | 1677.7 | allreduce |
| `_ZN2at6native29vectorized_elementwise_kernelILi4EZNS0_23float8_copy_kernel_cudaERNS_18Tens` | 62.0 | 1.647 | 26.4 | norm_rope_elem |
| `_qk_norm_kernel` | 62.0 | 1.635 | 26.5 | norm_rope_elem |

### VERIFY: 20 steps, bs median 27.0 (25-27), GPU span/step 43.8494665, kernel ms/step 43.53
| bucket | ms/step | torch ref (VERIFY bs 26) |
|---|---|---|
| moe_mxfp4 | 13.06 | 12.66 |
| attn_full | 9.61 | 9.72 |
| dense_gemm | 8.54 | 8.51 |
| allreduce | 6.60 | 6.08 |
| moe_bf16 | 2.52 | 2.53 |
| norm_rope_elem | 1.79 | 1.8 |
| attn_swa | 1.37 | 1.36 |
| misc | 0.04 |  |
| _total | 43.53 | 42.62 |

| kernel | calls/step | ms/step | median us | bucket |
|---|---|---|---|---|
| `_expert_a4` | 120.0 | 12.759 | 96.0 | moe_mxfp4 |
| `muse_verify_fly` | 62.0 | 10.340 | 21.7 | attn_verify_fly |
| `_ZN5aiter26cross_device_reduce_2stageIDF16bLi4ELb0EEEvPNS_8RankDataES2_NS_11RankSignalsEPN` | 65.0 | 3.567 | 43.3 | allreduce |
| `muse_finalize_allreduce` | 60.0 | 3.029 | 45.9 | allreduce |
| `_joint_fp8_partial` | 62.0 | 2.096 | 33.9 | dense_gemm |
| `Cijk_Alik_Bljk_BBS_BH_Bias_HA_S_SAV_UserArgs_MT128x112x128_MI16x16x1_SN_LDSB0_AFC0_AFEM1_A` | 62.0 | 1.808 | 29.0 | dense_gemm |
| `Cijk_Alik_Bljk_BBS_BH_Bias_HA_S_SAV_UserArgs_MT192x224x64_MI16x16x1_SN_LDSB0_AFC0_AFEM1_AF` | 62.0 | 1.746 | 27.7 | dense_gemm |
| `muse_moe_gate_up_mfma_flydsl` | 2.0 | 1.671 | 835.7 | moe_bf16 |
| `_gemm_a16_w16_kernel_BLOCK_SIZE_M_128_BLOCK_SIZE_N_64_BLOCK_SIZE_K_128_GROUP_SIZE_M_4_NUM_` | 62.0 | 1.197 | 19.2 | dense_gemm |
| `_fused_norm_residual_triton_kernel` | 124.0 | 1.081 | 8.8 | norm_rope_elem |
| `Cijk_SB_BiasS_HAS_ScaleAlphaVec_PostGSU16_VW4` | 62.0 | 0.954 | 15.2 | dense_gemm |
| `muse_moe_down_mfma_flydsl` | 2.0 | 0.832 | 429.7 | moe_bf16 |
| `_joint_epilogue` | 62.0 | 0.562 | 9.0 | dense_gemm |
| `_reduce_norm_gate` | 46.0 | 0.386 | 8.3 | attn_swa |
| `_route_quant_a4` | 60.0 | 0.303 | 5.0 | moe_mxfp4 |
| `_muse_qk_rope_cache` | 62.0 | 0.300 | 4.8 | norm_rope_elem |
| `_ZN2at6native32elementwise_kernel_manual_unrollILi128ELi4EZNS0_15gpu_kernel_implIZZZNS0_23` | 62.0 | 0.293 | 4.6 | norm_rope_elem |
| `_seg_reduce` | 16.0 | 0.170 | 10.6 | attn_full |
| `Cijk_Alik_Bljk_BSS_BH_Bias_S_HA_S_SAV_UserArgs_MT256x224x64_MI16x16x1_SN_LDSB1_AFC0_AFEM1_` | 0.6 | 0.095 | 173.0 | dense_gemm |
| `Cijk_Alik_Bljk_BSS_BH_Bias_S_HA_S_SAV_UserArgs_MT256x208x64_MI16x16x1_SN_LDSB1_AFC0_AFEM1_` | 0.5 | 0.085 | 188.8 | dense_gemm |
| `_plan_kernel` | 16.0 | 0.084 | 5.2 | attn_full |
| `_ZN2at6native29vectorized_elementwise_kernelILi4EZNS0_25bfloat16_copy_kernel_cudaERNS_18Te` | 6.0 | 0.031 | 5.2 | norm_rope_elem |
| `muse_moe_finalize_vector_flydsl` | 2.0 | 0.020 | 10.5 | moe_bf16 |
| `_ZN2at6native12_GLOBAL__N_126CatArrayBatchedCopy_contigINS1_10OpaqueTypeILj2EEEjLi2ELi128E` | 1.0 | 0.017 | 16.9 | norm_rope_elem |
| `_ZN2at6native29vectorized_elementwise_kernelILi4ENS0_13AUnaryFunctorIfffNS0_15binary_inter` | 1.0 | 0.014 | 14.1 | norm_rope_elem |
