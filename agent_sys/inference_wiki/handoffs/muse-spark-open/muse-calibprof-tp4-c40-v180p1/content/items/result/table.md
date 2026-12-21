# Calibrated-profiler per-step table (/var/tmp/historical-archive/source-path

Columns: ms/step = summed kernel time per step of that stage (overlap double-counts; not wall).

## pid 1227 tp_rank None: window 797 ms, 26672 dispatches, unattributed 0 (0.0 ms), other 1602 (12.2 ms), causality violations 0
### DRAFT: 20 steps, bs median 20.0 (19-21), GPU span/step 2.233048, kernel ms/step 2.25
| bucket | ms/step | torch ref (VERIFY bs 26) |
|---|---|---|
| dense_gemm | 1.24 |  |
| misc | 0.36 |  |
| allreduce | 0.34 |  |
| norm_rope_elem | 0.31 |  |
| _total | 2.25 | 2.41 |

| kernel | calls/step | ms/step | median us | bucket |
|---|---|---|---|---|
| `hgemm_bf16_128x128x64x4_SPK1_W2x2x2_BLDS1_TN_AS1_0` | 5.0 | 0.357 | 70.2 | dense_gemm |
| `_ZN5aiter26cross_device_reduce_2stageIDF16bLi4ELb0EEEvPNS_8RankDataES2_NS_11RankSignalsEPN` | 10.0 | 0.319 | 31.5 | allreduce |
| `_gemm_a16_w16_kernel_BLOCK_SIZE_M_128_BLOCK_SIZE_N_64_BLOCK_SIZE_K_128_GROUP_SIZE_M_4_NUM_` | 5.0 | 0.253 | 50.4 | dense_gemm |
| `_ZN5aiter39bf16gemm_fp32bf16_tn_96x64_splitk_cleanE` | 5.0 | 0.154 | 30.7 | dense_gemm |
| `_partials` | 5.0 | 0.145 | 28.8 | misc |
| `Cijk_Alik_Bljk_BBS_BH_Bias_HA_S_SAV_UserArgs_MT256x144x64_MI16x16x1_SN_LDSB0_AFC0_AFEM1_AF` | 0.8 | 0.131 | 163.2 | dense_gemm |
| `Cijk_Alik_Bljk_BBS_BH_Bias_HA_S_SAV_UserArgs_MT64x160x128_MI16x16x1_SN_LDSB1_AFC0_AFEM1_AF` | 8.0 | 0.120 | 15.0 | dense_gemm |
| `_gemm_a16_w16_kernel_BLOCK_SIZE_M_128_BLOCK_SIZE_N_64_BLOCK_SIZE_K_128_GROUP_SIZE_M_4_NUM_` | 5.0 | 0.096 | 19.2 | dense_gemm |
| `_ZN2at6native32elementwise_kernel_manual_unrollILi128ELi8EZNS0_22gpu_kernel_impl_nocastIZZ` | 12.0 | 0.061 | 4.9 | norm_rope_elem |
| `_conv_finish_add_rmsnorm_kernel` | 10.0 | 0.059 | 5.8 | norm_rope_elem |
| `_ZN2at6native32elementwise_kernel_manual_unrollILi128ELi8EZNS0_22gpu_kernel_impl_nocastIZN` | 10.0 | 0.055 | 5.4 | norm_rope_elem |
| `Cijk_SB_BiasS_HAS_ScaleAlphaVec_PostGSU8_VW4` | 10.0 | 0.050 | 4.9 | dense_gemm |
| `_conv_prepare_kernel` | 10.0 | 0.050 | 5.0 | misc |
| `Cijk_Alik_Bljk_BBS_BH_Bias_HA_S_SAV_UserArgs_MT256x48x128_MI16x16x1_SN_LDSB1_AFC0_AFEM1_AF` | 2.0 | 0.034 | 17.1 | dense_gemm |
| `Cijk_Alik_Bljk_BBS_BH_Bias_HA_S_SAV_UserArgs_MT256x160x64_MI16x16x1_SN_LDSB0_AFC0_AFEM1_AF` | 0.2 | 0.031 | 155.6 | dense_gemm |
| `__amd_rocclr_copyBuffer` | 6.0 | 0.028 | 4.7 | norm_rope_elem |
| `_chunk_topk_kernel` | 1.0 | 0.027 | 26.4 | misc |
| `_reduce` | 5.0 | 0.026 | 5.1 | misc |
| `_ZN7sgl_hip10activation18act_and_mul_kernelI14__hip_bfloat16TnPFT_RKS3_EXadL_Z4siluIS2_ES3` | 5.0 | 0.026 | 5.1 | misc |
| `_table_qk_norm_rope_kernel` | 5.0 | 0.024 | 4.7 | norm_rope_elem |
| `_ZN6sglang20store_kvcache_kernelILl256ELl256ELj32ELb0ElEEvNS_18StoreKVCacheParamsE` | 5.0 | 0.023 | 4.7 | misc |
| `_ZN5aiter13allgather_vecIfLi4EEEvPNS_8RankDataENS_11RankSignalsEPNS_6SignalEPT_ii` | 1.0 | 0.021 | 21.0 | allreduce |
| `_ZN2at6native32elementwise_kernel_manual_unrollILi128ELi4EZNS0_15gpu_kernel_implIZZZNS0_23` | 3.0 | 0.014 | 4.7 | norm_rope_elem |
| `_ZN2at6native29vectorized_elementwise_kernelILi4ENS0_11FillFunctorIlEESt5arrayIPcLm1EEEEvi` | 3.0 | 0.014 | 4.6 | norm_rope_elem |
| `_ZN7rocprim17ROCPRIM_400200_NS6detail17trampoline_kernelINS1_19wrapped_scan_configINS0_14d` | 3.0 | 0.014 | 4.6 | misc |

### VERIFY: 20 steps, bs median 20.0 (19-21), GPU span/step 36.165839500000004, kernel ms/step 36.46
| bucket | ms/step | torch ref (VERIFY bs 26) |
|---|---|---|
| moe_mxfp4 | 11.97 | 12.66 |
| dense_gemm | 7.20 | 8.51 |
| attn_full | 7.17 | 9.72 |
| allreduce | 4.64 | 6.08 |
| moe_bf16 | 2.51 | 2.53 |
| norm_rope_elem | 1.70 | 1.8 |
| attn_swa | 1.24 | 1.36 |
| misc | 0.04 |  |
| _total | 36.46 | 42.62 |

| kernel | calls/step | ms/step | median us | bucket |
|---|---|---|---|---|
| `_expert_a4` | 120.0 | 11.670 | 84.7 | moe_mxfp4 |
| `muse_verify_fly` | 62.0 | 7.838 | 20.1 | attn_verify_fly |
| `muse_finalize_allreduce` | 60.0 | 2.423 | 35.8 | allreduce |
| `_ZN5aiter26cross_device_reduce_2stageIDF16bLi4ELb0EEEvPNS_8RankDataES2_NS_11RankSignalsEPN` | 65.0 | 2.214 | 30.9 | allreduce |
| `_joint_fp8_partial` | 62.0 | 1.875 | 30.1 | dense_gemm |
| `muse_moe_gate_up_mfma_flydsl` | 2.0 | 1.677 | 832.5 | moe_bf16 |
| `Cijk_Alik_Bljk_BBS_BH_Bias_HA_S_SAV_UserArgs_MT128x160x128_MI16x16x1_SN_LDSB1_AFC0_AFEM1_A` | 49.6 | 1.220 | 24.3 | dense_gemm |
| `Cijk_Alik_Bljk_BBS_BH_Bias_HA_S_SAV_UserArgs_MT64x80x256_MI16x16x1_SN_LDSB0_AFC0_AFEM1_AFE` | 49.6 | 1.185 | 23.8 | dense_gemm |
| `_gemm_a16_w16_kernel_BLOCK_SIZE_M_128_BLOCK_SIZE_N_64_BLOCK_SIZE_K_128_GROUP_SIZE_M_4_NUM_` | 62.0 | 1.184 | 19.0 | dense_gemm |
| `_fused_norm_residual_triton_kernel` | 124.0 | 0.998 | 8.1 | norm_rope_elem |
| `muse_moe_down_mfma_flydsl` | 2.0 | 0.813 | 429.3 | moe_bf16 |
| `_joint_epilogue` | 62.0 | 0.510 | 8.2 | dense_gemm |
| `Cijk_SB_BiasS_HAS_ScaleAlphaVec_PostGSU8_VW4` | 62.0 | 0.375 | 5.6 | dense_gemm |
| `Cijk_Alik_Bljk_BBS_BH_Bias_HA_S_SAV_UserArgs_MT160x192x128_MI16x16x1_SN_LDSB1_AFC0_AFEM1_A` | 12.4 | 0.353 | 28.4 | dense_gemm |
| `Cijk_Alik_Bljk_BBS_BH_Bias_HA_S_SAV_UserArgs_MT128x96x128_MI16x16x1_SN_LDSB0_AFC0_AFEM1_AF` | 12.4 | 0.330 | 26.4 | dense_gemm |
| `_reduce_norm_gate` | 46.0 | 0.317 | 6.9 | attn_swa |
| `_muse_qk_rope_cache` | 62.0 | 0.301 | 4.8 | norm_rope_elem |
| `_route_quant_a4` | 60.0 | 0.296 | 4.9 | moe_mxfp4 |
| `_ZN2at6native32elementwise_kernel_manual_unrollILi128ELi4EZNS0_15gpu_kernel_implIZZZNS0_23` | 62.0 | 0.294 | 4.7 | norm_rope_elem |
| `_seg_reduce` | 16.0 | 0.167 | 10.4 | attn_full |
| `Cijk_Alik_Bljk_BSS_BH_Bias_S_HA_S_SAV_UserArgs_MT256x160x64_MI16x16x1_SN_LDSB0_AFC0_AFEM1_` | 0.8 | 0.132 | 165.3 | dense_gemm |
| `_plan_kernel` | 16.0 | 0.085 | 5.3 | attn_full |
| `Cijk_Alik_Bljk_BSS_BH_Bias_S_HA_S_SAV_UserArgs_MT256x176x64_MI16x16x1_SN_LDSB0_AFC0_AFEM1_` | 0.2 | 0.036 | 177.5 | dense_gemm |
| `_ZN2at6native29vectorized_elementwise_kernelILi4EZNS0_25bfloat16_copy_kernel_cudaERNS_18Te` | 6.0 | 0.031 | 5.2 | norm_rope_elem |
| `muse_moe_finalize_vector_flydsl` | 2.0 | 0.020 | 10.1 | moe_bf16 |

## pid 1595 tp_rank None: window 798 ms, 26672 dispatches, unattributed 0 (0.0 ms), other 1602 (12.3 ms), causality violations 0
### DRAFT: 20 steps, bs median 20.0 (19-21), GPU span/step 2.236688, kernel ms/step 2.26
| bucket | ms/step | torch ref (VERIFY bs 26) |
|---|---|---|
| dense_gemm | 1.26 |  |
| misc | 0.36 |  |
| allreduce | 0.34 |  |
| norm_rope_elem | 0.30 |  |
| _total | 2.26 | 2.41 |

| kernel | calls/step | ms/step | median us | bucket |
|---|---|---|---|---|
| `hgemm_bf16_128x128x64x4_SPK1_W2x2x2_BLDS1_TN_AS1_0` | 5.0 | 0.378 | 75.1 | dense_gemm |
| `_ZN5aiter26cross_device_reduce_2stageIDF16bLi4ELb0EEEvPNS_8RankDataES2_NS_11RankSignalsEPN` | 10.0 | 0.309 | 29.8 | allreduce |
| `_gemm_a16_w16_kernel_BLOCK_SIZE_M_128_BLOCK_SIZE_N_64_BLOCK_SIZE_K_128_GROUP_SIZE_M_4_NUM_` | 5.0 | 0.253 | 50.3 | dense_gemm |
| `_ZN5aiter39bf16gemm_fp32bf16_tn_96x64_splitk_cleanE` | 5.0 | 0.157 | 31.2 | dense_gemm |
| `_partials` | 5.0 | 0.146 | 28.8 | misc |
| `Cijk_Alik_Bljk_BBS_BH_Bias_HA_S_SAV_UserArgs_MT256x144x64_MI16x16x1_SN_LDSB0_AFC0_AFEM1_AF` | 0.8 | 0.123 | 153.0 | dense_gemm |
| `Cijk_Alik_Bljk_BBS_BH_Bias_HA_S_SAV_UserArgs_MT64x160x128_MI16x16x1_SN_LDSB1_AFC0_AFEM1_AF` | 8.0 | 0.122 | 15.3 | dense_gemm |
| `_gemm_a16_w16_kernel_BLOCK_SIZE_M_128_BLOCK_SIZE_N_64_BLOCK_SIZE_K_128_GROUP_SIZE_M_4_NUM_` | 5.0 | 0.096 | 19.1 | dense_gemm |
| `_ZN2at6native32elementwise_kernel_manual_unrollILi128ELi8EZNS0_22gpu_kernel_impl_nocastIZZ` | 12.0 | 0.059 | 4.7 | norm_rope_elem |
| `_conv_finish_add_rmsnorm_kernel` | 10.0 | 0.058 | 5.7 | norm_rope_elem |
| `_ZN2at6native32elementwise_kernel_manual_unrollILi128ELi8EZNS0_22gpu_kernel_impl_nocastIZN` | 10.0 | 0.055 | 5.4 | norm_rope_elem |
| `Cijk_SB_BiasS_HAS_ScaleAlphaVec_PostGSU8_VW4` | 10.0 | 0.048 | 4.8 | dense_gemm |
| `_conv_prepare_kernel` | 10.0 | 0.048 | 4.8 | misc |
| `Cijk_Alik_Bljk_BBS_BH_Bias_HA_S_SAV_UserArgs_MT256x48x128_MI16x16x1_SN_LDSB1_AFC0_AFEM1_AF` | 2.0 | 0.035 | 17.4 | dense_gemm |
| `_ZN5aiter13allgather_vecIfLi4EEEvPNS_8RankDataENS_11RankSignalsEPNS_6SignalEPT_ii` | 1.0 | 0.031 | 31.6 | allreduce |
| `Cijk_Alik_Bljk_BBS_BH_Bias_HA_S_SAV_UserArgs_MT256x160x64_MI16x16x1_SN_LDSB0_AFC0_AFEM1_AF` | 0.2 | 0.030 | 148.7 | dense_gemm |
| `__amd_rocclr_copyBuffer` | 6.0 | 0.027 | 4.6 | norm_rope_elem |
| `_chunk_topk_kernel` | 1.0 | 0.026 | 26.3 | misc |
| `_reduce` | 5.0 | 0.025 | 5.0 | misc |
| `_ZN7sgl_hip10activation18act_and_mul_kernelI14__hip_bfloat16TnPFT_RKS3_EXadL_Z4siluIS2_ES3` | 5.0 | 0.025 | 5.0 | misc |
| `_table_qk_norm_rope_kernel` | 5.0 | 0.023 | 4.7 | norm_rope_elem |
| `_ZN6sglang20store_kvcache_kernelILl256ELl256ELj32ELb0ElEEvNS_18StoreKVCacheParamsE` | 5.0 | 0.023 | 4.6 | misc |
| `_ZN2at6native29vectorized_elementwise_kernelILi4ENS0_11FillFunctorIlEESt5arrayIPcLm1EEEEvi` | 3.0 | 0.013 | 4.4 | norm_rope_elem |
| `_ZN2at6native32elementwise_kernel_manual_unrollILi128ELi4EZNS0_15gpu_kernel_implIZZZNS0_23` | 3.0 | 0.013 | 4.4 | norm_rope_elem |
| `_ZN7rocprim17ROCPRIM_400200_NS6detail17trampoline_kernelINS1_19wrapped_scan_configINS0_14d` | 3.0 | 0.013 | 4.3 | misc |

### VERIFY: 20 steps, bs median 20.0 (19-21), GPU span/step 36.153759, kernel ms/step 36.45
| bucket | ms/step | torch ref (VERIFY bs 26) |
|---|---|---|
| moe_mxfp4 | 12.24 | 12.66 |
| attn_full | 7.21 | 9.72 |
| dense_gemm | 7.12 | 8.51 |
| allreduce | 4.41 | 6.08 |
| moe_bf16 | 2.53 | 2.53 |
| norm_rope_elem | 1.66 | 1.8 |
| attn_swa | 1.23 | 1.36 |
| misc | 0.04 |  |
| _total | 36.45 | 42.62 |

| kernel | calls/step | ms/step | median us | bucket |
|---|---|---|---|---|
| `_expert_a4` | 120.0 | 11.955 | 89.7 | moe_mxfp4 |
| `muse_verify_fly` | 62.0 | 7.883 | 20.2 | attn_verify_fly |
| `_ZN5aiter26cross_device_reduce_2stageIDF16bLi4ELb0EEEvPNS_8RankDataES2_NS_11RankSignalsEPN` | 65.0 | 2.211 | 31.9 | allreduce |
| `muse_finalize_allreduce` | 60.0 | 2.197 | 31.5 | allreduce |
| `_joint_fp8_partial` | 62.0 | 1.818 | 29.2 | dense_gemm |
| `muse_moe_gate_up_mfma_flydsl` | 2.0 | 1.675 | 838.0 | moe_bf16 |
| `Cijk_Alik_Bljk_BBS_BH_Bias_HA_S_SAV_UserArgs_MT128x160x128_MI16x16x1_SN_LDSB1_AFC0_AFEM1_A` | 49.6 | 1.201 | 23.7 | dense_gemm |
| `Cijk_Alik_Bljk_BBS_BH_Bias_HA_S_SAV_UserArgs_MT64x80x256_MI16x16x1_SN_LDSB0_AFC0_AFEM1_AFE` | 49.6 | 1.193 | 24.0 | dense_gemm |
| `_gemm_a16_w16_kernel_BLOCK_SIZE_M_128_BLOCK_SIZE_N_64_BLOCK_SIZE_K_128_GROUP_SIZE_M_4_NUM_` | 62.0 | 1.188 | 19.1 | dense_gemm |
| `_fused_norm_residual_triton_kernel` | 124.0 | 0.992 | 8.0 | norm_rope_elem |
| `muse_moe_down_mfma_flydsl` | 2.0 | 0.835 | 427.2 | moe_bf16 |
| `_joint_epilogue` | 62.0 | 0.508 | 8.2 | dense_gemm |
| `Cijk_SB_BiasS_HAS_ScaleAlphaVec_PostGSU8_VW4` | 62.0 | 0.383 | 5.8 | dense_gemm |
| `Cijk_Alik_Bljk_BBS_BH_Bias_HA_S_SAV_UserArgs_MT160x192x128_MI16x16x1_SN_LDSB1_AFC0_AFEM1_A` | 12.4 | 0.352 | 28.2 | dense_gemm |
| `Cijk_Alik_Bljk_BBS_BH_Bias_HA_S_SAV_UserArgs_MT128x96x128_MI16x16x1_SN_LDSB0_AFC0_AFEM1_AF` | 12.4 | 0.327 | 26.3 | dense_gemm |
| `_reduce_norm_gate` | 46.0 | 0.312 | 6.8 | attn_swa |
| `_muse_qk_rope_cache` | 62.0 | 0.285 | 4.6 | norm_rope_elem |
| `_route_quant_a4` | 60.0 | 0.284 | 4.7 | moe_mxfp4 |
| `_ZN2at6native32elementwise_kernel_manual_unrollILi128ELi4EZNS0_15gpu_kernel_implIZZZNS0_23` | 62.0 | 0.278 | 4.4 | norm_rope_elem |
| `_seg_reduce` | 16.0 | 0.167 | 10.4 | attn_full |
| `Cijk_Alik_Bljk_BSS_BH_Bias_S_HA_S_SAV_UserArgs_MT256x160x64_MI16x16x1_SN_LDSB0_AFC0_AFEM1_` | 0.8 | 0.121 | 150.4 | dense_gemm |
| `_plan_kernel` | 16.0 | 0.083 | 5.2 | attn_full |
| `Cijk_Alik_Bljk_BSS_BH_Bias_S_HA_S_SAV_UserArgs_MT256x176x64_MI16x16x1_SN_LDSB0_AFC0_AFEM1_` | 0.2 | 0.033 | 165.3 | dense_gemm |
| `_ZN2at6native29vectorized_elementwise_kernelILi4EZNS0_25bfloat16_copy_kernel_cudaERNS_18Te` | 6.0 | 0.031 | 5.2 | norm_rope_elem |
| `muse_moe_finalize_vector_flydsl` | 2.0 | 0.021 | 10.6 | moe_bf16 |

## pid 408 tp_rank None: window 797 ms, 26672 dispatches, unattributed 0 (0.0 ms), other 1602 (12.0 ms), causality violations 0
### DRAFT: 20 steps, bs median 20.0 (19-21), GPU span/step 2.238112, kernel ms/step 2.26
| bucket | ms/step | torch ref (VERIFY bs 26) |
|---|---|---|
| dense_gemm | 1.29 |  |
| misc | 0.36 |  |
| allreduce | 0.31 |  |
| norm_rope_elem | 0.30 |  |
| _total | 2.26 | 2.41 |

| kernel | calls/step | ms/step | median us | bucket |
|---|---|---|---|---|
| `hgemm_bf16_128x128x64x4_SPK1_W2x2x2_BLDS1_TN_AS1_0` | 5.0 | 0.377 | 75.3 | dense_gemm |
| `_ZN5aiter26cross_device_reduce_2stageIDF16bLi4ELb0EEEvPNS_8RankDataES2_NS_11RankSignalsEPN` | 10.0 | 0.305 | 29.5 | allreduce |
| `_gemm_a16_w16_kernel_BLOCK_SIZE_M_128_BLOCK_SIZE_N_64_BLOCK_SIZE_K_128_GROUP_SIZE_M_4_NUM_` | 5.0 | 0.254 | 50.5 | dense_gemm |
| `_ZN5aiter39bf16gemm_fp32bf16_tn_96x64_splitk_cleanE` | 5.0 | 0.157 | 31.2 | dense_gemm |
| `_partials` | 5.0 | 0.147 | 29.0 | misc |
| `Cijk_Alik_Bljk_BBS_BH_Bias_HA_S_SAV_UserArgs_MT256x144x64_MI16x16x1_SN_LDSB0_AFC0_AFEM1_AF` | 0.8 | 0.144 | 179.7 | dense_gemm |
| `Cijk_Alik_Bljk_BBS_BH_Bias_HA_S_SAV_UserArgs_MT64x160x128_MI16x16x1_SN_LDSB1_AFC0_AFEM1_AF` | 8.0 | 0.122 | 15.2 | dense_gemm |
| `_gemm_a16_w16_kernel_BLOCK_SIZE_M_128_BLOCK_SIZE_N_64_BLOCK_SIZE_K_128_GROUP_SIZE_M_4_NUM_` | 5.0 | 0.098 | 19.5 | dense_gemm |
| `_conv_finish_add_rmsnorm_kernel` | 10.0 | 0.060 | 5.9 | norm_rope_elem |
| `_ZN2at6native32elementwise_kernel_manual_unrollILi128ELi8EZNS0_22gpu_kernel_impl_nocastIZZ` | 12.0 | 0.059 | 4.7 | norm_rope_elem |
| `_ZN2at6native32elementwise_kernel_manual_unrollILi128ELi8EZNS0_22gpu_kernel_impl_nocastIZN` | 10.0 | 0.056 | 5.5 | norm_rope_elem |
| `Cijk_SB_BiasS_HAS_ScaleAlphaVec_PostGSU8_VW4` | 10.0 | 0.048 | 4.8 | dense_gemm |
| `_conv_prepare_kernel` | 10.0 | 0.048 | 4.8 | misc |
| `Cijk_Alik_Bljk_BBS_BH_Bias_HA_S_SAV_UserArgs_MT256x160x64_MI16x16x1_SN_LDSB0_AFC0_AFEM1_AF` | 0.2 | 0.035 | 174.6 | dense_gemm |
| `Cijk_Alik_Bljk_BBS_BH_Bias_HA_S_SAV_UserArgs_MT256x48x128_MI16x16x1_SN_LDSB1_AFC0_AFEM1_AF` | 2.0 | 0.035 | 17.3 | dense_gemm |
| `__amd_rocclr_copyBuffer` | 6.0 | 0.027 | 4.6 | norm_rope_elem |
| `_chunk_topk_kernel` | 1.0 | 0.026 | 26.2 | misc |
| `_reduce` | 5.0 | 0.026 | 5.1 | misc |
| `_ZN7sgl_hip10activation18act_and_mul_kernelI14__hip_bfloat16TnPFT_RKS3_EXadL_Z4siluIS2_ES3` | 5.0 | 0.025 | 4.9 | misc |
| `_table_qk_norm_rope_kernel` | 5.0 | 0.023 | 4.6 | norm_rope_elem |
| `_ZN6sglang20store_kvcache_kernelILl256ELl256ELj32ELb0ElEEvNS_18StoreKVCacheParamsE` | 5.0 | 0.023 | 4.6 | misc |
| `_ZN2at6native32elementwise_kernel_manual_unrollILi128ELi4EZNS0_15gpu_kernel_implIZZZNS0_23` | 3.0 | 0.014 | 4.4 | norm_rope_elem |
| `_ZN2at6native29vectorized_elementwise_kernelILi4ENS0_11FillFunctorIlEESt5arrayIPcLm1EEEEvi` | 3.0 | 0.013 | 4.4 | norm_rope_elem |
| `_ZN7rocprim17ROCPRIM_400200_NS6detail17trampoline_kernelINS1_19wrapped_scan_configINS0_14d` | 3.0 | 0.013 | 4.3 | misc |
| `Cijk_Alik_Bljk_BBS_BH_Bias_HA_S_SAV_UserArgs_MT16x16x1024_MI16x16x1_SN_LDSB1_AFC0_AFEM1_AF` | 1.0 | 0.012 | 11.7 | dense_gemm |

### VERIFY: 20 steps, bs median 20.0 (19-21), GPU span/step 36.1885725, kernel ms/step 36.48
| bucket | ms/step | torch ref (VERIFY bs 26) |
|---|---|---|
| moe_mxfp4 | 11.87 | 12.66 |
| attn_full | 7.27 | 9.72 |
| dense_gemm | 7.24 | 8.51 |
| allreduce | 4.58 | 6.08 |
| moe_bf16 | 2.56 | 2.53 |
| norm_rope_elem | 1.67 | 1.8 |
| attn_swa | 1.25 | 1.36 |
| misc | 0.04 |  |
| _total | 36.48 | 42.62 |

| kernel | calls/step | ms/step | median us | bucket |
|---|---|---|---|---|
| `_expert_a4` | 120.0 | 11.582 | 89.4 | moe_mxfp4 |
| `muse_verify_fly` | 62.0 | 7.943 | 20.3 | attn_verify_fly |
| `muse_finalize_allreduce` | 60.0 | 2.508 | 38.7 | allreduce |
| `_ZN5aiter26cross_device_reduce_2stageIDF16bLi4ELb0EEEvPNS_8RankDataES2_NS_11RankSignalsEPN` | 65.0 | 2.071 | 30.5 | allreduce |
| `_joint_fp8_partial` | 62.0 | 1.872 | 30.1 | dense_gemm |
| `muse_moe_gate_up_mfma_flydsl` | 2.0 | 1.679 | 841.3 | moe_bf16 |
| `Cijk_Alik_Bljk_BBS_BH_Bias_HA_S_SAV_UserArgs_MT128x160x128_MI16x16x1_SN_LDSB1_AFC0_AFEM1_A` | 49.6 | 1.221 | 24.4 | dense_gemm |
| `Cijk_Alik_Bljk_BBS_BH_Bias_HA_S_SAV_UserArgs_MT64x80x256_MI16x16x1_SN_LDSB0_AFC0_AFEM1_AFE` | 49.6 | 1.196 | 24.0 | dense_gemm |
| `_gemm_a16_w16_kernel_BLOCK_SIZE_M_128_BLOCK_SIZE_N_64_BLOCK_SIZE_K_128_GROUP_SIZE_M_4_NUM_` | 62.0 | 1.191 | 19.1 | dense_gemm |
| `_fused_norm_residual_triton_kernel` | 124.0 | 1.003 | 8.1 | norm_rope_elem |
| `muse_moe_down_mfma_flydsl` | 2.0 | 0.860 | 435.6 | moe_bf16 |
| `_joint_epilogue` | 62.0 | 0.519 | 8.3 | dense_gemm |
| `Cijk_SB_BiasS_HAS_ScaleAlphaVec_PostGSU8_VW4` | 62.0 | 0.378 | 5.5 | dense_gemm |
| `Cijk_Alik_Bljk_BBS_BH_Bias_HA_S_SAV_UserArgs_MT160x192x128_MI16x16x1_SN_LDSB1_AFC0_AFEM1_A` | 12.4 | 0.352 | 28.2 | dense_gemm |
| `Cijk_Alik_Bljk_BBS_BH_Bias_HA_S_SAV_UserArgs_MT128x96x128_MI16x16x1_SN_LDSB0_AFC0_AFEM1_AF` | 12.4 | 0.326 | 26.1 | dense_gemm |
| `_reduce_norm_gate` | 46.0 | 0.319 | 6.9 | attn_swa |
| `_route_quant_a4` | 60.0 | 0.291 | 4.8 | moe_mxfp4 |
| `_muse_qk_rope_cache` | 62.0 | 0.288 | 4.6 | norm_rope_elem |
| `_ZN2at6native32elementwise_kernel_manual_unrollILi128ELi4EZNS0_15gpu_kernel_implIZZZNS0_23` | 62.0 | 0.280 | 4.5 | norm_rope_elem |
| `_seg_reduce` | 16.0 | 0.169 | 10.5 | attn_full |
| `Cijk_Alik_Bljk_BSS_BH_Bias_S_HA_S_SAV_UserArgs_MT256x160x64_MI16x16x1_SN_LDSB0_AFC0_AFEM1_` | 0.8 | 0.145 | 180.6 | dense_gemm |
| `_plan_kernel` | 16.0 | 0.085 | 5.2 | attn_full |
| `Cijk_Alik_Bljk_BSS_BH_Bias_S_HA_S_SAV_UserArgs_MT256x176x64_MI16x16x1_SN_LDSB0_AFC0_AFEM1_` | 0.2 | 0.038 | 188.4 | dense_gemm |
| `_ZN2at6native29vectorized_elementwise_kernelILi4EZNS0_25bfloat16_copy_kernel_cudaERNS_18Te` | 6.0 | 0.030 | 5.0 | norm_rope_elem |
| `muse_moe_finalize_vector_flydsl` | 2.0 | 0.021 | 10.5 | moe_bf16 |

## pid 863 tp_rank None: window 798 ms, 26672 dispatches, unattributed 0 (0.0 ms), other 1602 (12.0 ms), causality violations 0
### DRAFT: 20 steps, bs median 20.0 (19-21), GPU span/step 2.236568, kernel ms/step 2.26
| bucket | ms/step | torch ref (VERIFY bs 26) |
|---|---|---|
| dense_gemm | 1.24 |  |
| misc | 0.35 |  |
| allreduce | 0.35 |  |
| norm_rope_elem | 0.31 |  |
| _total | 2.26 | 2.41 |

| kernel | calls/step | ms/step | median us | bucket |
|---|---|---|---|---|
| `hgemm_bf16_128x128x64x4_SPK1_W2x2x2_BLDS1_TN_AS1_0` | 5.0 | 0.352 | 70.2 | dense_gemm |
| `_ZN5aiter26cross_device_reduce_2stageIDF16bLi4ELb0EEEvPNS_8RankDataES2_NS_11RankSignalsEPN` | 10.0 | 0.330 | 33.2 | allreduce |
| `_gemm_a16_w16_kernel_BLOCK_SIZE_M_128_BLOCK_SIZE_N_64_BLOCK_SIZE_K_128_GROUP_SIZE_M_4_NUM_` | 5.0 | 0.254 | 50.6 | dense_gemm |
| `_ZN5aiter39bf16gemm_fp32bf16_tn_96x64_splitk_cleanE` | 5.0 | 0.155 | 31.0 | dense_gemm |
| `_partials` | 5.0 | 0.145 | 28.6 | misc |
| `Cijk_Alik_Bljk_BBS_BH_Bias_HA_S_SAV_UserArgs_MT256x144x64_MI16x16x1_SN_LDSB0_AFC0_AFEM1_AF` | 0.8 | 0.128 | 160.0 | dense_gemm |
| `Cijk_Alik_Bljk_BBS_BH_Bias_HA_S_SAV_UserArgs_MT64x160x128_MI16x16x1_SN_LDSB1_AFC0_AFEM1_AF` | 8.0 | 0.120 | 15.0 | dense_gemm |
| `_gemm_a16_w16_kernel_BLOCK_SIZE_M_128_BLOCK_SIZE_N_64_BLOCK_SIZE_K_128_GROUP_SIZE_M_4_NUM_` | 5.0 | 0.098 | 19.6 | dense_gemm |
| `_conv_finish_add_rmsnorm_kernel` | 10.0 | 0.063 | 6.1 | norm_rope_elem |
| `_ZN2at6native32elementwise_kernel_manual_unrollILi128ELi8EZNS0_22gpu_kernel_impl_nocastIZZ` | 12.0 | 0.058 | 4.7 | norm_rope_elem |
| `_ZN2at6native32elementwise_kernel_manual_unrollILi128ELi8EZNS0_22gpu_kernel_impl_nocastIZN` | 10.0 | 0.055 | 5.4 | norm_rope_elem |
| `Cijk_SB_BiasS_HAS_ScaleAlphaVec_PostGSU8_VW4` | 10.0 | 0.050 | 4.9 | dense_gemm |
| `_conv_prepare_kernel` | 10.0 | 0.049 | 4.8 | misc |
| `Cijk_Alik_Bljk_BBS_BH_Bias_HA_S_SAV_UserArgs_MT256x48x128_MI16x16x1_SN_LDSB1_AFC0_AFEM1_AF` | 2.0 | 0.034 | 17.0 | dense_gemm |
| `Cijk_Alik_Bljk_BBS_BH_Bias_HA_S_SAV_UserArgs_MT256x160x64_MI16x16x1_SN_LDSB0_AFC0_AFEM1_AF` | 0.2 | 0.032 | 159.4 | dense_gemm |
| `_chunk_topk_kernel` | 1.0 | 0.026 | 26.3 | misc |
| `__amd_rocclr_copyBuffer` | 6.0 | 0.026 | 4.5 | norm_rope_elem |
| `_reduce` | 5.0 | 0.026 | 5.0 | misc |
| `_ZN7sgl_hip10activation18act_and_mul_kernelI14__hip_bfloat16TnPFT_RKS3_EXadL_Z4siluIS2_ES3` | 5.0 | 0.025 | 4.9 | misc |
| `_ZN5aiter13allgather_vecIfLi4EEEvPNS_8RankDataENS_11RankSignalsEPNS_6SignalEPT_ii` | 1.0 | 0.024 | 24.8 | allreduce |
| `_table_qk_norm_rope_kernel` | 5.0 | 0.023 | 4.6 | norm_rope_elem |
| `_ZN6sglang20store_kvcache_kernelILl256ELl256ELj32ELb0ElEEvNS_18StoreKVCacheParamsE` | 5.0 | 0.023 | 4.6 | misc |
| `_ZN2at6native32elementwise_kernel_manual_unrollILi128ELi4EZNS0_15gpu_kernel_implIZZZNS0_23` | 3.0 | 0.014 | 4.4 | norm_rope_elem |
| `_ZN2at6native29vectorized_elementwise_kernelILi4ENS0_11FillFunctorIlEESt5arrayIPcLm1EEEEvi` | 3.0 | 0.013 | 4.5 | norm_rope_elem |
| `_ZN7rocprim17ROCPRIM_400200_NS6detail17trampoline_kernelINS1_19wrapped_scan_configINS0_14d` | 3.0 | 0.013 | 4.3 | misc |

### VERIFY: 20 steps, bs median 20.0 (19-21), GPU span/step 36.167837000000006, kernel ms/step 36.46
| bucket | ms/step | torch ref (VERIFY bs 26) |
|---|---|---|
| moe_mxfp4 | 11.76 | 12.66 |
| attn_full | 7.23 | 9.72 |
| dense_gemm | 7.18 | 8.51 |
| allreduce | 4.82 | 6.08 |
| moe_bf16 | 2.52 | 2.53 |
| norm_rope_elem | 1.66 | 1.8 |
| attn_swa | 1.25 | 1.36 |
| misc | 0.04 |  |
| _total | 36.46 | 42.62 |

| kernel | calls/step | ms/step | median us | bucket |
|---|---|---|---|---|
| `_expert_a4` | 120.0 | 11.475 | 85.1 | moe_mxfp4 |
| `muse_verify_fly` | 62.0 | 7.902 | 20.2 | attn_verify_fly |
| `muse_finalize_allreduce` | 60.0 | 2.623 | 40.5 | allreduce |
| `_ZN5aiter26cross_device_reduce_2stageIDF16bLi4ELb0EEEvPNS_8RankDataES2_NS_11RankSignalsEPN` | 65.0 | 2.192 | 31.3 | allreduce |
| `_joint_fp8_partial` | 62.0 | 1.853 | 29.8 | dense_gemm |
| `muse_moe_gate_up_mfma_flydsl` | 2.0 | 1.673 | 835.8 | moe_bf16 |
| `Cijk_Alik_Bljk_BBS_BH_Bias_HA_S_SAV_UserArgs_MT128x160x128_MI16x16x1_SN_LDSB1_AFC0_AFEM1_A` | 49.6 | 1.210 | 23.9 | dense_gemm |
| `_gemm_a16_w16_kernel_BLOCK_SIZE_M_128_BLOCK_SIZE_N_64_BLOCK_SIZE_K_128_GROUP_SIZE_M_4_NUM_` | 62.0 | 1.190 | 19.2 | dense_gemm |
| `Cijk_Alik_Bljk_BBS_BH_Bias_HA_S_SAV_UserArgs_MT64x80x256_MI16x16x1_SN_LDSB0_AFC0_AFEM1_AFE` | 49.6 | 1.190 | 24.0 | dense_gemm |
| `_fused_norm_residual_triton_kernel` | 124.0 | 0.998 | 8.1 | norm_rope_elem |
| `muse_moe_down_mfma_flydsl` | 2.0 | 0.829 | 425.6 | moe_bf16 |
| `_joint_epilogue` | 62.0 | 0.514 | 8.2 | dense_gemm |
| `Cijk_SB_BiasS_HAS_ScaleAlphaVec_PostGSU8_VW4` | 62.0 | 0.377 | 5.5 | dense_gemm |
| `Cijk_Alik_Bljk_BBS_BH_Bias_HA_S_SAV_UserArgs_MT160x192x128_MI16x16x1_SN_LDSB1_AFC0_AFEM1_A` | 12.4 | 0.352 | 28.2 | dense_gemm |
| `Cijk_Alik_Bljk_BBS_BH_Bias_HA_S_SAV_UserArgs_MT128x96x128_MI16x16x1_SN_LDSB0_AFC0_AFEM1_AF` | 12.4 | 0.328 | 26.3 | dense_gemm |
| `_reduce_norm_gate` | 46.0 | 0.324 | 7.0 | attn_swa |
| `_route_quant_a4` | 60.0 | 0.287 | 4.8 | moe_mxfp4 |
| `_muse_qk_rope_cache` | 62.0 | 0.282 | 4.5 | norm_rope_elem |
| `_ZN2at6native32elementwise_kernel_manual_unrollILi128ELi4EZNS0_15gpu_kernel_implIZZZNS0_23` | 62.0 | 0.281 | 4.5 | norm_rope_elem |
| `_seg_reduce` | 16.0 | 0.169 | 10.5 | attn_full |
| `Cijk_Alik_Bljk_BSS_BH_Bias_S_HA_S_SAV_UserArgs_MT256x160x64_MI16x16x1_SN_LDSB0_AFC0_AFEM1_` | 0.8 | 0.132 | 165.2 | dense_gemm |
| `_plan_kernel` | 16.0 | 0.084 | 5.2 | attn_full |
| `Cijk_Alik_Bljk_BSS_BH_Bias_S_HA_S_SAV_UserArgs_MT256x176x64_MI16x16x1_SN_LDSB0_AFC0_AFEM1_` | 0.2 | 0.035 | 176.8 | dense_gemm |
| `_ZN2at6native29vectorized_elementwise_kernelILi4EZNS0_25bfloat16_copy_kernel_cudaERNS_18Te` | 6.0 | 0.031 | 5.2 | norm_rope_elem |
| `muse_moe_finalize_vector_flydsl` | 2.0 | 0.020 | 10.2 | moe_bf16 |
