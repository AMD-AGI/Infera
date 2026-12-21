# Calibrated-profiler per-step table (/t)

Columns: ms/step = summed kernel time per step of that stage (overlap double-counts; not wall).

## pid 31326 tp_rank None: window 776 ms, 34238 dispatches, unattributed 0 (0.0 ms), other 1378 (9.7 ms), causality violations 0
### DRAFT: 20 steps, bs median 37.0 (36-37), GPU span/step 2.657295, kernel ms/step 2.70
| bucket | ms/step | torch ref (VERIFY bs 26) |
|---|---|---|
| dense_gemm | 0.86 |  |
| misc | 0.65 |  |
| allreduce | 0.51 |  |
| norm_rope_elem | 0.38 |  |
| moe_mxfp4 | 0.26 |  |
| moe_router | 0.04 |  |
| _total | 2.70 | 2.41 |

| kernel | calls/step | ms/step | median us | bucket |
|---|---|---|---|---|
| `_Z23ncclDevKernel_Generic_124ncclDevKernelArgsStorageILm4096EE` | 3.0 | 0.300 | 93.7 | allreduce |
| `Cijk_Alik_Bljk_BBS_BH_Bias_HA_S_SAV_UserArgs_MT256x208x64_MI16x16x1_SN_LDSB1_AFC0_AG0_AGGS` | 1.0 | 0.267 | 267.8 | dense_gemm |
| `_ZN5aiter13allgather_vecIDF16bLi4EEEvPNS_8RankDataENS_11RankSignalsEPNS_6SignalEPT_ii` | 3.0 | 0.210 | 57.1 | allreduce |
| `mfma_moe1_silu_mul_afp8_wfp4_bf16_t32x128x256_pm1_async_gui_v33` | 3.0 | 0.174 | 51.6 | moe_mxfp4 |
| `_batched_gemm_bf16_fp8_grid_kernel` | 3.0 | 0.128 | 42.1 | dense_gemm |
| `_markov_sample_partial_kernel` | 5.0 | 0.124 | 24.8 | misc |
| `Cijk_Alik_Bljk_BBS_BH_Bias_HA_S_SAV_UserArgs_MT256x48x64_MI16x16x1_SN_LDSB0_AFC0_AG1_AGGSU` | 5.0 | 0.096 | 18.6 | dense_gemm |
| `_hc_mix_stats_partial_kernel` | 6.0 | 0.096 | 15.8 | misc |
| `mfma_moe2_afp8_wfp4_bf16_cshuffle_t32x128x256_vscale_fix3_fp4opt_v1_pm1_abuffer` | 3.0 | 0.085 | 26.4 | moe_mxfp4 |
| `_sparse_mla_BLOCK_M_32_BLOCK_K_64_HEAD_SIZE_512_SPLIT_K_0_MAIN_FMT_FP8_DSV4_MLA_ROPE_SEPAR` | 3.0 | 0.084 | 27.9 | misc |
| `_mxfp8_quant_kernel` | 15.0 | 0.082 | 5.4 | misc |
| `_gemm_afp8wfp8_kernel_BLOCK_SIZE_M_128_BLOCK_SIZE_N_128_BLOCK_SIZE_K_256_GROUP_SIZE_M_1_A_` | 3.0 | 0.081 | 26.9 | dense_gemm |
| `_gemm_afp8wfp8_kernel_BLOCK_SIZE_M_64_BLOCK_SIZE_N_64_BLOCK_SIZE_K_256_GROUP_SIZE_M_1_A_SC` | 3.0 | 0.074 | 24.4 | dense_gemm |
| `_gemm_afp8wfp8_kernel_BLOCK_SIZE_M_128_BLOCK_SIZE_N_128_BLOCK_SIZE_K_128_GROUP_SIZE_M_1_A_` | 3.0 | 0.060 | 19.9 | dense_gemm |
| `_gemm_afp8wfp8_kernel_BLOCK_SIZE_M_16_BLOCK_SIZE_N_32_BLOCK_SIZE_K_256_GROUP_SIZE_M_1_A_SC` | 3.0 | 0.049 | 16.4 | dense_gemm |
| `_gemm_afp8wfp8_kernel_BLOCK_SIZE_M_64_BLOCK_SIZE_N_64_BLOCK_SIZE_K_256_GROUP_SIZE_M_1_A_SC` | 3.0 | 0.039 | 13.0 | dense_gemm |
| `_ZN5aiter24add_rmsnorm_quant_kernelIDF16bDF16bLi256ELi24ELb0ELb0ELb1ELi1ELb0EEEvPT0_PT_PfS` | 7.0 | 0.037 | 5.3 | norm_rope_elem |
| `_hc_mix_reduce_sinkhorn_vec_kernel` | 6.0 | 0.037 | 6.1 | misc |
| `_ZN5aiter15mhc_post_kernelIDF16bLi4ELi4ELi1024ELb0EEEvPT_S2_S2_PfS3_iiiii` | 6.0 | 0.036 | 6.0 | misc |
| `apply_rotary_emb_flat_kernel` | 6.0 | 0.032 | 5.3 | norm_rope_elem |
| `_mhc_combine_kernel` | 6.0 | 0.032 | 5.3 | misc |
| `_ZN2at6native32elementwise_kernel_manual_unrollILi128ELi4EZNS0_15gpu_kernel_implINS0_12_GL` | 3.0 | 0.028 | 9.3 | norm_rope_elem |
| `_ZN2at6native24vectorized_gather_kernelILi16ElEEvPcS2_PT0_illllb` | 5.0 | 0.025 | 5.1 | misc |
| `hgemm_bf16_t32x64x128x4_kst4_w2x2x1_gm0_bias0_lnt_pft_0` | 3.0 | 0.025 | 8.4 | dense_gemm |
| `_gemm_afp8wfp8_kernel_BLOCK_SIZE_M_32_BLOCK_SIZE_N_32_BLOCK_SIZE_K_512_GROUP_SIZE_M_1_A_SC` | 3.0 | 0.025 | 8.4 | dense_gemm |

### VERIFY: 20 steps, bs median 37.0 (36-37), GPU span/step 33.542052, kernel ms/step 33.67
| bucket | ms/step | torch ref (VERIFY bs 26) |
|---|---|---|
| dense_gemm | 9.09 | 8.51 |
| misc | 7.19 |  |
| moe_mxfp4 | 6.96 | 12.66 |
| allreduce | 6.85 | 6.08 |
| norm_rope_elem | 2.95 | 1.8 |
| moe_router | 0.59 |  |
| attn_other | 0.04 |  |
| _total | 33.67 | 42.62 |

| kernel | calls/step | ms/step | median us | bucket |
|---|---|---|---|---|
| `mfma_moe1_silu_mul_afp8_wfp4_fp8_t64x256x256_pm1_fp8q_sort_async_gui_v2out_v33` | 40.0 | 6.963 | 171.5 | moe_mxfp4 |
| `_Z23ncclDevKernel_Generic_124ncclDevKernelArgsStorageILm4096EE` | 45.0 | 4.209 | 88.4 | allreduce |
| `gemm2_a4w4_port_hmax8192_imax2304_bm64_bn256_bk128_nt_atomic_a8_bhoist_apf_spart4x2_bf16ld` | 40.0 | 3.688 | 92.3 | dense_gemm |
| `_sparse_mla_BLOCK_M_32_BLOCK_K_64_HEAD_SIZE_512_SPLIT_K_0_MAIN_FMT_FP8_DSV4_MLA_ROPE_SEPAR` | 40.0 | 2.773 | 71.6 | misc |
| `_ZN5aiter13allgather_vecIDF16bLi4EEEvPNS_8RankDataENS_11RankSignalsEPNS_6SignalEPT_ii` | 40.0 | 2.643 | 62.0 | allreduce |
| `_hc_boundary_partial_kernel` | 80.0 | 1.156 | 14.5 | misc |
| `_gemm_afp8wfp8_kernel_BLOCK_SIZE_M_128_BLOCK_SIZE_N_128_BLOCK_SIZE_K_256_GROUP_SIZE_M_1_A_` | 40.0 | 1.113 | 27.8 | dense_gemm |
| `_gemm_afp8wfp8_kernel_BLOCK_SIZE_M_64_BLOCK_SIZE_N_64_BLOCK_SIZE_K_256_GROUP_SIZE_M_1_A_SC` | 40.0 | 1.000 | 24.9 | dense_gemm |
| `_gemm_afp8wfp8_kernel_BLOCK_SIZE_M_128_BLOCK_SIZE_N_128_BLOCK_SIZE_K_128_GROUP_SIZE_M_1_A_` | 40.0 | 0.828 | 20.6 | dense_gemm |
| `bmm_a8w8_mxscale_t128x64x128_w2x2_nb4_sk1_xcd_b8_s32_32x32` | 40.0 | 0.664 | 16.6 | misc |
| `_rmsnorm_sinkhorn_kernel` | 80.0 | 0.658 | 8.2 | norm_rope_elem |
| `pa_mqa_logits_fp4_rowgroup_kernel_0` | 8.0 | 0.577 | 62.2 | misc |
| `_gemm_afp8wfp8_kernel_BLOCK_SIZE_M_64_BLOCK_SIZE_N_64_BLOCK_SIZE_K_512_GROUP_SIZE_M_1_A_SC` | 40.0 | 0.544 | 13.6 | dense_gemm |
| `_gemm_afp8wfp8_kernel_BLOCK_SIZE_M_64_BLOCK_SIZE_N_64_BLOCK_SIZE_K_256_GROUP_SIZE_M_1_A_SC` | 40.0 | 0.537 | 13.3 | dense_gemm |
| `hgemm_bf16_t64x96x64x4_kst4_w2x2x1_gm0_bias0_lnt_pft_0` | 40.0 | 0.536 | 13.3 | dense_gemm |
| `_ZN5aiter22opus_moe_sorting_entryINS_30MoeSortingMultiPhaseKernel_P23INS_19MoeSortingProbl` | 40.0 | 0.387 | 9.7 | moe_router |
| `_ZN2at6native32elementwise_kernel_manual_unrollILi128ELi4EZNS0_15gpu_kernel_implINS0_12_GL` | 40.0 | 0.375 | 9.3 | norm_rope_elem |
| `_ZN5aiter22topk_gating_kernel_optI12hip_bfloat16S1_Li384ELb1ELi0EEEvPKT_PKT0_PfPimiifiiPKi` | 40.0 | 0.312 | 7.8 | misc |
| `_ZN6sglang11topk_mode_116topk_main_kernelILb0ELi2ELNS0_8TopKModeE2EEEvNS0_15TopKPagedParam` | 4.0 | 0.290 | 62.7 | misc |
| `Cijk_Alik_Bljk_BBS_BH_Bias_HA_S_SAV_UserArgs_MT256x240x64_MI16x16x1_SN_LDSB0_AFC0_AG0_AGGS` | 1.0 | 0.286 | 284.8 | dense_gemm |
| `_ZN5aiter31inverse_rope_group_quant_kernelIDF16bDF16bLi512ELi64ELi32ELi8ELi2ELNS_11ScaleLa` | 40.0 | 0.279 | 7.0 | norm_rope_elem |
| `_ZN6sglang26fused_k_norm_rope_flashmlaI14__hip_bfloat16Ll512ELl64ElLi8ELNS_11deepseek_v48K` | 40.0 | 0.243 | 6.0 | norm_rope_elem |
| `_ZN2at6native32elementwise_kernel_manual_unrollILi128ELi8EZNS0_22gpu_kernel_impl_nocastIZZ` | 40.0 | 0.240 | 6.0 | norm_rope_elem |
| `__amd_rocclr_copyBuffer` | 45.0 | 0.234 | 5.2 | norm_rope_elem |
| `_mxfp8_quant_kernel` | 42.0 | 0.232 | 5.5 | misc |

## pid 31327 tp_rank None: window 776 ms, 34391 dispatches, unattributed 0 (0.0 ms), other 1531 (10.9 ms), causality violations 0
### DRAFT: 20 steps, bs median 38.0 (36-38), GPU span/step 2.698595, kernel ms/step 2.73
| bucket | ms/step | torch ref (VERIFY bs 26) |
|---|---|---|
| dense_gemm | 0.89 |  |
| misc | 0.64 |  |
| allreduce | 0.49 |  |
| norm_rope_elem | 0.37 |  |
| moe_mxfp4 | 0.30 |  |
| moe_router | 0.04 |  |
| _total | 2.73 | 2.41 |

| kernel | calls/step | ms/step | median us | bucket |
|---|---|---|---|---|
| `_Z23ncclDevKernel_Generic_124ncclDevKernelArgsStorageILm4096EE` | 3.0 | 0.303 | 102.7 | allreduce |
| `Cijk_Alik_Bljk_BBS_BH_Bias_HA_S_SAV_UserArgs_MT256x208x64_MI16x16x1_SN_LDSB1_AFC0_AG0_AGGS` | 1.0 | 0.287 | 286.8 | dense_gemm |
| `mfma_moe1_silu_mul_afp8_wfp4_bf16_t32x128x256_pm1_async_gui_v33` | 3.0 | 0.202 | 71.8 | moe_mxfp4 |
| `_ZN5aiter13allgather_vecIDF16bLi4EEEvPNS_8RankDataENS_11RankSignalsEPNS_6SignalEPT_ii` | 3.0 | 0.187 | 43.7 | allreduce |
| `_batched_gemm_bf16_fp8_grid_kernel` | 3.0 | 0.130 | 43.4 | dense_gemm |
| `_markov_sample_partial_kernel` | 5.0 | 0.124 | 24.8 | misc |
| `Cijk_Alik_Bljk_BBS_BH_Bias_HA_S_SAV_UserArgs_MT256x48x64_MI16x16x1_SN_LDSB0_AFC0_AG1_AGGSU` | 5.0 | 0.099 | 19.2 | dense_gemm |
| `_hc_mix_stats_partial_kernel` | 6.0 | 0.096 | 15.9 | misc |
| `mfma_moe2_afp8_wfp4_bf16_cshuffle_t32x128x256_vscale_fix3_fp4opt_v1_pm1_abuffer` | 3.0 | 0.095 | 31.0 | moe_mxfp4 |
| `_sparse_mla_BLOCK_M_32_BLOCK_K_64_HEAD_SIZE_512_SPLIT_K_0_MAIN_FMT_FP8_DSV4_MLA_ROPE_SEPAR` | 3.0 | 0.083 | 27.7 | misc |
| `_gemm_afp8wfp8_kernel_BLOCK_SIZE_M_128_BLOCK_SIZE_N_128_BLOCK_SIZE_K_256_GROUP_SIZE_M_1_A_` | 3.0 | 0.081 | 27.0 | dense_gemm |
| `_mxfp8_quant_kernel` | 15.0 | 0.080 | 5.3 | misc |
| `_gemm_afp8wfp8_kernel_BLOCK_SIZE_M_64_BLOCK_SIZE_N_64_BLOCK_SIZE_K_256_GROUP_SIZE_M_1_A_SC` | 3.0 | 0.073 | 24.4 | dense_gemm |
| `_gemm_afp8wfp8_kernel_BLOCK_SIZE_M_128_BLOCK_SIZE_N_128_BLOCK_SIZE_K_128_GROUP_SIZE_M_1_A_` | 3.0 | 0.060 | 20.0 | dense_gemm |
| `_gemm_afp8wfp8_kernel_BLOCK_SIZE_M_16_BLOCK_SIZE_N_32_BLOCK_SIZE_K_256_GROUP_SIZE_M_1_A_SC` | 3.0 | 0.049 | 16.4 | dense_gemm |
| `_gemm_afp8wfp8_kernel_BLOCK_SIZE_M_64_BLOCK_SIZE_N_64_BLOCK_SIZE_K_256_GROUP_SIZE_M_1_A_SC` | 3.0 | 0.039 | 13.1 | dense_gemm |
| `_ZN5aiter24add_rmsnorm_quant_kernelIDF16bDF16bLi256ELi24ELb0ELb0ELb1ELi1ELb0EEEvPT0_PT_PfS` | 7.0 | 0.036 | 5.2 | norm_rope_elem |
| `_hc_mix_reduce_sinkhorn_vec_kernel` | 6.0 | 0.036 | 6.0 | misc |
| `_ZN5aiter15mhc_post_kernelIDF16bLi4ELi4ELi1024ELb0EEEvPT_S2_S2_PfS3_iiiii` | 6.0 | 0.035 | 5.8 | misc |
| `apply_rotary_emb_flat_kernel` | 6.0 | 0.033 | 5.1 | norm_rope_elem |
| `_mhc_combine_kernel` | 6.0 | 0.031 | 5.2 | misc |
| `_ZN2at6native32elementwise_kernel_manual_unrollILi128ELi4EZNS0_15gpu_kernel_implINS0_12_GL` | 3.0 | 0.027 | 8.9 | norm_rope_elem |
| `_ZN5aiter22opus_moe_sorting_entryINS_30MoeSortingMultiPhaseKernel_P23INS_19MoeSortingProbl` | 3.0 | 0.026 | 8.7 | moe_router |
| `_ZN2at6native24vectorized_gather_kernelILi16ElEEvPcS2_PT0_illllb` | 5.0 | 0.026 | 5.2 | misc |
| `_gemm_afp8wfp8_kernel_BLOCK_SIZE_M_32_BLOCK_SIZE_N_32_BLOCK_SIZE_K_512_GROUP_SIZE_M_1_A_SC` | 3.0 | 0.025 | 8.4 | dense_gemm |

### VERIFY: 20 steps, bs median 38.0 (36-38), GPU span/step 33.507411000000005, kernel ms/step 33.64
| bucket | ms/step | torch ref (VERIFY bs 26) |
|---|---|---|
| dense_gemm | 8.93 | 8.51 |
| misc | 7.35 |  |
| allreduce | 6.95 | 6.08 |
| moe_mxfp4 | 6.83 | 12.66 |
| norm_rope_elem | 2.94 | 1.8 |
| moe_router | 0.59 |  |
| attn_other | 0.04 |  |
| _total | 33.64 | 42.62 |

| kernel | calls/step | ms/step | median us | bucket |
|---|---|---|---|---|
| `mfma_moe1_silu_mul_afp8_wfp4_fp8_t64x256x256_pm1_fp8q_sort_async_gui_v2out_v33` | 40.0 | 6.830 | 168.9 | moe_mxfp4 |
| `_Z23ncclDevKernel_Generic_124ncclDevKernelArgsStorageILm4096EE` | 45.0 | 4.762 | 109.8 | allreduce |
| `gemm2_a4w4_port_hmax8192_imax2304_bm64_bn256_bk128_nt_atomic_a8_bhoist_apf_spart4x2_bf16ld` | 40.0 | 3.532 | 87.3 | dense_gemm |
| `_sparse_mla_BLOCK_M_32_BLOCK_K_64_HEAD_SIZE_512_SPLIT_K_0_MAIN_FMT_FP8_DSV4_MLA_ROPE_SEPAR` | 40.0 | 2.771 | 71.6 | misc |
| `_ZN5aiter13allgather_vecIDF16bLi4EEEvPNS_8RankDataENS_11RankSignalsEPNS_6SignalEPT_ii` | 40.0 | 2.189 | 51.0 | allreduce |
| `_hc_boundary_partial_kernel` | 80.0 | 1.155 | 14.5 | misc |
| `_gemm_afp8wfp8_kernel_BLOCK_SIZE_M_128_BLOCK_SIZE_N_128_BLOCK_SIZE_K_256_GROUP_SIZE_M_1_A_` | 40.0 | 1.112 | 27.7 | dense_gemm |
| `_gemm_afp8wfp8_kernel_BLOCK_SIZE_M_64_BLOCK_SIZE_N_64_BLOCK_SIZE_K_256_GROUP_SIZE_M_1_A_SC` | 40.0 | 1.001 | 24.9 | dense_gemm |
| `_gemm_afp8wfp8_kernel_BLOCK_SIZE_M_128_BLOCK_SIZE_N_128_BLOCK_SIZE_K_128_GROUP_SIZE_M_1_A_` | 40.0 | 0.829 | 20.6 | dense_gemm |
| `bmm_a8w8_mxscale_t128x64x128_w2x2_nb4_sk1_xcd_b8_s32_32x32` | 40.0 | 0.662 | 16.4 | misc |
| `_rmsnorm_sinkhorn_kernel` | 80.0 | 0.652 | 8.1 | norm_rope_elem |
| `pa_mqa_logits_fp4_rowgroup_kernel_0` | 8.0 | 0.636 | 68.2 | misc |
| `_gemm_afp8wfp8_kernel_BLOCK_SIZE_M_64_BLOCK_SIZE_N_64_BLOCK_SIZE_K_512_GROUP_SIZE_M_1_A_SC` | 40.0 | 0.546 | 13.6 | dense_gemm |
| `_gemm_afp8wfp8_kernel_BLOCK_SIZE_M_64_BLOCK_SIZE_N_64_BLOCK_SIZE_K_256_GROUP_SIZE_M_1_A_SC` | 40.0 | 0.536 | 13.3 | dense_gemm |
| `hgemm_bf16_t64x96x64x4_kst4_w2x2x1_gm0_bias0_lnt_pft_0` | 40.0 | 0.529 | 13.2 | dense_gemm |
| `_ZN5aiter22opus_moe_sorting_entryINS_30MoeSortingMultiPhaseKernel_P23INS_19MoeSortingProbl` | 40.0 | 0.391 | 9.7 | moe_router |
| `_ZN6sglang11topk_mode_116topk_main_kernelILb0ELi2ELNS0_8TopKModeE2EEEvNS0_15TopKPagedParam` | 4.0 | 0.382 | 78.9 | misc |
| `_ZN2at6native32elementwise_kernel_manual_unrollILi128ELi4EZNS0_15gpu_kernel_implINS0_12_GL` | 40.0 | 0.369 | 9.2 | norm_rope_elem |
| `_ZN5aiter22topk_gating_kernel_optI12hip_bfloat16S1_Li384ELb1ELi0EEEvPKT_PKT0_PfPimiifiiPKi` | 40.0 | 0.312 | 7.8 | misc |
| `Cijk_Alik_Bljk_BBS_BH_Bias_HA_S_SAV_UserArgs_MT256x240x64_MI16x16x1_SN_LDSB0_AFC0_AG0_AGGS` | 1.0 | 0.288 | 289.2 | dense_gemm |
| `_ZN5aiter31inverse_rope_group_quant_kernelIDF16bDF16bLi512ELi64ELi32ELi8ELi2ELNS_11ScaleLa` | 40.0 | 0.281 | 7.0 | norm_rope_elem |
| `_ZN6sglang26fused_k_norm_rope_flashmlaI14__hip_bfloat16Ll512ELl64ElLi8ELNS_11deepseek_v48K` | 40.0 | 0.247 | 6.1 | norm_rope_elem |
| `_ZN2at6native32elementwise_kernel_manual_unrollILi128ELi8EZNS0_22gpu_kernel_impl_nocastIZZ` | 40.0 | 0.242 | 6.0 | norm_rope_elem |
| `__amd_rocclr_copyBuffer` | 45.0 | 0.237 | 5.2 | norm_rope_elem |
| `_mxfp8_quant_kernel` | 42.0 | 0.235 | 5.5 | misc |

## pid 31328 tp_rank None: window 769 ms, 34420 dispatches, unattributed 0 (0.0 ms), other 1560 (11.4 ms), causality violations 0
### DRAFT: 20 steps, bs median 36.0 (34-38), GPU span/step 2.667195, kernel ms/step 2.68
| bucket | ms/step | torch ref (VERIFY bs 26) |
|---|---|---|
| dense_gemm | 0.86 |  |
| misc | 0.65 |  |
| allreduce | 0.50 |  |
| norm_rope_elem | 0.38 |  |
| moe_mxfp4 | 0.26 |  |
| moe_router | 0.04 |  |
| _total | 2.68 | 2.41 |

| kernel | calls/step | ms/step | median us | bucket |
|---|---|---|---|---|
| `_Z23ncclDevKernel_Generic_124ncclDevKernelArgsStorageILm4096EE` | 3.0 | 0.334 | 117.4 | allreduce |
| `Cijk_Alik_Bljk_BBS_BH_Bias_HA_S_SAV_UserArgs_MT256x208x64_MI16x16x1_SN_LDSB1_AFC0_AG0_AGGS` | 1.0 | 0.270 | 269.7 | dense_gemm |
| `mfma_moe1_silu_mul_afp8_wfp4_bf16_t32x128x256_pm1_async_gui_v33` | 3.0 | 0.173 | 47.8 | moe_mxfp4 |
| `_ZN5aiter13allgather_vecIDF16bLi4EEEvPNS_8RankDataENS_11RankSignalsEPNS_6SignalEPT_ii` | 3.0 | 0.162 | 49.8 | allreduce |
| `_batched_gemm_bf16_fp8_grid_kernel` | 3.0 | 0.126 | 41.7 | dense_gemm |
| `_markov_sample_partial_kernel` | 5.0 | 0.124 | 24.8 | misc |
| `Cijk_Alik_Bljk_BBS_BH_Bias_HA_S_SAV_UserArgs_MT256x48x64_MI16x16x1_SN_LDSB0_AFC0_AG1_AGGSU` | 5.0 | 0.097 | 18.6 | dense_gemm |
| `_hc_mix_stats_partial_kernel` | 6.0 | 0.096 | 15.9 | misc |
| `_sparse_mla_BLOCK_M_32_BLOCK_K_64_HEAD_SIZE_512_SPLIT_K_0_MAIN_FMT_FP8_DSV4_MLA_ROPE_SEPAR` | 3.0 | 0.083 | 27.7 | misc |
| `_mxfp8_quant_kernel` | 15.0 | 0.083 | 5.4 | misc |
| `mfma_moe2_afp8_wfp4_bf16_cshuffle_t32x128x256_vscale_fix3_fp4opt_v1_pm1_abuffer` | 3.0 | 0.082 | 22.3 | moe_mxfp4 |
| `_gemm_afp8wfp8_kernel_BLOCK_SIZE_M_128_BLOCK_SIZE_N_128_BLOCK_SIZE_K_256_GROUP_SIZE_M_1_A_` | 3.0 | 0.081 | 27.0 | dense_gemm |
| `_gemm_afp8wfp8_kernel_BLOCK_SIZE_M_64_BLOCK_SIZE_N_64_BLOCK_SIZE_K_256_GROUP_SIZE_M_1_A_SC` | 3.0 | 0.073 | 24.2 | dense_gemm |
| `_gemm_afp8wfp8_kernel_BLOCK_SIZE_M_128_BLOCK_SIZE_N_128_BLOCK_SIZE_K_128_GROUP_SIZE_M_1_A_` | 3.0 | 0.060 | 19.9 | dense_gemm |
| `_gemm_afp8wfp8_kernel_BLOCK_SIZE_M_16_BLOCK_SIZE_N_32_BLOCK_SIZE_K_256_GROUP_SIZE_M_1_A_SC` | 3.0 | 0.049 | 16.3 | dense_gemm |
| `_gemm_afp8wfp8_kernel_BLOCK_SIZE_M_64_BLOCK_SIZE_N_64_BLOCK_SIZE_K_256_GROUP_SIZE_M_1_A_SC` | 3.0 | 0.039 | 13.0 | dense_gemm |
| `_ZN5aiter24add_rmsnorm_quant_kernelIDF16bDF16bLi256ELi24ELb0ELb0ELb1ELi1ELb0EEEvPT0_PT_PfS` | 7.0 | 0.038 | 5.4 | norm_rope_elem |
| `_hc_mix_reduce_sinkhorn_vec_kernel` | 6.0 | 0.037 | 6.0 | misc |
| `_ZN5aiter15mhc_post_kernelIDF16bLi4ELi4ELi1024ELb0EEEvPT_S2_S2_PfS3_iiiii` | 6.0 | 0.035 | 5.8 | misc |
| `apply_rotary_emb_flat_kernel` | 6.0 | 0.032 | 5.2 | norm_rope_elem |
| `_mhc_combine_kernel` | 6.0 | 0.031 | 5.2 | misc |
| `_ZN2at6native24vectorized_gather_kernelILi16ElEEvPcS2_PT0_illllb` | 5.0 | 0.026 | 5.1 | misc |
| `hgemm_bf16_t32x64x128x4_kst4_w2x2x1_gm0_bias0_lnt_pft_0` | 3.0 | 0.026 | 8.6 | dense_gemm |
| `_gemm_afp8wfp8_kernel_BLOCK_SIZE_M_32_BLOCK_SIZE_N_32_BLOCK_SIZE_K_512_GROUP_SIZE_M_1_A_SC` | 3.0 | 0.025 | 8.3 | dense_gemm |
| `__amd_rocclr_copyBuffer` | 5.0 | 0.025 | 5.2 | norm_rope_elem |

### VERIFY: 20 steps, bs median 36.0 (34-38), GPU span/step 33.528281, kernel ms/step 33.64
| bucket | ms/step | torch ref (VERIFY bs 26) |
|---|---|---|
| dense_gemm | 9.08 | 8.51 |
| misc | 7.36 |  |
| moe_mxfp4 | 7.00 | 12.66 |
| allreduce | 6.55 | 6.08 |
| norm_rope_elem | 3.00 | 1.8 |
| moe_router | 0.60 |  |
| attn_other | 0.04 |  |
| _total | 33.64 | 42.62 |

| kernel | calls/step | ms/step | median us | bucket |
|---|---|---|---|---|
| `mfma_moe1_silu_mul_afp8_wfp4_fp8_t64x256x256_pm1_fp8q_sort_async_gui_v2out_v33` | 40.0 | 6.997 | 173.0 | moe_mxfp4 |
| `_Z23ncclDevKernel_Generic_124ncclDevKernelArgsStorageILm4096EE` | 45.0 | 4.353 | 93.9 | allreduce |
| `gemm2_a4w4_port_hmax8192_imax2304_bm64_bn256_bk128_nt_atomic_a8_bhoist_apf_spart4x2_bf16ld` | 40.0 | 3.650 | 90.0 | dense_gemm |
| `_sparse_mla_BLOCK_M_32_BLOCK_K_64_HEAD_SIZE_512_SPLIT_K_0_MAIN_FMT_FP8_DSV4_MLA_ROPE_SEPAR` | 40.0 | 2.770 | 71.6 | misc |
| `_ZN5aiter13allgather_vecIDF16bLi4EEEvPNS_8RankDataENS_11RankSignalsEPNS_6SignalEPT_ii` | 40.0 | 2.200 | 54.2 | allreduce |
| `_hc_boundary_partial_kernel` | 80.0 | 1.165 | 14.6 | misc |
| `_gemm_afp8wfp8_kernel_BLOCK_SIZE_M_128_BLOCK_SIZE_N_128_BLOCK_SIZE_K_256_GROUP_SIZE_M_1_A_` | 40.0 | 1.116 | 27.8 | dense_gemm |
| `_gemm_afp8wfp8_kernel_BLOCK_SIZE_M_64_BLOCK_SIZE_N_64_BLOCK_SIZE_K_256_GROUP_SIZE_M_1_A_SC` | 40.0 | 1.008 | 25.0 | dense_gemm |
| `_gemm_afp8wfp8_kernel_BLOCK_SIZE_M_128_BLOCK_SIZE_N_128_BLOCK_SIZE_K_128_GROUP_SIZE_M_1_A_` | 40.0 | 0.829 | 20.6 | dense_gemm |
| `bmm_a8w8_mxscale_t128x64x128_w2x2_nb4_sk1_xcd_b8_s32_32x32` | 40.0 | 0.667 | 16.5 | misc |
| `_rmsnorm_sinkhorn_kernel` | 80.0 | 0.655 | 8.2 | norm_rope_elem |
| `pa_mqa_logits_fp4_rowgroup_kernel_0` | 8.0 | 0.628 | 66.1 | misc |
| `_gemm_afp8wfp8_kernel_BLOCK_SIZE_M_64_BLOCK_SIZE_N_64_BLOCK_SIZE_K_512_GROUP_SIZE_M_1_A_SC` | 40.0 | 0.552 | 13.7 | dense_gemm |
| `hgemm_bf16_t64x96x64x4_kst4_w2x2x1_gm0_bias0_lnt_pft_0` | 40.0 | 0.543 | 13.4 | dense_gemm |
| `_gemm_afp8wfp8_kernel_BLOCK_SIZE_M_64_BLOCK_SIZE_N_64_BLOCK_SIZE_K_256_GROUP_SIZE_M_1_A_SC` | 40.0 | 0.541 | 13.4 | dense_gemm |
| `_ZN5aiter22opus_moe_sorting_entryINS_30MoeSortingMultiPhaseKernel_P23INS_19MoeSortingProbl` | 40.0 | 0.399 | 9.9 | moe_router |
| `_ZN2at6native32elementwise_kernel_manual_unrollILi128ELi4EZNS0_15gpu_kernel_implINS0_12_GL` | 40.0 | 0.371 | 9.2 | norm_rope_elem |
| `_ZN6sglang11topk_mode_116topk_main_kernelILb0ELi2ELNS0_8TopKModeE2EEEvNS0_15TopKPagedParam` | 4.0 | 0.362 | 77.8 | misc |
| `_ZN5aiter22topk_gating_kernel_optI12hip_bfloat16S1_Li384ELb1ELi0EEEvPKT_PKT0_PfPimiifiiPKi` | 40.0 | 0.319 | 7.8 | misc |
| `Cijk_Alik_Bljk_BBS_BH_Bias_HA_S_SAV_UserArgs_MT256x240x64_MI16x16x1_SN_LDSB0_AFC0_AG0_AGGS` | 1.0 | 0.284 | 283.9 | dense_gemm |
| `_ZN5aiter31inverse_rope_group_quant_kernelIDF16bDF16bLi512ELi64ELi32ELi8ELi2ELNS_11ScaleLa` | 40.0 | 0.281 | 7.0 | norm_rope_elem |
| `_ZN6sglang26fused_k_norm_rope_flashmlaI14__hip_bfloat16Ll512ELl64ElLi8ELNS_11deepseek_v48K` | 40.0 | 0.250 | 6.1 | norm_rope_elem |
| `_ZN2at6native32elementwise_kernel_manual_unrollILi128ELi8EZNS0_22gpu_kernel_impl_nocastIZZ` | 40.0 | 0.248 | 6.1 | norm_rope_elem |
| `__amd_rocclr_copyBuffer` | 45.0 | 0.243 | 5.3 | norm_rope_elem |
| `_mxfp8_quant_kernel` | 42.0 | 0.239 | 5.6 | misc |

## pid 31329 tp_rank None: window 769 ms, 34415 dispatches, unattributed 0 (0.0 ms), other 1555 (11.0 ms), causality violations 0
### DRAFT: 20 steps, bs median 36.0 (35-37), GPU span/step 2.660215, kernel ms/step 2.68
| bucket | ms/step | torch ref (VERIFY bs 26) |
|---|---|---|
| dense_gemm | 0.86 |  |
| misc | 0.65 |  |
| allreduce | 0.44 |  |
| norm_rope_elem | 0.38 |  |
| moe_mxfp4 | 0.32 |  |
| moe_router | 0.04 |  |
| _total | 2.68 | 2.41 |

| kernel | calls/step | ms/step | median us | bucket |
|---|---|---|---|---|
| `Cijk_Alik_Bljk_BBS_BH_Bias_HA_S_SAV_UserArgs_MT256x208x64_MI16x16x1_SN_LDSB1_AFC0_AG0_AGGS` | 1.0 | 0.271 | 268.7 | dense_gemm |
| `_Z23ncclDevKernel_Generic_124ncclDevKernelArgsStorageILm4096EE` | 3.0 | 0.255 | 74.5 | allreduce |
| `mfma_moe1_silu_mul_afp8_wfp4_bf16_t32x128x256_pm1_async_gui_v33` | 3.0 | 0.217 | 67.1 | moe_mxfp4 |
| `_ZN5aiter13allgather_vecIDF16bLi4EEEvPNS_8RankDataENS_11RankSignalsEPNS_6SignalEPT_ii` | 3.0 | 0.183 | 53.5 | allreduce |
| `_batched_gemm_bf16_fp8_grid_kernel` | 3.0 | 0.126 | 41.8 | dense_gemm |
| `_markov_sample_partial_kernel` | 5.0 | 0.125 | 24.9 | misc |
| `mfma_moe2_afp8_wfp4_bf16_cshuffle_t32x128x256_vscale_fix3_fp4opt_v1_pm1_abuffer` | 3.0 | 0.102 | 33.3 | moe_mxfp4 |
| `Cijk_Alik_Bljk_BBS_BH_Bias_HA_S_SAV_UserArgs_MT256x48x64_MI16x16x1_SN_LDSB0_AFC0_AG1_AGGSU` | 5.0 | 0.096 | 18.6 | dense_gemm |
| `_hc_mix_stats_partial_kernel` | 6.0 | 0.095 | 15.8 | misc |
| `_sparse_mla_BLOCK_M_32_BLOCK_K_64_HEAD_SIZE_512_SPLIT_K_0_MAIN_FMT_FP8_DSV4_MLA_ROPE_SEPAR` | 3.0 | 0.084 | 27.7 | misc |
| `_mxfp8_quant_kernel` | 15.0 | 0.082 | 5.4 | misc |
| `_gemm_afp8wfp8_kernel_BLOCK_SIZE_M_128_BLOCK_SIZE_N_128_BLOCK_SIZE_K_256_GROUP_SIZE_M_1_A_` | 3.0 | 0.081 | 26.8 | dense_gemm |
| `_gemm_afp8wfp8_kernel_BLOCK_SIZE_M_64_BLOCK_SIZE_N_64_BLOCK_SIZE_K_256_GROUP_SIZE_M_1_A_SC` | 3.0 | 0.073 | 24.2 | dense_gemm |
| `_gemm_afp8wfp8_kernel_BLOCK_SIZE_M_128_BLOCK_SIZE_N_128_BLOCK_SIZE_K_128_GROUP_SIZE_M_1_A_` | 3.0 | 0.060 | 19.7 | dense_gemm |
| `_gemm_afp8wfp8_kernel_BLOCK_SIZE_M_16_BLOCK_SIZE_N_32_BLOCK_SIZE_K_256_GROUP_SIZE_M_1_A_SC` | 3.0 | 0.049 | 16.1 | dense_gemm |
| `_gemm_afp8wfp8_kernel_BLOCK_SIZE_M_64_BLOCK_SIZE_N_64_BLOCK_SIZE_K_256_GROUP_SIZE_M_1_A_SC` | 3.0 | 0.039 | 13.0 | dense_gemm |
| `_ZN5aiter24add_rmsnorm_quant_kernelIDF16bDF16bLi256ELi24ELb0ELb0ELb1ELi1ELb0EEEvPT0_PT_PfS` | 7.0 | 0.038 | 5.4 | norm_rope_elem |
| `_hc_mix_reduce_sinkhorn_vec_kernel` | 6.0 | 0.037 | 6.0 | misc |
| `_ZN5aiter15mhc_post_kernelIDF16bLi4ELi4ELi1024ELb0EEEvPT_S2_S2_PfS3_iiiii` | 6.0 | 0.036 | 6.0 | misc |
| `apply_rotary_emb_flat_kernel` | 6.0 | 0.032 | 5.2 | norm_rope_elem |
| `_mhc_combine_kernel` | 6.0 | 0.031 | 5.2 | misc |
| `_ZN2at6native32elementwise_kernel_manual_unrollILi128ELi4EZNS0_15gpu_kernel_implINS0_12_GL` | 3.0 | 0.027 | 9.0 | norm_rope_elem |
| `_ZN2at6native24vectorized_gather_kernelILi16ElEEvPcS2_PT0_illllb` | 5.0 | 0.026 | 5.1 | misc |
| `hgemm_bf16_t32x64x128x4_kst4_w2x2x1_gm0_bias0_lnt_pft_0` | 3.0 | 0.025 | 8.2 | dense_gemm |
| `_ZN5aiter22opus_moe_sorting_entryINS_30MoeSortingMultiPhaseKernel_P23INS_19MoeSortingProbl` | 3.0 | 0.025 | 8.3 | moe_router |

### VERIFY: 20 steps, bs median 36.0 (35-37), GPU span/step 33.544741, kernel ms/step 33.65
| bucket | ms/step | torch ref (VERIFY bs 26) |
|---|---|---|
| dense_gemm | 9.03 | 8.51 |
| misc | 7.34 |  |
| moe_mxfp4 | 6.88 | 12.66 |
| allreduce | 6.82 | 6.08 |
| norm_rope_elem | 2.95 | 1.8 |
| moe_router | 0.59 |  |
| attn_other | 0.04 |  |
| _total | 33.65 | 42.62 |

| kernel | calls/step | ms/step | median us | bucket |
|---|---|---|---|---|
| `mfma_moe1_silu_mul_afp8_wfp4_fp8_t64x256x256_pm1_fp8q_sort_async_gui_v2out_v33` | 40.0 | 6.877 | 169.6 | moe_mxfp4 |
| `_Z23ncclDevKernel_Generic_124ncclDevKernelArgsStorageILm4096EE` | 45.0 | 4.550 | 101.8 | allreduce |
| `gemm2_a4w4_port_hmax8192_imax2304_bm64_bn256_bk128_nt_atomic_a8_bhoist_apf_spart4x2_bf16ld` | 40.0 | 3.619 | 89.3 | dense_gemm |
| `_sparse_mla_BLOCK_M_32_BLOCK_K_64_HEAD_SIZE_512_SPLIT_K_0_MAIN_FMT_FP8_DSV4_MLA_ROPE_SEPAR` | 40.0 | 2.779 | 71.8 | misc |
| `_ZN5aiter13allgather_vecIDF16bLi4EEEvPNS_8RankDataENS_11RankSignalsEPNS_6SignalEPT_ii` | 40.0 | 2.267 | 54.7 | allreduce |
| `_hc_boundary_partial_kernel` | 80.0 | 1.155 | 14.5 | misc |
| `_gemm_afp8wfp8_kernel_BLOCK_SIZE_M_128_BLOCK_SIZE_N_128_BLOCK_SIZE_K_256_GROUP_SIZE_M_1_A_` | 40.0 | 1.118 | 27.9 | dense_gemm |
| `_gemm_afp8wfp8_kernel_BLOCK_SIZE_M_64_BLOCK_SIZE_N_64_BLOCK_SIZE_K_256_GROUP_SIZE_M_1_A_SC` | 40.0 | 1.002 | 25.0 | dense_gemm |
| `_gemm_afp8wfp8_kernel_BLOCK_SIZE_M_128_BLOCK_SIZE_N_128_BLOCK_SIZE_K_128_GROUP_SIZE_M_1_A_` | 40.0 | 0.832 | 20.7 | dense_gemm |
| `bmm_a8w8_mxscale_t128x64x128_w2x2_nb4_sk1_xcd_b8_s32_32x32` | 40.0 | 0.667 | 16.6 | misc |
| `_rmsnorm_sinkhorn_kernel` | 80.0 | 0.654 | 8.2 | norm_rope_elem |
| `pa_mqa_logits_fp4_rowgroup_kernel_0` | 8.0 | 0.642 | 67.1 | misc |
| `_gemm_afp8wfp8_kernel_BLOCK_SIZE_M_64_BLOCK_SIZE_N_64_BLOCK_SIZE_K_512_GROUP_SIZE_M_1_A_SC` | 40.0 | 0.549 | 13.7 | dense_gemm |
| `_gemm_afp8wfp8_kernel_BLOCK_SIZE_M_64_BLOCK_SIZE_N_64_BLOCK_SIZE_K_256_GROUP_SIZE_M_1_A_SC` | 40.0 | 0.539 | 13.4 | dense_gemm |
| `hgemm_bf16_t64x96x64x4_kst4_w2x2x1_gm0_bias0_lnt_pft_0` | 40.0 | 0.532 | 13.2 | dense_gemm |
| `_ZN5aiter22opus_moe_sorting_entryINS_30MoeSortingMultiPhaseKernel_P23INS_19MoeSortingProbl` | 40.0 | 0.392 | 9.8 | moe_router |
| `_ZN2at6native32elementwise_kernel_manual_unrollILi128ELi4EZNS0_15gpu_kernel_implINS0_12_GL` | 40.0 | 0.371 | 9.2 | norm_rope_elem |
| `_ZN6sglang11topk_mode_116topk_main_kernelILb0ELi2ELNS0_8TopKModeE2EEEvNS0_15TopKPagedParam` | 4.0 | 0.348 | 73.4 | misc |
| `_ZN5aiter22topk_gating_kernel_optI12hip_bfloat16S1_Li384ELb1ELi0EEEvPKT_PKT0_PfPimiifiiPKi` | 40.0 | 0.318 | 7.9 | misc |
| `Cijk_Alik_Bljk_BBS_BH_Bias_HA_S_SAV_UserArgs_MT256x240x64_MI16x16x1_SN_LDSB0_AFC0_AG0_AGGS` | 1.0 | 0.284 | 283.9 | dense_gemm |
| `_ZN5aiter31inverse_rope_group_quant_kernelIDF16bDF16bLi512ELi64ELi32ELi8ELi2ELNS_11ScaleLa` | 40.0 | 0.280 | 7.0 | norm_rope_elem |
| `_ZN6sglang26fused_k_norm_rope_flashmlaI14__hip_bfloat16Ll512ELl64ElLi8ELNS_11deepseek_v48K` | 40.0 | 0.247 | 6.1 | norm_rope_elem |
| `_ZN2at6native32elementwise_kernel_manual_unrollILi128ELi8EZNS0_22gpu_kernel_impl_nocastIZZ` | 40.0 | 0.237 | 5.9 | norm_rope_elem |
| `__amd_rocclr_copyBuffer` | 45.0 | 0.235 | 5.2 | norm_rope_elem |
| `_mxfp8_quant_kernel` | 42.0 | 0.233 | 5.5 | misc |

