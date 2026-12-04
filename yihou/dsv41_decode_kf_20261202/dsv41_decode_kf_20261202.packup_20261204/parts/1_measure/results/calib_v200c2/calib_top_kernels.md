
## VERIFY (calib v200c2, D bs~37/rank, mean of 4 ranks)

| kernel | calls/step | ms/step | share | median us |
|---|---|---|---|---|
| `mfma_moe1_silu_mul_afp8_wfp4_fp8_t64x256x256_pm1_fp8q_sort_async_gui_v2out_v33` | 40 | 6.917 | 20.7% | 170.8 |
| `_Z23ncclDevKernel_Generic_124ncclDevKernelArgsStorageILm4096EE` | 45 | 4.469 | 13.4% | 98.5 |
| `gemm2_a4w4_port_hmax8192_imax2304_bm64_bn256_bk128_nt_atomic_a8_bhoist_apf_spart4x2_bf16lds_v2_biasa` | 40 | 3.622 | 10.8% | 89.7 |
| `_sparse_mla_BLOCK_M_32_BLOCK_K_64_HEAD_SIZE_512_SPLIT_K_0_MAIN_FMT_FP8_DSV4_MLA_ROPE_SEPARATE_0` | 40 | 2.773 | 8.3% | 71.7 |
| `_ZN5aiter13allgather_vecIDF16bLi4EEEvPNS_8RankDataENS_11RankSignalsEPNS_6SignalEPT_ii` | 40 | 2.325 | 6.9% | 55.5 |
| `_hc_boundary_partial_kernel` | 80 | 1.158 | 3.5% | 14.5 |
| `_gemm_afp8wfp8_kernel_BLOCK_SIZE_M_128_BLOCK_SIZE_N_128_BLOCK_SIZE_K_256_GROUP_SIZE_M_1_A_SCALE_K_GR` | 40 | 1.115 | 3.3% | 27.8 |
| `_gemm_afp8wfp8_kernel_BLOCK_SIZE_M_64_BLOCK_SIZE_N_64_BLOCK_SIZE_K_256_GROUP_SIZE_M_1_A_SCALE_K_GROU` | 40 | 1.003 | 3.0% | 25.0 |
| `_gemm_afp8wfp8_kernel_BLOCK_SIZE_M_128_BLOCK_SIZE_N_128_BLOCK_SIZE_K_128_GROUP_SIZE_M_1_A_SCALE_K_GR` | 40 | 0.830 | 2.5% | 20.7 |
| `bmm_a8w8_mxscale_t128x64x128_w2x2_nb4_sk1_xcd_b8_s32_32x32` | 40 | 0.665 | 2.0% | 16.5 |
| `_rmsnorm_sinkhorn_kernel` | 80 | 0.655 | 2.0% | 8.2 |
| `pa_mqa_logits_fp4_rowgroup_kernel_0` | 8 | 0.621 | 1.9% | 65.9 |
| `_gemm_afp8wfp8_kernel_BLOCK_SIZE_M_64_BLOCK_SIZE_N_64_BLOCK_SIZE_K_512_GROUP_SIZE_M_1_A_SCALE_K_GROU` | 40 | 0.548 | 1.6% | 13.7 |
| `_gemm_afp8wfp8_kernel_BLOCK_SIZE_M_64_BLOCK_SIZE_N_64_BLOCK_SIZE_K_256_GROUP_SIZE_M_1_A_SCALE_K_GROU` | 40 | 0.538 | 1.6% | 13.3 |
| `hgemm_bf16_t64x96x64x4_kst4_w2x2x1_gm0_bias0_lnt_pft_0` | 40 | 0.535 | 1.6% | 13.3 |
| `_ZN5aiter22opus_moe_sorting_entryINS_30MoeSortingMultiPhaseKernel_P23INS_19MoeSortingProblemMpIifhLi` | 40 | 0.392 | 1.2% | 9.8 |
| `_ZN2at6native32elementwise_kernel_manual_unrollILi128ELi4EZNS0_15gpu_kernel_implINS0_12_GLOBAL__N_11` | 40 | 0.372 | 1.1% | 9.2 |
| `_ZN6sglang11topk_mode_116topk_main_kernelILb0ELi2ELNS0_8TopKModeE2EEEvNS0_15TopKPagedParamsE` | 4 | 0.346 | 1.0% | 73.2 |
| `_ZN5aiter22topk_gating_kernel_optI12hip_bfloat16S1_Li384ELb1ELi0EEEvPKT_PKT0_PfPimiifiiPKi` | 40 | 0.315 | 0.9% | 7.8 |
| `Cijk_Alik_Bljk_BBS_BH_Bias_HA_S_SAV_UserArgs_MT256x240x64_MI16x16x1_SN_LDSB0_AFC0_AG0_AGGSUA0_AGNTAB` | 1 | 0.285 | 0.9% | 285.4 |
| `_ZN5aiter31inverse_rope_group_quant_kernelIDF16bDF16bLi512ELi64ELi32ELi8ELi2ELNS_11ScaleLayoutE0ELNS` | 40 | 0.280 | 0.8% | 7.0 |
| `_ZN6sglang26fused_k_norm_rope_flashmlaI14__hip_bfloat16Ll512ELl64ElLi8ELNS_11deepseek_v48KVLayoutE0E` | 40 | 0.247 | 0.7% | 6.1 |
| `_ZN2at6native32elementwise_kernel_manual_unrollILi128ELi8EZNS0_22gpu_kernel_impl_nocastIZZZNS0_12_GL` | 40 | 0.241 | 0.7% | 6.0 |
| `__amd_rocclr_copyBuffer` | 45 | 0.237 | 0.7% | 5.2 |
| `_mxfp8_quant_kernel` | 42 | 0.235 | 0.7% | 5.5 |
| `_ZN5aiter37dynamic_per_group_scaled_quant_kernelIDF16bDB8_Li32ELi32ELb0ELi64ELb1ELb0ELi0ELb0ELb0ELb0` | 40 | 0.228 | 0.7% | 5.7 |
| `_gemm_afp8wfp8_reduce_kernel_BLOCK_SIZE_M_32_BLOCK_SIZE_N_32_ACTUAL_KSPLIT_2_MAX_KSPLIT_2_ADD_BIAS_0` | 40 | 0.214 | 0.6% | 5.3 |
| `_ZN2at6native29vectorized_elementwise_kernelILi8ENS0_15CUDAFunctor_addIN3c108BFloat16EEESt5arrayIPcL` | 40 | 0.214 | 0.6% | 5.3 |
| `_rmsnorm_fake_quant_fp8_kernel` | 40 | 0.210 | 0.6% | 5.2 |
| `_silu_and_mul_clamp_kernel` | 40 | 0.210 | 0.6% | 5.2 |
| `_ZN5aiter22opus_moe_sorting_entryINS_32MoeSortingMultiPhaseKernel_P0_v2INS_19MoeSortingProblemMpIifh` | 40 | 0.203 | 0.6% | 4.9 |
| `_ZN5aiter21mxfp4_moe_sort_kernelILi256ELi32ELi24ELi32EEEvPhS1_PKiS3_iiiii` | 40 | 0.199 | 0.6% | 4.9 |
| `_ZN12_GLOBAL__N_141elementwise_kernel_with_index_grid_strideIiZZZN2at6native15arange_cuda_outERKN3c1` | 40 | 0.194 | 0.6% | 4.8 |
| `_gemm_afp8wfp8_kernel_BLOCK_SIZE_M_128_BLOCK_SIZE_N_128_BLOCK_SIZE_K_128_GROUP_SIZE_M_1_A_SCALE_K_GR` | 2 | 0.145 | 0.4% | 72.3 |
| `_engram_gather_kernel` | 2 | 0.121 | 0.4% | 58.6 |
| `_candidate_block_scores_kernel` | 1 | 0.067 | 0.2% | 67.5 |
| `_gemm_afp8wfp8_kernel_BLOCK_SIZE_M_64_BLOCK_SIZE_N_64_BLOCK_SIZE_K_512_GROUP_SIZE_M_1_A_SCALE_K_GROU` | 8 | 0.063 | 0.2% | 7.9 |
| `hgemm_bf16_t32x32x64x9_kst4_w2x1x1_gm0_bias0_lnt_pft_0` | 8 | 0.048 | 0.1% | 6.0 |
| `_mask_indices_by_length_kernel` | 9 | 0.047 | 0.1% | 5.1 |
| `Cijk_Alik_Bljk_BSS_BH_Bias_S_HA_S_SAV_UserArgs_MT32x32x512_MI16x16x1_SN_LDSB1_AFC0_AG0_AGGSUA0_AGNTA` | 3 | 0.046 | 0.1% | 15.3 |

## DRAFT (calib v200c2, D bs~37/rank, mean of 4 ranks)

| kernel | calls/step | ms/step | share | median us |
|---|---|---|---|---|
| `_Z23ncclDevKernel_Generic_124ncclDevKernelArgsStorageILm4096EE` | 3 | 0.298 | 11.2% | 97.1 |
| `Cijk_Alik_Bljk_BBS_BH_Bias_HA_S_SAV_UserArgs_MT256x208x64_MI16x16x1_SN_LDSB1_AFC0_AG0_AGGSUA0_AGNTAB` | 1 | 0.274 | 10.3% | 273.3 |
| `mfma_moe1_silu_mul_afp8_wfp4_bf16_t32x128x256_pm1_async_gui_v33` | 3 | 0.191 | 7.2% | 59.6 |
| `_ZN5aiter13allgather_vecIDF16bLi4EEEvPNS_8RankDataENS_11RankSignalsEPNS_6SignalEPT_ii` | 3 | 0.185 | 7.0% | 51.0 |
| `_batched_gemm_bf16_fp8_grid_kernel` | 3 | 0.127 | 4.8% | 42.3 |
| `_markov_sample_partial_kernel` | 5 | 0.124 | 4.7% | 24.8 |
| `Cijk_Alik_Bljk_BBS_BH_Bias_HA_S_SAV_UserArgs_MT256x48x64_MI16x16x1_SN_LDSB0_AFC0_AG1_AGGSUA0_AGNTAB0` | 5 | 0.097 | 3.6% | 18.7 |
| `_hc_mix_stats_partial_kernel` | 6 | 0.096 | 3.6% | 15.9 |
| `mfma_moe2_afp8_wfp4_bf16_cshuffle_t32x128x256_vscale_fix3_fp4opt_v1_pm1_abuffer` | 3 | 0.091 | 3.4% | 28.3 |
| `_sparse_mla_BLOCK_M_32_BLOCK_K_64_HEAD_SIZE_512_SPLIT_K_0_MAIN_FMT_FP8_DSV4_MLA_ROPE_SEPARATE_0` | 3 | 0.084 | 3.1% | 27.8 |
| `_mxfp8_quant_kernel` | 15 | 0.081 | 3.1% | 5.4 |
| `_gemm_afp8wfp8_kernel_BLOCK_SIZE_M_128_BLOCK_SIZE_N_128_BLOCK_SIZE_K_256_GROUP_SIZE_M_1_A_SCALE_K_GR` | 3 | 0.081 | 3.0% | 26.9 |
| `_gemm_afp8wfp8_kernel_BLOCK_SIZE_M_64_BLOCK_SIZE_N_64_BLOCK_SIZE_K_256_GROUP_SIZE_M_1_A_SCALE_K_GROU` | 3 | 0.073 | 2.7% | 24.3 |
| `_gemm_afp8wfp8_kernel_BLOCK_SIZE_M_128_BLOCK_SIZE_N_128_BLOCK_SIZE_K_128_GROUP_SIZE_M_1_A_SCALE_K_GR` | 3 | 0.060 | 2.2% | 19.9 |
| `_gemm_afp8wfp8_kernel_BLOCK_SIZE_M_16_BLOCK_SIZE_N_32_BLOCK_SIZE_K_256_GROUP_SIZE_M_1_A_SCALE_K_GROU` | 3 | 0.049 | 1.8% | 16.3 |
| `_gemm_afp8wfp8_kernel_BLOCK_SIZE_M_64_BLOCK_SIZE_N_64_BLOCK_SIZE_K_256_GROUP_SIZE_M_1_A_SCALE_K_GROU` | 3 | 0.039 | 1.5% | 13.0 |
| `_ZN5aiter24add_rmsnorm_quant_kernelIDF16bDF16bLi256ELi24ELb0ELb0ELb1ELi1ELb0EEEvPT0_PT_PfS4_S4_S4_db` | 7 | 0.037 | 1.4% | 5.3 |
| `_hc_mix_reduce_sinkhorn_vec_kernel` | 6 | 0.037 | 1.4% | 6.0 |
| `_ZN5aiter15mhc_post_kernelIDF16bLi4ELi4ELi1024ELb0EEEvPT_S2_S2_PfS3_iiiii` | 6 | 0.035 | 1.3% | 5.9 |
| `apply_rotary_emb_flat_kernel` | 6 | 0.032 | 1.2% | 5.2 |
| `_mhc_combine_kernel` | 6 | 0.031 | 1.2% | 5.2 |
| `_ZN2at6native32elementwise_kernel_manual_unrollILi128ELi4EZNS0_15gpu_kernel_implINS0_12_GLOBAL__N_11` | 3 | 0.026 | 1.0% | 9.0 |
| `_ZN2at6native24vectorized_gather_kernelILi16ElEEvPcS2_PT0_illllb` | 5 | 0.026 | 1.0% | 5.1 |
| `hgemm_bf16_t32x64x128x4_kst4_w2x2x1_gm0_bias0_lnt_pft_0` | 3 | 0.025 | 0.9% | 8.4 |
| `_gemm_afp8wfp8_kernel_BLOCK_SIZE_M_32_BLOCK_SIZE_N_32_BLOCK_SIZE_K_512_GROUP_SIZE_M_1_A_SCALE_K_GROU` | 3 | 0.025 | 0.9% | 8.3 |
| `_ZN5aiter22opus_moe_sorting_entryINS_30MoeSortingMultiPhaseKernel_P23INS_19MoeSortingProblemMpIifhLi` | 3 | 0.025 | 0.9% | 8.3 |
| `__amd_rocclr_copyBuffer` | 5 | 0.025 | 0.9% | 5.1 |
| `_markov_sample_finish_kernel` | 5 | 0.024 | 0.9% | 4.7 |
| `_ZN2at6native29vectorized_elementwise_kernelILi4ENS0_11FillFunctorIiEESt5arrayIPcLm1EEEEviT0_T1_` | 4 | 0.018 | 0.7% | 4.6 |
| `_ZN2at6native32elementwise_kernel_manual_unrollILi128ELi8EZNS0_22gpu_kernel_impl_nocastIZZZNS0_12_GL` | 3 | 0.017 | 0.6% | 5.5 |
| `_page_table_from_req_to_token_kernel` | 1 | 0.017 | 0.6% | 16.5 |
| `_ZN5aiter37dynamic_per_group_scaled_quant_kernelIDF16bDB8_Li32ELi32ELb0ELi64ELb1ELb0ELi0ELb0ELb0ELb0` | 3 | 0.016 | 0.6% | 5.4 |
| `_ZN5aiter30fused_mx_quant_moe_sort_kernelIDF16bDB8_Li256ELi16EEEvPT0_PhPKT_PKiS9_PKfiiiiiiiiib` | 3 | 0.016 | 0.6% | 5.3 |
| `_gemm_afp8wfp8_reduce_kernel_BLOCK_SIZE_M_32_BLOCK_SIZE_N_32_ACTUAL_KSPLIT_2_MAX_KSPLIT_2_ADD_BIAS_0` | 3 | 0.016 | 0.6% | 5.3 |
| `_ZN2at6native29vectorized_elementwise_kernelILi8ENS0_15CUDAFunctor_addIN3c108BFloat16EEESt5arrayIPcL` | 3 | 0.016 | 0.6% | 5.2 |
| `_ZN2at6native32elementwise_kernel_manual_unrollILi128ELi8EZNS0_22gpu_kernel_impl_nocastIZZZNS0_23dir` | 2 | 0.016 | 0.6% | 7.8 |
| `_silu_and_mul_clamp_kernel` | 3 | 0.016 | 0.6% | 5.2 |
| `_ZN5aiter24add_rmsnorm_quant_kernelIDF16bDF16bLi256ELi8ELb0ELb0ELb1ELi1ELb0EEEvPT0_PT_PfS4_S4_S4_dbi` | 3 | 0.016 | 0.6% | 5.2 |
| `_ZN6sglang26fused_k_norm_rope_flashmlaI14__hip_bfloat16Ll512ELl64ElLi8ELNS_11deepseek_v48KVLayoutE0E` | 3 | 0.015 | 0.6% | 5.0 |
| `_ZN5aiter22opus_moe_sorting_entryINS_32MoeSortingMultiPhaseKernel_P0_v2INS_19MoeSortingProblemMpIifh` | 3 | 0.015 | 0.6% | 4.9 |
