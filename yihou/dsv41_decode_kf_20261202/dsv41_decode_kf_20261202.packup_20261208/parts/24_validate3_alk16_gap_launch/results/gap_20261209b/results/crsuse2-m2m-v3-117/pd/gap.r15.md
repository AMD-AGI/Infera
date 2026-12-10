# D-step gap attribution, bs 21-40 (gap_attrib.py)

us per DSPARK iteration (VERIFY t0 to next VERIFY t0, per D rank), matched over common batch sizes. Kernel times are summed per iteration (overlap double counts; see busy). Arithmetic only, no conclusion.

- arm on: /c/on; run /n/s16-gn15-2p1d4-stickyp2-mr1024-m085d084
- arm forces: /c/forces; run /n/s16-gs15-2p1d4-stickyp2-mr1024-m085d084
- arm overlay: /c/overlay; run /n/s16-gk15-2p1d4-stickyp2-mr1024-m085d084
- common bs: [26, 27, 28, 29, 30] (unmatched=False); iterations kept per arm {'on': 156, 'forces': 156, 'overlay': 156}; matched {'on': 136, 'forces': 90, 'overlay': 102}; mean bs {'on': '27.3', 'forces': '30.2', 'overlay': '27.9'}

## Ranks

| arm | pid | ranks | window ms | close | VERIFY bs min/med/max | iterations kept/all | wall us | kernel us | dispatches | unattributed | outside-iter | causality | missing sym |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| on | 31101 | {'gpu_id': 0} | 1242 | steps | 27/28.0/30 | 39/39 | 30326.0 | 30335.7 | 63013 | 0 | 1513 | 0 | 0 |
| on | 31102 | {'gpu_id': 1} | 1253 | steps | 26/27.5/29 | 39/39 | 31341.0 | 30382.7 | 63302 | 0 | 1525 | 0 | 0 |
| on | 31103 | {'gpu_id': 2} | 1248 | steps | 25/26.5/27 | 39/39 | 30512.7 | 30384.9 | 63386 | 0 | 1525 | 0 | 0 |
| on | 31104 | {'gpu_id': 3} | 1253 | steps | 24/26.0/30 | 39/39 | 31339.3 | 30415.0 | 63678 | 0 | 1525 | 0 | 0 |
| forces | 31101 | {'gpu_id': 0} | 1311 | steps | 29/30.0/32 | 39/39 | 32006.9 | 32117.0 | 64176 | 0 | 1546 | 0 | 0 |
| forces | 31102 | {'gpu_id': 1} | 1325 | steps | 26/27.0/30 | 39/39 | 32566.9 | 32303.0 | 64411 | 0 | 1558 | 0 | 0 |
| forces | 31103 | {'gpu_id': 2} | 1336 | steps | 29/32.0/33 | 39/39 | 33399.2 | 32396.6 | 64234 | 0 | 1558 | 0 | 0 |
| forces | 31104 | {'gpu_id': 3} | 1311 | steps | 28/33.0/34 | 39/39 | 32008.9 | 32095.2 | 64032 | 0 | 1558 | 0 | 0 |
| overlay | 30595 | {'gpu_id': 0} | 1196 | steps | 30/31.0/32 | 39/39 | 29256.2 | 29249.6 | 64550 | 0 | 1569 | 0 | 0 |
| overlay | 30596 | {'gpu_id': 1} | 1196 | steps | 24/26.0/28 | 39/39 | 29262.6 | 29264.8 | 64800 | 0 | 1569 | 0 | 0 |
| overlay | 30597 | {'gpu_id': 2} | 1203 | steps | 27/27.0/29 | 39/39 | 30088.5 | 29249.4 | 64758 | 0 | 1569 | 0 | 0 |
| overlay | 30598 | {'gpu_id': 3} | 1207 | steps | 25/28.0/28 | 39/39 | 29632.0 | 29245.9 | 64767 | 0 | 1569 | 0 | 0 |

## D log KPI (bin median step ms = running * accept / gen_tput; window = calib window_wall.txt +-5 s)

| arm | lines in bin | median ms | lines excl. window | median ms excl. window | D-log running in window by DP |
|---|---|---|---|---|---|
| on | 2702 | 30.67 | 2636 | 30.63 | {'0': [36, 34, 32, 29, 30, 27, 31, 34, 34, 30, 26, 26, 33, 31, 34, 31], '1': [32, 34, 30, 29, 25, 28, 30, 34, 33, 30, 29, 28, 30, 30, 34, 30], '2': [36, 34, 32, 28, 27, 25, 31, 31, 35, 29, 30, 28, 30, 30, 33, 28, 28], '3': [35, 29, 33, 31, 30, 27, 27, 28, 33, 31, 28, 28, 31, 32, 31, 31, 26]} |
| forces | 2866 | 28.85 | 2794 | 28.84 | {'0': [25, 28, 32, 28, 29, 30, 29, 31, 32, 32, 30, 29, 26, 24, 29, 27, 25, 26], '1': [26, 31, 32, 28, 27, 29, 31, 30, 28, 31, 31, 27, 30, 27, 27, 26, 24, 22], '2': [28, 25, 27, 27, 26, 30, 31, 32, 32, 29, 31, 29, 26, 30, 28, 27, 28, 29], '3': [32, 29, 26, 31, 26, 32, 34, 33, 31, 32, 30, 29, 28, 28, 28, 29, 28, 28]} |
| overlay | 3006 | 28.39 | 2933 | 28.38 | {'0': [28, 30, 25, 30, 27, 32, 31, 29, 32, 26, 31, 30, 29, 32, 29, 31, 29, 32, 30], '1': [29, 25, 28, 25, 25, 24, 28, 27, 31, 32, 30, 30, 30, 27, 33, 31, 30, 32], '2': [27, 26, 26, 24, 28, 27, 30, 30, 29, 30, 31, 30, 32, 31, 29, 28, 29, 27], '3': [21, 26, 25, 24, 25, 27, 28, 32, 29, 29, 28, 25, 31, 32, 29, 28, 31, 27]} |

## Components (us/iteration, matched)

| component | on | forces | overlay | on-overlay | on-forces | forces-overlay | share of KPI gap on-overlay | share of KPI gap on-forces | share of KPI gap forces-overlay |
|---|---|---|---|---|---|---|---|---|---|
| moe | 9676.4 | 9353.6 | 8280.8 | +1395.6 | +322.8 | +1072.8 | 62% | 18% | 230% |
| smla | 2378.5 | 2303.5 | 1680.9 | +697.6 | +75.0 | +622.6 | 31% | 4% | 133% |
| gemm | 6266.3 | 6801.9 | 6879.7 | -613.4 | -535.7 | -77.7 | -27% | -30% | -17% |
| indexer | 761.9 | 759.4 | 1096.1 | -334.2 | +2.5 | -336.7 | -15% | 0% | -72% |
| other | 254.3 | 355.1 | 25.7 | +228.6 | -100.8 | +329.4 | 10% | -6% | 71% |
| elementwise | 1732.4 | 1914.0 | 1911.7 | -179.3 | -181.7 | +2.3 | -8% | -10% | 0% |
| mhc | 1464.1 | 1593.8 | 1549.9 | -85.8 | -129.7 | +43.9 | -4% | -7% | 9% |
| router_topk | 299.1 | 311.0 | 213.9 | +85.2 | -11.9 | +97.1 | 4% | -1% | 21% |
| collective | 6100.1 | 7231.5 | 6141.9 | -41.8 | -1131.4 | +1089.6 | -2% | -63% | 233% |
| kv_write | 271.7 | 284.8 | 299.3 | -27.6 | -13.1 | -14.5 | -1% | -1% | -3% |
| engram | 109.5 | 112.8 | 82.9 | +26.6 | -3.3 | +30.0 | 1% | -0% | 6% |
| copy | 322.0 | 338.4 | 335.9 | -13.9 | -16.4 | +2.5 | -1% | -1% | 1% |
| sampling | 194.8 | 224.8 | 183.3 | +11.6 | -30.0 | +41.6 | 1% | -2% | 9% |
| act_silu | 213.6 | 222.4 | 222.8 | -9.2 | -8.8 | -0.5 | -0% | -0% | -0% |
| act_quant | 319.6 | 333.4 | 326.5 | -6.9 | -13.8 | +6.9 | -0% | -1% | 1% |
| **kernel sum** | 30364.3 | 32140.5 | 29231.4 | +1132.9 | -1776.2 | +2909.1 |  |  |  |
| mhc + act_quant (merged view) | 1783.7 | 1927.2 | 1876.5 | -92.8 | -143.5 | +50.7 |  |  |  |

## Gap lines per pair (us/iteration)

| line | on-overlay | on-forces | forces-overlay |
|---|---|---|---|
| KPI gap (D log bin median, window excluded) | 2250.8 | 1784.1 | 466.7 |
| KPI gap incl. window | 2276.4 | 1817.6 | 458.9 |
| window wall gap (iteration wall) | 797.9 | -1568.2 | 2366.1 |
| kernel-sum gap (= sum of component diffs) | 1132.9 | -1776.2 | 2909.1 |
| busy gap (kernel interval union) | 1135.2 | -1765.1 | 2900.3 |
| host residual = wall gap - kernel-sum gap | -335.0 | 208.0 | -543.0 |
| bin/noise residual = KPI gap - wall gap | 1452.9 | 3352.3 | -1899.4 |
| named components (all but other) | 904.3 | -1675.4 | 2579.7 |
| named components without collective | 946.1 | -544.0 | 1490.1 |
| sum of |component diff| | 3757.6 | 2576.9 | 3768.0 |
| noise floor: sum |diff| of kernels in noise families present in all arms | 50.6 | 49.5 | 54.2 |
| smla share (smla diff / KPI gap, or wall gap if no KPI) | 0.31 | 0.04 | 1.33 |
| smla share of wall gap | 0.87 | -0.05 | 0.26 |
| smla share of kernel-sum gap | 0.62 | -0.04 | 0.21 |
| attributed = named / gap (target >= 0.90) | 0.40 | -0.94 | 5.53 |
| attributed without collective | 0.42 | -0.30 | 3.19 |
| attributed incl. host residual | 0.25 | -0.82 | 4.36 |
| overlap (kernel sum - busy) per arm | on 8.5, overlay 10.8 | on 8.5, forces 19.6 | forces 19.6, overlay 10.8 |
| share base | kpi_gap | kpi_gap | kpi_gap |

## Phase (us/iteration)

| phase | on | forces | overlay | on-overlay | on-forces | forces-overlay |
|---|---|---|---|---|---|---|
| VERIFY | 27765.5 | 29273.8 | 26446.0 | +1319.5 | -1508.3 | +2827.8 |
| DRAFT | 2235.8 | 2456.2 | 2370.6 | -134.8 | -220.5 | +85.7 |
| OUTSIDE | 363.1 | 410.5 | 414.9 | -51.8 | -47.4 | -4.4 |
| wall | 30756.0 | 32324.2 | 29958.1 | +797.9 | -1568.2 | +2366.1 |
| busy | 30355.9 | 32120.9 | 29220.7 | +1135.2 | -1765.1 | +2900.3 |
| span | 32077.3 | 33826.6 | 30863.7 | +1213.7 | -1749.2 | +2962.9 |
| n_draft | 1.00 | 1.00 | 1.00 | +0.0 | +0.0 | +0.0 |
| bs | 27.80 | 27.80 | 27.80 | +0.0 | +0.0 | +0.0 |

## Families (us/iteration)

| family | component | on | forces | overlay | on-overlay | on-forces | forces-overlay |
|---|---|---|---|---|---|---|---|
| moe_experts | moe | 9676.4 | 9353.6 | 8280.8 | +1395.6 | +322.8 | +1072.8 |
| collective | collective | 6100.1 | 7231.5 | 6141.9 | -41.8 | -1131.4 | +1089.6 |
| wo_a_batched | gemm | 5037.2 | 5478.5 | 1850.7 | +3186.5 | -441.4 | +3627.9 |
| gemm_fp8_dense | gemm | 0.0 | 0.0 | 3803.2 | -3803.2 | +0.0 | -3803.2 |
| sparse_attention | smla | 2378.5 | 2303.5 | 1680.9 | +697.6 | +75.0 | +622.6 |
| elementwise_misc | elementwise | 1732.4 | 1914.0 | 1911.7 | -179.3 | -181.7 | +2.3 |
| mhc_norm | mhc | 1464.1 | 1593.8 | 1549.9 | -85.8 | -129.7 | +43.9 |
| gemm_bf16_hipblaslt | gemm | 1229.1 | 1323.4 | 1225.7 | +3.4 | -94.3 | +97.6 |
| indexer_logits_q | indexer | 505.4 | 495.3 | 782.2 | -276.7 | +10.1 | -286.8 |
| other | other | 254.3 | 355.1 | 25.7 | +228.6 | -100.8 | +329.4 |
| copy | copy | 322.0 | 338.4 | 335.9 | -13.9 | -16.4 | +2.5 |
| act_quant | act_quant | 319.6 | 333.4 | 326.5 | -6.9 | -13.8 | +6.9 |
| indexer_topk_select | indexer | 256.5 | 264.0 | 314.0 | -57.5 | -7.6 | -49.9 |
| moe_router_topk | router_topk | 299.1 | 311.0 | 213.9 | +85.2 | -11.9 | +97.1 |
| kv_write_rope_compress | kv_write | 271.7 | 284.8 | 299.3 | -27.6 | -13.1 | -14.5 |
| sampling_accept_draft_head | sampling | 194.8 | 224.8 | 183.3 | +11.6 | -30.0 | +41.6 |
| act_silu | act_silu | 213.6 | 222.4 | 222.8 | -9.2 | -8.8 | -0.5 |
| engram | engram | 109.5 | 112.8 | 82.9 | +26.6 | -3.3 | +30.0 |

## Kernels per component (us/iteration and calls/iteration; '-' = absent in that arm)

### moe

| kernel | family | on us (calls) | forces us (calls) | overlay us (calls) |
|---|---|---|---|---|
| `mfma_moe1_silu_mul_afp8_wfp4_fp8_t64x256x256_pm1_fp8q_sort_async_gui_v2out_v33` | moe_experts | 5608.4 (40.0) | 5379.2 (40.0) | 4701.5 (40.0) |
| `gemm2_a4w4_port_hmax8192_imax2304_bm64_bn256_bk128_nt_atomic_a8_bhoist_apf_spart4x2_bf16lds_v2_biasabi7` | moe_experts | 2976.6 (40.0) | 2850.7 (40.0) | 2525.3 (40.0) |
| `_ZN5aiter22opus_moe_sorting_entryINS_30MoeSortingMultiPhaseKernel_P23INS_19MoeSortingProblemMpIifhLi16ELb1ELb0` | moe_experts | 399.7 (43.0) | 418.0 (43.0) | 396.2 (43.0) |
| `_ZN5aiter22opus_moe_sorting_entryINS_32MoeSortingMultiPhaseKernel_P0_v2INS_19MoeSortingProblemMpIifhLi4ELb1ELb` | moe_experts | 214.8 (43.0) | 216.3 (43.0) | 211.2 (43.0) |
| `_ZN5aiter21mxfp4_moe_sort_kernelILi256ELi32ELi24ELi32EEEvPhS1_PKiS3_iiiii` | moe_experts | 198.0 (40.0) | 210.8 (42.2) | 198.7 (40.0) |
| `mfma_moe1_silu_mul_afp8_wfp4_bf16_t32x128x256_pm1_async_gui_v33` | moe_experts | 158.7 (3.0) | 175.4 (3.0) | 138.6 (3.0) |
| `mfma_moe2_afp8_wfp4_bf16_cshuffle_t32x128x256_vscale_fix3_fp4opt_v1_pm1_abuffer` | moe_experts | 77.7 (3.0) | 78.3 (3.0) | 67.3 (3.0) |
| `_ZN5aiter30fused_mx_quant_moe_sort_kernelIDF16bDB8_Li256ELi32EEEvPT0_PhPKT_PKiS9_PKfiiiiiiiii` | moe_experts | 21.2 (3.0) | 5.9 (0.8) | 20.9 (3.0) |
| `_ZN5aiter30fused_mx_quant_moe_sort_kernelIDF16bDB8_Li256ELi16EEEvPT0_PhPKT_PKiS9_PKfiiiiiiiii` | moe_experts | 21.2 (3.0) | 18.8 (3.0) | 21.0 (3.0) |

### smla

| kernel | family | on us (calls) | forces us (calls) | overlay us (calls) |
|---|---|---|---|---|
| `_sparse_mla_BLOCK_M_16_BLOCK_K_64_HEAD_SIZE_512_SPLIT_K_0_MAIN_FMT_FP8_DSV4_MLA_ROPE_SEPARATE_0` | sparse_attention | 1980.7 (33.4) | 431.2 (7.5) | 105.2 (5.0) |
| `_sparse_mla_BLOCK_M_64_BLOCK_K_64_HEAD_SIZE_512_SPLIT_K_0_MAIN_FMT_FP8_DSV4_MLA_ROPE_SEPARATE_0` | sparse_attention | - | - | 1536.5 (38.0) |
| `_sparse_mla_BLOCK_M_32_BLOCK_K_64_HEAD_SIZE_512_SPLIT_K_0_MAIN_FMT_FP8_DSV4_MLA_ROPE_SEPARATE_0` | sparse_attention | - | 1100.5 (17.5) | - |
| `_sparse_mla` | sparse_attention | 397.8 (9.6) | 771.8 (18.0) | - |
| `_init_compressed_attn_metadata_kernel` | sparse_attention | - | - | 39.1 (1.0) |

### gemm

| kernel | family | on us (calls) | forces us (calls) | overlay us (calls) |
|---|---|---|---|---|
| `_batched_gemm_bf16_fp8_grid_kernel` | wo_a_batched | 1861.0 (43.0) | 1885.6 (43.0) | 1850.7 (43.0) |
| `_gemm_afp8wfp8_kernel_BLOCK_SIZE_M_64_BLOCK_SIZE_N_64_BLOCK_SIZE_K_512_GROUP_SIZE_M_1_A_SCALE_K_GROUP_32_B_SCA` | gemm_fp8_dense | - | - | 1004.6 (32.2) |
| `_gemm_afp8wfp8_ring_kernel` | gemm_fp8_dense | - | - | 905.5 (87.8) |
| `_gemm_afp8wfp8_kernel_BLOCK_SIZE_M_64_BLOCK_SIZE_N_64_BLOCK_SIZE_K_512_GROUP_SIZE_M_1_A_SCALE_K_GROUP_32_B_SCA` | gemm_fp8_dense | - | - | 756.2 (40.0) |
| `bmm_a8w8_mxscale_t64x64x256_w1x4_nb5_sk1_b1_s32_32x32_bd2_xcd` | wo_a_batched | 745.7 (60.1) | 290.8 (25.1) | - |
| `bmm_a8w8_mxscale_t96x128x128_w1x4_nb4_sk2_b1_s32_32x32_bd2_xcd` | wo_a_batched | - | 742.4 (27.9) | - |
| `_gemm_afp8wfp8_ragged_ring_kernel` | gemm_fp8_dense | - | - | 591.1 (40.0) |
| `bmm_a8w8_mxscale_t256x128x128_w4x2_nb3_sk1_b1_s32_32x32_nt` | wo_a_batched | - | 545.4 (30.0) | - |
| `bmm_a8w8_mxscale_t96x64x256_w2x2_nb3_sk1_b1_s32_32x32_bd2` | wo_a_batched | - | 511.2 (27.9) | - |
| `hgemm_bf16_t64x96x64x4_kst4_w2x2x1_gm0_bias0_lnt_pft_0` | gemm_bf16_hipblaslt | 472.6 (40.0) | 392.5 (29.8) | 91.8 (7.8) |
| (53 more) | | 3187.0 | 2434.0 | 1679.8 |

### indexer

| kernel | family | on us (calls) | forces us (calls) | overlay us (calls) |
|---|---|---|---|---|
| `pa_mqa_logits_fp4_rowgroup_kernel_0` | indexer_logits_q | 443.9 (8.0) | 433.5 (8.0) | 720.5 (8.0) |
| `_ZN6sglang11topk_mode_116topk_main_kernelILb0ELi2ELNS0_8TopKModeE2EEEvNS0_15TopKPagedParamsE` | indexer_topk_select | - | - | 216.1 (3.0) |
| `_ZN6sglang16topk_main_kernelILb0ELi2ELNS_8TopKModeE2EEEvNS_15TopKPagedParamsE` | indexer_topk_select | 209.0 (3.0) | 215.7 (3.0) | - |
| `_ZN6sglang21topk_short2tab_mode_116topk_main_kernelILb0ELi1ELNS0_8TopKModeE2EEEvNS0_15TopKPagedParamsE` | indexer_topk_select | - | - | 44.0 (4.0) |
| `_index_q_rope_pack_kernel` | indexer_logits_q | 41.4 (8.0) | 41.4 (8.0) | 40.6 (8.0) |
| `_ZN6sglang11topk_mode_116topk_main_kernelILb0ELi2ELNS0_8TopKModeE0EEEvNS0_15TopKPagedParamsE` | indexer_topk_select | - | - | 27.3 (1.0) |
| `_map_compact_selection_kernel` | indexer_topk_select | 25.7 (5.0) | 26.0 (5.0) | - |
| `_ZN6sglang26flash_index_k_split_kernelILb0ELl128ELl64ELj64ELj2ELb0ElEEvNS_17IndexKSplitParamsE` | indexer_logits_q | 15.2 (3.0) | 15.2 (3.0) | 15.7 (3.0) |
| `_gather_candidate_blocks_kernel` | indexer_topk_select | 10.7 (1.0) | 10.9 (1.0) | 10.3 (1.0) |
| `_ZN6sglang11topk_mode_116topk_cand_kernelILi1EEEvNS0_15TopKPagedParamsENS0_13CandMapParamsE` | indexer_topk_select | - | - | 10.8 (1.0) |
| (3 more) | | 16.1 | 16.5 | 10.8 |

### other

| kernel | family | on us (calls) | forces us (calls) | overlay us (calls) |
|---|---|---|---|---|
| `_inverse_rope` | other | 50.8 (9.6) | 103.8 (18.0) | - |
| `radix_topk_one_block_decode_mixed_k512_b1024_w64_v0_s0` | other | 67.6 (5.0) | 68.9 (5.0) | - |
| `_boundary_kernel` | other | 37.7 (5.0) | 40.8 (5.0) | - |
| `flydsl_mxpsh_32x64x512_F8_F8_B16_w2_x4_sk1_slrr_wb32x32` | other | - | 36.8 (2.2) | - |
| `radix_topk_one_block_decode_mixed_k2048_b1024_w64_v0_s0` | other | 29.4 (1.0) | 32.7 (1.0) | - |
| `flydsl_mxpsh_96x128x256_F8_F8_B16_w2_x4_sk6_slrr_wb32x32` | other | 24.1 (0.8) | 24.2 (0.8) | - |
| `_block_meta_kernel` | other | 12.8 (1.0) | 13.4 (1.0) | - |
| `flydsl_mxpsh_96x256x256_F8_F8_B16_w0_x4_sk6_slrr_wb32x32` | other | 6.0 (0.2) | 6.0 (0.2) | - |
| `flydsl_mxpsh_skreduce_sk6_B16` | other | 5.4 (1.0) | 5.5 (1.0) | - |
| `_ZN12_GLOBAL__N_116swa_store_kernelILb0EEEvNS_6ParamsE` | other | 5.1 (1.0) | 5.2 (1.0) | - |
| (8 more) | | 15.5 | 17.8 | 25.7 |

### elementwise

| kernel | family | on us (calls) | forces us (calls) | overlay us (calls) |
|---|---|---|---|---|
| `_ZN2at6native32elementwise_kernel_manual_unrollILi128ELi4EZNS0_15gpu_kernel_implINS0_12_GLOBAL__N_114CompareFu` | elementwise_misc | 309.8 (43.0) | 372.9 (43.0) | 252.7 (43.0) |
| `apply_rotary_emb_flat_kernel` | elementwise_misc | 180.9 (34.4) | 140.4 (26.0) | 242.4 (46.0) |
| `_ZN2at6native32elementwise_kernel_manual_unrollILi128ELi8EZNS0_22gpu_kernel_impl_nocastIZZZNS0_12_GLOBAL__N_11` | elementwise_misc | 233.7 (43.0) | 241.8 (43.0) | 230.2 (43.0) |
| `_ZN2at6native29vectorized_elementwise_kernelILi8ENS0_15CUDAFunctor_addIN3c108BFloat16EEESt5arrayIPcLm3EEEEviT0` | elementwise_misc | 228.2 (43.0) | 235.9 (43.0) | 226.4 (43.0) |
| `_ZN12_GLOBAL__N_141elementwise_kernel_with_index_grid_strideIiZZZN2at6native15arange_cuda_outERKN3c106ScalarES` | elementwise_misc | 205.6 (43.0) | 210.1 (43.0) | 205.3 (43.0) |
| `_ZN12_GLOBAL__N_141elementwise_kernel_with_index_grid_strideIiZZZN2at6native15arange_cuda_outERKN3c106ScalarES` | elementwise_misc | 121.7 (25.1) | 206.7 (42.0) | 33.4 (7.0) |
| `_ZN2at6native29vectorized_elementwise_kernelILi4ENS0_11FillFunctorIiEESt5arrayIPcLm1EEEEviT0_T1_` | elementwise_misc | 48.3 (10.0) | 48.6 (10.0) | 57.1 (12.0) |
| `_mask_indices_by_length_kernel` | elementwise_misc | 52.1 (10.0) | 53.0 (10.0) | 52.2 (10.0) |
| `_ZN2at6native32elementwise_kernel_manual_unrollILi128ELi8EZNS0_22gpu_kernel_impl_nocastIZZZNS0_23direct_copy_k` | elementwise_misc | 36.2 (6.0) | 38.5 (6.0) | 51.3 (9.0) |
| `_ZN2at6native32elementwise_kernel_manual_unrollILi128ELi4EZNS0_22gpu_kernel_impl_nocastIZZZNS0_23direct_copy_k` | elementwise_misc | 29.2 (6.0) | 29.7 (6.0) | 43.4 (9.0) |
| (49 more) | | 286.6 | 336.3 | 517.4 |

### mhc

| kernel | family | on us (calls) | forces us (calls) | overlay us (calls) |
|---|---|---|---|---|
| `_hc_boundary_partial_kernel_gl_persist` | mhc_norm | 553.1 (74.0) | 176.5 (22.4) | 594.9 (74.0) |
| `_hc_boundary_partial_kernel_gl_persist2` | mhc_norm | - | 469.3 (51.6) | - |
| `_k2_kernel_kw` | mhc_norm | 362.1 (74.0) | 275.3 (55.1) | - |
| `_k2_kernel` | mhc_norm | - | 93.6 (18.9) | 305.9 (59.6) |
| `_rmsnorm_fake_quant_fp8_kernel` | mhc_norm | 199.7 (40.0) | 200.6 (40.0) | 205.5 (40.0) |
| `_hc_mix_stats_partial_kernel` | mhc_norm | 75.3 (6.0) | 94.2 (6.0) | 82.8 (6.0) |
| `_ZN5aiter15mhc_post_kernelIDF16bLi4ELi4ELi1024ELb0EEEvPT_S2_S2_PfS3_iiiii` | mhc_norm | 73.7 (12.0) | 80.5 (12.0) | 68.1 (12.0) |
| `_k2_kernel_kw2` | mhc_norm | - | - | 74.5 (14.4) |
| `_rmsnorm_sinkhorn_kernel` | mhc_norm | 47.0 (6.0) | 49.7 (6.0) | 38.9 (6.0) |
| `_ZN5aiter24add_rmsnorm_quant_kernelIDF16bDF16bLi256ELi24ELb0ELb0ELb1ELi1ELb0EEEvPT0_PT_PfS4_S4_S4_dbiiiiiiibb` | mhc_norm | 47.2 (9.0) | 47.5 (9.0) | 47.5 (9.0) |
| (5 more) | | 105.9 | 106.6 | 131.9 |

### router_topk

| kernel | family | on us (calls) | forces us (calls) | overlay us (calls) |
|---|---|---|---|---|
| `_ZN5aiter22topk_gating_kernel_optI12hip_bfloat16S1_Li384ELb1ELi0EEEvPKT_PKT0_PfPimiifii` | moe_router_topk | 284.6 (40.0) | 296.2 (40.0) | - |
| `_ZN5aiter28topk_gating_kernel_opt_vwaveI12hip_bfloat16S1_Li384ELi1ELb1ELi0ELb0EEEvPKT_PKT0_PfPimiifiiPKi` | moe_router_topk | - | - | 199.3 (40.0) |
| `_ZN5aiter22topk_gating_kernel_optI12hip_bfloat16S1_Li128ELb1ELi0EEEvPKT_PKT0_PfPimiifii` | moe_router_topk | 14.6 (3.0) | 14.8 (3.0) | 14.6 (3.0) |

### collective

| kernel | family | on us (calls) | forces us (calls) | overlay us (calls) |
|---|---|---|---|---|
| `_Z23ncclDevKernel_Generic_124ncclDevKernelArgsStorageILm4096EE` | collective | 3994.5 (48.0) | 4784.8 (48.0) | 3921.0 (48.0) |
| `_ZN5aiter13allgather_vecIDF16bLi4EEEvPNS_8RankDataENS_11RankSignalsEPNS_6SignalEPT_ii` | collective | 2105.6 (43.0) | 2446.7 (43.0) | 2220.9 (43.0) |

### kv_write

| kernel | family | on us (calls) | forces us (calls) | overlay us (calls) |
|---|---|---|---|---|
| `_ZN6sglang26fused_k_norm_rope_flashmlaI14__hip_bfloat16Ll512ELl64ElLi8ELNS_11deepseek_v48KVLayoutE0ELb0ELb1EEE` | kv_write_rope_compress | 236.0 (40.0) | 248.0 (40.0) | 243.8 (40.0) |
| `_ZN6sglang26fused_k_norm_rope_flashmlaI14__hip_bfloat16Ll512ELl64ElLi8ELNS_11deepseek_v48KVLayoutE0ELb0ELb0EEE` | kv_write_rope_compress | 15.0 (3.0) | 15.1 (3.0) | 29.5 (6.0) |
| `_ZN6sglang22flash_c2_decode_kernelILNS_6C2ModeE1ELl512ELl64ELi7EliLNS_11deepseek_v48KVLayoutE0ELb0EEEvNS_21Com` | kv_write_rope_compress | 15.6 (3.0) | 16.2 (3.0) | 15.7 (3.0) |
| `_ZN6sglang22flash_c1_decode_kernelILl512ELl64ELi8EliLNS_11deepseek_v48KVLayoutE0ELb0EEEvNS_21Compress1DecodePa` | kv_write_rope_compress | 5.2 (1.0) | 5.5 (1.0) | 5.2 (1.0) |
| `_low_ratio_compression_metadata_kernel` | kv_write_rope_compress | - | - | 5.1 (1.0) |

### engram

| kernel | family | on us (calls) | forces us (calls) | overlay us (calls) |
|---|---|---|---|---|
| `_engram_gather_kernel` | engram | 83.1 (2.0) | 82.8 (2.0) | 55.7 (2.0) |
| `_engram_gate_kernel` | engram | 14.2 (2.0) | 17.4 (2.0) | 14.8 (2.0) |
| `_engram_hash_kernel` | engram | 7.3 (1.0) | 7.6 (1.0) | 7.4 (1.0) |
| `_engram_commit_history_kernel` | engram | 4.9 (1.0) | 5.0 (1.0) | 5.0 (1.0) |

### copy

| kernel | family | on us (calls) | forces us (calls) | overlay us (calls) |
|---|---|---|---|---|
| `__amd_rocclr_copyBuffer` | copy | 322.0 (64.3) | 338.4 (65.5) | 335.9 (67.1) |

### sampling

| kernel | family | on us (calls) | forces us (calls) | overlay us (calls) |
|---|---|---|---|---|
| `_markov_sample_partial_kernel` | sampling_accept_draft_head | 98.8 (5.0) | 122.2 (5.0) | 104.9 (5.0) |
| `softcap_inplace_logits_kernel` | sampling_accept_draft_head | 23.2 (1.0) | 28.0 (1.0) | 24.4 (1.0) |
| `_markov_sample_finish_kernel` | sampling_accept_draft_head | 24.0 (5.0) | 24.6 (5.0) | 24.3 (5.0) |
| `_verify_meta_kernel` | sampling_accept_draft_head | 18.8 (1.0) | 20.1 (1.0) | - |
| `_medium_argmax_partial_kernel` | sampling_accept_draft_head | 14.3 (1.0) | 14.3 (1.0) | 14.4 (1.0) |
| `_build_out_tokens_kernel` | sampling_accept_draft_head | 5.5 (1.0) | 5.4 (1.0) | 5.1 (1.0) |
| `_medium_argmax_final_kernel` | sampling_accept_draft_head | 5.4 (1.0) | 5.3 (1.0) | 5.2 (1.0) |
| `_finalize_accept_lens_kernel` | sampling_accept_draft_head | 4.8 (1.0) | 4.9 (1.0) | 4.8 (1.0) |

### act_silu

| kernel | family | on us (calls) | forces us (calls) | overlay us (calls) |
|---|---|---|---|---|
| `_silu_and_mul_clamp_kernel` | act_silu | 213.6 (43.0) | 222.4 (43.0) | 222.8 (43.0) |

### act_quant

| kernel | family | on us (calls) | forces us (calls) | overlay us (calls) |
|---|---|---|---|---|
| `_ZN5aiter37dynamic_per_group_scaled_quant_kernelIDF16bDB8_Li32ELi32ELb0ELi64ELb1ELb0ELi0ELb0ELb0ELb0ELb0ELb0EE` | act_quant | 221.1 (40.0) | 233.4 (42.2) | 223.7 (40.0) |
| `_mxfp8_quant_kernel` | act_quant | 98.5 (19.0) | 100.0 (19.0) | 102.9 (19.0) |

