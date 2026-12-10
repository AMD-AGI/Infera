# D-step gap attribution, bs 21-40 (gap_attrib.py)

us per DSPARK iteration (VERIFY t0 to next VERIFY t0, per D rank), matched over common batch sizes. Kernel times are summed per iteration (overlap double counts; see busy). Arithmetic only, no conclusion.

- arm ovl4: ['/c/ovl4_1']; run ['/n/s16-k419-2p1d4-stickyp2-mr1024-m085d084']
- arm on: ['/c/on_1']; run ['/n/s16-gn19-2p1d4-stickyp2-mr1024-m085d084']
- common bs: [24, 25, 26, 27, 28, 29, 30, 31, 32, 33] (unmatched=False); iterations kept per arm {'ovl4': 468, 'on': 468}; matched {'ovl4': 323, 'on': 468}; mean bs {'ovl4': '26.6', 'on': '28.8'}

## Ranks

| arm | run | pid | ranks | windows | window ms (first open to last close) | close | VERIFY bs min/med/max | iterations kept/all | wall us | kernel us | dispatches | unattributed | outside-iter | causality | missing sym |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ovl4 | 1 | 30595 | {'gpu_id': 0} | 3 | 421796 | steps | 21/26.0/31 | 117/117 | 30632.6 | 30439.0 | 194562 | 0 | 4713 | 0 | 0 |
| ovl4 | 1 | 30596 | {'gpu_id': 1} | 3 | 422072 | steps | 23/29.0/32 | 117/117 | 30702.9 | 30467.4 | 194562 | 0 | 4713 | 0 | 0 |
| ovl4 | 1 | 30597 | {'gpu_id': 2} | 3 | 422018 | steps | 21/26.0/34 | 117/117 | 31102.1 | 30423.8 | 194569 | 0 | 4713 | 0 | 0 |
| ovl4 | 1 | 30598 | {'gpu_id': 3} | 3 | 421796 | steps | 21/28.0/33 | 117/117 | 30661.2 | 30422.5 | 194324 | 0 | 4713 | 0 | 0 |
| on | 1 | 31101 | {'gpu_id': 0} | 3 | 482472 | steps | 25/30.0/33 | 117/117 | 31424.0 | 31083.3 | 189068 | 0 | 4602 | 0 | 0 |
| on | 1 | 31102 | {'gpu_id': 1} | 3 | 482411 | steps | 24/29.0/32 | 117/117 | 31640.8 | 31049.3 | 189485 | 0 | 4605 | 0 | 0 |
| on | 1 | 31103 | {'gpu_id': 2} | 3 | 482373 | steps | 25/27.0/33 | 117/117 | 31452.0 | 31076.8 | 189747 | 0 | 4605 | 0 | 0 |
| on | 1 | 31104 | {'gpu_id': 3} | 3 | 482441 | steps | 26/29.0/32 | 117/117 | 31664.5 | 31089.8 | 189167 | 0 | 4593 | 0 | 0 |

## D log KPI (bin step ms = running * accept / gen_tput per D-log line; windows = calib window_wall.txt +-5 s)

Arm row = mean over its runs of the per-run statistic. ref = part-20 bin median (no profiler); KPI_SHIFT = |median excl. window - ref| > 0.3 ms (possible CALIB=1 overhead).

| arm | run | lines in bin | median ms | mean ms | lines excl. windows | median ms excl. | mean ms excl. | ref ms | median excl. - ref | flag | D-log running in window by DP |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **ovl4** | 1 | 2817 | 30.30 | 30.59 | 2607 | 30.33 | 30.64 | 30.14 | +0.19 |  | {'0': [29, 30, 28, 27, 28, 26, 27, 29, 26, 27, 29, 28, 30, 28, 30, 28, 28, 21, 23, 21, 24, 24, 22, 24, 25, 28, 24, 23, 23, 25, 23, 25, 27, 25, 28, 28, 31, 30, 27, 28, 31, 28, 31, 25, 29, 32, 31, 32, 31, 31, 30, 29], '1': [32, 30, 27, 28, 31, 27, 24, 28, 27, 27, 26, 30, 31, 32, 27, 32, 28, 31, 25, 26, 24, 26, 28, 24, 24, 24, 24, 26, 23, 22, 24, 28, 23, 27, 24, 28, 26, 31, 30, 29, 27, 31, 30, 31, 32, 33, 33, 32, 32, 30, 29, 32, 32, 31], '2': [35, 30, 27, 30, 28, 26, 27, 28, 29, 29, 31, 29, 30, 30, 28, 31, 30, 28, 26, 27, 27, 26, 25, 22, 24, 20, 23, 25, 18, 22, 22, 23, 26, 23, 24, 29, 30, 30, 32, 32, 31, 30, 30, 31, 32, 34, 31, 32, 28, 33, 29, 27, 34], '3': [34, 32, 32, 31, 29, 29, 25, 27, 28, 25, 31, 29, 28, 30, 31, 30, 23, 28, 24, 26, 25, 24, 21, 21, 22, 23, 22, 25, 25, 24, 24, 26, 25, 26, 27, 29, 30, 26, 31, 33, 29, 31, 32, 29, 32, 35, 31, 30, 29, 30, 29, 29, 32]} |
| **on** | 1 | 2645 | 30.66 | 31.06 | 2438 | 30.71 | 31.12 | 30.11 | +0.60 | KPI_SHIFT | {'0': [35, 32, 33, 33, 28, 31, 30, 30, 28, 29, 29, 25, 29, 32, 30, 27, 27, 23, 24, 21, 27, 21, 27, 27, 26, 28, 27, 26, 23, 20, 25, 22, 21, 22, 21, 28, 27, 24, 26, 29, 32, 26, 30, 33, 33, 33, 35, 35, 30, 26, 29, 27], '1': [34, 33, 32, 30, 31, 30, 28, 24, 27, 28, 26, 25, 30, 32, 30, 31, 31, 25, 26, 24, 25, 24, 25, 27, 24, 29, 25, 24, 25, 24, 24, 25, 23, 23, 27, 23, 22, 29, 30, 29, 29, 30, 32, 32, 35, 33, 33, 34, 29, 30, 26, 31], '2': [36, 34, 33, 32, 31, 31, 25, 27, 30, 27, 25, 25, 29, 29, 28, 31, 30, 21, 23, 24, 24, 22, 25, 25, 24, 22, 27, 25, 24, 21, 26, 25, 25, 23, 23, 26, 26, 28, 27, 30, 27, 29, 28, 30, 31, 32, 34, 30, 33, 31, 30, 31], '3': [35, 34, 30, 28, 29, 31, 29, 30, 27, 27, 28, 29, 30, 32, 26, 24, 30, 24, 21, 27, 26, 26, 26, 27, 29, 28, 29, 26, 26, 26, 26, 25, 26, 25, 25, 26, 25, 28, 30, 30, 31, 30, 33, 31, 32, 34, 34, 35, 30, 31, 27, 32]} |

KPI_SHIFT: on +0.60 ms vs part-20 30.11

## Components (us/iteration, matched)

| component | ovl4 | on | ovl4-on | share of KPI gap ovl4-on |
|---|---|---|---|---|
| smla | 1716.6 | 2528.9 | -812.4 | 216% |
| gemm | 6916.7 | 6405.7 | +511.0 | -136% |
| indexer | 1081.2 | 752.8 | +328.4 | -87% |
| other | 25.7 | 246.8 | -221.1 | 59% |
| elementwise | 1955.3 | 1742.4 | +212.9 | -57% |
| moe | 10074.0 | 9867.1 | +207.0 | -55% |
| collective | 6322.3 | 6182.6 | +139.8 | -37% |
| router_topk | 215.8 | 305.7 | -89.9 | 24% |
| mhc | 1583.9 | 1506.4 | +77.5 | -21% |
| kv_write | 298.8 | 276.8 | +22.1 | -6% |
| copy | 342.4 | 321.5 | +20.9 | -6% |
| sampling | 189.3 | 205.4 | -16.1 | 4% |
| act_quant | 329.4 | 321.0 | +8.5 | -2% |
| act_silu | 223.1 | 216.6 | +6.5 | -2% |
| engram | 117.2 | 113.6 | +3.7 | -1% |
| recorder | 0.0 | 0.0 | +0.0 | -0% |
| **kernel sum** | 31391.8 | 30993.1 | +398.7 |  |
| mhc + act_quant (merged view) | 1913.4 | 1827.4 | +86.0 |  |

## Statistics: component diff with SE and 95% CI (us/iteration)

Unit = (run, rank, window). diff = matched mean difference (as above); SE = sqrt(SE_A^2 + SE_B^2) over unit means of kept iterations (not bs-matched); CI = diff +- t(Welch df) * SE. 'unit diff' = difference of the unit means (unmatched), for comparison.

### ovl4-on (units 12 / 12)

| quantity | diff | SE | 95% CI | unit diff |
|---|---|---|---|---|
| wall | +283.0 | 630.3 | [-1024.2, +1590.2] | -770.6 |
| ksum | +398.7 | 582.6 | [-816.7, +1614.1] | -636.6 |
| smla | -812.4 | 79.0 | [-984.5, -640.2] | -820.5 |
| gemm | +511.0 | 146.7 | [+198.4, +823.6] | 214.1 |
| indexer | +328.4 | 70.3 | [+176.5, +480.3] | 208.8 |
| other | -221.1 | 27.7 | [-279.8, -162.3] | -163.6 |
| elementwise | +212.9 | 17.1 | [+177.4, +248.4] | 192.7 |
| moe | +207.0 | 175.2 | [-161.2, +575.1] | -120.5 |
| collective | +139.8 | 179.2 | [-231.8, +511.3] | -117.5 |
| router_topk | -89.9 | 1.3 | [-92.7, -87.0] | -90.1 |
| mhc | +77.5 | 21.1 | [+33.5, +121.6] | 41.8 |
| kv_write | +22.1 | 2.0 | [+17.8, +26.3] | 19.8 |
| copy | +20.9 | 2.7 | [+15.3, +26.4] | 17.7 |
| sampling | -16.1 | 5.9 | [-28.5, -3.8] | -26.4 |
| act_quant | +8.5 | 2.9 | [+2.4, +14.5] | 4.9 |
| act_silu | +6.5 | 1.2 | [+4.0, +9.0] | 5.3 |
| engram | +3.7 | 4.7 | [-6.2, +13.6] | -3.2 |
| recorder | +0.0 | 0.0 | [+0.0, +0.0] | 0.0 |


## Gap lines per pair (us/iteration)

| line | ovl4-on |
|---|---|
| KPI gap (D log bin median, window excluded) | -376.1 |
| KPI gap as mean (D log bin mean, window excluded) | -483.9 |
| KPI gap incl. window | -367.9 |
| reference gap (part-20 bin medians) | 30.0 |
| window wall gap (iteration wall) | 283.0 |
| kernel-sum gap (= sum of component diffs) | 398.7 |
| busy gap (kernel interval union) | 400.5 |
| host residual = wall gap - kernel-sum gap | -115.7 |
| bin/noise residual = KPI gap - wall gap | -659.1 |
| named components (all but other) | 619.8 |
| named components without collective | 480.0 |
| sum of |component diff| | 2677.5 |
| noise floor: sum |diff| of kernels in noise families present in all arms | 29.3 |
| smla share (smla diff / KPI gap, or wall gap if no KPI) | 2.16 |
| smla share of wall gap | -2.87 |
| smla share of kernel-sum gap | -2.04 |
| attributed = named / gap (target >= 0.90) | -1.65 |
| attributed without collective | -1.28 |
| attributed incl. host residual | -1.34 |
| overlap (kernel sum - busy) per arm | ovl4 16.3, on 18.2 |
| share base | kpi_gap |

## Phase (us/iteration)

| phase | ovl4 | on | ovl4-on |
|---|---|---|---|
| VERIFY | 28513.5 | 28328.5 | +185.0 |
| DRAFT | 2446.6 | 2297.1 | +149.5 |
| OUTSIDE | 431.7 | 367.5 | +64.2 |
| wall | 31704.6 | 31421.6 | +283.0 |
| busy | 31375.5 | 30975.0 | +400.5 |
| span | 33359.9 | 32662.7 | +697.3 |
| n_draft | 1.00 | 1.00 | +0.0 |
| bs | 28.56 | 28.56 | +0.0 |

## Families (us/iteration)

| family | component | ovl4 | on | ovl4-on |
|---|---|---|---|---|
| moe_experts | moe | 10074.0 | 9867.1 | +207.0 |
| collective | collective | 6322.3 | 6182.6 | +139.8 |
| wo_a_batched | gemm | 1851.4 | 5159.0 | -3307.7 |
| gemm_fp8_dense | gemm | 3810.2 | 0.0 | +3810.2 |
| sparse_attention | smla | 1716.6 | 2528.9 | -812.4 |
| elementwise_misc | elementwise | 1955.3 | 1742.4 | +212.9 |
| mhc_norm | mhc | 1583.9 | 1506.4 | +77.5 |
| gemm_bf16_hipblaslt | gemm | 1255.1 | 1246.7 | +8.4 |
| indexer_logits_q | indexer | 791.3 | 492.3 | +299.0 |
| copy | copy | 342.4 | 321.5 | +20.9 |
| act_quant | act_quant | 329.4 | 321.0 | +8.5 |
| moe_router_topk | router_topk | 215.8 | 305.7 | -89.9 |
| kv_write_rope_compress | kv_write | 298.8 | 276.8 | +22.1 |
| indexer_topk_select | indexer | 289.8 | 260.4 | +29.4 |
| other | other | 25.7 | 246.8 | -221.1 |
| act_silu | act_silu | 223.1 | 216.6 | +6.5 |
| sampling_accept_draft_head | sampling | 189.3 | 205.4 | -16.1 |
| engram | engram | 117.2 | 113.6 | +3.7 |

## Kernels per component (us/iteration and calls/iteration; '-' = absent in that arm)

### smla

| kernel | family | ovl4 us (calls) | on us (calls) |
|---|---|---|---|
| `_sparse_mla_BLOCK_M_16_BLOCK_K_64_HEAD_SIZE_512_SPLIT_K_0_MAIN_FMT_FP8_DSV4_MLA_ROPE_SEPARATE_0` | sparse_attention | 86.1 (4.0) | 1863.1 (30.8) |
| `_sparse_mla_BLOCK_M_64_BLOCK_K_64_HEAD_SIZE_512_SPLIT_K_0_MAIN_FMT_FP8_DSV4_MLA_ROPE_SEPARATE_0` | sparse_attention | 1568.4 (38.0) | - |
| `_sparse_mla_BLOCK_M_32_BLOCK_K_64_HEAD_SIZE_512_SPLIT_K_0_MAIN_FMT_FP8_DSV4_MLA_ROPE_SEPARATE_0` | sparse_attention | 22.8 (1.0) | 395.0 (5.8) |
| `_sparse_mla` | sparse_attention | - | 270.8 (6.4) |
| `_init_compressed_attn_metadata_kernel` | sparse_attention | 39.2 (1.0) | - |

### gemm

| kernel | family | ovl4 us (calls) | on us (calls) |
|---|---|---|---|
| `_batched_gemm_bf16_fp8_grid_kernel` | wo_a_batched | 1851.4 (43.0) | 1859.2 (43.0) |
| `_gemm_afp8wfp8_ring_kernel` | gemm_fp8_dense | 941.9 (84.8) | - |
| `_gemm_afp8wfp8_ragged_ring_kernel` | gemm_fp8_dense | 826.2 (54.9) | - |
| `bmm_a8w8_mxscale_t64x64x256_w1x4_nb5_sk1_b1_s32_32x32_bd2_xcd` | wo_a_batched | - | 675.5 (56.5) |
| `_gemm_afp8wfp8_kernel_BLOCK_SIZE_M_64_BLOCK_SIZE_N_64_BLOCK_SIZE_K_512_GROUP_SIZE_M_1_A_SCALE_K_GROUP_32_B_SCA` | gemm_fp8_dense | 656.0 (20.9) | - |
| `_gemm_afp8wfp8_kernel_BLOCK_SIZE_M_64_BLOCK_SIZE_N_64_BLOCK_SIZE_K_512_GROUP_SIZE_M_1_A_SCALE_K_GROUP_32_B_SCA` | gemm_fp8_dense | 610.0 (32.1) | - |
| `bmm_a8w8_mxscale_t64x64x256_w4x2_nb4_sk1_b1_s32_32x32_xcd` | wo_a_batched | - | 571.5 (24.8) |
| `bmm_a8w8_mxscale_t192x128x128_w1x4_nb4_sk1_b1_s32_32x32_bd2_nt` | wo_a_batched | - | 365.1 (21.3) |
| `hgemm_bf16_t48x96x64x4_kst4_w1x2x1_gm0_bias0_lnt_pft_0` | gemm_bf16_hipblaslt | 262.7 (20.9) | 232.7 (18.5) |
| `hgemm_bf16_t64x96x64x4_kst4_w2x2x1_gm0_bias0_lnt_pft_0` | gemm_bf16_hipblaslt | 234.9 (19.1) | 262.5 (21.5) |
| (76 more) | | 1533.6 | 2439.1 |

### indexer

| kernel | family | ovl4 us (calls) | on us (calls) |
|---|---|---|---|
| `pa_mqa_logits_fp4_rowgroup_kernel_0` | indexer_logits_q | 729.5 (8.0) | 430.7 (8.0) |
| `_ZN6sglang16topk_main_kernelILb0ELi2ELNS_8TopKModeE2EEEvNS_15TopKPagedParamsE` | indexer_topk_select | - | 212.7 (3.0) |
| `_ZN6sglang11topk_mode_116topk_main_kernelILb0ELi2ELNS0_8TopKModeE2EEEvNS0_15TopKPagedParamsE` | indexer_topk_select | 195.2 (3.0) | - |
| `_ZN6sglang21topk_short2tab_mode_116topk_main_kernelILb0ELi1ELNS0_8TopKModeE2EEEvNS0_15TopKPagedParamsE` | indexer_topk_select | 43.5 (4.0) | - |
| `_index_q_rope_pack_kernel` | indexer_logits_q | 40.7 (8.0) | 41.3 (8.0) |
| `_map_compact_selection_kernel` | indexer_topk_select | - | 25.9 (5.0) |
| `_ZN6sglang11topk_mode_116topk_main_kernelILb0ELi2ELNS0_8TopKModeE0EEEvNS0_15TopKPagedParamsE` | indexer_topk_select | 24.0 (1.0) | - |
| `_ZN6sglang26flash_index_k_split_kernelILb0ELl128ELl64ELj64ELj2ELb0ElEEvNS_17IndexKSplitParamsE` | indexer_logits_q | 15.9 (3.0) | 15.3 (3.0) |
| `_ZN6sglang11topk_mode_116topk_cand_kernelILi1EEEvNS0_15TopKPagedParamsENS0_13CandMapParamsE` | indexer_topk_select | 10.9 (1.0) | - |
| `_gather_candidate_blocks_kernel` | indexer_topk_select | 10.7 (1.0) | 10.8 (1.0) |
| (3 more) | | 10.9 | 16.2 |

### other

| kernel | family | ovl4 us (calls) | on us (calls) |
|---|---|---|---|
| `radix_topk_one_block_decode_mixed_k512_b1024_w64_v0_s0` | other | - | 67.8 (5.0) |
| `_boundary_kernel` | other | - | 37.6 (5.0) |
| `_inverse_rope` | other | - | 34.2 (6.4) |
| `radix_topk_one_block_decode_mixed_k2048_b1024_w64_v0_s0` | other | - | 30.4 (1.0) |
| `flydsl_mxpsh_96x256x256_F8_F8_B16_w0_x4_sk6_slrr_wb32x32` | other | - | 16.4 (0.5) |
| `_block_meta_kernel` | other | - | 13.8 (1.0) |
| `flydsl_mxpsh_96x128x256_F8_F8_B16_w2_x4_sk6_slrr_wb32x32` | other | - | 12.7 (0.4) |
| `flydsl_mxpsh_32x64x512_F8_F8_B16_w2_x4_sk1_slrr_wb32x32` | other | - | 6.7 (0.4) |
| `flydsl_mxpsh_skreduce_sk6_B16` | other | - | 5.5 (1.0) |
| `_ZN12_GLOBAL__N_116swa_store_kernelILb0EEEvNS_6ParamsE` | other | - | 5.1 (1.0) |
| (10 more) | | 25.7 | 16.7 |

### elementwise

| kernel | family | ovl4 us (calls) | on us (calls) |
|---|---|---|---|
| `_ZN2at6native32elementwise_kernel_manual_unrollILi128ELi4EZNS0_15gpu_kernel_implINS0_12_GLOBAL__N_114CompareFu` | elementwise_misc | 270.4 (43.0) | 316.7 (43.0) |
| `apply_rotary_emb_flat_kernel` | elementwise_misc | 243.0 (46.0) | 197.6 (37.6) |
| `_ZN2at6native32elementwise_kernel_manual_unrollILi128ELi8EZNS0_22gpu_kernel_impl_nocastIZZZNS0_12_GLOBAL__N_11` | elementwise_misc | 231.9 (43.0) | 234.6 (43.0) |
| `_ZN2at6native29vectorized_elementwise_kernelILi8ENS0_15CUDAFunctor_addIN3c108BFloat16EEESt5arrayIPcLm3EEEEviT0` | elementwise_misc | 230.1 (43.0) | 229.1 (43.0) |
| `_ZN12_GLOBAL__N_141elementwise_kernel_with_index_grid_strideIiZZZN2at6native15arange_cuda_outERKN3c106ScalarES` | elementwise_misc | 208.3 (43.0) | 206.2 (43.0) |
| `_ZN12_GLOBAL__N_141elementwise_kernel_with_index_grid_strideIiZZZN2at6native15arange_cuda_outERKN3c106ScalarES` | elementwise_misc | 33.7 (7.0) | 91.8 (18.9) |
| `_ZN2at6native29vectorized_elementwise_kernelILi4ENS0_11FillFunctorIiEESt5arrayIPcLm1EEEEviT0_T1_` | elementwise_misc | 57.8 (12.0) | 47.8 (10.0) |
| `_mask_indices_by_length_kernel` | elementwise_misc | 52.2 (10.0) | 51.9 (10.0) |
| `_ZN2at6native32elementwise_kernel_manual_unrollILi128ELi8EZNS0_22gpu_kernel_impl_nocastIZZZNS0_23direct_copy_k` | elementwise_misc | 51.6 (9.0) | 37.1 (6.0) |
| `_ZN2at6native32elementwise_kernel_manual_unrollILi128ELi4EZNS0_22gpu_kernel_impl_nocastIZZZNS0_23direct_copy_k` | elementwise_misc | 44.1 (9.0) | 29.3 (6.0) |
| (49 more) | | 532.2 | 300.3 |

### moe

| kernel | family | ovl4 us (calls) | on us (calls) |
|---|---|---|---|
| `mfma_moe1_silu_mul_afp8_wfp4_fp8_t64x256x256_pm1_fp8q_sort_async_gui_v2out_v33` | moe_experts | 5897.6 (40.0) | 5744.8 (40.0) |
| `gemm2_a4w4_port_hmax8192_imax2304_bm64_bn256_bk128_nt_atomic_a8_bhoist_apf_spart4x2_bf16lds_v2_biasabi7` | moe_experts | 3077.5 (40.0) | 3029.5 (40.0) |
| `_ZN5aiter22opus_moe_sorting_entryINS_30MoeSortingMultiPhaseKernel_P23INS_19MoeSortingProblemMpIifhLi16ELb1ELb0` | moe_experts | 398.9 (43.0) | 401.4 (43.0) |
| `_ZN5aiter22opus_moe_sorting_entryINS_32MoeSortingMultiPhaseKernel_P0_v2INS_19MoeSortingProblemMpIifhLi4ELb1ELb` | moe_experts | 214.2 (43.0) | 214.0 (43.0) |
| `_ZN5aiter21mxfp4_moe_sort_kernelILi256ELi32ELi24ELi32EEEvPhS1_PKiS3_iiiii` | moe_experts | 201.0 (40.6) | 200.5 (40.4) |
| `mfma_moe1_silu_mul_afp8_wfp4_bf16_t32x128x256_pm1_async_gui_v33` | moe_experts | 166.4 (3.0) | 159.7 (3.0) |
| `mfma_moe2_afp8_wfp4_bf16_cshuffle_t32x128x256_vscale_fix3_fp4opt_v1_pm1_abuffer` | moe_experts | 80.1 (3.0) | 77.8 (3.0) |
| `_ZN5aiter30fused_mx_quant_moe_sort_kernelIDF16bDB8_Li256ELi16EEEvPT0_PhPKT_PKiS9_PKfiiiiiiiii` | moe_experts | 20.5 (3.0) | 21.1 (3.0) |
| `_ZN5aiter30fused_mx_quant_moe_sort_kernelIDF16bDB8_Li256ELi32EEEvPT0_PhPKT_PKiS9_PKfiiiiiiiii` | moe_experts | 17.3 (2.4) | 18.3 (2.6) |
| `_ZN5aiter22opus_moe_sorting_entryINS_30MoeSortingMultiPhaseKernel_P23INS_19MoeSortingProblemMpIifiLi1ELb1ELb0E` | moe_experts | 0.2 (0.0) | - |
| (1 more) | | 0.1 | 0.0 |

### collective

| kernel | family | ovl4 us (calls) | on us (calls) |
|---|---|---|---|
| `_Z23ncclDevKernel_Generic_124ncclDevKernelArgsStorageILm4096EE` | collective | 3970.7 (48.0) | 4034.4 (48.0) |
| `_ZN5aiter13allgather_vecIDF16bLi4EEEvPNS_8RankDataENS_11RankSignalsEPNS_6SignalEPT_ii` | collective | 2351.6 (43.0) | 2148.2 (43.0) |

### router_topk

| kernel | family | ovl4 us (calls) | on us (calls) |
|---|---|---|---|
| `_ZN5aiter22topk_gating_kernel_optI12hip_bfloat16S1_Li384ELb1ELi0EEEvPKT_PKT0_PfPimiifii` | moe_router_topk | - | 290.8 (40.0) |
| `_ZN5aiter28topk_gating_kernel_opt_vwaveI12hip_bfloat16S1_Li384ELi1ELb1ELi0ELb0EEEvPKT_PKT0_PfPimiifiiPKi` | moe_router_topk | 201.0 (40.0) | - |
| `_ZN5aiter22topk_gating_kernel_optI12hip_bfloat16S1_Li128ELb1ELi0EEEvPKT_PKT0_PfPimiifii` | moe_router_topk | 14.8 (3.0) | 14.8 (3.0) |

### mhc

| kernel | family | ovl4 us (calls) | on us (calls) |
|---|---|---|---|
| `_hc_boundary_partial_kernel_gl_persist` | mhc_norm | 490.0 (60.3) | 495.5 (64.1) |
| `_rmsnorm_fake_quant_fp8_kernel` | mhc_norm | 207.2 (40.0) | 198.7 (40.0) |
| `_k2_kernel` | mhc_norm | 200.1 (38.7) | 166.8 (34.2) |
| `_k2_kernel_kw` | mhc_norm | 70.7 (13.7) | 198.3 (39.8) |
| `_hc_boundary_partial_kernel_gl_persist2` | mhc_norm | 127.2 (13.7) | 90.3 (9.9) |
| `_k2_kernel_kw2` | mhc_norm | 111.7 (21.6) | - |
| `_hc_mix_stats_partial_kernel` | mhc_norm | 86.2 (6.0) | 80.1 (6.0) |
| `_ZN5aiter15mhc_post_kernelIDF16bLi4ELi4ELi1024ELb0EEEvPT_S2_S2_PfS3_iiiii` | mhc_norm | 69.6 (12.0) | 75.2 (12.0) |
| `_rmsnorm_sinkhorn_kernel` | mhc_norm | 39.2 (6.0) | 48.1 (6.0) |
| `_ZN5aiter24add_rmsnorm_quant_kernelIDF16bDF16bLi256ELi24ELb0ELb0ELb1ELi1ELb0EEEvPT0_PT_PfS4_S4_S4_dbiiiiiiibb` | mhc_norm | 48.0 (9.0) | 47.5 (9.0) |
| (5 more) | | 134.0 | 105.8 |

### kv_write

| kernel | family | ovl4 us (calls) | on us (calls) |
|---|---|---|---|
| `_ZN6sglang26fused_k_norm_rope_flashmlaI14__hip_bfloat16Ll512ELl64ElLi8ELNS_11deepseek_v48KVLayoutE0ELb0ELb1EEE` | kv_write_rope_compress | 242.8 (40.0) | 240.6 (40.0) |
| `_ZN6sglang26fused_k_norm_rope_flashmlaI14__hip_bfloat16Ll512ELl64ElLi8ELNS_11deepseek_v48KVLayoutE0ELb0ELb0EEE` | kv_write_rope_compress | 29.7 (6.0) | 15.1 (3.0) |
| `_ZN6sglang22flash_c2_decode_kernelILNS_6C2ModeE1ELl512ELl64ELi7EliLNS_11deepseek_v48KVLayoutE0ELb0EEEvNS_21Com` | kv_write_rope_compress | 15.9 (3.0) | 15.9 (3.0) |
| `_ZN6sglang22flash_c1_decode_kernelILl512ELl64ELi8EliLNS_11deepseek_v48KVLayoutE0ELb0EEEvNS_21Compress1DecodePa` | kv_write_rope_compress | 5.3 (1.0) | 5.3 (1.0) |
| `_low_ratio_compression_metadata_kernel` | kv_write_rope_compress | 5.1 (1.0) | - |

### copy

| kernel | family | ovl4 us (calls) | on us (calls) |
|---|---|---|---|
| `__amd_rocclr_copyBuffer` | copy | 342.4 (67.6) | 321.5 (64.3) |

### sampling

| kernel | family | ovl4 us (calls) | on us (calls) |
|---|---|---|---|
| `_markov_sample_partial_kernel` | sampling_accept_draft_head | 110.1 (5.0) | 107.1 (5.0) |
| `softcap_inplace_logits_kernel` | sampling_accept_draft_head | 25.2 (1.0) | 24.4 (1.0) |
| `_markov_sample_finish_kernel` | sampling_accept_draft_head | 23.8 (5.0) | 24.2 (5.0) |
| `_verify_meta_kernel` | sampling_accept_draft_head | - | 19.8 (1.0) |
| `_medium_argmax_partial_kernel` | sampling_accept_draft_head | 14.9 (1.0) | 14.6 (1.0) |
| `_build_out_tokens_kernel` | sampling_accept_draft_head | 5.2 (1.0) | 5.3 (1.0) |
| `_medium_argmax_final_kernel` | sampling_accept_draft_head | 5.2 (1.0) | 5.2 (1.0) |
| `_finalize_accept_lens_kernel` | sampling_accept_draft_head | 4.9 (1.0) | 4.9 (1.0) |

### act_quant

| kernel | family | ovl4 us (calls) | on us (calls) |
|---|---|---|---|
| `_ZN5aiter37dynamic_per_group_scaled_quant_kernelIDF16bDB8_Li32ELi32ELb0ELi64ELb1ELb0ELi0ELb0ELb0ELb0ELb0ELb0EE` | act_quant | 227.4 (40.6) | 222.5 (40.4) |
| `_mxfp8_quant_kernel` | act_quant | 102.1 (19.0) | 98.5 (19.0) |

### act_silu

| kernel | family | ovl4 us (calls) | on us (calls) |
|---|---|---|---|
| `_silu_and_mul_clamp_kernel` | act_silu | 223.1 (43.0) | 216.6 (43.0) |

### engram

| kernel | family | ovl4 us (calls) | on us (calls) |
|---|---|---|---|
| `_engram_gather_kernel` | engram | 89.3 (2.0) | 86.2 (2.0) |
| `_engram_gate_kernel` | engram | 15.5 (2.0) | 14.9 (2.0) |
| `_engram_hash_kernel` | engram | 7.4 (1.0) | 7.4 (1.0) |
| `_engram_commit_history_kernel` | engram | 5.0 (1.0) | 5.1 (1.0) |

