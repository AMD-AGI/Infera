| run | rc | step ms p50 | mean | accept | overlay hits (rank-0 pid sample) |
|---|---|---|---|---|---|
| abr3o_b8_1_A | 0 | 21.163 | 21.163 | 3.569 | - |
| abr3o_b8_2_moe-indexer-smla-mhc-gemm-topk | 0 | 19.368 | 19.389 | 3.569 | {"smla_orig_is_commit": 1, "gemm": 1464, "smla_orig_swa_only_n48": 12, "mhc_boundary": 444, "mhc_norm": 444, "topk": 320, "moe_R192": 240, "idx_plain": 33, "smla_n48": 228, "idx_source": 3, "idx_page8": 12, "smla_orig_swa_only_n40": 9, "topk_orig_e128": 9, "moe_orig_rows": 89, "idx_extend": 16, "smla_orig_big_nb1024": 40} |
| abr3o_b32_1_moe-indexer-smla-mhc-gemm-topk | 0 | 31.321 | 31.398 | 3.569 | {"smla_orig_is_commit": 1, "gemm": 1464, "smla_orig_swa_only_n192": 12, "mhc_boundary": 444, "mhc_norm": 444, "mhc_norm_rowxcd": 444, "topk": 560, "moe_R768": 240, "idx_plain": 33, "smla_gen_n192": 228, "idx_source": 3, "idx_page8": 12, "smla_orig_swa_only_n160": 9, "topk_orig_e128": 9, "moe_orig_rows": 329, "idx_extend": 64, "smla_orig_big_nb1024": 160} |
| abr3o_b32_2_A | 0 | 33.688 | 33.739 | 3.569 | - |
| abr3o_b32_3_A | 0 | 33.64 | 33.66 | 3.569 | - |
| abr3o_b32_4_moe-indexer-smla-mhc-gemm-topk | 0 | 31.284 | 31.307 | 3.569 | {"smla_orig_is_commit": 1, "gemm": 1464, "smla_orig_swa_only_n192": 12, "mhc_boundary": 444, "mhc_norm": 444, "mhc_norm_rowxcd": 444, "topk": 560, "moe_R768": 240, "idx_plain": 33, "smla_gen_n192": 228, "idx_source": 3, "idx_page8": 12, "smla_orig_swa_only_n160": 9, "topk_orig_e128": 9, "moe_orig_rows": 329, "idx_extend": 64, "smla_orig_big_nb1024": 160} |
| abr3o_b40_1_moe-indexer-smla-mhc-gemm-topk | 0 | 34.814 | 34.853 | 3.569 | {"smla_orig_is_commit": 1, "gemm": 1464, "smla_orig_swa_only_n240": 12, "mhc_boundary": 444, "mhc_norm": 444, "mhc_norm_rowxcd": 444, "topk": 640, "moe_R960": 240, "idx_plain": 33, "smla_gen_n240": 228, "idx_source": 3, "idx_page8": 12, "smla_orig_swa_only_n200": 9, "topk_orig_e128": 9, "moe_orig_rows": 409, "idx_extend": 80, "smla_orig_big_nb1024": 200} |
| abr3o_b40_2_A | 0 | 37.515 | 37.563 | 3.569 | - |

| B/rank | arm | runs | step ms (mean of mirrored p50) | delta vs A |
|---|---|---|---|---|
| 8 | A | 1 | 21.163 | +0.00% |
| 8 | moe-indexer-smla-mhc-gemm-topk | 1 | 19.368 | -8.48% |
| 32 | moe-indexer-smla-mhc-gemm-topk | 2 | 31.303 | -7.01% |
| 32 | A | 2 | 33.664 | +0.00% |
| 40 | moe-indexer-smla-mhc-gemm-topk | 1 | 34.814 | -7.20% |
| 40 | A | 1 | 37.515 | +0.00% |
