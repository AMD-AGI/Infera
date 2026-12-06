| run | rc | step ms p50 | accept | idx_* hits | topk hits (covered / orig) | arm check |
|---|---|---|---|---|---|---|
| abr3n_b32_l128k_1_moe-indexer-smla-mhc-gemm | 0 | 31.435 | 3.569 | 448 | 0 / 0 | OK |
| abr3n_b32_l128k_1_moe-indexer-smla-mhc-gemm-topk | 0 | 31.29 | 3.569 | 448 | 2240 / 36 | OK |
| abr3n_b32_l128k_1_moe-smla-mhc-gemm-topk | 0 | 31.457 | 3.569 | 0 | 2240 / 36 | OK |
| abr3n_b32_l128k_2_moe-indexer-smla-mhc-gemm | 0 | 31.488 | 3.569 | 448 | 0 / 0 | OK |
| abr3n_b32_l128k_2_moe-indexer-smla-mhc-gemm-topk | 0 | 31.364 | 3.569 | 448 | 2240 / 36 | OK |
| abr3n_b32_l128k_2_moe-smla-mhc-gemm-topk | 0 | 31.52 | 3.569 | 0 | 2240 / 36 | OK |
| abr3n_b32_l128k_3_moe-indexer-smla-mhc-gemm | 0 | 31.469 | 3.569 | 448 | 0 / 0 | OK |
| abr3n_b32_l128k_3_moe-indexer-smla-mhc-gemm-topk | 0 | 31.305 | 3.569 | 448 | 2240 / 36 | OK |
| abr3n_b32_l128k_3_moe-smla-mhc-gemm-topk | 0 | 31.504 | 3.569 | 0 | 2240 / 36 | OK |

| B | L | X ms (n, min-max) | Xi ms (n) | Xt ms (n) | indexer saves ms (%) | topk saves ms (%) |
|---|---|---|---|---|---|---|
| 32 | 128k | 31.320 (3, 31.290-31.364) | 31.494 (3) | 31.464 (3) | +0.174 (+0.56%) | +0.145 (+0.46%) |
