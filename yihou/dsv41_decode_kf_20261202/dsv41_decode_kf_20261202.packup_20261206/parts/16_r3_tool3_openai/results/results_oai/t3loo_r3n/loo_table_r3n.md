| run | step ms p50 (iter>3) | accept |
|---|---|---|
| abr3n_b32_l128k_1_moe-indexer-smla-mhc-gemm | 31.435 | 3.569 |
| abr3n_b32_l128k_1_moe-indexer-smla-mhc-gemm-topk | 31.290 | 3.569 |
| abr3n_b32_l128k_1_moe-smla-mhc-gemm-topk | 31.457 | 3.569 |
| abr3n_b32_l128k_2_moe-indexer-smla-mhc-gemm | 31.488 | 3.569 |
| abr3n_b32_l128k_2_moe-indexer-smla-mhc-gemm-topk | 31.364 | 3.569 |
| abr3n_b32_l128k_2_moe-smla-mhc-gemm-topk | 31.520 | 3.569 |
| abr3n_b32_l128k_3_moe-indexer-smla-mhc-gemm | 31.469 | 3.569 |
| abr3n_b32_l128k_3_moe-indexer-smla-mhc-gemm-topk | 31.305 | 3.569 |
| abr3n_b32_l128k_3_moe-smla-mhc-gemm-topk | 31.504 | 3.569 |

| arm | reps | mean p50 ms | min-max | delta vs X ms |
|---|---|---|---|---|
| moe-indexer-smla-mhc-gemm | 3 | 31.464 | 31.435-31.488 | +0.145 |
| moe-indexer-smla-mhc-gemm-topk | 3 | 31.320 | 31.290-31.364 | +0.000 |
| moe-smla-mhc-gemm-topk | 3 | 31.494 | 31.457-31.520 | +0.174 |
