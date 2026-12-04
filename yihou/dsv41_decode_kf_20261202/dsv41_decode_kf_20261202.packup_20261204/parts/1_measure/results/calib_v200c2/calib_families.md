["mfma_moe1_silu_mul_afp8_wfp4_fp8_t64x256x256_pm1_fp8q_sort_async_gui_v2out_v33", 40.0, 6.963083550000002, 171.52200000000002, "moe_mxfp4"]

## DRAFT: bs median [37.0, 38.0, 36.0, 36.0], GPU span ms/step per rank [2.66, 2.7, 2.67, 2.66], kernel ms/step sum 2.67
| family | ms/step (rank mean) | share |
|---|---|---|
| collective | 0.483 | 18.1% |
| gemm_bf16_hipblaslt | 0.396 | 14.9% |
| moe_experts | 0.353 | 13.3% |
| gemm_fp8_dense | 0.344 | 12.9% |
| elementwise_misc | 0.305 | 11.4% |
| mhc_norm | 0.252 | 9.5% |
| sampling_accept_draft_head | 0.148 | 5.6% |
| wo_a_batched | 0.127 | 4.8% |
| act_quant | 0.098 | 3.7% |
| sparse_attention | 0.084 | 3.1% |
| copy | 0.025 | 0.9% |
| act_silu | 0.016 | 0.6% |
| kv_write_rope_compress | 0.015 | 0.6% |
| moe_router_topk | 0.015 | 0.6% |
| other | 0.005 | 0.2% |

## VERIFY: bs median [37.0, 38.0, 36.0, 36.0], GPU span ms/step per rank [33.54, 33.51, 33.53, 33.54], kernel ms/step sum 33.46
| family | ms/step (rank mean) | share |
|---|---|---|
| moe_experts | 11.334 | 33.9% |
| collective | 6.794 | 20.3% |
| gemm_fp8_dense | 4.455 | 13.3% |
| sparse_attention | 2.813 | 8.4% |
| mhc_norm | 2.058 | 6.2% |
| elementwise_misc | 1.279 | 3.8% |
| wo_a_batched | 0.945 | 2.8% |
| gemm_bf16_hipblaslt | 0.943 | 2.8% |
| indexer_logits_q | 0.679 | 2.0% |
| indexer_topk_select | 0.480 | 1.4% |
| act_quant | 0.463 | 1.4% |
| moe_router_topk | 0.315 | 0.9% |
| kv_write_rope_compress | 0.263 | 0.8% |
| copy | 0.237 | 0.7% |
| act_silu | 0.210 | 0.6% |
| engram | 0.140 | 0.4% |
| other | 0.051 | 0.2% |
