# A (production aiter 581579ab) vs C (aiter main 826369e9a + flydsl 0.5.5 drop-in), tool3 B32/rank L128k, profiled steps 40-44, 4 ranks

Derived on 2026-12-04 from kernels_A.txt / kernels_C.txt in this dir (join of the '## families' sections). Single pair (one A run, one C run).
Validity: redo.log shows arm A aiter_imports main=0 image=37, arm C main=39 image=0.

| family | A us/step | C us/step | C-A us/step |
|---|---|---|---|
| moe_router_topk | 316.8 | 203.4 | -113.4 |
| elementwise_misc | 1503.8 | 1481.5 | -22.3 |
| sparse_attention | 2687.0 | 2670.4 | -16.6 |
| mhc_norm | 2098.0 | 2089.5 | -8.5 |
| act_quant | 485.9 | 480.7 | -5.2 |
| act_silu | 193.5 | 189.9 | -3.6 |
| sampling_accept_draft_head | 159.3 | 156.7 | -2.6 |
| wo_a_batched | 911.9 | 909.3 | -2.6 |
| engram | 102.1 | 99.8 | -2.3 |
| copy | 209.5 | 208.1 | -1.4 |
| indexer_logits_q | 477.6 | 476.4 | -1.2 |
| indexer_topk_select | 211.7 | 211.1 | -0.6 |
| kv_write_rope_compress | 283.5 | 283.0 | -0.5 |
| other | 95.8 | 98.6 | +2.8 |
| gemm_bf16_hipblaslt | 1232.6 | 1237.0 | +4.4 |
| gemm_fp8_dense | 4422.0 | 4430.8 | +8.8 |
| moe_experts | 11553.4 | 11642.1 | +88.7 |
| collective | 5486.3 | 5748.8 | +262.5 |

Totals (kernel_busy_us_per_step mean): A mean=32430.8, C mean=32617.2.
