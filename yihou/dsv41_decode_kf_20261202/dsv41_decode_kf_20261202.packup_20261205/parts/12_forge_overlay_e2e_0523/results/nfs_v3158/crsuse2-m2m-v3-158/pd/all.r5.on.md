# AKLR e2e all run 5, c320, AKLR image, arms: on
op=all arm=on ids=deepseek_v4_hc_boundary_norm_mxfp8@1.0,dsv4_indexer_plain_verify@1.0,dsv4_indexer_reindex_verify@1.0,dsv4_indexer_source_verify@1.0,dsv4_sparse_decode@1.0,fused_moe@1.0,mxfp8_linear@1.0 AKLR_DISABLE=0 src=/mnt/m2m_nobackup/yihou/aklr_node/src/all.pr.20261205-035013 head=c5d8d2ae6e751095da7142deb75feceb734327e9 img=lmsysorg/sglang:v0.5.23-rocm10-mi35x@sha256:cff45eca86da10fbe140f85df196ef241e932bbae8036afa45942e633c3ed6c5

| metric | on |
|---|---|
| tok/s/GPU | 192,035.29 |
| out tok/s/GPU | 1,438.08 |
| TPOT p50 ms | 9.19 |
| TPOT p90 ms | 10.65 |
| ITL p50 ms | 9.19 |
| ITL p90 ms | 10.65 |
| intvty p50 | 87.92 |
| TTFT p50 s | 1.03 |
| TTFT p90 s | 1.84 |
| qps mean | 11.82 |
| OSL mean | 975.06 |
| duration s | 1,225.71 |

s16-aln5-2p1d4-stickyp2-mr1024-m085d084: window 04:24:53+1200.0s lines=4152 running mean=24.2 gen_tput/rank mean=2794 accept mean=3.507 step_ms median=30.22
   running   1-20   n=1381 step_ms median= 21.99 mean= 81.74
   running  21-40   n=2676 step_ms median= 31.87 mean= 32.16
   running  41-64   n=  95 step_ms median= 39.14 mean= 40.02

## AKLR serving on D, arm on (AKLR_TRACE, distinct points per process)
## /n/s16-aln5-2p1d4-stickyp2-mr1024-m085d084/d0/server.log
processes with [aklr op] lines: 4
  hook line: ...da_verify_gfx950.kda_verify_gfx950, sglang.srt.models.deepseek_common.attention_forward_methods.forward_mla_rocm.rocm_absorb_v_bmm, outside their version policy

| contract | served points | fallback points | fallback reasons | kernels served |
|---|---|---|---|---|
| deepseek_v4_hc_boundary@1.0 | 68 | 136 | not_measured 72, no_workload 64 | deepseek_v4_hc_boundary_hc_mult4_hidden_size5120_n_mix24_n_slices160 68 |
| deepseek_v4_hc_boundary_norm_mxfp8@1.0 (PR) | 72 | 132 | no_workload 120, inaccurate 12 | deepseek_v4_hc_boundary_norm_mxfp8_hc_mult4_hidden_size5120_n_mix24 72 |
| deepseek_v4_hc_boundary_post@1.0 | 68 | 64 | no_workload 64 | deepseek_v4_hc_boundary_post_hc_mult4_hidden_size5120_n_mix24_n_slices160 68 |
| deepseek_v4_hc_sinkhorn@1.0 | 0 | 204 | no_workload 204 | - |
| deepseek_v4_wo_a_mxfp8@1.0 | 0 | 204 | no_workload 204 | - |
| dsv4_compression_metadata@1.0 | 0 | 4 | no_workload 4 | - |
| dsv4_indexer_plain_verify@1.0 (PR) | 0 | 192 | no_workload 188, out_of_contract 4 | - |
| dsv4_indexer_reindex_verify@1.0 (PR) | 68 | 124 | no_workload 120, out_of_contract 4 | dsv4_indexer_reindex_verify_n_heads32_topk512_topk_blocks2048 68 |
| dsv4_indexer_source_verify@1.0 (PR) | 0 | 192 | no_workload 188, out_of_contract 4 | - |
| dsv4_sparse_decode@1.0 (PR) | 0 | 0 | - | - |
| fused_moe@1.0 (PR) | 12 | 192 | no_workload 120, not_qualified 72 | fused_moe_interleave_has_expert_mask_has_swiglu_limit_gate_up_interleaved_model_dim5120_n_experts96_topk6_inter_dim2304_global_experts384 12 |
| mxfp8_linear@1.0 (PR) | 272 | 2630 | no_workload 2610, not_qualified 20 | mxfp8_linear_n1792_k5120 272 |

| served schema | contract | language | origin | served points |
|---|---|---|---|---|
| deepseek_v4_hc_boundary_hc_mult4_hidden_size5120_n_mix24_n_slices160 | deepseek_v4_hc_boundary@1.0 | triton | main | 68 |
| deepseek_v4_hc_boundary_norm_mxfp8_hc_mult4_hidden_size5120_n_mix24 | deepseek_v4_hc_boundary_norm_mxfp8@1.0 | triton | PR | 72 |
| deepseek_v4_hc_boundary_post_hc_mult4_hidden_size5120_n_mix24_n_slices160 | deepseek_v4_hc_boundary_post@1.0 | triton | main | 68 |
| dsv4_indexer_reindex_verify_n_heads32_topk512_topk_blocks2048 | dsv4_indexer_reindex_verify@1.0 | flydsl | PR | 68 |
| fused_moe_interleave_has_expert_mask_has_swiglu_limit_gate_up_interleaved_model_dim5120_n_experts96_topk6_inter_dim2304_global_experts384 | fused_moe@1.0 | flydsl | PR | 12 |
| mxfp8_linear_n1792_k5120 | mxfp8_linear@1.0 | triton | PR | 272 |

main (non-PR) schemas served: 2 -> run arm main

| plugin target | results |
|---|---|
| _hc_boundary_partials | fallback:out_of_contract 4, fallback:no_workload 4, served 4, fallback:not_measured 4 |
| aiter_mxfp8_blockscaled_linear | fallback:no_workload 4, fallback:not_qualified 4, served 4 |
| aiter_sparse_decode_fwd | fallback:out_of_contract 4, served 4, fallback:no_workload 4 |
| forward_normal | fallback:out_of_contract 4 |
| hc_boundary_fused_deferred | fallback:out_of_contract 4, served 4 |
| hc_mix_reduce_sinkhorn_vec | fallback:no_workload 4 |
| init_compression_metadata | fallback:no_workload 4 |
| low_ratio_index_topk_hip_decode | fallback:out_of_contract 4, fallback:no_workload 4, served 4 |
| run | fallback:no_workload 4, fallback:not_qualified 4, served 4, fallback:out_of_contract 4 |
| select_experts | fallback:out_of_contract 4 |
| wo_a_fp8_grid_matmul | fallback:no_workload 4, fallback:out_of_contract 4 |

PR contracts with NO served point: dsv4_indexer_plain_verify@1.0, dsv4_indexer_source_verify@1.0, dsv4_sparse_decode@1.0
