# AKLR e2e all run 15, c320, AKLR image, arms: on forces
op=all arm=on ids=deepseek_v4_hc_boundary_norm_mxfp8@1.0,dsv4_indexer_plain_verify@1.0,dsv4_indexer_reindex_verify@1.0,dsv4_indexer_source_verify@1.0,dsv4_sparse_decode@1.0,fused_moe@1.0,mxfp8_linear@1.0 AKLR_DISABLE=0 src=/mnt/m2m_nobackup/yihou/aklr_node/src/gap_r15.on head=648f7597aacf9d247d7300a2e364d95a12c4a883 img=lmsysorg/sglang:v0.5.23-rocm10-mi35x@sha256:cff45eca86da10fbe140f85df196ef241e932bbae8036afa45942e633c3ed6c5
op=all arm=forces ids=deepseek_v4_hc_boundary_norm_mxfp8@1.0,dsv4_indexer_plain_verify@1.0,dsv4_indexer_reindex_verify@1.0,dsv4_indexer_source_verify@1.0,dsv4_sparse_decode@1.0,fused_moe@1.0,mxfp8_linear@1.0 AKLR_DISABLE=0 src=/mnt/m2m_nobackup/yihou/aklr_node/src/gap_r15.on head=648f7597aacf9d247d7300a2e364d95a12c4a883 img=lmsysorg/sglang:v0.5.23-rocm10-mi35x@sha256:cff45eca86da10fbe140f85df196ef241e932bbae8036afa45942e633c3ed6c5

| metric | on | forces |
|---|---|---|
| tok/s/GPU | 193,123.42 | 196,167.77 |
| out tok/s/GPU | 1,442.86 | 1,460.05 |
| TPOT p50 ms | 8.82 | 8.28 |
| TPOT p90 ms | 10.70 | 10.27 |
| ITL p50 ms | 8.82 | 8.28 |
| ITL p90 ms | 10.70 | 10.27 |
| intvty p50 | 89.77 | 94.61 |
| TTFT p50 s | 1.03 | 1.02 |
| TTFT p90 s | 1.77 | 1.73 |
| qps mean | 11.85 | 11.96 |
| OSL mean | 974.96 | 977.27 |
| duration s | 1,227.94 | 1,229.66 |

s16-gn15-2p1d4-stickyp2-mr1024-m085d084: window 15:14:50+1200.0s lines=4248 running mean=23.7 gen_tput/rank mean=2830 accept mean=3.514 step_ms median=29.15
   running   1-20   n=1423 step_ms median= 21.17 mean= 78.81 accept mean=3.514
   running  21-40   n=2702 step_ms median= 30.67 mean= 31.09 accept mean=3.514
   running  41-64   n= 123 step_ms median= 38.62 mean= 49.11 accept mean=3.519
s16-gs15-2p1d4-stickyp2-mr1024-m085d084: window 16:13:06+1200.0s lines=4401 running mean=23.2 gen_tput/rank mean=2889 accept mean=3.515 step_ms median=27.80
   running   1-20   n=1420 step_ms median= 21.25 mean= 84.37 accept mean=3.520
   running  21-40   n=2866 step_ms median= 28.85 mean= 29.32 accept mean=3.514
   running  41-64   n= 115 step_ms median= 38.03 mean= 45.45 accept mean=3.488

accept mean per arm (window), vs s16-gn15-2p1d4-stickyp2-mr1024-m085d084; tolerance 0.02:
   s16-gn15-2p1d4-stickyp2-mr1024-m085d084: accept=3.514 diff=+0.000 ok
   s16-gs15-2p1d4-stickyp2-mr1024-m085d084: accept=3.515 diff=+0.001 ok

## AKLR serving on D, arm on (AKLR_TRACE, distinct points per process)
## /n/s16-gn15-2p1d4-stickyp2-mr1024-m085d084/d0/server.log
processes with [aklr op] lines: 4
  hook line: ...da_verify_gfx950.kda_verify_gfx950, sglang.srt.models.deepseek_common.attention_forward_methods.forward_mla_rocm.rocm_absorb_v_bmm, outside their version policy

| contract | served points | fallback points | fallback reasons | kernels served |
|---|---|---|---|---|
| deepseek_v4_hc_boundary@1.0 | 140 | 64 | no_workload 64 | deepseek_v4_hc_boundary_hc_mult4_hidden_size5120_n_mix24_n_slices160 140 |
| deepseek_v4_hc_boundary_norm_mxfp8@1.0 (PR) | 84 | 120 | no_workload 120 | deepseek_v4_hc_boundary_norm_mxfp8_hc_mult4_hidden_size5120_n_mix24 84 |
| deepseek_v4_hc_boundary_post@1.0 | 56 | 64 | no_workload 64 | deepseek_v4_hc_boundary_post_hc_mult4_hidden_size5120_n_mix24_n_slices80 56 |
| deepseek_v4_hc_sinkhorn@1.0 | 0 | 204 | no_workload 204 | - |
| deepseek_v4_wo_a_mxfp8@1.0 | 0 | 204 | no_workload 204 | - |
| dsv4_compression_metadata@1.0 | 0 | 4 | no_workload 4 | - |
| dsv4_indexer_plain_verify@1.0 (PR) | 68 | 124 | no_workload 120, out_of_contract 4 | dsv4_indexer_plain_verify_n_heads32_table_columns16452_topk512 68 |
| dsv4_indexer_reindex_verify@1.0 (PR) | 68 | 124 | no_workload 120, out_of_contract 4 | dsv4_indexer_reindex_verify_n_heads32_topk512_topk_blocks2048 68 |
| dsv4_indexer_source_verify@1.0 (PR) | 68 | 124 | no_workload 120, out_of_contract 4 | dsv4_indexer_source_verify_n_heads32_table_columns16452_topk512_topk_blocks2048 68 |
| dsv4_sparse_decode@1.0 (PR) | 40 | 280 | no_workload 236, not_qualified 32, inaccurate 12 | dsv4_sparse_decode_inv_rope_pos_padded_pages_n_heads64_page_size256_n_indices128_extra_page_size128_n_extra_indices512 40 |
| fused_moe@1.0 (PR) | 8 | 196 | no_workload 120, not_qualified 76 | fused_moe_interleave_has_expert_mask_has_swiglu_limit_gate_up_interleaved_model_dim5120_n_experts96_topk6_inter_dim2304_global_experts384 8 |
| mxfp8_linear@1.0 (PR) | 0 | 0 | - | - |

| served schema | contract | language | origin | served points |
|---|---|---|---|---|
| deepseek_v4_hc_boundary_hc_mult4_hidden_size5120_n_mix24_n_slices160 | deepseek_v4_hc_boundary@1.0 | triton | main | 140 |
| deepseek_v4_hc_boundary_norm_mxfp8_hc_mult4_hidden_size5120_n_mix24 | deepseek_v4_hc_boundary_norm_mxfp8@1.0 | triton | PR | 84 |
| deepseek_v4_hc_boundary_post_hc_mult4_hidden_size5120_n_mix24_n_slices80 | deepseek_v4_hc_boundary_post@1.0 | triton | main | 56 |
| dsv4_indexer_plain_verify_n_heads32_table_columns16452_topk512 | dsv4_indexer_plain_verify@1.0 | flydsl | PR | 68 |
| dsv4_indexer_reindex_verify_n_heads32_topk512_topk_blocks2048 | dsv4_indexer_reindex_verify@1.0 | flydsl | PR | 68 |
| dsv4_indexer_source_verify_n_heads32_table_columns16452_topk512_topk_blocks2048 | dsv4_indexer_source_verify@1.0 | flydsl | PR | 68 |
| dsv4_sparse_decode_inv_rope_pos_padded_pages_n_heads64_page_size256_n_indices128_extra_page_size128_n_extra_indices512 | dsv4_sparse_decode@1.0 | triton | PR | 40 |
| fused_moe_interleave_has_expert_mask_has_swiglu_limit_gate_up_interleaved_model_dim5120_n_experts96_topk6_inter_dim2304_global_experts384 | fused_moe@1.0 | flydsl | PR | 8 |

main (non-PR) schemas served: 2 -> run arm main

| plugin target | results |
|---|---|
| _apply_wo_a_bf16_matmul | fallback:out_of_contract 4 |
| _hc_boundary_partials | fallback:out_of_contract 4, fallback:no_workload 4, served 4 |
| aiter_mxfp8_blockscaled_linear | fallback:out_of_contract 4 |
| aiter_sparse_decode_fwd | fallback:out_of_contract 4, served 4, fallback:no_workload 4 |
| forward_normal | fallback:out_of_contract 4 |
| hc_boundary_fused_deferred | fallback:out_of_contract 4, served 4 |
| hc_mix_reduce_sinkhorn_vec | fallback:no_workload 4 |
| init_compression_metadata | fallback:no_workload 4 |
| low_ratio_index_topk_hip_decode | fallback:out_of_contract 4, fallback:no_workload 4, served 4 |
| run | fallback:no_workload 4, fallback:not_qualified 4, served 4, fallback:out_of_contract 4 |
| select_experts | fallback:out_of_contract 4 |
| wo_a_fp8_grid_matmul | fallback:no_workload 4, fallback:out_of_contract 4 |

PR contracts with NO served point: mxfp8_linear@1.0

## AKLR serving on D, arm forces (AKLR_TRACE, distinct points per process)
## /n/s16-gs15-2p1d4-stickyp2-mr1024-m085d084/d0/server.log
processes with [aklr op] lines: 4
  hook line: ...da_verify_gfx950.kda_verify_gfx950, sglang.srt.models.deepseek_common.attention_forward_methods.forward_mla_rocm.rocm_absorb_v_bmm, outside their version policy

| contract | served points | fallback points | fallback reasons | kernels served |
|---|---|---|---|---|
| deepseek_v4_hc_boundary@1.0 | 140 | 64 | no_workload 64 | deepseek_v4_hc_boundary_hc_mult4_hidden_size5120_n_mix24_n_slices160 140 |
| deepseek_v4_hc_boundary_norm_mxfp8@1.0 (PR) | 84 | 120 | no_workload 120 | deepseek_v4_hc_boundary_norm_mxfp8_hc_mult4_hidden_size5120_n_mix24 84 |
| deepseek_v4_hc_boundary_post@1.0 | 56 | 64 | no_workload 64 | deepseek_v4_hc_boundary_post_hc_mult4_hidden_size5120_n_mix24_n_slices80 56 |
| deepseek_v4_hc_sinkhorn@1.0 | 0 | 204 | no_workload 204 | - |
| deepseek_v4_wo_a_mxfp8@1.0 | 0 | 204 | no_workload 204 | - |
| dsv4_compression_metadata@1.0 | 0 | 4 | no_workload 4 | - |
| dsv4_indexer_plain_verify@1.0 (PR) | 68 | 124 | no_workload 120, out_of_contract 4 | dsv4_indexer_plain_verify_n_heads32_table_columns16452_topk512 68 |
| dsv4_indexer_reindex_verify@1.0 (PR) | 68 | 124 | no_workload 120, out_of_contract 4 | dsv4_indexer_reindex_verify_n_heads32_topk512_topk_blocks2048 68 |
| dsv4_indexer_source_verify@1.0 (PR) | 68 | 124 | no_workload 120, out_of_contract 4 | dsv4_indexer_source_verify_n_heads32_table_columns16452_topk512_topk_blocks2048 68 |
| dsv4_sparse_decode@1.0 (PR) | 84 | 236 | no_workload 236 | dsv4_sparse_decode_inv_rope_pos_padded_pages_n_heads64_page_size256_n_indices128_extra_page_size128_n_extra_indices512 84 |
| fused_moe@1.0 (PR) | 8 | 196 | no_workload 120, not_qualified 76 | fused_moe_interleave_has_expert_mask_has_swiglu_limit_gate_up_interleaved_model_dim5120_n_experts96_topk6_inter_dim2304_global_experts384 8 |
| mxfp8_linear@1.0 (PR) | 0 | 0 | - | - |

| served schema | contract | language | origin | served points |
|---|---|---|---|---|
| deepseek_v4_hc_boundary_hc_mult4_hidden_size5120_n_mix24_n_slices160 | deepseek_v4_hc_boundary@1.0 | triton | main | 140 |
| deepseek_v4_hc_boundary_norm_mxfp8_hc_mult4_hidden_size5120_n_mix24 | deepseek_v4_hc_boundary_norm_mxfp8@1.0 | triton | PR | 84 |
| deepseek_v4_hc_boundary_post_hc_mult4_hidden_size5120_n_mix24_n_slices80 | deepseek_v4_hc_boundary_post@1.0 | triton | main | 56 |
| dsv4_indexer_plain_verify_n_heads32_table_columns16452_topk512 | dsv4_indexer_plain_verify@1.0 | flydsl | PR | 68 |
| dsv4_indexer_reindex_verify_n_heads32_topk512_topk_blocks2048 | dsv4_indexer_reindex_verify@1.0 | flydsl | PR | 68 |
| dsv4_indexer_source_verify_n_heads32_table_columns16452_topk512_topk_blocks2048 | dsv4_indexer_source_verify@1.0 | flydsl | PR | 68 |
| dsv4_sparse_decode_inv_rope_pos_padded_pages_n_heads64_page_size256_n_indices128_extra_page_size128_n_extra_indices512 | dsv4_sparse_decode@1.0 | triton | PR | 84 |
| fused_moe_interleave_has_expert_mask_has_swiglu_limit_gate_up_interleaved_model_dim5120_n_experts96_topk6_inter_dim2304_global_experts384 | fused_moe@1.0 | flydsl | PR | 8 |

main (non-PR) schemas served: 2 -> run arm main

| plugin target | results |
|---|---|
| _apply_wo_a_bf16_matmul | fallback:out_of_contract 4 |
| _hc_boundary_partials | fallback:out_of_contract 4, fallback:no_workload 4, served 4 |
| aiter_mxfp8_blockscaled_linear | fallback:out_of_contract 4 |
| aiter_sparse_decode_fwd | fallback:out_of_contract 4, served 4, fallback:no_workload 4 |
| forward_normal | fallback:out_of_contract 4 |
| hc_boundary_fused_deferred | fallback:out_of_contract 4, served 4 |
| hc_mix_reduce_sinkhorn_vec | fallback:no_workload 4 |
| init_compression_metadata | fallback:no_workload 4 |
| low_ratio_index_topk_hip_decode | fallback:out_of_contract 4, fallback:no_workload 4, served 4 |
| run | fallback:no_workload 4, fallback:not_qualified 4, served 4, fallback:out_of_contract 4 |
| select_experts | fallback:out_of_contract 4 |
| wo_a_fp8_grid_matmul | fallback:no_workload 4, fallback:out_of_contract 4 |

PR contracts with NO served point: mxfp8_linear@1.0
