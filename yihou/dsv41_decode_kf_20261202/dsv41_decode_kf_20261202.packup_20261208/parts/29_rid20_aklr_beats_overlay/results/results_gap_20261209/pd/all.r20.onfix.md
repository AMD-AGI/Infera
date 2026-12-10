# AKLR e2e all run 20, c320, AKLR image, arms: onfix
op=all arm=forces ids=deepseek_v4_hc_boundary_norm_mxfp8@1.0,dsv4_indexer_plain_verify@1.0,dsv4_indexer_reindex_verify@1.0,dsv4_indexer_source_verify@1.0,dsv4_sparse_decode@1.0,fused_moe@1.0,mxfp8_linear@1.0 AKLR_DISABLE=0 src=/mnt/m2m_nobackup/yihou/aklr_node/onfix_20261210/AKLR_onfix head=07e5737c96c9d553d3bab53034ecda42771f3a70 img=lmsysorg/sglang:v0.5.23-rocm10-mi35x@sha256:cff45eca86da10fbe140f85df196ef241e932bbae8036afa45942e633c3ed6c5

| metric | onfix |
|---|---|
| tok/s/GPU | 195,129.08 |
| out tok/s/GPU | 1,455.36 |
| TPOT p50 ms | 8.39 |
| TPOT p90 ms | 9.86 |
| ITL p50 ms | 8.39 |
| ITL p90 ms | 9.86 |
| intvty p50 | 92.83 |
| TTFT p50 s | 1.12 |
| TTFT p90 s | 1.94 |
| qps mean | 11.94 |
| OSL mean | 977.52 |
| duration s | 1,229.99 |

s16-gm20-2p1d4-stickyp2-mr1024-m085d084: window 16:51:32+1200.0s lines=4421 running mean=23.0 gen_tput/rank mean=2879 accept mean=3.507 step_ms median=27.79
   running   1-20   n=1473 step_ms median= 20.93 mean= 76.33 accept mean=3.504
   running  21-40   n=2862 step_ms median= 29.08 mean= 29.54 accept mean=3.507
   running  41-64   n=  86 step_ms median= 38.03 mean= 49.81 accept mean=3.540

## AKLR serving on D, arm onfix (AKLR_TRACE, distinct points per process)
## /n/s16-gm20-2p1d4-stickyp2-mr1024-m085d084/d0/server.log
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
| dsv4_sparse_decode@1.0 (PR) | 164 | 156 | no_workload 152, not_qualified 4 | dsv4_sparse_decode_inv_rope_pos_padded_pages_n_heads64_page_size256_n_indices128_extra_page_size128_n_extra_indices512 164 |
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
| dsv4_sparse_decode_inv_rope_pos_padded_pages_n_heads64_page_size256_n_indices128_extra_page_size128_n_extra_indices512 | dsv4_sparse_decode@1.0 | triton | PR | 164 |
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
