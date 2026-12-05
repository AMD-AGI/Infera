# AKLR e2e all run 6, c320, AKLR image, arms: off on
op=all arm=off ids=deepseek_v4_hc_boundary_norm_mxfp8@1.0,dsv4_indexer_plain_verify@1.0,dsv4_indexer_reindex_verify@1.0,dsv4_indexer_source_verify@1.0,dsv4_sparse_decode@1.0,fused_moe@1.0,mxfp8_linear@1.0 AKLR_DISABLE=deepseek_v4_hc_boundary_norm_mxfp8@1.0,dsv4_indexer_plain_verify@1.0,dsv4_indexer_reindex_verify@1.0,dsv4_indexer_source_verify@1.0,dsv4_sparse_decode@1.0,fused_moe@1.0,mxfp8_linear@1.0 src=/mnt/m2m_nobackup/yihou/aklr_node/src/all.pr.20261205-045223 head=648f7597aacf9d247d7300a2e364d95a12c4a883 img=lmsysorg/sglang:v0.5.23-rocm10-mi35x@sha256:cff45eca86da10fbe140f85df196ef241e932bbae8036afa45942e633c3ed6c5
op=all arm=on ids=deepseek_v4_hc_boundary_norm_mxfp8@1.0,dsv4_indexer_plain_verify@1.0,dsv4_indexer_reindex_verify@1.0,dsv4_indexer_source_verify@1.0,dsv4_sparse_decode@1.0,fused_moe@1.0,mxfp8_linear@1.0 AKLR_DISABLE=0 src=/mnt/m2m_nobackup/yihou/aklr_node/src/all.pr.20261205-045223 head=648f7597aacf9d247d7300a2e364d95a12c4a883 img=lmsysorg/sglang:v0.5.23-rocm10-mi35x@sha256:cff45eca86da10fbe140f85df196ef241e932bbae8036afa45942e633c3ed6c5

| metric | off | on |
|---|---|---|
| tok/s/GPU | 192,914.23 | 193,782.99 |
| out tok/s/GPU | 1,441.44 | 1,444.31 |
| TPOT p50 ms | 9.00 | 8.71 |
| TPOT p90 ms | 10.58 | 10.39 |
| ITL p50 ms | 9.00 | 8.71 |
| ITL p90 ms | 10.58 | 10.39 |
| intvty p50 | 88.16 | 91.00 |
| TTFT p50 s | 1.10 | 1.05 |
| TTFT p90 s | 1.79 | 1.74 |
| qps mean | 11.85 | 11.86 |
| OSL mean | 973.53 | 974.60 |
| duration s | 1,222.11 | 1,229.97 |

s16-alf6-2p1d4-stickyp2-mr1024-m085d084: window 05:22:44+1200.0s lines=4180 running mean=24.0 gen_tput/rank mean=2814 accept mean=3.509 step_ms median=29.81
   running   1-20   n=1389 step_ms median= 21.47 mean= 97.26
   running  21-40   n=2683 step_ms median= 31.36 mean= 31.74
   running  41-64   n= 108 step_ms median= 38.25 mean= 43.66
s16-aln6-2p1d4-stickyp2-mr1024-m085d084: window 06:18:25+1200.0s lines=4324 running mean=23.4 gen_tput/rank mean=2837 accept mean=3.509 step_ms median=28.71
   running   1-20   n=1466 step_ms median= 20.80 mean= 84.89
   running  21-40   n=2745 step_ms median= 30.30 mean= 30.68
   running  41-64   n= 113 step_ms median= 38.41 mean= 52.95

## AKLR serving on D, arm off (AKLR_TRACE, distinct points per process)
## /n/s16-alf6-2p1d4-stickyp2-mr1024-m085d084/d0/server.log
processes with [aklr op] lines: 4
  hook line: ...da_verify_gfx950.kda_verify_gfx950, sglang.srt.models.deepseek_common.attention_forward_methods.forward_mla_rocm.rocm_absorb_v_bmm, outside their version policy

| contract | served points | fallback points | fallback reasons | kernels served |
|---|---|---|---|---|
| deepseek_v4_hc_boundary@1.0 | 140 | 64 | no_workload 64 | deepseek_v4_hc_boundary_hc_mult4_hidden_size5120_n_mix24_n_slices160 140 |
| deepseek_v4_hc_boundary_norm_mxfp8@1.0 (PR) | 0 | 4 | disabled 4 | - |
| deepseek_v4_hc_boundary_post@1.0 | 140 | 64 | no_workload 64 | deepseek_v4_hc_boundary_post_hc_mult4_hidden_size5120_n_mix24_n_slices80 108, deepseek_v4_hc_boundary_post_hc_mult4_hidden_size5120_n_mix24_n_slices160 32 |
| deepseek_v4_hc_sinkhorn@1.0 | 0 | 204 | no_workload 204 | - |
| deepseek_v4_wo_a_mxfp8@1.0 | 0 | 204 | no_workload 204 | - |
| dsv4_compression_metadata@1.0 | 0 | 4 | no_workload 4 | - |
| dsv4_indexer_plain_verify@1.0 (PR) | 0 | 4 | disabled 4 | - |
| dsv4_indexer_reindex_verify@1.0 (PR) | 0 | 4 | disabled 4 | - |
| dsv4_indexer_source_verify@1.0 (PR) | 0 | 4 | disabled 4 | - |
| dsv4_sparse_decode@1.0 (PR) | 0 | 4 | disabled 4 | - |
| fused_moe@1.0 (PR) | 0 | 4 | disabled 4 | - |
| mxfp8_linear@1.0 (PR) | 0 | 0 | - | - |

| served schema | contract | language | origin | served points |
|---|---|---|---|---|
| deepseek_v4_hc_boundary_hc_mult4_hidden_size5120_n_mix24_n_slices160 | deepseek_v4_hc_boundary@1.0 | triton | main | 140 |
| deepseek_v4_hc_boundary_post_hc_mult4_hidden_size5120_n_mix24_n_slices80 | deepseek_v4_hc_boundary_post@1.0 | triton | main | 108 |
| deepseek_v4_hc_boundary_post_hc_mult4_hidden_size5120_n_mix24_n_slices160 | deepseek_v4_hc_boundary_post@1.0 | triton | main | 32 |

main (non-PR) schemas served: 3 -> run arm main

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
| low_ratio_index_topk_hip_decode | fallback:out_of_contract 4, fallback:disabled 4 |
| run | fallback:disabled 4, fallback:out_of_contract 4 |
| select_experts | fallback:out_of_contract 4 |
| wo_a_fp8_grid_matmul | fallback:no_workload 4, fallback:out_of_contract 4 |

PR contracts with NO served point: deepseek_v4_hc_boundary_norm_mxfp8@1.0, dsv4_indexer_plain_verify@1.0, dsv4_indexer_reindex_verify@1.0, dsv4_indexer_source_verify@1.0, dsv4_sparse_decode@1.0, fused_moe@1.0, mxfp8_linear@1.0

## AKLR serving on D, arm on (AKLR_TRACE, distinct points per process)
## /n/s16-aln6-2p1d4-stickyp2-mr1024-m085d084/d0/server.log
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
