# AKLR e2e all run 3, c320, AKLR image, arms: off on
op=all arm=off ids=deepseek_v4_hc_boundary_norm_mxfp8@1.0,dsv4_indexer_plain_verify@1.0,dsv4_indexer_reindex_verify@1.0,dsv4_indexer_source_verify@1.0,dsv4_sparse_decode@1.0,fused_moe@1.0,mxfp8_linear@1.0 AKLR_DISABLE=deepseek_v4_hc_boundary_norm_mxfp8@1.0,dsv4_indexer_plain_verify@1.0,dsv4_indexer_reindex_verify@1.0,dsv4_indexer_source_verify@1.0,dsv4_sparse_decode@1.0,fused_moe@1.0,mxfp8_linear@1.0 src=/mnt/m2m_nobackup/yihou/aklr_node/src/all.pr.20261204-151909 head=c5d8d2ae6e751095da7142deb75feceb734327e9 img=lmsysorg/sglang:v0.5.23-rocm10-mi35x@sha256:cff45eca86da10fbe140f85df196ef241e932bbae8036afa45942e633c3ed6c5
op=all arm=on ids=deepseek_v4_hc_boundary_norm_mxfp8@1.0,dsv4_indexer_plain_verify@1.0,dsv4_indexer_reindex_verify@1.0,dsv4_indexer_source_verify@1.0,dsv4_sparse_decode@1.0,fused_moe@1.0,mxfp8_linear@1.0 AKLR_DISABLE=0 src=/mnt/m2m_nobackup/yihou/aklr_node/src/all.pr.20261204-151909 head=c5d8d2ae6e751095da7142deb75feceb734327e9 img=lmsysorg/sglang:v0.5.23-rocm10-mi35x@sha256:cff45eca86da10fbe140f85df196ef241e932bbae8036afa45942e633c3ed6c5

| metric | off | on |
|---|---|---|
| tok/s/GPU | 188,346.21 | 191,585.37 |
| out tok/s/GPU | 1,415.35 | 1,432.99 |
| TPOT p50 ms | 9.74 | 9.20 |
| TPOT p90 ms | 10.83 | 10.84 |
| ITL p50 ms | 9.74 | 9.20 |
| ITL p90 ms | 10.83 | 10.84 |
| intvty p50 | 84.39 | 87.85 |
| TTFT p50 s | 1.09 | 1.04 |
| TTFT p90 s | 1.91 | 1.74 |
| qps mean | 11.64 | 11.77 |
| OSL mean | 973.68 | 974.81 |
| duration s | 1,228.57 | 1,229.75 |

s16-alf3-2p1d4-stickyp2-mr1024-m085d084: window 16:12:51+1200.0s lines=4005 running mean=24.7 gen_tput/rank mean=2751 accept mean=3.504 step_ms median=31.54
   running   1-20   n=1346 step_ms median= 22.61 mean= 88.22
   running  21-40   n=2569 step_ms median= 33.54 mean= 33.56
   running  41-64   n=  90 step_ms median= 39.83 mean= 40.55
s16-aln3-2p1d4-stickyp2-mr1024-m085d084: window 17:03:00+1200.0s lines=4156 running mean=24.1 gen_tput/rank mean=2786 accept mean=3.509 step_ms median=30.33
   running   1-20   n=1392 step_ms median= 21.98 mean= 86.35
   running  21-40   n=2641 step_ms median= 31.92 mean= 32.19
   running  41-64   n= 123 step_ms median= 39.31 mean= 39.62

## AKLR serving on D, arm off (AKLR_TRACE, distinct points per process)
## /n/s16-alf3-2p1d4-stickyp2-mr1024-m085d084/d0/server.log
processes with [aklr op] lines: 4
  hook line: ...da_verify_gfx950.kda_verify_gfx950, sglang.srt.models.deepseek_common.attention_forward_methods.forward_mla_rocm.rocm_absorb_v_bmm, outside their version policy

| contract | served points | fallback points | fallback reasons | kernels served |
|---|---|---|---|---|
| deepseek_v4_hc_boundary@1.0 | 68 | 136 | not_measured 72, no_workload 64 | deepseek_v4_hc_boundary_hc_mult4_hidden_size5120_n_mix24_n_slices160 68 |
| deepseek_v4_hc_boundary_norm_mxfp8@1.0 (PR) | 0 | 4 | disabled 4 | - |
| deepseek_v4_hc_boundary_post@1.0 | 140 | 64 | no_workload 64 | deepseek_v4_hc_boundary_post_hc_mult4_hidden_size5120_n_mix24_n_slices160 140 |
| deepseek_v4_hc_sinkhorn@1.0 | 0 | 4 | not_measured 4 | - |
| deepseek_v4_wo_a_mxfp8@1.0 | 0 | 204 | no_workload 204 | - |
| dsv4_compression_metadata@1.0 | 0 | 4 | no_workload 4 | - |
| dsv4_indexer_plain_verify@1.0 (PR) | 0 | 4 | disabled 4 | - |
| dsv4_indexer_reindex_verify@1.0 (PR) | 0 | 4 | disabled 4 | - |
| dsv4_indexer_source_verify@1.0 (PR) | 0 | 4 | disabled 4 | - |
| dsv4_sparse_decode@1.0 (PR) | 0 | 0 | - | - |
| fused_moe@1.0 (PR) | 0 | 4 | disabled 4 | - |
| mxfp8_linear@1.0 (PR) | 0 | 4 | disabled 4 | - |

| served schema | contract | language | origin | served points |
|---|---|---|---|---|
| deepseek_v4_hc_boundary_hc_mult4_hidden_size5120_n_mix24_n_slices160 | deepseek_v4_hc_boundary@1.0 | triton | main | 68 |
| deepseek_v4_hc_boundary_post_hc_mult4_hidden_size5120_n_mix24_n_slices160 | deepseek_v4_hc_boundary_post@1.0 | triton | main | 140 |

main (non-PR) schemas served: 2 -> run arm main

| plugin target | results |
|---|---|
| _hc_boundary_partials | fallback:out_of_contract 4, fallback:no_workload 4, served 4, fallback:not_measured 4 |
| aiter_mxfp8_blockscaled_linear | fallback:disabled 4 |
| aiter_sparse_decode_fwd | fallback:out_of_contract 4, served 4, fallback:no_workload 4 |
| forward_normal | fallback:out_of_contract 4 |
| hc_boundary_fused_deferred | fallback:out_of_contract 4, served 4 |
| hc_mix_reduce_sinkhorn_vec | fallback:not_measured 4 |
| init_compression_metadata | fallback:no_workload 4 |
| low_ratio_index_topk_hip_decode | fallback:out_of_contract 4, fallback:disabled 4 |
| run | fallback:disabled 4, fallback:out_of_contract 4 |
| select_experts | fallback:out_of_contract 4 |
| wo_a_fp8_grid_matmul | fallback:no_workload 4, fallback:out_of_contract 4 |

PR contracts with NO served point: deepseek_v4_hc_boundary_norm_mxfp8@1.0, dsv4_indexer_plain_verify@1.0, dsv4_indexer_reindex_verify@1.0, dsv4_indexer_source_verify@1.0, dsv4_sparse_decode@1.0, fused_moe@1.0, mxfp8_linear@1.0

## AKLR serving on D, arm on (AKLR_TRACE, distinct points per process)
## /n/s16-aln3-2p1d4-stickyp2-mr1024-m085d084/d0/server.log
processes with [aklr op] lines: 4
  hook line: ...da_verify_gfx950.kda_verify_gfx950, sglang.srt.models.deepseek_common.attention_forward_methods.forward_mla_rocm.rocm_absorb_v_bmm, outside their version policy

| contract | served points | fallback points | fallback reasons | kernels served |
|---|---|---|---|---|
| deepseek_v4_hc_boundary@1.0 | 68 | 136 | not_measured 72, no_workload 64 | deepseek_v4_hc_boundary_hc_mult4_hidden_size5120_n_mix24_n_slices160 68 |
| deepseek_v4_hc_boundary_norm_mxfp8@1.0 (PR) | 72 | 132 | no_workload 120, inaccurate 12 | deepseek_v4_hc_boundary_norm_mxfp8_hc_mult4_hidden_size5120_n_mix24 72 |
| deepseek_v4_hc_boundary_post@1.0 | 68 | 64 | no_workload 64 | deepseek_v4_hc_boundary_post_hc_mult4_hidden_size5120_n_mix24_n_slices160 68 |
| deepseek_v4_hc_sinkhorn@1.0 | 0 | 4 | not_measured 4 | - |
| deepseek_v4_wo_a_mxfp8@1.0 | 0 | 204 | no_workload 204 | - |
| dsv4_compression_metadata@1.0 | 0 | 4 | no_workload 4 | - |
| dsv4_indexer_plain_verify@1.0 (PR) | 0 | 192 | no_workload 188, out_of_contract 4 | - |
| dsv4_indexer_reindex_verify@1.0 (PR) | 68 | 124 | no_workload 120, out_of_contract 4 | dsv4_indexer_reindex_verify_n_heads32_topk512_topk_blocks2048 68 |
| dsv4_indexer_source_verify@1.0 (PR) | 0 | 192 | no_workload 188, out_of_contract 4 | - |
| dsv4_sparse_decode@1.0 (PR) | 0 | 0 | - | - |
| fused_moe@1.0 (PR) | 8 | 196 | no_workload 120, not_qualified 76 | fused_moe_interleave_has_expert_mask_has_swiglu_limit_gate_up_interleaved_model_dim5120_n_experts96_topk6_inter_dim2304_global_experts384 8 |
| mxfp8_linear@1.0 (PR) | 264 | 2630 | no_workload 2602, not_qualified 28 | mxfp8_linear_n1792_k5120 264 |

| served schema | contract | language | origin | served points |
|---|---|---|---|---|
| deepseek_v4_hc_boundary_hc_mult4_hidden_size5120_n_mix24_n_slices160 | deepseek_v4_hc_boundary@1.0 | triton | main | 68 |
| deepseek_v4_hc_boundary_norm_mxfp8_hc_mult4_hidden_size5120_n_mix24 | deepseek_v4_hc_boundary_norm_mxfp8@1.0 | triton | PR | 72 |
| deepseek_v4_hc_boundary_post_hc_mult4_hidden_size5120_n_mix24_n_slices160 | deepseek_v4_hc_boundary_post@1.0 | triton | main | 68 |
| dsv4_indexer_reindex_verify_n_heads32_topk512_topk_blocks2048 | dsv4_indexer_reindex_verify@1.0 | flydsl | PR | 68 |
| fused_moe_interleave_has_expert_mask_has_swiglu_limit_gate_up_interleaved_model_dim5120_n_experts96_topk6_inter_dim2304_global_experts384 | fused_moe@1.0 | flydsl | PR | 8 |
| mxfp8_linear_n1792_k5120 | mxfp8_linear@1.0 | triton | PR | 264 |

main (non-PR) schemas served: 2 -> run arm main

| plugin target | results |
|---|---|
| _hc_boundary_partials | fallback:out_of_contract 4, fallback:no_workload 4, served 4, fallback:not_measured 4 |
| aiter_mxfp8_blockscaled_linear | fallback:no_workload 4, fallback:not_qualified 4, served 4 |
| aiter_sparse_decode_fwd | fallback:out_of_contract 4, served 4, fallback:no_workload 4 |
| forward_normal | fallback:out_of_contract 4 |
| hc_boundary_fused_deferred | fallback:out_of_contract 4, served 4 |
| hc_mix_reduce_sinkhorn_vec | fallback:not_measured 4 |
| init_compression_metadata | fallback:no_workload 4 |
| low_ratio_index_topk_hip_decode | fallback:out_of_contract 4, fallback:no_workload 4, served 4 |
| run | fallback:no_workload 4, fallback:not_qualified 4, served 4, fallback:out_of_contract 4 |
| select_experts | fallback:out_of_contract 4 |
| wo_a_fp8_grid_matmul | fallback:no_workload 4, fallback:out_of_contract 4 |

PR contracts with NO served point: dsv4_indexer_plain_verify@1.0, dsv4_indexer_source_verify@1.0, dsv4_sparse_decode@1.0
