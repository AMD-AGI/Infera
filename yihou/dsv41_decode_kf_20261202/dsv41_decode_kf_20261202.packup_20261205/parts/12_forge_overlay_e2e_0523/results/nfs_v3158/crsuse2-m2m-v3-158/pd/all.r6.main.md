# AKLR e2e all run 6, c320, AKLR image, arms: main
op=all arm=main ids=main AKLR_DISABLE=0 src=/mnt/m2m_nobackup/yihou/aklr_node/src/main.20261205-064607 head=13fecdce7427a2cd26798c05ff2fc6ca1bdc2c95 img=lmsysorg/sglang:v0.5.23-rocm10-mi35x@sha256:cff45eca86da10fbe140f85df196ef241e932bbae8036afa45942e633c3ed6c5

| metric | main |
|---|---|
| tok/s/GPU | 191,489.15 |
| out tok/s/GPU | 1,433.36 |
| TPOT p50 ms | 9.10 |
| TPOT p90 ms | 10.62 |
| ITL p50 ms | 9.10 |
| ITL p90 ms | 10.62 |
| intvty p50 | 88.34 |
| TTFT p50 s | 1.05 |
| TTFT p90 s | 1.78 |
| qps mean | 11.77 |
| OSL mean | 974.55 |
| duration s | 1,229.52 |

s16-alm6-2p1d4-stickyp2-mr1024-m085d084: window 07:13:09+1200.0s lines=4162 running mean=24.1 gen_tput/rank mean=2817 accept mean=3.507 step_ms median=29.91
   running   1-20   n=1387 step_ms median= 21.50 mean= 89.33
   running  21-40   n=2645 step_ms median= 31.38 mean= 31.76
   running  41-64   n= 130 step_ms median= 38.24 mean= 48.02

## AKLR serving on D, arm main (AKLR_TRACE, distinct points per process)
## /n/s16-alm6-2p1d4-stickyp2-mr1024-m085d084/d0/server.log
processes with [aklr op] lines: 4
  hook line: ...da_verify_gfx950.kda_verify_gfx950, sglang.srt.models.deepseek_common.attention_forward_methods.forward_mla_rocm.rocm_absorb_v_bmm, outside their version policy

| contract | served points | fallback points | fallback reasons | kernels served |
|---|---|---|---|---|
| deepseek_v4_hc_boundary@1.0 | 140 | 64 | no_workload 64 | deepseek_v4_hc_boundary_hc_mult4_hidden_size5120_n_mix24_n_slices160 140 |
| deepseek_v4_hc_boundary_post@1.0 | 140 | 64 | no_workload 64 | deepseek_v4_hc_boundary_post_hc_mult4_hidden_size5120_n_mix24_n_slices80 108, deepseek_v4_hc_boundary_post_hc_mult4_hidden_size5120_n_mix24_n_slices160 32 |
| deepseek_v4_hc_sinkhorn@1.0 | 0 | 204 | no_workload 204 | - |
| deepseek_v4_wo_a_mxfp8@1.0 | 0 | 204 | no_workload 204 | - |
| dsv4_compression_metadata@1.0 | 0 | 4 | no_workload 4 | - |

| served schema | contract | language | origin | served points |
|---|---|---|---|---|
| deepseek_v4_hc_boundary_hc_mult4_hidden_size5120_n_mix24_n_slices160 | deepseek_v4_hc_boundary@1.0 | triton | main | 140 |
| deepseek_v4_hc_boundary_post_hc_mult4_hidden_size5120_n_mix24_n_slices80 | deepseek_v4_hc_boundary_post@1.0 | triton | main | 108 |
| deepseek_v4_hc_boundary_post_hc_mult4_hidden_size5120_n_mix24_n_slices160 | deepseek_v4_hc_boundary_post@1.0 | triton | main | 32 |

main (non-PR) schemas served: 3

| plugin target | results |
|---|---|
| _apply_wo_a_bf16_matmul | fallback:out_of_contract 4 |
| _hc_boundary_partials | fallback:out_of_contract 4, fallback:no_workload 4, served 4 |
| aiter_sparse_decode_fwd | fallback:out_of_contract 4, served 4, fallback:no_workload 4 |
| forward_normal | fallback:out_of_contract 4 |
| hc_mix_reduce_sinkhorn_vec | fallback:no_workload 4 |
| init_compression_metadata | fallback:no_workload 4 |
| run | fallback:out_of_contract 4 |
| select_experts | fallback:out_of_contract 4 |
| wo_a_fp8_grid_matmul | fallback:no_workload 4, fallback:out_of_contract 4 |

PR contracts with NO served point: none
