# AKLR e2e all run 3, c320, AKLR image, arms: main
op=all arm=main ids=main AKLR_DISABLE=0 src=/mnt/m2m_nobackup/yihou/aklr_node/src/main.20261204-172956 head=43c6b8b47640940fb3b18544e4a43a1308d3af47 img=lmsysorg/sglang:v0.5.23-rocm10-mi35x@sha256:cff45eca86da10fbe140f85df196ef241e932bbae8036afa45942e633c3ed6c5

| metric | main |
|---|---|
| tok/s/GPU | 190,292.63 |
| out tok/s/GPU | 1,424.32 |
| TPOT p50 ms | 9.56 |
| TPOT p90 ms | 10.94 |
| ITL p50 ms | 9.56 |
| ITL p90 ms | 10.94 |
| intvty p50 | 85.97 |
| TTFT p50 s | 1.01 |
| TTFT p90 s | 1.72 |
| qps mean | 11.72 |
| OSL mean | 973.22 |
| duration s | 1,229.32 |

s16-alm3-2p1d4-stickyp2-mr1024-m085d084: window 17:51:23+1200.0s lines=4043 running mean=24.6 gen_tput/rank mean=2763 accept mean=3.510 step_ms median=31.26
   running   1-20   n=1369 step_ms median= 22.36 mean= 92.76
   running  21-40   n=2557 step_ms median= 33.06 mean= 33.28
   running  41-64   n= 117 step_ms median= 39.46 mean= 39.72

## AKLR serving on D, arm main (AKLR_TRACE, distinct points per process)
## /n/s16-alm3-2p1d4-stickyp2-mr1024-m085d084/d0/server.log
processes with [aklr op] lines: 4
  hook line: ...da_verify_gfx950.kda_verify_gfx950, sglang.srt.models.deepseek_common.attention_forward_methods.forward_mla_rocm.rocm_absorb_v_bmm, outside their version policy

| contract | served points | fallback points | fallback reasons | kernels served |
|---|---|---|---|---|
| deepseek_v4_hc_boundary@1.0 | 68 | 136 | not_measured 72, no_workload 64 | deepseek_v4_hc_boundary_hc_mult4_hidden_size5120_n_mix24_n_slices160 68 |
| deepseek_v4_hc_boundary_post@1.0 | 140 | 64 | no_workload 64 | deepseek_v4_hc_boundary_post_hc_mult4_hidden_size5120_n_mix24_n_slices160 140 |
| deepseek_v4_hc_sinkhorn@1.0 | 0 | 4 | not_measured 4 | - |
| deepseek_v4_wo_a_mxfp8@1.0 | 0 | 204 | no_workload 204 | - |
| dsv4_compression_metadata@1.0 | 0 | 4 | no_workload 4 | - |

| served schema | contract | language | origin | served points |
|---|---|---|---|---|
| deepseek_v4_hc_boundary_hc_mult4_hidden_size5120_n_mix24_n_slices160 | deepseek_v4_hc_boundary@1.0 | triton | main | 68 |
| deepseek_v4_hc_boundary_post_hc_mult4_hidden_size5120_n_mix24_n_slices160 | deepseek_v4_hc_boundary_post@1.0 | triton | main | 140 |

main (non-PR) schemas served: 2

| plugin target | results |
|---|---|
| _hc_boundary_partials | fallback:out_of_contract 4, fallback:no_workload 4, served 4, fallback:not_measured 4 |
| aiter_sparse_decode_fwd | fallback:out_of_contract 4, served 4, fallback:no_workload 4 |
| forward_normal | fallback:out_of_contract 4 |
| hc_mix_reduce_sinkhorn_vec | fallback:not_measured 4 |
| init_compression_metadata | fallback:no_workload 4 |
| run | fallback:out_of_contract 4 |
| select_experts | fallback:out_of_contract 4 |
| wo_a_fp8_grid_matmul | fallback:no_workload 4, fallback:out_of_contract 4 |

PR contracts with NO served point: none
