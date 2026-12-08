# force pass v2 r13 on crsuse2-m2m-v3-027, c320, arms in order: on (aln13) / forces (afs13) / force (afo13) / overlay (alk13)
op=all arm=on ids=deepseek_v4_hc_boundary_norm_mxfp8@1.0,dsv4_indexer_plain_verify@1.0,dsv4_indexer_reindex_verify@1.0,dsv4_indexer_source_verify@1.0,dsv4_sparse_decode@1.0,fused_moe@1.0,mxfp8_linear@1.0 AKLR_DISABLE=0 src=/mnt/m2m_nobackup/yihou/aklr_node/src/force_r13.on head=648f7597aacf9d247d7300a2e364d95a12c4a883 img=lmsysorg/sglang:v0.5.23-rocm10-mi35x@sha256:cff45eca86da10fbe140f85df196ef241e932bbae8036afa45942e633c3ed6c5
op=all arm=forces ids=deepseek_v4_hc_boundary_norm_mxfp8@1.0,dsv4_indexer_plain_verify@1.0,dsv4_indexer_reindex_verify@1.0,dsv4_indexer_source_verify@1.0,dsv4_sparse_decode@1.0,fused_moe@1.0,mxfp8_linear@1.0 AKLR_DISABLE=0 src=/mnt/m2m_nobackup/yihou/aklr_node/src/force_r13.on head=648f7597aacf9d247d7300a2e364d95a12c4a883 img=lmsysorg/sglang:v0.5.23-rocm10-mi35x@sha256:cff45eca86da10fbe140f85df196ef241e932bbae8036afa45942e633c3ed6c5
op=all arm=force ids=deepseek_v4_hc_boundary_norm_mxfp8@1.0,dsv4_indexer_plain_verify@1.0,dsv4_indexer_reindex_verify@1.0,dsv4_indexer_source_verify@1.0,dsv4_sparse_decode@1.0,fused_moe@1.0,mxfp8_linear@1.0 AKLR_DISABLE=0 src=/mnt/m2m_nobackup/yihou/aklr_node/src/force_r13.force head=7cf8a017b9548164dc2e2b629ea9e8af5d1c127e img=lmsysorg/sglang:v0.5.23-rocm10-mi35x@sha256:cff45eca86da10fbe140f85df196ef241e932bbae8036afa45942e633c3ed6c5
arm=overlay (no AKLR) img=lmsysorg/sglang:v0.5.23-rocm10-mi35x@sha256:cff45eca86da10fbe140f85df196ef241e932bbae8036afa45942e633c3ed6c5 overlay=/shared_nfs/yihou/aklr_node_20261204/overlay6_0523_idx

| metric | on | forces | force |
|---|---|---|---|
| tok/s/GPU | 193,830.89 | 197,202.51 | 195,942.63 |
| out tok/s/GPU | 1,446.33 | 1,467.58 | 1,457.19 |
| TPOT p50 ms | 8.67 | 8.16 | 8.24 |
| TPOT p90 ms | 10.22 | 9.62 | 10.81 |
| ITL p50 ms | 8.67 | 8.16 | 8.24 |
| ITL p90 ms | 10.22 | 9.62 | 10.81 |
| intvty p50 | 91.61 | 95.32 | 95.24 |
| TTFT p50 s | 1.03 | 1.11 | 1.03 |
| TTFT p90 s | 1.85 | 1.81 | 1.72 |
| qps mean | 11.88 | 12.01 | 11.95 |
| OSL mean | 975.20 | 978.19 | 975.96 |
| duration s | 1,229.52 | 1,228.17 | 1,228.66 |

## D decode step by #running-req bin (bins 1-20, 21-40, 41-64 are the target) and accept length
s16-aln13-2p1d4-stickyp2-mr1024-m085d084: window 10:48:32+1200.0s lines=4336 running mean=23.4 gen_tput/rank mean=2846 accept mean=3.509 step_ms median=28.60
   running   1-20   n=1470 step_ms median= 20.97 mean= 82.08 accept mean=3.509
   running  21-40   n=2762 step_ms median= 30.11 mean= 30.43 accept mean=3.508
   running  41-64   n= 104 step_ms median= 37.78 mean= 53.30 accept mean=3.520
s16-afs13-2p1d4-stickyp2-mr1024-m085d084: window 11:42:30+1200.0s lines=4501 running mean=22.8 gen_tput/rank mean=2899 accept mean=3.505 step_ms median=27.41
   running   1-20   n=1457 step_ms median= 20.97 mean= 77.36 accept mean=3.506
   running  21-40   n=2967 step_ms median= 28.45 mean= 28.89 accept mean=3.504
   running  41-64   n=  77 step_ms median= 37.77 mean= 48.30 accept mean=3.529
s16-afo13-2p1d4-stickyp2-mr1024-m085d084: window 12:34:02+1200.0s lines=4411 running mean=23.1 gen_tput/rank mean=2880 accept mean=3.508 step_ms median=27.61
   running   1-20   n=1441 step_ms median= 21.52 mean= 77.80 accept mean=3.502
   running  21-40   n=2814 step_ms median= 28.69 mean= 29.15 accept mean=3.510
   running  41-64   n= 156 step_ms median= 39.53 mean= 50.01 accept mean=3.514

accept mean per arm (window), vs s16-aln13-2p1d4-stickyp2-mr1024-m085d084; tolerance 0.02:
   s16-aln13-2p1d4-stickyp2-mr1024-m085d084: accept=3.509 diff=+0.000 ok
   s16-afs13-2p1d4-stickyp2-mr1024-m085d084: accept=3.505 diff=-0.003 ok
   s16-afo13-2p1d4-stickyp2-mr1024-m085d084: accept=3.508 diff=-0.001 ok

## pass criteria (D server.log; distinct points per process)

| arm | bpreshuffle lines | of which on our 5 (N,K) | bpreshuffle (N,K) | mxfp8_linear op served | mxfp8_linear op fallback | plugin aiter_mxfp8_blockscaled_linear | smla served | smla not_qualified | smla inaccurate | smla no_workload | smla other |
|---|---|---|---|---|---|---|---|---|---|---|---|
| on | 204 | 0 | N:1280 K:5120 x204 | 0 | - | fallback:out_of_contract 4 | 40 | 32 | 12 | 236 | 0 |
| forces | 204 | 0 | N:1280 K:5120 x204 | 0 | - | fallback:out_of_contract 4 | 84 | 0 | 0 | 236 | 0 |
| force | 204 | 0 | N:1280 K:5120 x204 | 472 | no_workload 1220 | fallback:no_workload 4, fallback:out_of_contract 4, served 4 | 84 | 0 | 0 | 236 | 0 |

- PASS forces: smla served == 84 (got 84)
- PASS forces: smla not_qualified 0 / inaccurate 0 (got 0 / 0)
- PASS forces: mxfp8_linear served == 0 (got 0)
- PASS forces: bpreshuffle (N,K) counts equal to on (forces 204, on 204)
- PASS force: mxfp8_linear served > 0 (got 472)
- INFO force: bpreshuffle lines on our 5 (N,K): on 0, force 0 -> 'fewer than on' cannot be shown from this log (arm on logged none on these (N,K); aln6 logged none either)
- PASS force: smla served == 84 (got 84)
- INFO on: smla served/not_qualified/inaccurate 40/32/12 (aln6: 40/32/12); mxfp8_linear served 0 (aln6: 0)
