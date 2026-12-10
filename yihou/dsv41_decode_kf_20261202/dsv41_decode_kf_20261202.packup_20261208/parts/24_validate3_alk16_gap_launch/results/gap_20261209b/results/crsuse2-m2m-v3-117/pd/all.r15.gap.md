# gap pass r15 on crsuse2-m2m-v3-117, c320: on (gn15) / forces (gs15) / overlay (gk15; gb15 = fallback overlay dir) / p256 (gp15)
op=all arm=on ids=deepseek_v4_hc_boundary_norm_mxfp8@1.0,dsv4_indexer_plain_verify@1.0,dsv4_indexer_reindex_verify@1.0,dsv4_indexer_source_verify@1.0,dsv4_sparse_decode@1.0,fused_moe@1.0,mxfp8_linear@1.0 AKLR_DISABLE=0 src=/mnt/m2m_nobackup/yihou/aklr_node/src/gap_r15.on head=648f7597aacf9d247d7300a2e364d95a12c4a883 img=lmsysorg/sglang:v0.5.23-rocm10-mi35x@sha256:cff45eca86da10fbe140f85df196ef241e932bbae8036afa45942e633c3ed6c5
calib=on lcp=/mnt/m2m_nobackup/yihou/aklr_node/calib_gap trace_dir=/mnt/m2m_nobackup/yihou/dsv41_sgl/s16-gn15-2p1d4-stickyp2-mr1024-m085d084/d0/tmp/calib site=/opt/venv/lib/python3.12/site-packages sdk_so=[/opt/venv/lib/python3.12/site-packages/_rocm_sdk_core/lib/librocprofiler-sdk.so.1 /opt/venv/lib/python3.12/site-packages/_rocm_sdk_devel/lib/librocprofiler-sdk.so.1 ] fork=/mnt/m2m_nobackup/yihou/aklr_node/calib_gap/build/lib/librocprofiler-sdk.so.1.5.0 env=LD_LIBRARY_PATH=/calib/build/lib:/opt/venv/lib/python3.12/site-packages/_rocm_sdk_devel/lib
op=all arm=forces ids=deepseek_v4_hc_boundary_norm_mxfp8@1.0,dsv4_indexer_plain_verify@1.0,dsv4_indexer_reindex_verify@1.0,dsv4_indexer_source_verify@1.0,dsv4_sparse_decode@1.0,fused_moe@1.0,mxfp8_linear@1.0 AKLR_DISABLE=0 src=/mnt/m2m_nobackup/yihou/aklr_node/src/gap_r15.on head=648f7597aacf9d247d7300a2e364d95a12c4a883 img=lmsysorg/sglang:v0.5.23-rocm10-mi35x@sha256:cff45eca86da10fbe140f85df196ef241e932bbae8036afa45942e633c3ed6c5
calib=on lcp=/mnt/m2m_nobackup/yihou/aklr_node/calib_gap trace_dir=/mnt/m2m_nobackup/yihou/dsv41_sgl/s16-gs15-2p1d4-stickyp2-mr1024-m085d084/d0/tmp/calib site=/opt/venv/lib/python3.12/site-packages sdk_so=[/opt/venv/lib/python3.12/site-packages/_rocm_sdk_core/lib/librocprofiler-sdk.so.1 /opt/venv/lib/python3.12/site-packages/_rocm_sdk_devel/lib/librocprofiler-sdk.so.1 ] fork=/mnt/m2m_nobackup/yihou/aklr_node/calib_gap/build/lib/librocprofiler-sdk.so.1.5.0 env=LD_LIBRARY_PATH=/calib/build/lib:/opt/venv/lib/python3.12/site-packages/_rocm_sdk_devel/lib
arm=overlay (no AKLR) img=lmsysorg/sglang:v0.5.23-rocm10-mi35x@sha256:cff45eca86da10fbe140f85df196ef241e932bbae8036afa45942e633c3ed6c5 overlay=/shared_nfs/yihou/aklr_node_20261204/overlay6_0523_idx2
calib=on lcp=/mnt/m2m_nobackup/yihou/aklr_node/calib_gap trace_dir=/mnt/m2m_nobackup/yihou/dsv41_sgl/s16-gk15-2p1d4-stickyp2-mr1024-m085d084/d0/tmp/calib site=/opt/venv/lib/python3.12/site-packages sdk_so=[/opt/venv/lib/python3.12/site-packages/_rocm_sdk_core/lib/librocprofiler-sdk.so.1 /opt/venv/lib/python3.12/site-packages/_rocm_sdk_devel/lib/librocprofiler-sdk.so.1 ] fork=/mnt/m2m_nobackup/yihou/aklr_node/calib_gap/build/lib/librocprofiler-sdk.so.1.5.0 env=LD_LIBRARY_PATH=/calib/build/lib:/opt/venv/lib/python3.12/site-packages/_rocm_sdk_devel/lib

| metric | on | forces | overlay |
|---|---|---|---|
| tok/s/GPU | 193,123.42 | 196,167.77 | 197,872.88 |
| out tok/s/GPU | 1,442.86 | 1,460.05 | 1,471.83 |
| TPOT p50 ms | 8.82 | 8.28 | 8.11 |
| TPOT p90 ms | 10.70 | 10.27 | 9.59 |
| ITL p50 ms | 8.82 | 8.28 | 8.11 |
| ITL p90 ms | 10.70 | 10.27 | 9.59 |
| intvty p50 | 89.77 | 94.61 | 96.58 |
| TTFT p50 s | 1.03 | 1.02 | 1.06 |
| TTFT p90 s | 1.77 | 1.73 | 1.71 |
| qps mean | 11.85 | 11.96 | 12.05 |
| OSL mean | 974.96 | 977.27 | 977.98 |
| duration s | 1,227.94 | 1,229.66 | 1,229.67 |

## D decode step by #running-req bin (all lines incl. the ~1.5 s profile window; gap.r15.md has the window-excluded KPI)
s16-gn15-2p1d4-stickyp2-mr1024-m085d084: window 15:14:50+1200.0s lines=4248 running mean=23.7 gen_tput/rank mean=2830 accept mean=3.514 step_ms median=29.15
   running   1-20   n=1423 step_ms median= 21.17 mean= 78.81 accept mean=3.514
   running  21-40   n=2702 step_ms median= 30.67 mean= 31.09 accept mean=3.514
   running  41-64   n= 123 step_ms median= 38.62 mean= 49.11 accept mean=3.519
s16-gs15-2p1d4-stickyp2-mr1024-m085d084: window 16:13:06+1200.0s lines=4401 running mean=23.2 gen_tput/rank mean=2889 accept mean=3.515 step_ms median=27.80
   running   1-20   n=1420 step_ms median= 21.25 mean= 84.37 accept mean=3.520
   running  21-40   n=2866 step_ms median= 28.85 mean= 29.32 accept mean=3.514
   running  41-64   n= 115 step_ms median= 38.03 mean= 45.45 accept mean=3.488
s16-gk15-2p1d4-stickyp2-mr1024-m085d084: window 17:05:39+1200.0s lines=4516 running mean=22.8 gen_tput/rank mean=2895 accept mean=3.510 step_ms median=27.37
   running   1-20   n=1442 step_ms median= 21.70 mean= 80.83 accept mean=3.508
   running  21-40   n=3006 step_ms median= 28.39 mean= 28.78 accept mean=3.511
   running  41-64   n=  68 step_ms median= 38.64 mean= 38.58 accept mean=3.511

accept mean per arm (window), vs s16-gn15-2p1d4-stickyp2-mr1024-m085d084; tolerance 0.02:
   s16-gn15-2p1d4-stickyp2-mr1024-m085d084: accept=3.514 diff=+0.000 ok
   s16-gs15-2p1d4-stickyp2-mr1024-m085d084: accept=3.515 diff=+0.001 ok
   s16-gk15-2p1d4-stickyp2-mr1024-m085d084: accept=3.510 diff=-0.004 ok

## pass criteria (D server.log; distinct points per process)

| arm | bpreshuffle lines | of which on our 5 (N,K) | bpreshuffle (N,K) | mxfp8_linear op served | mxfp8_linear op fallback | plugin aiter_mxfp8_blockscaled_linear | smla served | smla not_qualified | smla inaccurate | smla no_workload | smla other |
|---|---|---|---|---|---|---|---|---|---|---|---|
| on | 204 | 0 | N:1280 K:5120 x204 | 0 | - | fallback:out_of_contract 4 | 40 | 32 | 12 | 236 | 0 |
| forces | 204 | 0 | N:1280 K:5120 x204 | 0 | - | fallback:out_of_contract 4 | 84 | 0 | 0 | 236 | 0 |

- PASS forces: smla served == 84 (got 84)
- PASS forces: smla not_qualified 0 / inaccurate 0 (got 0 / 0)
- PASS forces: mxfp8_linear served == 0 (got 0)
- PASS forces: bpreshuffle (N,K) counts equal to on (forces 204, on 204)
- INFO on: smla served/not_qualified/inaccurate 40/32/12 (aln6: 40/32/12); mxfp8_linear served 0 (aln6: 0)
calib gn15: finalized=10 windows=10 seconds=10; band=strict ranks_closed=4 
calib gs15: finalized=10 windows=10 seconds=10; band=strict ranks_closed=4 
calib gk15: finalized=10 windows=10 seconds=10; band=strict ranks_closed=4 
gap_attrib rc=0 (arms on:gn forces:gs overlay:gk) -> /mnt/m2m_nobackup/yihou/aklr_node/results_gap_20261209/pd/gap.r15.md
