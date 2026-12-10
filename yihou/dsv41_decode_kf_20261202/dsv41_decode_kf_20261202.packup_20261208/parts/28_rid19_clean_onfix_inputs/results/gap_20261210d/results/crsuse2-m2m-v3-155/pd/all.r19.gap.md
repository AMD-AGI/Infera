# gap pass r19 on crsuse2-m2m-v3-155, c320, arms [ovl4 on], 1 round(s) (even rounds reversed; tags of round r>1 end in b, c)
arm=overlay (no AKLR) img=lmsysorg/sglang:v0.5.23-rocm10-mi35x@sha256:cff45eca86da10fbe140f85df196ef241e932bbae8036afa45942e633c3ed6c5 overlay=/shared_nfs/yihou/aklr_node_20261204/overlay6_0523_idx4
calib=on windows=3 steps=40 lcp=/mnt/m2m_nobackup/yihou/aklr_node/calib_gap trace_dir=/mnt/m2m_nobackup/yihou/dsv41_sgl/s16-k419-2p1d4-stickyp2-mr1024-m085d084/d0/tmp/calib site=/opt/venv/lib/python3.12/site-packages sdk_so=[/opt/venv/lib/python3.12/site-packages/_rocm_sdk_core/lib/librocprofiler-sdk.so.1 /opt/venv/lib/python3.12/site-packages/_rocm_sdk_devel/lib/librocprofiler-sdk.so.1 ] fork=/mnt/m2m_nobackup/yihou/aklr_node/calib_gap/build/lib/librocprofiler-sdk.so.1.5.0 env=LD_LIBRARY_PATH=/calib/build/lib:/opt/venv/lib/python3.12/site-packages/_rocm_sdk_devel/lib
op=all arm=on ids=deepseek_v4_hc_boundary_norm_mxfp8@1.0,dsv4_indexer_plain_verify@1.0,dsv4_indexer_reindex_verify@1.0,dsv4_indexer_source_verify@1.0,dsv4_sparse_decode@1.0,fused_moe@1.0,mxfp8_linear@1.0 AKLR_DISABLE=0 src=/mnt/m2m_nobackup/yihou/aklr_node/src/gap_r19.on head=648f7597aacf9d247d7300a2e364d95a12c4a883 img=lmsysorg/sglang:v0.5.23-rocm10-mi35x@sha256:cff45eca86da10fbe140f85df196ef241e932bbae8036afa45942e633c3ed6c5
calib=on windows=3 steps=40 lcp=/mnt/m2m_nobackup/yihou/aklr_node/calib_gap trace_dir=/mnt/m2m_nobackup/yihou/dsv41_sgl/s16-gn19-2p1d4-stickyp2-mr1024-m085d084/d0/tmp/calib site=/opt/venv/lib/python3.12/site-packages sdk_so=[/opt/venv/lib/python3.12/site-packages/_rocm_sdk_core/lib/librocprofiler-sdk.so.1 /opt/venv/lib/python3.12/site-packages/_rocm_sdk_devel/lib/librocprofiler-sdk.so.1 ] fork=/mnt/m2m_nobackup/yihou/aklr_node/calib_gap/build/lib/librocprofiler-sdk.so.1.5.0 env=LD_LIBRARY_PATH=/calib/build/lib:/opt/venv/lib/python3.12/site-packages/_rocm_sdk_devel/lib

| metric | ovl4 | on |
|---|---|---|
| tok/s/GPU | 194,705.91 | 192,904.51 |
| out tok/s/GPU | 1,450.78 | 1,441.41 |
| TPOT p50 ms | 8.65 | 8.87 |
| TPOT p90 ms | 10.12 | 10.80 |
| ITL p50 ms | 8.65 | 8.87 |
| ITL p90 ms | 10.12 | 10.80 |
| intvty p50 | 91.86 | 90.04 |
| TTFT p50 s | 1.06 | 1.00 |
| TTFT p90 s | 1.71 | 1.69 |
| qps mean | 11.91 | 11.83 |
| OSL mean | 975.39 | 975.31 |
| duration s | 1,229.01 | 1,229.03 |

## D decode step by #running-req bin (all lines incl. the profile windows; gap.r19.md has the window-excluded KPI)
s16-k419-2p1d4-stickyp2-mr1024-m085d084: window 10:11:22+1200.0s lines=4335 running mean=23.4 gen_tput/rank mean=2833 accept mean=3.511 step_ms median=28.76
   running   1-20   n=1438 step_ms median= 21.64 mean=101.67 accept mean=3.510
   running  21-40   n=2817 step_ms median= 30.30 mean= 30.59 accept mean=3.511
   running  41-64   n=  80 step_ms median= 39.73 mean= 39.65 accept mean=3.505
s16-gn19-2p1d4-stickyp2-mr1024-m085d084: window 11:09:35+1200.0s lines=4247 running mean=23.7 gen_tput/rank mean=2826 accept mean=3.512 step_ms median=29.12
   running   1-20   n=1442 step_ms median= 21.08 mean= 97.34 accept mean=3.519
   running  21-40   n=2645 step_ms median= 30.66 mean= 31.06 accept mean=3.508
   running  41-64   n= 160 step_ms median= 38.97 mean= 46.16 accept mean=3.505

accept mean per arm (window), vs s16-k419-2p1d4-stickyp2-mr1024-m085d084; tolerance 0.02:
   s16-k419-2p1d4-stickyp2-mr1024-m085d084: accept=3.511 diff=+0.000 ok
   s16-gn19-2p1d4-stickyp2-mr1024-m085d084: accept=3.512 diff=+0.001 ok

## pass criteria (D server.log; distinct points per process)

| arm | bpreshuffle lines | of which on our 5 (N,K) | bpreshuffle (N,K) | mxfp8_linear op served | mxfp8_linear op fallback | plugin aiter_mxfp8_blockscaled_linear | smla served | smla not_qualified | smla inaccurate | smla no_workload | smla other |
|---|---|---|---|---|---|---|---|---|---|---|---|
| on | 204 | 0 | N:1280 K:5120 x204 | 0 | - | fallback:out_of_contract 4 | 40 | 32 | 12 | 236 | 0 |

- INFO on: smla served/not_qualified/inaccurate 40/32/12 (aln6: 40/32/12); mxfp8_linear served 0 (aln6: 0)
calib ovl4 r1: finalized=10 windows=10 seconds=14; band=strict ranks_closed=4 band_1=strict ranks_closed_1=4 moe_rec_1=start:off,stop:off,dump:off band_2=strict ranks_closed_2=4 moe_rec_2=start:off,stop:off,dump:off band_3=relaxed ranks_closed_3=4 moe_rec_3=start:off,stop:off,dump:off windows_closed=3 windows_planned=3 
calib on r1: finalized=10 windows=10 seconds=14; band=strict ranks_closed=4 band_1=strict ranks_closed_1=4 moe_rec_1=start:off,stop:off,dump:off band_2=relaxed ranks_closed_2=4 moe_rec_2=start:off,stop:off,dump:off band_3=relaxed ranks_closed_3=4 moe_rec_3=start:off,stop:off,dump:off windows_closed=3 windows_planned=3 
gap_attrib rc=0 (arms ovl4 on ) -> /mnt/m2m_nobackup/yihou/aklr_node/results_gap_20261209/pd/gap.r19.md
moe_load rc=1 -> /mnt/m2m_nobackup/yihou/aklr_node/results_gap_20261209/pd/moe.r19.md
kfov_hits rc=0 -> /mnt/m2m_nobackup/yihou/aklr_node/results_gap_20261209/pd/kfov.r19.md
windows=[ovl4:3/3 on:3/3] failed=[] dropped=[] gap_attrib_rc=0
