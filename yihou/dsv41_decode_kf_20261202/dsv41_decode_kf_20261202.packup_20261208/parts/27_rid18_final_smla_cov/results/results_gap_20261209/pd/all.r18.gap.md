# gap pass r18 on crsuse2-m2m-v3-155, c320, arms [on ovl2 ovl4 ovl3], 2 round(s) (even rounds reversed; tags of round r>1 end in b, c)
op=all arm=on ids=deepseek_v4_hc_boundary_norm_mxfp8@1.0,dsv4_indexer_plain_verify@1.0,dsv4_indexer_reindex_verify@1.0,dsv4_indexer_source_verify@1.0,dsv4_sparse_decode@1.0,fused_moe@1.0,mxfp8_linear@1.0 AKLR_DISABLE=0 src=/mnt/m2m_nobackup/yihou/aklr_node/src/gap_r18.on head=648f7597aacf9d247d7300a2e364d95a12c4a883 img=lmsysorg/sglang:v0.5.23-rocm10-mi35x@sha256:cff45eca86da10fbe140f85df196ef241e932bbae8036afa45942e633c3ed6c5
moe_rec=on --expert-distribution-recorder-mode stat --expert-distribution-recorder-buffer-size 2000 dir=/tmp/calib/expert
calib=on windows=3 steps=40 lcp=/mnt/m2m_nobackup/yihou/aklr_node/calib_gap trace_dir=/mnt/m2m_nobackup/yihou/dsv41_sgl/s16-gn18-2p1d4-stickyp2-mr1024-m085d084/d0/tmp/calib site=/opt/venv/lib/python3.12/site-packages sdk_so=[/opt/venv/lib/python3.12/site-packages/_rocm_sdk_core/lib/librocprofiler-sdk.so.1 /opt/venv/lib/python3.12/site-packages/_rocm_sdk_devel/lib/librocprofiler-sdk.so.1 ] fork=/mnt/m2m_nobackup/yihou/aklr_node/calib_gap/build/lib/librocprofiler-sdk.so.1.5.0 env=LD_LIBRARY_PATH=/calib/build/lib:/opt/venv/lib/python3.12/site-packages/_rocm_sdk_devel/lib SGLANG_EXPERT_DISTRIBUTION_RECORDER_DIR=/tmp/calib/expert
arm=overlay (no AKLR) img=lmsysorg/sglang:v0.5.23-rocm10-mi35x@sha256:cff45eca86da10fbe140f85df196ef241e932bbae8036afa45942e633c3ed6c5 overlay=/shared_nfs/yihou/aklr_node_20261204/overlay6_0523_idx2
moe_rec=on --expert-distribution-recorder-mode stat --expert-distribution-recorder-buffer-size 2000 dir=/tmp/calib/expert
calib=on windows=3 steps=40 lcp=/mnt/m2m_nobackup/yihou/aklr_node/calib_gap trace_dir=/mnt/m2m_nobackup/yihou/dsv41_sgl/s16-k218-2p1d4-stickyp2-mr1024-m085d084/d0/tmp/calib site=/opt/venv/lib/python3.12/site-packages sdk_so=[/opt/venv/lib/python3.12/site-packages/_rocm_sdk_core/lib/librocprofiler-sdk.so.1 /opt/venv/lib/python3.12/site-packages/_rocm_sdk_devel/lib/librocprofiler-sdk.so.1 ] fork=/mnt/m2m_nobackup/yihou/aklr_node/calib_gap/build/lib/librocprofiler-sdk.so.1.5.0 env=LD_LIBRARY_PATH=/calib/build/lib:/opt/venv/lib/python3.12/site-packages/_rocm_sdk_devel/lib SGLANG_EXPERT_DISTRIBUTION_RECORDER_DIR=/tmp/calib/expert
arm=overlay (no AKLR) img=lmsysorg/sglang:v0.5.23-rocm10-mi35x@sha256:cff45eca86da10fbe140f85df196ef241e932bbae8036afa45942e633c3ed6c5 overlay=/shared_nfs/yihou/aklr_node_20261204/overlay6_0523_idx4
moe_rec=on --expert-distribution-recorder-mode stat --expert-distribution-recorder-buffer-size 2000 dir=/tmp/calib/expert
calib=on windows=3 steps=40 lcp=/mnt/m2m_nobackup/yihou/aklr_node/calib_gap trace_dir=/mnt/m2m_nobackup/yihou/dsv41_sgl/s16-k418-2p1d4-stickyp2-mr1024-m085d084/d0/tmp/calib site=/opt/venv/lib/python3.12/site-packages sdk_so=[/opt/venv/lib/python3.12/site-packages/_rocm_sdk_core/lib/librocprofiler-sdk.so.1 /opt/venv/lib/python3.12/site-packages/_rocm_sdk_devel/lib/librocprofiler-sdk.so.1 ] fork=/mnt/m2m_nobackup/yihou/aklr_node/calib_gap/build/lib/librocprofiler-sdk.so.1.5.0 env=LD_LIBRARY_PATH=/calib/build/lib:/opt/venv/lib/python3.12/site-packages/_rocm_sdk_devel/lib SGLANG_EXPERT_DISTRIBUTION_RECORDER_DIR=/tmp/calib/expert
arm=overlay (no AKLR) img=lmsysorg/sglang:v0.5.23-rocm10-mi35x@sha256:cff45eca86da10fbe140f85df196ef241e932bbae8036afa45942e633c3ed6c5 overlay=/shared_nfs/yihou/aklr_node_20261204/overlay6_0523_idx3
moe_rec=on --expert-distribution-recorder-mode stat --expert-distribution-recorder-buffer-size 2000 dir=/tmp/calib/expert
calib=on windows=3 steps=40 lcp=/mnt/m2m_nobackup/yihou/aklr_node/calib_gap trace_dir=/mnt/m2m_nobackup/yihou/dsv41_sgl/s16-k318-2p1d4-stickyp2-mr1024-m085d084/d0/tmp/calib site=/opt/venv/lib/python3.12/site-packages sdk_so=[/opt/venv/lib/python3.12/site-packages/_rocm_sdk_core/lib/librocprofiler-sdk.so.1 /opt/venv/lib/python3.12/site-packages/_rocm_sdk_devel/lib/librocprofiler-sdk.so.1 ] fork=/mnt/m2m_nobackup/yihou/aklr_node/calib_gap/build/lib/librocprofiler-sdk.so.1.5.0 env=LD_LIBRARY_PATH=/calib/build/lib:/opt/venv/lib/python3.12/site-packages/_rocm_sdk_devel/lib SGLANG_EXPERT_DISTRIBUTION_RECORDER_DIR=/tmp/calib/expert
op=all arm=on ids=deepseek_v4_hc_boundary_norm_mxfp8@1.0,dsv4_indexer_plain_verify@1.0,dsv4_indexer_reindex_verify@1.0,dsv4_indexer_source_verify@1.0,dsv4_sparse_decode@1.0,fused_moe@1.0,mxfp8_linear@1.0 AKLR_DISABLE=0 src=/mnt/m2m_nobackup/yihou/aklr_node/src/gap_r18.on head=648f7597aacf9d247d7300a2e364d95a12c4a883 img=lmsysorg/sglang:v0.5.23-rocm10-mi35x@sha256:cff45eca86da10fbe140f85df196ef241e932bbae8036afa45942e633c3ed6c5
moe_rec=on --expert-distribution-recorder-mode stat --expert-distribution-recorder-buffer-size 2000 dir=/tmp/calib/expert
calib=on windows=3 steps=40 lcp=/mnt/m2m_nobackup/yihou/aklr_node/calib_gap trace_dir=/mnt/m2m_nobackup/yihou/dsv41_sgl/s16-gn18b-2p1d4-stickyp2-mr1024-m085d084/d0/tmp/calib site=/opt/venv/lib/python3.12/site-packages sdk_so=[/opt/venv/lib/python3.12/site-packages/_rocm_sdk_core/lib/librocprofiler-sdk.so.1 /opt/venv/lib/python3.12/site-packages/_rocm_sdk_devel/lib/librocprofiler-sdk.so.1 ] fork=/mnt/m2m_nobackup/yihou/aklr_node/calib_gap/build/lib/librocprofiler-sdk.so.1.5.0 env=LD_LIBRARY_PATH=/calib/build/lib:/opt/venv/lib/python3.12/site-packages/_rocm_sdk_devel/lib SGLANG_EXPERT_DISTRIBUTION_RECORDER_DIR=/tmp/calib/expert
arm=overlay (no AKLR) img=lmsysorg/sglang:v0.5.23-rocm10-mi35x@sha256:cff45eca86da10fbe140f85df196ef241e932bbae8036afa45942e633c3ed6c5 overlay=/shared_nfs/yihou/aklr_node_20261204/overlay6_0523_idx2
moe_rec=on --expert-distribution-recorder-mode stat --expert-distribution-recorder-buffer-size 2000 dir=/tmp/calib/expert
calib=on windows=3 steps=40 lcp=/mnt/m2m_nobackup/yihou/aklr_node/calib_gap trace_dir=/mnt/m2m_nobackup/yihou/dsv41_sgl/s16-k218b-2p1d4-stickyp2-mr1024-m085d084/d0/tmp/calib site=/opt/venv/lib/python3.12/site-packages sdk_so=[/opt/venv/lib/python3.12/site-packages/_rocm_sdk_core/lib/librocprofiler-sdk.so.1 /opt/venv/lib/python3.12/site-packages/_rocm_sdk_devel/lib/librocprofiler-sdk.so.1 ] fork=/mnt/m2m_nobackup/yihou/aklr_node/calib_gap/build/lib/librocprofiler-sdk.so.1.5.0 env=LD_LIBRARY_PATH=/calib/build/lib:/opt/venv/lib/python3.12/site-packages/_rocm_sdk_devel/lib SGLANG_EXPERT_DISTRIBUTION_RECORDER_DIR=/tmp/calib/expert
arm=overlay (no AKLR) img=lmsysorg/sglang:v0.5.23-rocm10-mi35x@sha256:cff45eca86da10fbe140f85df196ef241e932bbae8036afa45942e633c3ed6c5 overlay=/shared_nfs/yihou/aklr_node_20261204/overlay6_0523_idx4
moe_rec=on --expert-distribution-recorder-mode stat --expert-distribution-recorder-buffer-size 2000 dir=/tmp/calib/expert
calib=on windows=3 steps=40 lcp=/mnt/m2m_nobackup/yihou/aklr_node/calib_gap trace_dir=/mnt/m2m_nobackup/yihou/dsv41_sgl/s16-k418b-2p1d4-stickyp2-mr1024-m085d084/d0/tmp/calib site=/opt/venv/lib/python3.12/site-packages sdk_so=[/opt/venv/lib/python3.12/site-packages/_rocm_sdk_core/lib/librocprofiler-sdk.so.1 /opt/venv/lib/python3.12/site-packages/_rocm_sdk_devel/lib/librocprofiler-sdk.so.1 ] fork=/mnt/m2m_nobackup/yihou/aklr_node/calib_gap/build/lib/librocprofiler-sdk.so.1.5.0 env=LD_LIBRARY_PATH=/calib/build/lib:/opt/venv/lib/python3.12/site-packages/_rocm_sdk_devel/lib SGLANG_EXPERT_DISTRIBUTION_RECORDER_DIR=/tmp/calib/expert
arm=overlay (no AKLR) img=lmsysorg/sglang:v0.5.23-rocm10-mi35x@sha256:cff45eca86da10fbe140f85df196ef241e932bbae8036afa45942e633c3ed6c5 overlay=/shared_nfs/yihou/aklr_node_20261204/overlay6_0523_idx3
moe_rec=on --expert-distribution-recorder-mode stat --expert-distribution-recorder-buffer-size 2000 dir=/tmp/calib/expert
calib=on windows=3 steps=40 lcp=/mnt/m2m_nobackup/yihou/aklr_node/calib_gap trace_dir=/mnt/m2m_nobackup/yihou/dsv41_sgl/s16-k318b-2p1d4-stickyp2-mr1024-m085d084/d0/tmp/calib site=/opt/venv/lib/python3.12/site-packages sdk_so=[/opt/venv/lib/python3.12/site-packages/_rocm_sdk_core/lib/librocprofiler-sdk.so.1 /opt/venv/lib/python3.12/site-packages/_rocm_sdk_devel/lib/librocprofiler-sdk.so.1 ] fork=/mnt/m2m_nobackup/yihou/aklr_node/calib_gap/build/lib/librocprofiler-sdk.so.1.5.0 env=LD_LIBRARY_PATH=/calib/build/lib:/opt/venv/lib/python3.12/site-packages/_rocm_sdk_devel/lib SGLANG_EXPERT_DISTRIBUTION_RECORDER_DIR=/tmp/calib/expert

| metric | on | ovl2 | ovl4 | ovl3 | on.r2 | ovl2.r2 | ovl4.r2 | ovl3.r2 |
|---|---|---|---|---|---|---|---|---|
| tok/s/GPU | 184,879.47 | 190,899.10 | 187,153.36 | 187,990.00 | 186,514.36 | 191,109.33 | 187,959.72 | 187,133.72 |
| out tok/s/GPU | 1,390.09 | 1,428.70 | 1,407.04 | 1,410.90 | 1,401.67 | 1,430.11 | 1,408.39 | 1,405.35 |
| TPOT p50 ms | 10.30 | 9.15 | 10.01 | 10.01 | 10.27 | 9.08 | 9.93 | 10.14 |
| TPOT p90 ms | 11.89 | 11.97 | 11.86 | 11.93 | 11.67 | 11.77 | 11.99 | 12.18 |
| ITL p50 ms | 10.30 | 9.15 | 10.01 | 10.01 | 10.27 | 9.08 | 9.93 | 10.14 |
| ITL p90 ms | 11.89 | 11.97 | 11.86 | 11.93 | 11.67 | 11.77 | 11.99 | 12.18 |
| intvty p50 | 79.44 | 87.01 | 82.58 | 82.93 | 81.48 | 88.02 | 83.19 | 81.37 |
| TTFT p50 s | 1.11 | 1.02 | 1.04 | 1.00 | 1.03 | 1.00 | 1.01 | 1.02 |
| TTFT p90 s | 1.94 | 1.75 | 1.74 | 1.67 | 1.73 | 1.70 | 1.72 | 1.68 |
| qps mean | 11.46 | 11.75 | 11.57 | 11.61 | 11.54 | 11.75 | 11.59 | 11.57 |
| OSL mean | 971.61 | 973.47 | 973.54 | 972.95 | 972.36 | 974.40 | 972.06 | 972.55 |
| duration s | 1,229.81 | 1,225.69 | 1,229.08 | 1,227.65 | 1,229.70 | 1,228.48 | 1,229.40 | 1,226.11 |

## D decode step by #running-req bin (all lines incl. the profile windows; gap.r18.md has the window-excluded KPI)
s16-gn18-2p1d4-stickyp2-mr1024-m085d084: window 03:03:12+1200.0s lines=3687 running mean=26.3 gen_tput/rank mean=2742 accept mean=3.508 step_ms median=33.86
   running   1-20   n=1218 step_ms median= 24.17 mean= 91.84 accept mean=3.509
   running  21-40   n=2260 step_ms median= 35.39 mean= 35.56 accept mean=3.509
   running  41-64   n= 209 step_ms median= 42.12 mean= 47.75 accept mean=3.496
s16-k218-2p1d4-stickyp2-mr1024-m085d084: window 03:56:15+1200.0s lines=3958 running mean=25.2 gen_tput/rank mean=2816 accept mean=3.512 step_ms median=30.41
   running   1-20   n=1228 step_ms median= 24.66 mean= 93.93 accept mean=3.516
   running  21-40   n=2521 step_ms median= 31.55 mean= 31.99 accept mean=3.510
   running  41-64   n= 209 step_ms median= 42.94 mean= 46.18 accept mean=3.515
s16-k418-2p1d4-stickyp2-mr1024-m085d084: window 04:48:14+1200.0s lines=3809 running mean=25.8 gen_tput/rank mean=2739 accept mean=3.508 step_ms median=32.75
   running   1-20   n=1245 step_ms median= 24.66 mean= 99.25 accept mean=3.499
   running  21-40   n=2394 step_ms median= 34.46 mean= 34.53 accept mean=3.514
   running  41-64   n= 170 step_ms median= 42.53 mean= 42.72 accept mean=3.496
s16-k318-2p1d4-stickyp2-mr1024-m085d084: window 05:38:02+1200.0s lines=3815 running mean=25.8 gen_tput/rank mean=2742 accept mean=3.513 step_ms median=32.65
   running   1-20   n=1248 step_ms median= 24.49 mean= 89.55 accept mean=3.514
   running  21-40   n=2369 step_ms median= 34.33 mean= 34.36 accept mean=3.512
   running  41-64   n= 198 step_ms median= 42.95 mean= 43.14 accept mean=3.516
s16-gn18b-2p1d4-stickyp2-mr1024-m085d084: window 06:37:32+1200.0s lines=3747 running mean=26.0 gen_tput/rank mean=2745 accept mean=3.514 step_ms median=33.38
   running   1-20   n=1233 step_ms median= 24.10 mean=105.39 accept mean=3.511
   running  21-40   n=2317 step_ms median= 35.08 mean= 34.97 accept mean=3.515
   running  41-64   n= 197 step_ms median= 41.71 mean= 48.04 accept mean=3.525
s16-k218b-2p1d4-stickyp2-mr1024-m085d084: window 07:27:36+1200.0s lines=4009 running mean=24.9 gen_tput/rank mean=2810 accept mean=3.508 step_ms median=30.22
   running   1-20   n=1253 step_ms median= 24.53 mean= 96.63 accept mean=3.512
   running  21-40   n=2563 step_ms median= 31.44 mean= 31.84 accept mean=3.508
   running  41-64   n= 193 step_ms median= 42.45 mean= 42.49 accept mean=3.491
s16-k418b-2p1d4-stickyp2-mr1024-m085d084: window 08:18:18+1200.0s lines=3841 running mean=25.6 gen_tput/rank mean=2746 accept mean=3.512 step_ms median=32.34
   running   1-20   n=1255 step_ms median= 24.33 mean= 86.51 accept mean=3.516
   running  21-40   n=2379 step_ms median= 33.94 mean= 34.09 accept mean=3.511
   running  41-64   n= 207 step_ms median= 42.81 mean= 42.95 accept mean=3.503
s16-k318b-2p1d4-stickyp2-mr1024-m085d084: window 09:09:46+1200.0s lines=3776 running mean=26.0 gen_tput/rank mean=2724 accept mean=3.504 step_ms median=32.99
   running   1-20   n=1241 step_ms median= 24.68 mean= 95.76 accept mean=3.509
   running  21-40   n=2301 step_ms median= 34.59 mean= 34.67 accept mean=3.502
   running  41-64   n= 234 step_ms median= 43.04 mean= 43.15 accept mean=3.499

accept mean per arm (window), vs s16-gn18-2p1d4-stickyp2-mr1024-m085d084; tolerance 0.02:
   s16-gn18-2p1d4-stickyp2-mr1024-m085d084: accept=3.508 diff=+0.000 ok
   s16-k218-2p1d4-stickyp2-mr1024-m085d084: accept=3.512 diff=+0.004 ok
   s16-k418-2p1d4-stickyp2-mr1024-m085d084: accept=3.508 diff=-0.000 ok
   s16-k318-2p1d4-stickyp2-mr1024-m085d084: accept=3.513 diff=+0.005 ok
   s16-gn18b-2p1d4-stickyp2-mr1024-m085d084: accept=3.514 diff=+0.006 ok
   s16-k218b-2p1d4-stickyp2-mr1024-m085d084: accept=3.508 diff=+0.000 ok
   s16-k418b-2p1d4-stickyp2-mr1024-m085d084: accept=3.512 diff=+0.004 ok
   s16-k318b-2p1d4-stickyp2-mr1024-m085d084: accept=3.504 diff=-0.004 ok

## pass criteria (D server.log; distinct points per process)

| arm | bpreshuffle lines | of which on our 5 (N,K) | bpreshuffle (N,K) | mxfp8_linear op served | mxfp8_linear op fallback | plugin aiter_mxfp8_blockscaled_linear | smla served | smla not_qualified | smla inaccurate | smla no_workload | smla other |
|---|---|---|---|---|---|---|---|---|---|---|---|
| on | 204 | 0 | N:1280 K:5120 x204 | 0 | - | fallback:out_of_contract 4 | 40 | 32 | 12 | 236 | 0 |
| on.r2 | 204 | 0 | N:1280 K:5120 x204 | 0 | - | fallback:out_of_contract 4 | 40 | 32 | 12 | 236 | 0 |

- INFO on: smla served/not_qualified/inaccurate 40/32/12 (aln6: 40/32/12); mxfp8_linear served 0 (aln6: 0)
calib on r1: finalized=10 windows=10 seconds=16; band=strict ranks_closed=4 band_1=strict ranks_closed_1=4 moe_rec_1=start:200,stop:200,dump:200 band_2=strict ranks_closed_2=4 moe_rec_2=start:200,stop:200,dump:200 band_3=relaxed ranks_closed_3=4 moe_rec_3=start:200,stop:200,dump:200 windows_closed=3 windows_planned=3 
calib ovl2 r1: finalized=10 windows=10 seconds=15; band=strict ranks_closed=4 band_1=strict ranks_closed_1=4 moe_rec_1=start:200,stop:200,dump:200 band_2=strict ranks_closed_2=4 moe_rec_2=start:200,stop:200,dump:200 band_3=relaxed ranks_closed_3=4 moe_rec_3=start:200,stop:200,dump:200 windows_closed=3 windows_planned=3 
calib ovl4 r1: finalized=10 windows=10 seconds=15; band=strict ranks_closed=4 band_1=strict ranks_closed_1=4 moe_rec_1=start:200,stop:200,dump:200 band_2=strict ranks_closed_2=4 moe_rec_2=start:200,stop:200,dump:200 band_3=relaxed ranks_closed_3=4 moe_rec_3=start:200,stop:200,dump:200 windows_closed=3 windows_planned=3 
calib ovl3 r1: finalized=10 windows=10 seconds=14; band=strict ranks_closed=4 band_1=strict ranks_closed_1=4 moe_rec_1=start:200,stop:200,dump:200 band_2=strict ranks_closed_2=4 moe_rec_2=start:200,stop:200,dump:200 band_3=relaxed ranks_closed_3=4 moe_rec_3=start:200,stop:200,dump:200 windows_closed=3 windows_planned=3 
calib on r2: finalized=10 windows=10 seconds=15; band=strict ranks_closed=4 band_1=strict ranks_closed_1=4 moe_rec_1=start:200,stop:200,dump:200 band_2=strict ranks_closed_2=4 moe_rec_2=start:200,stop:200,dump:200 band_3=relaxed ranks_closed_3=4 moe_rec_3=start:200,stop:200,dump:200 windows_closed=3 windows_planned=3 
calib ovl2 r2: finalized=10 windows=10 seconds=15; band=strict ranks_closed=4 band_1=strict ranks_closed_1=4 moe_rec_1=start:200,stop:200,dump:200 band_2=strict ranks_closed_2=4 moe_rec_2=start:200,stop:200,dump:200 band_3=relaxed ranks_closed_3=4 moe_rec_3=start:200,stop:200,dump:200 windows_closed=3 windows_planned=3 
calib ovl4 r2: finalized=10 windows=10 seconds=15; band=strict ranks_closed=4 band_1=strict ranks_closed_1=4 moe_rec_1=start:200,stop:200,dump:200 band_2=relaxed ranks_closed_2=4 moe_rec_2=start:200,stop:200,dump:200 band_3=relaxed ranks_closed_3=4 moe_rec_3=start:200,stop:200,dump:200 windows_closed=3 windows_planned=3 
calib ovl3 r2: finalized=10 windows=10 seconds=15; band=strict ranks_closed=4 band_1=strict ranks_closed_1=4 moe_rec_1=start:200,stop:200,dump:200 band_2=strict ranks_closed_2=4 moe_rec_2=start:200,stop:200,dump:200 band_3=relaxed ranks_closed_3=4 moe_rec_3=start:200,stop:200,dump:200 windows_closed=3 windows_planned=3 
gap_attrib rc=0 (arms on ovl2 ovl4 ovl3 ) -> /mnt/m2m_nobackup/yihou/aklr_node/results_gap_20261209/pd/gap.r18.md
moe_load rc=0 -> /mnt/m2m_nobackup/yihou/aklr_node/results_gap_20261209/pd/moe.r18.md
kfov_hits rc=0 -> /mnt/m2m_nobackup/yihou/aklr_node/results_gap_20261209/pd/kfov.r18.md
windows=[on:3/3,3/3 ovl2:3/3,3/3 ovl4:3/3,3/3 ovl3:3/3,3/3] failed=[] dropped=[] gap_attrib_rc=0
