# Screen: k39 @ c1024 again on v3-235 -- G/010 was a slow first round on this node (P full-step cadence 600 ms vs ~450, P waiting
# 148, TTFT p50 13.6 s; 1.87 TB page cache primed to only 300 GB free because of a co-tenant). Second rounds have been healthy.
source /shared_nfs/liyingli/vllm-pd-dpsk/w/queue/_screen.inc
DMOE_A4_TAG=a4map4096to2048s; export DMOE_A4_TAG
ARM=arms/k39-k38-k27p.sh CONC=1024 GATE=1 EST_MIN=115 AX_RETRY_S=99999; export ARM CONC GATE AX_RETRY_S
# rc=0 node=crsuse2-m2m-v3-235 job=384040 run=cr-G-015-k39-c1024-head2-s-1204T1750 start=2026-12-04T17:50:46Z min=94
