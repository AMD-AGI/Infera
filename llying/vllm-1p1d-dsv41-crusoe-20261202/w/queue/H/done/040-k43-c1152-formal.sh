# FORMAL k43 (D combine/GEMM2 overlap) @ c1152 vs H/030 (k39 @ c1152) -- only if I/025 screen is positive.
source /shared_nfs/liyingli/vllm-pd-dpsk/w/queue/_c30.inc
DMOE_A4_TAG=a4map4096to2048s; export DMOE_A4_TAG
ARM=arms/k43-k39-dmoeoverlap.sh CONC=1152 GATE=1 EST_MIN=200; export ARM CONC GATE AX_RETRY_S
# rc=0 node=crsuse2-m2m-v3-160 job=385676 run=cr-H-040-k43-c1152-formal-1205T1218 start=2026-12-05T12:18:37Z min=125
