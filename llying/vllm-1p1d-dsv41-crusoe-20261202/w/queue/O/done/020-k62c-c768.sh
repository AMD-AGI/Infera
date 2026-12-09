# FORMAL k62c (k61 + FP4 dispatch + p2p combine; unit-tested 12-09) @ c768; D step vs O/030 k61 (d_step_bins, same node).
source /shared_nfs/liyingli/vllm-pd-dpsk/w/queue/_c30.inc
ARM=arms/k62c-k62b-morip2p.sh CONC=768 GATE=1 EST_MIN=240; export ARM CONC GATE
set -a; source /shared_nfs/liyingli/vllm-pd-dpsk/w/queue/K/k60_mem.env; set +a
# rc=0 node=crsuse2-m2m-v3-075 job=398975 run=cr-O-020-k62c-c768-1209T1110 start=2026-12-09T11:10:20Z min=122
