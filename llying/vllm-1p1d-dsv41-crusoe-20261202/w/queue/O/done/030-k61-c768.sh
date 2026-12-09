# FORMAL k61 @ c768: same-node reference for O/020 k62c.
source /shared_nfs/liyingli/vllm-pd-dpsk/w/queue/_c30.inc
ARM=arms/k61-k60-a4w4ep.sh CONC=768 GATE=1 EST_MIN=240; export ARM CONC GATE
set -a; source /shared_nfs/liyingli/vllm-pd-dpsk/w/queue/K/k60_mem.env; set +a
# rc=0 node=crsuse2-m2m-v3-075 job=398975 run=cr-O-030-k61-c768-1209T1312 start=2026-12-09T13:12:53Z min=113
