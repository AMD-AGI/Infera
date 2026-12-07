# FORMAL k45 @ c1152 on a new node: warm-up head (fresh-job first rounds have run 5-20% slow).
source /shared_nfs/liyingli/vllm-pd-dpsk/w/queue/_c30.inc
DMOE_A4_TAG=a4map4096to2048s; export DMOE_A4_TAG
ARM=arms/k45-k43-pshexpwin.sh CONC=1152 GATE=1 EST_MIN=200; export ARM CONC GATE
# rc=0 node=crsuse2-m2m-v3-073 job=389544 run=cr-J-010-k45-c1152-formal-1207T0627 start=2026-12-07T06:27:15Z min=122
