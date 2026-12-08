# FORMAL k45 @ c1152 second tail (drift check for J/050 k51, J/060 k50 rep).
source /shared_nfs/liyingli/vllm-pd-dpsk/w/queue/_c30.inc
DMOE_A4_TAG=a4map4096to2048s; export DMOE_A4_TAG
ARM=arms/k45-k43-pshexpwin.sh CONC=1152 GATE=1 EST_MIN=200; export ARM CONC GATE
# rc=0 node=crsuse2-m2m-v3-073 job=389544 run=cr-J-070-k45-c1152-formal-tail2-1207T1821 start=2026-12-07T18:21:46Z min=118
