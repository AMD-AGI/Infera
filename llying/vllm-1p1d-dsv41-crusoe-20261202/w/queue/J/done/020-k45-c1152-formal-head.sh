# FORMAL k45 @ c1152: clean same-node head for J/030.
source /shared_nfs/liyingli/vllm-pd-dpsk/w/queue/_c30.inc
DMOE_A4_TAG=a4map4096to2048s; export DMOE_A4_TAG
ARM=arms/k45-k43-pshexpwin.sh CONC=1152 GATE=1 EST_MIN=200; export ARM CONC GATE
# rc=143 node=crsuse2-m2m-v3-073 job=389544 run=cr-J-020-k45-c1152-formal-head-1207T0829 start=2026-12-07T08:29:20Z min=0
