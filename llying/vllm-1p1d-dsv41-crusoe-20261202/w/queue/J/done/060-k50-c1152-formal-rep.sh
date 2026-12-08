# FORMAL k50 @ c1152 repeat (confirms +1.5% / TTFT -32%; filler that keeps the node busy).
source /shared_nfs/liyingli/vllm-pd-dpsk/w/queue/_c30.inc
DMOE_A4_TAG=a4map4096to2048s; export DMOE_A4_TAG
ARM=arms/k50-k45-plpt8k.sh CONC=1152 GATE=1 EST_MIN=200; export ARM CONC GATE
# rc=0 node=crsuse2-m2m-v3-073 job=389544 run=cr-J-060-k50-c1152-formal-rep-1207T1624 start=2026-12-07T16:24:00Z min=117
