# FORMAL k45 @ c1152 repeat on v3-160 (confirms the 841,193 best; filler -- replace with a newer screened candidate if ready).
source /shared_nfs/liyingli/vllm-pd-dpsk/w/queue/_c30.inc
DMOE_A4_TAG=a4map4096to2048s; export DMOE_A4_TAG
ARM=arms/k45-k43-pshexpwin.sh CONC=1152 GATE=1 EST_MIN=200; export ARM CONC GATE
# rc=0 node=crsuse2-m2m-v3-160 job=385676 run=cr-H-080-k45-c1152-formal-rep-1205T2111 start=2026-12-05T21:11:52Z min=119
