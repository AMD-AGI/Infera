# FORMAL k39 @ c1152 tail baseline on v3-160 (drift check for H/040-H/050); replace with the next ranked candidate if ready.
source /shared_nfs/liyingli/vllm-pd-dpsk/w/queue/_c30.inc
DMOE_A4_TAG=a4map4096to2048s; export DMOE_A4_TAG
ARM=arms/k39-k38-k27p.sh CONC=1152 GATE=1 EST_MIN=200; export ARM CONC GATE
# rc=143 node=crsuse2-m2m-v3-160 job=385676 run=cr-H-060-k39-c1152-tail-formal-1205T1710 start=2026-12-05T17:10:17Z min=0
