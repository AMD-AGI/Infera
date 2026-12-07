# FORMAL k45 (k43 + P shared-expert window) @ c1152 vs H/040 (k43 @ c1152) -- only if I/035 (k45 screen) shows the P full step
# dropping; otherwise delete. P is the limit at c1152 (H/040: P waiting 77, throughput flat despite faster decode).
source /shared_nfs/liyingli/vllm-pd-dpsk/w/queue/_c30.inc
DMOE_A4_TAG=a4map4096to2048s; export DMOE_A4_TAG
ARM=arms/k45-k43-pshexpwin.sh CONC=1152 GATE=1 EST_MIN=200; export ARM CONC GATE
# rc=0 node=crsuse2-m2m-v3-160 job=385676 run=cr-H-055-k45-c1152-formal-1205T1511 start=2026-12-05T15:11:58Z min=118
