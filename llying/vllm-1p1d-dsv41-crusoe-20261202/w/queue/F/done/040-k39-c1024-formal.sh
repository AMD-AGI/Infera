# FORMAL k39 (k38 + P 32k steps + P GMU 0.93) @ c1024 vs F/030 (k38 @ c1024): one variable (P headroom).
source /shared_nfs/liyingli/vllm-pd-dpsk/w/queue/_c30.inc
DMOE_A4_TAG=a4map4096to2048s; export DMOE_A4_TAG
ARM=arms/k39-k38-k27p.sh CONC=1024 GATE=0 EST_MIN=190; export ARM CONC GATE
# rc=0 node=crsuse2-m2m-v3-160 job=382750 run=cr-F-040-k39-c1024-formal-1204T1448 start=2026-12-04T14:48:58Z min=114
