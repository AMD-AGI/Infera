# FORMAL k39 (k38 + P 32k steps + P GMU 0.93) @ c960 vs F/025 (k38 @ c960) on v3-160 -- only if E/210 (k39 screen) is positive.
source /shared_nfs/liyingli/vllm-pd-dpsk/w/queue/_c30.inc
DMOE_A4_TAG=a4map4096to2048s; export DMOE_A4_TAG
ARM=arms/k39-k38-k27p.sh CONC=960 GATE=1 EST_MIN=200; export ARM CONC GATE
# rc=0 node=crsuse2-m2m-v3-160 job=382750 run=cr-F-030-k39-c960-formal-1204T1257 start=2026-12-04T12:57:39Z min=111
