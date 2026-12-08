# FORMAL k50 @ c1152 (A, second of B A A B).
source /shared_nfs/liyingli/vllm-pd-dpsk/w/queue/_c30.inc
DMOE_A4_TAG=a4map4096to2048s; export DMOE_A4_TAG
ARM=arms/k50-k45-plpt8k.sh CONC=1152 GATE=1 EST_MIN=200; export ARM CONC GATE
# rc=0 node=crsuse2-m2m-v3-119 job=393425 run=cr-L-040-k50-c1152-A2-1208T0830 start=2026-12-08T08:30:48Z min=117
