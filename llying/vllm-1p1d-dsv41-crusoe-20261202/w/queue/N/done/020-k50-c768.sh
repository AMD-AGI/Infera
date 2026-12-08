# FORMAL k50 @ c768: same-node reference for N/010 (k61) and N/030 (k98).
source /shared_nfs/liyingli/vllm-pd-dpsk/w/queue/_c30.inc
DMOE_A4_TAG=a4map4096to2048s; export DMOE_A4_TAG
ARM=arms/k50-k45-plpt8k.sh CONC=768 GATE=1 EST_MIN=200; export ARM CONC GATE
# rc=0 node=crsuse2-m2m-v3-162 job=394635 run=cr-N-020-k50-c768-1208T0839 start=2026-12-08T08:39:25Z min=105
