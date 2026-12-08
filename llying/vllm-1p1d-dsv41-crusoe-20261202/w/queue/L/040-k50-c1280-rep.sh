# FORMAL k50 @ c1280 repeat (only meaningful if L/020 > head; delete otherwise).
source /shared_nfs/liyingli/vllm-pd-dpsk/w/queue/_c30.inc
DMOE_A4_TAG=a4map4096to2048s; export DMOE_A4_TAG
ARM=arms/k50-k45-plpt8k.sh CONC=1280 GATE=1 EST_MIN=200; export ARM CONC GATE
