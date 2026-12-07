# K/030 (12-07): FORMAL k45 @ c1152 = the same-node baseline for K/020 (current best D: DP2 TP2-MoE, a4w4 + fp4 dispatch + combine overlap).
source /shared_nfs/liyingli/vllm-pd-dpsk/w/queue/_c30.inc
DMOE_A4_TAG=a4map4096to2048s; export DMOE_A4_TAG
ARM=arms/k45-k43-pshexpwin.sh CONC=1152 GATE=1 EST_MIN=200; export ARM CONC GATE
