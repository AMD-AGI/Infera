# FORMAL k50 @ c1152 on the old stack (crusoe's own best P2D2 recipe, entries M/030 and Q/020 earlier: 837,729 -
# 863,378), right after 010-u16 on the same node: the strict same-node pair for the 860k alignment.
source /shared_nfs/liyingli/vllm-pd-dpsk/w/queue/_c30.inc
DMOE_A4_TAG=a4map4096to2048s; export DMOE_A4_TAG
ARM=arms/k50-k45-plpt8k.sh CONC=1152 GATE=1 EST_MIN=200; export ARM CONC GATE EST_MIN
