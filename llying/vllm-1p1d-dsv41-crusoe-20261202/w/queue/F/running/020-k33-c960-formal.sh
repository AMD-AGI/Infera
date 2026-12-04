# FORMAL (3600 s) k33 (k24 + decode aiter MoE table 4096->2048 row) @ c960 vs F/010 (k24) on the same node, GATE=1.
# Only if E/180 (k33 screen) shows a decode step drop; otherwise replace/delete before F/010 ends.
source /shared_nfs/liyingli/vllm-pd-dpsk/w/queue/_c30.inc
DMOE_TAG=map4096to2048; export DMOE_TAG
ARM=arms/k33-k24-dmoecsv.sh CONC=960 GATE=1 EST_MIN=200; export ARM CONC GATE
