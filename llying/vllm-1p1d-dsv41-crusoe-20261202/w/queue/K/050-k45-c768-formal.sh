# K/050 (12-07): FORMAL k45 @ c768, same-node baseline for K/040 (PROFILE_AT=3000 as K/040, so both carry the same probe cost).
source /shared_nfs/liyingli/vllm-pd-dpsk/w/queue/_c30.inc
DMOE_A4_TAG=a4map4096to2048s; export DMOE_A4_TAG
ARM=arms/k45-k43-pshexpwin.sh CONC=768 GATE=1 PROFILE_AT=3000 EST_MIN=200; export ARM CONC GATE PROFILE_AT
