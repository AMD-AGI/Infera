# FORMAL k50 @ c1152 (A). L/010 head was a slow first round on a fresh node (P cadence 512 vs 419 ms, KFD evictions 289 s) -> L/020..050 form B A A B. Delete 040/050 if this beats L/020 (c1280) by > 1%.
source /shared_nfs/liyingli/vllm-pd-dpsk/w/queue/_c30.inc
DMOE_A4_TAG=a4map4096to2048s; export DMOE_A4_TAG
ARM=arms/k50-k45-plpt8k.sh CONC=1152 GATE=1 EST_MIN=200; export ARM CONC GATE
