# DIAG k97 (k50 + decode kernel profiling) @ c768, profile at 3000 s: same-node reference for M/010. Not scored.
source /shared_nfs/liyingli/vllm-pd-dpsk/w/queue/_c30.inc
DMOE_A4_TAG=a4map4096to2048s; export DMOE_A4_TAG
ARM=arms/k97-k50-dprof-diag.sh CONC=768 GATE=1 PROFILE_AT=3000 EST_MIN=240; export ARM CONC GATE PROFILE_AT
