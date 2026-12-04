# FORMAL k36 (k33 + P 32k steps + P GMU 0.93) @ c1024 vs F/030 (k33 @ c1024): one variable (P headroom) at the concurrency
# where P queues (A/230 P waiting avg 37).
source /shared_nfs/liyingli/vllm-pd-dpsk/w/queue/_c30.inc
DMOE_TAG=map4096to2048; export DMOE_TAG
ARM=arms/k36-k33-k27p.sh CONC=1024 GATE=0 EST_MIN=190; export ARM CONC GATE
