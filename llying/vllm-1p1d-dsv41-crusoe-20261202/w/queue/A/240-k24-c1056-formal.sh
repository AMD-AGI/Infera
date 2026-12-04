# FORMAL (3600 s) next concurrency step: k24 @ c1056 on v3-059 -- only if A/230 (k24 @ c1024) beats A/220 (c960) with D KV / P queue
# not saturated; otherwise replace with the stack of validated E items (k27 / k28 if positive) at the best concurrency.
source /shared_nfs/liyingli/vllm-pd-dpsk/w/queue/_c30.inc
ARM=arms/k24-k23-k2.sh CONC=1056 GATE=0 EST_MIN=190; export ARM CONC GATE
