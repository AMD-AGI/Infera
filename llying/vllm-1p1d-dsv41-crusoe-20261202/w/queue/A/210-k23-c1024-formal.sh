# FORMAL (3600 s) k23 @ c1024 on v3-059: next concurrency step if A/200 (k23 @ c992) beats k11's plateau (c960 734,003 / c992
# 725,696) with decode KV headroom left. max-num-seqs 512 per rank caps c1024 (running p90 ~398 per rank at c992). Re-plan before
# it starts if A/200 shows no gain or prefill as the limit (then: stack validated P items from E on k23 at the best concurrency).
source /shared_nfs/liyingli/vllm-pd-dpsk/w/queue/_c30.inc
ARM=arms/k23-k11-dmns512-cushion.sh CONC=1024 EST_MIN=180; export ARM CONC
