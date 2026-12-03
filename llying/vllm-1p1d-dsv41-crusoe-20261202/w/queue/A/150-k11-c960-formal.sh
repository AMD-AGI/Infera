# FORMAL (3600 s) k11 (k10 + DSpark k=3, golden AL 2.90) @ c960 on v3-059: one variable vs A/130 (k10 @ c960 formal,
# 718,880, the current peak) on the same node. Candidates are measured at the current best concurrency from now on.
source /shared_nfs/liyingli/vllm-pd-dpsk/w/queue/_c30.inc
ARM=arms/k11-k10-k3.sh CONC=960 EST_MIN=180; export ARM CONC
