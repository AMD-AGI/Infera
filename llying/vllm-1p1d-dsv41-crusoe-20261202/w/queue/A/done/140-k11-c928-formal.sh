# FORMAL (3600 s) k11 (k10 + DSpark k=3, golden AL 2.90) @ c928 on v3-059: one variable vs A/110 (k10 @ c928 formal,
# 705,485) on the same node. E/020 screening: D step 86.2 ms at 342 requests (k10 ~99 ms), per-token D time -2.6 pct.
source /shared_nfs/liyingli/vllm-pd-dpsk/w/queue/_c30.inc
ARM=arms/k11-k10-k3.sh CONC=928 GATE=1 EST_MIN=190; export ARM CONC GATE
# rc=0 node=crsuse2-m2m-v3-059 job=377382 run=cr-A-140-k11-c928-formal-1203T0749 start=2026-12-03T07:49:09Z min=112
