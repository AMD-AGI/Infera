# FORMAL (3600 s) k10 @ c928 on v3-059 (one variable vs A/100: concurrency; k08 removes the decode graph cap, the peak may move right).
source /shared_nfs/liyingli/vllm-pd-dpsk/w/queue/_c30.inc
ARM=arms/k10-k09-k08.sh CONC=928 EST_MIN=180; export ARM CONC
# rc=0 node=crsuse2-m2m-v3-059 job=377382 run=cr-A-110-k10-c928-formal-1203T0246 start=2026-12-03T02:46:59Z min=107
