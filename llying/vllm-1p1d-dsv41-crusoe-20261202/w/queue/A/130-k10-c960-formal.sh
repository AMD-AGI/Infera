# FORMAL (3600 s) k10 @ c960 on v3-059: next concurrency point after A/100 (c896 694,221) and A/110 (c928 705,485); is the
# peak still rising? (E/030 screens k10 @ c960 on another node.)
source /shared_nfs/liyingli/vllm-pd-dpsk/w/queue/_c30.inc
ARM=arms/k10-k09-k08.sh CONC=960 EST_MIN=180; export ARM CONC
