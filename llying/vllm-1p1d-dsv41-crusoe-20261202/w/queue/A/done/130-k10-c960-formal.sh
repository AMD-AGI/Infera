# FORMAL (3600 s) k10 @ c960 on v3-059: next concurrency point after A/100 (c896 694,221) and A/110 (c928 705,485); is the
# peak still rising? (E/030 screens k10 @ c960 on another node.)
source /shared_nfs/liyingli/vllm-pd-dpsk/w/queue/_c30.inc
ARM=arms/k10-k09-k08.sh CONC=960 EST_MIN=180; export ARM CONC
# rc=0 node=crsuse2-m2m-v3-059 job=377382 run=cr-A-130-k10-c960-formal-1203T0600 start=2026-12-03T06:00:31Z min=108
