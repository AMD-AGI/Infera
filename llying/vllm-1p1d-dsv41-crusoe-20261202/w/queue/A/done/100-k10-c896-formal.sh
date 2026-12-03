# FORMAL (3600 s) k10 = k05 + k07 + k08 @ c896 on v3-059; compare with A/040 (formal c30, 686,536; window 711,203). GATE=1.
source /shared_nfs/liyingli/vllm-pd-dpsk/w/queue/_c30.inc
ARM=arms/k10-k09-k08.sh GATE=1 EST_MIN=190; export ARM GATE
# rc=0 node=crsuse2-m2m-v3-059 job=377382 run=cr-A-100-k10-c896-formal-1203T0056 start=2026-12-03T00:56:02Z min=110
