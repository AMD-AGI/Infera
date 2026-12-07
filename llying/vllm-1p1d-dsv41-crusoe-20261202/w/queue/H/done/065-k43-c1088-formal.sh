# FORMAL (filler) k45 @ c1088 on v3-160 vs H/040 (k43 @ c1152 828,836): with decode faster and prefill the limit (P waiting 77
# at c1152) the peak may sit lower; TTFT also improves. Replace with a screened P candidate if one is ready first.
source /shared_nfs/liyingli/vllm-pd-dpsk/w/queue/_c30.inc
DMOE_A4_TAG=a4map4096to2048s; export DMOE_A4_TAG
ARM=arms/k45-k43-pshexpwin.sh CONC=1088 GATE=1 EST_MIN=200; export ARM CONC GATE
# rc=0 node=crsuse2-m2m-v3-160 job=385676 run=cr-H-065-k43-c1088-formal-1205T1711 start=2026-12-05T17:11:15Z min=116
