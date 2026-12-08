# FORMAL k50 @ c1280 (B, closes B A A B with L/020).
source /shared_nfs/liyingli/vllm-pd-dpsk/w/queue/_c30.inc
DMOE_A4_TAG=a4map4096to2048s; export DMOE_A4_TAG
ARM=arms/k50-k45-plpt8k.sh CONC=1280 GATE=1 EST_MIN=200; export ARM CONC GATE
# rc=0 node=crsuse2-m2m-v3-119 job=393425 run=cr-L-050-k50-c1280-B2-1208T1028 start=2026-12-08T10:28:21Z min=121
