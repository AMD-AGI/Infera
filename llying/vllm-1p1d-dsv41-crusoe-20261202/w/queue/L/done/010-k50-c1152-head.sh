# FORMAL k50 (new best) @ c1152 head baseline for the c1280 push (12-08).
source /shared_nfs/liyingli/vllm-pd-dpsk/w/queue/_c30.inc
DMOE_A4_TAG=a4map4096to2048s; export DMOE_A4_TAG
ARM=arms/k50-k45-plpt8k.sh CONC=1152 GATE=1 EST_MIN=200; export ARM CONC GATE
# rc=0 node=crsuse2-m2m-v3-119 job=393425 run=cr-L-010-k50-c1152-head-1208T0226 start=2026-12-08T02:26:31Z min=124
