# FORMAL k50 @ c1152, later run on the same node as O/010 (first-run slowness check: O/010 vs this).
source /shared_nfs/liyingli/vllm-pd-dpsk/w/queue/_c30.inc
DMOE_A4_TAG=a4map4096to2048s; export DMOE_A4_TAG
ARM=arms/k50-k45-plpt8k.sh CONC=1152 GATE=1 EST_MIN=200; export ARM CONC GATE
# rc=0 node=crsuse2-m2m-v3-075 job=398975 run=cr-O-050-k50-c1152-later-1209T1505 start=2026-12-09T15:05:58Z min=119
