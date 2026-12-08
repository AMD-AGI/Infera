# FORMAL k51 (k50 + k49 stacked) @ c1152 on v3-073 -- keep only if J/035 (k49) is not negative; vs J/030 (k50) and J/040 (k45 tail).
source /shared_nfs/liyingli/vllm-pd-dpsk/w/queue/_c30.inc
DMOE_A4_TAG=a4map4096to2048s; export DMOE_A4_TAG
ARM=arms/k51-k50-mhcup.sh CONC=1152 GATE=1 EST_MIN=200; export ARM CONC GATE
# rc=0 node=crsuse2-m2m-v3-073 job=389544 run=cr-J-050-k51-c1152-formal-1207T1426 start=2026-12-07T14:26:41Z min=117
