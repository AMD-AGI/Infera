# FORMAL k49 (k45 + upstream mega_mhc backport: aiter #7818/#8694/#8663/#8840; P 32k -2.22 ms/step, gfx950 hazard fix) @ c1152
# vs J/020 (k45 head). Unit tests mhcup1/mhcup2 PASS (prebuilt/PASS.json). User approved running the vendored upstream kernel (12-07).
source /shared_nfs/liyingli/vllm-pd-dpsk/w/queue/_c30.inc
DMOE_A4_TAG=a4map4096to2048s; export DMOE_A4_TAG
ARM=arms/k49-k45-mhcup.sh CONC=1152 GATE=1 EST_MIN=200; export ARM CONC GATE
# rc=0 node=crsuse2-m2m-v3-073 job=389544 run=cr-J-035-k49-c1152-formal-1207T1028 start=2026-12-07T10:28:37Z min=119
