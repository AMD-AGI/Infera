# Screen: k48 (k45 + decode cushion 4 GiB + D GMU 0.95, D KV ~+3%) @ c1216 vs I/035 (k45 @ c1216), where D KV is at the wall.
source /shared_nfs/liyingli/vllm-pd-dpsk/w/queue/_screen.inc
DMOE_A4_TAG=a4map4096to2048s; export DMOE_A4_TAG
ARM=arms/k48-k45-dcushion4.sh CONC=1216 GATE=1 EST_MIN=115 AX_RETRY_S=99999; export ARM CONC GATE AX_RETRY_S
# rc=0 node=crsuse2-m2m-v3-208 job=385677 run=cr-I-060-k48-c1216-s-1205T2008 start=2026-12-05T20:08:13Z min=100
