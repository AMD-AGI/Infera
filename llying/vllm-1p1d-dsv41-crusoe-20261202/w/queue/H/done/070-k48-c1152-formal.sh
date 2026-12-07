# FORMAL k48 (k45 + decode cushion 4 GiB + D GMU 0.95, D KV ~+3%) @ c1152 vs H/055 (k45 841,193) -- keep only if I/060 screen is
# clean (no OOM, reserved flat) and positive; otherwise replace with a k45 c1152 repeat.
source /shared_nfs/liyingli/vllm-pd-dpsk/w/queue/_c30.inc
DMOE_A4_TAG=a4map4096to2048s; export DMOE_A4_TAG
ARM=arms/k48-k45-dcushion4.sh CONC=1152 GATE=1 EST_MIN=200; export ARM CONC GATE
# rc=0 node=crsuse2-m2m-v3-160 job=385676 run=cr-H-070-k48-c1152-formal-1205T1907 start=2026-12-05T19:07:20Z min=124
