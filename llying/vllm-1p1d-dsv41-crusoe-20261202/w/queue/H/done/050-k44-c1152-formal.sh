# FORMAL k44 (k43 + P 48k steps) @ c1152 vs H/040 -- only if I/020 (k42) and I/030 (k44) screens are positive.
source /shared_nfs/liyingli/vllm-pd-dpsk/w/queue/_c30.inc
DMOE_A4_TAG=a4map4096to2048s; export DMOE_A4_TAG
ARM=arms/k44-k43-p48k.sh CONC=1152 GATE=1 EST_MIN=200; export ARM CONC GATE AX_RETRY_S
# rc=143 node=crsuse2-m2m-v3-160 job=385676 run=cr-H-050-k44-c1152-formal-1205T1424 start=2026-12-05T14:24:33Z min=47
