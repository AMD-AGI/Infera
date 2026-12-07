# FORMAL k39 @ c1216 vs H/010: concurrency push (c1088 -> c1152 still +1.3% on F, D KV 0.80, D running 371).
source /shared_nfs/liyingli/vllm-pd-dpsk/w/queue/_c30.inc
DMOE_A4_TAG=a4map4096to2048s; export DMOE_A4_TAG
ARM=arms/k39-k38-k27p.sh CONC=1216 GATE=1 EST_MIN=200; export ARM CONC GATE AX_RETRY_S
# rc=0 node=crsuse2-m2m-v3-160 job=385676 run=cr-H-020-k39-c1216-formal-1205T0819 start=2026-12-05T08:19:40Z min=120
