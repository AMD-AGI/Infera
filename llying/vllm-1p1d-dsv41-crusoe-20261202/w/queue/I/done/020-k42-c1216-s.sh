# Screen: k42 (k39 + P 48k steps + P GMU 0.90) @ c1216 vs I/010 (k39 @ c1216) on the same node.
source /shared_nfs/liyingli/vllm-pd-dpsk/w/queue/_screen.inc
DMOE_A4_TAG=a4map4096to2048s; export DMOE_A4_TAG
ARM=arms/k42-k39-p48k.sh CONC=1216 GATE=1 EST_MIN=115 AX_RETRY_S=99999; export ARM CONC GATE AX_RETRY_S
# rc=0 node=crsuse2-m2m-v3-208 job=385677 run=cr-I-020-k42-c1216-s-1205T1001 start=2026-12-05T10:01:16Z min=99
