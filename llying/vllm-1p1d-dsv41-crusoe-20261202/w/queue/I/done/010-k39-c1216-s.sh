# Screen k39 @ c1216: head of the new screening node + concurrency scout ahead of H (replace later entries with candidates from the G/030 P/D breakdown).
source /shared_nfs/liyingli/vllm-pd-dpsk/w/queue/_screen.inc
DMOE_A4_TAG=a4map4096to2048s; export DMOE_A4_TAG
ARM=arms/k39-k38-k27p.sh CONC=1216 GATE=1 EST_MIN=115 AX_RETRY_S=99999; export ARM CONC GATE AX_RETRY_S
# rc=0 node=crsuse2-m2m-v3-208 job=385677 run=cr-I-010-k39-c1216-s-1205T0628 start=2026-12-05T06:28:29Z min=111
