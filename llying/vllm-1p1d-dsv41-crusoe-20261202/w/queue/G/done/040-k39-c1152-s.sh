# Screen (placeholder; replace with a decode kernel candidate if one is ready first): k39 @ c1152 vs G/010 (k39 @ c1024) on the
# same node -- scouts the concurrency peak ahead of F's formal c1088 run.
source /shared_nfs/liyingli/vllm-pd-dpsk/w/queue/_screen.inc
DMOE_A4_TAG=a4map4096to2048s; export DMOE_A4_TAG
ARM=arms/k39-k38-k27p.sh CONC=1152 GATE=1 EST_MIN=115 AX_RETRY_S=99999; export ARM CONC GATE AX_RETRY_S
# rc=0 node=crsuse2-m2m-v3-235 job=384040 run=cr-G-040-k39-c1152-s-1204T2216 start=2026-12-04T22:16:02Z min=105
