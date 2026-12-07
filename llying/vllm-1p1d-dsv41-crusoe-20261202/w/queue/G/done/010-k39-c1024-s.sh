# Screen: k39 @ c1024 -- head of the new screening node (best config; E/220 847,899 window on v3-030).
source /shared_nfs/liyingli/vllm-pd-dpsk/w/queue/_screen.inc
DMOE_A4_TAG=a4map4096to2048s; export DMOE_A4_TAG
ARM=arms/k39-k38-k27p.sh CONC=1024 GATE=1 EST_MIN=115 AX_RETRY_S=99999; export ARM CONC GATE AX_RETRY_S
# rc=0 node=crsuse2-m2m-v3-235 job=384040 run=cr-G-010-k39-c1024-s-1204T1605 start=2026-12-04T16:05:03Z min=105
