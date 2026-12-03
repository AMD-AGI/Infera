# Screen: k10 @ c960 vs 010 (concurrency only; k08 lifted the decode graph cap).
source /shared_nfs/liyingli/vllm-pd-dpsk/w/queue/_screen.inc
ARM=arms/k10-k09-k08.sh CONC=960; export ARM CONC
# rc=0 node=crsuse2-m2m-v3-030 job=379209 run=cr-E-030-k10-c960-s-1203T0721 start=2026-12-03T07:21:51Z min=89
