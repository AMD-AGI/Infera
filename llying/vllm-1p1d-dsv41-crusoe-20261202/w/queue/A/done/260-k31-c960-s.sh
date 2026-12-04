# Screen (2400 s): k31 (k24 + decode aux stream normal priority) @ c960 on v3-059 vs A/250 (k24 @ c960 formal, same node).
# Bit-exact -> no gate. Fits the job's remaining time after A/250 (~180 min).
source /shared_nfs/liyingli/vllm-pd-dpsk/w/queue/_screen.inc
ARM=arms/k31-k24-dauxprio0.sh CONC=960 AX_RETRY_S=99999; export ARM CONC AX_RETRY_S
# rc=0 node=crsuse2-m2m-v3-059 job=377382 run=cr-A-260-k31-c960-s-1204T0519 start=2026-12-04T05:19:01Z min=89
