# Screen: k24 @ c960 on v3-030 -- sandwich tail for E/160-E/180 (k30, k32, k33; head E/150) to drift-correct k33.
source /shared_nfs/liyingli/vllm-pd-dpsk/w/queue/_screen.inc
ARM=arms/k24-k23-k2.sh CONC=960 AX_RETRY_S=99999; export ARM CONC AX_RETRY_S
# rc=0 node=crsuse2-m2m-v3-030 job=379209 run=cr-E-190-k24-c960-tail-s-1204T0833 start=2026-12-04T08:33:01Z min=87
