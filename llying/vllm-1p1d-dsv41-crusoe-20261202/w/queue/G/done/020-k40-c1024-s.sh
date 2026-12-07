# Screen: k40 (k39 with DSpark k=3, AL 2.90) @ c1024 vs G/010 (k39, k=2) on the same node. Judge on decode per-output-token
# time at equal reqs (steplog-d) and throughput.
source /shared_nfs/liyingli/vllm-pd-dpsk/w/queue/_screen.inc
DMOE_A4_TAG=a4map4096to2048s; export DMOE_A4_TAG
ARM=arms/k40-k39-k3.sh CONC=1024 GATE=1 EST_MIN=115 AX_RETRY_S=99999; export ARM CONC GATE AX_RETRY_S
# rc=0 node=crsuse2-m2m-v3-235 job=384040 run=cr-G-020-k40-c1024-s-1204T1925 start=2026-12-04T19:25:16Z min=93
