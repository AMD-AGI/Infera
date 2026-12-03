# Screen: k24 (k23 + DSpark k=2, golden AL 2.43) @ c960 vs E/080 (k23 @ c960) on this node. Re-plan before it starts if E/080
# shows k23 still growing torch reserved / OOM.
source /shared_nfs/liyingli/vllm-pd-dpsk/w/queue/_screen.inc
ARM=arms/k24-k23-k2.sh CONC=960 GATE=1 AX_RETRY_S=99999; export ARM CONC GATE AX_RETRY_S
# rc=0 node=crsuse2-m2m-v3-030 job=379209 run=cr-E-090-k24-c960-s-1203T1735 start=2026-12-03T17:35:16Z min=92
