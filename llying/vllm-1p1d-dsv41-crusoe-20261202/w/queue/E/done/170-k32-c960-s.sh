# Screen: k32 (k24 + decode shared experts on the main stream) @ c960 vs E/150 (k24) on v3-030; bit-exact, no gate.
source /shared_nfs/liyingli/vllm-pd-dpsk/w/queue/_screen.inc
ARM=arms/k32-k24-dshexp-main.sh CONC=960 AX_RETRY_S=99999; export ARM CONC AX_RETRY_S
# rc=0 node=crsuse2-m2m-v3-030 job=379209 run=cr-E-170-k32-c960-s-1204T0533 start=2026-12-04T05:33:05Z min=87
