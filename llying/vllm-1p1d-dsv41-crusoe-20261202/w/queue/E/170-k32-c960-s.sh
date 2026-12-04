# Screen: k32 (k24 + decode shared experts on the main stream) @ c960 vs E/150 (k24) on v3-030; bit-exact, no gate.
source /shared_nfs/liyingli/vllm-pd-dpsk/w/queue/_screen.inc
ARM=arms/k32-k24-dshexp-main.sh CONC=960 AX_RETRY_S=99999; export ARM CONC AX_RETRY_S
