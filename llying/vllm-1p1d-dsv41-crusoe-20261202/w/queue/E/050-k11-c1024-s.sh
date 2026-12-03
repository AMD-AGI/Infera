# Screen: k11 @ c1024 -- next concurrency step of the peak search (vs E/040 on the same node).
source /shared_nfs/liyingli/vllm-pd-dpsk/w/queue/_screen.inc
ARM=arms/k11-k10-k3.sh CONC=1024; export ARM CONC
