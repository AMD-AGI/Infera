# Screen: k10 @ c960 vs 010 (concurrency only; k08 lifted the decode graph cap).
source /shared_nfs/liyingli/vllm-pd-dpsk/w/queue/_screen.inc
ARM=arms/k10-k09-k08.sh CONC=960; export ARM CONC
