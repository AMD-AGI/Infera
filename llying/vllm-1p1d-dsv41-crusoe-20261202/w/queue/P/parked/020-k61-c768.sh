# FORMAL k61 @ c768: same-node reference for P/010 k62c and P/030 k62b.
source /shared_nfs/liyingli/vllm-pd-dpsk/w/queue/_c30.inc
ARM=arms/k61-k60-a4w4ep.sh CONC=768 GATE=1 EST_MIN=240; export ARM CONC GATE
set -a; source /shared_nfs/liyingli/vllm-pd-dpsk/w/queue/K/k60_mem.env; set +a
