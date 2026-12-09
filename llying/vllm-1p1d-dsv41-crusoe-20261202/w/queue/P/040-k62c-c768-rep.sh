# FORMAL k62c @ c768 repeat (closes k62c / k61 / k62b / k62c).
source /shared_nfs/liyingli/vllm-pd-dpsk/w/queue/_c30.inc
ARM=arms/k62c-k62b-morip2p.sh CONC=768 GATE=1 EST_MIN=240; export ARM CONC GATE
set -a; source /shared_nfs/liyingli/vllm-pd-dpsk/w/queue/K/k60_mem.env; set +a
