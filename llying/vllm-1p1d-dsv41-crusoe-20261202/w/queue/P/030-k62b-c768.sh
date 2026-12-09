# FORMAL k62b (k61 + FP4 dispatch only) @ c768.
source /shared_nfs/liyingli/vllm-pd-dpsk/w/queue/_c30.inc
ARM=arms/k62b-k61-morifp4.sh CONC=768 GATE=1 EST_MIN=240; export ARM CONC GATE
set -a; source /shared_nfs/liyingli/vllm-pd-dpsk/w/queue/K/k60_mem.env; set +a
