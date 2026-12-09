# FORMAL k62c (k61 + FP4 dispatch + p2p combine) @ c768. ABBA with P/020 k61, P/030 k62b... judged by d_step_bins vs P/020.
source /shared_nfs/liyingli/vllm-pd-dpsk/w/queue/_c30.inc
ARM=arms/k62c-k62b-morip2p.sh CONC=768 GATE=1 EST_MIN=240; export ARM CONC GATE
set -a; source /shared_nfs/liyingli/vllm-pd-dpsk/w/queue/K/k60_mem.env; set +a
