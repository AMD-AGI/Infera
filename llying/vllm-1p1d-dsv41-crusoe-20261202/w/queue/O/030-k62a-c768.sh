# FORMAL k62a (k61 + MoRI AUTO launch config) @ c768 vs O/040 k61 same node (d_step_bins).
source /shared_nfs/liyingli/vllm-pd-dpsk/w/queue/_c30.inc
ARM=arms/k62a-k61-moriauto.sh CONC=768 GATE=1 EST_MIN=240; export ARM CONC GATE
set -a; source /shared_nfs/liyingli/vllm-pd-dpsk/w/queue/K/k60_mem.env; set +a
