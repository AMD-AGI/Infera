# FORMAL k61 (DEP2 + MoRI + aiter a4w4 fused_moe) @ c768: D step vs N/020 k50 at equal reqs/rank (scripts/d_step_bins.py).
source /shared_nfs/liyingli/vllm-pd-dpsk/w/queue/_c30.inc
ARM=arms/k61-k60-a4w4ep.sh CONC=768 GATE=1 EST_MIN=240; export ARM CONC GATE
set -a; source /shared_nfs/liyingli/vllm-pd-dpsk/w/queue/K/k60_mem.env; set +a
