# DIAG k96 (k60 DEP2 + decode kernel profiling) @ c768, profile at 3000 s. Not scored.
source /shared_nfs/liyingli/vllm-pd-dpsk/w/queue/_c30.inc
ARM=arms/k96-k60-dprof-diag.sh CONC=768 GATE=1 PROFILE_AT=3000 EST_MIN=240; export ARM CONC GATE PROFILE_AT
set -a; source /shared_nfs/liyingli/vllm-pd-dpsk/w/queue/K/k60_mem.env; set +a
K60_D_GMU=0.89; export K60_D_GMU  # profiling headroom (c1152 at 0.92 hit OOM / launch out-of-resources)
