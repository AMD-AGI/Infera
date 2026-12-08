# DIAG k98 (k61 + decode profiling) @ c768, profile at 3000 s. Not scored. Delete if N/010 failed to come up.
source /shared_nfs/liyingli/vllm-pd-dpsk/w/queue/_c30.inc
ARM=arms/k98-k61-dprof-diag.sh CONC=768 GATE=1 PROFILE_AT=3000 EST_MIN=240; export ARM CONC GATE PROFILE_AT
set -a; source /shared_nfs/liyingli/vllm-pd-dpsk/w/queue/K/k60_mem.env; set +a
K60_D_GMU=0.89; export K60_D_GMU
# rc=0 node=crsuse2-m2m-v3-162 job=394635 run=cr-N-030-k98-c768-dprof-1208T1024 start=2026-12-08T10:24:53Z min=111
