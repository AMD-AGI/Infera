# K/040 (12-07): FORMAL k60 @ c768: D at ~250-280 reqs/rank = ~750-850 rows/step, inside the amd_kernels row ranges
# (1-1024; indexer / sparse_mla / dense_gemm 1-768), which c1152 (~420 reqs/rank, ~1280 rows) mostly exceeds.
# PROFILE_AT=3000: torch traces of P and D late in the hour, for the MoE share of the DEP2 decode step (DEP4 extrapolation).
source /shared_nfs/liyingli/vllm-pd-dpsk/w/queue/_c30.inc
ARM=arms/k60-dep2-8a13616.sh CONC=768 GATE=1 PROFILE_AT=3000 EST_MIN=240; export ARM CONC GATE PROFILE_AT
[[ ! -e /shared_nfs/liyingli/vllm-pd-dpsk/w/queue/K/.k60-smoke-ok && -e /shared_nfs/liyingli/vllm-pd-dpsk/w/queue/K/.k60-smoke-ok-pmin ]] && { K60_P=min; export K60_P; }
# 12-07: smoke passed only on the retry with D GMU 0.89 (0.92 -> "too many resources requested for launch" at bring-up).
K60_D_GMU=0.89; export K60_D_GMU
[[ -s /shared_nfs/liyingli/vllm-pd-dpsk/w/queue/K/k60_mem.env ]] && { set -a; source /shared_nfs/liyingli/vllm-pd-dpsk/w/queue/K/k60_mem.env; set +a; }
# rc=0 node=crsuse2-m2m-v3-244 job=391340 run=cr-K-040-k60-c768-formal-1207T1652 start=2026-12-07T16:52:53Z min=114
