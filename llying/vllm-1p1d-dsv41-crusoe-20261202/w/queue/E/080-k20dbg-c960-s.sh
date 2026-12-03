# DIAGNOSTIC (12-03): k20 @ c960 again with VLLM_DEBUG_WORKSPACE=1 on decode, no AgentX retry. k15 / k20 shrink the profiled
# decode workspace reservation, then torch's reserved memory grows +3-4 GiB at run time (E/040 k15: 271.3 -> 275.4 GiB;
# E/070 k20: 270.8 -> 274.0 GiB; k11 only +0.1 GiB) and a scratch allocation fails at warmup minute ~46. The debug env prints
# every "Resized workspace ... MB" so we see which buffer grows and when.
source /shared_nfs/liyingli/vllm-pd-dpsk/w/queue/_screen.inc
ARM=arms/k20-k11-dmns512-t2048.sh CONC=960 AX_RETRY_S=99999; export ARM CONC AX_RETRY_S
D_DIAG_ENV="VLLM_DEBUG_WORKSPACE=1"; export D_DIAG_ENV
