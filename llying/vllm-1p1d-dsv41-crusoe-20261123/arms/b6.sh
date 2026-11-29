# b6 candidate (11-29 02:10) = b4 + OffloadingConnector CPU tier in HIP VMM host memory (R29/R36, +1.1% vs UMBP with pins)
# with session pins kept and the router's load cap (ROUTER_CAP=<tag> in the run env, pipeline17) instead of affinity off
# (R33/R34: per-rank CPU tier + no pins collapses). Run with UMBP=0 SMOKE_MIN_OK=7 and
# EXTRA_INSTR="p_fp4_dispatch mxfp4_dequant p_fp8_combine offload_canonical offload_vmm3".
source /home/liyingli/bench_agentx/vllm-dsv41-crusoe-20261123/arms/b5b.sh
