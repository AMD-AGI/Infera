# c3 (11-29, AUS) = PARENT + prefill MoE chunk pipeline (instr/p_moe_chunk.py, phase 1 of analysis/dbo-feasibility.zh-CN.md):
# each eager MoE layer with >= 4096 tokens over both DP ranks is split into MOE_CHUNKS (default 3) token chunks so one chunk's experts overlap
# the other chunk's all-gather / reduce-scatter on a high-priority comm stream. Composes with p_fp4_dispatch,
# p_fp8_combine and the aux-stream shared experts. Needs EXTRA_INSTR to include p_moe_chunk, e.g.
# EXTRA_INSTR="p_fp4_dispatch mxfp4_dequant p_fp8_combine offload_canonical offload_vmm3 p_moe_chunk".
# Check the P log for "[p_moe_chunk] patched ..." and "[p_moe_chunk] pid ... rank r: K=2 sizes ...".
PARENT=${PARENT:-/perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w/arms/c2-pnograph.sh}
source "$PARENT"
P_ENV_X+=(VPD_P_MOE_CHUNKS=${MOE_CHUNKS:-3})  # microbench: K=3 hides 22-27% of exposed comm, K=2 7-16%
