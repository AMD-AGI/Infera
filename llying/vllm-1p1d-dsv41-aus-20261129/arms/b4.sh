# b4 = new baseline (11-28 05:10): b3 + prefill MoE combine as an FP8 exchange (R27b confirmed: +3.0% e2e same node, P full step -9.4%).
# Needs pipeline16 with EXTRA_INSTR="p_fp4_dispatch mxfp4_dequant p_fp8_combine".
source /perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w/arms/b3-pfp8c.sh
