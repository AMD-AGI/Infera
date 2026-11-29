# c4 (11-29, AUS) = PARENT + decode MoE combine as an FP8 exchange inside CUDA graphs too (instr/fp8_combine_g.py).
# a01 decode profile: RCCL 27-29 ms of a ~106 ms step; scripts/fp8_combine_g_test.py: 346 -> 193 us per layer at
# 1,500 tokens/rank, ~6.5 ms per 43-layer step, bit-exact graph replay on both HIP graph executors. Numerics change
# (relative error of the combine ~1.7-2%, as prefill's b4): run with GATE=1. Needs EXTRA_INSTR += fp8_combine_g.
PARENT=${PARENT:-/perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w/arms/c2-pnograph.sh}
source "$PARENT"
D_ENV_X+=(VPD_FP8_COMBINE_G=1)
