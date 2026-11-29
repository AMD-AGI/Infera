# c5 (11-29, AUS) = PARENT + decode MoE dispatch as an MXFP8 all-gather, inside CUDA graphs too (instr/d_fp8_dispatch.py).
# The a8w4 experts quantize their input to MXFP8 themselves (fp8 e4m3fn + E8M0 per 1x32, row-local); here each rank
# quantizes its own rows with the same aiter routine before the all-gather (5,280 vs 10,240 B/token) and the experts take
# the fp8 + scales through aiter's MXFP8 passthrough: expert inputs bit-identical, their own quant skipped.
# scripts/d_fp8_dispatch_test.py (logs/d8d): dispatch 314 -> 174 us per layer at 1,500 tokens/rank (348 -> 199 at 1,734);
# 43-layer graph step with real a8w4 experts -6.7/-6.9 ms on top of c4's fp8 combine (-12.5/-13.4 ms both); stage-1
# expert inputs bit-exact, graph replay stable on both HIP graph executors. No numerics change vs c4.
# Needs EXTRA_INSTR += d_fp8_dispatch (with fp8_combine_g).
PARENT=${PARENT:-/perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w/arms/c4-dfp8c.sh}
source "$PARENT"
D_ENV_X+=(VPD_D_FP8_DISPATCH=1)
