# c6 (11-29, AUS) = c1 + decode MoE communication in FP8 both ways, inside CUDA graphs too:
#   dispatch: instr/d_fp8_dispatch.py all-gathers MXFP8 (aiter's own per-1x32 e8m0 quant, applied before the gather;
#             the experts take it as is) -> stage-1 inputs byte-identical to the bf16 path, ~6.7 ms per step;
#   combine:  instr/fp8_combine_g.py FP8 send/recv instead of the bf16 reduce-scatter (relative error ~1.7-2%), ~6.5 ms.
# Both tested on graphs (scripts/d_fp8_dispatch_test.py, fp8_combine_g_test.py); together ~13 ms of a ~100 ms decode step.
# c2 (prefill without graphs) is NOT in this chain (a03: -1.5%). Run with GATE=1 and
# EXTRA_INSTR="p_fp4_dispatch mxfp4_dequant p_fp8_combine fp8_combine_g d_fp8_dispatch".
source /perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w/arms/c1-dshexp.sh
D_ENV_X+=(VPD_FP8_COMBINE_G=1 VPD_D_FP8_DISPATCH=1)
