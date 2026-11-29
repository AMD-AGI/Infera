# c8 (11-29, AUS) = c6 with the prefill FP4 dispatch quantizing through a runtime-M copy of aiter's MXFP4 quant kernel
# (instr/p_fp4_dispatch2.py + mxfp4_quant_rt.py) instead of aiter's, whose row count is a tl.constexpr: every new prefill
# token count cost a ~110 ms Triton compile (scripts/mxfp4_quant_rt_test.py: 109 ms per new M vs 0.09 ms; bit-exact),
# ~16% of prefill GPU time idle in a04's profile. Numerics identical. Run with EXTRA_INSTR "p_fp4_dispatch2 mxfp4_quant_rt"
# in place of "p_fp4_dispatch".
source /perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w/arms/c6-dcomm8.sh
P_ENV_X=("${P_ENV_X[@]/VPD_P_FP4_DISPATCH=1/VPD_P_FP4_DISPATCH2=1}")
