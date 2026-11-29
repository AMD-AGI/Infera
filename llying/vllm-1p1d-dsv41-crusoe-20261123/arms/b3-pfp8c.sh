# b3 + prefill MoE combine as an FP8 exchange instead of the bf16 reduce-scatter (candidate H, HANDOFF 13;
# instr/p_fp8_combine.py, needs pipeline16 with EXTRA_INSTR="p_fp4_dispatch mxfp4_dequant p_fp8_combine").
# scripts/fp8_combine_test.py: 1.77 vs 3.38 ms per 16k-token combine, relative error of the MoE output 1.7%.
source /home/liyingli/bench_agentx/vllm-dsv41-crusoe-20261123/arms/b3.sh
P_ENV_X+=(VPD_P_FP8_COMBINE=1)
