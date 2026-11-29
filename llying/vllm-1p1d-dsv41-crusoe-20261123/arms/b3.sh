# b3 = new baseline (11-27 20:20): b2 + prefill MXFP4 dispatch (R23 confirmed, +2.0% e2e same node).
# Needs pipeline16 with EXTRA_INSTR="p_fp4_dispatch mxfp4_dequant".
source /home/liyingli/bench_agentx/vllm-dsv41-crusoe-20261123/arms/b2.sh
P_ENV_X+=(VPD_P_FP4_DISPATCH=1)
