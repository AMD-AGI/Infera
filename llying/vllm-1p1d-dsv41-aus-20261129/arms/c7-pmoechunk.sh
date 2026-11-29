# c7 (11-29, AUS) = c6 + prefill MoE chunk pipeline (instr/p_moe_chunk.py, K=MOE_CHUNKS, default 3): each eager MoE layer
# with >= 4096 tokens over both DP ranks runs in K token chunks so one chunk's experts overlap the next chunk's FP4
# all-gather / previous chunk's FP8 combine on a high-priority comm stream. Bit-exact vs unchunked (scripts/moe_chunk_test.py);
# microbench with the shared expert on the aux stream: K=3 hides 22-27% of the exposed comm. After c6 the prefill is the
# more loaded leg (a04: TTFT p50 3.14 -> 3.92 s). Needs EXTRA_INSTR += p_moe_chunk.
source /perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w/arms/c6-dcomm8.sh
P_ENV_X+=(VPD_P_MOE_CHUNKS=${MOE_CHUNKS:-3})
