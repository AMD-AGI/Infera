# arm /perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w/arms/k24-k23-k2.sh
# k24 (12-03, crusoe) = k23 (k11 + decode max-num-seqs 512 + 6 GiB allocator cushion + decode GMU 0.945) + DSpark draft length
# 3 -> 2 with the golden AL for k=2 (InferenceX golden_al_distribution thinking_on: 2 -> 2.43). Replaces k17 / k21 (built on the
# OOM-prone k18 / k20). k=4 -> 3 cut decode time per output token 2.9% (A/140 vs A/110); k=3 -> 2 estimated ~-1% per token.
# Verify rows at k=2 are reqs x 3 (< k=3's reqs x 4), inside the 6 GiB cushion. Gate: GATE=1 + num_speculative_tokens 2 /
# synthetic_acceptance_length 2.43 in decode.log.
source /perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w/arms/k23-k11-dmns512-cushion.sh
export SPEC_K=2 GOLDEN_AL=2.43

# pipeline11 diagnostics
P_ENV_X+=(AUX_STREAM_PRIORITY=1)
P_ENV_X+=(VLLM_UVA_VMM=1 VLLM_UVA_VMM_MIN_BYTES=1048576) D_ENV_X+=(VLLM_UVA_VMM=1 VLLM_UVA_VMM_MIN_BYTES=1048576)
P_ENV_X+=(VPD_STEPLOG_DIR=/perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w/logs/f03-k24aff-c960/steplog-p) D_ENV_X+=(VPD_STEPLOG_DIR=/perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w/logs/f03-k24aff-c960/steplog-d VPD_STEPLOG_FLUSH_S=0 VPD_STEPLOG_BEGIN=1)
