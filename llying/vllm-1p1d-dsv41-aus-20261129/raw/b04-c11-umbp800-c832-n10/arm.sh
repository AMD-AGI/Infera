# arm /perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w/arms/c11-cap.sh
# c11 (11-30, AUS) = c9 + prefill without CUDA graphs (P KV 75.9 -> 88.4 GiB, as c2) — run with UMBP_GB=800.
# (Not on c10: its gemm2 variant made the prefill full step 271 -> 315 ms in b03, rejected.)
# a08 (c8 @ c832) vs a07 (c768): GPU local hits 70.4% -> 61.6%, recompute per request +13.7% (5,320 -> 6,050 tokens),
# which ate the prefill's headroom. At c768 more GPU KV did nothing (a03), at c832 the prefix cache is the constraint:
# this arm adds capacity at both tiers so the peak can move past c768.
source /perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w/arms/c9-pmoechunk2.sh
P_ARGS_X=(--compilation-config '{"cudagraph_mode":"NONE"}')

# pipeline11 diagnostics
P_ENV_X+=(AUX_STREAM_PRIORITY=1)
P_ENV_X+=(VLLM_UVA_VMM=1 VLLM_UVA_VMM_MIN_BYTES=1048576) D_ENV_X+=(VLLM_UVA_VMM=1 VLLM_UVA_VMM_MIN_BYTES=1048576)
P_ENV_X+=(VPD_STEPLOG_DIR=/perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w/logs/b04-c11-umbp800-c832-n10/steplog-p) D_ENV_X+=(VPD_STEPLOG_DIR=/perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w/logs/b04-c11-umbp800-c832-n10/steplog-d VPD_STEPLOG_FLUSH_S=0 VPD_STEPLOG_BEGIN=1)
P_ARGS_X+=(--profiler-config '{"profiler":"torch","torch_profiler_dir":"/perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w/logs/b04-c11-umbp800-c832-n10/trace-p","torch_profiler_with_stack":false}')
D_ARGS_X+=(--profiler-config '{"profiler":"torch","torch_profiler_dir":"/perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w/logs/b04-c11-umbp800-c832-n10/trace-d","torch_profiler_with_stack":false}')
