# arm /perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w/arms/b5.sh
# b5 (11-28 21:15) = b4 + router session affinity off (R31: +1.3% same node). SESSION_AFFINITY is a router setting:
# pass SESSION_AFFINITY=off in the run env. Do NOT combine with the per-rank OffloadingConnector tier (R33/R34: collapse).
source /perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w/arms/b4.sh

# pipeline11 diagnostics
P_ENV_X+=(AUX_STREAM_PRIORITY=1)
P_ENV_X+=(VLLM_UVA_VMM=1 VLLM_UVA_VMM_MIN_BYTES=1048576) D_ENV_X+=(VLLM_UVA_VMM=1 VLLM_UVA_VMM_MIN_BYTES=1048576)
P_ENV_X+=(VPD_STEPLOG_DIR=/perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w/logs/a01-b5-c768/steplog-p) D_ENV_X+=(VPD_STEPLOG_DIR=/perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w/logs/a01-b5-c768/steplog-d VPD_STEPLOG_FLUSH_S=0 VPD_STEPLOG_BEGIN=1)
P_ARGS_X+=(--profiler-config '{"profiler":"torch","torch_profiler_dir":"/perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w/logs/a01-b5-c768/trace-p","torch_profiler_with_stack":false}')
D_ARGS_X+=(--profiler-config '{"profiler":"torch","torch_profiler_dir":"/perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w/logs/a01-b5-c768/trace-d","torch_profiler_with_stack":false}')
