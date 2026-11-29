# arm /perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w/arms/c2-pnograph.sh
# c2 (11-29, AUS) = c1 + prefill without CUDA graphs (cudagraph_mode NONE). r1-capacity only dropped prefill's FULL
# decode graphs; its PIECEWISE graphs are still captured and take 11.0-12.2 GiB per rank (a01 up log) out of the
# 75.9 GiB KV budget. Prefill steps are ~16k tokens and run eager anyway, so the graphs buy nothing there; the memory
# goes to the prefix cache (+~15% KV per rank). Single variable vs c1 (R22 had changed 32k steps and no-graph together).
source /perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w/arms/c1-dshexp.sh
P_ARGS_X=(--compilation-config '{"cudagraph_mode":"NONE"}')

# pipeline11 diagnostics
P_ENV_X+=(AUX_STREAM_PRIORITY=1)
P_ENV_X+=(VLLM_UVA_VMM=1 VLLM_UVA_VMM_MIN_BYTES=1048576) D_ENV_X+=(VLLM_UVA_VMM=1 VLLM_UVA_VMM_MIN_BYTES=1048576)
P_ENV_X+=(VPD_STEPLOG_DIR=/perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w/logs/a03-c2-c768/steplog-p) D_ENV_X+=(VPD_STEPLOG_DIR=/perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w/logs/a03-c2-c768/steplog-d VPD_STEPLOG_FLUSH_S=0 VPD_STEPLOG_BEGIN=1)
P_ARGS_X+=(--profiler-config '{"profiler":"torch","torch_profiler_dir":"/perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w/logs/a03-c2-c768/trace-p","torch_profiler_with_stack":false}')
D_ARGS_X+=(--profiler-config '{"profiler":"torch","torch_profiler_dir":"/perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w/logs/a03-c2-c768/trace-d","torch_profiler_with_stack":false}')
