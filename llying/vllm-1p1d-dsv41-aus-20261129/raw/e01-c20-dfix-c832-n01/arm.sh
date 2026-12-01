# arm /perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w/arms/c20-dfix.sh
# c20 (12-01, AUS) = c17 (k=4, HIP's default segmented graph executor) with rocprofiler-sdk kept out of the decode
# workers (ROCPROFILER_REGISTER_ENABLED=0). Candidate fix for the decode DP2 deadlock, analysis/decode-deadlock.zh-CN.md.
# Why: torch 2.13+rocm10 exports rocprofiler_configure from libtorch_cpu.so, so rocprofiler-sdk configures Kineto's
# tracing at HSA init in every vLLM process, and with the image's ROCPROFILER_QUEUE_INTERPOSITION=0 every HW queue is a
# ROCr InterceptQueue ("[queue-intercept] ... falling back to system-memory ring" in decode.log, even with no profile
# running). Its completion-signal handling (late host-side decrement of the original signal) is the known way
# segmented-graph launches hang on reused pooled signals (rocm-systems PR #15544, issue #16486, same runtime commit
# 25e14349). All three AUS deadlocks (d02, d05, d06) had a decode worker stuck in rocprofiler's hipGraphLaunch wrapper ->
# GraphExecSegmented, or a launched graph that never completed. ROCPROFILER_REGISTER_ENABLED=0 removes the tool and the
# intercept queues (checked on n04-29: no queue-intercept lines); the classic executor's ~4.3 ms/step is not paid.
# Cost: the decode leg's torch profiler (PROFILE_AT) has no GPU kernel trace; use c18 for decode kernel profiles.
# Side effect to expect: stream priority is now honoured (the intercept ring dropped it), i.e. AUX_PRIO really applies.
# Validate: run with PROFILE_AT=0 over several AgentX rounds; count deadlocks (c14/c17: 3 of 7) and compare the decode
# step fit (steplog-d) with d04 (19.6 + 0.258 ms x requests).
source /perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w/arms/c17-k4.sh
D_ENV_X+=(ROCPROFILER_REGISTER_ENABLED=0)

# pipeline11 diagnostics
P_ENV_X+=(AUX_STREAM_PRIORITY=1)
P_ENV_X+=(VLLM_UVA_VMM=1 VLLM_UVA_VMM_MIN_BYTES=1048576) D_ENV_X+=(VLLM_UVA_VMM=1 VLLM_UVA_VMM_MIN_BYTES=1048576)
P_ENV_X+=(VPD_STEPLOG_DIR=/perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w/logs/e01-c20-dfix-c832-n01/steplog-p) D_ENV_X+=(VPD_STEPLOG_DIR=/perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w/logs/e01-c20-dfix-c832-n01/steplog-d VPD_STEPLOG_FLUSH_S=0 VPD_STEPLOG_BEGIN=1)
