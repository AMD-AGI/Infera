# arm /perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w/arms/u05-k39-loadpool-defer.sh
# u05 (12-05, AUS) = u04 + deferred stores (instr/umbp_load_pool.py, VPD_UMBP_STORE_DEFER=1): one dispatcher thread per
# prefill worker waits for each store's GPU-ready events in submission order and only then hands the original
# _store_sync to the store pool, so no pool thread is parked on the GPU (~one P step) any more. Job deadlines, wait(),
# cancel / preemption and close keep their semantics (module docstring).
# Check vs u04: "[umbp_load_pool] .. event_wait_ms" (~remaining P step), "[umbp_xfer_timing]" store q/svc (svc should
# drop to put + flush), store completion latency -> stores_done / pinned blocks, P full-step time unchanged, tok/s, TTFT.
source /perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w/arms/u04-k39-loadpool.sh
P_ENV_X+=(VPD_UMBP_STORE_DEFER=1)

# pipeline11 diagnostics
P_ENV_X+=(AUX_STREAM_PRIORITY=1)
P_ENV_X+=(VLLM_UVA_VMM=1 VLLM_UVA_VMM_MIN_BYTES=1048576) D_ENV_X+=(VLLM_UVA_VMM=1 VLLM_UVA_VMM_MIN_BYTES=1048576)
P_ENV_X+=(VPD_STEPLOG_DIR=/perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w/logs/f10-u05-c1216/steplog-p) D_ENV_X+=(VPD_STEPLOG_DIR=/perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w/logs/f10-u05-c1216/steplog-d VPD_STEPLOG_FLUSH_S=0 VPD_STEPLOG_BEGIN=1)
