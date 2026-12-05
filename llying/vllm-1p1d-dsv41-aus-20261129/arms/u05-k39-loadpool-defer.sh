# u05 (12-05, AUS) = u04 + deferred stores (instr/umbp_load_pool.py, VPD_UMBP_STORE_DEFER=1): one dispatcher thread per
# prefill worker waits for each store's GPU-ready events in submission order and only then hands the original
# _store_sync to the store pool, so no pool thread is parked on the GPU (~one P step) any more. Job deadlines, wait(),
# cancel / preemption and close keep their semantics (module docstring).
# Check vs u04: "[umbp_load_pool] .. event_wait_ms" (~remaining P step), "[umbp_xfer_timing]" store q/svc (svc should
# drop to put + flush), store completion latency -> stores_done / pinned blocks, P full-step time unchanged, tok/s, TTFT.
source /perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w/arms/u04-k39-loadpool.sh
P_ENV_X+=(VPD_UMBP_STORE_DEFER=1)
