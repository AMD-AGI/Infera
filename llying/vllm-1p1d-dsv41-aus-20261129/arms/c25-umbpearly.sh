# c25 (12-01, AUS) = c20 + UMBP loads that start while the prefill batch is full (instr/umbp_early_load.py, the
# portable core of vllm#65597): UMBPStoreConnector.may_load_async + --max-num-inflight-kv-loads on P, so UMBP hits are
# admitted from async_kv_waiting in loads_only steps and their restore overlaps the running batch. Low-priority copy
# mode (MORI#986) and SSD promotion are not ported. UMBP_INFLIGHT = the cap on requests holding GPU blocks for a load
# (in progress or landed, waiting for a slot): larger overlaps more but holds blocks the P prefix cache could keep --
# sweep it, compare P prefix-cache hit, TTFT mean, P queue time, P "KV fetch: .. waiting to start / in progress /
# completed waiting" counts. The prefill log must show "[umbp_early_load] ... consulted (max_num_inflight_kv_loads=N)".
source /perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w/arms/c20-dfix.sh
[[ " ${EXTRA_INSTR:-} " == *" umbp_early_load "* ]] || EXTRA_INSTR="${EXTRA_INSTR:-} umbp_early_load"
P_ENV_X+=(VPD_UMBP_EARLY=1)
P_ARGS_X+=(--max-num-inflight-kv-loads "${UMBP_INFLIGHT:-4}")
