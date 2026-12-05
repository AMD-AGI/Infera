# u04 (12-05, AUS) = u02 (k39 + xfer timing + store dedup) + UMBP loads on their own transfer pool
# (instr/umbp_load_pool.py, VPD_UMBP_LOAD_POOL=1, UMBP_LOAD_WORKERS threads, default 4).
# Why (f08 / f09 @ c1216): loads and stores share one pool of 4 threads per prefill worker (vllm-src-9c1d45c2
# .../umbp/runtime/embedded.py:336, :532, :611) and every store job first blocks its thread on the GPU-ready event of the
# forward that produced its blocks (:628-629; submitted from wait_for_save right after the kernel launch) -> f08 load
# q p50 174 ms vs svc 26 ms; f09 (dedup) store svc p50 still ~210-250 ms.
# Check vs f09: "[umbp_xfer_timing]" load q_ms p50/p90 (expect ~0), kv_fetch in_progress W, TTFT, tok/s; store numbers
# unchanged. Also VPD_UMBP_FLUSH_TIMING=1 (put / flush ms in "[umbp_load_pool]" lines; diagnostics, pass-through).
source /perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w/arms/u02-k39-dedup.sh
[[ " ${EXTRA_INSTR:-} " == *" umbp_load_pool "* ]] || EXTRA_INSTR="${EXTRA_INSTR:-} umbp_load_pool"
P_ENV_X+=(VPD_UMBP_LOAD_POOL=1 VPD_UMBP_LOAD_POOL_WORKERS="${UMBP_LOAD_WORKERS:-4}" VPD_UMBP_FLUSH_TIMING=1)
