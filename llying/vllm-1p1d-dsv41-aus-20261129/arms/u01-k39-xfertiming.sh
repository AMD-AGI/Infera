# u01 (12-05, AUS) = k39 + UMBP transfer / lookup timing (instr/umbp_xfer_timing.py; analysis/umbp-write-policy.zh-CN.md
# §6-7). Diagnostics only: one "[umbp_xfer_timing] pid .. worker|sched" line per P process every
# VPD_UMBP_XFER_TIMING_S (60) s -- store / load jobs, objects, GB, transfer-pool queue wait and service time, loads in
# flight per step (worker processes); batch_exists lookups (calls, keys, latency, unavailable), per-step scheduler time
# in UMBP lookups and build_connector_meta, sampled pool evictions (engine core processes). Expect throughput within
# same-node noise of k39 (f05 / f06: 0.4%). The UMBP client runs in the prefill engine core (scheduler handle) and the
# prefill workers (worker handle): P leg only.
source /perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w/arms/k39-k38-k27p.sh
[[ " ${EXTRA_INSTR:-} " == *" umbp_xfer_timing "* ]] || EXTRA_INSTR="${EXTRA_INSTR:-} umbp_xfer_timing"
P_ENV_X+=(VPD_UMBP_XFER_TIMING=1 VPD_UMBP_XFER_TIMING_S="${UMBP_XFER_TIMING_S:-60}")
