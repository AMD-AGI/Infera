# arm /perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w/arms/u02-k39-dedup.sh
# u02 (12-05, AUS) = u01 + UMBP store dedup (instr/umbp_store_dedup.py; analysis/umbp-write-policy.zh-CN.md §3.2 ①):
# the prefill worker's store thread asks batch_exists first and puts only objects the pool lacks (f05: 93.6% of the
# 7,743 store objects/s per rank are repeats, each taking the server's exclusive write lock). On batch_exists error /
# wrong length / no answer in VPD_UMBP_STORE_DEDUP_TIMEOUT_S (1 s) the store puts everything, as before.
# Check: "[umbp_store_dedup] .. skipped=..%" (~90%+), store q/svc and load q in "[umbp_xfer_timing]" vs u01,
# local_compute share per minute after the pool starts evicting (must not trend up: recency risk), TTFT, tok/s.
source /perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w/arms/u01-k39-xfertiming.sh
[[ " ${EXTRA_INSTR:-} " == *" umbp_store_dedup "* ]] || EXTRA_INSTR="${EXTRA_INSTR:-} umbp_store_dedup"
P_ENV_X+=(VPD_UMBP_STORE_DEDUP=1 VPD_UMBP_STORE_DEDUP_TIMEOUT_S="${UMBP_DEDUP_TIMEOUT_S:-1.0}")

# pipeline11 diagnostics
P_ENV_X+=(AUX_STREAM_PRIORITY=1)
P_ENV_X+=(VLLM_UVA_VMM=1 VLLM_UVA_VMM_MIN_BYTES=1048576) D_ENV_X+=(VLLM_UVA_VMM=1 VLLM_UVA_VMM_MIN_BYTES=1048576)
P_ENV_X+=(VPD_STEPLOG_DIR=/perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w/logs/g04-u02-dedup-c1152/steplog-p) D_ENV_X+=(VPD_STEPLOG_DIR=/perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w/logs/g04-u02-dedup-c1152/steplog-d VPD_STEPLOG_FLUSH_S=0 VPD_STEPLOG_BEGIN=1)
