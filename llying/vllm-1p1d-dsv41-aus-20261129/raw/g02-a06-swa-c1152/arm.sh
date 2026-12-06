# arm /perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w/arms/a06-k39-umbpswa.sh
# a06 (12-06, AUS) = a05 (k39 + p_replay_count + umbp_xfer_timing) + option B of analysis/swa-replay-host-tier.zh-CN.md:
# UMBP stores each prefill's SWA window (4 SWA blocks x 4 bounded-replay groups at each 128-aligned boundary a later
# hit can end at, block_hash None -> no KV events) and restores it with an external hit, so core skips the 128-token
# SWA bounded replay (instr/umbp_swa_window.py). g01 (a05 @ c1152): ~97% of hits include UMBP tokens; B_eligible =
# 2.0-2.6% of P scheduled tokens -> expect P scheduled tokens -2.0..-2.6% at equal load, throughput +1..+2.5% where
# P binds. T3-real passed in the image (logs/swa-window/t3real-6/7.log); T6 (model numerics) not run yet -> GATE=1.
# Check prefill.log: "[umbp_swa_window] patched ... (wait 5 ms, p_spf peek prefetch True)" + "window groups [0, 1, 2, 3]
# window 128 swa block {32}" per engine core; "[umbp_swa_window] pid .." lines (windows_planned, prefetch_submit,
# prefetched, found, late, loads_added; unmarked_null / *_err should stay ~0); "[p_replay_count]" window_loaded ~= ext
# hits and replay tok mostly gone; umbp_xfer_timing store objs +~16/request, lookup calls +1/external hit.
# Fail signals: gsm8k < 0.95 or needle fail; UMBP load failures (transfer_failed) > 0; "late" > 20% of lookups (raise
# VPD_UMBP_SWA_WINDOW_WAIT_MS via UMBP_SWA_WAIT_MS, or check p_spf lookahead); TTFT p90 worse than a05 by > 2%.
source /perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w/arms/a05-k39-replaycount.sh
[[ " ${EXTRA_INSTR:-} " == *" umbp_swa_window "* ]] || EXTRA_INSTR="${EXTRA_INSTR:-} umbp_swa_window"
P_ENV_X+=(VPD_UMBP_SWA_WINDOW=1 VPD_UMBP_SWA_WINDOW_S="${UMBP_SWA_WINDOW_S:-60}"
          VPD_UMBP_SWA_WINDOW_WAIT_MS="${UMBP_SWA_WAIT_MS:-5}")
if [[ ${GATE:-1} != 1 ]]; then
    echo "a06: numerics change (restored SWA window instead of replay) -> forcing GATE=1 (was GATE=$GATE)" >&2
    GATE=1
fi

# pipeline11 diagnostics
P_ENV_X+=(AUX_STREAM_PRIORITY=1)
P_ENV_X+=(VLLM_UVA_VMM=1 VLLM_UVA_VMM_MIN_BYTES=1048576) D_ENV_X+=(VLLM_UVA_VMM=1 VLLM_UVA_VMM_MIN_BYTES=1048576)
P_ENV_X+=(VPD_STEPLOG_DIR=/perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w/logs/g02-a06-swa-c1152/steplog-p) D_ENV_X+=(VPD_STEPLOG_DIR=/perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w/logs/g02-a06-swa-c1152/steplog-d VPD_STEPLOG_FLUSH_S=0 VPD_STEPLOG_BEGIN=1)
