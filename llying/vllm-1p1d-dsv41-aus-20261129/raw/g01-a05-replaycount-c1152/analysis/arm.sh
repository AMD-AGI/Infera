# arm /perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w/arms/a05-k39-replaycount.sh
# a05 (12-06, AUS) = k39 + SWA bounded-replay accounting (instr/p_replay_count.py) + UMBP transfer / lookup timing
# (instr/umbp_xfer_timing.py, as u01). Diagnostics only; step 0 of analysis/swa-replay-host-tier.zh-CN.md §5.
# p_replay_count: one "[p_replay_count] pid .." line per P engine-core process every VPD_P_REPLAY_COUNT_S (60) s --
# admissions, hits split local-only / includes external (UMBP), hits <= 128 dropped, replayed requests and tokens by
# source, hits with > 128 new tokens, scheduled tokens, and the shares replay / ext_replay / B_eligible (the replayed
# tokens option B -- UMBP restores the SWA window -- would remove). Scheduler thread only, a few dict ops per admission.
# Decision (§5.3): f_ext = ext hits / hits >= 0.3 and replay ~= 128 x hits -> build option B; else stop.
# Expect throughput within same-node noise of k39 (0.4%). GATE=0 is enough (no numerics change).
# Check prefill.log: "[p_replay_count] patched ... in pid" once per engine core (2), "[umbp_xfer_timing] patched" lines,
# no "patch of ... failed".
source /perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w/arms/k39-k38-k27p.sh
for _m in umbp_xfer_timing p_replay_count; do
    [[ " ${EXTRA_INSTR:-} " == *" $_m "* ]] || EXTRA_INSTR="${EXTRA_INSTR:-} $_m"
done
P_ENV_X+=(VPD_UMBP_XFER_TIMING=1 VPD_UMBP_XFER_TIMING_S="${UMBP_XFER_TIMING_S:-60}")
P_ENV_X+=(VPD_P_REPLAY_COUNT=1 VPD_P_REPLAY_COUNT_S="${P_REPLAY_COUNT_S:-60}")

# pipeline11 diagnostics
P_ENV_X+=(AUX_STREAM_PRIORITY=1)
P_ENV_X+=(VLLM_UVA_VMM=1 VLLM_UVA_VMM_MIN_BYTES=1048576) D_ENV_X+=(VLLM_UVA_VMM=1 VLLM_UVA_VMM_MIN_BYTES=1048576)
P_ENV_X+=(VPD_STEPLOG_DIR=/perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w/logs/g01-a05-replaycount-c1152/steplog-p) D_ENV_X+=(VPD_STEPLOG_DIR=/perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w/logs/g01-a05-replaycount-c1152/steplog-d VPD_STEPLOG_FLUSH_S=0 VPD_STEPLOG_BEGIN=1)
