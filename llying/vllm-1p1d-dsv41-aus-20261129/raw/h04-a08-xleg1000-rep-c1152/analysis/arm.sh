# arm /perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w/arms/a08-k39-engramxleg.sh
# a08 (12-06, AUS) = a05 (k39 + replay / UMBP timing diagnostics) + ONE Engram host-table copy for both legs
# (instr/engram_xleg.py, analysis/engram-cross-leg-share.zh-CN.md §2.3) + UMBP 1,000 GB.
# Today each leg creates the same 2 x 94.42 GiB in HIP VMM host memory and the driver charges both copies' creation to
# card1 (GPU 0) GTT: card1 = UMBP + 2 x 188.83 + 12 GiB (g03 1,134, g05 1,414 of 1,511 GiB). With one copy, card1 =
# UMBP + 188.83 + 12, so UMBP 1,000 GB (931 GiB) keeps card1 at g03's level (~1,132 GiB) with 25% more pool than g03.
# NUMA: the P leg creates the tables on its GPUs' node (VPD_ENGRAM_XLEG_NUMA=p); decode attaches once prefill has
# loaded them (decode start-up +1-2 min) and reads them from the other socket.
# UMBP_GB is forced here (A08_UMBP_GB, default 1000) and overrides a UMBP_GB given to the pipeline.
# Check: prefill.log "[engram_xleg] ... table 0/1: created 94.42 GiB" + "weights loaded; ready to serve";
# decode.log "table 0/1: attached 94.42 GiB" + "attached copy matches"; no "FALLBACK"; host-telemetry card1 gtt
# ~= UMBP + 201 GiB (~1,132 at 1,000 GB); D cards 190 as before.
source /perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w/arms/a05-k39-replaycount.sh
[[ " ${EXTRA_INSTR:-} " == *" engram_xleg "* ]] || EXTRA_INSTR="${EXTRA_INSTR:-} engram_xleg"
export UMBP_GB=${A08_UMBP_GB:-1000}
_xleg=(VPD_ENGRAM_XLEG=auto VPD_ENGRAM_XLEG_DIR=/dev/shm/vpd_engram_xleg/${LOG_DIR##*/}
       VPD_ENGRAM_XLEG_NUMA="${XLEG_NUMA:-p}" VPD_ENGRAM_XLEG_KEY="${MODEL:-dsv41}" VPD_ENGRAM_XLEG_WAIT_S=1800)
P_ENV_X+=("${_xleg[@]}" VPD_ENGRAM_XLEG_LEG=p)
D_ENV_X+=("${_xleg[@]}" VPD_ENGRAM_XLEG_LEG=d)

# pipeline11 diagnostics
P_ENV_X+=(AUX_STREAM_PRIORITY=1)
P_ENV_X+=(VLLM_UVA_VMM=1 VLLM_UVA_VMM_MIN_BYTES=1048576) D_ENV_X+=(VLLM_UVA_VMM=1 VLLM_UVA_VMM_MIN_BYTES=1048576)
P_ENV_X+=(VPD_STEPLOG_DIR=/perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w/logs/h04-a08-xleg1000-rep-c1152/steplog-p) D_ENV_X+=(VPD_STEPLOG_DIR=/perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w/logs/h04-a08-xleg1000-rep-c1152/steplog-d VPD_STEPLOG_FLUSH_S=0 VPD_STEPLOG_BEGIN=1)
