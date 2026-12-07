# K/015 (12-07): fallback bring-up, only if K/010's smoke failed: same k60 with K60_P=min (P without p_fp4_passthrough /
# mxfp4_quant_rt / p_fp8_combine / p_moe_chunk3), to tell a P-instr failure from a D (DEP2) failure. On the burst QOS
# it then PAUSEs queue K (rm queue/K/PAUSE and resubmit on agentx for the formal entries).
source /shared_nfs/liyingli/vllm-pd-dpsk/w/queue/_c30.inc
ARM=arms/k60-dep2-8a13616.sh GATE=1 STOP_AFTER_SMOKE=1 K60_P=min EST_MIN=70; export ARM GATE STOP_AFTER_SMOKE K60_P
entry_main() {
    local W=/shared_nfs/liyingli/vllm-pd-dpsk/w rc=0
    if [[ -e $W/queue/K/.k60-smoke-ok ]]; then
        echo "$(date -u +%FT%TZ) $RUN: K/010 smoke passed: fallback skipped" | tee -a "$W/logs/summary.log"
    else
        bash "$snap/pipeline_cr.sh"; rc=$?
        grep -q "$RUN: smoke rc=0" "$W/logs/summary.log" && touch "$W/queue/K/.k60-smoke-ok-pmin" || rc=1
    fi
    if [[ ${SLURM_JOB_QOS:-} == *burst* ]]; then
        touch "$W/queue/K/PAUSE"; echo "$(date -u +%FT%TZ) $RUN: burst bring-up done: queue K paused" >> "$W/logs/summary.log"
    fi
    return $rc
}
# rc=0 node=crsuse2-m2m-v3-039 job=390261 run=cr-K-015-k60-smoke-pmin-1207T0804 start=2026-12-07T08:04:47Z min=0
