# Diagnostic on THIS node (~20 min, no AgentX): why is P's full step 324 ms (AUS 259.8)? Profile P kernels over 8 fresh
# 16k-token prompts and report _engram_lookup_kernel time per call (fragmented host memory suspect).
source /shared_nfs/liyingli/vllm-pd-dpsk/w/queue/_c30.inc
ARM=arms/k92-pprof-diag.sh STOP_AFTER_SMOKE=1 PROFILE_SMOKE=1 PROFILE_AT=1 EST_MIN=30
export ARM STOP_AFTER_SMOKE PROFILE_SMOKE PROFILE_AT
entry_main() {
    bash "$snap/pipeline_cr.sh"; local rc=$?
    local d=$W/logs/$RUN
    for f in $(find "$d/trace-p" -name "*.json*" -type f | sort); do
        timeout 1200 python3 "$W/scripts/trace_cat.py" "$f" --top 40 > "$d/analysis/trace-p-$(basename "$f" | cut -c1-60).txt" 2>&1
    done
    echo "$(ts) $RUN: engram: $(grep -ahE 'engram' "$d"/analysis/trace-p-*.txt | head -4 | tr -s ' ' | tr '\n' ';')" | tee -a "$W/logs/summary.log"
    return $rc
}
# rc=0 node=crsuse2-m2m-v3-059 job=377382 run=cr-A-025-k92-pprof-diag-1202T1333 start=2026-12-02T13:33:27Z min=7
