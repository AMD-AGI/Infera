# fresh_warm.sh (12-16): sourced by a queue entry whose round must not be the first c1152 round of its job (first-round
# rule). A queue submitted on two QOSes, or resumed after a job ended early, can be picked up by a job that has not run
# the queue's own warm-up entry.
#   fw_need DONE   : true when no c1152 entry in DONE (the queue's done/ dir) ran in this job; queue_loop.sh ends every
#                    done entry with "# rc=... node=... job=JOB run=...".
#   fw_run WARMARM : for entry_main, with FW_WARM set from fw_need: if FW_WARM, a shortened warm-up round with WARMARM
#                    (DURATION=1200 WARMUP_PER_LANE=1, RUN=<run>-warm, not scored), the cleanup queue_loop.sh does
#                    between entries, then the entry's own round. Uses queue_loop.sh's $snap (the pipeline snapshot).
fw_need() { ! grep -qs "job=${SLURM_JOB_ID:-none} " "$1"/[0-9]*-c1152*.sh; }
fw_run() {
    if (( ${FW_WARM:-0} )); then
        ( export RUN="$RUN-warm" ARM=$1 DURATION=1200 WARMUP_PER_LANE=1; bash "$snap/pipeline_cr.sh" )
        echo "$(ts) $RUN: first c1152 round of job ${SLURM_JOB_ID:-?}: warm-up $RUN-warm rc=$? (not scored)" | tee -a "$W/logs/summary.log"
        docker ps -a --format '{{.Names}}' | grep -E '^lyl-dsv41' | xargs -r docker rm -f > /dev/null 2>&1
        rm -rf /dev/shm/lyl-dsv41-umbp
        rm_remote
    fi
    bash "$snap/pipeline_cr.sh"
}
