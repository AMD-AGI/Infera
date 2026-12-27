#!/usr/bin/env bash
# queue_loop.sh QUEUE: run the numbered entries of $W/queue/QUEUE/ one after another on THIS node (one job = one node, so
# every entry of a queue is a same-node comparison and the baseline runs once per queue). Started by run_queue.sbatch,
# which copies this file to /tmp first (bash reads a script while running it, so the original can be edited meanwhile).
#
# Entry = $W/queue/QUEUE/NNN-<name>.sh, claimed in name order at the moment the previous entry ends, so later entries can
# be added, edited, reordered or deleted while earlier ones run. An entry is sourced in a subshell; it sets the run's
# variables (ARM, CONC, GATE, UMBP_GB, EXTRA_INSTR, SESSION_AFFINITY, ... plus RUN, and EST_MIN: minutes it needs,
# default 170) and may define entry_main() to run something other than the pipeline (unit tests, microbenchmarks).
#   claimed : queue/QUEUE/running/NNN-<name>.sh   finished: queue/QUEUE/done/NNN-<name>.sh (+ "# rc=... node=... job=...")
#   skipped : an entry whose EST_MIN exceeds the job's remaining time stays pending; the loop ends.
#   pause   : a file queue/QUEUE/PAUSE makes the loop end after the current entry; STOP ends it now (between steps).
# Ends when no entry is pending: no idle node is held (crusoe rule). Every step goes to $W/logs/summary.log and
# $W/logs/queue-QUEUE.log.
set -uo pipefail
QUEUE=${1:?QUEUE}
source /shared_nfs/liyingli/vllm-pd-dpsk/w-up/scripts/env.sh
Q=$W/queue/$QUEUE
mkdir -p "$Q/running" "$Q/done" "$W/logs"
JOB=${SLURM_JOB_ID:-nojob}
H=$(hostname -s)
QLOG=$W/logs/queue-$QUEUE.log
# One consumer per queue (12-03): the same queue may be submitted on two QOSes so it starts wherever a node frees first;
# the first job takes queue/QUEUE/LOCK (mkdir is atomic), a later one exits at once. The lock names the job; it is
# released when the loop ends.
lock_alive() { local j; j=$(cut -d' ' -f1 "$Q/LOCK/job" 2>/dev/null); [[ -n "$j" ]] && squeue -h -j "$j" -o %T 2>/dev/null | grep -q RUNNING; }
if [[ -d $Q/LOCK ]] && ! lock_alive; then rm -rf "$Q/LOCK"; fi   # stale lock of a preempted / killed job
if ! mkdir "$Q/LOCK" 2>/dev/null; then
    echo "$(date -u +%FT%TZ) [queue $QUEUE job ${SLURM_JOB_ID:-nojob}] queue is locked by $(cat "$Q/LOCK/job" 2>/dev/null): ending" | tee -a "$W/logs/queue-$QUEUE.log"
    exit 0
fi
echo "${SLURM_JOB_ID:-nojob} $(hostname -s)" > "$Q/LOCK/job"
trap 'rm -rf "$Q/LOCK"' EXIT
qsay() { echo "$(ts) [queue $QUEUE job $JOB $H] $*" | tee -a "$QLOG" >> "$W/logs/summary.log"; }
# Two-node jobs (run_queue_xn.sbatch, 12-10): QL_PIPELINE names the pipeline (default pipeline_cr.sh) and XN_DECODE_NODE
# the second node, whose containers / UMBP dir / watchers are cleared around every entry like this node's. Both unset in
# single-node jobs: nothing below changes for them.
rm_remote() {
    [[ -n "${XN_DECODE_NODE:-}" ]] || return 0
    if [[ -n "${XN_B_JOBID:-}" ]]; then   # cross-QOS pair (scripts/xn_pair.sh): node B belongs to the holder job
        timeout -k 10 300 env SLURM_JOB_ID="$XN_B_JOBID" SLURM_JOBID="$XN_B_JOBID" srun --jobid "$XN_B_JOBID" -N1 -n1 -w "$XN_DECODE_NODE" --overlap bash /shared_nfs/liyingli/vllm-pd-dpsk/w-up/scripts/xn_node.sh cleanup < /dev/null > /dev/null 2>&1
        return
    fi
    timeout -k 10 300 srun -N1 -n1 -w "$XN_DECODE_NODE" --overlap bash /shared_nfs/liyingli/vllm-pd-dpsk/w-up/scripts/xn_node.sh cleanup < /dev/null > /dev/null 2>&1
}
time_left_min() {
    # cross-QOS pair (scripts/xn_pair.sh): the smaller of this job's and node B's holder job's time left
    if [[ -n "${XN_B_JOBID:-}" ]]; then
        local ta tb
        ta=$(time_left_min1 "$JOB"); tb=$(time_left_min1 "$XN_B_JOBID")
        echo $(( tb < ta ? tb : ta )); return
    fi
    time_left_min1 "$JOB"
}
time_left_min1() {
    # squeue %L: [days-]hours:minutes:seconds or minutes:seconds
    local l d=0 h=0 m=0
    l=$(squeue -h -j "$1" -o %L 2>/dev/null | tr -d ' ')
    [[ -z "$l" || "$l" == INVALID || "$l" == UNLIMITED ]] && { echo 99999; return; }
    [[ "$l" == *-* ]] && { d=${l%%-*}; l=${l#*-}; }
    IFS=: read -r a b c <<<"$l"
    if [[ -n "${c:-}" ]]; then h=$a; m=$b; else m=$a; fi
    echo $(( 10#$d * 1440 + 10#$h * 60 + 10#$m ))
}
n=0
while :; do
    [[ -e $Q/STOP || -e $Q/PAUSE ]] && { qsay "PAUSE/STOP file present: ending"; break; }
    next=$(ls "$Q"/[0-9]*.sh 2>/dev/null | sort | head -1)
    [[ -z "$next" ]] && { qsay "queue empty after $n entries: ending the job"; break; }
    base=$(basename "$next")
    est=$(bash -c "source '$next' >/dev/null 2>&1; echo \${EST_MIN:-170}")
    left=$(time_left_min)
    if (( left < est + 10 )); then qsay "next entry $base needs ${est} min, job has ${left} min left: ending"; break; fi
    mv "$next" "$Q/running/$base" || { qsay "could not claim $base"; sleep 5; continue; }
    n=$((n + 1))
    qsay "START $base (est ${est} min, ${left} min left)"
    t0=$SECONDS
    (
        set +u
        cd "$W"
        name=${base%.sh}
        export RUN="cr-${QUEUE}-${name}-$(date -u +%m%dT%H%M)"
        source "$Q/running/$base"
        export RUN
        # Snapshot the pipeline and env.sh, so editing them during the run cannot change this run.
        snap=$W/logs/snap/$RUN; mkdir -p "$snap"
        cp "$W/scripts/${QL_PIPELINE:-pipeline_cr.sh}" "$W/scripts/env.sh" "$snap/"
        cp "$Q/running/$base" "$snap/entry.sh"
        docker ps -a --format '{{.Names}}' | grep -E '^lyl-dsv41' | xargs -r docker rm -f > /dev/null 2>&1
        rm -rf /dev/shm/lyl-dsv41-umbp
        rm_remote
        export AX_RETRY_S=${AX_RETRY_S:-0}
        if declare -F entry_main > /dev/null; then
            entry_main
        else
            bash "$snap/${QL_PIPELINE:-pipeline_cr.sh}"
        fi
        rc=$?
        docker ps -a --format '{{.Names}}' | grep -E '^lyl-dsv41' | xargs -r docker rm -f > /dev/null 2>&1
        rm -rf /dev/shm/lyl-dsv41-umbp
        rm_remote
        echo "$RUN" > "$Q/running/$base.run"
        exit $rc
    ) > "$W/logs/queue-$QUEUE-${base%.sh}.out" 2>&1
    rc=$?
    run=$(cat "$Q/running/$base.run" 2>/dev/null); rm -f "$Q/running/$base.run"
    # 12-09: O/010..040 were all burned in 4 min on v3-224 because the GPUs still held 85% VRAM from the previous job
    # ("NOT STARTED: a GPU has only 40 GiB free"). Such an entry never ran: put it back, wait 10 min, retry (max 3).
    if (( rc != 0 )) && [[ -n "$run" ]] && grep -q "$run: NOT STARTED" "$W/logs/summary.log" 2>/dev/null; then
        mv "$Q/running/$base" "$Q/$base"
        ns_n=$(( ${ns_n:-0} + 1 ))
        qsay "NOT STARTED $base (run $run): returned to the queue (attempt $ns_n of 3)"
        (( ns_n >= 3 )) && { qsay "node not usable after 3 attempts: ending the job"; break; }
        sleep 600; continue
    fi
    { cat "$Q/running/$base"; echo "# rc=$rc node=$H job=$JOB run=$run start=$(date -u -d "-$((SECONDS - t0)) sec" +%FT%TZ) min=$(( (SECONDS - t0) / 60 ))"; } > "$Q/done/$base"
    rm -f "$Q/running/$base"
    qsay "END $base rc=$rc run=$run in $(( (SECONDS - t0) / 60 )) min"
    [[ -e $Q/STOP ]] && { qsay "STOP file present: ending"; break; }
done
