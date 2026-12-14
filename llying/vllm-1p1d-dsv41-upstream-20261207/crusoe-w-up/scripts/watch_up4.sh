#!/usr/bin/env bash
# watch_up4.sh (12-14 09:58) = watch_up3.sh + every "psingle-aba" line (scripts/pr_aba.sh). watch_up3.sh (12-14 08:00) = watch_up2.sh + ipc_probe.sh lines and PAUSE files. watch_up2.sh = watch_up.sh + the pr_ab5.sh / pr_unit.sh lines: login-node watcher for the w-up work (one "MON ..." line per event; read-only). Emits
#  - key lines of w-up/logs/summary.log and of w/logs/summary.log for runs of w-up queues (RUN names cr-U*: the k50old
#    entries run w/'s pipeline, which logs to w/),
#  - the result line of image builds (logs/build-up-*.out: BUILD OK / BUILD FAILED),
#  - state changes of our lyl-dsv41-* jobs,
#  - PREEMPTED?: a w-up queue with an entry left in running/ while none of our queue jobs runs (re-queue it by hand),
#  - STALL: a running queue job whose summary logs have had no new line for STALL_MIN (110) minutes,
#  - IDLE: none of our lyl-dsv41 jobs running or pending,
#  - QUEUE-LOW: a running queue with no pending entry left.
U=/shared_nfs/liyingli/vllm-pd-dpsk/w-up; O=/shared_nfs/liyingli/vllm-pd-dpsk/w; STALL_MIN=${STALL_MIN:-110}
touch "$U/logs/summary.log"
PAT="steady window|START|END|FAIL|NOT |INVALID|died|AgentX c[0-9]+ rc|accuracy:|stall watch|gate passed|ending|RPC call to [a-z_]+ timed out|up in|analysis:|loaded |psingle-unit|psingle-aba|ipc-probe|psingle-ab [^:]+: (start|both up|not |image|our other|.* died|[a-z0-9]+ done|docker run failed)|result|prefill |decode |gsm8k |MISMATCH"
# Poll by line count (tail -F on NFS missed appends on 12-02).
su=$(wc -l < "$U/logs/summary.log"); so=$(wc -l < "$O/logs/summary.log")
declare -A built low_said paused
for f in "$U"/logs/build-up-*.out; do [[ -e $f ]] && built[$f]=1; done
prev=""; idle_said=0; pre_said=""
while true; do
    n=$(wc -l < "$U/logs/summary.log")
    if (( n > su )); then sed -n "$((su + 1)),${n}p" "$U/logs/summary.log" | grep -aE "$PAT" | cut -c1-600 | sed 's/^/MON w-up: /'; su=$n; fi
    n=$(wc -l < "$O/logs/summary.log")
    if (( n > so )); then sed -n "$((so + 1)),${n}p" "$O/logs/summary.log" | grep -a ' cr-U' | grep -aE "$PAT" | cut -c1-600 | sed 's/^/MON w: /'; so=$n; fi
    for f in "$U"/logs/build-up-*.out; do
        [[ -e $f && -z "${built[$f]:-}" ]] || continue
        r=$(grep -aE '^BUILD (OK|FAILED)' "$f" | tail -1)
        [[ -n "$r" ]] && { echo "MON build $(basename "$f" .out): $r"; built[$f]=1; }
    done
    cur=$(squeue -u liyingli -h -o "%i %j %T %N %r" 2>/dev/null | grep lyl-dsv41 | sort)
    [[ "$cur" != "$prev" ]] && { echo "MON SQUEUE: $(echo "$cur" | tr '\n' ';')"; prev=$cur; }
    if [[ -z "$cur" ]]; then ((idle_said)) || echo "MON IDLE: no lyl-dsv41 job running or pending"; idle_said=1; else idle_said=0; fi
    runq=$(grep RUNNING <<<"$cur" | awk '{print $2}' | grep -- '-q-' | sed 's/.*-q-//')
    for d in "$U"/queue/*/running; do
        q=$(basename "$(dirname "$d")"); [[ $q == stage ]] && continue
        ls "$d"/[0-9]*.sh > /dev/null 2>&1 || continue
        if ! grep -qx "$q" <<<"$runq"; then
            [[ "$pre_said" == *" $q "* ]] || echo "MON PREEMPTED?: queue $q has $(ls "$d"/[0-9]*.sh | xargs -n1 basename | tr '\n' ' ')in running/ but no running job"
            pre_said+=" $q "
        else pre_said=${pre_said// $q /}; fi
    done
    if [[ -n "$runq" ]]; then
        age=$(( ( $(date +%s) - $(stat -c %Y "$U/logs/summary.log" "$O/logs/summary.log" | sort -n | tail -1) ) / 60 ))
        (( age >= STALL_MIN && age % 30 == 0 )) && echo "MON STALL: summary logs silent for $age min while a queue job runs"
    fi
    for q in $runq; do
        k=$(ls "$U/queue/$q"/[0-9]*.sh 2>/dev/null | wc -l)
        if (( k == 0 )); then [[ -z "${low_said[$q]:-}" ]] && echo "MON QUEUE-LOW: queue $q has no pending entry (running its last one)"; low_said[$q]=1; else unset "low_said[$q]"; fi
    done
    for q in "$U"/queue/*/; do
        q=$(basename "$q")
        if [[ -e $U/queue/$q/PAUSE ]]; then [[ -z "${paused[$q]:-}" ]] && echo "MON PAUSE: queue $q has a PAUSE file"; paused[$q]=1; else unset "paused[$q]"; fi
    done
    sleep 30
done
