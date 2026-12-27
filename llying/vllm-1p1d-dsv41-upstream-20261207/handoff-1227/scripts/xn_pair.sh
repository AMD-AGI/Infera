#!/usr/bin/env bash
# xn_pair.sh (12-11, opt-in; the user must approve mixing QOSes before it is used): run the two-node P8D8 queue runner on TWO
# separate 1-node jobs, typically on different QOSes (QOS limits make a 2-node job wait for hours):
#   job a (node A, prefill side) = run_queue_xnp.sbatch with XN_PAIR_ROLE=a; once paired it runs run_queue_xn.sbatch (fresh
#         from disk) with XN_PAIR_B=<node B> XN_B_JOBID=<job b>, so every command for node B goes through
#         `srun --jobid <job b> -w <node B> --overlap` (scripts/xn_on.sh, queue_loop.sh rm_remote);
#   job b (node B, decode side) = run_queue_xnp.sbatch with XN_PAIR_ROLE=b: a light holder that keeps its allocation, lets
#         job a run steps on it, and ends when job a ends (or XN_PAIR_GONE_S = 300 s after job a vanished).
# Rendezvous through files in queue/<QUEUE>/PAIR/ (shared FS):
#   a, b            "JOB NODE ACCOUNT QOS TIMELIMIT EPOCH" of a job of that role that is waiting for its partner
#   paired          "JOBA NODEA JOBB NODEB", written by a when a valid b is waiting;  ack  "JOBA JOBB", written by b
#   prep-<JOB>      "ok" | "fail <stage> <node>:<busy-ours|fail> <detail>" -- node_ok + node_prep + memprep, which each side
#                   runs on its own node WHILE it waits (so the paired run does not start with ~20 min of idle prep)
#   done            "JOBA <reason>", written by a when the pair is over (finished | resubmitted | ended ...); b then ends
# Whichever job starts first waits up to XN_PAIR_WAIT_MIN (35) minutes from its start for the partner, then gives its node
# back and resubmits itself (same account / QOS / time limit), at most XN_PAIR_MAX_RESUB (3) times in a row. A GPU-idle
# watchdog cancels a job whose GPUs stay below 25% for 50 min: the early job's idle time is its wait + the late job's prep
# + the paired run's start (image check, S49 probe, preflight, engine load: ~15-20 min) -- lower XN_PAIR_WAIT_MIN if the
# late node's prep is slow (weights not yet on its NVMe).
# Before pairing each side resubmits itself (timeout, node_ok / prep failure: the node goes to exclude_nodes.txt unless only
# busy with our own job). After pairing only job a resubmits, and then always BOTH halves (b with b's own account / QOS):
# prep failure on either node, node B's job vanishing mid-queue (job a then also cancels itself; the interrupted entry stays
# in queue/<Q>/running/), or a node_ok refusal inside run_queue_xn.sbatch (`xn_pair.sh resubmit BAD...`).
#
# Submit (login node; run once per pair, the two jobs can be on any two of the QOSes; XN_PAIR_* knobs via --export):
#   cd /shared_nfs/liyingli/vllm-pd-dpsk/w-up && bash scripts/xn_pair.sh submit <QUEUE> <a-account>:<a-qos> <b-account>:<b-qos> [TIME]
# which runs exactly (TIME default 12:00:00, the hyperloom maximum):
#   sbatch -A <a-account> -q <a-qos> -t TIME -J lyl-dsv41-xp-a-<QUEUE> -x "$(paste -sd, exclude_nodes.txt)" \
#       --export=ALL,QUEUE=<QUEUE>,XN_PAIR_ROLE=a run_queue_xnp.sbatch
#   sbatch -A <b-account> -q <b-qos> -t TIME -J lyl-dsv41-xp-b-<QUEUE> -x "$(paste -sd, exclude_nodes.txt)" \
#       --export=ALL,QUEUE=<QUEUE>,XN_PAIR_ROLE=b run_queue_xnp.sbatch
# Limitations (read before use; the user must approve mixing QOSes -- it may break the accounts' group policies, since one
# logical 2-node run then consumes one node from each account's allowance):
#   * burst (amd-burst-qos) is preemptible and allows only 1 node per job: a burst half can be preempted at any time; job a
#     then cancels itself and resubmits the pair (the interrupted queue entry stays in queue/<Q>/running/). Prefer
#     agentx + hyperloom (hyperloom: 1 job per user, <= 12 h; agentx: 2 jobs per user).
#   * the pair lives only as long as the SHORTER job: queue_loop.sh / the pipelines use min(time left of a, of b).
#   * `srun --jobid <job b> --overlap` from inside job a is spur's "exec into a running job"; it is not tested on hardware yet.
#   * both jobs are whole nodes (--exclusive --gres gpu:8) idle while waiting: the GPU-idle watchdog bounds XN_PAIR_WAIT_MIN.
#   * file rendezvous on NFS (atomic mv, polled every XN_PAIR_POLL_S); a partner is valid only while squeue says RUNNING.
# Subcommands: a | b (inside run_queue_xnp.sbatch), resubmit BAD... (inside job a, from run_queue_xn.sbatch), submit (login node).
# Knobs: XN_PAIR_WAIT_MIN (35), XN_PAIR_MAX_RESUB (3), XN_PAIR_RESUB (count, set by the resubmissions), XN_PAIR_GONE_S (300: a partner
#   job missing from squeue this long counts as gone, both ways),
#   XN_PAIR_PREP (1; 0 = no prep while waiting: run_queue_xn.sbatch preps both nodes after pairing as in a 2-node job),
#   XN_PAIR_ACK_S (120), XN_PAIR_POLL_S (15). Test hooks: XN_PAIR_DIR, XN_PAIR_NODE, XN_PAIR_RUNNER, XN_PAIR_NODE_SH,
#   XN_PAIR_SUMMARY, XN_PAIR_EXCLUDE, XN_PAIR_SBATCH_SCRIPT, XN_PAIR_LOGDIR, XN_PAIR_WAIT_S, XN_PAIR_HOLD_POLL_S, XN_PAIR_WATCH_S.
set -uo pipefail
W=/shared_nfs/liyingli/vllm-pd-dpsk/w-up
source "$W/scripts/env.sh"
cmd=${1:-}; shift || true
QUEUE=${QUEUE:-}
WAIT_MIN=${XN_PAIR_WAIT_MIN:-35} MAX_RESUB=${XN_PAIR_MAX_RESUB:-3} NRESUB=${XN_PAIR_RESUB:-0}
GONE_S=${XN_PAIR_GONE_S:-300} ACK_S=${XN_PAIR_ACK_S:-120} POLL_S=${XN_PAIR_POLL_S:-15}
WAIT_S=${XN_PAIR_WAIT_S:-$((WAIT_MIN * 60))} HOLD_POLL_S=${XN_PAIR_HOLD_POLL_S:-30} WATCH_S=${XN_PAIR_WATCH_S:-60}
P=${XN_PAIR_DIR:-$W/queue/$QUEUE/PAIR}
H=${XN_PAIR_NODE:-$(hostname -s)}
JOB=${SLURM_JOB_ID:-}
RUNNER=${XN_PAIR_RUNNER:-$W/run_queue_xn.sbatch}
NODE_SH=${XN_PAIR_NODE_SH:-$W/scripts/xn_node.sh}
SUMMARY=${XN_PAIR_SUMMARY:-$W/logs/summary.log}
EXCL=${XN_PAIR_EXCLUDE:-$W/exclude_nodes.txt}
SBATCH_SCRIPT=${XN_PAIR_SBATCH_SCRIPT:-$W/run_queue_xnp.sbatch}
LOGS=${XN_PAIR_LOGDIR:-$W/logs}
role=$cmd
say() { echo "$(ts) [pair $QUEUE ${role:-?} job ${JOB:-?} $H] $*" | tee -a "$SUMMARY"; }
put() { local f=$1; shift; echo "$*" > "$f.tmp.$$" && mv -f "$f.tmp.$$" "$f"; }   # atomic write
field() { [[ -s $1 ]] && cut -d' ' -f"$2" "$1" 2>/dev/null; }
rm_own() { [[ $(field "$P/$1" 1) == "$JOB" ]] && rm -f "$P/$1"; return 0; }
running() { [[ -n "${1:-}" ]] && [[ $(squeue -h -j "$1" -o %T 2>/dev/null | head -1 | tr -d ' ') == RUNNING ]]; }
my_record() { echo "$JOB $H ${SLURM_JOB_ACCOUNT:--} ${SLURM_JOB_QOS:--} $(squeue -h -j "$JOB" -o %l 2>/dev/null | tr -d ' ' | grep . || echo 12:00:00) $(date +%s)"; }

# sbatch one half: ROLE ACCOUNT QOS TIMELIMIT AVOID COUNT. Drops this job's scheduler / node / GPU variables (as
# run_queue_xn.sbatch's xn_resubmit) but keeps the user's XN_PAIR_* and other knobs.
submit_role() {
    local r=$1 acct=${2:--} qos=${3:--} tl=${4:-} avoid=${5:-} n=$6 drop=() v
    for v in $(env | grep -oE '^(SLURM_[A-Z0-9_]+|ROCR_VISIBLE_DEVICES|CUDA_VISIBLE_DEVICES|GPU_DEVICE_ORDINAL|HIP_VISIBLE_DEVICES|PREFILL_GPUS|DECODE_GPUS|XN_NODE_[AB]|XN_IP_[AB]|XN_DECODE_NODE|XN_B_JOBID|XN_PAIR_B|XN_PAIR_PREPPED|XN_PAIR_ROLE|XN_PAIR_RESUB|XN_RESUMED|QL_PIPELINE)='); do
        drop+=(-u "${v%=}")
    done
    [[ -z "$tl" || "$tl" == UNLIMITED || "$tl" == - ]] && tl=12:00:00
    ( cd "$W" && env "${drop[@]}" sbatch -J "lyl-dsv41-xp-$r-$QUEUE" ${avoid:+-x "$avoid"} -t "$tl" \
        $([[ $acct != - ]] && echo "-A $acct") $([[ $qos != - ]] && echo "-q $qos") \
        --export=ALL,QUEUE=$QUEUE,XN_PAIR_ROLE=$r,XN_PAIR_RESUB=$n "$SBATCH_SCRIPT" ) 2>&1 | sed "s/^/== resubmit $r: /"
}
avoid_list() { # [EXTRA_NODES...]: exclude_nodes.txt + the given nodes (+ nodes of our running jobs when XN_AVOID_OURS=1)
    ( cat "$EXCL" 2>/dev/null; for v in "$@"; do echo "$v"; done
      ((${XN_AVOID_OURS:-0})) && squeue -u "$(id -un)" -h -t R,CG -o %N 2>/dev/null | xargs -r -n1 scontrol show hostnames 2>/dev/null
    ) | grep -v '^$' | sort -u | paste -sd, -
}
exclude_bad() { # node:verdict...: append real failures to exclude_nodes.txt (busy-ours is transient, as run_queue_xn.sbatch)
    local v
    for v in "$@"; do
        [[ $v == *:busy-ours || -z "${v%%:*}" ]] && continue
        grep -qx "${v%%:*}" "$EXCL" 2>/dev/null || echo "${v%%:*}" >> "$EXCL"
    done
}
resubmit_self() { # why [bad node:verdict]
    local why=$1; shift
    exclude_bad "$@"
    if (( NRESUB >= MAX_RESUB )); then say "$why; NOT resubmitting (resubmitted $NRESUB times, XN_PAIR_MAX_RESUB=$MAX_RESUB)"; return 0; fi
    say "$why; resubmitting role $role (attempt $((NRESUB + 1)) of $MAX_RESUB)"
    submit_role "$role" "${SLURM_JOB_ACCOUNT:--}" "${SLURM_JOB_QOS:--}" "$(squeue -h -j "$JOB" -o %l 2>/dev/null | tr -d ' ')" \
        "$(avoid_list "${@%%:*}")" $((NRESUB + 1)) | tee -a "$SUMMARY"
}
resubmit_both() { # why [bad node:verdict]...: job a after pairing; b's account / QOS / time from PAIR/b-rec
    local why=$1; shift
    exclude_bad "$@"
    put "$P/done" "$JOB resubmitted"
    if (( NRESUB >= MAX_RESUB )); then say "$why; NOT resubmitting the pair (resubmitted $NRESUB times, XN_PAIR_MAX_RESUB=$MAX_RESUB)"; return 0; fi
    say "$why; resubmitting both halves (attempt $((NRESUB + 1)) of $MAX_RESUB)"
    local av; av=$(XN_AVOID_OURS=1 avoid_list "${@%%:*}")
    submit_role a "$(field "$P/a-rec" 3)" "$(field "$P/a-rec" 4)" "$(field "$P/a-rec" 5)" "$av" $((NRESUB + 1)) | tee -a "$SUMMARY"
    submit_role b "$(field "$P/b-rec" 3)" "$(field "$P/b-rec" 4)" "$(field "$P/b-rec" 5)" "$av" $((NRESUB + 1)) | tee -a "$SUMMARY"
}

# Each side prepares its own node while it waits (run_queue_xn.sbatch's node_ok / node_prep / memprep, same xn_node.sh steps).
prep_bg() {
    local f=$P/prep-$JOB out=$LOGS/job-$JOB-pair-prep.txt ok pr o10
    rm -f "$f"
    if ! ((${XN_PAIR_PREP:-1})); then put "$f" "ok (skipped: XN_PAIR_PREP=0)"; return; fi
    (
        ok=$(bash "$NODE_SH" nodeok 2>&1 | tee "$LOGS/job-$JOB-nodeok-$H.log" | tail -1)
        case $ok in
            "XN_NODEOK ok") ;;
            "XN_NODEOK busy-ours") put "$f" "fail nodeok $H:busy-ours"; exit ;;
            *) put "$f" "fail nodeok $H:fail ${ok#XN_NODEOK }"; exit ;;
        esac
        pr=$(timeout 7200 bash "$NODE_SH" prep "$JOB" 2>&1 | tail -1)
        [[ $pr == "prep ok"* ]] || { put "$f" "fail prep $H:fail $pr"; exit; }
        o10=$(timeout 3600 bash "$NODE_SH" memprep "$JOB" 2>&1 | tee "$LOGS/job-$JOB-mem-$H.txt" | grep -E '^XN_O10 ' | tail -1 | cut -d' ' -f2)
        (( ${o10:-0} >= ${MIN_O10_GB:-0} )) || { put "$f" "fail memprep $H:busy-ours o10=${o10:-?}"; exit; }
        put "$f" "ok $pr; o10 ${o10:-?} GB"
    ) > "$out" 2>&1 &
    PREP_PID=$!
}
prep_state() { local s; s=$(cat "$P/prep-$1" 2>/dev/null); echo "${s:-pending}"; }

wait_partner_common() { # sanity checks shared by both roles
    [[ -n "$QUEUE" && -d $W/queue/$QUEUE || -n "${XN_PAIR_DIR:-}" ]] || { echo "== no queue dir queue/$QUEUE; ending"; exit 0; }
    [[ -n "$JOB" ]] || { echo "xn_pair.sh $role runs inside run_queue_xnp.sbatch (SLURM_JOB_ID unset)" >&2; exit 2; }
    mkdir -p "$P"
    local other; other=$(field "$P/$role" 1)
    if [[ -n "$other" && "$other" != "$JOB" ]] && running "$other"; then
        say "job $other already waits as role $role for queue $QUEUE: this job is a duplicate, ending (no resubmission)"; exit 0
    fi
}

case $cmd in
a)
    wait_partner_common
    lj=$(cut -d' ' -f1 "$W/queue/$QUEUE/LOCK/job" 2>/dev/null)
    if [[ -z "${XN_PAIR_DIR:-}" ]]; then
        if [[ -n "$lj" ]] && running "$lj"; then say "queue $QUEUE is held by running job $lj: ending (no resubmission)"; exit 0; fi
        ls "$W/queue/$QUEUE"/[0-9]*.sh > /dev/null 2>&1 || { say "queue $QUEUE has no pending entry: ending (no resubmission)"; exit 0; }
    fi
    # a stale pairing of an earlier job a (not running any more) must not be read by a new holder
    sj=$(field "$P/paired" 1); [[ -n "$sj" ]] && ! running "$sj" && rm -f "$P/paired" "$P/ack"
    rec=$(my_record); put "$P/a" "$rec"; put "$P/a-rec" "$rec"
    trap 'kill ${PREP_PID:-} ${WATCH_PID:-} 2>/dev/null; rm_own a; [[ ${PAIRED:-0} == 1 && $(field "$P/done" 1) != "$JOB" ]] && put "$P/done" "$JOB ended"' EXIT
    say "waiting up to $((WAIT_S / 60)) min for a role-b job (node B); prep of $H runs meanwhile (resubmission $NRESUB)"
    prep_bg
    t_end=$((SECONDS + WAIT_S)); PAIRED=0
    while :; do
        s=$(prep_state "$JOB")
        [[ $s == fail* ]] && { rm_own a; resubmit_self "own node refused ($s)" "$(cut -d' ' -f3 <<<"$s")"; exit 0; }
        bj=$(field "$P/b" 1) bn=$(field "$P/b" 2)
        if [[ -n "$bj" && "$bj" != "$JOB" ]] && running "$bj"; then
            put "$P/b-rec" "$(cat "$P/b")"
            rm -f "$P/ack"; put "$P/paired" "$JOB $H $bj $bn"
            for ((i = 0; i < ACK_S; i += 5)); do [[ $(cat "$P/ack" 2>/dev/null) == "$JOB $bj" ]] && { PAIRED=1; break; }; sleep 5; done
            if ((PAIRED == 0)); then
                rm -f "$P/paired"; sleep 1
                [[ $(cat "$P/ack" 2>/dev/null) == "$JOB $bj" ]] && { put "$P/paired" "$JOB $H $bj $bn"; PAIRED=1; }
            fi
            ((PAIRED)) && break
            say "job $bj (node $bn) did not acknowledge within $ACK_S s: still waiting"
        fi
        (( SECONDS >= t_end )) && { rm_own a; resubmit_self "no role-b partner within $((WAIT_S / 60)) min: giving node $H back"; exit 0; }
        sleep "$POLL_S"
    done
    rm_own a
    say "PAIRED with job $bj on node $bn after $(( (SECONDS + WAIT_S - t_end) / 60 )) min; waiting for both nodes' prep"
    while :; do
        sa=$(prep_state "$JOB") sb=$(prep_state "$bj")
        [[ $sa == fail* ]] && { resubmit_both "pair dissolved: node $H prep failed ($sa)" "$(cut -d' ' -f3 <<<"$sa")"; exit 0; }
        [[ $sb == fail* ]] && { resubmit_both "pair dissolved: node $bn prep failed ($sb)" "$(cut -d' ' -f3 <<<"$sb")"; exit 0; }
        running "$bj" || { resubmit_both "pair dissolved: job $bj (node $bn) is gone before the run"; exit 0; }
        [[ $sa == ok* && $sb == ok* ]] && break
        sleep "$POLL_S"
    done
    say "both nodes prepared ($H: $sa | $bn: $sb): starting run_queue_xn.sbatch with node B = $bn through job $bj"
    # Node B's job vanishing mid-queue (preempted / cancelled / time limit): every later step on B would fail and burn
    # queue entries, so end this job too (the interrupted entry stays in queue/$QUEUE/running/) and resubmit the pair.
    (
        gone=0
        while sleep "$WATCH_S"; do
            if running "$bj"; then gone=0; else gone=$((gone + WATCH_S)); fi
            if ((gone >= GONE_S)); then
                resubmit_both "node B's job $bj ($bn) is gone while job $JOB runs queue $QUEUE: cancelling job $JOB (the interrupted entry stays in queue/$QUEUE/running/)"
                docker ps -a --format '{{.Names}}' | grep -E '^lyl-dsv41' | xargs -r docker rm -f > /dev/null 2>&1
                scancel "$JOB"; exit 0
            fi
        done
    ) &
    WATCH_PID=$!
    XN_PAIR_B=$bn XN_B_JOBID=$bj XN_PAIR_PREPPED=$([[ ${XN_PAIR_PREP:-1} == 1 ]] && echo 1 || echo 0) bash "$RUNNER"
    rc=$?
    kill "$WATCH_PID" 2>/dev/null
    [[ $(field "$P/done" 1) == "$JOB" ]] || put "$P/done" "$JOB finished rc=$rc"
    say "run_queue_xn.sbatch ended (rc $rc): pair over ($(cut -d' ' -f2- "$P/done"))"
    ;;
b)
    wait_partner_common
    rec=$(my_record); put "$P/b" "$rec"; put "$P/b-rec" "$rec"
    cleanup_b() {
        kill ${PREP_PID:-} 2>/dev/null
        rm_own b
        ((${PAIRED:-0})) && bash "$NODE_SH" cleanup > /dev/null 2>&1
    }
    trap cleanup_b EXIT
    say "holder: waiting up to $((WAIT_S / 60)) min for a role-a job (node A); prep of $H runs meanwhile (resubmission $NRESUB)"
    prep_bg
    t_end=$((SECONDS + WAIT_S)); PAIRED=0
    while :; do
        read -r aj an pj pn < "$P/paired" 2>/dev/null || aj=""
        if [[ "${pj:-}" == "$JOB" && -n "$aj" ]] && running "$aj"; then
            put "$P/ack" "$aj $JOB"; PAIRED=1; rm_own b; break
        fi
        s=$(prep_state "$JOB")
        [[ $s == fail* ]] && { rm_own b; resubmit_self "own node refused ($s)" "$(cut -d' ' -f3 <<<"$s")"; exit 0; }
        if (( SECONDS >= t_end )); then
            rm_own b; sleep 2
            read -r aj an pj pn < "$P/paired" 2>/dev/null || aj=""
            if [[ "${pj:-}" == "$JOB" && -n "$aj" ]] && running "$aj"; then put "$P/ack" "$aj $JOB"; PAIRED=1; break; fi
            resubmit_self "no role-a partner within $((WAIT_S / 60)) min: giving node $H back"; exit 0
        fi
        sleep "$POLL_S"
    done
    sleep $((POLL_S * 2))
    [[ $(cut -d' ' -f1,3 "$P/paired" 2>/dev/null) == "$aj $JOB" ]] || { PAIRED=0; say "job $aj withdrew the pairing: ending"; exit 0; }
    say "PAIRED with job $aj on node $an: holding node $H for it (ends when job $aj ends, or $GONE_S s after it vanished)"
    gone=0
    while sleep "$HOLD_POLL_S"; do
        if [[ $(field "$P/done" 1) == "$aj" ]]; then say "job $aj ended the pair ($(cut -d' ' -f2- "$P/done")): releasing node $H"; break; fi
        if running "$aj"; then gone=0; else gone=$((gone + HOLD_POLL_S)); fi
        (( gone >= GONE_S )) && { say "job $aj (node $an) is gone for $gone s without ending the pair: releasing node $H (no resubmission from the holder)"; break; }
    done
    ;;
resubmit)
    # inside job a (run_queue_xn.sbatch's xn_resubmit in pair mode): BAD = node:verdict ...
    role=a
    resubmit_both "node(s) refused in run_queue_xn.sbatch: $*" "$@"
    ;;
submit)
    q=${1:?QUEUE} ra=${2:?a-account:a-qos} rb=${3:?b-account:b-qos} tl=${4:-12:00:00}
    [[ -d $W/queue/$q ]] || { echo "no queue dir $W/queue/$q" >&2; exit 1; }
    for r in a b; do
        [[ $r == a ]] && aq=$ra || aq=$rb
        ( cd "$W" && sbatch -A "${aq%%:*}" -q "${aq#*:}" -t "$tl" -J "lyl-dsv41-xp-$r-$q" -x "$(paste -sd, "$EXCL")" \
            --export=ALL,QUEUE=$q,XN_PAIR_ROLE=$r "$SBATCH_SCRIPT" )
    done ;;
*)
    echo "usage: xn_pair.sh a|b (in run_queue_xnp.sbatch) | resubmit NODE:VERDICT... | submit QUEUE A_ACCT:A_QOS B_ACCT:B_QOS [TIME]" >&2
    exit 2 ;;
esac
exit 0
