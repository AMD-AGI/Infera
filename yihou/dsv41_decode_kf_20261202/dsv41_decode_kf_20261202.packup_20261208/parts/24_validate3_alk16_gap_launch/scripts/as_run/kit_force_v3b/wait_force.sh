#!/usr/bin/env bash
# Runs HERE (run it with Bash run_in_background; it has NO time limit). Waits for force_pass.sh <rid> on the node and
# exits on the first terminal state:
#   0  FORCE_PASS_DONE in the pass log
#   1  FORCE_PASS_FAIL in the pass log (or a STOP line of run_ab: "run_ab: STOP")
#   2  the pass PID is gone and the log has no DONE/FAIL marker (killed, node reboot, OOM ...)
#   3  the spur job is no longer RUNNING (squeue), or gone from squeue with the node unreachable 10 polls in a row
#   4  STALL: the pass is running but no log grew for STALL_MIN minutes (default 25). Logs watched (total bytes of *.log):
#      the pass log, $RES/pd/*.log (go_<tag>.log), $RES/gate_force_r<rid>/ (overlay gate), and the 4 arms' run dirs
#      (s3.log, p0/p1/d0 server.log) + their -c320/bench (client.log). force_pass.sh prints a heartbeat every 10 min
#      while it waits for image / weights / a free node. Stall is judged only on a poll that reached the node.
# Each poll prints one line (last log line, log bytes). Transient ssh/spur errors are retried.
# Usage: wait_force.sh <job> <rid> [poll_s=120]   (env STALL_MIN=25)
set -u
K=$(cd "$(dirname "$0")" && pwd); source "$K/env.sh"
job=${1:?job}; rid=${2:?rid}; poll=${3:-120}
R=${SPUR_REMOTE:-~/.claude/skills/machine-pool/scripts/spur_remote.sh}  # SPUR_REMOTE: dry-run stub only
L=$RES/force_pass_r$rid.log; P=$RES/force_pass_r$rid.pid; stall_s=${STALL_S:-$(( ${STALL_MIN:-25} * 60 ))}  # STALL_S: dry runs only
RUNS=${FORCE_DRY_RUNS:-/shared_nfs/yihou/dsv41_vllm_pd_20261119/runs}; RD="$RUNS/s16-{aln,afs,afo,alk}$rid-2p1d4-stickyp2-mr1024-m085d084"
# the LAST marker counts (a refused re-launch with the same rid appends FAIL after an earlier DONE)
inner="m=\$(grep -oE 'FORCE_PASS_DONE|FORCE_PASS_FAIL|run_ab: STOP' $L 2>/dev/null | tail -1);
if [ \"\$m\" = FORCE_PASS_DONE ]; then echo STATE=done; elif [ -n \"\$m\" ]; then echo STATE=fail;
elif [ -f $P ] && kill -0 \$(cat $P) 2>/dev/null; then echo STATE=running; elif [ -f $P ]; then echo STATE=dead; else echo STATE=notstarted; fi;
echo FP=\$(find $L $RES/pd $RES/gate_force_r$rid $RD $RD-c320/bench -maxdepth 2 -type f -name '*.log' -printf '%s\n' 2>/dev/null | awk '{s+=\$1} END {print s+0}');
tail -n 1 $L 2>/dev/null"
ns=0; nu=0; fp0=""; t0=$(date +%s)
while true; do
  st=$(timeout 60 "$R" "squeue -h -j $job -o %T" < /dev/null 2>/dev/null | tail -1)
  if [ -n "$st" ] && [ "$st" != RUNNING ]; then echo "$(date -u +%FT%TZ) job $job state $st"; exit 3; fi
  out=$(timeout 120 "$R" "spur exec $job -- bash -c $(printf %q "$inner")" < /dev/null 2>/dev/null)
  s=$(grep -o 'STATE=[a-z]*' <<< "$out" | head -1 | cut -d= -f2)
  fp=$(grep -o 'FP=[0-9]*' <<< "$out" | head -1 | cut -d= -f2)
  echo "$(date -u +%FT%TZ) ${s:-unreachable} | $(grep -vE '^(STATE|FP)=' <<< "$out" | tail -1 | cut -c1-200) | log bytes ${fp:--}"
  case $s in
    done) exit 0 ;; fail) exit 1 ;; dead) exit 2 ;;
    notstarted) ns=$((ns + 1)); [ "$ns" -ge 10 ] && { echo "pass never started (no pid file after 10 polls)"; exit 2; } ;;
    running) now=$(date +%s)
      if [ -n "$fp" ] && [ "$fp" != "$fp0" ]; then fp0=$fp; t0=$now
      elif [ $((now - t0)) -ge "$stall_s" ]; then echo "STALL: no log growth for $(( (now - t0) / 60 )) min (log bytes ${fp0:-?})"; exit 4; fi ;;
  esac
  # job gone from squeue (finished jobs vanish) AND node unreachable 10 polls in a row -> treat as job end
  if [ -z "$s" ] && [ -z "$st" ]; then nu=$((nu + 1)); [ "$nu" -ge 10 ] && { echo "job $job not in squeue and node unreachable 10x"; exit 3; }; else nu=0; fi
  sleep "$poll"
done
