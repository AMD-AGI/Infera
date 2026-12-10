#!/usr/bin/env bash
# gap kit (kit_force_v3, 2026-12-09) = wait_force.sh for gap_pass.sh: markers GAP_PASS_DONE / GAP_PASS_PARTIAL / GAP_PASS_FAIL, run tags
# g{n,s,k,b,p}<rid>, watched logs + the calib build/smoke logs and the arms' calib_window.log; stall exit kept.
# Runs HERE (run it with Bash run_in_background; it has NO time limit). Waits for gap_pass.sh <rid> on the node and
# exits on the first terminal state:
#   0  GAP_PASS_DONE in the pass log
#   1  GAP_PASS_FAIL in the pass log ("run_ab: STOP" alone is not terminal here: gap_pass.sh retries a failed overlay arm
#      with the fallback overlay dir and always writes GAP_PASS_FAIL when it gives up)
#   2  the pass PID is gone and the log has no DONE/FAIL marker (killed, node reboot, OOM ...)
#   3  the spur job is no longer RUNNING (squeue), or gone from squeue with the node unreachable 10 polls in a row
#   5  GAP_PASS_PARTIAL in the pass log (v3b: an arm without a closed window, or gap_attrib rc != 0)
#   6  node unreachable UNREACH_MAX (default 15) polls in a row, even while squeue says RUNNING (v3b)
#   4  STALL: the pass is running but no log grew for STALL_MIN minutes (default 25). Logs watched (total bytes of *.log):
#      the pass log, $RES/pd/*.log (go_<tag>.log), $RES/gate_gap{,b}_r<rid>/ (overlay gates), $CAL_LCP/logs (build) and
#      $CAL_LCP/out/smoke-* (smoke), and the arms' run dirs (s3.log, calib_window.log, p0/p1/d0 server.log) + their
#      -c320/bench (client.log). gap_pass.sh prints a heartbeat every 10 min
#      while it waits for image / weights / a free node. Stall is judged only on a poll that reached the node.
# Each poll prints one line (last log line, log bytes). Transient ssh/spur errors are retried.
# ON_END='<shell command>' (v3b): run HERE once on any terminal exit, with the exit code as $1 (e.g. the team lead's
#   release of the node after DONE/PARTIAL/FAIL); its output is logged, its rc does not change the waiter's exit code.
# Usage: wait_gap.sh <job> <rid> [poll_s=120]   (env STALL_MIN=25, UNREACH_MAX=15, ON_END)
set -u
K=$(cd "$(dirname "$0")" && pwd); source "$K/env.sh"
job=${1:?job}; rid=${2:?rid}; poll=${3:-120}
R=${SPUR_REMOTE:-~/.claude/skills/machine-pool/scripts/spur_remote.sh}  # SPUR_REMOTE: dry-run stub only
L=$RES/gap_pass_r$rid.log; P=$RES/gap_pass_r$rid.pid; stall_s=${STALL_S:-$(( ${STALL_MIN:-25} * 60 ))}  # STALL_S: dry runs only
RUNS=${FORCE_DRY_RUNS:-/shared_nfs/yihou/dsv41_vllm_pd_20261119/runs}; RD="$RUNS/s16-{gn,gs,gk,gb,gp}$rid{,b,c}-2p1d4-stickyp2-mr1024-m085d084"
# the LAST marker counts (a refused re-launch with the same rid appends FAIL after an earlier DONE)
inner="m=\$(grep -oE 'GAP_PASS_DONE|GAP_PASS_PARTIAL|GAP_PASS_FAIL' $L 2>/dev/null | tail -1);
if [ \"\$m\" = GAP_PASS_DONE ]; then echo STATE=done; elif [ \"\$m\" = GAP_PASS_PARTIAL ]; then echo STATE=partial; elif [ -n \"\$m\" ]; then echo STATE=fail;
elif [ -f $P ] && kill -0 \$(cat $P) 2>/dev/null; then echo STATE=running; elif [ -f $P ]; then echo STATE=dead; else echo STATE=notstarted; fi;
echo FP=\$(find $L $RES/pd $RES/gate_gap_r$rid $RES/gate_gapb_r$rid $CAL_LCP/logs $CAL_LCP/out $RD $RD-c320/bench -maxdepth 2 -type f -name '*.log' -printf '%s\n' 2>/dev/null | awk '{s+=\$1} END {print s+0}');
tail -n 1 $L 2>/dev/null"
end() {
  if [ -n "${ON_END:-}" ]; then echo "$(date -u +%FT%TZ) on_end (exit $1): $ON_END"; bash -c "$ON_END" on_end "$1" < /dev/null; echo "on_end rc=$?"; fi
  exit "$1"
}
ns=0; nu=0; nur=0; fp0=""; t0=$(date +%s); UMAX=${UNREACH_MAX:-15}
while true; do
  st=$(timeout 60 "$R" "squeue -h -j $job -o %T" < /dev/null 2>/dev/null | tail -1)
  if [ -n "$st" ] && [ "$st" != RUNNING ]; then echo "$(date -u +%FT%TZ) job $job state $st"; end 3; fi
  out=$(timeout 120 "$R" "spur exec $job -- bash -c $(printf %q "$inner")" < /dev/null 2>/dev/null)
  s=$(grep -o 'STATE=[a-z]*' <<< "$out" | head -1 | cut -d= -f2)
  fp=$(grep -o 'FP=[0-9]*' <<< "$out" | head -1 | cut -d= -f2)
  echo "$(date -u +%FT%TZ) ${s:-unreachable} | $(grep -vE '^(STATE|FP)=' <<< "$out" | tail -1 | cut -c1-200) | log bytes ${fp:--}"
  case $s in
    done) end 0 ;; fail) end 1 ;; dead) end 2 ;; partial) end 5 ;;
    notstarted) ns=$((ns + 1)); [ "$ns" -ge 10 ] && { echo "pass never started (no pid file after 10 polls)"; end 2; } ;;
    running) now=$(date +%s)
      if [ -n "$fp" ] && [ "$fp" != "$fp0" ]; then fp0=$fp; t0=$now
      elif [ $((now - t0)) -ge "$stall_s" ]; then echo "STALL: no log growth for $(( (now - t0) / 60 )) min (log bytes ${fp0:-?})"; end 4; fi ;;
  esac
  # job gone from squeue (finished jobs vanish) AND node unreachable 10 polls in a row -> treat as job end
  if [ -z "$s" ]; then nur=$((nur + 1)); [ "$nur" -ge "$UMAX" ] && { echo "node unreachable $nur polls in a row (squeue: ${st:-none})"; end 6; }; else nur=0; fi
  if [ -z "$s" ] && [ -z "$st" ]; then nu=$((nu + 1)); [ "$nu" -ge 10 ] && { echo "job $job not in squeue and node unreachable 10x"; end 3; }; else nu=0; fi
  sleep "$poll"
done
