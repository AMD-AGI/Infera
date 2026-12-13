#!/bin/bash
# srun_wrap.sh <go script> <node_tag> <arm> <conc> -- runs inside the job's srun step (launch_arm_srun.sh). On exit or on the
# step's SIGTERM (preemption, scancel) it docker-stops every container of this run (label yihou.dsv41.tag=rt10-<node_tag>-<arm>,
# names yihou-dsv41rt-*), so nothing outlives the job (lead rule 2026-12-10 after the n01-29 leftovers).
GO=$1; NT=$2; ARM=$3; CONC=$4; T=rt10-$NT-$ARM
cleanup() {
  trap - EXIT TERM INT HUP
  for c in $(docker ps --filter "name=yihou-dsv41rt-$T" --format '{{.Names}}'); do
    # parallel stops: slurm SIGKILLs the step KillWait seconds after SIGTERM
    case "$c" in yihou-dsv41rt-$T*) ( docker stop -t 20 "$c" >/dev/null 2>&1; echo "$(date -u +%FT%TZ) srun_wrap: docker stop $c rc=$?" ) & SPIDS="${SPIDS:-} $!" ;; esac
  done
  [ -n "${SPIDS:-}" ] && wait $SPIDS
  echo "$(date -u +%FT%TZ) srun_wrap: still running after cleanup: [$(docker ps --filter "name=yihou-dsv41rt-$T" --format '{{.Names}}' | tr '\n' ' ')]"
  [ -n "${CHILD:-}" ] && kill -TERM -- "-$CHILD" 2>/dev/null
  echo "$(date -u +%FT%TZ) srun_wrap: cleanup done for $T"
}
trap cleanup EXIT TERM INT HUP
setsid bash "$(dirname "$0")/$GO" "$NT" "$ARM" "$CONC" &
CHILD=$!
wait "$CHILD"
