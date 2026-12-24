#!/usr/bin/env bash
# run_point (desensitized copy of the campaign's one-point run wrapper, 2026-10-23..25; ran ON <prefill-node>):
# one kit point end-to-end: wait until no container runs on either node, remove only OUR previous exited
# ${CTR}-* containers (never -v, never anyone else's), df check, kit up.sh, kit agentx.sh, save docker logs of every
# container into the run dir, docker stop (containers kept for inspection), copy compact results (no agentx/tmp,
# no file > 300 MB) to shared storage when the work dir is node-local, print RUN_POINT_DONE.
# Usage: run_point.sh <site.env> <run-id>
# site.env (one per run) exports at least: CTR IMAGE WORK_DIR CONC DECODE_NODE and the kit knobs; its header
# comment states "<run> = <reference run> + ONE change".
set -uo pipefail
D=${WORK:?}; K=${KIT_DIR:?}
source "$1"; export RUN_ID=$2
ts(){ date -u +%FT%TZ; }
echo "$(ts) run_point $RUN_ID CTR=$CTR IMAGE=$IMAGE WORK_DIR=$WORK_DIR"
for i in $(seq 1 120); do
  b5=$(docker ps -q | wc -l); b6=$(ssh -o BatchMode=yes "$DECODE_NODE" "docker ps -q | wc -l")
  [[ "$b5" == 0 && "$b6" == 0 ]] && break; echo "$(ts) waiting: running containers P=$b5 D=$b6"; sleep 60; done
[[ "$b5" == 0 && "$b6" == 0 ]] || { echo "$(ts) STOP: nodes busy"; exit 1; }
# remove only our own exited containers of the previous point (name-prefix guarded)
for c in $(docker ps -a --filter status=exited --format '{{.Names}}' | grep "^$CTR-"); do docker rm "$c" >/dev/null && echo "rm old $c"; done
for c in $(ssh -o BatchMode=yes "$DECODE_NODE" "docker ps -a --filter status=exited --format '{{.Names}}'" | grep "^$CTR-"); do
  ssh -o BatchMode=yes "$DECODE_NODE" "docker rm $c" >/dev/null && echo "rm old D:$c"; done
df -h / "$WORK_DIR" "$D" | tail -3
echo "$(ts) up.sh"; bash "$K/engine/up.sh"; rc=$?; echo "$(ts) up rc=$rc"
if [[ $rc == 0 ]]; then echo "$(ts) agentx C$CONC"; bash "$K/engine/agentx/agentx.sh"; echo "$(ts) agentx rc=$?"; fi
RD=$(cat "$WORK_DIR/current_run" 2>/dev/null); mkdir -p "$RD/logs"
for c in $(docker ps -a --format '{{.Names}}' | grep "^$CTR-"); do docker logs "$c" > "$RD/logs/$c.log" 2>&1; docker stop -t 30 "$c" >/dev/null; done
for c in $(ssh -o BatchMode=yes "$DECODE_NODE" "docker ps -a --format '{{.Names}}'" | grep "^$CTR-"); do
  ssh -o BatchMode=yes "$DECODE_NODE" "docker logs $c" > "$RD/logs/$c.log" 2>&1; ssh -o BatchMode=yes "$DECODE_NODE" "docker stop -t 30 $c" >/dev/null; done
if [[ "$RD" != "$D"/* ]]; then
  mkdir -p "$D/runs/$RUN_ID" && rsync -a --exclude 'agentx/tmp/' --max-size=300m "$RD/" "$D/runs/$RUN_ID/" \
    && echo "$(ts) copied compact results to $D/runs/$RUN_ID" || echo "$(ts) WARN: copy failed (results stay in $RD)"
fi
echo "$(ts) result: $RD/agentx/agentx_conc$CONC.json"; echo "$(ts) RUN_POINT_DONE"
