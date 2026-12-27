#!/usr/bin/env bash
# queue_runs (desensitized copy, 2026-10-26; ran ON <prefill-node>): run site files one after another so the nodes
# do not sit idle. Usage: queue_runs.sh <prev-run-tag> <tag1>:<site1> [<tag2>:<site2> ...]
# Waits for RUN_POINT_DONE of <prev-run-tag>, then for each entry: run_point + guard_run, waits for its done marker.
# A file ${WORK}/STOP_QUEUE stops the queue before the next launch (the operator's brake). Touches nothing else.
D=${WORK:?}
ts(){ date -u +%FT%TZ; }
waitdone(){ for i in $(seq 1 960); do grep -q RUN_POINT_DONE "$D/run_point.$1.log" 2>/dev/null && return 0; sleep 30; done; return 1; }
waitdone "$1" || { echo "$(ts) prev $1 not done"; exit 1; }; shift
for e in "$@"; do
  tag=${e%%:*}; site=${e#*:}
  [[ -e $D/STOP_QUEUE ]] && { echo "$(ts) STOP_QUEUE present; stop before $tag"; exit 0; }
  conc=$(grep -o 'CONC=[0-9]*' "$site" | head -1 | cut -d= -f2)
  echo "$(ts) launch $tag ($site, C$conc)"
  ( cd "$D" && setsid nohup bash "$D/run_point.sh" "$site" "$tag-c$conc" > "$D/run_point.$tag.log" 2>&1 < /dev/null & )
  ( setsid nohup bash "$D/guard_run.sh" "$tag" > "$D/guard.$tag.log" 2>&1 < /dev/null & )
  sleep 60; waitdone "$tag"; echo "$(ts) $tag done"
done
echo "$(ts) QUEUE_DONE"
