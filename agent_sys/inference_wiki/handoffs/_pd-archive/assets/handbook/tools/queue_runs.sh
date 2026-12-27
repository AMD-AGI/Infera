#!/usr/bin/env bash
# queue_runs - run site files one after another so the nodes do not sit idle (handoff:tools node run-automation).
# Purpose : wait for RUN_LLR_DONE of <prev-run-tag>, then for each <tag>:<site.env>: launch run_llr.sh + guard_llr.sh
#           detached (setsid nohup), wait for its RUN_LLR_DONE (up to 8 h per entry), continue. A file
#           ${WORK}/STOP_QUEUE present before a launch stops the queue. Touches nothing else.
# Inputs  : argv[1] = previous run tag (its log ${WORK}/run_llr.<tag>.log must reach RUN_LLR_DONE), then
#           <tag>:<site.env> entries (run-id becomes <tag>-c<CONC>, CONC read from the site file).
#           Env: WORK, KIT_DIR (for run_llr.sh), DECODE_SSH and CTR (for guard_llr.sh) - export them before starting.
#           run_llr.sh and guard_llr.sh are expected in ${WORK} (copy them there).
# Outputs : stdout progress; per entry ${WORK}/run_llr.<tag>.log and ${WORK}/guard.<tag>.log.
# Origin  : pack-up llrepro-c104-tail (2026-10-28), scripts/queue_runs (identical since 10-26; written after a 2.5 h
#           idle-node incident). Desensitized: workspace path -> ${WORK}, user suffix dropped from file names
#           (STOP_QUEUE, run_llr.<tag>.log, guard.<tag>.log); logic unchanged.
# usage   : bash queue_runs.sh <prev-run-tag> <tag1>:<site1> [<tag2>:<site2> ...]
: "${WORK:?set WORK}"
D=$WORK
ts(){ date -u +%FT%TZ; }
waitdone(){ for i in $(seq 1 960); do grep -q RUN_LLR_DONE $D/run_llr.$1.log 2>/dev/null && return 0; sleep 30; done; return 1; }
waitdone "$1" || { echo "$(ts) prev $1 not done"; exit 1; }; shift
for e in "$@"; do
  tag=${e%%:*}; site=${e#*:}
  [[ -e $D/STOP_QUEUE ]] && { echo "$(ts) STOP_QUEUE present; stop before $tag"; exit 0; }
  conc=$(grep -o 'CONC=[0-9]*' $site | head -1 | cut -d= -f2)
  echo "$(ts) launch $tag ($site, C$conc)"
  ( cd $D && setsid nohup bash $D/run_llr.sh $site $tag-c$conc > $D/run_llr.$tag.log 2>&1 < /dev/null & )
  ( setsid nohup bash $D/guard_llr.sh $tag > $D/guard.$tag.log 2>&1 < /dev/null & )
  sleep 60; waitdone "$tag"; echo "$(ts) $tag done"
done
echo "$(ts) QUEUE_DONE"
