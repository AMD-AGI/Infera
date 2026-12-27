#!/usr/bin/env bash
# run_llr - one benchmark point of a PD stack on a borrowed 2-node kit, end to end (handoff:tools node run-automation).
# Purpose : wait until both nodes run no containers (up to 2 h), remove only OUR previous EXITED containers (name prefix
#           ${CTR}-), bring the stack up (kit engine/up.sh), run the AgentX client (kit engine/agentx/agentx.sh), save
#           every ${CTR}-* container log to <run>/logs/<container>.log on both nodes, docker stop them (kept, not removed),
#           and copy the compact results to ${WORK}/work/runs/<run-id> when the run dir is node-local.
# Inputs  : argv[1] = site.env (sourced; see site.env.example: CTR, IMAGE, WORK_DIR, DECODE_SSH, CONC, ... plus the
#           kit's own variables), argv[2] = run-id. Env: WORK (campaign workspace, results copy target),
#           KIT_DIR (the PD kit with engine/up.sh and engine/agentx/agentx.sh). Run ON the prefill node; reaches
#           the decode node with ssh ${DECODE_SSH}. The kit writes the run dir path to ${WORK_DIR}/current_run.
# Outputs : stdout log (ends with "RUN_LLR_DONE"; queue_runs.sh and guard_llr.sh grep for "agentx rc=" and
#           RUN_LLR_DONE); <run>/logs/*.log; ${WORK}/work/runs/<run-id>/ (no agentx/tmp, no file > 300 MB).
# Origin  : pack-up llrepro-c104-tail (2026-10-28), scripts/run_llr (identical since 10-25; llrepro = opaque label of the
#           campaign that reproduced and then extended a reference 4+4 kit). Desensitized: workspace / kit / disk paths -> ${WORK},
#           ${KIT_DIR}, ${WORK_DIR}; node names -> prefill/decode; logic unchanged.
# Caveat  : "docker ps -q | wc -l == 0" waits for ANY container on either node, not only ours (shared nodes: intended).
#           Container removal is prefix-guarded and limited to exited containers; no volumes are removed.
# usage   : WORK=... KIT_DIR=... bash run_llr.sh <site.env> <run-id>
set -uo pipefail
: "${WORK:?set WORK (campaign workspace)}"; : "${KIT_DIR:?set KIT_DIR (PD kit root)}"
D=$WORK; K=$KIT_DIR
source "$1"; export RUN_ID=$2
ts(){ date -u +%FT%TZ; }
echo "$(ts) run_llr $RUN_ID CTR=$CTR IMAGE=$IMAGE WORK_DIR=$WORK_DIR"
for i in $(seq 1 120); do
  b5=$(docker ps -q | wc -l); b6=$(ssh -o BatchMode=yes $DECODE_SSH "docker ps -q | wc -l")
  [[ "$b5" == 0 && "$b6" == 0 ]] && break; echo "$(ts) waiting: running containers prefill=$b5 decode=$b6"; sleep 60; done
[[ "$b5" == 0 && "$b6" == 0 ]] || { echo "$(ts) STOP: nodes busy"; exit 1; }
for c in $(docker ps -a --filter status=exited --format '{{.Names}}' | grep "^$CTR-"); do docker rm "$c" >/dev/null && echo "rm old $c"; done
for c in $(ssh -o BatchMode=yes $DECODE_SSH "docker ps -a --filter status=exited --format '{{.Names}}'" | grep "^$CTR-"); do ssh -o BatchMode=yes $DECODE_SSH "docker rm $c" >/dev/null && echo "rm old decode:$c"; done
df -h / "$WORK_DIR" "$WORK" | tail -3
echo "$(ts) up.sh"; bash $K/engine/up.sh; rc=$?; echo "$(ts) up rc=$rc"
if [[ $rc == 0 ]]; then echo "$(ts) agentx C$CONC"; bash $K/engine/agentx/agentx.sh; echo "$(ts) agentx rc=$?"; fi
RD=$(cat $WORK_DIR/current_run 2>/dev/null); mkdir -p "$RD/logs"
for c in $(docker ps -a --format '{{.Names}}' | grep "^$CTR-"); do docker logs "$c" > "$RD/logs/$c.log" 2>&1; docker stop -t 30 "$c" >/dev/null; done
for c in $(ssh -o BatchMode=yes $DECODE_SSH "docker ps -a --format '{{.Names}}'" | grep "^$CTR-"); do ssh -o BatchMode=yes $DECODE_SSH "docker logs $c" > "$RD/logs/$c.log" 2>&1; ssh -o BatchMode=yes $DECODE_SSH "docker stop -t 30 $c" >/dev/null; done
if [[ "$RD" != $D/* ]]; then
  mkdir -p $D/work/runs/$RUN_ID && rsync -a --exclude 'agentx/tmp/' --max-size=300m "$RD/" $D/work/runs/$RUN_ID/ \
    && echo "$(ts) copied compact results to $D/work/runs/$RUN_ID" || echo "$(ts) WARN: copy to shared workspace failed (results stay in $RD)"
fi
echo "$(ts) result: $RD/agentx/agentx_conc$CONC.json"; echo "$(ts) RUN_LLR_DONE"
