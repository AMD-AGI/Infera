#!/usr/bin/env bash
# Runs HERE. Starts a kit script on the granted node, detached: copies the gap kit ($FNFS/kit_force_v3b, NOT KIT_LATEST) to a node-local
# kit_<stamp> dir (a later re-stage never touches a running script) and runs it under setsid nohup.
# Usage: launch.sh <job> <script.sh> [args...]   e.g. launch.sh 123456 node_prep.sh
#        launch.sh 123456 validate_all.sh "mhc smla"      launch.sh 123456 e2e_ab.sh mhc d4 "64 128" 0
# Env passed through: NAMES in PASS (default "MODES PR_AITER AITER ACC_LEN SRC ISL OSL EXTRA_ARGS TRACE D4_GBS D4_MR").
set -euo pipefail
K=$(cd "$(dirname "$0")" && pwd); source "$K/env.sh"
job=${1:?job}; script=${2:?script}; shift 2
R=${SPUR_REMOTE:-~/.claude/skills/machine-pool/scripts/spur_remote.sh}  # SPUR_REMOTE: dry-run stub only
envs="SPUR_JOB_ID=$job"
for v in ${PASS:-MODES PR_AITER AITER ACC_LEN SRC ISL OSL EXTRA_ARGS TRACE D4_GBS D4_MR ARMS VAL_TIMEOUT_MIN AKLR_TRACE EXPORT PROBE_SMLA OPSET NO_MAIN OVL_DIR GATE CALIB SMOKE_GPU OVL_FALLBACK P256_SRC P256_MDIR GAP_RULES JOBS BURN BURN_S GAP_WINDOWS GAP_ARMS ROUNDS MOE_REC MOE_REC_BUF TEXT_SAMPLE GAP_PAIRS GAP_KPI_REF OVL_DIR_ovl2 OVL_DIR_ovl3 OVL_DIR_ovl4 SPACING_S TRACE_SYNC GAP_SEQ ORDER ONFIX_SRC ONFIX_MDIR}; do
  [ -n "${!v:-}" ] && envs="$envs $v=$(printf %q "${!v}")"
done
args=""; for a in "$@"; do args="$args $(printf %q "$a")"; done
S=$(stamp); b=${script##*/}; log=$LOC/logs/${b%.sh}_$S.log
inner="mkdir -p $LOC/logs && kit=kit_force_v3b && cp -r $FNFS/\$kit $LOC/\${kit}_run$S && cd $LOC/\${kit}_run$S && \
{ env $envs setsid nohup bash ./$script$args > $log 2>&1 < /dev/null & } ; echo launched log $log"
timeout 180 "$R" "spur exec $job -- bash -c $(printf %q "$inner")" < /dev/null
