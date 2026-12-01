#!/bin/bash
# Round 19b: replaces go_r19.sh's remaining halves (p3, p3mw) after its parent was stopped: once the running base half (go_r12ab) exits
# and no yihou-dsv41-* container remains, run "mw" = SPF bounded wait only (overlays/spf_maxwait + SGLANG_SPF_MAX_WAIT_S=60), one
# variable vs the same-job base. Starts only if before <last_HHMM>. Usage: go_r19b.sh <job> <node_tag> <last_HHMM>
JOB=${1:?}; NODE=${2:?}; LAST=${3:?}; N=/shared_nfs/yihou/dsv41_vllm_pd_20261119; C=$N/runs/chain
OVM="$N/overlays/spf_maxwait/schedule_policy.py:/sgl-workspace/sglang/python/sglang/srt/managers/schedule_policy.py"
while ps -eo args | grep -q "[g]o_r12ab.sh $JOB $NODE base"; do sleep 30; done
for i in $(seq 1 40); do docker ps --format '{{.Names}}' | grep -q '^yihou-dsv41-' || break; sleep 15; done
[ "$(date -u +%H%M)" -le "$LAST" ] || { echo "$(date -u +%FT%TZ) r19b: past $LAST, not starting"; exit 4; }
T=s12-$NODE-mw-c768f
echo "$(date -u +%FT%TZ) r19b: start $T"
setsid nohup bash $C/prof_one.sh $T > $C/prof_$T.log 2>&1 < /dev/null &
setsid nohup bash $C/acc_wait.sh $T > $C/acc_$T.log 2>&1 < /dev/null &
PD_VOLS="$OVM" bash $C/go_r12ab.sh $JOB $NODE mw "" "SGLANG_SPF_MAX_WAIT_S=60"
echo "$(date -u +%FT%TZ) r19b: done"
