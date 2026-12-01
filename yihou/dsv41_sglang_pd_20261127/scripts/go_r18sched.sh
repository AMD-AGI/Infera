#!/bin/bash
# Round 18: P schedule policy same-job pair. base = default --schedule-policy shortest-prefill-first (no aging: starvation tail,
# 2.55% of reqs with TTFT>30 s hold 33% of request-time on v3-059); hrrn = --schedule-policy hrrn (token-based aging), appended to the
# P args so it overrides the default. Each half: 8-step P trace (prof_one.sh) + GSM8K-200 (acc_wait.sh). Usage: go_r18sched.sh <job> <node>
JOB=${1:?job}; NODE=${2:?node}; N=/shared_nfs/yihou/dsv41_vllm_pd_20261119; C=$N/runs/chain
for v in base hrrn; do
  T=s12-$NODE-$v-c768f
  setsid nohup bash $C/prof_one.sh $T > $C/prof_$T.log 2>&1 < /dev/null &
  setsid nohup bash $C/acc_wait.sh $T > $C/acc_$T.log 2>&1 < /dev/null &
  if [ $v = base ]; then bash $C/go_r12ab.sh $JOB $NODE $v "" ""
  else bash $C/go_r12ab.sh $JOB $NODE $v "--schedule-policy hrrn" ""; fi
done
echo "$(date -u +%FT%TZ) r18: done"
