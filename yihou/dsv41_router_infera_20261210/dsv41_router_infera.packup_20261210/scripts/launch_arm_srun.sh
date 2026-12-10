#!/bin/bash
# launch_arm_srun.sh <jobid> <node_tag> <arm> [conc] -- like launch_arm.sh, but the driver runs inside `srun --jobid --overlap`
# started with nohup on openai-login: ssh to the node is adopted into the job's .extern step, and when that step ended early
# (38001.extern COMPLETED 2026-12-10T16:45:36Z) it killed the ssh-started drivers (inf1c lost at bring-up).
set -euo pipefail
JOB=${1:?job}; NT=${2:?node_tag}; ARM=${3:?arm}; CONC=${4:-768}; GO=${GO:-go_rt.sh}; PTS=${POINTS:-$CONC}
S=/home/yihou/dev/git.16-19/infera.dsv41/yihou/dsv41_router_infera_20261210/scripts
INF_BASE="--router-policy kv-aware --kv-prefill-overlap-weight 20 --kv-decode-overlap-weight 2 --session-affinity prefill --pd-prefill-guard-release completion --decode-input-demand on --decode-request-weight 1000000"
case "$ARM" in
  e1bsgl*) ENV="ROUTER=sgl PPOL=cache_aware DPOL=power_of_two PD_RT_EXTRA='--max-tree-size 1073741824'" ;;
  inf1*)   ENV="ROUTER=infera RTENV= INF_RT_ARGS='$INF_BASE --router-tokenize on'" ;;
  *) echo "unknown arm $ARM" >&2; exit 2 ;;
esac
timeout 30 ssh -n -o BatchMode=yes openai-login "nohup srun --jobid $JOB --overlap -N1 -n1 bash -c \"cd /tmp && $ENV POINTS='$PTS' bash $S/srun_wrap.sh $GO $NT $ARM $CONC\" > /perf_apps/yihou/dsv41_vllm_pd_20261119/runs/chain/srun_${NT}_${ARM}.log 2>&1 < /dev/null & sleep 3; echo launched $NT $ARM \$(date -u +%T)"
