#!/bin/bash
# Generic same-job pair (base, then variant) on one node, with warm Triton cache seeding, an 8-step P trace (prof_one.sh) and
# GSM8K-200 (acc_wait.sh) per half. Usage:
#   go_pair.sh <job> <node_tag> <base_tag> "<base P extra>" "<base P env>" "<base PD_VOLS>" <var_tag> "<var P extra>" "<var P env>" "<var PD_VOLS>"
# Run names: s12-<node_tag>-<tag>-c768f (go_r12ab naming). PD_VOLS entries "src:dst ..." are mounted read-only into every engine.
JOB=${1:?}; NODE=${2:?}; N=/shared_nfs/yihou/dsv41_vllm_pd_20261119; C=$N/runs/chain
LT=/mnt/m2m_nobackup/yihou/dsv41_sgl/triton_cache
mkdir -p "$LT"; [ -d $N/triton_cache_warm ] && cp -an $N/triton_cache_warm/. "$LT/" && echo "$(date -u +%FT%TZ) pair: seeded $(find "$LT" -type f | wc -l) triton files"
run() {  # <tag> <P extra> <P env> <PD_VOLS>
  local T=s12-$NODE-$1-c768f
  setsid nohup bash $C/prof_one.sh $T > $C/prof_$T.log 2>&1 < /dev/null &
  setsid nohup bash $C/acc_wait.sh $T > $C/acc_$T.log 2>&1 < /dev/null &
  PD_VOLS="$4" bash $C/go_r12ab.sh $JOB $NODE "$1" "$2" "$3"
}
run "${3:?}" "$4" "$5" "$6"
run "${7:?}" "$8" "$9" "${10}"
echo "$(date -u +%FT%TZ) pair: done"
