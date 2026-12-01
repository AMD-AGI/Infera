#!/bin/bash
# Round 19 (3 halves, same job): base -> p3 (P3 fp8 sparse-MLA overlay) -> p3mw (P3 + SPF bounded wait SGLANG_SPF_MAX_WAIT_S=60 via
# overlays/spf_maxwait). Warm Triton cache seeded from NFS. Each half: P trace + GSM8K. The third half starts only if before <last_HHMM>.
# Usage: go_r19.sh <job> <node_tag> <last_start_HHMM_for_3rd>
JOB=${1:?}; NODE=${2:?}; LAST=${3:?}; N=/shared_nfs/yihou/dsv41_vllm_pd_20261119; C=$N/runs/chain
LT=/mnt/m2m_nobackup/yihou/dsv41_sgl/triton_cache; mkdir -p "$LT"; cp -an $N/triton_cache_warm/. "$LT/" 2>/dev/null
echo "$(date -u +%FT%TZ) r19: seeded $(find "$LT" -type f 2>/dev/null | wc -l) triton files"
OV3="$N/overlays/p3_fp8/deepseek_v4_backend_hip_radix.py:/sgl-workspace/sglang/python/sglang/srt/layers/attention/deepseek_v4_backend_hip_radix.py"
OVM="$N/overlays/spf_maxwait/schedule_policy.py:/sgl-workspace/sglang/python/sglang/srt/managers/schedule_policy.py"
run() {  # <tag> <P env> <PD_VOLS>
  local T=s12-$NODE-$1-c768f
  setsid nohup bash $C/prof_one.sh $T > $C/prof_$T.log 2>&1 < /dev/null &
  setsid nohup bash $C/acc_wait.sh $T > $C/acc_$T.log 2>&1 < /dev/null &
  PD_VOLS="$3" bash $C/go_r12ab.sh $JOB $NODE "$1" "" "$2"
}
run base "" ""
run p3 "SGLANG_DSV4_P3_FP8_SPARSE_PREFILL=1" "$OV3"
[ "$(date -u +%H%M)" -le "$LAST" ] || { echo "$(date -u +%FT%TZ) r19: past $LAST, skip p3mw"; exit 0; }
run p3mw "SGLANG_DSV4_P3_FP8_SPARSE_PREFILL=1 SGLANG_SPF_MAX_WAIT_S=60" "$OV3 $OVM"
echo "$(date -u +%FT%TZ) r19: done"
