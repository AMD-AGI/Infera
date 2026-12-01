#!/bin/bash
# Round 22: one scored point of the current stack (SPF + HiCache 1.5 + P3) with P request logging (metadata only, JSON) to map
# request (x-correlation-id) -> DP rank (router dp-aware data_parallel_rank in the logged metadata) -> session (aiperf conversation_id,
# turn_index). Warm Triton cache seeded; P trace + GSM8K. Usage: go_r22log.sh <job> <node_tag>
JOB=${1:?}; NODE=${2:?}; N=/shared_nfs/yihou/dsv41_vllm_pd_20261119; C=$N/runs/chain
LT=/mnt/m2m_nobackup/yihou/dsv41_sgl/triton_cache; mkdir -p "$LT"; cp -an $N/triton_cache_warm/. "$LT/" 2>/dev/null
OV3="$N/overlays/p3_fp8/deepseek_v4_backend_hip_radix.py:/sgl-workspace/sglang/python/sglang/srt/layers/attention/deepseek_v4_backend_hip_radix.py"
T=s12-$NODE-p3log-c768f
setsid nohup bash $C/prof_one.sh $T > $C/prof_$T.log 2>&1 < /dev/null &
setsid nohup bash $C/acc_wait.sh $T > $C/acc_$T.log 2>&1 < /dev/null &
PD_VOLS="$OV3" bash $C/go_r12ab.sh $JOB $NODE p3log "--log-requests --log-requests-level 0 --log-requests-format json" "SGLANG_DSV4_P3_FP8_SPARSE_PREFILL=1"
echo "$(date -u +%FT%TZ) r22: done"
