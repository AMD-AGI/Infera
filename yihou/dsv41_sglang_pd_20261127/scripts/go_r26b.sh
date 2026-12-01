#!/bin/bash
# r26pc slot B replacement (2026-11-30 07:13Z): prefill_complete was rejected by the 6be0d75 validator under DP attention
# ("attention tensor parallelism greater than one"). B = r24-B P stack + D --mem-fraction-static 0.90. Single-slot (slot 1). Usage: go_r26b.sh <job> <node_tag>
JOB=${1:?}; NODE=${2:?}; N=/shared_nfs/yihou/dsv41_vllm_pd_20261119; S=$N/ws/scripts/sgl
LT=/mnt/m2m_nobackup/yihou/dsv41_sgl/triton_cache; T=s14-$NODE-dmf90-p2d2; R=$N/runs/$T; mkdir -p "$R"
OV3="$N/overlays/p3_fp8/deepseek_v4_backend_hip_radix.py:/sgl-workspace/sglang/python/sglang/srt/layers/attention/deepseek_v4_backend_hip_radix.py"
( for i in $(seq 1 720); do docker ps --format '{{.Names}}' | grep -qx "yihou-dsv41-$T-d0" && break; sleep 5; done
  while docker ps --format '{{.Names}}' | grep -qx "yihou-dsv41-$T-d0"; do t=$(date -u +%s)
    for p in 6300 6400; do curl -s -m 5 http://127.0.0.1:$p/metrics 2>/dev/null | grep -E '^sglang:(num_[a-z_]+reqs|per_stage_req_latency_seconds|queue_time_seconds|kv_transfer_[a-z_]+|token_usage|cache_hit|gen_throughput|hicache|prompt_tokens_total|cached_tokens_total|prealloc|pending_prealloc)' | sed "s/^/$t $p /" >> "$R/stages.txt"; done
    sleep 15; done ) > /dev/null 2>&1 &
PD_HEALTH_TRIES=720 PD_P_SEF="--disable-shared-experts-fusion" PD_RT_EXTRA="" PD_SLOT=1 PD_VOLS="$OV3" PD_TRITON_CACHE=$LT PD_GEM=1 PD_BOUNDED_REPLAY=1 PD_PIDHOST=0 \
PD_PID_OFFSET_p0=60000 PD_PID_OFFSET_d0=90000 PD_STAGGER=0 PD_MODE=fast PD_XFER=mooncake PD_IB=ionic_6 PD_MC_DISABLE_HIP=1 SPUR_JOB_ID=$JOB \
PD_POINTS=640 PD_MR_P=512 PD_P_ENV="SGLANG_DSV4_P3_FP8_SPARSE_PREFILL=1 SGLANG_USE_AITER_MOE_GU_ITLV=0" PD_D_ENV="SGLANG_TRITON_LOAD_WARNING_THRESHOLD_GB=1000" \
PD_P_EXTRA="--mem-fraction-static 0.85 --swa-prefix-tails 2048 --chunked-prefill-size 32768 --expert-parallel-size 1 --enable-hierarchical-cache --hicache-ratio 1.5" \
PD_D_EXTRA="--mem-fraction-static 0.85 --swa-prefix-tails 0 --mem-fraction-static 0.90" bash $S/s3_pd_p2d2r.sh "$T" 640
wait; echo "$(date -u +%FT%TZ) go_r25b: done"
