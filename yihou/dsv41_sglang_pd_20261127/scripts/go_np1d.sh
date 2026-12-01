#!/bin/bash
# NP1D test on one node (2026-11-30, user: add prefill to verify the prefill-bound verdict). Stack = r24 slot A (SPF + HiCache 1.5 + P3,
# P EP2 a8w4, P chunk 16,384 per DP rank), c640 (same client load as one r24 P2D2 slot), decode unchanged (one TP2 DPA2 on GPUs 6,7).
# Runs PD_NP in $NPS order (default "3 2"), each a fresh bring-up. Tags s15-<node>-<np>p1d. Usage: go_np1d.sh <job> <node_tag> [conc]
JOB=${1:?}; NODE=${2:?}; CONC=${3:-640}; N=/shared_nfs/yihou/dsv41_vllm_pd_20261119; S=$N/ws/scripts/sgl; C=$N/runs/chain
LT=/mnt/m2m_nobackup/yihou/dsv41_sgl/triton_cache; M=/mnt/m2m_nobackup/yihou/dsv41_llying_repro/models/DeepSeek-V4.1-Flash
IMG=lmsysorg/sglang-rocm:v0.5.23-rocm10-mi35x-20261111
OV3="$N/overlays/p3_fp8/deepseek_v4_backend_hip_radix.py:/sgl-workspace/sglang/python/sglang/srt/layers/attention/deepseek_v4_backend_hip_radix.py"
mkdir -p /mnt/m2m_nobackup/yihou/dsv41_sgl "$LT"
bash $N/llying_repro/w/scripts/stage_model.sh > $C/stage-$NODE.log 2>&1 &
docker image inspect $IMG > /dev/null 2>&1 || docker pull $IMG > $C/pull-$NODE.log 2>&1
wait; [ -f "$M/.complete" ] || { echo "$(date -u +%FT%TZ) go_np1d: model not staged"; exit 1; }
[ -d $N/triton_cache_warm ] && cp -an $N/triton_cache_warm/. "$LT/"
for NP in ${NPS:-3 2}; do
  T=s15-$NODE-${NP}p1d; R=$N/runs/$T; mkdir -p "$R"; echo "$(date -u +%FT%TZ) go_np1d: $T"
  ( for i in $(seq 1 480); do docker ps --format '{{.Names}}' | grep -qx "yihou-dsv41-$T-d0" && break; sleep 5; done
    while docker ps --format '{{.Names}}' | grep -qx "yihou-dsv41-$T-d0"; do t=$(date -u +%s)
      for p in 6100 6300 6500 6200; do curl -s -m 5 http://127.0.0.1:$p/metrics 2>/dev/null | grep -E '^sglang:(num_[a-z_]+reqs|per_stage_req_latency_seconds|queue_time_seconds|kv_transfer_[a-z_]+|token_usage|cache_hit|gen_throughput|hicache|prompt_tokens_total|cached_tokens_total|prealloc|pending_prealloc)' | sed "s/^/$t $p /" >> "$R/stages.txt"; done
      sleep 15; done ) > /dev/null 2>&1 &
  PD_NP=$NP PD_VOLS="$OV3" PD_TRITON_CACHE=$LT PD_GEM=1 PD_BOUNDED_REPLAY=1 PD_PIDHOST=0 PD_PID_OFFSET_p1=15000 PD_PID_OFFSET_p2=45000 \
  PD_PID_OFFSET_d0=30000 PD_MODE=fast PD_XFER=mooncake PD_IB=${IB:-ionic_2} PD_MC_DISABLE_HIP=1 SPUR_JOB_ID=$JOB PD_POINTS=$CONC PD_MR_P=512 \
  PD_P_ENV="SGLANG_DSV4_P3_FP8_SPARSE_PREFILL=1" PD_D_ENV="SGLANG_TRITON_LOAD_WARNING_THRESHOLD_GB=1000" \
  PD_P_EXTRA="--mem-fraction-static 0.85 --swa-prefix-tails 2048 --chunked-prefill-size 32768 --enable-hierarchical-cache --hicache-ratio 1.5" \
  PD_D_EXTRA="--mem-fraction-static 0.85 --swa-prefix-tails 0" bash $S/s3_pd_np1d.sh "$T" "$CONC"
  wait
done
echo "$(date -u +%FT%TZ) go_np1d: done"
