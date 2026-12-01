#!/bin/bash
# P4 correctness check on real model inputs (2026-11-30 07:30Z): single slot (slot 1, GPUs 4-7, router 8100), r24-B P stack + P4 overlay
# (vendored vLLM sparse-MLA kernel), PD_NO_POINT=1: bring up, GSM8K-200 via the router, then stop by name. Usage: go_p4acc.sh <job> <node_tag>
JOB=${1:?}; NODE=${2:?}; N=/shared_nfs/yihou/dsv41_vllm_pd_20261119; S=$N/ws/scripts/sgl
LT=/mnt/m2m_nobackup/yihou/dsv41_sgl/triton_cache; T=s14-$NODE-p4acc-p2d2; R=$N/runs/$T; mkdir -p "$R"
D=/sgl-workspace/sglang/python/sglang/srt/layers/attention
OV3="$N/overlays/p4_vllm_smla/deepseek_v4_backend_hip_radix.py:$D/deepseek_v4_backend_hip_radix.py $N/overlays/p4_vllm_smla/p4_vsmla:$D/p4_vsmla"
( for i in $(seq 1 720); do docker ps --format '{{.Names}}' | grep -qx "yihou-dsv41-$T-d0" && break; sleep 5; done
  while docker ps --format '{{.Names}}' | grep -qx "yihou-dsv41-$T-d0"; do t=$(date -u +%s)
    for p in 6300 6400; do curl -s -m 5 http://127.0.0.1:$p/metrics 2>/dev/null | grep -E '^sglang:(num_[a-z_]+reqs|per_stage_req_latency_seconds|queue_time_seconds|kv_transfer_[a-z_]+|token_usage|cache_hit|gen_throughput|hicache|prompt_tokens_total|cached_tokens_total|prealloc|pending_prealloc)' | sed "s/^/$t $p /" >> "$R/stages.txt"; done
    sleep 15; done ) > /dev/null 2>&1 &
PD_NO_POINT=1 PD_HEALTH_TRIES=720 PD_P_SEF="--disable-shared-experts-fusion" PD_RT_EXTRA="" PD_SLOT=1 PD_VOLS="$OV3" PD_TRITON_CACHE=$LT PD_GEM=1 PD_BOUNDED_REPLAY=1 PD_PIDHOST=0 \
PD_PID_OFFSET_p0=60000 PD_PID_OFFSET_d0=90000 PD_STAGGER=0 PD_MODE=fast PD_XFER=mooncake PD_IB=ionic_6 PD_MC_DISABLE_HIP=1 SPUR_JOB_ID=$JOB \
PD_POINTS=640 PD_MR_P=512 PD_P_ENV="SGLANG_DSV4_P3_FP8_SPARSE_PREFILL=1 SGLANG_USE_AITER_MOE_GU_ITLV=0 SGLANG_DSV4_P4_VLLM_SPARSE_PREFILL=1" PD_D_ENV="SGLANG_TRITON_LOAD_WARNING_THRESHOLD_GB=1000" \
PD_P_EXTRA="--mem-fraction-static 0.85 --swa-prefix-tails 2048 --chunked-prefill-size 32768 --expert-parallel-size 1 --enable-hierarchical-cache --hicache-ratio 1.5" \
PD_D_EXTRA="--mem-fraction-static 0.85 --swa-prefix-tails 0" bash $S/s3_pd_p2d2r.sh "$T" 640
IMG=lmsysorg/sglang-rocm:v0.5.23-rocm10-mi35x-20261111
docker run --rm --network host -v $N/acc:/acc -v $N/llying_repro/w/data/gsm8k_test.jsonl:/data/gsm8k_test.jsonl:ro -v $R:/out $IMG \
  python3 /acc/gsm8k_acc.py --data /data/gsm8k_test.jsonl --url http://127.0.0.1:8100 --n 200 --par 16 --out /out/acc_gsm8k_v2.json > $R/acc_gsm8k_v2.log 2>&1
echo "$(date -u +%FT%TZ) go_p4acc: acc $(tail -1 $R/acc_gsm8k_v2.log)"
grep -ac "P4 fallback\|falls back to P3" $R/p0/server.log
for c in rt d0 p0; do docker stop -t 30 yihou-dsv41-$T-$c > /dev/null 2>&1; done
echo "$(date -u +%FT%TZ) go_p4acc: done"
