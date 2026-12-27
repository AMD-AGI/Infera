#!/usr/bin/env bash
# Burst job (12-04): decode MoE GEMM variant benchmark v2 on this job's 4 GPUs (image loaded from the tar if missing).
source /shared_nfs/liyingli/vllm-pd-dpsk/w-up/scripts/env.sh
mapfile -t g < <(tr ',' '\n' <<<"${ROCR_VISIBLE_DEVICES:-${CUDA_VISIBLE_DEVICES:-}}" | grep -E '^[0-7]$' | sort -n)
echo "$(ts) burst_dmv on $(hostname -s) GPUs ${g[*]}"
docker image inspect "$IMAGE" > /dev/null 2>&1 || { echo "-- loading $IMAGE_TAR"; timeout 1800 docker load -i "$IMAGE_TAR" 2>&1 | tail -3; }
GPUS="$(IFS=,; echo "${g[*]}")" TOKENS=${TOKENS:-1536,2048,2070,2560,3072} bash $W/scripts/d_moe_variant_bench.sh "${1:-dmv2}"; echo "$(ts) ${1:-dmv2} rc=$?" | tee -a $W/logs/summary.log
