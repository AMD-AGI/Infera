#!/usr/bin/env bash
# Burst job (12-04): d_aiter_ag unit test on the first two GPUs of this job (image loaded from the tar if missing).
source /shared_nfs/liyingli/vllm-pd-dpsk/w-up/scripts/env.sh
mapfile -t g < <(tr ',' '\n' <<<"${ROCR_VISIBLE_DEVICES:-${CUDA_VISIBLE_DEVICES:-}}" | grep -E '^[0-7]$' | sort -n)
echo "$(ts) burst_aag on $(hostname -s) GPUs ${g[*]}"
docker image inspect "$IMAGE" > /dev/null 2>&1 || { echo "-- loading $IMAGE_TAR"; timeout 1800 docker load -i "$IMAGE_TAR" 2>&1 | tail -3; }
GPUS="${g[0]},${g[1]}" bash $W/scripts/d_aiter_ag_test.sh "${1:-aag2}"; echo "$(ts) ${1:-aag2} rc=$? $(tail -1 $W/logs/d-aiter-ag-test/${1:-aag2}.log)" | tee -a $W/logs/summary.log
