#!/usr/bin/env bash
# Burst job (12-04): d_fp4_dispatch unit test on the first two GPUs of this job (image loaded from the tar if missing).
source /shared_nfs/liyingli/vllm-pd-dpsk/w-up/scripts/env.sh
mapfile -t g < <(tr ',' '\n' <<<"${ROCR_VISIBLE_DEVICES:-${CUDA_VISIBLE_DEVICES:-}}" | grep -E '^[0-7]$' | sort -n)
echo "$(ts) burst_aag on $(hostname -s) GPUs ${g[*]}"
docker image inspect "$IMAGE" > /dev/null 2>&1 || { echo "-- loading $IMAGE_TAR"; timeout 1800 docker load -i "$IMAGE_TAR" 2>&1 | tail -3; }
GPUS="${g[0]},${g[1]}" bash $W/scripts/d_fp4_dispatch_test.sh "${1:-fp4d1}"; echo "$(ts) ${1:-fp4d1} rc=$? $(grep RESULT $W/logs/d-fp4-dispatch-test/${1:-fp4d1}.log | tail -3 | tr "\n" " ")" | tee -a $W/logs/summary.log
