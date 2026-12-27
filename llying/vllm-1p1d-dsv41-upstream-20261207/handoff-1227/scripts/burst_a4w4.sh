#!/usr/bin/env bash
# Burst job (12-04): decode a4w4 (option B) unit test + a4w4 row sweep, vs k33's a8w4 table, on the first two GPUs.
source /shared_nfs/liyingli/vllm-pd-dpsk/w-up/scripts/env.sh
mapfile -t g < <(tr ',' '\n' <<<"${ROCR_VISIBLE_DEVICES:-${CUDA_VISIBLE_DEVICES:-}}" | grep -E '^[0-7]$' | sort -n)
echo "$(ts) burst_a4w4 on $(hostname -s) GPUs ${g[*]}"
docker image inspect "$IMAGE" > /dev/null 2>&1 || { echo "-- loading $IMAGE_TAR"; timeout 1800 docker load -i "$IMAGE_TAR" 2>&1 | tail -3; }
n=${1:-da4w4-1}
GPUS="${g[0]},${g[1]}" bash $W/scripts/d_a4w4_dispatch_test.sh "$n" AITER_CONFIG_FMOE=$W/tune/dmoe/map4096to2048/tuned_fmoe.csv
echo "$(ts) $n rc=$? $(grep -E 'RESULT (bucket|PASS|FAIL)' $W/logs/d-a4w4-dispatch-test/$n.log | tr '\n' ' ' | cut -c1-1500)" | tee -a $W/logs/summary.log
