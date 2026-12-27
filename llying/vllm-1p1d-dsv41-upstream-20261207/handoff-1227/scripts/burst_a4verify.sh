#!/usr/bin/env bash
# Burst job (12-04): verify-only of the decode a4w4 table a4map4096to2048s (fixed --act fp4 probe).
source /shared_nfs/liyingli/vllm-pd-dpsk/w-up/scripts/env.sh
mapfile -t g < <(tr ',' '\n' <<<"${ROCR_VISIBLE_DEVICES:-${CUDA_VISIBLE_DEVICES:-}}" | grep -E '^[0-7]$' | sort -n)
docker image inspect "$IMAGE" > /dev/null 2>&1 || { echo "-- loading $IMAGE_TAR"; timeout 1800 docker load -i "$IMAGE_TAR" 2>&1 | tail -3; }
GPU=${g[0]} bash $W/scripts/make_dmoe_csv.sh a4map4096to2048s --act fp4 --map 4096=2048,512=256,8=2 --verify-only $W/tune/dmoe/a4map4096to2048s/tuned_fmoe.csv
echo "$(ts) a4verify rc=$? $(grep RESULT $W/tune/dmoe/a4map4096to2048s/make.log | tail -1)" | tee -a $W/logs/summary.log
