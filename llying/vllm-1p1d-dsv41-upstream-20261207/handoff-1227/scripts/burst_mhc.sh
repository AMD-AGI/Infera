#!/usr/bin/env bash
# Burst job (12-05): mHC unit test / sweep (mhc_l0_mega patch + post-seam split / FlyDSL sweep) on the first GPU.
source /shared_nfs/liyingli/vllm-pd-dpsk/w-up/scripts/env.sh
mapfile -t g < <(tr ',' '\n' <<<"${ROCR_VISIBLE_DEVICES:-${CUDA_VISIBLE_DEVICES:-}}" | grep -E '^[0-7]$' | sort -n)
docker image inspect "$IMAGE" > /dev/null 2>&1 || { echo "-- loading $IMAGE_TAR"; timeout 1800 docker load -i "$IMAGE_TAR" 2>&1 | tail -3; }
n=${1:-mhc1}
GPU=${g[0]} bash $W/scripts/mhc_test.sh "$n"; echo "$(ts) $n rc=$? $(grep -E 'RESULT' $W/logs/mhc-test/$n.log 2>/dev/null | tail -4 | tr '\n' ' ' | cut -c1-1200)" | tee -a $W/logs/summary.log
