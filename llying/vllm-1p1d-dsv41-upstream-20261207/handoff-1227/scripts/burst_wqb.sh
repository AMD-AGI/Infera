#!/usr/bin/env bash
# Burst job (12-05): p_wqb_fuse unit test (wq_b GEMM writes fp8 q with RoPE in the epilogue) on the first GPU.
source /shared_nfs/liyingli/vllm-pd-dpsk/w-up/scripts/env.sh
mapfile -t g < <(tr ',' '\n' <<<"${ROCR_VISIBLE_DEVICES:-${CUDA_VISIBLE_DEVICES:-}}" | grep -E '^[0-7]$' | sort -n)
docker image inspect "$IMAGE" > /dev/null 2>&1 || { echo "-- loading $IMAGE_TAR"; timeout 1800 docker load -i "$IMAGE_TAR" 2>&1 | tail -3; }
n=${1:-wqb1}
GPUS=${g[0]} bash $W/scripts/p_wqb_fuse_test.sh "$n" WEIGHTS=real; echo "$(ts) $n rc=$? $(grep -E 'RESULT' $W/logs/p-wqb-fuse/$n.log 2>/dev/null | tail -4 | tr '\n' ' ' | cut -c1-1200)" | tee -a $W/logs/summary.log
