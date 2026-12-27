#!/usr/bin/env bash
# Burst job (12-04): decode unit tests / microbenchmarks that need no model weights, on this job's 4 GPUs.
#  1) d_aiter_ag_test (2 GPUs): aiter IPC all-gather inside FULL graphs vs PyNccl, bit-exact + timing.
#  2) d_moe_variant_bench (4 GPUs): decode MoE GEMM1/GEMM2 variant search.
source /shared_nfs/liyingli/vllm-pd-dpsk/w-up/scripts/env.sh
mapfile -t g < <(tr ',' '\n' <<<"${ROCR_VISIBLE_DEVICES:-${CUDA_VISIBLE_DEVICES:-}}" | grep -E '^[0-7]$' | sort -n)
echo "$(ts) burst_dtests on $(hostname -s) GPUs ${g[*]}"
docker image inspect "$IMAGE" > /dev/null 2>&1 || { echo "-- loading $IMAGE_TAR"; timeout 1800 docker load -i "$IMAGE_TAR" 2>&1 | tail -3; docker images | head -5; }
GPUS="${g[0]},${g[1]}" bash $W/scripts/d_aiter_ag_test.sh aag2; echo "$(ts) aag2 rc=$? $(tail -1 $W/logs/d-aiter-ag-test/aag2.log)" | tee -a $W/logs/summary.log
GPUS="$(IFS=,; echo "${g[*]}")" bash $W/scripts/d_moe_variant_bench.sh dmv1; echo "$(ts) dmv1 rc=$?" | tee -a $W/logs/summary.log
