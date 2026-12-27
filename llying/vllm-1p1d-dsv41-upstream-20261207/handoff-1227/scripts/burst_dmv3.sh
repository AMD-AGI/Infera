#!/usr/bin/env bash
# Burst job (12-04): decode MoE whole-row (other bucket) sweep dmv3 on 4 GPUs, then build + verify the decode-only aiter
# table that maps the 4096 (and 8192) bucket of the E384/top-6 shape to the 2048-bucket row (k33).
source /shared_nfs/liyingli/vllm-pd-dpsk/w-up/scripts/env.sh
mapfile -t g < <(tr ',' '\n' <<<"${ROCR_VISIBLE_DEVICES:-${CUDA_VISIBLE_DEVICES:-}}" | grep -E '^[0-7]$' | sort -n)
echo "$(ts) burst_dmv3 on $(hostname -s) GPUs ${g[*]}"
docker image inspect "$IMAGE" > /dev/null 2>&1 || { echo "-- loading $IMAGE_TAR"; timeout 1800 docker load -i "$IMAGE_TAR" 2>&1 | tail -3; }
GPUS="$(IFS=,; echo "${g[*]}")" TOKENS=2048,2070,2304,2560,3072,3584 bash $W/scripts/d_moe_variant_bench.sh dmv3 --kinds trow; echo "$(ts) dmv3 rc=$?" | tee -a $W/logs/summary.log
GPU=${g[0]} bash $W/scripts/make_dmoe_csv.sh map4096to2048 --map 4096=2048; echo "$(ts) make_dmoe_csv map4096to2048 rc=$? $(grep RESULT $W/tune/dmoe/map4096to2048/make.log | tail -1)" | tee -a $W/logs/summary.log
GPU=${g[0]} bash $W/scripts/make_dmoe_csv.sh map4096_8192to2048 --map 4096=2048,8192=2048; echo "$(ts) make_dmoe_csv map4096_8192to2048 rc=$? $(grep RESULT $W/tune/dmoe/map4096_8192to2048/make.log | tail -1)" | tee -a $W/logs/summary.log
