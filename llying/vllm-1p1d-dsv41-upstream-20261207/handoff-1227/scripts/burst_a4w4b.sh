#!/usr/bin/env bash
# Burst job (12-04): build the decode a4w4 table (4096->2048, 512->256, 8->2 rows) and verify it with the a4w4 test (REF on).
source /shared_nfs/liyingli/vllm-pd-dpsk/w-up/scripts/env.sh
mapfile -t g < <(tr ',' '\n' <<<"${ROCR_VISIBLE_DEVICES:-${CUDA_VISIBLE_DEVICES:-}}" | grep -E '^[0-7]$' | sort -n)
echo "$(ts) burst_a4w4b on $(hostname -s) GPUs ${g[*]}"
docker image inspect "$IMAGE" > /dev/null 2>&1 || { echo "-- loading $IMAGE_TAR"; timeout 1800 docker load -i "$IMAGE_TAR" 2>&1 | tail -3; }
DMOE_MAP=${DMOE_MAP:-4096=2048,512=256,8=2}; tag=${TAG:-a4map4096to2048s}
GPU=${g[0]} bash $W/scripts/make_dmoe_csv.sh $tag --act fp4 --map $DMOE_MAP
echo "$(ts) make_dmoe_csv $tag rc=$? $(grep RESULT $W/tune/dmoe/$tag/make.log | tail -1)" | tee -a $W/logs/summary.log
GPUS="${g[0]},${g[1]}" bash $W/scripts/d_a4w4_dispatch_test.sh da4w4-2 AITER_CONFIG_FMOE=$W/tune/dmoe/$tag/tuned_fmoe.csv \
    REF=1 SWEEP=0 MS=1024,2048,2070,2560,3072 MS_NUM=1024,2070,2560 SMALL=2,4,6,8,12,16,32,48,64,128,256,384,512
echo "$(ts) da4w4-2 rc=$? $(grep -E 'RESULT (PASS|FAIL)' $W/logs/d-a4w4-dispatch-test/da4w4-2.log | tail -1)" | tee -a $W/logs/summary.log
