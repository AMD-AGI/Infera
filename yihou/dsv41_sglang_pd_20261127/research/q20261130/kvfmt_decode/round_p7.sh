#!/bin/bash
# P7 decode in-process points (n04-29). Usage: [CONTAINER=..] [PRESET=..] [P7_EXTRA_ENV=".."] round_p7.sh NAME p7|v4 [tool2 decode args...]
# p7 = SGLANG_DSV4_VLLM_KV_LAYOUT=1 (uniform 512-B e4m3 pools, vendored _sparse_mla_fp8 reads in place, graphs);
# v4 = same container/overlay without it (upstream V4 decode path). Prefill-only P3/P4/P5 env set in both arms.
# Results: /data/yihou/moefix_20261130/kvfmt_decode/work/iterations/NAME. Deletes nothing.
B=/data/yihou/moefix_20261130; K=$B/kvfmt_decode; cd $B/kit; export WORK_DIR=$K/work
N=$1 ARM=$2; shift 2
E5="SGLANG_USE_AITER_MOE_GU_ITLV=0 SGLANG_DSV4_P3_FP8_SPARSE_PREFILL=1 SGLANG_DSV4_P4_VLLM_SPARSE_PREFILL=1 SGLANG_DSV4_P5_FUSED=1"
case $ARM in
  p7) E="$E5 SGLANG_DSV4_VLLM_KV_LAYOUT=1 ${P7_EXTRA_ENV:-}";;
  v4) E="$E5 ${P7_EXTRA_ENV:-}";;
  *) echo "arm p7|v4"; exit 2;;
esac
CONTAINER=${CONTAINER:-yihou-inproc-kvfmt-p7a} ARGS_FILES="${PRESET:-sglang_inproc/presets/dsv41_p2_tp2_dpa2_ep2.args}" EXTRA_ENV="$E" \
  bash sglang_inproc/tool2_perop/scripts/run_t2.sh "$N" decode --kv-cache-dtype fp8_e4m3 "$@" > $K/r_$N.log 2>&1
rc=$?
echo "$(date -u +%FT%TZ) $N $ARM rc=$rc ${CONTAINER:-yihou-inproc-kvfmt-p7a} ${PRESET:-ep2} $*" >> $K/round_p7.status
exit $rc
