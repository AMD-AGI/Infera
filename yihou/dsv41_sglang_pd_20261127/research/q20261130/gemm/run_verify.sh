#!/bin/bash
# GEMM-tune verification (2026-11-30, n04-29 GPUs 2,3, container yihou-inproc-gemm-b = round-4 container + overlay
# mxfp8_aiter_gfx95.py). tool2 per-op prefill 16k/rank, same preset/env/P3 overlay as round 4, base vs tuned, then traces.
B=/data/yihou/moefix_20261130; G=$B/gemmtune; cd $B/kit; export WORK_DIR=$G/work
BASE_ENV="SGLANG_USE_AITER_MOE_GU_ITLV=0 SGLANG_DSV4_P3_FP8_SPARSE_PREFILL=1"
TUNED_ENV="$BASE_ENV SGLANG_ROCM_MXFP8_AITER_PRESHUFFLE_NK=32768x1280 \
AITER_CONFIG_GEMM_A8W8_BLOCKSCALE_MXSCALE_BPRESHUFFLE=/gemmtune/tables/a8w8_blockscale_mxscale_bpreshuffle_tuned_gemm.dsv41_prefill.csv \
AITER_CONFIG_GEMM_BF16=/gemmtune/tables/bf16_tuned_gemm.dsv41_router.csv"
run() { CONTAINER=yihou-inproc-gemm-b ARGS_FILES=sglang_inproc/presets/dsv41_p2_tp2_dpa2_ep1_nofuse.args EXTRA_ENV="$2" \
  bash sglang_inproc/tool2_perop/scripts/run_t2.sh "$1" prefill --ISL 16384 "${@:3}" > $G/$1.log 2>&1; echo "$(date -u +%FT%TZ) $1 rc=$?"; }
for s in ${SUFFIXES:-1}; do
  run g_base_p16k_$s "$BASE_ENV" --reps 10
  run g_tuned_p16k_$s "$TUNED_ENV" --reps 10
done
[ "${TRACE:-1}" = 1 ] && { run g_base_trace "$BASE_ENV" --reps 3 --trace; run g_tuned_trace "$TUNED_ENV" --reps 3 --trace; }
echo done
