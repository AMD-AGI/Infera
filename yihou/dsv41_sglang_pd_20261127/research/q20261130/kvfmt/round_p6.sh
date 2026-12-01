#!/bin/bash
# P6 (vLLM fp8_e4m3 KV format) in-process points, n04-29 GPUs 2,3 via yihou-inproc-kvfmt-a (P6 overlay mounted ro;
# every P6 hunk is gated on SGLANG_DSV4_VLLM_KV_LAYOUT=1, so the same container without it is the P5 control).
# Usage: round_p6.sh NAME p6|p5 [tool2 prefill args...]   (deletes nothing)
B=/data/yihou/moefix_20261130; cd $B/kit; export WORK_DIR=$B/work
N=$1 ARM=$2; shift 2
E5="SGLANG_USE_AITER_MOE_GU_ITLV=0 SGLANG_DSV4_P3_FP8_SPARSE_PREFILL=1 SGLANG_DSV4_P4_VLLM_SPARSE_PREFILL=1 SGLANG_DSV4_P5_FUSED=1"
X=()
case $ARM in
  p6) E="$E5 SGLANG_DSV4_VLLM_KV_LAYOUT=1 ${P6_EXTRA_ENV:-}"; X=(--kv-cache-dtype fp8_e4m3);;
  p5) E="$E5 ${P6_EXTRA_ENV:-}";;
  *) echo "arm p6|p5"; exit 2;;
esac
CONTAINER=${CONTAINER:-yihou-inproc-kvfmt-a} ARGS_FILES=sglang_inproc/presets/dsv41_p2_tp2_dpa2_ep1_nofuse.args EXTRA_ENV="$E" \
  bash sglang_inproc/tool2_perop/scripts/run_t2.sh "$N" prefill "${X[@]}" "$@" > $B/kvfmt/r_$N.log 2>&1
rc=$?
echo "$(date -u +%FT%TZ) $N $ARM rc=$rc $*" >> $B/kvfmt/round_p6.status
exit $rc
