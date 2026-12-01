#!/bin/bash
# P4 A/B (2026-11-30, n04-29, GPUs 0,1 via yihou-inproc-attn-sgl): SGLang in-process prefill 16,384/rank with the P4 overlay
# (vLLM gfx950 fp8 sparse MLA, vendored) = same config as s_ep1_a4w4_nofuse_p3_p16k (round4_p3.sh) + SGLANG_DSV4_P4_VLLM_SPARSE_PREFILL=1.
B=/data/yihou/moefix_20261130; cd $B/kit; export WORK_DIR=$B/work
E="SGLANG_USE_AITER_MOE_GU_ITLV=0 SGLANG_DSV4_P3_FP8_SPARSE_PREFILL=1 SGLANG_DSV4_P4_VLLM_SPARSE_PREFILL=1"
CONTAINER=yihou-inproc-attn-sgl ARGS_FILES=sglang_inproc/presets/dsv41_p2_tp2_dpa2_ep1_nofuse.args EXTRA_ENV="$E" \
  bash sglang_inproc/tool2_perop/scripts/run_t2.sh s_ep1_a4w4_nofuse_p4_p16k prefill --ISL 16384 --reps 10 > $B/attn/r_p4.log 2>&1
echo "$(date -u +%FT%TZ) p4 reps10 rc=$?" >> $B/attn/round_p4.status
CONTAINER=yihou-inproc-attn-sgl ARGS_FILES=sglang_inproc/presets/dsv41_p2_tp2_dpa2_ep1_nofuse.args EXTRA_ENV="$E" \
  bash sglang_inproc/tool2_perop/scripts/run_t2.sh s_p4_trace_p16k prefill --ISL 16384 --reps 3 --trace > $B/attn/r_p4_trace.log 2>&1
echo "$(date -u +%FT%TZ) p4 trace rc=$? DONE" >> $B/attn/round_p4.status
