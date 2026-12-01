#!/bin/bash
# P5 A/B (2026-11-30, n04-29, GPUs 0,1 via yihou-inproc-attn-p5 = P5 overlay mounted ro): SGLang in-process prefill
# 16,384/rank, same config as s_ep1_a4w4_nofuse_p4_p16k (round_p4.sh). Arms: P5 (P4 env + SGLANG_DSV4_P5_FUSED=1) and a
# same-container P4 control (P5 env unset -> the model never asks for the fused epilogue -> P4 behaviour).
B=/data/yihou/moefix_20261130; cd $B/kit; export WORK_DIR=$B/work
S=$B/attn_p5/round_p5.status
E4="SGLANG_USE_AITER_MOE_GU_ITLV=0 SGLANG_DSV4_P3_FP8_SPARSE_PREFILL=1 SGLANG_DSV4_P4_VLLM_SPARSE_PREFILL=1"
E5="$E4 SGLANG_DSV4_P5_FUSED=1"
A=sglang_inproc/presets/dsv41_p2_tp2_dpa2_ep1_nofuse.args
run() { # name env extra-args...
  local n=$1 e=$2; shift 2
  CONTAINER=yihou-inproc-attn-p5 ARGS_FILES=$A EXTRA_ENV="$e" \
    bash sglang_inproc/tool2_perop/scripts/run_t2.sh "$n" prefill --ISL 16384 "$@" > $B/attn_p5/r_$n.log 2>&1
  echo "$(date -u +%FT%TZ) $n rc=$?" >> $S
}
run s_ep1_a4w4_nofuse_p5_p16k "$E5" --reps 10
run s_p5_trace_p16k "$E5" --reps 3 --trace
run s_ep1_a4w4_nofuse_p4ctl_p5ctr_p16k "$E4" --reps 10
run s_ep1_a4w4_nofuse_p5_p16k_r2 "$E5" --reps 10
echo "$(date -u +%FT%TZ) DONE" >> $S
