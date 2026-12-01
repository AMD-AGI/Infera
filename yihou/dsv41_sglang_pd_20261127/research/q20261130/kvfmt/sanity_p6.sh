#!/bin/bash
# P6 model-level sanity (no GSM8K): 3 deterministic prompts + 1 needle (~5k tokens: OPUS prefill path) via the
# in-process sglang.Engine (infer_engine.py generate, greedy, 64 new tokens, eager decode), P5 control vs P6.
# Usage: sanity_p6.sh NAME p6|p5   (deletes nothing; result -> /kvfmt/sanity/NAME/result.json)
N=$1 ARM=$2
B=/data/yihou/moefix_20261130
E=(-e SGLANG_USE_AITER_MOE_GU_ITLV=0 -e SGLANG_DSV4_P3_FP8_SPARSE_PREFILL=1 -e SGLANG_DSV4_P4_VLLM_SPARSE_PREFILL=1 -e SGLANG_DSV4_P5_FUSED=1)
X=()
[ "$ARM" = p6 ] && { E+=(-e SGLANG_DSV4_VLLM_KV_LAYOUT=1); X=(--kv-cache-dtype fp8_e4m3); }
mapfile -t A < <(tr ' ' '\n' < $B/kit/sglang_inproc/presets/dsv41_p2_tp2_dpa2_ep1_nofuse.args | grep -v '^$')
docker exec "${E[@]}" -w /kit/sglang_inproc/bench yihou-inproc-kvfmt-a python3 infer_engine.py \
  --model-path /models/DeepSeek-V4.1-Flash "${A[@]}" "${X[@]}" --disable-cuda-graph --mem-fraction-static 0.80 \
  generate --chat --prompt-file /kvfmt/sanity_prompts.txt --max-new-tokens 64 --result-dir /kvfmt/sanity/$N \
  > $B/kvfmt/r_sanity_$N.log 2>&1
echo "$(date -u +%FT%TZ) sanity $N $ARM rc=$?" >> $B/kvfmt/round_p6.status
