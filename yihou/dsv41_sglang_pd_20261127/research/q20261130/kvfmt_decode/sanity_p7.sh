#!/bin/bash
# P7 model-level sanity (no GSM8K): P6's 3 deterministic prompts + 1 needle (~5k tokens), in-process sglang.Engine
# (infer_engine.py generate, greedy, 64 new tokens) WITH decode CUDA graphs (the P7 decode path), D preset (TP2 DPA2 EP2).
# Usage: CONTAINER=.. sanity_p7.sh NAME p7|v4 [ds]   (ds = + DSPARK block 5, real acceptance, no SIM)
# Result -> /kvfmt_decode/sanity/NAME/result.json. Deletes nothing.
N=$1 ARM=$2 DS=${3:-}
K=/data/yihou/moefix_20261130/kvfmt_decode; B=/data/yihou/moefix_20261130
C=${CONTAINER:-yihou-inproc-kvfmt-p7a}
E=(-e SGLANG_USE_AITER_MOE_GU_ITLV=0 -e SGLANG_DSV4_P3_FP8_SPARSE_PREFILL=1 -e SGLANG_DSV4_P4_VLLM_SPARSE_PREFILL=1 -e SGLANG_DSV4_P5_FUSED=1)
[ "$ARM" = p7 ] && E+=(-e SGLANG_DSV4_VLLM_KV_LAYOUT=1)
mapfile -t A < <(cat $B/kit/sglang_inproc/presets/dsv41_p2_tp2_dpa2_ep2.args | tr ' ' '\n' | grep -v '^$')
[ "$DS" = ds ] && mapfile -t -O "${#A[@]}" A < <(tr ' ' '\n' < $B/kit/sglang_inproc/presets/dsv41_dspark.args | grep -v '^$')
docker exec "${E[@]}" -w /kit/sglang_inproc/bench "$C" python3 infer_engine.py \
  --model-path /models/DeepSeek-V4.1-Flash "${A[@]}" --kv-cache-dtype fp8_e4m3 --mem-fraction-static 0.80 \
  generate --chat --prompt-file /kvfmt/sanity_prompts.txt --max-new-tokens 64 --result-dir /kvfmt_decode/sanity/$N \
  > $K/r_sanity_$N.log 2>&1
echo "$(date -u +%FT%TZ) sanity $N $ARM $DS rc=$? $C" >> $K/round_p7.status
