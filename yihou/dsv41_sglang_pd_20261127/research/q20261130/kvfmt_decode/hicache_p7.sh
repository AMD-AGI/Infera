#!/bin/bash
# HiCache alignment probe (P-like engine: TP2 DPA2 EP1 nofuse, --enable-hierarchical-cache --hicache-ratio 1.5,
# small device pool so the second prompt set evicts the first and the re-send loads it back from host).
# Usage: CONTAINER=.. hicache_p7.sh NAME p7|v4 [extra server flags...]  -> /kvfmt_decode/hicache/NAME/result.json
# SGLANG_P7_HICACHE_LOG=1: overlay memory_pool_host.py logs every paged host-pool backup/load with its alignment.
N=$1 ARM=$2; shift 2
K=/data/yihou/moefix_20261130/kvfmt_decode; B=/data/yihou/moefix_20261130
C=${CONTAINER:-yihou-inproc-kvfmt-p7b}
E=(-e SGLANG_P7_HICACHE_LOG=1 -e SGLANG_USE_AITER_MOE_GU_ITLV=0 -e SGLANG_DSV4_P3_FP8_SPARSE_PREFILL=1 -e SGLANG_DSV4_P4_VLLM_SPARSE_PREFILL=1 -e SGLANG_DSV4_P5_FUSED=1)
[ "$ARM" = p7 ] && E+=(-e SGLANG_DSV4_VLLM_KV_LAYOUT=1)
mapfile -t A < <(tr ' ' '\n' < $B/kit/sglang_inproc/presets/dsv41_p2_tp2_dpa2_ep1_nofuse.args | grep -v '^$')
docker exec "${E[@]}" -w /kvfmt_decode "$C" python3 /kvfmt_decode/hicache_probe_p7.py \
  --model-path /models/DeepSeek-V4.1-Flash "${A[@]}" --kv-cache-dtype fp8_e4m3 --mem-fraction-static 0.80 --disable-cuda-graph \
  --enable-hierarchical-cache --hicache-ratio 1.5 "$@" --result-dir /kvfmt_decode/hicache/$N > $K/r_hicache_$N.log 2>&1
echo "$(date -u +%FT%TZ) hicache $N $ARM rc=$? $C $*" >> $K/round_p7.status
