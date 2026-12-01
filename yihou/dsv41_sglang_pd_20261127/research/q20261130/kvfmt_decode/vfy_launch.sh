#!/bin/bash
# Independent check (verify.md): p7a = ABBA A/B of S1 non-spec (ISL 6,900 x CONC 256, --full-step 32) with round_p7.sh;
# p7b = graph-replay kernel trace (vfy_graph_trace.py) for P7 then V4 at the same shape. Writes only under
# /data/yihou/moefix_20261130/kvfmt_decode (vfy/, work/iterations/vfy_*, r_vfy_*.log, round_p7.status). Deletes nothing.
K=/data/yihou/moefix_20261130/kvfmt_decode; cd $K
S1="--ISL 6900 --CONC 256 --full-step 32"
bash queue_p7.sh yihou-inproc-kvfmt-p7a "vfy_d_v4_s1a v4 ep2 $S1" "vfy_d_p7_s1a p7 ep2 $S1" "vfy_d_p7_s1b p7 ep2 $S1" "vfy_d_v4_s1b v4 ep2 $S1" > vfy/qa.log 2>&1 &
E5="-e SGLANG_USE_AITER_MOE_GU_ITLV=0 -e SGLANG_DSV4_P3_FP8_SPARSE_PREFILL=1 -e SGLANG_DSV4_P4_VLLM_SPARSE_PREFILL=1 -e SGLANG_DSV4_P5_FUSED=1"
ARGS="--model-path /models/DeepSeek-V4.1-Flash --trust-remote-code --tensor-parallel-size 2 --data-parallel-size 2 --enable-dp-attention --expert-parallel-size 2 --enable-dp-lm-head --enable-dp-attention-local-control-broadcast --enforce-shared-experts-fusion --fp8-gemm-backend aiter --mem-fraction-static 0.85 --chunked-prefill-size 32768 --cuda-graph-backend-prefill disabled --enable-decoder-swa-bounded-replay --swa-prefix-tails 2048 --kv-cache-dtype fp8_e4m3 --ISL 6900 --CONC 256 --full-step 8"
(
  for arm in p7 v4; do
    L=""; [ $arm = p7 ] && L="-e SGLANG_DSV4_VLLM_KV_LAYOUT=1"
    docker exec $E5 $L -e VFY_TRACE_OUT=/kvfmt_decode/vfy/gt_${arm}_s1.json -w /kit/sglang_inproc/tool2_perop/dsv41 yihou-inproc-kvfmt-p7b \
      python3 /kvfmt_decode/vfy/vfy_graph_trace.py $ARGS --result-dir /out/iterations/vfy_gt_${arm}_s1 > vfy/gt_${arm}_s1.log 2>&1
    echo "$(date -u +%FT%TZ) vfy_gt_${arm}_s1 rc=$?" >> vfy/status
  done
) &
wait
echo "$(date -u +%FT%TZ) vfy_launch done" >> vfy/status
