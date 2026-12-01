#!/bin/bash
# Round 23 (2026-11-30): P2D2 c640 same-time A/B on one node. A (slot 0) = current stack SPF + HiCache 1.5 + P3, P EP2 a8w4 MoE;
# B (slot 1) = same + P MoE-TP2 (--expert-parallel-size 1: 384 experts/rank, I 1152, gathered M 32,768 = vLLM's MoE shape key)
# + a4w4 (SGLANG_USE_AITER_MOE_GU_ITLV=0). PROF=1 (P traces), ACC=1 (GSM8K-200; a4w4 changes numerics). Usage: go_r23.sh <job> <node_tag>
N=/shared_nfs/yihou/dsv41_vllm_pd_20261119
OV3="$N/overlays/p3_fp8/deepseek_v4_backend_hip_radix.py:/sgl-workspace/sglang/python/sglang/srt/layers/attention/deepseek_v4_backend_hip_radix.py"
PROF=1 ACC=1 bash $N/runs/chain/go_p2d2.sh ${1:?} ${2:?} 640 \
  base "" "SGLANG_DSV4_P3_FP8_SPARSE_PREFILL=1" "$OV3" \
  moetp "--expert-parallel-size 1" "SGLANG_DSV4_P3_FP8_SPARSE_PREFILL=1 SGLANG_USE_AITER_MOE_GU_ITLV=0" "$OV3"
