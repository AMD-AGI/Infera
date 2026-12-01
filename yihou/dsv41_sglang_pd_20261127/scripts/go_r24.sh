#!/bin/bash
# Round 24 (2026-11-30): P2D2 c640 same-time A/B, P chunk 32,768 (16,384 per DP rank = vLLM). A (slot 0) = current stack SPF + HiCache
# 1.5 + P3, P EP2 a8w4 with shared-experts fusion (as before). B (slot 1) = same + P MoE aligned to vLLM: --expert-parallel-size 1
# (MoE-TP2), --disable-shared-experts-fusion (key E=384 topk 6 -> tuned flydsl_mxmoe_g1_a4w4_128x256x256_xcd2, verified in-process
# 2026-11-30 n04-29), a4w4 (SGLANG_USE_AITER_MOE_GU_ITLV=0). ACC=1 (GSM8K, numerics change), PROF=1 (P trace in the profiling phase).
N=/shared_nfs/yihou/dsv41_vllm_pd_20261119
OV3="$N/overlays/p3_fp8/deepseek_v4_backend_hip_radix.py:/sgl-workspace/sglang/python/sglang/srt/layers/attention/deepseek_v4_backend_hip_radix.py"
PROF=1 ACC=1 SEF_B=--disable-shared-experts-fusion bash $N/runs/chain/go_p2d2r.sh ${1:?} ${2:?} 640 \
  base "" "SGLANG_DSV4_P3_FP8_SPARSE_PREFILL=1" "$OV3" \
  moevl "--expert-parallel-size 1" "SGLANG_DSV4_P3_FP8_SPARSE_PREFILL=1 SGLANG_USE_AITER_MOE_GU_ITLV=0" "$OV3"
