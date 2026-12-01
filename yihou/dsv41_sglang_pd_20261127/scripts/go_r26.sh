#!/bin/bash
# Round 26 (2026-11-30): P2D2 c640 same-time A/B on the r24 winner stack (B of r24: SPF + HiCache 1.5 + P3, P EP1 + no shared-expert
# fusion + a4w4; 114,797 vs 110,499). A = that stack, default router. B = same + router cache_aware without the load-imbalance fallback
# and a larger tree (--balance-abs-threshold 100000 --balance-rel-threshold 1000 --max-tree-size 1073741824): targets the rank-switch
# misses (q6: 7.7% of turns, 60% of computed tokens). PD_HEALTH_TRIES 720. Usage: go_r26.sh <job> <node_tag>
N=/shared_nfs/yihou/dsv41_vllm_pd_20261119
OV3="$N/overlays/p3_fp8/deepseek_v4_backend_hip_radix.py:/sgl-workspace/sglang/python/sglang/srt/layers/attention/deepseek_v4_backend_hip_radix.py"
ENV="SGLANG_DSV4_P3_FP8_SPARSE_PREFILL=1 SGLANG_USE_AITER_MOE_GU_ITLV=0"
PD_HEALTH_TRIES=720 PROF=1 ACC=0 SEF_A=--disable-shared-experts-fusion SEF_B=--disable-shared-experts-fusion \
RX_B="--balance-abs-threshold 100000 --balance-rel-threshold 1000 --max-tree-size 1073741824" \
  bash $N/runs/chain/go_p2d2r.sh ${1:?} ${2:?} 640 \
  vlmoe "--expert-parallel-size 1" "$ENV" "$OV3" \
  rtsticky "--expert-parallel-size 1" "$ENV" "$OV3"
