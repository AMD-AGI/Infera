#!/bin/bash
# Round 25 (2026-11-30, user: raise P mem fraction early - a clean capacity-bottleneck discriminator): P2D2 c640 same-time A/B, P chunk
# 16,384 per DP rank. A (slot 0) = r24 slot A stack (SPF + HiCache 1.5 + P3, P EP2 a8w4, P mem-fraction-static 0.85).
# B (slot 1) = A + P --mem-fraction-static 0.90 (only change). r24 runtime VRAM on P GPUs ~286 of 309 GB (rocm-smi, 05:56Z).
N=/shared_nfs/yihou/dsv41_vllm_pd_20261119
OV3="$N/overlays/p3_fp8/deepseek_v4_backend_hip_radix.py:/sgl-workspace/sglang/python/sglang/srt/layers/attention/deepseek_v4_backend_hip_radix.py"
PROF=0 ACC=0 bash $N/runs/chain/go_p2d2r.sh ${1:?} ${2:?} 640 \
  base "" "SGLANG_DSV4_P3_FP8_SPARSE_PREFILL=1" "$OV3" \
  pmf90 "--mem-fraction-static 0.90" "SGLANG_DSV4_P3_FP8_SPARSE_PREFILL=1" "$OV3"
