#!/bin/bash
# Round 29 (2026-11-30): D KV capacity in P2D2 (r27: 3P1D moved the bottleneck to D, KV 1.00; r26pc D mem 0.90 OOM'd at startup with the
# current D graph). Same-time A/B c640 on the r24-B stack (P3, P EP1 + no shared-expert fusion + a4w4). A = stack. B = stack + D without
# --enable-dp-lm-head + D --cuda-graph-max-bs-decode 256 (was 320) + D --mem-fraction-static 0.88 (KB decode-mem-fraction: fund mem with a
# smaller graph and no dp-lm-head). HEALTH 720, PROF=0, ACC=0. Usage: go_r29.sh <job> <node_tag>
N=/shared_nfs/yihou/dsv41_vllm_pd_20261119
OV3="$N/overlays/p3_fp8/deepseek_v4_backend_hip_radix.py:/sgl-workspace/sglang/python/sglang/srt/layers/attention/deepseek_v4_backend_hip_radix.py"
ENV="SGLANG_DSV4_P3_FP8_SPARSE_PREFILL=1 SGLANG_USE_AITER_MOE_GU_ITLV=0"
PD_HEALTH_TRIES=720 PROF=0 ACC=0 SEF_A=--disable-shared-experts-fusion SEF_B=--disable-shared-experts-fusion \
DX_B="--mem-fraction-static 0.88" DENV_B="PD_D_NO_DPLMHEAD=1 PD_GBS_D=256" \
  bash $N/runs/chain/go_p2d2r3.sh ${1:?} ${2:?} 640 \
  vlmoe "--expert-parallel-size 1" "$ENV" "$OV3" \
  dcap "--expert-parallel-size 1" "$ENV" "$OV3"
