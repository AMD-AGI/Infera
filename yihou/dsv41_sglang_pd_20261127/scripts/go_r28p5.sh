#!/bin/bash
# Round 28 v2 (2026-11-30 08:20Z): B uses P5 (= P4 + fused inverse-RoPE/MXFP8 epilogue, overlays/p5_vllm_smla_fused, in-process TTFT 345.0) instead of P4.
# Round 28 (2026-11-30): P2D2 c640 same-time A/B, e2e of the ported vLLM prefill sparse-MLA kernel. A = r24-B stack (SPF + HiCache 1.5 +
# P3 overlay, P EP1 + no shared-expert fusion + a4w4). B = A + P4 overlay (overlays/p4_vllm_smla, md5 9d5ba336; vendored aiter 0.1.29
# Gluon _sparse_mla_fp8; env SGLANG_DSV4_P4_VLLM_SPARSE_PREFILL=1, P3 kept as fallback). In-process 16k/rank: TTFT 371.5 -> 350.1 ms,
# sparse kernel 46.8 -> 23.4 ms/forward (vLLM 21.1). ACC=1 (GSM8K, numerics), PROF=1, HEALTH 720. Usage: go_r28.sh <job> <node_tag>
N=/shared_nfs/yihou/dsv41_vllm_pd_20261119; D=/sgl-workspace/sglang/python/sglang/srt/layers/attention
OV3="$N/overlays/p3_fp8/deepseek_v4_backend_hip_radix.py:$D/deepseek_v4_backend_hip_radix.py"
OV4="$N/overlays/p5_vllm_smla_fused/deepseek_v4_backend_hip_radix.py:$D/deepseek_v4_backend_hip_radix.py $N/overlays/p5_vllm_smla_fused/p4_vsmla:$D/p4_vsmla $N/overlays/p5_vllm_smla_fused/deepseek_v4.py:/sgl-workspace/sglang/python/sglang/srt/models/deepseek_v4.py"
ENV="SGLANG_DSV4_P3_FP8_SPARSE_PREFILL=1 SGLANG_USE_AITER_MOE_GU_ITLV=0"
PD_HEALTH_TRIES=720 PROF=1 ACC=1 SEF_A=--disable-shared-experts-fusion SEF_B=--disable-shared-experts-fusion \
  bash $N/runs/chain/go_p2d2r2.sh ${1:?} ${2:?} 640 \
  vlmoe "--expert-parallel-size 1" "$ENV" "$OV3" \
  p5smla "--expert-parallel-size 1" "$ENV SGLANG_DSV4_P4_VLLM_SPARSE_PREFILL=1 SGLANG_DSV4_P5_FUSED=1" "$OV4"
