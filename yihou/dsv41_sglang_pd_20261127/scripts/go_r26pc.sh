#!/bin/bash
# Round 26 (2026-11-30, revised 07:03Z): P2D2 c640 same-time A/B on the r24 winner stack (SPF + HiCache 1.5 + P3, P EP1 + no shared-expert
# fusion + a4w4). r24-B queues (profiling, per rank): P queue 185 + P bootstrap 189, D prealloc 334, D transfer 188, D running 13 -> D KV
# is held by early (bootstrap-time) allocations of requests still waiting on P. B = same + --disaggregation-decode-allocation-policy
# prefill_complete on P and D (allocate on D after P finishes, as vLLM) + P --hicache-write-policy write_back (required by the validator,
# pd_disaggregation_hook.py:209-252). PD_HEALTH_TRIES 720. Usage: go_r26.sh <job> <node_tag>
N=/shared_nfs/yihou/dsv41_vllm_pd_20261119
OV3="$N/overlays/p3_fp8/deepseek_v4_backend_hip_radix.py:/sgl-workspace/sglang/python/sglang/srt/layers/attention/deepseek_v4_backend_hip_radix.py"
ENV="SGLANG_DSV4_P3_FP8_SPARSE_PREFILL=1 SGLANG_USE_AITER_MOE_GU_ITLV=0"
PC="--disaggregation-decode-allocation-policy prefill_complete"
PD_HEALTH_TRIES=720 PROF=1 ACC=1 SEF_A=--disable-shared-experts-fusion SEF_B=--disable-shared-experts-fusion DX_B="$PC" \
  bash $N/runs/chain/go_p2d2r2.sh ${1:?} ${2:?} 640 \
  vlmoe "--expert-parallel-size 1" "$ENV" "$OV3" \
  pcomp "--expert-parallel-size 1 $PC --hicache-write-policy write_back" "$ENV" "$OV3"
