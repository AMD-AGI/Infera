#!/bin/bash
# Slow-tail repro (2026-11-30 10:55Z, n04-29 GPUs 4,5): SGLang in-process prefill of ONE ~300k-token uncached prompt
# (r30e v3-228 P0 stuck requests: #pending-token 299,270, #cached-token 0, 79 tok/s in serving) with the serving P5 config
# (EP1 + no shared-experts fusion + a4w4 + P5 overlay), chunk 16,384/rank, per-chunk timing + --trace kernel tables.
# Question: does per-chunk time blow up with prefix length outside serving (no HiCache, no router, no PD)? Deletes nothing.
B=/data/yihou/moefix_20261130; cd $B/kit; export WORK_DIR=$B/work; S=$B/slowtail/round_long.status; mkdir -p $B/slowtail
P5=$B/attn_p5/p5_vllm_smla_fused; D=/sgl-workspace/sglang/python/sglang/srt
EXTRA_MOUNTS="$P5/deepseek_v4.py:$D/models/deepseek_v4.py:ro $P5/deepseek_v4_backend_hip_radix.py:$D/layers/attention/deepseek_v4_backend_hip_radix.py:ro $P5/p4_vsmla:$D/layers/attention/p4_vsmla:ro" \
  MODEL_DIR=$B/models/DeepSeek-V4.1-Flash KIT_DIR=$B/kit CONTAINER=yihou-inproc-long-p5 CACHE_DIR=$B/cache_sgl GPUS=4,5 \
  bash sglang_inproc/scripts/create_container.sh > $B/slowtail/create.log 2>&1
echo "$(date -u +%FT%TZ) container rc=$?" >> $S
E5="SGLANG_USE_AITER_MOE_GU_ITLV=0 SGLANG_DSV4_P3_FP8_SPARSE_PREFILL=1 SGLANG_DSV4_P4_VLLM_SPARSE_PREFILL=1 SGLANG_DSV4_P5_FUSED=1"
CONTAINER=yihou-inproc-long-p5 ARGS_FILES=sglang_inproc/presets/dsv41_p2_tp2_dpa2_ep1_nofuse.args EXTRA_ENV="$E5" \
  bash sglang_inproc/tool2_perop/scripts/run_t2.sh s_p5_isl300k_trace prefill --ISL 300000 --reps 1 --trace > $B/slowtail/r_isl300k.log 2>&1
echo "$(date -u +%FT%TZ) s_p5_isl300k_trace rc=$?" >> $S
