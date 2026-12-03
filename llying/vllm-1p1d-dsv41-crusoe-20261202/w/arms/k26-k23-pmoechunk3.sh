# k26 (12-03, crusoe) = k23 + prefill MoE chunk pipeline v3 (instr/p_moe_chunk3.py) in place of p_moe_chunk2, with both
# 12-03 unit tests (burst5, v3-215): split -3.44 ms per 16k step vs chunk2, shared-expert window +0.71 ms (worse); with one HW
# queue chunking itself loses (8.33 vs 7.34 ms per layer), production chunk2 gains -> the engine is not single-queue. So k26
# runs the unequal split ONLY (VPD_P_MOE_SHEXP_WINDOW=0).
# of its switches on (analysis/p-step-breakdown.zh-CN.md #1 + #3, note analysis/p-moe-chunk3.zh-CN.md):
#  - VPD_P_MOE_SHEXP_WINDOW=0: the shared experts leave the aux stream (which shares a HW queue with the comm stream and
#    delays AG1 by ~0.44 ms per full layer); gate_up + act run on the main stream while AG1 is in flight, down_proj
#    while the last chunk's FP8 combine (RS3) runs. Bit-identical outputs.
#  - VPD_P_MOE_CHUNK_SPLIT=27,46,27: chunks of 8846 / 15074 / 8848 rows at 16,384+16,384 (equal: ~10,923 each), all
#    in aiter's 16384 tuned-fmoe bucket (block_m 128) -> shorter AG1 (head) and RS3 (tail). Steps whose split would
#    leave a chunk's bucket are clamped into it or fall back to the equal split.
# The queue's _c30.inc mounts p_moe_chunk2 via EXTRA_INSTR and c9 sets VPD_P_MOE_CHUNKS=3 on P (P_ENV_X); here
# p_moe_chunk2 is replaced by p_moe_chunk3 in EXTRA_INSTR (so only one chunk module is mounted; p_moe_chunk3 also
# refuses to run next to an active p_moe_chunk2) and VPD_P_MOE_CHUNKS=3 is kept as p_moe_chunk3's K.
# PREREQUISITE: GPUS=<a>,<b> bash scripts/moe_chunk3_test.sh <name> prints RESULT PASS on this image.
# Expected: P full step (16,384 tokens/rank) -8 to -13 ms (window -5..-9, split -3..-4; ~-3..-5%); TTFT / P queue a
# little lower; end to end within noise at decode-bound concurrency. GATE=0 is fine (bit-exact shared experts;
# the split changes only the experts' token grouping, same kernels per chunk; gemm2 atomics already vary run to run).
# Check prefill.log, both P ranks:
#   "[p_moe_chunk3] patched vllm.model_executor.layers.fused_moe.modular_kernel.FusedMoEKernelModularImpl.apply in pid N
#    (K=3, split 27,46,27, shexp window SharedExperts.maybe_forward_async/wait, ...)" -- exactly one per worker;
#   no "[p_moe_chunk2]" lines; first calls "split split chunks [[4423, 7537, 4424], ...] padded_M [16384, 16384, 16384]
#   ... shexp window"; counter lines "[p_moe_chunk3] ... chunked N {'split': .., 'clamped': .., 'equal...'},
#   ... shexp window W aux-fallback 0 late 0" with W ~ chunked (aux/late > 0 or "shared-expert window off" = the
#   window is not being used -> investigate before judging).
# Judge: steplog-p full-step fit (toks=16384) dt = a + b * ctx_sum vs k23 on the same node (k11 c960: 226.7 + 72.6
# ms/Mtok); intercept a should drop by ~8-13 ms, slope unchanged. Fail signal: intercept not lower -> drop; then run
# each switch alone (P_ENV_X VPD_P_MOE_SHEXP_WINDOW=0 or VPD_P_MOE_CHUNK_SPLIT=) to see which one does not pay.
source /shared_nfs/liyingli/vllm-pd-dpsk/w/arms/k23-k11-dmns512-cushion.sh
_x=""
for _m in ${EXTRA_INSTR:-}; do
    [[ $_m == p_moe_chunk2 ]] && _m=p_moe_chunk3
    [[ " $_x " == *" $_m "* ]] || _x+=" $_m"
done
[[ " $_x " == *" p_moe_chunk3 "* ]] || _x+=" p_moe_chunk3"
EXTRA_INSTR="${_x# }"
export EXTRA_INSTR
[[ " ${P_ENV_X[*]:-} " == *" VPD_P_MOE_CHUNKS="* ]] || P_ENV_X+=(VPD_P_MOE_CHUNKS=3)
P_ENV_X+=(VPD_P_MOE_CHUNK3=1 VPD_P_MOE_SHEXP_WINDOW=0 VPD_P_MOE_CHUNK_SPLIT=27,46,27)
