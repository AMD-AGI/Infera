# k35 (12-04, crusoe) = k24 + decode MoE dispatch as an MXFP4 all-gather (instr/d_fp4_dispatch.py, d-step-breakdown #4).
# The decode MoE all-gather moves MXFP8 today (d_fp8_dispatch: 5,328 B/token incl. E8M0 + topk, ~130 us/layer on one
# xGMI link, fully exposed). d_fp4_dispatch quantizes the local rows to MXFP4 (aiter's Triton quant, instr/mxfp4_quant_rt),
# gathers 2,768 B/token (-48%) and expands the FP4 codes to the FP8 bytes of the same values after the gather, so the
# experts keep the tuned a8w4 FlyDSL rows (aiter's MXFP8 passthrough, no aiter act quant). Option B (a4w4 experts) was
# rejected: engine-wide weight shuffle change, tuned a4w4 rows slower at decode M (4096 bucket 855 vs ~706 us/layer).
# Layered on d_fp8_dispatch (VPD_D_FP8_DISPATCH=1 from the base chain; it stays the fallback below
# VPD_D_FP4_DISPATCH_MIN_TOKENS=256 gathered tokens). Expected ~-50 us/MoE layer at ~2k gathered tokens -> ~-2 ms/step
# (~3%), steplog-d slope ~-0.005 ms/req. Unit test first: scripts/d_fp4_dispatch_test.sh (RESULT PASS + per-layer delta).
# NUMERICS CHANGE (GEMM1 activations become the MXFP4 values, as on P): GATE=1 required (gsm8k + needle) -- forced below.
# Check: decode.log "[d_fp4_dispatch] ... patched ... over d_fp8_dispatch" once per D process, "sizes [..] ... capturing
# True" lines, counters with fp4 calls > 0; no "staying off" / "patch ... failed". Judge: steplog-d decode-only fit vs
# k24 on the same node (slope and intercept), D MoE RCCL time if a trace is taken.
source /shared_nfs/liyingli/vllm-pd-dpsk/w/arms/k24-k23-k2.sh
D_ENV_X+=(VPD_D_FP4_DISPATCH=1 VPD_D_FP4_DISPATCH_MIN_TOKENS=256 VPD_D_FP4_DISPATCH_QUANT=triton)
for _m in mxfp4_quant_rt d_fp8_dispatch d_fp4_dispatch; do
    [[ " ${EXTRA_INSTR:-} " == *" $_m "* ]] || EXTRA_INSTR="${EXTRA_INSTR:-} $_m"
done
if [[ ${GATE:-1} != 1 ]]; then
    echo "k35: numerics change (MXFP4 decode MoE activations) -> forcing GATE=1 (was GATE=$GATE)" >&2
    GATE=1
fi
