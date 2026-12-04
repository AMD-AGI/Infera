# k30 (12-04, crusoe) = k24 + decode VLLM_ROCM_AITER_MOE_DISPATCH_POLICY=1 (aiter MoE sorting dispatch policy; upstream
# PR #39177: +1.5% DeepSeek-V3 TP4). analysis/d-step-breakdown #5: MoE sort is ~1.5 ms of a 76 ms decode step; expected
# -0.6..+0.3 ms. Env only, decode only. Sorting order may change accumulation order -> gate.
# Rides along (no behaviour change): instr/d_agrs_probe (VPD_AGRS_PROBE=1) logs why the decode MoE AG/RS never takes aiter's
# custom IPC AG/RS (d-step-breakdown #1) -> decode.log "[d_agrs_probe]" lines.
# Judge: steplog-d decode-only fit intercept vs k24 on the same node; MoE sort kernel names in the next trace if needed.
source /shared_nfs/liyingli/vllm-pd-dpsk/w/arms/k24-k23-k2.sh
D_ENV_X+=(VLLM_ROCM_AITER_MOE_DISPATCH_POLICY=1 VPD_AGRS_PROBE=1)
[[ " ${EXTRA_INSTR:-} " == *" d_agrs_probe "* ]] || EXTRA_INSTR="${EXTRA_INSTR:-} d_agrs_probe"
