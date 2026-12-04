# k94 (12-04, crusoe, diagnostic only) = k24 + instr/d_agrs_probe (VPD_AGRS_PROBE=1, logs once per distinct forward-context
# signature) -> why decode's MoE all-gather never takes aiter's custom IPC AG at FULL-graph capture. Used with STOP_AFTER_SMOKE=1.
source /shared_nfs/liyingli/vllm-pd-dpsk/w/arms/k24-k23-k2.sh
D_ENV_X+=(VPD_AGRS_PROBE=1 VPD_AGRS_PROBE_N=3)
[[ " ${EXTRA_INSTR:-} " == *" d_agrs_probe "* ]] || EXTRA_INSTR="${EXTRA_INSTR:-} d_agrs_probe"
