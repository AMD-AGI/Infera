# u16-no72394 (12-16) = u16 without the split AG/RS (#72394): prefill's VLLM_ROCM_MOE_SPLIT_AG_RS* switches removed
# (the PR's default is off), so P runs the unsplit MoE all-gather / reduce-scatter. Everything else as u16-dmo.sh
# (default HIP queues on both legs, as in the 6 u16 rounds it is compared with). Question (user 12-16 03:2x, ★45): what
# #72394 contributes to the PD c1152 round.
source /shared_nfs/liyingli/vllm-pd-dpsk/w-up/arms/u16-dmo.sh
_pe=()
for _x in "${P_ENV_X[@]}"; do
    [[ $_x == VLLM_ROCM_MOE_SPLIT_AG_RS=* || $_x == VLLM_ROCM_MOE_SPLIT_AG_RS_* ]] || _pe+=("$_x")
done
P_ENV_X=("${_pe[@]}")
