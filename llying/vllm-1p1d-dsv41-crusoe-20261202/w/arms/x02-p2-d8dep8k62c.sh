# x02 (12-10, crusoe, P8D8 M1) = x01 (P = k50's P on node A, D8 = DEP8 on node B) with k62c's decode MoE instead of
# MegaMoE: aiter fused_moe a4w4 experts (VLLM_ROCM_USE_AITER_MOE_A4W4_DSV4=1, fused shared expert off as MoRI requires) on
# MoRI EPv1 + instr/d_mori_fp4 (VPD_D_MORI_FP4_DISPATCH=1: MXFP4 dispatch, 10240 -> 2720 B/token; VPD_D_MORI_P2P=1:
# zero-copy p2p combine). k62c was the best DEP2 decode (O/020 631,126 @ c768, D step 65.1 ms vs k61 71.4). Question at
# EP8: does MegaMoE + fused_ep8 + S49 (x01) beat our a4w4 + FP4-dispatch EP path, with 48 experts per rank?
# Differences from x01 beyond the MoE path:
#   - fused_ep8 stays disabled: it is the MegaMoE single-launch kernel (dispatch + 2 GEMMs + combine); with
#     --moe-backend not aiter_mega_moe it has nothing to fuse, and on would bypass d_mori_fp4's patched MoRI handle.
#   - no S49 expert_perm by default (X02_S49=1 to try): the plan permutes experts for the MegaMoE EP8 layout (vllm#69097);
#     whether the aiter fused_moe + MoRI EPv1 path honours it is unverified.
#   - d_mori_fp4 was unit-tested only at EP2 (job 398411: 2 GPUs, 192 experts/rank); its code is world-size generic
#     (num_local_experts = E / world, capacity = world x MNBT = 8 x 1024 = 8192 rows, the same as k61's 2 x 4096).
# Decode instr dropped from k50: as x01 (see there); d_mori_fp4 is the only D instr.
X_DISABLED_ROUTES=${X_DISABLED_ROUTES-'"fused_ep8"'}
X_S49=${X02_S49:-0}
source /shared_nfs/liyingli/vllm-pd-dpsk/w/arms/x01-p2-d8dep8mega.sh
_a=(); for _x in "${D_ARGS_X[@]}"; do [[ $_x == --moe-backend || $_x == aiter_mega_moe ]] || _a+=("$_x"); done; D_ARGS_X=("${_a[@]}")
D_ENV_X+=(VLLM_ROCM_USE_AITER_MOE_A4W4_DSV4=1 VLLM_ROCM_USE_AITER_FUSION_SHARED_EXPERTS=0 VPD_D_MORI_FP4_DISPATCH=1 VPD_D_MORI_P2P=1)
[[ " ${EXTRA_INSTR:-} " == *" d_mori_fp4 "* ]] || EXTRA_INSTR="${EXTRA_INSTR:+$EXTRA_INSTR }d_mori_fp4"
export EXTRA_INSTR
