# k61 (12-08, crusoe) = k60 (D DEP2 on image 8a13616, EP2 + MoRI EPv1) with the MoE experts on aiter's regular fused_moe
# in a4w4 (VLLM_ROCM_USE_AITER_MOE_A4W4_DSV4=1) instead of --moe-backend aiter_mega_moe.
# Why: k96 vs k97 profiles (LOG 12-08): DEP2's +15 ms/step is all mega_moe expert GEMM (stage1 4.3 / stage2 2.9 TB/s vs our
# a4w4 6.8 / 5.4 TB/s); MoRI combine (4.4 ms) is cheaper than TP2 AG/RS (10.5 ms). vLLM 8a13616 supports MoRI EPv1 +
# aiter fused_moe with MXFP4 activations dispatched as packed FP4 + e8m0 scales (all2all_utils.py use_mori_epv1_kernels,
# fused_moe/config.py use_mxfp4_w4a4_dsv4). MoRI requires the fused shared expert off.
# No dmoe table override (k38's tables are TP2 shapes; EP2 experts are full width) -> aiter's own config.
source /shared_nfs/liyingli/vllm-pd-dpsk/w/arms/k60-dep2-8a13616.sh
_a=(); for _x in "${D_ARGS_X[@]}"; do [[ $_x == --moe-backend || $_x == aiter_mega_moe ]] || _a+=("$_x"); done; D_ARGS_X=("${_a[@]}")
D_ENV_X+=(VLLM_ROCM_USE_AITER_MOE_A4W4_DSV4=1 VLLM_ROCM_USE_AITER_FUSION_SHARED_EXPERTS=0)
