# u16 (12-13) = u14 + the FP8 combine follow-up (bef7f914f1) + the decode MoE combine overlap (branch
# llying/dsv41-decode-moe-overlap-stack a7fbaaad98) as overlays on the fixed image (w/overlay/u16, SOURCE: the image's PR
# stack + fused Q RoPE + bef7f914f1 + a7fbaaad98, cherry-picked cleanly, 10 vllm files; the aiter side of fused Q RoPE as
# in u14). The overlap is switched on in decode only (VLLM_ROCM_AITER_MOE_COMBINE_OVERLAP_PARTS=2; it needs the FP8 combine,
# already on in both legs): prefill's large eager steps go through the split AG/RS, where column blocks would only add a copy.
source /shared_nfs/liyingli/vllm-pd-dpsk/w-up/arms/u13-lpt.sh
_o=/shared_nfs/liyingli/vllm-pd-dpsk/w-up/overlay/u16
for _n in $(ls $_o/vllm); do
    _p=""
    case $_n in
        vllm__aiter_ops.py) _p=vllm/_aiter_ops.py ;;
        vllm_envs.py) _p=vllm/envs.py ;;
        vllm_distributed_device_communicators_*) _p=vllm/distributed/device_communicators/${_n#vllm_distributed_device_communicators_} ;;
        vllm_model_executor_layers_fused_moe_experts_*) _p=vllm/model_executor/layers/fused_moe/experts/${_n#vllm_model_executor_layers_fused_moe_experts_} ;;
        vllm_model_executor_layers_fused_moe_prepare_finalize_*) _p=vllm/model_executor/layers/fused_moe/prepare_finalize/${_n#vllm_model_executor_layers_fused_moe_prepare_finalize_} ;;
        vllm_model_executor_layers_fused_moe_*) _p=vllm/model_executor/layers/fused_moe/${_n#vllm_model_executor_layers_fused_moe_} ;;
        vllm_models_deepseek_v41_amd_*) _p=vllm/models/deepseek_v41/amd/${_n#vllm_models_deepseek_v41_amd_} ;;
        vllm_models_deepseek_v4_amd_*) _p=vllm/models/deepseek_v4/amd/${_n#vllm_models_deepseek_v4_amd_} ;;
        *) echo "u16: unmapped overlay file $_n" >&2; exit 1 ;;
    esac
    EXTRA_MOUNTS="$EXTRA_MOUNTS $_o/vllm/$_n:/opt/vllm/$_p:ro"
done
_r=/shared_nfs/liyingli/vllm-pd-dpsk/w-up/overlay/rope
_ad=/usr/local/lib/python3.14/dist-packages/aiter/ops/triton
EXTRA_MOUNTS="$EXTRA_MOUNTS $_r/aiter/sparse_mla.py:$_ad/attention/sparse_mla.py:ro"
EXTRA_MOUNTS="$EXTRA_MOUNTS $_r/aiter/sparse_mla_fp8.py:$_ad/_gluon_kernels/gfx950/attention/sparse_mla_fp8.py:ro"
export EXTRA_MOUNTS
D_ENV_X+=(VLLM_ROCM_AITER_MOE_COMBINE_OVERLAP_PARTS=2)
