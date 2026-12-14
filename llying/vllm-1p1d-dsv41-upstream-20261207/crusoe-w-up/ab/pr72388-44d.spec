# #72388 on nightly 44d15cc43 (12-14): fork branch exp/72388 = PR head 2da8be31bd + #71277's head 4c0326a69a merged
# (window on top of allow_mxfp4_dispatch) + DeepSeek-V4.1 opt-in + main 44d15cc43 merged. Its necessary dependency #71277
# is in the PR arm (it alone does not change DeepSeek-V4.1: the dispatch is GLM-5.x only there). Both arms a4w4.
IMG=vllm/vllm-openai-rocm:nightly-44d15cc43dd72c1ef9eca8e37ff08704897eb7b8
OVL=/shared_nfs/liyingli/vllm-pd-dpsk/w-up/overlay/pr72388-44d
PR_FILES=(_aiter_ops.py envs.py model_executor/layers/fused_moe/config.py model_executor/layers/fused_moe/experts/rocm_aiter_moe.py model_executor/layers/fused_moe/modular_kernel.py model_executor/layers/fused_moe/prepare_finalize/naive_dp_ep.py models/deepseek_v32/amd/model.py models/deepseek_v41/amd/model.py)
PR_ENV=(VLLM_ROCM_USE_AITER_MOE_FP4_DISPATCH=1)
WORKLOADS="prefill decode decode512 gsm8k"
UNIT_TESTS=(tests/kernels/moe/test_naive_dp_ep_mxfp4_dispatch.py)
UNIT_SRC=/shared_nfs/liyingli/vllm-pd-dpsk/src/up/dev/pr72388
LINT=(tests/kernels/moe/test_naive_dp_ep_mxfp4_dispatch.py vllm/_aiter_ops.py vllm/envs.py vllm/model_executor/layers/fused_moe/config.py vllm/model_executor/layers/fused_moe/experts/rocm_aiter_moe.py vllm/model_executor/layers/fused_moe/modular_kernel.py vllm/model_executor/layers/fused_moe/prepare_finalize/naive_dp_ep.py vllm/models/deepseek_v32/amd/model.py vllm/models/deepseek_v41/amd/model.py)
