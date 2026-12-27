# #72394 on nightly 44d15cc43 (12-14): fork branch exp/72394 = PR head ef314e2d59 (#70331 + #72394) + the comm stream fix
# (same tree as 5c1dc7736d, reworded) + main 44d15cc43 merged + CI num_devices. main = the image; pr = main + #70331 +
# #72394 + fix, switched on with the 1P1D recipe's settings.
IMG=vllm/vllm-openai-rocm:nightly-44d15cc43dd72c1ef9eca8e37ff08704897eb7b8
OVL=/shared_nfs/liyingli/vllm-pd-dpsk/w-up/overlay/pr72394-44d
PR_FILES=(envs.py model_executor/layers/fused_moe/modular_kernel.py model_executor/layers/fused_moe/runner/shared_experts.py model_executor/layers/fused_moe/split_ag_rs.py models/deepseek_v4/amd/model.py)
PR_ENV=(VLLM_ROCM_MOE_SPLIT_AG_RS=1 VLLM_ROCM_MOE_SPLIT_AG_RS_CHUNKS=3 VLLM_ROCM_MOE_SPLIT_AG_RS_MIN_TOKENS=4096
        VLLM_ROCM_MOE_SPLIT_AG_RS_SHARED_EXPERTS=1)
UNIT_TESTS=(tests/kernels/moe/test_split_ag_rs_layout.py)
UNIT_SRC=/shared_nfs/liyingli/vllm-pd-dpsk/src/up/dev/pr72394
LINT=(tests/kernels/moe/test_split_ag_rs_layout.py vllm/envs.py vllm/model_executor/layers/fused_moe/modular_kernel.py vllm/model_executor/layers/fused_moe/runner/shared_experts.py vllm/model_executor/layers/fused_moe/split_ag_rs.py vllm/models/deepseek_v4/amd/model.py)
