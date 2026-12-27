# #72389 on nightly 44d15cc43 (12-14): fork branch llying/exp-72389-on-44d15cc 523e443e8b = PR head ad7078ca92 + the env
# doc (8a07eb04df: the a4w4 opt-in is target-only) + main 44d15cc43 merged. Both configurations run with
# VLLM_ROCM_USE_AITER_MOE_A4W4_DSV4=1 (pr_aba.sh / pr_ab5.sh base env), so A = the image (the DSpark draft's MoE takes
# a4w4 too) and B = the PR (the draft's MoE back to a8w4). No PR switch.
IMG=vllm/vllm-openai-rocm:nightly-44d15cc43dd72c1ef9eca8e37ff08704897eb7b8
OVL=/shared_nfs/liyingli/vllm-pd-dpsk/w-up/overlay/pr72389-44d
PR_FILES=(envs.py model_executor/layers/fused_moe/config.py)
PR_ENV=()
UNIT_TESTS=(tests/kernels/moe/test_rocm_aiter_moe.py::test_aiter_moe_a4w4_dsv4_target_model_only)
UNIT_SRC=/shared_nfs/liyingli/vllm-pd-dpsk/src/up/dev/pr72389
LINT=(tests/kernels/moe/test_rocm_aiter_moe.py vllm/envs.py vllm/model_executor/layers/fused_moe/config.py)
