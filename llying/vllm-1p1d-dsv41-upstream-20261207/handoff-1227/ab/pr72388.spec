# pr_ab spec: #72388 (MXFP4 naive DP dispatch for DeepSeek-V4.1's AITER a4w4 MoE), stacked on #71277's two commits as
# they are in #72388's branch, on the latest ROCm nightly. main = the image (a4w4 experts on, BF16 all-gather); pr = main +
# the PR's files, VLLM_ROCM_USE_AITER_MOE_FP4_DISPATCH=1: gathers MXFP4 above 512 gathered tokens (prefill, large decode
# steps), BF16 below. decode512 makes decode steps gather > 512 tokens; decode (concurrency 64) stays below the window.
IMG=vllm/vllm-openai-rocm:nightly-5a571ad7f7cbdfbd64085ec3302778e4de522409
OVL=/shared_nfs/liyingli/vllm-pd-dpsk/w-up/overlay/pr72388-main
PR_FILES=(_aiter_ops.py envs.py model_executor/layers/fused_moe/experts/rocm_aiter_moe.py
          model_executor/layers/fused_moe/modular_kernel.py model_executor/layers/fused_moe/prepare_finalize/naive_dp_ep.py)
PR_ENV=(VLLM_ROCM_USE_AITER_MOE_FP4_DISPATCH=1)
WORKLOADS="prefill decode decode512 gsm8k"
