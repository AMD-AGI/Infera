# #72394 in the recipe's prefill setting (12-14 18:30, experiment E2 pair 2): does the split pay off once the gather is
# MXFP4 (#72388) and the reduce-scatter FP8 (#72385), as on the u16 prefill instance? Both configurations carry those
# two PRs with the recipe's switches and --long-prefill-token-threshold 8192.
# A = image + local merge mix/a-72385-72388 1fb301a0c6 (exp/72385 938ddf9691 + exp/72388 2580a7e8f8);
# B = image + mix/72394-72385-72388 eb3b4e11d8 (A + exp/72394 2f49451bbe), with split_ag_rs.py replaced by the
# diagnostic copy (overlay/diag-72394, logs only), + the split switches. B - A changed lines = #72394's exactly.
IMG=vllm/vllm-openai-rocm:nightly-44d15cc43dd72c1ef9eca8e37ff08704897eb7b8
A_OVL=/shared_nfs/liyingli/vllm-pd-dpsk/w-up/overlay/mix-a-72385-72388-44d
A_FILES=(_aiter_ops.py distributed/device_communicators/all2all.py distributed/device_communicators/base_device_communicator.py
         distributed/device_communicators/cuda_communicator.py distributed/device_communicators/fp8_combine.py
         distributed/device_communicators/pynccl.py envs.py model_executor/layers/fused_moe/config.py
         model_executor/layers/fused_moe/experts/rocm_aiter_moe.py model_executor/layers/fused_moe/modular_kernel.py
         model_executor/layers/fused_moe/prepare_finalize/naive_dp_ep.py models/deepseek_v32/amd/model.py
         models/deepseek_v41/amd/model.py)
A_ENV=(VLLM_ROCM_USE_AITER_MOE_FP4_DISPATCH=1 VLLM_MOE_AG_RS_FP8_COMBINE=1 VLLM_MOE_AG_RS_FP8_COMBINE_MIN_TOKENS=1024)
OVL=/shared_nfs/liyingli/vllm-pd-dpsk/w-up/overlay/mix-72394-72385-72388-44d
PR_FILES=(_aiter_ops.py distributed/device_communicators/all2all.py distributed/device_communicators/base_device_communicator.py
          distributed/device_communicators/cuda_communicator.py distributed/device_communicators/fp8_combine.py
          distributed/device_communicators/pynccl.py envs.py model_executor/layers/fused_moe/config.py
          model_executor/layers/fused_moe/experts/rocm_aiter_moe.py model_executor/layers/fused_moe/modular_kernel.py
          model_executor/layers/fused_moe/prepare_finalize/naive_dp_ep.py model_executor/layers/fused_moe/runner/shared_experts.py
          models/deepseek_v32/amd/model.py models/deepseek_v4/amd/model.py models/deepseek_v41/amd/model.py)
PR_EXTRA=("/shared_nfs/liyingli/vllm-pd-dpsk/w-up/overlay/diag-72394/split_ag_rs.py|/usr/local/lib/python3.14/dist-packages/vllm/model_executor/layers/fused_moe/split_ag_rs.py|-")
PR_ENV=(VLLM_ROCM_USE_AITER_MOE_FP4_DISPATCH=1 VLLM_MOE_AG_RS_FP8_COMBINE=1 VLLM_MOE_AG_RS_FP8_COMBINE_MIN_TOKENS=1024
        VLLM_ROCM_MOE_SPLIT_AG_RS=1 VLLM_ROCM_MOE_SPLIT_AG_RS_CHUNKS=3 VLLM_ROCM_MOE_SPLIT_AG_RS_MIN_TOKENS=4096
        VLLM_ROCM_MOE_SPLIT_AG_RS_SHARED_EXPERTS=1)
ARGS_X=(--long-prefill-token-threshold 8192)
