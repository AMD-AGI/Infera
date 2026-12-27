# Decode overlap study (12-14 18:30, experiment E1 pair 1): why the decode overlap lowered decode / decode512 in
# cr-UB2-060-aba-72388-dmo, and whether it helps at the 1P1D decode instance's batch. Differences from that ABA:
# - both configurations carry #72389 (the u16 recipe does), so the DSpark draft's MoE is not rearranged / overlapped;
# - --max-cudagraph-capture-size 2304 --max-num-seqs 512 as the recipe's decode instance, so the dwave720 workload
#   (one wave of 720 requests = 360 per rank, about 1080 tokens per rank per step) runs in FULL graphs.
# A = image + local merge mix/a-72385-72389 7a0e667c60 (exp/72385 938ddf9691 + exp/72389 523e443e8b), FP8 combine on;
# B = image + mix/dmo-72389 fcac791fb4 (exp/dmo 1ce87287e1 + exp/72389), same FP8 combine settings + 2 column blocks.
# B - A changed lines = exp/72385..exp/dmo exactly (checked 12-14 18:20). Not the recipe's #72388 (MXFP4 dispatch).
IMG=vllm/vllm-openai-rocm:nightly-44d15cc43dd72c1ef9eca8e37ff08704897eb7b8
A_OVL=/shared_nfs/liyingli/vllm-pd-dpsk/w-up/overlay/mix-a-72385-72389-44d
A_FILES=(distributed/device_communicators/all2all.py distributed/device_communicators/base_device_communicator.py
         distributed/device_communicators/cuda_communicator.py distributed/device_communicators/fp8_combine.py
         distributed/device_communicators/pynccl.py envs.py model_executor/layers/fused_moe/config.py)
A_ENV=(VLLM_MOE_AG_RS_FP8_COMBINE=1 VLLM_MOE_AG_RS_FP8_COMBINE_MIN_TOKENS=1024)
OVL=/shared_nfs/liyingli/vllm-pd-dpsk/w-up/overlay/mix-dmo-72389-44d
PR_FILES=(_aiter_ops.py distributed/device_communicators/all2all.py distributed/device_communicators/base_device_communicator.py
          distributed/device_communicators/cuda_communicator.py distributed/device_communicators/fp8_combine.py
          distributed/device_communicators/pynccl.py envs.py model_executor/layers/fused_moe/config.py
          model_executor/layers/fused_moe/experts/rocm_aiter_moe.py model_executor/layers/fused_moe/modular_kernel.py
          model_executor/layers/fused_moe/prepare_finalize/naive_dp_ep.py model_executor/layers/quantization/mxfp4.py)
PR_ENV=(VLLM_MOE_AG_RS_FP8_COMBINE=1 VLLM_MOE_AG_RS_FP8_COMBINE_MIN_TOKENS=1024 VLLM_ROCM_AITER_MOE_COMBINE_OVERLAP_PARTS=2)
ARGS_X=(--max-cudagraph-capture-size 2304 --max-num-seqs 512)
