# Decode MoE combine overlap on nightly 44d15cc43 (12-14): fork branch llying/exp-dmo-on-44d15cc b67787e3c0 = exp/72385
# (#72385 + follow-up + main 44d15cc43 merged) + the port of the u16 overlap and 6 review fixes. Unit tests and lint only
# for now; the A/B (it needs #72385 in both arms to isolate the overlap) comes after their review.
IMG=vllm/vllm-openai-rocm:nightly-44d15cc43dd72c1ef9eca8e37ff08704897eb7b8
OVL=/shared_nfs/liyingli/vllm-pd-dpsk/w-up/overlay/prdmo-44d
PR_FILES=(_aiter_ops.py distributed/device_communicators/all2all.py distributed/device_communicators/base_device_communicator.py distributed/device_communicators/cuda_communicator.py distributed/device_communicators/fp8_combine.py distributed/device_communicators/pynccl.py envs.py model_executor/layers/fused_moe/experts/rocm_aiter_moe.py model_executor/layers/fused_moe/modular_kernel.py model_executor/layers/fused_moe/prepare_finalize/naive_dp_ep.py model_executor/layers/quantization/mxfp4.py)
PR_ENV=(VLLM_MOE_AG_RS_FP8_COMBINE=1 VLLM_MOE_AG_RS_FP8_COMBINE_MIN_TOKENS=1024 VLLM_ROCM_AITER_MOE_COMBINE_OVERLAP_PARTS=2)
UNIT_TESTS=(tests/kernels/moe/test_decode_moe_combine_overlap.py tests/distributed/test_moe_fp8_combine.py)
UNIT_SRC=/shared_nfs/liyingli/vllm-pd-dpsk/src/up/dev/dmo
LINT=(tests/distributed/test_moe_fp8_combine.py tests/kernels/moe/test_decode_moe_combine_overlap.py vllm/_aiter_ops.py vllm/distributed/device_communicators/all2all.py vllm/distributed/device_communicators/base_device_communicator.py vllm/distributed/device_communicators/cuda_communicator.py vllm/distributed/device_communicators/fp8_combine.py vllm/distributed/device_communicators/pynccl.py vllm/envs.py vllm/model_executor/layers/fused_moe/experts/rocm_aiter_moe.py vllm/model_executor/layers/fused_moe/modular_kernel.py vllm/model_executor/layers/fused_moe/prepare_finalize/naive_dp_ep.py vllm/model_executor/layers/quantization/mxfp4.py)
