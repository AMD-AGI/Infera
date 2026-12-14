# #72385 on nightly 44d15cc43 (12-14): fork branch exp/72385 = PR head a2e9f8a155 + follow-up 6e4f92e571 (own rows not
# quantized / sent; pynccl 0-row row size) + main 44d15cc43 merged + doc. Same files in both arms would need the PR in the
# image, so main = the image and pr = the PR's files with the switch on (the recipe's MIN_TOKENS 1024).
IMG=vllm/vllm-openai-rocm:nightly-44d15cc43dd72c1ef9eca8e37ff08704897eb7b8
OVL=/shared_nfs/liyingli/vllm-pd-dpsk/w-up/overlay/pr72385-44d
PR_FILES=(distributed/device_communicators/all2all.py distributed/device_communicators/base_device_communicator.py distributed/device_communicators/cuda_communicator.py distributed/device_communicators/fp8_combine.py distributed/device_communicators/pynccl.py envs.py)
PR_ENV=(VLLM_MOE_AG_RS_FP8_COMBINE=1 VLLM_MOE_AG_RS_FP8_COMBINE_MIN_TOKENS=1024)
WORKLOADS="prefill decode decode512 gsm8k"
UNIT_TESTS=(tests/distributed/test_moe_fp8_combine.py)
UNIT_SRC=/shared_nfs/liyingli/vllm-pd-dpsk/src/up/dev/pr72385
LINT=(tests/distributed/test_moe_fp8_combine.py vllm/distributed/device_communicators/all2all.py vllm/distributed/device_communicators/base_device_communicator.py vllm/distributed/device_communicators/cuda_communicator.py vllm/distributed/device_communicators/fp8_combine.py vllm/distributed/device_communicators/pynccl.py vllm/envs.py)
