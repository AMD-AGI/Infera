# #72384 on nightly 44d15cc43 (12-14): fork branch llying/exp-72384-on-44d15cc 3a56908f7e = PR head c508ebb609 + the
# NUMA node cached per device (a911630132) + staging pool slots kept pinned (49f889eb30) + main 44d15cc43 merged (the
# buffer_utils.py conflict resolved to main's pinned path). A = the image; B = the PR with VLLM_ROCM_UVA_HIP_VMM=1 as in
# the 1P1D recipe. Its value is stability (no KFD queue eviction on page migration); the ABA is a no-regression check.
IMG=vllm/vllm-openai-rocm:nightly-44d15cc43dd72c1ef9eca8e37ff08704897eb7b8
OVL=/shared_nfs/liyingli/vllm-pd-dpsk/w-up/overlay/pr72384-44d
PR_FILES=(envs.py models/deepseek_v41/amd/ops/engram_host_table.py platforms/rocm_host_memory.py
          v1/worker/cpu/buffer_utils.py v1/worker/gpu/buffer_utils.py)
PR_ENV=(VLLM_ROCM_UVA_HIP_VMM=1)
UNIT_TESTS=(tests/kernels/core/test_uva.py tests/distributed/test_engram_dp_shard.py)
UNIT_SRC=/shared_nfs/liyingli/vllm-pd-dpsk/src/up/dev/pr72384
LINT=(tests/kernels/core/test_uva.py tests/distributed/test_engram_dp_shard.py vllm/envs.py
      vllm/models/deepseek_v41/amd/ops/engram_host_table.py vllm/platforms/rocm_host_memory.py
      vllm/v1/worker/cpu/buffer_utils.py vllm/v1/worker/gpu/buffer_utils.py)
