# aiter side of the fused Q RoPE (12-14): aiter's own sparse MLA tests from the branch (op_tests at 58c369883; the test
# file adds test_sparse_mla_fused_q_rope to blob 5fb0847e = v0.1.31.post1's) with the branch's two files mounted over
# the nightly's aiter. -k: the new test and the fp8 kernel tests the change touches (regressions of the unfused path).
IMG=vllm/vllm-openai-rocm:nightly-44d15cc43dd72c1ef9eca8e37ff08704897eb7b8
OVL=/shared_nfs/liyingli/vllm-pd-dpsk/w-up/overlay/prrope-44d
PR_FILES=()
PR_EXTRA=("/shared_nfs/liyingli/vllm-pd-dpsk/w-up/overlay/prrope-44d/aiter/pr/sparse_mla.py|/usr/local/lib/python3.14/dist-packages/aiter/ops/triton/attention/sparse_mla.py|/shared_nfs/liyingli/vllm-pd-dpsk/w-up/overlay/prrope-44d/aiter/base/sparse_mla.py"
  "/shared_nfs/liyingli/vllm-pd-dpsk/w-up/overlay/prrope-44d/aiter/pr/sparse_mla_fp8.py|/usr/local/lib/python3.14/dist-packages/aiter/ops/triton/_gluon_kernels/gfx950/attention/sparse_mla_fp8.py|/shared_nfs/liyingli/vllm-pd-dpsk/w-up/overlay/prrope-44d/aiter/base/sparse_mla_fp8.py")
UNIT_MOUNTS=("/shared_nfs/liyingli/vllm-pd-dpsk/src/up/aiter-dev/rope/op_tests:/aiter-tests/op_tests")
UNIT_TESTS=(/aiter-tests/op_tests/triton_tests/attention/test_sparse_mla.py -k "fused_q_rope or fp8")
UNIT_SRC=/shared_nfs/liyingli/vllm-pd-dpsk/src/up/dev/rope
