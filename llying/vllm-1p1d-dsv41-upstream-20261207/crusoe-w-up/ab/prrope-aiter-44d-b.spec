# aiter side of the fused Q RoPE, second version (12-14 10:50): branch llying/sparse-mla-fused-q-rope cee731e16 =
# 58c369883 + q_scale passed through with a metadata check (4a96ee008), the fused test checked against the torch
# reference with smaller inputs (c1f631f4f), qcs_stride in the kernel name (cee731e16). Its two files (overlay
# prrope-44d/aiter/pr-cee731e16) over the nightly's aiter; op_tests from the branch's working tree at cee731e16.
# -k adds q_scale for the new CPU test test_q_scale_is_checked_not_converted.
IMG=vllm/vllm-openai-rocm:nightly-44d15cc43dd72c1ef9eca8e37ff08704897eb7b8
OVL=/shared_nfs/liyingli/vllm-pd-dpsk/w-up/overlay/prrope-44d
PR_FILES=()
PR_EXTRA=("/shared_nfs/liyingli/vllm-pd-dpsk/w-up/overlay/prrope-44d/aiter/pr-cee731e16/sparse_mla.py|/usr/local/lib/python3.14/dist-packages/aiter/ops/triton/attention/sparse_mla.py|/shared_nfs/liyingli/vllm-pd-dpsk/w-up/overlay/prrope-44d/aiter/base/sparse_mla.py"
  "/shared_nfs/liyingli/vllm-pd-dpsk/w-up/overlay/prrope-44d/aiter/pr-cee731e16/sparse_mla_fp8.py|/usr/local/lib/python3.14/dist-packages/aiter/ops/triton/_gluon_kernels/gfx950/attention/sparse_mla_fp8.py|/shared_nfs/liyingli/vllm-pd-dpsk/w-up/overlay/prrope-44d/aiter/base/sparse_mla_fp8.py")
UNIT_MOUNTS=("/shared_nfs/liyingli/vllm-pd-dpsk/src/up/aiter-dev/rope/op_tests:/aiter-tests/op_tests")
UNIT_TESTS=(/aiter-tests/op_tests/triton_tests/attention/test_sparse_mla.py -k "fused_q_rope or fp8 or q_scale")
UNIT_SRC=/shared_nfs/liyingli/vllm-pd-dpsk/src/up/dev/rope
