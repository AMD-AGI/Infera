# Fused Q RoPE, same-GPU ABA (12-14 10:50): A = the image; B = vLLM fork branch llying/exp-rope-on-44d15cc 8f663b8dbd
# (overlay prrope-44d) + the aiter branch at cee731e16 (overlay prrope-44d/aiter/pr-cee731e16) with MIN_TOKENS 2048.
source /shared_nfs/liyingli/vllm-pd-dpsk/w-up/ab/prrope-44d.spec
PR_EXTRA=("/shared_nfs/liyingli/vllm-pd-dpsk/w-up/overlay/prrope-44d/aiter/pr-cee731e16/sparse_mla.py|/usr/local/lib/python3.14/dist-packages/aiter/ops/triton/attention/sparse_mla.py|/shared_nfs/liyingli/vllm-pd-dpsk/w-up/overlay/prrope-44d/aiter/base/sparse_mla.py"
  "/shared_nfs/liyingli/vllm-pd-dpsk/w-up/overlay/prrope-44d/aiter/pr-cee731e16/sparse_mla_fp8.py|/usr/local/lib/python3.14/dist-packages/aiter/ops/triton/_gluon_kernels/gfx950/attention/sparse_mla_fp8.py|/shared_nfs/liyingli/vllm-pd-dpsk/w-up/overlay/prrope-44d/aiter/base/sparse_mla_fp8.py")
