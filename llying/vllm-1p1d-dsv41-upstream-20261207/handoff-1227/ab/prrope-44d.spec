# Fused Q RoPE on nightly 44d15cc43 (12-14): vLLM fork branch llying/exp-rope-on-44d15cc 8f663b8dbd (port of #67800 by
# Fangzhou Ai + 5 review fixes) and aiter local branch llying/sparse-mla-fused-q-rope 58c369883 (aiter#7997 rebased onto
# main c2f0c639c + checks; its two files' base blobs equal the nightly's aiter v0.1.31.post1). vLLM unit tests + lint.
IMG=vllm/vllm-openai-rocm:nightly-44d15cc43dd72c1ef9eca8e37ff08704897eb7b8
OVL=/shared_nfs/liyingli/vllm-pd-dpsk/w-up/overlay/prrope-44d
PR_FILES=(_aiter_ops.py envs.py models/deepseek_v4/amd/rocm.py models/deepseek_v41/amd/rocm.py)
PR_EXTRA=("/shared_nfs/liyingli/vllm-pd-dpsk/w-up/overlay/prrope-44d/aiter/pr/sparse_mla.py|/usr/local/lib/python3.14/dist-packages/aiter/ops/triton/attention/sparse_mla.py|/shared_nfs/liyingli/vllm-pd-dpsk/w-up/overlay/prrope-44d/aiter/base/sparse_mla.py"
  "/shared_nfs/liyingli/vllm-pd-dpsk/w-up/overlay/prrope-44d/aiter/pr/sparse_mla_fp8.py|/usr/local/lib/python3.14/dist-packages/aiter/ops/triton/_gluon_kernels/gfx950/attention/sparse_mla_fp8.py|/shared_nfs/liyingli/vllm-pd-dpsk/w-up/overlay/prrope-44d/aiter/base/sparse_mla_fp8.py")
PR_ENV=(VLLM_ROCM_AITER_SPARSE_MLA_FUSED_Q_ROPE_MIN_TOKENS=2048)
UNIT_TESTS=(tests/kernels/attention/test_rocm_triton_attn_dsv4.py::test_plain_fp8_fused_q_rope_matches_separate_q_pass tests/kernels/attention/test_rocm_triton_attn_dsv4.py::test_dsv41_fused_q_rope_dispatch tests/kernels/attention/test_rocm_triton_attn_dsv4.py::test_dsv41_fused_q_rope_needs_plain_fp8_gptj)
UNIT_SRC=/shared_nfs/liyingli/vllm-pd-dpsk/src/up/dev/rope
LINT=(tests/kernels/attention/test_rocm_triton_attn_dsv4.py vllm/_aiter_ops.py vllm/envs.py vllm/models/deepseek_v4/amd/rocm.py vllm/models/deepseek_v41/amd/rocm.py)
