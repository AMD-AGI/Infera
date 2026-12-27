# pr_ab spec: fused Q RoPE in the aiter sparse MLA (vLLM branch llying/dsv41-smla-fused-q-rope 3a1ed17873, not yet a PR)
# with its necessary dependency, aiter#7997 (rebased; here 3-way merged onto the nightly's aiter 0.1.31.post1, see
# pr-work/smla-rope/overlay-aiter-v0.1.31.post1/SOURCE). main = the image; pr = main + the vLLM files + the two aiter
# files. No switch: steps of >= 2048 tokens hand the raw bf16 q to the kernel once aiter's sparse_mla_fwd takes
# q_rope_positions (VLLM_ROCM_AITER_SPARSE_MLA_FUSED_Q_ROPE_MIN_TOKENS default).
IMG=vllm/vllm-openai-rocm:nightly-5a571ad7f7cbdfbd64085ec3302778e4de522409
OVL=/shared_nfs/liyingli/vllm-pd-dpsk/w-up/overlay/prrope-main
PR_FILES=(_aiter_ops.py envs.py models/deepseek_v4/amd/rocm.py models/deepseek_v41/amd/rocm.py)
_A=/shared_nfs/liyingli/vllm-pd-dpsk/w-up/pr-work/smla-rope/overlay-aiter-v0.1.31.post1
_D=/usr/local/lib/python3.14/dist-packages/aiter/ops/triton
PR_EXTRA=("$_A/merged/sparse_mla.py|$_D/attention/sparse_mla.py|$_A/base/sparse_mla.py"
          "$_A/merged/sparse_mla_fp8.py|$_D/_gluon_kernels/gfx950/attention/sparse_mla_fp8.py|$_A/base/sparse_mla_fp8.py")
