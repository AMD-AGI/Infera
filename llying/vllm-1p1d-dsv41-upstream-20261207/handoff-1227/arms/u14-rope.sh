# u14 (12-13) = u13 + fused Q RoPE as overlays on the fixed image (w/overlay/rope, SOURCE): the vLLM PR branch
# llying/dsv41-smla-fused-q-rope (3a1ed17873) cherry-picked on the image's own PR stack (applies cleanly; 4 files), and the
# rebased aiter#7997 (2 files over the image's aiter v0.1.30.post2). Steps of >= 2048 tokens (P's full steps) hand the raw
# bf16 q to the aiter sparse MLA, which rotates and casts it on its Q load. Old recipe counterpart: p_smla_rope.
source /shared_nfs/liyingli/vllm-pd-dpsk/w-up/arms/u13-lpt.sh
_o=/shared_nfs/liyingli/vllm-pd-dpsk/w-up/overlay/rope
_ad=/usr/local/lib/python3.14/dist-packages/aiter/ops/triton
for _f in vllm/_aiter_ops.py vllm/envs.py vllm/models/deepseek_v4/amd/rocm.py vllm/models/deepseek_v41/amd/rocm.py; do
    EXTRA_MOUNTS="$EXTRA_MOUNTS $_o/vllm/${_f//\//_}:/opt/vllm/$_f:ro"
done
EXTRA_MOUNTS="$EXTRA_MOUNTS $_o/aiter/sparse_mla.py:$_ad/attention/sparse_mla.py:ro"
EXTRA_MOUNTS="$EXTRA_MOUNTS $_o/aiter/sparse_mla_fp8.py:$_ad/_gluon_kernels/gfx950/attention/sparse_mla_fp8.py:ro"
export EXTRA_MOUNTS
