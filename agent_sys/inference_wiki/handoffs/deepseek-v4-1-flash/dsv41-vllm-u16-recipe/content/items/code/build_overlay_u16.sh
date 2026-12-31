#!/usr/bin/env bash
# Write the u16 overlay that u16-arm-config.sh mounts (see README.md): the ten vLLM files under OVERLAY_U16/vllm/ and
# the two aiter files in OVERLAY_ROPE. A throwaway container of the u16 image (build_image_u16.sh), with access to
# GitHub, patches its vLLM checkout with u16-overlay-vllm-fused-q-rope.diff, vllm-project/vllm 6e4f92e571's
# fp8_combine.py and pynccl.py (#72385) and u16-overlay-vllm-decode-moe-combine-overlap.diff, in that order; aiter's
# sparse_mla.py is v0.1.30.post2's plus u16-overlay-aiter-sparse-mla.diff, sparse_mla_fp8.py ROCm/aiter b7c8a1ccde9d's
# (#7997). It then checks the twelve files against the digests of the files the u16 runs mounted.
# Usage: OVERLAY_U16=<new dir> OVERLAY_ROPE=<new dir> bash build_overlay_u16.sh [TAG]
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TAG="${1:-infera-vllm-dsv41:rebuild-3e836a927fe5-nc0e35334-m89994346}"
: "${OVERLAY_U16:?a new or empty directory}" "${OVERLAY_ROPE:?a new or empty directory}"
mkdir -p "$OVERLAY_U16" "$OVERLAY_ROPE"
docker run --rm --entrypoint bash -v "$HERE:/kit:ro" -v "$(cd "$OVERLAY_U16" && pwd):/out/u16" \
    -v "$(cd "$OVERLAY_ROPE" && pwd):/out/rope" "$TAG" -euc '
FP8=6e4f92e5717dd71a2fa8cdbf17f361145023d7c6 POST2=1bba3f6fa03caf95ebc0001ecc570151de82b412
SMLA=b7c8a1ccde9d161fe38e4da68a28e88defdc9ee7 T=aiter/ops/triton
cd /opt/vllm
git apply /kit/u16-overlay-vllm-fused-q-rope.diff
git fetch -q --filter=blob:none origin refs/pull/72385/head && git merge-base --is-ancestor $FP8 FETCH_HEAD
git checkout -q $FP8 -- vllm/distributed/device_communicators/fp8_combine.py vllm/distributed/device_communicators/pynccl.py
git apply /kit/u16-overlay-vllm-decode-moe-combine-overlap.diff
for f in _aiter_ops.py envs.py distributed/device_communicators/{all2all,fp8_combine,pynccl}.py \
    model_executor/layers/fused_moe/{experts/rocm_aiter_moe,modular_kernel,prepare_finalize/naive_dp_ep}.py \
    models/deepseek_v4{1,}/amd/rocm.py; do install -D -m 644 "vllm/$f" "/out/u16/vllm/$f"; done
git init -q /tmp/aiter && cd /tmp/aiter && git remote add origin https://github.com/ROCm/aiter.git
git fetch -q --filter=blob:none --depth=1 origin $POST2 $SMLA
mkdir -p $T/attention && git show $POST2:$T/attention/sparse_mla.py > $T/attention/sparse_mla.py
git apply /kit/u16-overlay-aiter-sparse-mla.diff && cp $T/attention/sparse_mla.py /out/rope/sparse_mla.py
git show $SMLA:$T/_gluon_kernels/gfx950/attention/sparse_mla_fp8.py > /out/rope/sparse_mla_fp8.py
cd /out && sha256sum -c --quiet <<EOF
e07a06ca4bd5f32a95a1e530acb4ec90257114868fbaa6dbfe8f7a99f2615ce8  u16/vllm/_aiter_ops.py
e0c81b9abc1b69e1617668b699949364507df90e8372c34716d3d2d7f134c1d7  u16/vllm/envs.py
87a434b24fe05d89a2058450023785708bc72aec5d15ca0792747f07c216e241  u16/vllm/distributed/device_communicators/all2all.py
0bda5e214864e81f21edc0d89b234bb026c8ee731633f2c5d1750095cc890746  u16/vllm/distributed/device_communicators/fp8_combine.py
84ed53596a2b3a6926f807022119462dd2183c933b4b0c9ee2f228b826aef4d4  u16/vllm/distributed/device_communicators/pynccl.py
df669461032f0ca3a4b87f5560faca6f0702f86bef6cd670c2cb51ce97ae7808  u16/vllm/model_executor/layers/fused_moe/experts/rocm_aiter_moe.py
cc05fc2a0c1d5cbc09dfbeb4feb1e02dd0acf7905a4a989f240b378e02d75c85  u16/vllm/model_executor/layers/fused_moe/modular_kernel.py
8601bed805637329f80d0c6ea21dbfffa4f3c60759d6e496e0fded9758ff50a0  u16/vllm/model_executor/layers/fused_moe/prepare_finalize/naive_dp_ep.py
4220cd2cf8336bf83a2b4a8724f4e7521e18766f76157b681c85a670147428be  u16/vllm/models/deepseek_v41/amd/rocm.py
3c11aaf8a97b0351760a08e948dcac6c07f39ddc4fe50c3621cab4504d4d24fa  u16/vllm/models/deepseek_v4/amd/rocm.py
d1daf7e97f7f433898209016b82e599792d2e7f5b7fdd1bc3eeaef55ed15b301  rope/sparse_mla.py
7783e921514e5df85dc7233a6a85d8efbeecaf8a7e400ef14b0c880a0b9c7df9  rope/sparse_mla_fp8.py
EOF
'
echo "[overlay] OVERLAY_U16=$OVERLAY_U16 OVERLAY_ROPE=$OVERLAY_ROPE (twelve files, digests checked)"
