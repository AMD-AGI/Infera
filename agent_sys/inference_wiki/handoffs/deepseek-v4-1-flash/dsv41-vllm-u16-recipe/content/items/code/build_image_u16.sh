#!/usr/bin/env bash
# Rebuild the u16 engine image (recorded tag infera-vllm-dsv41:3e836a927fe5-nc0e35334-m89994346-p2d4969d1); see README.md.
# Derived from Infera 3e836a927fe5 examples/vllm_1p1d_dsv41_flash/build_image.sh (VLLM_SOURCE=main) with the values it
# computed written out: the recorded build printed vLLM 0.35.0rc1.dev376+g899943466 and amd-kernels v20261203.00+f439e0c;
# on 2026-12-30 the GitHub API gave 34 commits from the nightly's vLLM to VLLM_COMMIT, and vLLM's docker/Dockerfile.rocm at
# VLLM_COMMIT pins that amd-kernels tag.
#   INFERA, CTX as for the shared recipe; docker with access to GitHub, Docker Hub and PyPI.
#   CONTEXT_ONLY=1 assemble CTX and stop.
# Usage: INFERA=<clone> CTX=<dir> bash build_image_u16.sh [TAG]
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SHARED="$HERE/../../../../dsv41-original-pd-queue-sweep/content/items/code"
: "${CTX:?a new or empty directory for the build context}"
CONTEXT_ONLY=1 bash "$SHARED/build_image.sh"
patch -p1 --batch --fuzz=0 --no-backup-if-mismatch -d "$CTX" -i "$HERE/u16-infera.diff"
cp "$HERE/Dockerfile.vllm-main.dsv41" "$CTX/deploy/docker/Dockerfile.vllm-main.dsv41"
mkdir -p "$CTX/examples/vllm_1p1d_dsv41_flash"
cp "$HERE/vllm-prs.txt" "$HERE/vllm-pr69230-net.diff" "$CTX/examples/vllm_1p1d_dsv41_flash/"
if [ "${CONTEXT_ONLY:-0}" = 1 ]; then echo "[build] context ready: $CTX"; exit 0; fi

NIGHTLY_IMAGE=vllm/vllm-openai-rocm:nightly-c0e35334b8c4c904f45bd41eea3035a6634377d4@sha256:46ec9cdee83e7dc01e7557d38f3e1923e149c93bd968446f8d3abf0c1de002c1
VLLM_COMMIT=899943466f2da961fc8b31da38a951547966b749
VLLM_VERSION=0.35.0rc1.dev376+g899943466
AMD_KERNELS_TAG=v20261203.00+f439e0c
BASE_TAG="${BASE_TAG:-infera-vllm-base:rebuild-nc0e35334-m89994346}"
TAG="${1:-infera-vllm-dsv41:rebuild-3e836a927fe5-nc0e35334-m89994346}"
echo "[build] vLLM base $BASE_TAG: $NIGHTLY_IMAGE, vllm $VLLM_COMMIT ($VLLM_VERSION), amd-kernels $AMD_KERNELS_TAG"
DOCKER_BUILDKIT=1 docker build -f "$CTX/deploy/docker/Dockerfile.vllm-main.dsv41" \
    --build-arg NIGHTLY_IMAGE="$NIGHTLY_IMAGE" --build-arg VLLM_COMMIT="$VLLM_COMMIT" \
    --build-arg VLLM_VERSION="$VLLM_VERSION" --build-arg AMD_KERNELS_TAG="$AMD_KERNELS_TAG" \
    -t "$BASE_TAG" "$CTX"
echo "[build] infera 0.3.4.dev97 (3e836a927fe5) -> $TAG"
DOCKER_BUILDKIT=1 docker build -f "$CTX/deploy/docker/Dockerfile.vllm.dsv41" \
    --build-arg VLLM_BASE_IMAGE="$BASE_TAG" --build-arg VLLM_PATCH_SET=none \
    --build-arg INFERA_VERSION=0.3.4.dev97 --build-arg INFERA_COMMIT=3e836a927fe5 \
    -t "$TAG" "$CTX"
docker run --rm --entrypoint cat "$TAG" /opt/infera/BUILD_INFO
docker run --rm --entrypoint cat "$TAG" /opt/vllm/VLLM_BUILD_INFO
echo "$TAG"
