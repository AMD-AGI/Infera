#!/usr/bin/env bash
# Rebuild the DeepSeek-V4.1 vLLM engine image of the 1P1D serving runs (see README.md next to this file).
# Derived from Infera 054985cc1e03 examples/vllm_1p1d_dsv41_flash/build_image.sh: the same docker build and
# BUILD_INFO labels, with the build context assembled from Infera main and release v0.3.4 plus the files here.
#   INFERA         an Infera clone that holds main commit 962845a65 and tag v0.3.4 (only read)
#   CTX            a new or empty directory for the build context
#   CONTEXT_ONLY=1 assemble CTX and stop (the u16 recipe builds on it)
#   INFERA_VERSION / INFERA_COMMIT  labels written to /opt/infera/BUILD_INFO (default: the 054985cc1e03 build's)
# Usage: INFERA=<clone> CTX=<dir> bash build_image.sh [TAG]
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
: "${INFERA:?an Infera clone with main commit 962845a65 and tag v0.3.4}"
: "${CTX:?a new or empty directory for the build context}"
BASE=962845a65c03e1195dab41ae9a2d97940a415a63
mkdir -p "$CTX"
[ -z "$(ls -A "$CTX")" ] || { echo "[build] CTX $CTX is not empty" >&2; exit 2; }
git -C "$INFERA" archive "$BASE" -- .dockerignore README.md pyproject.toml infera rust \
    deploy/docker/scripts/apt_mirror.sh | tar -x -C "$CTX"
for f in infera/engine/vllm/args.py infera/engine/vllm/gem_mooncake.py infera/server/__main__.py; do
  git -C "$INFERA" show "v0.3.4:$f" > "$CTX/$f"
done
mkdir -p "$CTX/deploy/docker/native" "$CTX/deploy/docker/patches/vllm-nightly" "$CTX/deploy/docker/patches/none"
git -C "$INFERA" show v0.3.4:deploy/docker/gem/hip_gem_alloc.c > "$CTX/deploy/docker/native/hip_gem_alloc.c"
for d in hip_gem_alloc.diff infera-dsv41-runtime.diff; do
  patch -p1 --batch --fuzz=0 --no-backup-if-mismatch -d "$CTX" -i "$HERE/$d"
done
cp "$HERE/Dockerfile.vllm.dsv41" "$CTX/deploy/docker/Dockerfile.vllm.dsv41"
cp "$HERE/pip_install_missing.py" "$CTX/deploy/docker/scripts/pip_install_missing.py"
cp "$HERE/vllm-9c1d45c2-mooncake-connector.diff" "$CTX/deploy/docker/patches/vllm-nightly/"
: > "$CTX/deploy/docker/patches/none/.keep"
if [ "${CONTEXT_ONLY:-0}" = 1 ]; then echo "[build] context ready: $CTX"; exit 0; fi

INFERA_VERSION="${INFERA_VERSION:-0.3.4.dev69}"
INFERA_COMMIT="${INFERA_COMMIT:-054985cc1e03}"
TAG="${1:-infera-vllm-dsv41:rebuild-054985cc1e03-nightly-9c1d45c2}"
echo "[build] infera $INFERA_VERSION ($INFERA_COMMIT) -> $TAG"
DOCKER_BUILDKIT=1 docker build -f "$CTX/deploy/docker/Dockerfile.vllm.dsv41" \
    --build-arg INFERA_VERSION="$INFERA_VERSION" --build-arg INFERA_COMMIT="$INFERA_COMMIT" \
    -t "$TAG" "$CTX"
docker run --rm --entrypoint cat "$TAG" /opt/infera/BUILD_INFO
echo "$TAG"
