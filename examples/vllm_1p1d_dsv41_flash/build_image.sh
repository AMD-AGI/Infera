#!/usr/bin/env bash
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
# what: build the engine image for this kit from the current checkout (deploy/docker/Dockerfile.vllm.dsv41):
#       vLLM + this kit's vLLM changes + the GEM KV allocator + infera and its Rust router.
#       VLLM_SOURCE=main (default): a vLLM ROCm nightly whose vLLM is replaced by vllm-project/vllm at VLLM_COMMIT plus
#         the upstream PR commits in vllm-prs.txt (deploy/docker/Dockerfile.vllm-main.dsv41), then the kit layer.
#       VLLM_SOURCE=nightly: the plain nightly pinned in Dockerfile.vllm.dsv41 with the kit's anchor patches.
# why : the kit runs infera at THIS commit, not a release wheel, and every vLLM change it runs is an upstream PR commit;
#       the image records which ones (/opt/vllm/VLLM_BUILD_INFO, /opt/infera/BUILD_INFO, labels).
# how : on a node with docker:   bash build_image.sh [TAG]
#       Prints the tag on success. Copy to another node with `docker save | docker load` (no registry needed).
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
HERE="$REPO/examples/vllm_1p1d_dsv41_flash"
VLLM_SOURCE="${VLLM_SOURCE:-main}"
# The base pins: the nightly the kit layer and the vLLM-main base start from, and the vLLM commit.
NIGHTLY_IMAGE="${NIGHTLY_IMAGE:-vllm/vllm-openai-rocm:nightly-c0e35334b8c4c904f45bd41eea3035a6634377d4@sha256:46ec9cdee83e7dc01e7557d38f3e1923e149c93bd968446f8d3abf0c1de002c1}"
VLLM_COMMIT="${VLLM_COMMIT:-899943466f2da961fc8b31da38a951547966b749}"
commit="$(git -C "$REPO" rev-parse --short=12 HEAD)"
git -C "$REPO" diff --quiet HEAD -- infera rust deploy/docker pyproject.toml "$HERE/vllm-prs.txt" || commit="$commit-dirty"
# setuptools-scm's guess-next-dev from the last release tag: v0.3.3 + 7 commits -> 0.3.4.dev7.
desc="$(git -C "$REPO" describe --tags --long --match 'v[0-9]*' 2>/dev/null || echo v0.0.0-0-g0)"
base="${desc%-*-g*}"; base="${base#v}"; n="${desc%-g*}"; n="${n##*-}"
version="${base%.*}.$(( ${base##*.} + 1 )).dev$n"

if [ "$VLLM_SOURCE" = main ]; then
  nightly_sha="$(echo "$NIGHTLY_IMAGE" | sed -nE 's/.*:nightly-([0-9a-f]{40}).*/\1/p')"
  [ -n "$nightly_sha" ] || { echo "[build] NIGHTLY_IMAGE must be a nightly-<sha> tag" >&2; exit 1; }
  gh_api() { curl -fsSL --retry 3 "https://api.github.com/repos/vllm-project/vllm/$1"; }
  # vLLM's own version string for VLLM_COMMIT: the nightly's base version + the commits since it.
  cmp="$(gh_api "compare/$nightly_sha...$VLLM_COMMIT")"
  ahead="$(python3 -c 'import json,sys; d=json.load(sys.stdin); assert d["status"] in ("ahead","identical"), d["status"]; print(d["ahead_by"])' <<<"$cmp")"
  # The nightly's Rust frontend (vllm-rs) is reused: it only serves with VLLM_USE_RUST_FRONTEND=1, which the kit does not
  # set. Report what moved under rust/ since the nightly so a stale frontend is visible.
  drift="$(python3 -c 'import json,sys; print(" ".join(f["filename"] for f in json.load(sys.stdin)["files"] if f["filename"].startswith("rust/")))' <<<"$cmp")"
  [ -z "$drift" ] || echo "[build] note: rust/ changed since the nightly (reused vllm-rs is older): $drift"
  nightly_ver="$(docker run --rm --entrypoint python3 "$NIGHTLY_IMAGE" -c 'import vllm; print(vllm.__version__)')"
  vllm_version="$(python3 - "$nightly_ver" "$ahead" "${VLLM_COMMIT:0:9}" <<'PY'
import re, sys
v, ahead, sha = sys.argv[1:]
m = re.match(r"(.*\.dev)(\d+)\+g[0-9a-f]+", v)
print(f"{m.group(1)}{int(m.group(2)) + int(ahead)}+g{sha}")
PY
)"
  # amd-kernels as docker/Dockerfile.rocm pins it at VLLM_COMMIT.
  amd_kernels_tag="$(curl -fsSL --retry 3 "https://raw.githubusercontent.com/vllm-project/vllm/$VLLM_COMMIT/docker/Dockerfile.rocm" \
    | sed -nE 's/^ARG AMD_KERNELS_TAG="([^"]+)"/\1/p')"
  [ -n "$amd_kernels_tag" ] || { echo "[build] no AMD_KERNELS_TAG in docker/Dockerfile.rocm at $VLLM_COMMIT" >&2; exit 1; }
  prs="$(sed 's/#.*//' "$HERE/vllm-prs.txt" | awk 'NF {printf "%s%s", sep, $1; sep="."}')"
  prs_hash="$(sed 's/#.*//' "$HERE/vllm-prs.txt" | awk 'NF {$1=$1; print}' | sha1sum | cut -c1-8)"
  BASE_TAG="${BASE_TAG:-infera-vllm-base:n${nightly_sha:0:8}-m${VLLM_COMMIT:0:8}-p$prs_hash}"
  echo "[build] vLLM base $BASE_TAG: $NIGHTLY_IMAGE, vllm $VLLM_COMMIT ($vllm_version), amd-kernels $amd_kernels_tag, PRs ${prs:-none}"
  DOCKER_BUILDKIT=1 docker build -f "$REPO/deploy/docker/Dockerfile.vllm-main.dsv41" \
      --build-arg NIGHTLY_IMAGE="$NIGHTLY_IMAGE" --build-arg VLLM_COMMIT="$VLLM_COMMIT" \
      --build-arg VLLM_VERSION="$vllm_version" --build-arg AMD_KERNELS_TAG="$amd_kernels_tag" \
      -t "$BASE_TAG" "$REPO"
  TAG="${1:-infera-vllm-dsv41:${commit}-n${nightly_sha:0:8}-m${VLLM_COMMIT:0:8}-p$prs_hash}"
  base_args=(--build-arg VLLM_BASE_IMAGE="$BASE_TAG" --build-arg VLLM_PATCH_SET=none)
else
  base_image="$(sed -n 's/^ARG VLLM_BASE_IMAGE=//p' "$REPO/deploy/docker/Dockerfile.vllm.dsv41")"
  nightly="$(echo "$base_image" | sed -nE 's/.*:nightly-([0-9a-f]{8}).*/\1/p')"
  TAG="${1:-infera-vllm-dsv41:${commit}-nightly-${nightly:-base}}"
  base_args=()
fi

echo "[build] infera $version ($commit) -> $TAG"
DOCKER_BUILDKIT=1 docker build -f "$REPO/deploy/docker/Dockerfile.vllm.dsv41" "${base_args[@]}" \
    --build-arg INFERA_VERSION="$version" --build-arg INFERA_COMMIT="$commit" \
    -t "$TAG" "$REPO"
docker run --rm --entrypoint cat "$TAG" /opt/infera/BUILD_INFO
docker run --rm --entrypoint bash "$TAG" -c '[ -r /opt/vllm/VLLM_BUILD_INFO ] && cat /opt/vllm/VLLM_BUILD_INFO || true'
# The build has no GPU, so its self-check skips the one step that needs one; finish it here.
if [ -e /dev/kfd ]; then
  docker run --rm --entrypoint bash --device=/dev/kfd --device=/dev/dri \
    ${HIP_VISIBLE_DEVICES:+-e HIP_VISIBLE_DEVICES=$HIP_VISIBLE_DEVICES} "$TAG" /opt/infera/verify_vllm_dsv41_image.sh \
    | tail -2 | grep -q "VERIFY OK" || { echo "[build] GPU self-check FAILED for $TAG" >&2; exit 1; }
  echo "[build] GPU self-check OK"
fi
echo "$TAG"
