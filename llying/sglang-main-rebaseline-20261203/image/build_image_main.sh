#!/usr/bin/env bash
# CPU-only: build the B0 engine image (Dockerfile.main) on top of the ROCm 10 nightly the Mooncake #5584 build used,
# with that build's Mooncake package, then save it to the shared image directory. Always exits 0; log lines go to
# $LOG (one per step).
#   build_image_main.sh MC_BUILDS_DIR
set -uo pipefail
I=$(cd "$(dirname "$0")" && pwd)
B=${1:?Mooncake builds dir (build_all.sh output)}
LOG=$I/build-image.log
INFERA=${INFERA:-/shared_nfs/liyingli/sglang-pd-glm/infera-main}
IMAGES=${IMAGES:-/shared_nfs/liyingli/images}
log() { echo "$(date -u +%FT%TZ) $*" | tee -a "$LOG"; }
base=$(cat "$B/rocm10-image.txt" 2>/dev/null) || { log "no rocm10-image.txt in $B"; exit 0; }
tag=${base##*:}; pkg=$B/$tag/build-tests/pkg
ls "$pkg"/engine*.so "$pkg"/hip_gem_allocator.so > /dev/null 2>&1 || { log "no Mooncake package in $pkg"; exit 0; }
mcsha=$(cat "$B/src/pr/.mc_sha" 2>/dev/null || git -C /shared_nfs/liyingli/upstream-prs/mooncake-5584 rev-parse --short HEAD)
infsha=$(git -C "$INFERA" rev-parse --short HEAD)
out="infera-sglang:main-${tag#v1.0.0-}-mc${mcsha}-inf${infsha}"
ctx=/mnt/m2m_nobackup/liyingli_main/image-ctx
rm -rf "$ctx" && mkdir -p "$ctx/deploy/docker/scripts" "$ctx/mc-pkg"
cp -a "$INFERA"/pyproject.toml "$INFERA"/README.md "$INFERA"/infera "$INFERA"/rust "$ctx"/
cp "$INFERA"/deploy/docker/scripts/infera_inject_host_ionic.sh "$ctx/deploy/docker/scripts/"
cp "$pkg"/* "$ctx/mc-pkg/"
# the engine module's own libraries (RUNPATH $ORIGIN): build_mc.sh leaves them next to the tests, not in pkg/
cp "$B/$tag"/build-tests/lib*.so "$ctx/mc-pkg/" 2>/dev/null
cp "$I"/Dockerfile.main "$I"/sglang-50938.python.diff "$ctx"/
log "building $out from $base (Mooncake pkg: $(ls "$ctx/mc-pkg" | tr '\n' ' '))"
docker build --build-arg BASE_IMAGE="$base" -t "$out" -f "$ctx/Dockerfile.main" "$ctx" > "$I/docker-build.log" 2>&1
rc=$?; log "docker build rc=$rc ($(tail -1 "$I/docker-build.log"))"
((rc == 0)) || exit 0
docker run --rm --entrypoint python3 "$out" -c 'import torch, sglang, mooncake.engine, infera; from mooncake.allocator import HipGemAllocator; print("imports ok", sglang.__version__)' >> "$LOG" 2>&1
tar=$IMAGES/${out//[:\/]/_}.tar
docker save "$out" -o "$tar.tmp" && mv "$tar.tmp" "$tar" && log "saved $tar ($(du -h "$tar" | cut -f1))" || log "docker save failed"
echo "$out $tar" > "$I/image-main.txt"
exit 0
