#!/usr/bin/env bash
# CPU-only half of the Mooncake #5584 tests (no GPU requested: the GPU-utilisation watchdog does not apply). On the node:
# pull the images, export the PR branch and upstream main, build them with build_mc.sh (tests / nodmabuf / regress) in
# each image, and leave the binaries under BUILDS/<image-tag>/ for test_all.sh. Always exits 0; see BUILDS/summary.txt.
#   build_all.sh BUILDS
set -uo pipefail
T=$(cd "$(dirname "$0")" && pwd)
OUT=${1:?builds dir}
mkdir -p "$OUT" && chmod 777 "$OUT"        # container root (root-squashed) writes here
SRC_PR=${SRC_PR:-/shared_nfs/liyingli/upstream-prs/mooncake-5584}
ROCM10_TAGS=${ROCM10_TAGS:-"$(for d in $(seq 0 6); do date -u -d "-$d day" +v1.0.0-rocm10-mi35x-%Y%m%d; done)"}
ROCM72_IMAGE=${ROCM72_IMAGE:-lmsysorg/sglang-rocm:v0.5.22-rocm720-mi35x-20261018}
log() { echo "$(date -u +%FT%TZ) $*" | tee -a "$OUT/summary.txt"; }
log "build job ${SLURM_JOB_ID:-} on $(hostname -s), $(nproc) CPUs"
# Run build_mc.sh from a snapshot: replacing the shared copy while a step reads it ends that step (Stale file handle).
snap=$OUT/.snap-${SLURM_JOB_ID:-$$}; mkdir -p "$snap" && cp "$T/build_mc.sh" "$snap/" && chmod -R a+rX "$snap"; BMC=$snap/build_mc.sh
code=$(curl -s -m 15 -o /dev/null -w %{http_code} --unix-socket /var/run/docker.sock http://localhost/images/json)
[[ "$code" == 200 ]] || { log "docker images/json -> $code, node unusable"; exit 0; }
W=$OUT/src && rm -rf "$W" && mkdir -p "$W" && chmod 777 "$W"
SRC_MAIN=${SRC_MAIN:-/shared_nfs/liyingli/upstream-prs/mooncake-main}   # worktree at upstream/main, submodules initialised
for pair in "pr:$SRC_PR" "main:$SRC_MAIN"; do
    d=$W/${pair%%:*}; mkdir -p "$d"
    # working tree with its submodules (git archive leaves extern/ empty), without .git (a worktree's .git points outside)
    tar -C "${pair#*:}" --exclude=.git --exclude=./build -cf - . | tar -x -C "$d"
    (cd "$d" && git init -q && git add -A > /dev/null && git -c user.email=t@t -c user.name=t commit -qm src)
done
chmod -R a+rwX "$W"
log "PR $(git -C "$SRC_PR" rev-parse --short HEAD), upstream main $(git -C "$SRC_MAIN" rev-parse --short HEAD)"
pull() { for img in "$@"; do timeout 1800 docker pull -q "$img" > /dev/null 2>&1 && { echo "$img"; return 0; }; done; return 1; }
build_image() {
    local img=$1 tag=${1##*:}; local O=$OUT/$tag
    mkdir -p "$O" && chmod 777 "$O"
    echo "$img $(docker image inspect -f '{{index .RepoDigests 0}}' "$img")" > "$O/image.txt"
    log "== $(cat "$O/image.txt")"
    for mode in tests nodmabuf regress; do
        local src=pr; [[ $mode == regress ]] && src=main
        docker run --rm --network host -v "$OUT:$OUT" --entrypoint bash "$img" \
            -c "bash $BMC $W/$src $O/build-$mode $mode" > "$O/build-$mode.log" 2>&1
        log "  build $mode: rc=$? $(ls "$O/build-$mode" 2>/dev/null | tr '\n' ' ' | cut -c1-200)"
    done
}
img=$(pull $(for t in $ROCM10_TAGS; do echo lmsysorg/sglang-rocm:$t; done)) && { echo "$img" > "$OUT/rocm10-image.txt"; build_image "$img"; } \
    || log "no ROCm 10 nightly among: $ROCM10_TAGS"
img=$(pull "$ROCM72_IMAGE") && build_image "$img" || log "cannot pull $ROCM72_IMAGE"
log "done"
exit 0
