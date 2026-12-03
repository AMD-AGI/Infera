#!/usr/bin/env bash
# Mooncake #5584 (HipGemAllocator, VMM import + review fixes) on one crusoe MI355X node (amdgpu 6.16.13, dma-buf only,
# no peer memory, ionic NICs that only reach their own rail). Runs inside a job allocation, on the node.
#   run_tests.sh OUT_DIR
# For each image in IMAGES: build the PR branch (tests), the PR branch without USE_HIP_DMABUF (nodmabuf) and upstream
# main (regress), then run the tests. Every step logs to OUT_DIR/<image-tag>/; the script always exits 0 (a failing
# job step ends a spur job) and writes OUT_DIR/summary.txt.
set -uo pipefail
T=$(cd "$(dirname "$0")" && pwd)
OUT=${1:?out dir}
mkdir -p "$OUT"
SRC_PR=${SRC_PR:-/shared_nfs/liyingli/upstream-prs/mooncake-5584}
NICS=${MC_TEST_NICS:-ionic_0}        # same-node RDMA only works within one NIC's rail
# Candidate images, first existing tag wins per line: the ROCm 10 nightly the new baseline uses and the recipe's ROCm 7.2.
ROCM10_TAGS=${ROCM10_TAGS:-"$(for d in $(seq 0 6); do date -u -d "-$d day" +v1.0.0-rocm10-mi35x-%Y%m%d; done)"}
ROCM72_IMAGE=${ROCM72_IMAGE:-lmsysorg/sglang-rocm:v0.5.22-rocm720-mi35x-20261018}
log() { echo "$(date -u +%FT%TZ) $*" | tee -a "$OUT/summary.txt"; }

# Node check (crusoe: docker can hang; GPUs must be idle).
log "node $(hostname) amdgpu $(cat /sys/module/amdgpu/version 2>/dev/null)"
code=$(curl -s -m 15 -o /dev/null -w %{http_code} --unix-socket /var/run/docker.sock http://localhost/images/json)
[[ "$code" == 200 ]] || { log "docker images/json -> $code, node unusable"; exit 0; }

# Sources on node-local disk (root in the container must read them).
W=/tmp/mc5584-$$
rm -rf "$W" && mkdir -p "$W"
git -C "$SRC_PR" archive --format=tar HEAD | (mkdir -p "$W/pr" && tar -x -C "$W/pr")
git -C "$SRC_PR" archive --format=tar upstream/main | (mkdir -p "$W/main" && tar -x -C "$W/main")
for d in pr main; do (cd "$W/$d" && git init -q && git add -A >/dev/null && git -c user.email=t@t -c user.name=t commit -qm src); done
log "PR $(git -C "$SRC_PR" rev-parse --short HEAD), upstream main $(git -C "$SRC_PR" rev-parse --short upstream/main)"
cp "$T/build_mc.sh" "$W/"

pull() {   # pull the first tag of $@ that exists; print it
    for img in "$@"; do
        timeout 1800 docker pull -q "$img" > /dev/null 2>&1 && { echo "$img"; return 0; }
    done
    return 1
}

run_image() {   # IMAGE
    local img=$1 tag=${1##*:} O="$W/out/${1##*:}"   # node-local: container root cannot write the shared dirs
    mkdir -p "$O" "$OUT/$tag"
    log "== $img $(docker image inspect -f '{{index .RepoDigests 0}}' "$img" 2>/dev/null)"
    local dr=(docker run --rm --network host --ipc host --device /dev/kfd --device /dev/dri --device /dev/infiniband
              --group-add "$(getent group video | cut -d: -f3)" --group-add "$(getent group render | cut -d: -f3)"
              --cap-add SYS_PTRACE --cap-add IPC_LOCK --security-opt seccomp=unconfined --ulimit memlock=-1:-1
              --shm-size 16g -v "$W:$W" -v "$O:$O" -e MC_TEST_NICS="$NICS" -e MC_GID_INDEX=1 --entrypoint bash "$img")
    "${dr[@]}" -c "python3 -c 'import torch, triton; print(torch.__version__, triton.__version__)'; \
        pip show amd-aiter mooncake-transfer-engine 2>/dev/null | grep -E '^(Name|Version)'; cat /opt/rocm/.info/version 2>/dev/null" \
        > "$O/versions.txt" 2>&1
    for mode in tests nodmabuf regress; do
        local src=pr; [[ $mode == regress ]] && src=main
        "${dr[@]}" -c "bash $W/build_mc.sh $W/$src $O/build-$mode $mode" > "$O/build-$mode.log" 2>&1
        log "  build $mode: rc=$?"
    done
    local B="$O/build-tests" N="$O/build-nodmabuf" R="$O/build-regress"
    # name|binary dir|env|gtest filter
    local runs=(
        "pr-vmm-allocator|$B|LD_LIBRARY_PATH=$B MC_HIP_GEM_ALLOCATOR=$B/hip_gem_allocator.so|hip_gem_allocator_test|"
        "pr-external-allocator|$B|LD_LIBRARY_PATH=$B MC_HIP_GEM_ALLOCATOR=$B/hip_gem_allocator.so MC_HIP_GEM_IMPORT=external|hip_gem_allocator_test|"
        "pr-pin|$B|LD_LIBRARY_PATH=$B|hip_gem_pin_test|"
        "nodmabuf-refuses|$N|LD_LIBRARY_PATH=$N MC_HIP_GEM_ALLOCATOR=$N/hip_gem_allocator.so|hip_gem_allocator_test|*RegistrationKeepsKfdFreeVram*"
    )
    for t in rdma_hip_kfd_pin_test hip_transport_test hip_stream_pool_test transport_uint_test; do
        runs+=("pr-$t|$B|LD_LIBRARY_PATH=$B|$t|" "main-$t|$R|LD_LIBRARY_PATH=$R|$t|")
    done
    for r in "${runs[@]}"; do
        IFS='|' read -r name dir env bin filter <<< "$r"
        [[ -x "$dir/$bin" ]] || { log "  $name: no binary"; continue; }
        local f=""; [[ -n "$filter" ]] && f="--gtest_filter=$filter"
        "${dr[@]}" -c "cd $dir && env $env timeout 1800 ./$bin $f" > "$O/$name.log" 2>&1
        local rc=$? res
        res=$(grep -E "^\[  (PASSED|FAILED|SKIPPED) " "$O/$name.log" | tr '\n' ' ')
        log "  $name: rc=$rc $res"
    done
    # nodmabuf: registration must fail with the refusal, not reach ibv_reg_mr
    grep -q "can only be registered through dma-buf, which this build" "$O/nodmabuf-refuses.log" \
        && log "  nodmabuf: refusal logged (expected)" || log "  nodmabuf: refusal NOT found"
    # Logs only (no binaries) back to the shared result dir.
    (cd "$O" && find . -name "*.log" -o -name "versions.txt" | tar -cf - -T - | tar -xf - -C "$OUT/$tag")
    docker run --rm -v "$W:$W" --entrypoint rm "$img" -rf "$O"
}

img=$(pull $(for t in $ROCM10_TAGS; do echo lmsysorg/sglang-rocm:$t; done)) && run_image "$img" || log "no ROCm 10 nightly among: $ROCM10_TAGS"
img=$(pull "$ROCM72_IMAGE") && run_image "$img" || log "cannot pull $ROCM72_IMAGE"
rm -rf "$W" 2>/dev/null
log "done"
exit 0
