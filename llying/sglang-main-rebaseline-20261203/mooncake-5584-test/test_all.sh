#!/usr/bin/env bash
# GPU half of the Mooncake #5584 tests: runs the binaries build_all.sh left in BUILDS/<image-tag>/ (no compiling here, so
# the GPUs are busy or the job is short). One crusoe MI355X node: amdgpu 6.16.13, dma-buf only, ionic NICs that only
# reach their own rail (same-node RDMA within one NIC). Always exits 0; see OUT/summary.txt.
#   test_all.sh BUILDS OUT
set -uo pipefail
B=${1:?builds dir} OUT=${2:?out dir}
mkdir -p "$OUT" && chmod 777 "$OUT"
NICS=${MC_TEST_NICS:-ionic_0}
log() { echo "$(date -u +%FT%TZ) $*" | tee -a "$OUT/summary.txt"; }
log "test job ${SLURM_JOB_ID:-} on $(hostname -s), amdgpu $(cat /sys/module/amdgpu/version 2>/dev/null), NICs $NICS"
code=$(curl -s -m 15 -o /dev/null -w %{http_code} --unix-socket /var/run/docker.sock http://localhost/images/json)
[[ "$code" == 200 ]] || { log "docker images/json -> $code, node unusable"; exit 0; }
for d in "$B"/*/; do
    [[ -f "$d/image.txt" ]] || continue
    img=$(awk '{print $1}' "$d/image.txt") tag=$(basename "$d") O=$OUT/$tag
    mkdir -p "$O" && chmod 777 "$O"
    # Run in the Infera image built on the same base when there is one (run-image.txt "<tag> <tar>"): it carries the
    # libionic ABI 4 provider these hosts need (the stock images' provider leaves RDMA unusable, TCP fallback).
    if [[ -s "$d/run-image.txt" ]]; then
        img=$(awk '{print $1}' "$d/run-image.txt"); tar=$(awk '{print $2}' "$d/run-image.txt")
        docker image inspect "$img" > /dev/null 2>&1 || timeout 1800 docker load -i "$tar" > /dev/null 2>&1
        docker image inspect "$img" > /dev/null 2>&1 || { log "cannot load $img from $tar"; continue; }
    else
        timeout 1800 docker pull -q "$img" > /dev/null 2>&1 || { log "cannot pull $img"; continue; }
    fi
    log "== built in $(cat "$d/image.txt"); run in $img"
    dr=(docker run --rm --network host --ipc host --device /dev/kfd --device /dev/dri --device /dev/infiniband
        --group-add "$(getent group video | cut -d: -f3)" --group-add "$(getent group render | cut -d: -f3)"
        --cap-add SYS_PTRACE --cap-add IPC_LOCK --security-opt seccomp=unconfined --ulimit memlock=-1:-1
        --shm-size 16g -v "$B:$B:ro" -v "$O:$O" -e MC_TEST_NICS="$NICS" -e MC_GID_INDEX=1 --entrypoint bash "$img")
    "${dr[@]}" -c "python3 -c 'import torch, triton; print(\"torch\", torch.__version__, \"triton\", triton.__version__)'; \
        pip show amd-aiter mooncake-transfer-engine 2>/dev/null | grep -E '^(Name|Version)'; cat /opt/rocm/.info/version 2>/dev/null; \
        ibv_devices 2>&1 | head -12" > "$O/versions.txt" 2>&1
    T=$d/build-tests N=$d/build-nodmabuf R=$d/build-regress
    runs=(
        "pr-vmm-allocator|$T|LD_LIBRARY_PATH=$T MC_HIP_GEM_ALLOCATOR=$T/hip_gem_allocator.so|hip_gem_allocator_test|"
        "pr-external-allocator|$T|LD_LIBRARY_PATH=$T MC_HIP_GEM_ALLOCATOR=$T/hip_gem_allocator.so MC_HIP_GEM_IMPORT=external|hip_gem_allocator_test|"
        "pr-pin|$T|LD_LIBRARY_PATH=$T|hip_gem_pin_test|"
        "nodmabuf-refuses|$N|LD_LIBRARY_PATH=$N MC_HIP_GEM_ALLOCATOR=$N/hip_gem_allocator.so|hip_gem_allocator_test|*RegistrationKeepsKfdFreeVram*"
    )
    for t in rdma_hip_kfd_pin_test hip_transport_test hip_stream_pool_test transport_uint_test; do
        runs+=("pr-$t|$T|LD_LIBRARY_PATH=$T|$t|" "main-$t|$R|LD_LIBRARY_PATH=$R|$t|")
    done
    for r in "${runs[@]}"; do
        IFS='|' read -r name dir env bin filter <<< "$r"
        [[ -x "$dir/$bin" ]] || { log "  $name: no binary $dir/$bin"; continue; }
        f=""; [[ -n "$filter" ]] && f="--gtest_filter=$filter"
        rocm_ld='/opt/rocm/lib:/opt/rocm/lib/rocm_sysdeps/lib:/opt/rocm/lib/llvm/lib'
        "${dr[@]}" -c "cd /tmp && env $env LD_LIBRARY_PATH=$dir:$rocm_ld\${LD_LIBRARY_PATH:+:\$LD_LIBRARY_PATH} timeout 900 $dir/$bin $f" > "$O/$name.log" 2>&1
        rc=$?
        log "  $name: rc=$rc $(grep -E '^\[  (PASSED|FAILED|SKIPPED) ' "$O/$name.log" | tr '\n' ' ')"
    done
    grep -q "can only be registered through dma-buf, which this build" "$O/nodmabuf-refuses.log" \
        && log "  nodmabuf: refusal logged (expected)" || log "  nodmabuf: refusal NOT found"
done
log "done"
exit 0
