#!/usr/bin/env bash
# Build the LD_PRELOAD helpers in instr/ (*.c -> *.so) inside the engine image, so they link against the image's
# glibc / HIP. Run on a compute node with docker:  bash scripts/build_instr_so.sh [IMAGE]
# Each .c file documents its own flags; this script uses the same ones.
set -euo pipefail
W="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
IMAGE="${1:-infera-vllm-dsv41:054985cc1e03-nightly-9c1d45c2}"
docker run --rm -v "$W/instr:/src" -w /src --entrypoint bash "$IMAGE" -c '
    set -e
    gcc -O2 -shared -fPIC -o abrt_bt.so abrt_bt.c
    gcc -shared -fPIC -O2 -o hostalloc_log.so hostalloc_log.c -ldl -lpthread
    gcc -shared -fPIC -O2 -o listen_backlog.so listen_backlog.c -ldl
    gcc -shared -fPIC -O2 -o mlockall.so mlockall.c
    gcc -shared -fPIC -O2 -o umbp_pinned_pool.so umbp_pinned_pool.c -ldl -lpthread
    gcc -shared -fPIC -O2 -o umbp_vmm_pool.so umbp_vmm_pool.c -ldl -lpthread
    gcc -shared -fPIC -O2 -o umbp_numa_bind.so umbp_numa_bind.c
    ls -la *.so'
