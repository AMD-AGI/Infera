#!/usr/bin/env bash
# node_prime_ctr.sh [KEEP_FREE_GB=300]: node_prime.sh's page-cache flush, run in a docker container so it is not bounded
# by the job's cgroup (--mem 1200G OOM-killed the in-job toucher at 1.2 TB, 377273; capped at 1000 GB it left 729 GB of
# page cache on v3-231). Touches MemAvailable - KEEP_FREE_GB of anonymous memory interleaved over the NUMA nodes, then
# frees it at once: the kernel drops page cache and leaves large free blocks for the HIP VMM host allocations (Engram,
# UMBP). Co-tenants' anonymous memory is never touched (only MemAvailable is used); their page cache may be dropped.
source "$(dirname "$0")/env.sh"
keep=${1:-300}
free -g | head -2
avail=$(awk '/MemAvailable/ {print int($2/1048576)}' /proc/meminfo)
gb=$(( avail - keep )); (( gb > 0 )) || { echo "nothing to do"; exit 0; }
echo "touching $gb GB in a container"
timeout 1800 docker run --rm --name lyl-dsv41-prime --network none --entrypoint bash "$IMAGE" -c '
    gb=$1
    run=(python3); command -v numactl > /dev/null && run=(numactl --interleave=all python3)
    "${run[@]}" - "$gb" <<"PY"
import mmap, sys, time
gb = int(sys.argv[1]); t = time.time(); bufs = []
for _ in range(gb):
    m = mmap.mmap(-1, 1 << 30, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
    for off in range(0, 1 << 30, 4096): m[off] = 1
    bufs.append(m)
print(f"touched {gb} GB in {time.time() - t:.0f} s", flush=True)
PY' _ "$gb"
sleep 5; free -g | head -2; grep -E "^(pgmigrate_success|compact_stall)" /proc/vmstat
for n in /sys/devices/system/node/node[0-9]*; do echo "$(basename $n): $(awk '/MemFree|FilePages/ {printf "%s %d GB  ", $3, $4/1048576}' $n/meminfo)"; done
