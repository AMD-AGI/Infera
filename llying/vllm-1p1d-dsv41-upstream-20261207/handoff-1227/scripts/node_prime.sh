#!/usr/bin/env bash
# node_prime.sh [KEEP_FREE_GB=300] [MAX_GB=1000]: run ONCE on a freshly allocated node, before the first engine bring-up.
# Two first runs on fresh nodes (d01 n06-25, d03 n04-29) had a 15-40% slower prefill all run long: _engram_lookup_kernel
# 21-69 ms instead of 4.5 ms and 26-33 M page migrations, while the next run on the same node was normal. Likely cause:
# the nodes started with 1-2.3 TB of page cache, so the Engram / UMBP HIP VMM host allocations met fragmented memory
# (small pages -> slow GPU access over PCIe). Here an anonymous allocation of (MemAvailable - KEEP_FREE_GB), touched
# page by page and interleaved over the NUMA nodes, makes the kernel drop the page cache; freeing it leaves large free
# blocks. No root needed. Prints MemFree / buff/cache before and after.
keep=${1:-300} max=${2:-1000}
# crusoe: the toucher runs in the job cgroup (--mem 1200G): touching more OOM-kills the job (377273, 12-02).
# Global page cache is still reclaimed, since node-wide free memory is what runs out.
free -g | head -2
avail=$(awk '/MemAvailable/ {print int($2/1048576)}' /proc/meminfo)
gb=$(( avail - keep )); (( gb > max )) && gb=$max; (( gb > 0 )) || { echo "nothing to do"; exit 0; }
echo "touching $gb GB"
numactl --interleave=all python3 - "$gb" <<'PY'
import mmap, sys, time
gb = int(sys.argv[1]); t = time.time(); bufs = []
for _ in range(gb):
    m = mmap.mmap(-1, 1 << 30, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
    for off in range(0, 1 << 30, 4096): m[off] = 1
    bufs.append(m)
print(f"touched {gb} GB in {time.time() - t:.0f} s", flush=True)
PY
sleep 5; free -g | head -2; grep -E "^(pgmigrate_success|compact_stall)" /proc/vmstat
