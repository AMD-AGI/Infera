#!/usr/bin/env bash
#SBATCH -J lyl-dsv41-memdiag
#SBATCH -p amd-spur-v2
#SBATCH -N 1
#SBATCH --gres gpu:1
#SBATCH -c 4
#SBATCH --mem 8G
#SBATCH -t 00:20:00
#SBATCH -D /tmp
#SBATCH -o /shared_nfs/liyingli/vllm-pd-dpsk/w-up/diag/memdiag-%j-%N.out
# Read-only (12-18): what the ~200-700 GB of "shared" memory on the nodes whose Engram tables fell back to /dev/shm is,
# where it sits (NUMA node) and whose it is. Writes nothing on the node.
#   sbatch -A amd-agentx -q amd-burst-qos -w <node> w-up/diag/memdiag.sbatch
set -u
echo "== $(date -u +%FT%TZ) $(hostname -s) job ${SLURM_JOB_ID:-?}"
echo "== free -g"; free -g
echo "== /proc/meminfo"
grep -E "^(MemTotal|MemFree|MemAvailable|Buffers|Cached|Shmem|ShmemHugePages|ShmemPmdMapped|Unevictable|Mlocked|AnonPages|Mapped|KReclaimable|SReclaimable|SUnreclaim|HugePages_Total|HugePages_Free|Hugetlb|VmallocUsed|PageTables):" /proc/meminfo
echo "== per NUMA node"
for f in /sys/devices/system/node/node*/meminfo; do
    grep -E " (MemTotal|MemFree|FilePages|Shmem|Unevictable|Mlocked|AnonPages|KReclaimable|SUnreclaim):" "$f"
done
grep -H . /sys/devices/system/node/node*/hugepages/hugepages-*/nr_hugepages 2>/dev/null
echo "== ipcs -m (SysV shared memory: owner, bytes, nattch)"; ipcs -m
echo "== ipcs -m -p (creator / last pids)"; ipcs -m -p 2>/dev/null | head -60
echo "== tmpfs mounts"; findmnt -rn -t tmpfs -o TARGET,SIZE,USED 2>/dev/null | sort -k3 -h | tail -25
echo "== docker ps -a (all users)"; timeout 60 docker ps -a --format '{{.ID}} {{.Names}} {{.Status}} {{.Image}}' 2>&1 | head -40
echo "== GPU GTT / VRAM"
for c in /sys/class/drm/card*/device; do
    [ -r "$c/mem_info_gtt_used" ] || continue
    echo "$c numa=$(cat "$c/numa_node" 2>/dev/null) gtt_used_GB=$(( $(cat "$c/mem_info_gtt_used") >> 30 )) gtt_total_GB=$(( $(cat "$c/mem_info_gtt_total") >> 30 )) vram_used_GB=$(( $(cat "$c/mem_info_vram_used") >> 30 ))"
done
grep -H . /sys/module/ttm/parameters/* /sys/module/amdgpu/parameters/gttsize 2>/dev/null
echo "== processes by RSS"; ps -eo pid,user,rss,etime,comm --sort=-rss | head -25
echo "== processes per user"; ps -eo user= | sort | uniq -c | sort -rn | head -15
echo "== jobs on the node"; squeue -w "$(hostname -s)" -h -o '%i %u %b %M %j'
echo "== /dev/shm"; ls -la /dev/shm | head -30
echo "DIAG DONE"
