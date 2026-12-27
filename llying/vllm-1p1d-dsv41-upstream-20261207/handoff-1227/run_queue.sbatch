#!/usr/bin/env bash
#SBATCH -J lyl-dsv41-q
#SBATCH -p amd-spur-v2
#SBATCH -N 1
#SBATCH --gres gpu:4
#SBATCH -c 118
#SBATCH --mem 1200G
#SBATCH -D /tmp
#SBATCH -o /shared_nfs/liyingli/vllm-pd-dpsk/w-up/logs/job-%j.out
# One job = one node = one queue (crusoe: 4 GPUs = half a node, no idle holding). Node checks -> node_prep (weights to
# NVMe, image, trace dataset, RDMA preflight) -> node_prime when the page cache is large -> node_bench -> the entries of
# queue/$QUEUE one after another (scripts/queue_loop.sh) -> exit when the queue is empty. P = the two lower GPUs of the
# job, D = the two higher. Account / QOS / time on the command line:
#   sbatch -A amd-agentx -q amd-agentx-qos -t 2-00:00:00 -J lyl-dsv41-q-<queue> -x "$(paste -sd, exclude_nodes.txt)" \
#       --export=ALL,QUEUE=<queue> run_queue.sbatch
#   burst (preemptible, bring-up / gate checks): -A amd-hyperloom -q amd-burst-qos -t 6:00:00
W=/shared_nfs/liyingli/vllm-pd-dpsk/w-up
cd "$W" || { echo "node $(hostname -s) does not see $W"; exit 0; }
source scripts/env.sh
source scripts/node_check.sh
JOB=$SLURM_JOB_ID
echo "== $(ts) job $JOB ($SLURM_JOB_NAME, ${SLURM_JOB_ACCOUNT:-?}/${SLURM_JOB_QOS:-?}, resubmission ${RESUB:-0}) on $(hostname -s): QUEUE=${QUEUE:-} ROCR_VISIBLE_DEVICES=${ROCR_VISIBLE_DEVICES:-}"
[[ -n "${QUEUE:-}" && -d $W/queue/$QUEUE ]] || { echo "== no queue dir queue/${QUEUE:-}; ending the job"; exit 0; }
# The same queue may be submitted on two QOSes (12-03): if a running job already holds it, end before node prep.
_lj=$(cut -d' ' -f1 "$W/queue/$QUEUE/LOCK/job" 2>/dev/null)
if [[ -n "$_lj" && "$_lj" != "$JOB" ]] && squeue -h -j "$_lj" -o %T 2>/dev/null | grep -q RUNNING; then
    echo "== queue $QUEUE is held by running job $_lj; ending the job"; exit 0
fi
mapfile -t g < <(tr ',' '\n' <<<"${ROCR_VISIBLE_DEVICES:-${CUDA_VISIBLE_DEVICES:-${GPU_DEVICE_ORDINAL:-}}}" | grep -E '^[0-7]$' | sort -n)
(( ${#g[@]} == 4 )) || { echo "== the job did not name 4 GPUs (${g[*]:-none}); ending the job"; exit 0; }
export PREFILL_GPUS="${g[0]},${g[1]}" DECODE_GPUS="${g[2]},${g[3]}"
echo "-- prefill GPUs $PREFILL_GPUS, decode GPUs $DECODE_GPUS; co-tenants: $(squeue -w "$(hostname -s)" -h -o '%i:%u:%b:%C' 2>/dev/null | tr '\n' ' ')"
if ! node_ok; then
    resubmit "$W/run_queue.sbatch"
    echo "== node refused; ending the job"; exit 0
fi
rm_ours() { docker ps -a --format '{{.Names}}' | grep -E '^lyl-dsv41' | xargs -r docker rm -f > /dev/null 2>&1; rm -rf /dev/shm/lyl-dsv41-umbp; }
trap rm_ours EXIT TERM INT

bash scripts/node_prep.sh > "logs/job-$JOB-prep.log" 2>&1
tail -1 "logs/job-$JOB-prep.log"
grep -q "^prep ok" "logs/job-$JOB-prep.log" || { echo "== node_prep failed; ending the job"; exit 0; }

# Large page cache at start made the first run on a fresh node 15-40% slower on AUS (LOG: node_prime). Prime only our
# share when another job is on the node (never squeeze a co-tenant).
cache=$(free -g | awk '/Mem:/ {print $6}')
if (( cache > ${PRIME_ABOVE_GB:-500} )); then
    others=$(squeue -w "$(hostname -s)" -h -o %i 2>/dev/null | grep -vcx "$JOB")
    # 12-03 (E/010, v3-030): with keep=300 the leftover ~300 GB of page cache all sat on NUMA node 0, the prefill GPUs'
    # node, and that first round ran P 25% slow (fragmented memory for the Engram table). Alone on the node keep 50 GB.
    keep=300; (( others == 0 )) && keep=50
    # 12-05: keep=300 with a small co-tenant (G/010, H/010, I/010) still left the first round 5-20% slow (P or D). If the other
    # jobs hold <= 2 GPUs in total, keep only 100 GB free (their own RSS is not touched; only cached pages are evicted).
    ogpu=$(squeue -w "$(hostname -s)" -h -o '%i %b' 2>/dev/null | awk -v j="$JOB" '$1!=j {n=split($2,a,":"); s+=a[n]+0} END {print s+0}')
    (( others > 0 && ogpu <= 2 )) && keep=100
    # 12-08 (analysis/first-run-slowness): L/010 (co-tenant 4 GPUs, keep 300) was 9% slow for the whole hour, J/010 (alone,
    # keep 50) was not. Keep at most 100 GB with any co-tenant (only cached pages are evicted, never their RSS).
    (( keep > 100 )) && keep=100
    echo "-- $(ts) page cache ${cache} GB -> node_prime (keep ${keep} GB free, other jobs ${others})"
    # In a container, not bounded by the job cgroup: the in-job toucher is capped at 1000 GB and left 729 GB of page cache
    # on v3-231; the first rounds on crusoe nodes then ran with P 25-29% slower (A / B baselines, 12-02).
    bash scripts/node_prime_ctr.sh "$keep" > "logs/job-$JOB-prime.log" 2>&1
    { echo "== buddyinfo after prime"; cat /proc/buddyinfo; grep -h -E " (MemFree|FilePages):" /sys/devices/system/node/node*/meminfo; } >> "logs/job-$JOB-prime.log" 2>&1
    # 12-09 (user): compact host memory once before launch (compaction_proactiveness=0 on these nodes; O/010 first run
    # 19% slow with node 1 at 1.2 TB free but ~73 GB in 4 MiB blocks). Privileged container = no host root needed.
    if [[ ${NODE_COMPACT:-1} == 1 ]]; then
        t0c=$SECONDS
        timeout 900 docker run --rm --privileged --network none --entrypoint sh "$IMAGE" -c 'sync; echo 1 > /proc/sys/vm/compact_memory' > /dev/null 2>&1
        { echo "== compact_memory rc=$? in $((SECONDS - t0c)) s; buddyinfo after compaction"; cat /proc/buddyinfo; } >> "logs/job-$JOB-prime.log" 2>&1
        echo "-- $(date -u +%FT%TZ) compact_memory in $((SECONDS - t0c)) s"
    fi
    tail -3 "logs/job-$JOB-prime.log"
fi
# 12-09: first-run slowness follows host memory fragmentation (analysis/first-run-slowness): O/010 on v3-075 (NUMA 1 had only
# ~73 GB free in 4 MiB blocks after prime) ran 17.7% below its own later run O/050; Q/010 on v3-186 (~685-740 GB per NUMA
# node in 4 MiB blocks) was normal (848,053). Without root we cannot compact (docker-authz refuses --privileged), so refuse
# nodes whose smallest per-NUMA order-10 free memory is below MIN_O10_GB (not added to exclude_nodes.txt: it is transient).
o10=$(awk '$4=="Normal" {gb=$NF*4/1024; if (min=="" || gb<min) min=gb} END {printf "%d", min+0}' /proc/buddyinfo)
echo "-- $(ts) smallest per-NUMA free memory in 4 MiB blocks: ${o10} GB (need >= ${MIN_O10_GB:-0})"
if (( o10 < ${MIN_O10_GB:-0} )); then
    NODE_BUSY_OURS=1 resubmit "$W/run_queue.sbatch"
    echo "== host memory too fragmented for a fast first run; ending the job"; exit 0
fi
# 12-18: both legs put their Engram host tables in HIP VMM host memory on the GPUs' NUMA node and stop at a 5% reserve
# (vLLM engram_host_table.py), falling back to /dev/shm (INVALID round). Nodes that kept ~200-700 GB of unreclaimable
# shared memory after the prime had <= 1107 GB free there and fell back every time (v3-213, v3-020, v3-092, v3-202,
# v3-080); nodes with >= 1280 GB never did. GPUs 0-3 sit on NUMA node 0, 4-7 on node 1 (as the ionic NICs).
for nn in $(for x in "${g[@]}"; do echo $(( x < 4 ? 0 : 1 )); done | sort -u); do
    nf=$(awk '/MemFree:/ {printf "%d", $4 / 1048576}' "/sys/devices/system/node/node$nn/meminfo")
    ns=$(awk '/Shmem:/ {printf "%d", $4 / 1048576}' "/sys/devices/system/node/node$nn/meminfo")
    echo "-- $(ts) NUMA node $nn (our GPUs) MemFree ${nf} GB (need >= ${MIN_GPU_NUMA_FREE_GB:-1200}), Shmem ${ns} GB"
    if (( nf < ${MIN_GPU_NUMA_FREE_GB:-1200} )); then
        NODE_BUSY_OURS=1 resubmit "$W/run_queue.sbatch"
        echo "== NUMA node $nn has too little free memory for the Engram tables; ending the job"; exit 0
    fi
done

((${NODE_BENCH:-1})) && { PAIRS="$PREFILL_GPUS $DECODE_GPUS" GEMM_GPUS="$PREFILL_GPUS,$DECODE_GPUS" bash scripts/node_bench.sh "logs/job-$JOB-bench.txt"; grep -E "GB/s|TFLOP" "logs/job-$JOB-bench.txt" | head -12; }

cp scripts/queue_loop.sh "/tmp/queue_loop-$JOB.sh"
bash "/tmp/queue_loop-$JOB.sh" "$QUEUE"
echo "== $(ts) queue loop ended"
exit 0
