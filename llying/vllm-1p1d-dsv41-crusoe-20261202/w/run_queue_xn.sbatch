#!/usr/bin/env bash
#SBATCH -J lyl-dsv41-xq
#SBATCH -p amd-spur-v2
#SBATCH -N 2
#SBATCH --ntasks-per-node=1
#SBATCH --gres gpu:8
#SBATCH --exclusive
#SBATCH -D /tmp
#SBATCH -o /shared_nfs/liyingli/vllm-pd-dpsk/w/logs/job-%j.out
# Two-node queue runner (P8D8, 12-10): one job = two whole nodes = one queue, like run_queue.sbatch for one node.
# Node A = the batch node (prefill leg on PREFILL_GPUS + etcd + UMBP + router + AgentX client), node B = the other node
# (decode leg on DECODE_GPUS). Everything on B runs through `srun -N1 -n1 -w B --overlap` (scripts/xn_on.sh; no ssh
# between spur nodes; same call as the M0 test scripts/xnode_rdma.sbatch, whose #SBATCH header this copies).
# Steps: node_ok on both (refused -> resubmit excluding that node) -> node_prep on both in parallel (weights to each NVMe,
# images, GSM8K, trace dataset, kit RDMA preflight) -> node_prime + compaction + order-10 check on both -> the entries of
# queue/$QUEUE (scripts/queue_loop.sh with QL_PIPELINE=pipeline_xn.sh and XN_DECODE_NODE=B: containers on B are cleared
# around every entry) -> exit when the queue is empty. At exit our containers are removed on both nodes.
#   cd /shared_nfs/liyingli/vllm-pd-dpsk/w && sbatch -A amd-agentx -q amd-agentx-qos -t 16:00:00 -J lyl-dsv41-xq-<queue> \
#       -x "$(paste -sd, exclude_nodes.txt)" --export=ALL,QUEUE=<queue> run_queue_xn.sbatch
# Knobs (--export): XN_P_GPUS (0,1), XN_D_GPUS (0,...,7), NODE_BENCH (0; 1 = node_bench.sh on A's P GPUs), MIN_O10_GB (0 = off; 12-10 user: nodes are scarce, do not screen).
W=/shared_nfs/liyingli/vllm-pd-dpsk/w
cd "$W" || { echo "node $(hostname -s) does not see $W"; exit 0; }
source scripts/env.sh
JOB=$SLURM_JOB_ID
A=$(hostname -s)
# 12-10 (user): while bringing up two-node runs, a script/node-side error must not give the hard-to-get nodes back.
# xn_hold keeps the allocation up to XN_HOLD_MIN (120) min: touch queue/$QUEUE/RESUME to rerun this script (fresh copy
# from disk, i.e. after a fix) or queue/$QUEUE/RELEASE to end. XN_HOLD_MIN=0 restores the old "end the job" behaviour.
xn_hold() {
    local why=$1 m=${XN_HOLD_MIN:-40} f=$W/queue/$QUEUE i
    echo "$(ts) [queue $QUEUE job $JOB $A+${B:-?}] HOLD FAILED: $why; holding the nodes up to $m min (12-10 user: a GPU-idle watchdog cancels jobs after 50 min below 25% util) (touch $f/RESUME to rerun, $f/RELEASE to end)" | tee -a "$W/logs/summary.log"
    (( m > 0 )) || exit 0
    rm -f "$f/RESUME" "$f/RELEASE"
    for ((i = 0; i < m * 2; i++)); do
        [[ -e $f/RELEASE ]] && { rm -f "$f/RELEASE"; echo "== $(ts) released by RELEASE"; exit 0; }
        [[ -e $f/RESUME ]] && { rm -f "$f/RESUME"; echo "== $(ts) RESUME: rerunning run_queue_xn.sbatch"; XN_RESUMED=1 exec bash "$W/run_queue_xn.sbatch"; }
        sleep 30
    done
    echo "== $(ts) hold timed out; ending the job"; exit 0
}
if [[ -n "${XN_PAIR_B:-}" ]]; then
    # Cross-QOS pair (12-11, scripts/xn_pair.sh + run_queue_xnp.sbatch): this is a 1-node job; node B is the 1-node holder job
    # XN_B_JOBID, reached through `srun --jobid $XN_B_JOBID` (xn_on.sh, queue_loop.sh rm_remote).
    NODES=("$A" "$XN_PAIR_B")
    echo "-- cross-QOS pair: node B $XN_PAIR_B belongs to job ${XN_B_JOBID:?XN_B_JOBID} ($(squeue -h -j "$XN_B_JOBID" -o '%a/%q %T %L' 2>/dev/null))"
else
mapfile -t NODES < <(scontrol show hostnames "${SLURM_JOB_NODELIST:-}" 2>/dev/null)
((${#NODES[@]} == 2)) || mapfile -t NODES < <(timeout 120 srun -N2 --ntasks-per-node=1 --overlap hostname -s 2>/dev/null | sort -u)
fi
B=""; for n in "${NODES[@]}"; do [[ "${n%%.*}" != "$A" ]] && B=${n%%.*}; done
echo "== $(ts) job $JOB ($SLURM_JOB_NAME, ${SLURM_JOB_ACCOUNT:-?}/${SLURM_JOB_QOS:-?}, resubmission ${RESUB:-0}) nodes ${NODES[*]:-?}: A=$A (prefill) B=${B:-?} (decode) QUEUE=${QUEUE:-}"
[[ -n "${QUEUE:-}" && -d $W/queue/$QUEUE ]] || { echo "== no queue dir queue/${QUEUE:-}; ending the job"; exit 0; }
_lj=$(cut -d' ' -f1 "$W/queue/$QUEUE/LOCK/job" 2>/dev/null)
if [[ -n "$_lj" && "$_lj" != "$JOB" ]] && squeue -h -j "$_lj" -o %T 2>/dev/null | grep -q RUNNING; then
    echo "== queue $QUEUE is held by running job $_lj; ending the job"; exit 0
fi
[[ -n "$B" ]] || { echo "== could not name the second node (nodelist ${SLURM_JOB_NODELIST:-?}); ending the job"; exit 0; }
# Frozen copies on the shared FS (node B runs them too), so editing scripts/ never changes this job's node steps.
XB=$W/logs/job-$JOB-xnbin
mkdir -p "$XB" && cp scripts/xn_on.sh scripts/xn_node.sh "$XB/" || xn_hold "cannot copy the xn helpers to $XB"
XO=$XB/xn_on.sh XN=$XB/xn_node.sh
onB() { XN_ON_TIMEOUT=${XN_T:-5400} bash "$XO" "$B" "$*"; }
pb=$(XN_T=120 onB hostname -s 2>&1 | tail -1)
[[ "$pb" == "$B"* ]] || xn_hold "srun --overlap -w $B did not run there (got '$pb')"
mgmtip='ip -o -4 route get 8.8.8.8 | awk "{for (i = 1; i < NF; i++) if (\$i == \"src\") print \$(i + 1)}"'
IPA=$(bash -c "$mgmtip"); IPB=$(XN_T=120 onB "$mgmtip" 2>/dev/null | tail -1)
echo "-- data-plane IPs: A $IPA, B $IPB"
[[ -n "$IPA" && -n "$IPB" ]] || xn_hold "no IP for A ('$IPA') or B ('$IPB')"
export XN_NODE_A=$A XN_NODE_B=$B XN_IP_A=$IPA XN_IP_B=$IPB XN_DECODE_NODE=$B QL_PIPELINE=pipeline_xn.sh
export PREFILL_GPUS=${XN_P_GPUS:-0,1} DECODE_GPUS=${XN_D_GPUS:-0,1,2,3,4,5,6,7}
echo "-- prefill GPUs $PREFILL_GPUS on $A, decode GPUs $DECODE_GPUS on $B"

xn_resubmit() { # bad nodes... : exclude them (unless only busy with our own job) and submit this script again
    local n=${RESUB:-0} avoid tl drop=() v
    if [[ -n "${XN_B_JOBID:-}" ]]; then   # cross-QOS pair: xn_pair.sh resubmits both halves with their own account / QOS
        bash "$W/scripts/xn_pair.sh" resubmit "$@"; return 0
    fi
    (( n < 4 )) || { echo "== resubmitted $n times already; giving up"; return 0; }
    for v in "$@"; do
        [[ $v == *:busy-ours ]] && continue
        grep -qx "${v%%:*}" "$W/exclude_nodes.txt" || echo "${v%%:*}" >> "$W/exclude_nodes.txt"
    done
    avoid=$( (cat "$W/exclude_nodes.txt"; for v in "$@"; do echo "${v%%:*}"; done; squeue -u "$(id -un)" -h -t R,CG -o %N 2>/dev/null | xargs -r -n1 scontrol show hostnames 2>/dev/null) | grep -v '^$' | sort -u | paste -sd, -)
    for v in $(env | grep -oE '^(SLURM_[A-Z0-9_]+|ROCR_VISIBLE_DEVICES|CUDA_VISIBLE_DEVICES|GPU_DEVICE_ORDINAL|HIP_VISIBLE_DEVICES|PREFILL_GPUS|DECODE_GPUS|XN_[A-Z_]+|QL_PIPELINE)='); do
        drop+=(-u "${v%=}")
    done
    tl=$(squeue -h -j "$JOB" -o %l 2>/dev/null | tr -d ' '); [[ -z "$tl" || "$tl" == UNLIMITED ]] && tl=12:00:00
    ( cd "$W" && env "${drop[@]}" sbatch -J "${SLURM_JOB_NAME:-lyl-dsv41-xq}" -x "$avoid" -t "$tl" \
        ${SLURM_JOB_ACCOUNT:+-A "$SLURM_JOB_ACCOUNT"} ${SLURM_JOB_QOS:+-q "$SLURM_JOB_QOS"} \
        --export=ALL,RESUB=$((n + 1)),QUEUE=$QUEUE "$W/run_queue_xn.sbatch" ) 2>&1 | sed 's/^/== /'
}

# ---- node checks on both nodes --------------------------------------------------------------------------------
oka=$(bash "$XN" nodeok 2>&1 | tee "logs/job-$JOB-nodeok-$A.log" | tail -1)
okb=$(XN_T=600 onB "bash $XN nodeok" 2>&1 | tee "logs/job-$JOB-nodeok-$B.log" | tail -1)
echo "-- node_ok: $A ${oka#XN_NODEOK }, $B ${okb#XN_NODEOK }"
bad=()
[[ $oka == "XN_NODEOK ok" ]] || bad+=("$A:${oka#XN_NODEOK }")
[[ $okb == "XN_NODEOK ok" ]] || bad+=("$B:${okb#XN_NODEOK }")
if ((${#bad[@]})); then
    xn_resubmit "${bad[@]}"
    echo "== node(s) refused: ${bad[*]}; ending the job"; exit 0
fi
rm_ours() {
    docker ps -a --format '{{.Names}}' | grep -E '^lyl-dsv41' | xargs -r docker rm -f > /dev/null 2>&1; rm -rf /dev/shm/lyl-dsv41-umbp
    XN_T=300 onB "bash $XN cleanup" > /dev/null 2>&1
}
trap rm_ours EXIT TERM INT

# 12-10: a RESUME rerun skips node prep and host-memory prep (the nodes were prepared at job start). Job 403629's first
# RESUME ran memprep again and the whole job ended during it (memprep on B "Terminated", job COMPLETING).
if [[ ${XN_RESUMED:-0} == 1 ]]; then
    echo "-- $(ts) resumed: skipping node prep and memprep"
elif [[ ${XN_PAIR_PREPPED:-0} == 1 ]]; then
    echo "-- $(ts) cross-QOS pair: scripts/xn_pair.sh prepared both nodes while they waited; skipping node prep and memprep"
else
# ---- node prep on both, in parallel --------------------------------------------------------------------------------
bash "$XN" prep "$JOB" > "logs/job-$JOB-prep-A.txt" 2>&1 &
XN_T=7200 onB "bash $XN prep $JOB" > "logs/job-$JOB-prep-B.txt" 2>&1
wait
pa=$(tail -1 "logs/job-$JOB-prep-A.txt"); pbb=$(tail -1 "logs/job-$JOB-prep-B.txt")
echo "-- prep: $pa | $pbb"
[[ $pa == "prep ok"* && $pbb == "prep ok"* ]] || xn_hold "node_prep failed: $pa | $pbb"

# ---- host memory: prime + compaction + per-NUMA order-10 free memory, both nodes ----------------------------------
bash "$XN" memprep "$JOB" > "logs/job-$JOB-mem-A.txt" 2>&1 &
XN_T=3600 onB "bash $XN memprep $JOB" > "logs/job-$JOB-mem-B.txt" 2>&1
wait
o10a=$(grep -E '^XN_O10 ' "logs/job-$JOB-mem-A.txt" | tail -1 | cut -d' ' -f2); o10b=$(grep -E '^XN_O10 ' "logs/job-$JOB-mem-B.txt" | tail -1 | cut -d' ' -f2)
echo "-- $(ts) smallest per-NUMA free memory in 4 MiB blocks: $A ${o10a:-?} GB, $B ${o10b:-?} GB (need >= ${MIN_O10_GB:-0})"
bad=()
(( ${o10a:-0} >= ${MIN_O10_GB:-0} )) || bad+=("$A:busy-ours")
(( ${o10b:-0} >= ${MIN_O10_GB:-0} )) || bad+=("$B:busy-ours")
if ((${#bad[@]})); then
    # transient (fragmentation), so not added to exclude_nodes.txt -- as run_queue.sbatch
    xn_resubmit "${bad[@]}"
    echo "== host memory too fragmented for a fast first run on ${bad[*]}; ending the job"; exit 0
fi
fi
((${NODE_BENCH:-0})) && { PAIRS="$PREFILL_GPUS" GEMM_GPUS="$PREFILL_GPUS" bash scripts/node_bench.sh "logs/job-$JOB-bench.txt"; grep -E "GB/s|TFLOP" "logs/job-$JOB-bench.txt" | head -12; }

cp scripts/queue_loop.sh "/tmp/queue_loop-$JOB.sh"
bash "/tmp/queue_loop-$JOB.sh" "$QUEUE"
echo "== $(ts) queue loop ended"
if grep -qE "\[queue $QUEUE job $JOB [^]]*\] END .* rc=[1-9]" "$W/logs/summary.log"; then
    xn_hold "an entry of queue $QUEUE failed in this job (add/fix entries, then RESUME)"
fi
exit 0
