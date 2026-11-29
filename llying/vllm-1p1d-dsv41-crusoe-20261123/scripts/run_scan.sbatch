#!/usr/bin/env bash
#SBATCH -J lyl-dsv41-scan
#SBATCH -p amd-spur-v2
#SBATCH -A amd-hyperloom
#SBATCH -q amd-hyperloom-qos
#SBATCH -N 1
#SBATCH --gres gpu:4
#SBATCH -c 118
#SBATCH --mem 1200G
#SBATCH -t 08:00:00
#SBATCH -D /tmp
#SBATCH -o /home/liyingli/bench_agentx/vllm-dsv41-crusoe-20261123/logs/job-%j.out
# Concurrency scan on one node (run_pair3.sbatch with one arm and a list of points): node checks -> node_prep.sh ->
# scripts/pipeline16.sh with ARM at each CONC in CONCS (space-separated, default "704 768 832") -> remove our containers
# between points. Everything else (GATE, PROFILE_AT, EXTRA_INSTR, RUN_TAG, ...) applies to every point. About 2 h per point.
#   sbatch -x "$(paste -sd, exclude_nodes.txt)" --export=ALL,ARM=arms/<a>.sh,CONCS="704 768 832",... run_scan.sbatch
W=/home/liyingli/bench_agentx/vllm-dsv41-crusoe-20261123
cd "$W" || { echo "node $(hostname -s) does not see $W"; exit 0; }
source scripts/env.sh
source scripts/node_check.sh
JOB=$SLURM_JOB_ID
echo "== $(ts) job $JOB ($SLURM_JOB_NAME, resubmission ${RESUB:-0}) on $(hostname -s): ARM=${ARM:-} CONCS=${CONCS:-} GATE=${GATE:-} ROCR_VISIBLE_DEVICES=${ROCR_VISIBLE_DEVICES:-}"
[[ -n "${ARM:-}" ]] || { echo "== ARM is required; ending the job"; exit 0; }
mapfile -t g < <(tr ',' '\n' <<<"${ROCR_VISIBLE_DEVICES:-${CUDA_VISIBLE_DEVICES:-${GPU_DEVICE_ORDINAL:-}}}" | grep -E '^[0-7]$' | sort -n)
(( ${#g[@]} == 4 )) || { echo "== the job did not name 4 GPUs (${g[*]:-none}); ending the job"; exit 0; }
export PREFILL_GPUS="${g[0]},${g[1]}" DECODE_GPUS="${g[2]},${g[3]}"
echo "-- prefill GPUs $PREFILL_GPUS, decode GPUs $DECODE_GPUS; co-tenants: $(squeue -w "$(hostname -s)" -h -o '%i:%u:%b:%C' 2>/dev/null | tr '\n' ' ')"
if ! node_ok; then
    resubmit "$W/run_scan.sbatch"
    echo "== node refused; ending the job"; exit 0
fi
rm_ours() { docker ps -a --format '{{.Names}}' | grep -E '^lyl-dsv41' | xargs -r docker rm -f > /dev/null 2>&1; rm -rf /dev/shm/lyl-dsv41-umbp; }
trap rm_ours EXIT TERM INT

bash scripts/node_prep.sh > "logs/job-$JOB-prep.log" 2>&1
tail -1 "logs/job-$JOB-prep.log"
grep -q "^prep ok" "logs/job-$JOB-prep.log" || { echo "== node_prep failed; ending the job"; exit 0; }

for c in ${CONCS:-704 768 832}; do
    echo "== $(ts) point c$c: $ARM"
    env ARM="$ARM" CONC=$c GATE=${GATE:-1} RUN="pd1p1d-c$c-$(basename "$ARM" .sh)-${RUN_TAG:-scan}-$(date -u +%m%dT%H%M)" \
        bash scripts/pipeline16.sh > "logs/job-$JOB-pipeline-c$c.log" 2>&1
    echo "== $(ts) point c$c pipeline rc=$?: $(grep -a 'AgentX c[0-9]* rc' "logs/job-$JOB-pipeline-c$c.log" | tail -1 | grep -oE 'total tok/s/GPU [0-9,]+')"
    rm_ours
done
echo "== $(ts) done"
exit 0
