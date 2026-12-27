#!/usr/bin/env bash
#SBATCH -J lyl-dsv41-unit-env7b
#SBATCH -p amd-spur-v2
#SBATCH -N 1
#SBATCH --gres gpu:1
#SBATCH -c 16
#SBATCH --mem 128G
#SBATCH -D /tmp
#SBATCH -o /shared_nfs/liyingli/vllm-pd-dpsk/w-up/logs/job-%j.out
# scripts/unit_t4up2_env7b.sh on one GPU: the 7 environment failures of cr-T4UP2-unit-1217T0308 with the model cached and
# ray installed. Same two-QOS / lock / wait / take-over logic as scripts/unit_t4up2.sbatch (state in
# logs/t4/t4up2-env7b.state); the script has no passes to resume, so a copy that takes over runs it again in full:
#   cd w-up && X=$(paste -sd, exclude_nodes.txt)
#   sbatch -A amd-agentx -q amd-agentx-qos -t 2:00:00 -x "$X" scripts/unit_t4up2_env7b.sbatch
#   sbatch -A amd-agentx -q amd-burst-qos -t 2:00:00 -x "$X" scripts/unit_t4up2_env7b.sbatch
W=/shared_nfs/liyingli/vllm-pd-dpsk/w-up
cd "$W" || { echo "node $(hostname -s) does not see $W"; exit 0; }
source scripts/env.sh
me=$SLURM_JOB_ID
G=${ROCR_VISIBLE_DEVICES:-${CUDA_VISIBLE_DEVICES:-${GPU_DEVICE_ORDINAL:-}}}
echo "== $(ts) job $me (${SLURM_JOB_ACCOUNT:-?}/${SLURM_JOB_QOS:-?}) on $(hostname -s): GPUs ${G:-none}"
[[ $G =~ ^[0-7]$ ]] || { echo "== the job did not name one GPU; ending"; exit 0; }
M=$W/logs/t4/t4up2-env7b.state; mkdir -p "$M"
while :; do
    [[ -f $M/DONE ]] && { echo "== $(ts) already done ($(cat "$M/DONE")); ending"; exit 0; }
    mkdir "$M/LOCK" 2> /dev/null && break
    holder=$(cat "$M/LOCK/job" 2> /dev/null)
    if [[ -n $holder ]] && squeue -h -j "$holder" -o %T 2> /dev/null | grep -q RUNNING; then
        [[ -n ${said:-} ]] || { echo "== $(ts) held by running job $holder; waiting"; said=1; }
        sleep 60; continue
    fi
    echo "== $(ts) lock of job ${holder:-?} is stale; taking over"
    rm -rf "$M/LOCK"
done
echo "$me" > "$M/LOCK/job"
rm_ours() { docker ps -a --format '{{.Names}}' | grep -E '^lyl-dsv41-t4up2-env7b-' | xargs -r docker rm -f > /dev/null 2>&1; }
trap rm_ours EXIT
trap 'rm_ours; rm -rf "$M/LOCK"; exit 143' TERM INT
RESUME=0
if [[ -s $M/RUN ]]; then RUN=$(cat "$M/RUN"); RESUME=1; else RUN=cr-T4UP2-env7b-$(date -u +%m%dT%H%M); echo "$RUN" > "$M/RUN"; fi
GPUS=$G RUN=$RUN RESUME=$RESUME bash scripts/unit_t4up2_env7b.sh &
wait $!
rc=$?
echo "== $(ts) unit_t4up2_env7b.sh rc=$rc (RUN $RUN, RESUME $RESUME)"
if (( rc == 0 || rc == 1 )); then
    echo "$me $RUN rc=$rc" > "$M/DONE"
    rm -rf "$M/LOCK"
    for j in $(squeue -u "$USER" -h -n lyl-dsv41-unit-env7b -o %i 2> /dev/null); do [[ $j == "$me" ]] || scancel "$j"; done
else
    rm -rf "$M/LOCK"
fi
exit 0
