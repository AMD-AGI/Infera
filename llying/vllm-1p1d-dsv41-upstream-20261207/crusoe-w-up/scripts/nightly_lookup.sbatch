#!/usr/bin/env bash
#SBATCH -J lyl-dsv41-nightly
#SBATCH -p amd-spur-v2
#SBATCH -N 1
#SBATCH --gres gpu:1
#SBATCH -c 4
#SBATCH --mem 16G
#SBATCH -t 00:20:00
#SBATCH -D /tmp
#SBATCH -o /shared_nfs/liyingli/vllm-pd-dpsk/w-up/logs/nightly-%j.out
# Which vLLM main commits have a ROCm nightly image (12-14): the login node cannot reach the Docker Hub API, so check
# `docker manifest inspect vllm/vllm-openai-rocm:nightly-<sha>` for the newest main commits (w-up/data/main-commits.txt,
# newest first) on a compute node. Read-only; nothing is pulled.
#   sbatch -A amd-agentx -q amd-burst-qos w-up/scripts/nightly_lookup.sbatch
echo "== $(date -u +%FT%TZ) $(hostname -s) job $SLURM_JOB_ID"
n=0
while read -r sha when; do
    if timeout 60 docker manifest inspect "vllm/vllm-openai-rocm:nightly-$sha" > /dev/null 2>&1; then
        echo "HAS  $sha $when"; n=$((n + 1))
    else
        echo "none $sha $when"
    fi
    (( n >= 3 )) && break
done < /shared_nfs/liyingli/vllm-pd-dpsk/w-up/data/main-commits.txt
echo "== done"
