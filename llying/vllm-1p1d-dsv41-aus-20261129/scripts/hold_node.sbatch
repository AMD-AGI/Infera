#!/usr/bin/env bash
#SBATCH -J llying-dsv41-opt
#SBATCH -p Compute-DCPT
#SBATCH -A emad
#SBATCH -q batch
#SBATCH -N 1
#SBATCH --gres=gpu:8
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH -t 1-00:00:00
#SBATCH -o /perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w/logs/hold-%j.out
# Holds one node for the DSV4.1 1P1D optimization rounds; the rounds run inside it with srun --overlap
# (scripts/run_aus.sh). On exit remove our containers so nothing is left on the node.
echo "$(date -u +%FT%TZ) holding $(hostname -s) job $SLURM_JOB_ID, amdgpu $(cat /sys/module/amdgpu/version)"
trap 'docker ps -a --format "{{.Names}}" | grep -E "^lyl-dsv41" | xargs -r docker rm -f; rm -rf /dev/shm/lyl-dsv41-umbp' EXIT TERM
sleep infinity & wait
