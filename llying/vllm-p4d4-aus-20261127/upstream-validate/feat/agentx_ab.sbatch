#!/usr/bin/env bash
#SBATCH --job-name=llying-agentx-ab
#SBATCH --partition=Compute-DCPT
#SBATCH --account=emad
#SBATCH --qos=batch
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=128
#SBATCH --mem=0
#SBATCH --exclusive
#SBATCH --time=10:00:00
#SBATCH --exclude=smci355-ccs-aus-n02-21
#SBATCH --output=/perf_apps/liyingli/bench_agentx/vllm-p4d4-aus-20261127/logs/agentx-ab-%j.out
srun --ntasks=1 bash -c 'left=$(docker ps -q); [ -n "$left" ] && { docker ps --format "removing leftover {{.Names}} ({{.Image}})"; docker rm -f $left >/dev/null; }; bash /perf_apps/liyingli/bench_agentx/vllm-p4d4-aus-20261127/upstream-validate/feat/agentx_ab.sh "$ITEMS"'
