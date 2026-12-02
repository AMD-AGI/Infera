#!/usr/bin/env bash
#SBATCH --job-name=llying-quant-equiv
#SBATCH --partition=Compute-DCPT
#SBATCH --account=emad
#SBATCH --qos=batch
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=128
#SBATCH --mem=0
#SBATCH --exclusive
#SBATCH --time=00:45:00
#SBATCH --exclude=smci355-ccs-aus-n02-21
#SBATCH --output=/perf_apps/liyingli/bench_agentx/vllm-p4d4-aus-20261127/logs/quant-equiv-%j.out
srun --ntasks=1 bash -c 'left=$(docker ps -q); [ -n "$left" ] && { docker ps --format "removing leftover {{.Names}} ({{.Image}})"; docker rm -f $left >/dev/null; }; bash /perf_apps/liyingli/bench_agentx/vllm-p4d4-aus-20261127/upstream-validate/f1516/quant_equiv.sh'
