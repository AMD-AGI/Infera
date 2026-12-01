#!/usr/bin/env bash
# One node for the fork #13 upstream validation; the job ends when validate.sh finishes.
#SBATCH --job-name=llying-f13-validate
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
#SBATCH --output=/perf_apps/liyingli/bench_agentx/vllm-p4d4-aus-20261127/logs/f13-validate-%j.out
srun --ntasks=1 --export=ALL bash /perf_apps/liyingli/bench_agentx/vllm-p4d4-aus-20261127/upstream-validate/fork13/validate.sh "${STEPS:-unit r1 r2 branches}"
