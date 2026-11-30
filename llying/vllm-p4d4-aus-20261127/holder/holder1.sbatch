#!/usr/bin/env bash
# One node for the rest of the P4D4 Pareto sweep: one queue runner; the job ends (releasing the node) once the queues
# have been empty for 10 minutes.
#SBATCH --job-name=llying-p4d4-sweep
#SBATCH --partition=Compute-DCPT
#SBATCH --account=emad
#SBATCH --qos=batch
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=128
#SBATCH --mem=0
#SBATCH --exclusive
#SBATCH --time=12:00:00
#SBATCH --exclude=smci355-ccs-aus-n02-21
#SBATCH --output=/perf_apps/liyingli/bench_agentx/vllm-p4d4-aus-20261127/logs/holder1-%j.out
export HOLDER_EXIT_WHEN_EMPTY=1
srun --ntasks=1 --kill-on-bad-exit=0 bash /perf_apps/liyingli/bench_agentx/vllm-p4d4-aus-20261127/holder/holder.sh
