#!/bin/bash
# GPU tests of Mooncake #5584 from the prebuilt binaries (short: pulls + tests only).
#SBATCH -J lyl-mc5584-test
#SBATCH -p amd-spur-v2
#SBATCH -A amd-agentx
#SBATCH -q amd-burst-qos
#SBATCH -N 1
#SBATCH --gres=gpu:8
#SBATCH --exclusive
#SBATCH -t 01:30:00
#SBATCH -D /tmp
#SBATCH -o /shared_nfs/liyingli/upstream-prs/mooncake-5584-test/logs/test-%j.out
T=/shared_nfs/liyingli/upstream-prs/mooncake-5584-test
srun -D /tmp bash -c "bash $T/test_all.sh $T/builds-r2 $T/results/$(date -u +%Y%m%d-%H%M)-$SLURM_JOB_ID; exit 0"
