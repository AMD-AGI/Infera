#!/bin/bash
# Mooncake #5584 tests on one crusoe MI355X node. Submit from the login node:
#   sbatch -q <qos> [-x <exclude>] job.sbatch
#SBATCH -J lyl-mc5584
#SBATCH -p amd-spur-v2
#SBATCH -A amd-agentx
#SBATCH -N 1
#SBATCH --gres=gpu:8
#SBATCH --exclusive
#SBATCH -t 04:00:00
#SBATCH -D /tmp
#SBATCH -o /shared_nfs/liyingli/upstream-prs/mooncake-5584-test/logs/%j.out
T=/shared_nfs/liyingli/upstream-prs/mooncake-5584-test
OUT=$T/results/$(date -u +%Y%m%d-%H%M)-$SLURM_JOB_ID
mkdir -p "$OUT"
# A failing job step ends the job on spur: the script always exits 0 and reports through $OUT/summary.txt.
srun -D /tmp bash -c "bash $T/run_tests.sh $OUT; exit 0"
