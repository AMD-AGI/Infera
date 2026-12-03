#!/bin/bash
#SBATCH -J lyl-mc5584-diag
#SBATCH -p amd-spur-v2
#SBATCH -A amd-agentx
#SBATCH -q amd-burst-qos
#SBATCH -N 1
#SBATCH -c 8
#SBATCH --mem 32G
#SBATCH -t 00:30:00
#SBATCH -D /tmp
#SBATCH -o /shared_nfs/liyingli/upstream-prs/mooncake-5584-test/logs/diag-%j.out
T=/shared_nfs/liyingli/upstream-prs/mooncake-5584-test
srun -D /tmp bash -c "docker pull -q \$(cat $T/builds/rocm10-image.txt) >/dev/null; bash $T/diag2.sh $T/builds $T/logs/diag2.txt; exit 0"
