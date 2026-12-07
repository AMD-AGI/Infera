#!/bin/bash
# One node, its own queue (queue-burst/): bring-up, smoke and correctness gates on burst (preemptible: never long
# scoring). The queue runner exits when the queue stays empty, which ends the job.
#SBATCH -J lyl-sgm-pc
#SBATCH -p amd-spur-v2
#SBATCH -A amd-agentx
#SBATCH -q amd-burst-qos
#SBATCH -N 1
#SBATCH --gres=gpu:8
#SBATCH --exclusive
#SBATCH -t 00:05:00
#SBATCH -D /tmp
#SBATCH -o /home/liyingli/bench_agentx/sglang-main-20261203/logs/probeC-%j.out
echo "C start $(hostname -s)"
srun -D /tmp hostname
echo "C srun rc=$?"
