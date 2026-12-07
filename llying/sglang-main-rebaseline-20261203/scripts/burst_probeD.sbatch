#!/bin/bash
# One node, its own queue (queue-burst/): bring-up, smoke and correctness gates on burst (preemptible: never long
# scoring). The queue runner exits when the queue stays empty, which ends the job.
#SBATCH -J lyl-sgm-pd
#SBATCH -p amd-spur-v2
#SBATCH -A amd-agentx
#SBATCH -q amd-burst-qos
#SBATCH -N 1
#SBATCH --gres=gpu:8
#SBATCH --exclusive
#SBATCH -t 00:05:00
#SBATCH -D /tmp
#SBATCH -o /home/liyingli/bench_agentx/sglang-main-20261203/logs/probeD-%j.out
echo "D start $(hostname -s)"
code=$(curl -s -m 15 -o /dev/null -w %{http_code} --unix-socket /var/run/docker.sock http://localhost/images/json); echo "D docker=$code amdgpu $(cat /sys/module/amdgpu/version)"
