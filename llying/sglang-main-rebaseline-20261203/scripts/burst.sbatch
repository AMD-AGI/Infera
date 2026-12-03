#!/bin/bash
# One node, its own queue (queue-burst/): bring-up, smoke and correctness gates on burst (preemptible: never long
# scoring). The queue runner exits when the queue stays empty, which ends the job.
#SBATCH -J lyl-sgm-burst
#SBATCH -p amd-spur-v2
#SBATCH -A amd-agentx
#SBATCH -q amd-burst-qos
#SBATCH -N 1
#SBATCH --gres=gpu:8
#SBATCH --exclusive
#SBATCH -t 04:00:00
#SBATCH -D /tmp
#SBATCH -o /home/liyingli/bench_agentx/sglang-main-20261203/logs/burst-%j.out
W=/home/liyingli/bench_agentx/sglang-main-20261203
code=$(curl -s -m 15 -o /dev/null -w %{http_code} --unix-socket /var/run/docker.sock http://localhost/images/json)
echo "$(date -u +%FT%TZ) job $SLURM_JOB_ID on $(hostname -s): amdgpu $(cat /sys/module/amdgpu/version) docker=$code"
[[ "$code" == 200 && -r $W/scripts/runner.sh ]] || { echo "node unusable"; exit 0; }
srun -D /tmp bash -c "bash $W/scripts/runner.sh $W/queue-burst; cd $W/kit && bash engine/down.sh > /dev/null 2>&1; exit 0"
