#!/bin/bash
# One held node, one queue (queue/): long scoring and tuning on hyperloom (at most 1 node / 1 job on this QoS, the
# group keeps the rest for CI). The queue runner exits when the queue stays empty, which ends the job.
#SBATCH -J lyl-sgm-holder
#SBATCH -p amd-spur-v2
#SBATCH -A amd-hyperloom
#SBATCH -q amd-hyperloom-qos
#SBATCH -N 1
#SBATCH --gres=gpu:8
#SBATCH --exclusive
#SBATCH -t 12:00:00
#SBATCH --exclude=crsuse2-m2m-v3-196
#SBATCH -D /tmp
#SBATCH -o /home/liyingli/bench_agentx/sglang-main-20261203/logs/holder-%j.out
W=/home/liyingli/bench_agentx/sglang-main-20261203
code=$(curl -s -m 15 -o /dev/null -w %{http_code} --unix-socket /var/run/docker.sock http://localhost/images/json)
echo "$(date -u +%FT%TZ) job $SLURM_JOB_ID on $(hostname -s): amdgpu $(cat /sys/module/amdgpu/version) docker=$code"
[[ "$code" == 200 && -r $W/scripts/runner.sh ]] || { echo "node unusable"; exit 0; }
X=$(paste -sd, /home/liyingli/bench_agentx/pd-repro-20261116/exclude_nodes.txt)
export RESUBMIT=$W/scripts/holder.sbatch RESUBMIT_ARGS="-x $X -t 12:00:00"
srun -D /tmp --export=ALL bash -c "bash $W/scripts/runner.sh $W/queue; cd $W/kit && bash engine/down.sh > /dev/null 2>&1; exit 0"
