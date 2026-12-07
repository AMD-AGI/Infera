#!/usr/bin/env bash
#SBATCH -J lyl-sgm-probe
#SBATCH -p amd-spur-v2
#SBATCH -A amd-agentx
#SBATCH -q amd-burst-qos
#SBATCH -N 1
#SBATCH --gres=gpu:8
#SBATCH --exclusive
#SBATCH -t 00:05:00
#SBATCH -D /tmp
#SBATCH -o /home/liyingli/bench_agentx/sglang-main-20261203/logs/probe-%j.out
echo "probe on $(hostname -s) $(date -u +%FT%TZ)"
