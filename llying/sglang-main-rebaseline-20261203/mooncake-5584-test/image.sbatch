#!/bin/bash
# CPU-only: (1) the B0 engine image from the ROCm 10 Mooncake build; (2) the ROCm 7.2 Mooncake builds again (the first
# attempt lacked CLI11 and then lost its script to a Stale file handle).
#SBATCH -J lyl-mc5584-image
#SBATCH -p amd-spur-v2
#SBATCH -A amd-agentx
#SBATCH -q amd-burst-qos
#SBATCH -N 1
#SBATCH -c 64
#SBATCH --mem 128G
#SBATCH -t 04:00:00
#SBATCH -D /tmp
#SBATCH -o /shared_nfs/liyingli/upstream-prs/mooncake-5584-test/logs/image-%j.out
T=/shared_nfs/liyingli/upstream-prs/mooncake-5584-test
srun -D /tmp bash -c "bash /home/liyingli/bench_agentx/sglang-main-20261203/image/build_image_main.sh $T/builds; ROCM10_TAGS=skip-rocm10 bash $T/build_all.sh $T/builds; exit 0"
