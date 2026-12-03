#!/bin/bash
# CPU-only (no --gres: the GPU watchdog does not apply): build Mooncake #5584 tests in the ROCm 10 / 7.2 images, then the
# B0 engine image (sglang-main-20261203/image) from the ROCm 10 build's Mooncake package.
#SBATCH -J lyl-mc5584-build
#SBATCH -p amd-spur-v2
#SBATCH -A amd-agentx
#SBATCH -q amd-burst-qos
#SBATCH -N 1
#SBATCH -c 64
#SBATCH --mem 128G
#SBATCH -t 04:00:00
#SBATCH -D /tmp
#SBATCH -o /shared_nfs/liyingli/upstream-prs/mooncake-5584-test/logs/build-%j.out
T=/shared_nfs/liyingli/upstream-prs/mooncake-5584-test
srun -D /tmp bash -c "bash $T/build_all.sh $T/builds; bash /home/liyingli/bench_agentx/sglang-main-20261203/image/build_image_main.sh $T/builds; exit 0"
