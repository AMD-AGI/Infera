#!/usr/bin/env bash
#SBATCH -J lyl-dsv41-build8a
#SBATCH -p amd-spur-v2
#SBATCH -N 1
#SBATCH --gres gpu:4
#SBATCH -c 118
#SBATCH --mem 1200G
#SBATCH -D /tmp
#SBATCH -o /shared_nfs/liyingli/vllm-pd-dpsk/w-up/logs/job-%j.out
# Build-only job for scripts/build_image_8a13616.sh (burst QOS; ~30-50 min: pull ~25 GB, build, self-check, save).
# queue/K/005-build-image.sh does the same inside the K bring-up job, so this is only needed for a separate build:
#   sbatch -A amd-hyperloom -q amd-burst-qos -t 3:00:00 -x "$(paste -sd, /shared_nfs/liyingli/vllm-pd-dpsk/w-up/exclude_nodes.txt)" \
#       /shared_nfs/liyingli/vllm-pd-dpsk/w-up/scripts/build_image_8a13616.sbatch
W=/shared_nfs/liyingli/vllm-pd-dpsk/w-up
cd "$W" || { echo "node $(hostname -s) does not see $W"; exit 0; }
source scripts/env.sh
JOB=$SLURM_JOB_ID
mapfile -t g < <(tr ',' '\n' <<<"${ROCR_VISIBLE_DEVICES:-${CUDA_VISIBLE_DEVICES:-${GPU_DEVICE_ORDINAL:-}}}" | grep -E '^[0-7]$' | sort -n)
export HIP_VISIBLE_DEVICES=${g[0]:-0}
echo "== $(ts) job $JOB on $(hostname -s): build with GPU $HIP_VISIBLE_DEVICES for the self-check"
bash scripts/build_image_8a13616.sh > "logs/build-8a13616-$JOB.log" 2>&1
tail -1 "logs/build-8a13616-$JOB.log"
echo "== $(ts) $(tail -1 "logs/build-8a13616-$JOB.log")" >> logs/summary.log
exit 0
