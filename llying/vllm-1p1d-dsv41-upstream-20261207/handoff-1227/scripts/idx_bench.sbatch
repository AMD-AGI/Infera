#!/usr/bin/env bash
#SBATCH -J lyl-dsv41-idxb
#SBATCH -p amd-spur-v2
#SBATCH -N 1
#SBATCH --gres gpu:1
#SBATCH -c 16
#SBATCH --mem 100G
#SBATCH -t 01:00:00
#SBATCH -D /tmp
#SBATCH -o /shared_nfs/liyingli/vllm-pd-dpsk/w-up/logs/idxb-%j.out
# scripts/idx_bench.sh on one GPU: the 12-07 (T4R), 12-14 (44d) and 12-25 (nightly) aiter side by side.
W=/shared_nfs/liyingli/vllm-pd-dpsk/w-up
trap 'docker rm -f lyl-dsv41-idxb > /dev/null 2>&1' EXIT TERM INT
echo "$(hostname -s) GPU ${ROCR_VISIBLE_DEVICES:-?}"
bash $W/scripts/idx_bench.sh "${ROCR_VISIBLE_DEVICES%%,*}" "$W/logs/idxb/${SLURM_JOB_ID}" ${IMGS:-infera-vllm-dsv41:20b31117e8d0-nc0e35334-m89994346-p95daf6e5 infera-vllm-dsv41:265a27ab5f87-n44d15cc4-m44d15cc4-p44d1ff7c vllm/vllm-openai-rocm@sha256:59fa59d672fc96b8a771e070bc4990b307d5b7995661430a6e8542d4c799e43a} &
wait $!
