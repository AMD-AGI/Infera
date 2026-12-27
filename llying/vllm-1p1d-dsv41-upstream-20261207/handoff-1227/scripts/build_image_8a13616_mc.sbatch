#!/usr/bin/env bash
#SBATCH -J lyl-dsv41-mcbuild
#SBATCH -p amd-spur-v2
#SBATCH -A amd-hyperloom
#SBATCH -q amd-burst-qos
#SBATCH -N 1
#SBATCH --gres gpu:1
#SBATCH -c 32
#SBATCH --mem 128G
#SBATCH -t 04:00:00
#SBATCH -D /tmp
#SBATCH -o /shared_nfs/liyingli/vllm-pd-dpsk/w-up/logs/job-%j.out
# Burst job for scripts/build_image_8a13616_mc.sh: Mooncake v0.3.14 + #4540 + #4541 over the 8a13616 engine image
# -> infera-vllm-dsv41:054985cc1e03-dsv41f-8a13616-mc4540 (+ tar/.info/.sitepkg in /shared_nfs/liyingli/images).
# ~30-60 min: docker load ~25 GB (if the node lacks the base), Mooncake build ~5 min, checks, docker save.
# Submit from the login node:
#   sbatch -x "$(paste -sd, /shared_nfs/liyingli/vllm-pd-dpsk/w-up/exclude_nodes.txt)" \
#       /shared_nfs/liyingli/vllm-pd-dpsk/w-up/scripts/build_image_8a13616_mc.sbatch
# Writes logs/mcbuild-<job>/{build.log,docker-build.log,verify.log,loop/} and one "MCBUILD ..." line in logs/summary.log.
W=/shared_nfs/liyingli/vllm-pd-dpsk/w-up
cd "$W" || { echo "node $(hostname -s) does not see $W"; exit 0; }
source scripts/env.sh
JOB=${SLURM_JOB_ID:-manual$$}
OUT=$W/logs/mcbuild-$JOB
mkdir -p "$OUT/bin"
# Frozen copies: editing scripts/ while this job runs cannot break it.
cp -r scripts/build_image_8a13616_mc.sh scripts/mc4540 scripts/xnode_mc.py scripts/ionic_counters.sh "$OUT/bin/" \
    || { echo "$(ts) MCBUILD job $JOB: FAILED: cannot copy scripts" >> logs/summary.log; exit 0; }
mapfile -t g < <(tr ',' '\n' <<<"${ROCR_VISIBLE_DEVICES:-${CUDA_VISIBLE_DEVICES:-${GPU_DEVICE_ORDINAL:-}}}" | grep -E '^[0-7]$' | sort -n)
export HIP_VISIBLE_DEVICES=${g[0]:-0}
echo "== $(ts) job $JOB on $(hostname -s): GPU $HIP_VISIBLE_DEVICES, log $OUT/build.log"
# The script bounds every step itself (load 2400 s, build 7200 s, checks 600-900 s, save 2400 s); this is the backstop.
MCDIR=$OUT/bin/mc4540 HELPERS=$OUT/bin OUT=$OUT timeout -k 60 13800 bash "$OUT/bin/build_image_8a13616_mc.sh" > "$OUT/build.log" 2>&1
rc=$?
last=$(grep -aE '^MCBUILD ' "$OUT/build.log" | tail -1)
[[ -n "$last" ]] || last="MCBUILD FAILED: no verdict (rc=$rc; $(tail -1 "$OUT/build.log" | cut -c1-200))"
echo "== $(ts) $last"
echo "$(ts) MCBUILD job $JOB $(hostname -s): ${last#MCBUILD } (logs/mcbuild-$JOB/build.log)" | cut -c1-900 >> logs/summary.log
exit 0
