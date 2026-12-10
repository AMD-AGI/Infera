#!/usr/bin/env bash
# Runs HERE. gpu-burn fallback on GPUs 6,7 ONLY while the node stages (crusoe releases a job after 30 min with every
# GPU <= 10% busy). Uses the gpu-burn skill's crusoe target; logs on crusoe NFS, scratch node-local. Needs $IMG on the
# node (node_prep.sh pulls it first). Stop it before validation/e2e uses GPUs 6,7.
# Usage: burn.sh <job> start|stop|status|report [duration_s=5400]
set -euo pipefail
K=$(cd "$(dirname "$0")" && pwd); source "$K/env.sh"
job=${1:?job}; act=${2:?start|stop|status|report}; dur=${3:-5400}
G=~/.claude/skills/gpu-burn/scripts/gpuburn.sh
export GPU_STRESS_DIR=$NFS/gpuburn GPU_STRESS_SCRATCH_DIR=$LOC/gpu-stress-scratch GPUBURN_IMAGE=$IMG
case $act in
  start) bash "$G" "crusoe:$job" start 6,7 "$IMG" --duration "$dur" --sample-interval 5 \
           --purpose "Keep the AKLR test node busy on GPUs 6,7 while the image and weights stage (crusoe idle rule)" ;;
  stop) bash "$G" "crusoe:$job" stop 6,7 ;;
  status) bash "$G" "crusoe:$job" status ;;
  report) bash "$G" "crusoe:$job" report 6,7 ;;
  *) echo "bad action $act"; exit 2 ;;
esac
