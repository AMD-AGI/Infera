#!/usr/bin/env bash
#SBATCH -J lyl-dsv41-winmet
#SBATCH -p amd-spur-v2
#SBATCH -N 1
#SBATCH -c 4
#SBATCH --mem 16G
#SBATCH -t 0:40:00
#SBATCH -D /tmp
#SBATCH -o /shared_nfs/liyingli/vllm-pd-dpsk/w-up/logs/winmet-%j.out
# sbatch --export=ALL,RUNS="run1 run2 ..." scripts/window_metrics.sbatch  (CPU only; profile_export is ~0.5 GB per run)
W=/shared_nfs/liyingli/vllm-pd-dpsk/w-up
for r in $RUNS; do
  f=$(ls $W/logs/$r/agentx-c*/result/conc_*/aiperf_artifacts/profile_export.jsonl 2>/dev/null | head -1)
  [ -n "$f" ] || { echo "== $r: no profile_export"; continue; }
  echo "== $r: $(python3 $W/scripts/window_metrics.py "$f" ${FROM_S:-1200} ${TO_S:-2400})" | tee -a $W/logs/window-metrics.txt
done
