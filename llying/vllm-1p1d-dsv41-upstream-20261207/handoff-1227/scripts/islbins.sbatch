#!/usr/bin/env bash
#SBATCH -J lyl-dsv41-islbins
#SBATCH -p amd-spur-v2
#SBATCH -N 1
#SBATCH -c 4
#SBATCH --mem 16G
#SBATCH -t 0:30:00
#SBATCH -D /tmp
#SBATCH -o /shared_nfs/liyingli/vllm-pd-dpsk/w-up/logs/islbins-%j.out
W=/shared_nfs/liyingli/vllm-pd-dpsk/w-up
for r in cr-A-020-c30-c928-1202T1145 cr-030-k02-psmla-rope-c896-1202T1254; do
  f=$(ls $W/logs/$r/agentx-c*/result/conc_*/aiperf_artifacts/profile_export.jsonl | head -1)
  echo "== $r"; python3 $W/scripts/isl_time_bins.py "$f" 1200; python3 $W/scripts/isl_time_bins.py "$f" 600 | grep -E "min|whole"
done
