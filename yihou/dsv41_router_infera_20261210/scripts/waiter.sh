#!/bin/bash
# waiter.sh <run_tag> <node_tag>: exits on the first terminal or milestone marker of a go_rt run (watched from a16-19 over NFS).
T=$1; NT=$2; R=/perf_apps/yihou/dsv41_vllm_pd_20261119/runs; L=$R/chain/rt_$NT.log; seen=""
while true; do
  m=$( { grep -h -E "go_rt: done $T$" "$L" 2>/dev/null; grep -h -E "point .* rc=|died|not healthy|did not register|failed|smoke failed|stopped:" "$R/$T/s3.log" 2>/dev/null; } | tail -1)
  if [ -n "$m" ] && [ "$m" != "$seen" ]; then echo "$(date -u +%T) MARKER: $m"; exit 0; fi
  sleep 30
done
