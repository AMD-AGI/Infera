#!/bin/bash
# auto_dprof.sh <tag> [at_min=8] [num_steps=10]: wait until the AgentX client of run <tag>-c320 reports "[realtime MM:" >= at_min
# in its profiling (scored) phase, then POST /start_profile to the D engine (:6200) and record when/where. Deletes nothing.
T=${1:?tag}; AT=${2:-8}; NS=${3:-10}
R=/shared_nfs/yihou/dsv41_vllm_pd_20261119/runs/$T; CL=$R-c320/bench/client.log; LOG=$R/auto_dprof.log
O=/tmp/prof/d_steady
for i in $(seq 1 1000); do
  m=$(tail -c 20000 $CL 2>/dev/null | tr '\r' '\n' | grep -aoE "\[realtime [0-9]+:[0-9]+ profiling\]" | tail -1 | grep -oE "[0-9]+:" | tr -d :)
  [ -n "$m" ] && [ "$m" -ge "$AT" ] && break
  sleep 15
done
{ date -u +%FT%TZ; echo "realtime minute $m; posting start_profile num_steps=$NS out=$O"
  grep -a "Decode batch" $R/d0/server.log | tail -4 | cut -c1-200
  curl -s -m 900 -X POST http://127.0.0.1:6200/start_profile -H 'Content-Type: application/json' \
    -d "{\"output_dir\": \"$O\", \"num_steps\": \"$NS\", \"activities\": [\"CPU\", \"GPU\"], \"profile_prefix\": \"d0\"}"
  echo; date -u +%FT%TZ; grep -a "Decode batch" $R/d0/server.log | tail -4 | cut -c1-200
  ls -la /mnt/m2m_nobackup/yihou/dsv41_sgl/$T/d0/tmp/prof/d_steady 2>&1; } >> $LOG 2>&1
