#!/usr/bin/env bash
# kfd_queues.sh OUT [INTERVAL] (12-14 23:53): read-only sampler of the GPU user-mode queues every process holds, for the
# #72394 overlap question (cr-E6: with rocprofiler's queue interception the split never overlaps; without it, it stops
# overlapping after a decode workload; one candidate is the hardware scheduler time-slicing queues once there are more
# of them than hardware slots). Every INTERVAL (15) s, one line per process with KFD queues: time, host PID, command
# name, then "gpu_id/type:count" from /sys/class/kfd/kfd/proc/PID/queues/*/{gpuid,type}. The header maps the job's GPU
# indices (KFD topology order) to gpu_id. Runs until killed.
out=$1 iv=${2:-15}
{
  echo "# $(date -u +%FT%TZ) $(hostname): KFD topology GPU index -> gpu_id"
  i=0
  for n in $(ls /sys/class/kfd/kfd/topology/nodes | sort -n); do
    g=$(cat /sys/class/kfd/kfd/topology/nodes/$n/gpu_id 2>/dev/null)
    [ -n "$g" ] && [ "$g" != 0 ] && { echo "# gpu $i gpu_id $g"; i=$((i + 1)); }
  done
} > "$out" 2>&1
while true; do
  t=$(date -u +%FT%TZ)
  for d in /sys/class/kfd/kfd/proc/*; do
    p=${d##*/}
    [ -d "$d/queues" ] || continue
    c=$(for q in "$d"/queues/*; do echo "$(cat "$q/gpuid" 2>/dev/null)/$(cat "$q/type" 2>/dev/null)"; done | sort | uniq -c |
      awk '{printf "%s:%s ", $2, $1}')
    [ -n "$c" ] && echo "$t pid $p $(cat /proc/$p/comm 2>/dev/null) $c"
  done >> "$out" 2>&1
  sleep "$iv"
done
