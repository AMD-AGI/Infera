#!/usr/bin/env bash
# Runs an `inferasim pareto` sweep so it can neither exhaust open files nor leave
# an agent waiting: caps the worker count, raises the soft open-file limit, and
# stops the sweep if it is still running after it reports completion.
#
# Usage: bash scripts/run_pareto.sh <out-dir> <inferasim pareto args, without --out-dir or --jobs>
# Env:   PARETO_JOBS       concurrent points (default 16)
#        PARETO_TIMEOUT_S  wall-clock limit in seconds (default 3600)
set -u

if [ $# -lt 2 ]; then
  echo "usage: bash scripts/run_pareto.sh <out-dir> <inferasim pareto args>" >&2
  exit 2
fi
out=$1
shift
jobs=${PARETO_JOBS:-16}
limit=${PARETO_TIMEOUT_S:-3600}
grace=30
mkdir -p "$out"
log="$out/pareto_run.log"

# Every in-flight point holds its own forked worker and pipes, and the default
# --jobs is half the CPU threads, so a 1024-file soft limit runs out on large hosts.
ulimit -Sn "$(ulimit -Hn)" 2>/dev/null || true

# Stops a process and everything it forked, children first.
stop_tree() {
  local child
  for child in $(ps -o pid= --ppid "$1" 2>/dev/null); do
    stop_tree "$child"
  done
  kill -TERM "$1" 2>/dev/null
}

inferasim pareto "$@" --out-dir "$out" --jobs "$jobs" >"$log" 2>&1 &
pid=$!

start=$(date +%s)
finished_at=""
while kill -0 "$pid" 2>/dev/null; do
  now=$(date +%s)
  if [ -z "$finished_at" ] && grep -q '^\[inferasim:pareto\] .* feasible of ' "$log"; then
    finished_at=$now
  fi
  # A forked worker can deadlock while exiting, after its point is done; the
  # sweep then writes every output but waits on that worker forever.
  if [ -n "$finished_at" ] && [ $((now - finished_at)) -ge "$grace" ]; then
    echo "run_pareto: the sweep finished but did not exit within ${grace} s; stopping it"
    stop_tree "$pid"
    break
  fi
  if [ $((now - start)) -ge "$limit" ]; then
    echo "run_pareto: no completion after ${limit} s; stopping it (add --resume to continue from the partial results)"
    stop_tree "$pid"
    break
  fi
  sleep 5
done
sleep 2
kill -KILL "$pid" 2>/dev/null
wait "$pid" 2>/dev/null
rc=$?

tail -n 8 "$log"
if [ -s "$out/pareto_points.json" ] && grep -q '^\[inferasim:pareto\] .* feasible of ' "$log"; then
  echo "run_pareto: sweep complete: $out/pareto_points.json"
  exit 0
fi
echo "run_pareto: sweep failed (exit $rc); full log: $log"
exit 1
