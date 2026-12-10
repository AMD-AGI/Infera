#!/usr/bin/env bash
# burn_node.sh start [duration_s=3600] | stop | status   (NODE side; gap kit v3b idle guard, 2026-12-09)
# Keeps GPUs 6,7 ONLY busy while every GPU could otherwise idle > 10 min (crusoe idle rule). Never any other GPU.
# Uses a copy of the gpu-burn skill (burn/stress_host.py + gpuburn.py + Dockerfile, sha256 in burn/SKILL_COPY.SHA256) in
# "local" mode with the run image. start records the experiment container names it started in $RES/burn/active.names;
# stop sends SIGTERM to each recorded container's main PID (docker inspect .State.Pid; the workload runs as our uid),
# waits <= 60 s, then docker stop <exact recorded name> if still running (our own containers only), and verifies.
# A failed start never fails the caller (exit 0, logged); a failed stop exits 1 (the caller must not start engines).
set -uo pipefail
K=$(cd "$(dirname "$0")" && pwd); source "$K/env.sh"
act=${1:?start|stop|status}; dur=${2:-3600}
GPUS=6,7   # hard-coded: user rule (12-05), never all 8
B=$RES/burn; mkdir -p "$B" "$LOC/gpu-stress-scratch"; N=$B/active.names
export GPU_STRESS_DIR=$NFS/gpuburn GPU_STRESS_SCRATCH_DIR=$LOC/gpu-stress-scratch GPUBURN_IMAGE=$IMG
run() { python3 -B "$K/burn/stress_host.py" local "$@"; }
case $act in
  start)
    if [ "${BURN:-1}" = 0 ]; then say "burn_node: BURN=0, not started"; exit 0; fi
    if [ -s "$N" ]; then say "burn_node: already active: $(tr '\n' ' ' < "$N")"; exit 0; fi
    out=$(timeout 300 bash -c 'python3 -B "$0/burn/stress_host.py" local start '"$GPUS"' "$1" --duration "$2" --sample-interval 5 \
      --purpose "gap kit v3b idle guard on GPUs 6,7 between steps (crusoe idle rule)"' "$K" "$IMG" "$dur" 2>&1); rc=$?
    echo "$out" >> "$B/start.log"
    grep -o '"container": "[^"]*"' <<< "$out" | cut -d'"' -f4 > "$N.tmp"; mv "$N.tmp" "$N"
    say "burn_node: start rc=$rc on GPUs $GPUS for ${dur}s; containers: $(tr '\n' ' ' < "$N")"
    exit 0 ;;
  stop)
    [ -s "$N" ] || { say "burn_node: nothing recorded as active"; exit 0; }
    for c in $(cat "$N"); do
      p=$(docker inspect -f '{{if .State.Running}}{{.State.Pid}}{{end}}' "$c" 2>/dev/null)
      [ -n "$p" ] && [ "$p" != 0 ] && kill -TERM "$p" 2>/dev/null && say "burn_node: SIGTERM pid $p ($c)"
    done
    for i in $(seq 1 30); do
      left=""; for c in $(cat "$N"); do [ "$(docker inspect -f '{{.State.Running}}' "$c" 2>/dev/null)" = true ] && left="$left $c"; done
      [ -z "$left" ] && break; sleep 2
    done
    for c in $left; do say "burn_node: $c still running after SIGTERM; docker stop"; timeout 60 docker stop "$c" > /dev/null 2>&1; done
    left=""; for c in $(cat "$N"); do [ "$(docker inspect -f '{{.State.Running}}' "$c" 2>/dev/null)" = true ] && left="$left $c"; done
    if [ -n "$left" ]; then say "burn_node: STILL RUNNING:$left"; exit 1; fi
    say "burn_node: stopped $(tr '\n' ' ' < "$N")"; mv "$N" "$B/stopped.$(stamp).names"; exit 0 ;;
  status) [ -s "$N" ] && cat "$N"; run status | head -3 ;;
  *) echo "bad action $act"; exit 2 ;;
esac
