#!/usr/bin/env bash
# Keep scripts/monitor2.sh running: restart it (new output file, monitor2-current.txt relinked) whenever it exits.
# Start detached: setsid nohup bash scripts/monitor2_keepalive.sh > logs/monitor2-keepalive.txt 2>&1 < /dev/null &
W=/perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w
while true; do
    F=$W/logs/monitor2-$(date -u +%m%dT%H%M).txt
    ln -sfn "$F" "$W/logs/monitor2-current.txt"
    echo "$(date -u +%FT%TZ) starting monitor2 -> $F"
    bash "$W/scripts/monitor2.sh" > "$F" 2>&1 < /dev/null
    echo "$(date -u +%FT%TZ) monitor2 exited rc=$?; restarting in 10 s"
    sleep 10
done
