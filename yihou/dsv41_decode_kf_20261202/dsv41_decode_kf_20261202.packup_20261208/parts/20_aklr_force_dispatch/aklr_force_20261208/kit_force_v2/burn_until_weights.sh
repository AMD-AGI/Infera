#!/usr/bin/env bash
# Node side: wait until the weights are staged ($MODEL/.complete), then stop our gpu-burn containers (yihou-gpu-stress-*)
# at once, before combined.sh (30 s poll) starts the smoke engines. Stops only containers whose name starts with yihou-gpu-stress-.
K=$(cd "$(dirname "$0")" && pwd); source "$K/env.sh"
until [ -f "$MODEL/.complete" ]; do sleep 2; done
for c in $(docker ps --format '{{.Names}}' | grep '^yihou-gpu-stress-'); do docker stop -t 5 "$c" > /dev/null && say "stopped $c"; done
say "weights staged; burn stopped"
