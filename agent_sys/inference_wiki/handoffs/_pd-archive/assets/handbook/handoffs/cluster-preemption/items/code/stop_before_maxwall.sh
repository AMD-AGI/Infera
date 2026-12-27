#!/usr/bin/env bash
# Run ON a held node. At <HH:MM UTC> (set it before the job's MaxWall, e.g. 24 h after start minus a margin),
# `docker stop` (never rm) every container of OURS on this node (literal name prefix ${PREFIX_BASE}<key>-),
# so nothing outlives the scheduler job. Desensitized copy of the campaign's watcher.
# Usage: stop_before_maxwall.sh <key> <HH:MM UTC>      (start it detached: setsid nohup ... &)
set -u
PREFIX_BASE=${PREFIX_BASE:-pd-mytask-}   # your own task-owned container prefix
K=$1; AT=$2
[[ "$K" =~ ^[0-9]{3}$ && "$AT" =~ ^[0-9]{2}:[0-9]{2}$ ]] || { echo "bad args"; exit 1; }
target=$(date -u -d "today $AT" +%s); now=$(date -u +%s)
(( target <= now )) && target=$(date -u -d "tomorrow $AT" +%s)
echo "$(date -u +%FT%TZ) armed: stop ${PREFIX_BASE}$K-* at $(date -u -d @$target +%FT%TZ)"
sleep $(( target - now ))
names=$(docker ps --format '{{.Names}}' | grep -E "^${PREFIX_BASE}$K-")
echo "$(date -u +%FT%TZ) stopping: $names"
[[ -n "$names" ]] && docker stop -t 30 $names
docker ps --format '{{.Names}}'
