#!/usr/bin/env bash
# Node side (lead 12-05): indexer gate ONLY (no arms) with a fresh node-local copy of overlay6_0523_idx, GPU 0.
# Waits until after_alk9.sh has exited and no PD/gate container runs. Usage: gate_only.sh <job> <copy name, e.g. gate_idx4>
set -uo pipefail
K=$(cd "$(dirname "$0")" && pwd); source "$K/env.sh"
JOB=${1:?job}; NAME=${2:?copy name}
mkdir -p "$RES"; exec > >(tee -a "$RES/gate_only_$NAME.log") 2>&1
while pgrep -f "after_alk9.sh|combined.sh" > /dev/null; do sleep 20; done
while docker ps --format '{{.Names}}' | grep -qE '^yihou-dsv41-(s16-|idxsmk-)'; do sleep 20; done
G=$LOC/overlay/$NAME; O=$RES/$NAME
[ -e "$G" ] && { say "REFUSE: $G exists"; exit 9; }
mkdir -p "$O"; cp -a /shared_nfs/yihou/aklr_node_20261204/overlay6_0523_idx "$G"
say "gate-only start ($NAME), GATE_READY: $(head -c 200 "$G/GATE_READY" 2>/dev/null | tr '\n' ' ')"
OVL=$G IMG=$IMG GPU=0 OUT=$O bash "$G/smoke_idx_0523_run.sh" > "$O/gate_driver.log" 2>&1; rc=$?
say "gate-only rc=$rc last: $(tail -1 "$O/gate_driver.log")"
sync_results
