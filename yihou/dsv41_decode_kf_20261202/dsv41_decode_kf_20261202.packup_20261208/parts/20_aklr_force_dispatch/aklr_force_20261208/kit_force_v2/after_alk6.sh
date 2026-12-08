#!/usr/bin/env bash
# Node side (lead 12-05, v3-158): after the alk6 overlay pass, (1) forge2's indexer GPU gate on one free GPU, then if it
# passes (2) the c320 pair idx-off (run id 7, tag alk7) then idx-on (run id 8, tag alk8), same chain via combined.sh
# "overlay". Hard deadline DEADLINE_Z (default 11:30Z): a step starts only if it can end before it (gate 25 min, arm 60
# min incl. results sync); otherwise it is skipped and logged. Stops the chain on any failure.
# Usage: after_alk6.sh <job>
set -uo pipefail
K=$(cd "$(dirname "$0")" && pwd); source "$K/env.sh"
JOB=${1:?job}; DL=$(date -u -d "today ${DEADLINE_Z:-11:30}" +%s)
mkdir -p "$RES"; exec > >(tee -a "$RES/after_alk6.log") 2>&1
left() { echo $(( (DL - $(date +%s)) / 60 )); }
fits() { [ "$(left)" -ge "$1" ] || { say "SKIP: $2 needs $1 min, only $(left) min to the deadline"; sync_results; exit 0; }; }
say "after_alk6 start; deadline $(date -u -d @"$DL" +%H:%MZ), $(left) min left"
# wait for the alk6 pass (and any other combined.sh) and no PD container
while pgrep -f "combined.sh" > /dev/null; do sleep 20; done
while docker ps --format '{{.Names}}' | grep -q '^yihou-dsv41-s16-'; do sleep 20; done
say "alk6 pass ended; GPUs free"

# (1) gate: forge2's smoke_idx_0523_run.sh on GPU 0, node-local copy
fits 25 "indexer gate"
G=$LOC/overlay/gate_idx; O=$RES/gate_idx; mkdir -p "$O"
[ -d "$G" ] || cp -a /shared_nfs/yihou/aklr_node_20261204/overlay6_0523_idx "$G"
OVL=$G IMG=$IMG GPU=${GATE_GPU:-0} OUT=$O bash "$G/smoke_idx_0523_run.sh" > "$O/gate_driver.log" 2>&1; rc=$?
a=$(grep -cE 'TOPK_0523_OK' "$O/a_topk_build.log" 2>/dev/null); b=$(grep -c 'FAILS: none' "$O/b_smoke_kfov5.log" 2>/dev/null)
c=$(grep -c 'FAILS: none' "$O/c_smoke_idx.log" 2>/dev/null)
say "gate rc=$rc topk_ok=$a smoke4_fails_none=$b smoke_idx_fails_none=$c"
sync_results
if [ "$rc" != 0 ] || [ "${a:-0}" -lt 1 ] || [ "${b:-0}" -lt 1 ] || [ "${c:-0}" -lt 1 ]; then say "STOP: indexer gate failed"; exit 3; fi

# (2) the pair, idx-off then idx-on
fits 60 "idx-off arm (alk7)"
OVL_DIR=/shared_nfs/yihou/aklr_node_20261204/overlay6_0523_idxoff bash "$K/combined.sh" "$JOB" overlay 7 || { say "STOP: idx-off arm failed"; exit 4; }
fits 60 "idx-on arm (alk8)"
OVL_DIR=/shared_nfs/yihou/aklr_node_20261204/overlay6_0523_idx bash "$K/combined.sh" "$JOB" overlay 8 || { say "STOP: idx-on arm failed"; exit 5; }
sync_results; say "after_alk6 done; $(left) min left"
