#!/usr/bin/env bash
# Node side (lead 12-05 07:4xZ, v3-158), replaces the stopped after_alk6.sh: (0) wait until forge2's fixed
# build_topk_0523.sh is on NFS (md5 differs from the broken e5ca51db... in all three overlay dirs), (1) stop our gpu-burn,
# (2) the indexer gate again (fresh node-local copy gate_idx2), (3) the 4-op overlay arm again (run id 9, tag alk9,
# overlay6_0523), (4) idx-off (run id 7, alk7), (5) idx-on (run id 8, alk8). Deadline DEADLINE_Z (11:30Z): a step starts
# only if it fits (gate 25 min, arm 60 min); stops on any failure.
# Usage: after_gate2.sh <job>
set -uo pipefail
K=$(cd "$(dirname "$0")" && pwd); source "$K/env.sh"
JOB=${1:?job}; DL=$(date -u -d "today ${DEADLINE_Z:-11:30}" +%s); BAD=e5ca51dbedb51e70b16e13f250444fb7
O6=/shared_nfs/yihou/aklr_node_20261204/overlay6_0523
mkdir -p "$RES"; exec > >(tee -a "$RES/after_gate2.log") 2>&1
left() { echo $(( (DL - $(date +%s)) / 60 )); }
fits() { [ "$(left)" -ge "$1" ] || { say "SKIP: $2 needs $1 min, only $(left) min left"; sync_results; exit 0; }; }
stop_burn() { for c in $(docker ps --format '{{.Names}}' | grep '^yihou-gpu-stress-'); do docker stop -t 5 "$c" > /dev/null && say "stopped $c"; done; }
say "after_gate2 start; deadline $(date -u -d @"$DL" +%H:%MZ), $(left) min left"
fixed() { local d; for d in "$O6" "${O6}_idx" "${O6}_idxoff"; do [ "$(md5sum < "$d/build_topk_0523.sh" | cut -c1-32)" != "$BAD" ] || return 1; done; }
until fixed; do
  [ "$(left)" -ge 25 ] || { say "SKIP all: fixed build_topk_0523.sh not on NFS before the deadline"; stop_burn; exit 0; }
  sleep 30
done
say "fixed build_topk_0523.sh present: $(md5sum < "$O6/build_topk_0523.sh" | cut -c1-12)"
while pgrep -f "combined.sh" > /dev/null; do sleep 20; done
stop_burn

fits 25 "indexer gate"
G=$LOC/overlay/gate_idx2; O=$RES/gate_idx2; mkdir -p "$O"; cp -a "${O6}_idx" "$G"
OVL=$G IMG=$IMG GPU=${GATE_GPU:-0} OUT=$O bash "$G/smoke_idx_0523_run.sh" > "$O/gate_driver.log" 2>&1; rc=$?
say "gate rc=$rc last: $(tail -1 "$O/gate_driver.log")"; sync_results
[ "$rc" = 0 ] && tail -1 "$O/gate_driver.log" | grep -q GATE_PASS || { say "STOP: indexer gate failed"; exit 3; }

fits 60 "4-op overlay arm (alk9)"
OVL_DIR=$O6 bash "$K/combined.sh" "$JOB" overlay 9 || { say "STOP: 4-op overlay arm failed"; exit 4; }
fits 60 "idx-off arm (alk7)"
OVL_DIR=${O6}_idxoff bash "$K/combined.sh" "$JOB" overlay 7 || { say "STOP: idx-off arm failed"; exit 5; }
fits 60 "idx-on arm (alk8)"
OVL_DIR=${O6}_idx bash "$K/combined.sh" "$JOB" overlay 8 || { say "STOP: idx-on arm failed"; exit 6; }
sync_results; say "after_gate2 done; $(left) min left"
