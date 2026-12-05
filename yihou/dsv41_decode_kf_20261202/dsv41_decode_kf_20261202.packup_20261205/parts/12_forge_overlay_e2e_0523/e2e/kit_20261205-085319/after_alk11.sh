#!/usr/bin/env bash
# Node side (lead 12-05 ~08:55Z, v3-158). After the alk11 pass: if the full Forge arm fits before DEADLINE_Z (11:20Z,
# 60 min + 5 min gate), run forge2's gate (with step d, the topk path that killed alk9/alk7) on a fresh copy of
# overlay6_0523_idx, then on GATE_PASS the full Forge arm = idx-on (all 5 ops, tag alk12, fresh copy via combined.sh).
# Skips (and says so) if it does not fit or the gate fails. Usage: after_alk11.sh <job>
set -uo pipefail
K=$(cd "$(dirname "$0")" && pwd); source "$K/env.sh"
JOB=${1:?job}; DL=$(date -u -d "today ${DEADLINE_Z:-11:20}" +%s); D6=/shared_nfs/yihou/aklr_node_20261204/overlay6_0523_idx
N=/shared_nfs/yihou/dsv41_vllm_pd_20261119/runs
mkdir -p "$RES"; exec > >(tee -a "$RES/after_alk11.log") 2>&1
left() { echo $(( (DL - $(date +%s)) / 60 )); }
say "after_alk11 start; deadline $(date -u -d @"$DL" +%H:%MZ), $(left) min left"
[ -e "$N/s16-alk12-2p1d4-stickyp2-mr1024-m085d084" ] && { say "REFUSE: alk12 already used"; exit 9; }
while pgrep -f "combined.sh|gate_only.sh" > /dev/null; do sleep 15; done
while docker ps --format '{{.Names}}' | grep -qE '^yihou-dsv41-(s16-|idxsmk-)'; do sleep 15; done
say "alk11 pass ended; $(left) min left"
[ "$(left)" -ge 65 ] || { say "SKIP full Forge arm alk12: needs 65 min (gate 5 + arm 60), $(left) left"; sync_results; exit 0; }
G=$LOC/overlay/gate_idx5; O=$RES/gate_idx5
[ -e "$G" ] && { say "REFUSE: $G exists"; exit 9; }
mkdir -p "$O"; cp -a "$D6" "$G"
say "gate (with step d) on fresh copy gate_idx5; _ov_topk.py md5 $(md5sum < "$G/ab_overlay6/_ov_topk.py" | cut -c1-12)"
OVL=$G IMG=$IMG GPU=0 OUT=$O bash "$G/smoke_idx_0523_run.sh" > "$O/gate_driver.log" 2>&1; rc=$?
say "gate rc=$rc last: $(tail -1 "$O/gate_driver.log")"; sync_results
[ "$rc" = 0 ] && tail -1 "$O/gate_driver.log" | grep -q GATE_PASS || { say "STOP: gate failed; alk12 not run"; exit 3; }
[ "$(left)" -ge 60 ] || { say "SKIP alk12: $(left) min left after the gate"; sync_results; exit 0; }
OVL_DIR=$D6 bash "$K/combined.sh" "$JOB" overlay 12 || { say "STOP: alk12 failed"; sync_results; exit 5; }
sync_results; say "after_alk11 done; $(left) min left"
