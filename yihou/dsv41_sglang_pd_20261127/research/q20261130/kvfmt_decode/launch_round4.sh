#!/bin/bash
# Round 4 (replaces the first launch_round4.sh, which was stopped before it ran anything): after round 3 (PID) exits,
# p7a: S1 repeats in the opposite arm order; p7b: HiCache probes again on --port 32000 (the round-3 probes collided with
# the sanity engine on the host network's default port_base 30234 and never started), then the S1 DSPARK repeats.
# Deletes nothing.
K=/data/yihou/moefix_20261130/kvfmt_decode; cd $K
for p in "$@"; do while kill -0 "$p" 2>/dev/null; do sleep 5; done; done
S1="--ISL 6900 --CONC 256 --full-step 32"
bash queue_p7.sh yihou-inproc-kvfmt-p7a "d_p7_s1r p7 ep2 $S1" "d_v4_s1r v4 ep2 $S1" > r4a.log 2>&1 &
(
  CONTAINER=yihou-inproc-kvfmt-p7b bash hicache_p7.sh h_p7b p7 --max-total-tokens 262144 --port 32000
  CONTAINER=yihou-inproc-kvfmt-p7b bash hicache_p7.sh h_v4b v4 --max-total-tokens 262144 --port 32000
  bash queue_p7.sh yihou-inproc-kvfmt-p7b "s_p7_s1r p7 ep2ds $S1" "s_v4_s1r v4 ep2ds $S1"
) > r4b.log 2>&1 &
wait
echo "$(date -u +%FT%TZ) round4 done" >> round_p7.status
