#!/bin/bash
# Round 3 (clean plan after round 2): waits for the given PIDs (kill -0), then per container one sequential chain.
# Shapes fit the kit's SWA pool (917,760 slots/rank; the synthetic batch maps every context token to an SWA slot):
# S1 ISL 6,900 x CONC 256 (128/rank), S2 ISL 27,000 x CONC 64 (32/rank; 28,600 ran out of SWA slots), S3 ISL 131,072
# x CONC 12 (6/rank). S1 p7 re-run as *_s1b (its first try was killed: a duplicate queue had started it concurrently).
# Usage: launch_round3.sh PID... Deletes nothing.
K=/data/yihou/moefix_20261130/kvfmt_decode; cd $K
for p in "$@"; do while kill -0 "$p" 2>/dev/null; do sleep 5; done; done
F="--full-step 32"; S1="--ISL 6900 --CONC 256 $F"; S2="--ISL 27000 --CONC 64 $F"; S3="--ISL 131072 --CONC 12 $F"
(
  bash queue_p7.sh yihou-inproc-kvfmt-p7a "d_p7_s1b p7 ep2 $S1" "d_p7_s2b p7 ep2 $S2" "d_v4_s2b v4 ep2 $S2" "d_v4_s3 v4 ep2 $S3" "d_p7_s3 p7 ep2 $S3"
  CONTAINER=yihou-inproc-kvfmt-p7a bash sanity_p7.sh g_v4 v4
  CONTAINER=yihou-inproc-kvfmt-p7a bash sanity_p7.sh g_p7 p7
  CONTAINER=yihou-inproc-kvfmt-p7a bash sanity_p7.sh g_p7_ds p7 ds
  CONTAINER=yihou-inproc-kvfmt-p7a bash sanity_p7.sh g_v4_ds v4 ds
) > r3a.log 2>&1 &
(
  bash queue_p7.sh yihou-inproc-kvfmt-p7b "s_p7_s1b p7 ep2ds $S1" "s_p7_s2b p7 ep2ds $S2" "s_v4_s2b v4 ep2ds $S2" "s_v4_s3 v4 ep2ds $S3" "s_p7_s3 p7 ep2ds $S3"
  CONTAINER=yihou-inproc-kvfmt-p7b bash hicache_p7.sh h_p7 p7 --max-total-tokens 262144
  CONTAINER=yihou-inproc-kvfmt-p7b bash hicache_p7.sh h_v4 v4 --max-total-tokens 262144
) > r3b.log 2>&1 &
wait
echo "$(date -u +%FT%TZ) round3 done" >> round_p7.status
