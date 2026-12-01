#!/bin/bash
# Round 2 (shapes that fit the kit's SWA capacity: the synthetic batch maps every context token to an SWA slot).
# Waits for the given PIDs (kill -0), then starts both queues. Deletes nothing.
K=/data/yihou/moefix_20261130/kvfmt_decode; cd $K
for p in "$@"; do while kill -0 "$p" 2>/dev/null; do sleep 5; done; done
F="--full-step 32"; S1="--ISL 6900 --CONC 256 $F"; S2="--ISL 28600 --CONC 64 $F"; S3="--ISL 131072 --CONC 12 $F"
nohup bash queue_p7.sh yihou-inproc-kvfmt-p7a "d_v4_s1 v4 ep2 $S1" "d_p7_s1 p7 ep2 $S1" "d_p7_s2 p7 ep2 $S2" "d_v4_s2 v4 ep2 $S2" "d_v4_s3 v4 ep2 $S3" "d_p7_s3 p7 ep2 $S3" > q_p7a2.log 2>&1 &
nohup bash queue_p7.sh yihou-inproc-kvfmt-p7b "s_v4_s1 v4 ep2ds $S1" "s_p7_s1 p7 ep2ds $S1" "s_p7_s2 p7 ep2ds $S2" "s_v4_s2 v4 ep2ds $S2" "s_v4_s3 v4 ep2ds $S3" "s_p7_s3 p7 ep2ds $S3" > q_p7b2.log 2>&1 &
echo "$(date -u +%FT%TZ) round2 launched" >> round_p7.status
