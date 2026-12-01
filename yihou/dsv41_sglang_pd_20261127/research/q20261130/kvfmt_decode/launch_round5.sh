#!/bin/bash
# Round 5: kernel traces (tool2 --trace: one eager step's kernels) at S3 (ISL 131,072 x CONC 12, where P7 measured slower)
# and S1 (ISL 6,900 x CONC 256), both arms, after round 4 (PID) exits. p7a: S3 pair, p7b: S1 pair. Deletes nothing.
K=/data/yihou/moefix_20261130/kvfmt_decode; cd $K
for p in "$@"; do while kill -0 "$p" 2>/dev/null; do sleep 5; done; done
bash queue_p7.sh yihou-inproc-kvfmt-p7a "t_v4_s3 v4 ep2 --ISL 131072 --CONC 12 --trace" "t_p7_s3 p7 ep2 --ISL 131072 --CONC 12 --trace" > r5a.log 2>&1 &
bash queue_p7.sh yihou-inproc-kvfmt-p7b "t_v4_s1 v4 ep2 --ISL 6900 --CONC 256 --trace" "t_p7_s1 p7 ep2 --ISL 6900 --CONC 256 --trace" > r5b.log 2>&1 &
wait
echo "$(date -u +%FT%TZ) round5 done" >> round_p7.status
