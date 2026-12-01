#!/bin/bash
# Round 17 diagnostic (not scored): after go_r16p3.sh exits, boot the P4D4 stack with overlays/rsv_equal_v2/parallel_state.py
# (one-time WARNING on first collapse / first unequal sizes) + SGLANG_RSV_EQUAL_COLLAPSE=1, wait until the bench warmup has run
# 6 min, grep the P log for the overlay lines, then stop the stack (by container name) and exit. Usage: go_r17rsvchk.sh <job> <node> <latest_start_HHMM>
JOB=${1:?job}; NODE=${2:?node}; LAST=${3:?latest start}; N=/shared_nfs/yihou/dsv41_vllm_pd_20261119; C=$N/runs/chain
OV=$N/overlays/rsv_equal_v2/parallel_state.py; DST=/sgl-workspace/sglang/python/sglang/srt/distributed/parallel_state.py
while ps -eo args | grep -q "[g]o_r16p3.sh"; do sleep 30; done
for i in $(seq 1 60); do docker ps --format '{{.Names}}' | grep -q '^yihou-dsv41-' || break; sleep 15; done
docker ps --format '{{.Names}}' | grep -q '^yihou-dsv41-' && { echo "$(date -u +%FT%TZ) r17: node busy"; exit 3; }
[ "$(date -u +%H%M)" -le "$LAST" ] || { echo "$(date -u +%FT%TZ) r17: past $LAST, not starting"; exit 4; }
T=s12-$NODE-rsvchk-c768f
echo "$(date -u +%FT%TZ) r17: start $T"
PD_VOLS="$OV:$DST" setsid nohup bash $C/go_r12ab.sh $JOB $NODE rsvchk "" "SGLANG_RSV_EQUAL_COLLAPSE=1" > $C/r17_inner_$NODE.log 2>&1 < /dev/null &
PG=$!   # setsid makes the driver a session/group leader: PGID == PID
echo "$(date -u +%FT%TZ) r17: driver pgid $PG"
for i in $(seq 1 240); do grep -q "Phase warmup" $N/runs/$T-c768/bench/client.log 2>/dev/null && break; sleep 15; done
sleep 360
echo "$(date -u +%FT%TZ) r17: overlay log lines:"; grep -h "yihou rsv overlay" $N/runs/$T/p0/server.log | cut -c1-220 | sort | uniq -c | head
echo "$(date -u +%FT%TZ) r17: stopping $T"
kill -TERM -"$PG" 2>/dev/null   # by PGID only
for c in $(docker ps --format '{{.Names}}' | grep "^yihou-dsv41-$T-"); do docker stop -t 10 "$c"; done
echo "$(date -u +%FT%TZ) r17: done"
