#!/bin/bash
# Round 14: P2 overlay single run on the same node after go_r12pair (same-node base = s12-<node>-base).
# Overlay overlays/rsv_equal/parallel_state.py (equal-size reduce_scatterv -> one ncclReduceScatter), opt-in P env
# SGLANG_RSV_EQUAL_COLLAPSE=1. Starts only when go_r12pair has exited and no yihou-dsv41-* container remains, and only if
# the run (~80 min) can end before the job end. Usage: go_r14rsv.sh <job> <node> <latest_start_HHMM_utc>
JOB=${1:?job}; NODE=${2:?node}; LAST=${3:?latest start HHMM}
N=/shared_nfs/yihou/dsv41_vllm_pd_20261119
OV=$N/overlays/rsv_equal/parallel_state.py
DST=/sgl-workspace/sglang/python/sglang/srt/distributed/parallel_state.py
[ -f "$OV" ] || { echo "$(date -u +%FT%TZ) go_r14rsv: overlay missing"; exit 2; }
while ps -eo args | grep -q "[g]o_r12pair.sh"; do sleep 30; done
for i in $(seq 1 60); do docker ps --format '{{.Names}}' | grep -q '^yihou-dsv41-' || break; sleep 15; done
docker ps --format '{{.Names}}' | grep -q '^yihou-dsv41-' && { echo "$(date -u +%FT%TZ) go_r14rsv: node still busy"; exit 3; }
[ "$(date -u +%H%M)" -le "$LAST" ] || { echo "$(date -u +%FT%TZ) go_r14rsv: past latest start $LAST, not starting"; exit 4; }
echo "$(date -u +%FT%TZ) go_r14rsv: starting on $NODE (overlay md5 $(md5sum $OV | cut -c1-8))"
PD_VOLS="$OV:$DST" bash $N/runs/chain/go_r12ab.sh $JOB $NODE rsv "" "SGLANG_RSV_EQUAL_COLLAPSE=1"
echo "$(date -u +%FT%TZ) go_r14rsv: done"
