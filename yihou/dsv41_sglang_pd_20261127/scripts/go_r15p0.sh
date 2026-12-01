#!/bin/bash
# Round 15: sparse MLA P0 single run on the same node after go_r10ab3 (same-node base = s12-<node>-base).
# P env SGLANG_OPT_HIP_OPUS_SPARSE_PREFILL=false (s3_pd_lib sets true; P env is appended later and wins): full layers
# then take pa_decode_sparse on the V4 pool instead of OPUS bf16 prefill. Starts only after go_r10ab3 exits, no
# yihou-dsv41-* container remains, and the time is <= latest start. Usage: go_r15p0.sh <job> <node> <latest_start_HHMM_utc>
JOB=${1:?job}; NODE=${2:?node}; LAST=${3:?latest start HHMM}
N=/shared_nfs/yihou/dsv41_vllm_pd_20261119
while ps -eo args | grep -q "[g]o_r10ab3.sh\|[g]o_r12ab.sh"; do sleep 30; done
for i in $(seq 1 60); do docker ps --format '{{.Names}}' | grep -q '^yihou-dsv41-' || break; sleep 15; done
docker ps --format '{{.Names}}' | grep -q '^yihou-dsv41-' && { echo "$(date -u +%FT%TZ) go_r15p0: node still busy"; exit 3; }
[ "$(date -u +%H%M)" -le "$LAST" ] || { echo "$(date -u +%FT%TZ) go_r15p0: past latest start $LAST, not starting"; exit 4; }
echo "$(date -u +%FT%TZ) go_r15p0: starting on $NODE"
bash $N/runs/chain/go_r12ab.sh $JOB $NODE p0nopus "" "SGLANG_OPT_HIP_OPUS_SPARSE_PREFILL=false"
echo "$(date -u +%FT%TZ) go_r15p0: done"
