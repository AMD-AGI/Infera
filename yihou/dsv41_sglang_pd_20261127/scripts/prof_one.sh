#!/bin/bash
# prof_one.sh <tag>: wait for <tag>'s client warmup phase, wait 240 s, capture an 8-step P0 torch profile via /start_profile on
# :6100 (same request as go_r12pair.sh prof()), then copy the traces to $N/runs/<tag>/prof_p0.
T=${1:?tag}; N=/shared_nfs/yihou/dsv41_vllm_pd_20261119
for i in $(seq 1 480); do grep -q "Phase warmup" $N/runs/$T-c768/bench/client.log 2>/dev/null && break; sleep 15; done
sleep 240
curl -s -m 60 -X POST http://127.0.0.1:6100/start_profile -H 'Content-Type: application/json' -d "{\"output_dir\": \"/tmp/prof_$T\", \"num_steps\": 8, \"profile_by_stage\": true, \"activities\": [\"CPU\",\"GPU\"], \"with_stack\": false, \"record_shapes\": false, \"detailed_annotations\": true, \"profile_prefix\": \"$T\"}"
echo " $(date -u +%FT%TZ) prof requested $T"
sleep 120; mkdir -p $N/runs/$T/prof_p0; cp /mnt/m2m_nobackup/yihou/dsv41_sgl/$T/p0/tmp/prof_$T/*.trace.json.gz $N/runs/$T/prof_p0/ 2>/dev/null
echo "$(date -u +%FT%TZ) prof copied: $(ls $N/runs/$T/prof_p0 2>/dev/null | wc -l) files"
