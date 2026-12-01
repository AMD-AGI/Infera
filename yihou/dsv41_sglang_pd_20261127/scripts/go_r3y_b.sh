#!/bin/bash
# On -021: when go_r3y asks, stop the s4x remote p2 (exact container name) and confirm; d0 keeps running for s4y.
N=/shared_nfs/yihou/dsv41_vllm_pd_20261119
until [ -f $N/runs/chain/r3y.stop_p2 ]; do sleep 5; done
docker stop -t 30 yihou-dsv41-s4x-p12d4-c768f-b-p2 > /dev/null 2>&1
touch $N/runs/chain/r3y.p2_stopped
echo "$(date -u +%FT%TZ) go_r3y_b: p2 stopped"
