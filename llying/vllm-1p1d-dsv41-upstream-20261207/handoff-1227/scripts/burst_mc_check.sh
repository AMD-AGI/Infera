#!/usr/bin/env bash
# 12-11: which Mooncake env knobs does the 8a13616 image's Mooncake know (#4540 MC_ENABLE_DEST_LOCAL_RAIL /
# MC_RDMA_WRITE_PREFER_DEST_NIC, #4541 MC_IB_TIMEOUT, upstream MC_ENABLE_DEST_DEVICE_AFFINITY)?
source /shared_nfs/liyingli/vllm-pd-dpsk/w-up/scripts/env.sh
IMAGE=infera-vllm-dsv41:054985cc1e03-dsv41f-8a13616
docker image inspect "$IMAGE" > /dev/null 2>&1 || timeout 1800 docker load -i /shared_nfs/liyingli/images/infera-vllm-dsv41_054985cc1e03-dsv41f-8a13616.tar > /dev/null 2>&1
timeout 600 docker run --rm --network none --entrypoint bash "$IMAGE" -c '
pip show mooncake-transfer-engine 2>/dev/null | head -2
for f in $(python3 -c "import mooncake,os;print(os.path.dirname(mooncake.__file__))")/*.so*; do
  for k in MC_ENABLE_DEST_LOCAL_RAIL MC_RDMA_WRITE_PREFER_DEST_NIC MC_IB_TIMEOUT MC_ENABLE_DEST_DEVICE_AFFINITY MC_ENABLE_HCA_PEER_AFFINITY MC_IB_TC; do
    grep -qa "$k" "$f" && echo "$(basename $f): $k"; done; done' 2>&1 | tee -a $W/logs/mc-check-8a13616.txt
echo "$(ts) MCCHECK $(tr '\n' ';' < $W/logs/mc-check-8a13616.txt | cut -c1-600)" >> $W/logs/summary.log
