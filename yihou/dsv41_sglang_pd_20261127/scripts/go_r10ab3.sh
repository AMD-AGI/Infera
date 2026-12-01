#!/bin/bash
# Round 10 single-node A/B: P as two TP2 DPA2 EP2 engines (p0 GPUs 0-1, p1 GPUs 2-3) + D TP4 DPA4 EP4 (GPUs 4-7), HiCache ratio 1.5 on P,
# c768 FAST. Lever from research/why_half/comm/COMM.md (collective group 4 -> 2 ranks: less slowest-rank wait). Per-rank chunk kept at
# 16,384 (PD_P_CHUNK=32768 / DPA2). Same-node baseline: the TP4-P HiCache-1.5 single-node run on the same node.
# v2 (go_r10ab3.sh): fixes the quoted PD_P_EXTRA word (was "command not found") and only starts once no yihou-dsv41-* container
# remains (waits up to 90 min, then exits without starting). Usage: go_r10ab3.sh <job> <node> <node_ip>
JOB=${1:?job}; NODE=${2:?node}; IP=${3:?ip}
N=/shared_nfs/yihou/dsv41_vllm_pd_20261119
L=/mnt/m2m_nobackup/yihou/dsv41_sgl/bin10; mkdir -p "$L"
cp $N/ws/scripts/sgl/s3_pd_lib.sh $N/ws/scripts/sgl/s3_pd_x.sh "$L/"
for i in $(seq 1 360); do docker ps --format '{{.Names}}' | grep -q '^yihou-dsv41-' || break; sleep 15; done
docker ps --format '{{.Names}}' | grep -q '^yihou-dsv41-' && { echo "$(date -u +%FT%TZ) go_r10ab3: node still busy after 90 min, not starting"; exit 3; }
echo "$(date -u +%FT%TZ) go_r10ab3: node free, starting s13-$NODE-tp2p"
PD_GEM=1 PD_BOUNDED_REPLAY=1 PD_PIDHOST=0 PD_PID_OFFSET_p1=30000 PD_PID_OFFSET_d0=60000 PD_STAGGER=0 PD_MODE=fast PD_XFER=mooncake PD_IB=ionic_2 \
PD_MC_DISABLE_HIP=1 SPUR_JOB_ID=$JOB PD_POINTS=768 PD_MR_P=512 PD_MR_D=1024 PD_GBS_D=256 PD_GPUS=8 PD_P_TP=2 PD_P_CHUNK=32768 \
PD_D_ENV=SGLANG_TRITON_LOAD_WARNING_THRESHOLD_GB=1000 PD_TRITON_CACHE=/mnt/m2m_nobackup/yihou/dsv41_sgl/triton_cache \
PD_P_EXTRA="--mem-fraction-static 0.85 --swa-prefix-tails 2048 --enable-hierarchical-cache --hicache-ratio 0.75" \
ROLE=main PD_HOST_IP=$IP \
X_ENGINES="p0:prefill:0,1:6100:17500:28998:26789 p1:prefill:2,3:6300:17700:28996:26791 d0:decode:4,5,6,7:6200:17600:28999:26790" \
  bash $L/s3_pd_x.sh s13-$NODE-tp2p 768
echo "$(date -u +%FT%TZ) go_r10ab3: done"
