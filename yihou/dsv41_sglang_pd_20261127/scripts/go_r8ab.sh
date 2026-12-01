#!/bin/bash
# Round 8 single-node A/B (from go_r7a.sh): waits until the round-7 filler on this node has exited, then runs one c768 FAST point
# with extra P args. Same shape as the filler run on the same node (= baseline). Usage: go_r8ab.sh <job> <node> <tag> "<P extra args>"
JOB=${1:?job}; NODE=${2:?node}; ABT=${3:?tag}; ABX=${4:?p_extra}
N=/shared_nfs/yihou/dsv41_vllm_pd_20261119; S=$N/ws/scripts/sgl
step() {  # <tag> <mode> <P extra args> <P env>
  local TAG=$1 MODE=$2 PX=$3 PENV=$4 R=$N/runs/$1; mkdir -p "$R"
  echo "$(date -u +%FT%TZ) chain_r2: launch $TAG mode=$MODE PX=$PX"
  ( for i in $(seq 1 480); do docker ps --format '{{.Names}}' | grep -qx "yihou-dsv41-$TAG-d0" && break; sleep 5; done
    while docker ps --format '{{.Names}}' | grep -qx "yihou-dsv41-$TAG-d0"; do
      t=$(date -u +%s)
      for p in 6100 6200; do
        curl -s -m 3 http://127.0.0.1:$p/metrics 2>/dev/null | grep -E '^sglang:(num_|gen_throughput|token_usage|cache_hit|kv_transfer|queue_time|spec)' | sed "s/^/$t $p /" >> "$R/gauges.txt"
      done; sleep 5; done ) > /dev/null 2>&1 &
  PD_GEM=1 PD_BOUNDED_REPLAY=1 PD_PIDHOST=0 PD_PID_OFFSET_d0=30000 PD_STAGGER=0 PD_MODE=$MODE PD_XFER=mooncake PD_IB=ionic_2 \
  PD_MC_DISABLE_HIP=1 SPUR_JOB_ID=$JOB PD_POINTS=768 PD_MR_P=512 PD_P_ENV="$PENV" PD_D_ENV="SGLANG_TRITON_LOAD_WARNING_THRESHOLD_GB=1000" \
  PD_P_EXTRA="--mem-fraction-static 0.85 --swa-prefix-tails 2048 $PX" PD_D_EXTRA="--mem-fraction-static 0.85 --swa-prefix-tails 0" \
    bash $S/s3_pd_a_p4d4.sh "$TAG" 1024
  wait
}
M=/mnt/m2m_nobackup/yihou/dsv41_llying_repro/models/DeepSeek-V4.1-Flash
IMG=lmsysorg/sglang-rocm:v0.5.23-rocm10-mi35x-20261111
mkdir -p /mnt/m2m_nobackup/yihou/dsv41_sgl
bash /shared_nfs/yihou/dsv41_vllm_pd_20261119/llying_repro/w/scripts/stage_model.sh > $N/runs/chain/stage-$NODE.log 2>&1 &
docker image inspect $IMG > /dev/null 2>&1 || docker pull $IMG > $N/runs/chain/pull-$NODE.log 2>&1
wait
[ -f "$M/.complete" ] || { echo "$(date -u +%FT%TZ) go_r5a: model not staged"; exit 1; }
while ps -eo args | grep -q "[g]o_r7a.sh"; do sleep 20; done
echo "$(date -u +%FT%TZ) go_r8ab: filler gone, starting $ABT on $NODE"
step s9-$NODE-$ABT-c768f fast "$ABX" ""
echo "$(date -u +%FT%TZ) go_r8ab: done"
