#!/bin/bash
# Round 3 fallback on -219 (only if s4y fails, e.g. -021 released): single-node s3q config c768 OFFICIAL 3600 s (replicate of s3v). Usage: go_r3z.sh <job> <node>
JOB=${1:?job}; NODE=${2:?node}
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
until grep -q "go_r3y main: done" $N/runs/chain/r3y-main.log 2>/dev/null; do sleep 15; done
if grep -q "s4y-p8d4-c768c1024f-c1024" $N/results/ledger.csv; then echo "$(date -u +%FT%TZ) go_r3z: s4y completed, fallback not needed"; exit 0; fi
step s4z-$NODE-best-c768-off official "" ""
echo "$(date -u +%FT%TZ) go_r3z: all steps done"
