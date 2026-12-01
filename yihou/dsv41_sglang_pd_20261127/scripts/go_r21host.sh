#!/bin/bash
# Round 21: SGLang host KV tier size A/B. (0) record node limits; (1) "h3" = P --hicache-ratio 3 with overlays/hicache_rc (real HIP rc on
# register failure), default register path; if its P fails at boot, (1b) "h3g" = same + HSA_USERPTR_FOR_PAGED_MEM=0 (hipHostMalloc/GTT path);
# (2) "base" = ratio 1.5 (current). Each scored point: P trace + GSM8K. Env copied from go_r12ab.sh step(). Usage: go_r21host.sh <job> <node_tag> <last_HHMM_for_base>
JOB=${1:?}; NODE=${2:?}; LAST=${3:?}; N=/shared_nfs/yihou/dsv41_vllm_pd_20261119; S=$N/ws/scripts/sgl; C=$N/runs/chain
LT=/mnt/m2m_nobackup/yihou/dsv41_sgl/triton_cache; mkdir -p "$LT"; cp -an $N/triton_cache_warm/. "$LT/" 2>/dev/null
D=$N/runs/r21_limits_$NODE; mkdir -p $D
{ date -u; free -g; ulimit -l; cat /proc/meminfo | grep -E "MemTotal|MemAvailable|HugePages|Hugepagesize"; for f in /sys/class/drm/card*/device/mem_info_gtt_total; do echo "$f $(cat $f)"; done; } > $D/limits.txt 2>&1
OVRC="$N/overlays/hicache_rc/common.py:/sgl-workspace/sglang/python/sglang/srt/mem_cache/pool_host/common.py"
IMG=lmsysorg/sglang-rocm:v0.5.23-rocm10-mi35x-20261111; docker image inspect $IMG > /dev/null 2>&1 || docker pull $IMG > $C/pull-$NODE.log 2>&1
bash $N/llying_repro/w/scripts/stage_model.sh > $C/stage-$NODE.log 2>&1
step() {  # <tag> <ratio> <P env> <PD_VOLS> -> exit status of the bench driver
  local T=s12-$NODE-$1-c768f R=$N/runs/s12-$NODE-$1-c768f; mkdir -p "$R"
  setsid nohup bash $C/prof_one.sh $T > $C/prof_$T.log 2>&1 < /dev/null &
  setsid nohup bash $C/acc_wait.sh $T > $C/acc_$T.log 2>&1 < /dev/null &
  ( for i in $(seq 1 480); do docker ps --format '{{.Names}}' | grep -qx "yihou-dsv41-$T-d0" && break; sleep 5; done
    while docker ps --format '{{.Names}}' | grep -qx "yihou-dsv41-$T-d0"; do t=$(date -u +%s)
      for p in 6100 6200; do curl -s -m 3 http://127.0.0.1:$p/metrics 2>/dev/null | grep -E '^sglang:(num_|gen_throughput|token_usage|cache_hit|kv_transfer|queue_time|spec)' | sed "s/^/$t $p /" >> "$R/gauges.txt"; done; sleep 5; done ) > /dev/null 2>&1 &
  echo "$(date -u +%FT%TZ) r21: launch $T ratio=$2 env=$3"
  PD_VOLS="$4" PD_TRITON_CACHE=$LT PD_ACC_N=200 PD_GEM=1 PD_BOUNDED_REPLAY=1 PD_PIDHOST=0 PD_PID_OFFSET_d0=30000 PD_STAGGER=0 PD_MODE=fast PD_XFER=mooncake PD_IB=ionic_2 \
  PD_MC_DISABLE_HIP=1 SPUR_JOB_ID=$JOB PD_POINTS=768 PD_MR_P=512 PD_P_ENV="$3" PD_D_ENV="SGLANG_TRITON_LOAD_WARNING_THRESHOLD_GB=1000" \
  PD_P_EXTRA="--mem-fraction-static 0.85 --swa-prefix-tails 2048 --enable-hierarchical-cache --hicache-ratio $2" PD_D_EXTRA="--mem-fraction-static 0.85 --swa-prefix-tails 0" \
    bash $S/s3_pd_a_p4d4_acc.sh "$T" 1024
  local rc=$?; wait; return $rc
}
scored() { grep -q ",s12-$NODE-$1-c768f-c768," $N/results/ledger.csv; }
step h3 3 "" "$OVRC"
if ! scored h3; then
  echo "$(date -u +%FT%TZ) r21: h3 did not score; P log tail:"; grep -h -E "cudaHostRegister|hipHostMalloc|RuntimeError|Traceback" $N/runs/s12-$NODE-h3-c768f/p0/server.log | tail -5
  step h3g 3 "HSA_USERPTR_FOR_PAGED_MEM=0" "$OVRC"
fi
[ "$(date -u +%H%M)" -le "$LAST" ] || { echo "$(date -u +%FT%TZ) r21: past $LAST, skip base"; exit 0; }
step base 1.5 "" ""
echo "$(date -u +%FT%TZ) r21: done"
