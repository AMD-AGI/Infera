#!/bin/bash
# Step 2 for the dsv41 SGLang PD stack (replaces the Muse step2_profile.sh): the v226nq nightly c320 2P1D-D4 config
# (launch_nt1s_${OWNER_TAG}.sh) with the fork json-tool (mode window) in the D engine only (all 4 attn-DP ranks).
# One window of CALIB_STEPS VERIFY forwards per rank, opened when the AgentX scored phase has run >= AT_MIN minutes and
# every D DP rank has running >= THR. Then: kill only the s3 driver (engines stay up), stop the client, drain D,
# finalize, stop our engine containers by exact name. Deletes nothing.
# Usage (node host, under nohup): step2_profile_pd.sh <job> <node_tag(<=6)> [conc=320] [thr=20] [at_min=3]
set -u
source "$(dirname "$0")/env.sh"
JOB=${1:?job}; NT=${2:?node_tag}; K=${3:-320}; THR=${4:-20}; AT=${5:-3}
C=${NFS_ROOT}/dsv41_vllm_pd_20261119/runs/chain
TAG=s16-$NT-2p1d4-stickyp2-mr1024-m085d084
R=${NFS_ROOT}/dsv41_vllm_pd_20261119/runs/$TAG
T=${NODE_SCRATCH}/dsv41_sgl/$TAG/d0/tmp/calib        # host side of the D container's /tmp/calib
ts() { date -u +%FT%TZ; }
trap 'rc=$?; echo "$(ts) driver exit rc=$rc"' EXIT
[ -f "$LCP/build/BUILD_OK" ] || { echo "$(ts) no BUILD_OK"; exit 1; }
[ -e "$R" ] && { echo "$(ts) run dir $R exists; use a fresh node_tag"; exit 1; }
E="HSA_NO_SCRATCH_RECLAIM=1 HSA_ENABLE_QUEUE_FAULT_MESSAGE=1 SGLANG_ENGRAM_HOST_GTT=1 HSA_USERPTR_FOR_PAGED_MEM=0 SGLANG_DSV41_ENGRAM_HOST_TABLE_LAYOUT=per_rank"
X="--routing-key-header x-smg-routing-key --sticky-fallback-policy round_robin --sticky-idle-secs 3600"
SDK=/calib/build
# 2026-12-02 v200cp: SGLang 1.0 execs its scheduler ranks without the container's docker -e env (no PYTHONPATH/CALIB_*),
# so the hook is booted by a .pth file (hook_pth/zz_calib_boot.pth, mounted into site-packages of every engine) that is
# gated by $T/ENABLE, which exists only in the D container's /tmp. The profiler env comes from hook_pth/calib_env.json.
CAL="LD_LIBRARY_PATH=$SDK/lib:$ROCM_LIB AITER_LOG_TUNED_CONFIG=1"
SP=/opt/venv/lib/python3.12/site-packages
mkdir -p "$T" && chmod 777 "$T" && echo on > "$T/ENABLE" || { echo "$(ts) cannot create $T"; exit 1; }
echo "$(ts) launch $TAG; D calib env: $CAL"
cd $C && IMG=$IMG GEMD=gem_main_r10 PD_RT_EXTRA="$X" P_ENV_ADD="$E" D_ENV_ADD="$E $CAL" DPOL=power_of_two MRD=1024 MEM=0.85 MEM_D=0.84 \
  PPOL=sticky POINTS="$K" EXTRA_VOLS="$LCP/build:/calib/build $CP/hook_pth:/calib/hook_pth $CP/hook_pth/zz_calib_boot.pth:$SP/zz_calib_boot.pth $LCP/build/lib/librocprofiler-sdk.so.1.5.0:$WHEEL_CORE/librocprofiler-sdk.so.1 $LCP/build/lib/librocprofiler-sdk.so.1.5.0:$WHEEL_DEVEL/librocprofiler-sdk.so.1" \
  setsid nohup bash $CP/node/go_cluster_a_nightly_calib.sh "$JOB" "$NT" $K > $C/calib_$NT.log 2>&1 < /dev/null &
GO=$!; echo "$(ts) go pid $GO"
running_min() { curl -s -m5 localhost:6200/metrics | grep -E '^sglang:num_running_reqs\{' | awk '{print int($2)}' | sort -n | head -1; }
# wait for the scored phase >= AT minutes and min D running >= THR for 3 x 10 s
n=0; fired=0
for i in $(seq 1 600); do
  m=$(tail -c 20000 $R-c$K/bench/client.log 2>/dev/null | tr '\r' '\n' | grep -aoE "\[realtime [0-9]+:[0-9]+ profiling\]" | tail -1 | grep -oE "[0-9]+:" | tr -d :)
  r=$(running_min); echo "$(ts) scored_min=${m:-NA} d_running_min=${r:-NA}"
  if [ -n "$m" ] && [ "$m" -ge "$AT" ] && [ "${r:-0}" -ge "$THR" ]; then n=$((n + 1)); else n=0; fi
  if [ "$n" -ge 3 ]; then touch "$T/start_window"; fired=1; echo "$(ts) start_window"; break; fi
  grep -qaE "died|failed|stopped" $R/s3.log 2>/dev/null && { echo "$(ts) stack stopped early"; break; }
  sleep 10
done
if [ "$fired" = 1 ]; then
  for i in $(seq 1 60); do
    nc=$(grep -l "window closed" "$T"/calib-*.log 2>/dev/null | wc -l); [ "$nc" -ge 4 ] && break; sleep 10
  done
  echo "$(ts) ranks with closed window: $(grep -l 'window closed' "$T"/calib-*.log 2>/dev/null | wc -l) (expect 4)"
  grep -h "window closed" "$T"/calib-*.log
fi
# keep the engines: kill only the s3 driver chain (go_cluster_a_nightly_calib + s3_pd_2p1d4_8 + run_point), by PID
for p in $(pgrep -f "go_cluster_a_nightly_calib.sh $JOB $NT") $(pgrep -f "s3_pd_2p1d4_8.sh $TAG") $(pgrep -f "run_point.sh $TAG-c$K"); do
  kill -9 "$p" 2>/dev/null && echo "$(ts) killed driver pid $p"
done
docker stop -t 30 "${OWNER_TAG}-dsv41-$TAG-c$K-client" >/dev/null 2>&1; echo "$(ts) client stopped"
for i in $(seq 1 60); do
  r=$(curl -s -m5 localhost:6200/metrics | grep -E '^sglang:num_running_reqs\{' | awk '{s+=$2}END{print int(s)}'); [ "${r:-0}" -eq 0 ] && break; sleep 10
done
echo "$(ts) D running after drain=${r:-NA}; finalize"
touch "$T/finalize"
for i in $(seq 1 120); do
  nw=$(grep -l "window closed" "$T"/calib-*.log 2>/dev/null | wc -l); nf=0
  for f in $(grep -l "window closed" "$T"/calib-*.log 2>/dev/null); do p=${f##*/calib-}; p=${p%.log}; [ -e "$T/finalized-$p" ] && nf=$((nf + 1)); done
  [ "$nw" -gt 0 ] && [ "$nf" -ge "$nw" ] && break; sleep 10
done
echo "$(ts) finalized $nf of $nw window ranks; trace bytes $(du -sb "$T" | cut -f1)"
for n in p0 p1 d0 rt; do docker stop -t 60 "${OWNER_TAG}-dsv41-$TAG-$n" >/dev/null 2>&1 && echo "$(ts) stopped ${OWNER_TAG}-dsv41-$TAG-$n"; done
echo "$(ts) $TAG done"
