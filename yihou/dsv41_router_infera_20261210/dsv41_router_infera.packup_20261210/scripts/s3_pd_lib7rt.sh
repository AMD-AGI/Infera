#!/bin/bash
# lib7rt (2026-12-10, dsv41 router teammate) = lib6 (packup_20261201/scripts/e1/s3_pd_lib6.sh) + PD_ROUTER=sgl|infera:
#   sgl    = lib6 behaviour (sglang-router in PD_IMG, --pd-disaggregation, URLs passed on the command line).
#   infera = Infera 0.3.4 way: etcd container (PD_ETCD_IMG) -> engines started as `python3 -m infera.engine.sglang <same sglang args>
#            + PD_INF_WORKER args` (self-register in etcd, HTTP request transport, ZMQ KV events on prefill) -> router
#            `python3 -m infera.server --router-backend rust ... $PD_INF_RT_ARGS`. PD_IMG must carry amd-infera (derived image).
#   Engine sglang args are byte-identical between the two modes (only the module that launches them differs).
# Containers: yihou-dsv41rt-<tag>-*. Kit: dsv41_router_infera_20261210/scripts/kit (run_point.sh copy, client name prefix only).
# lib4 (2026-11-30 10:40Z) = lib3 779501bd + PD_RT_PPOL: router prefill policy (default cache_aware). Reason: router prefill load = request lifetime (pd_router.rs:1307), cache_aware fallback blind to P backlog.
# lib5 (20:20Z) = lib4 74247a48 + PD_RT_DPOL: router decode policy (default round_robin). power_of_two balances D dp ranks by polled tokens.
# lib6 (2026-12-01 00:15Z) = lib5 e031d951 + PD_RT_ENV: env prefix for the router process (e.g. SGLANG_ROUTER_P2C_LOAD_METRIC=least_requests).
# Shared helpers for the single-node SGLang PD launchers s3_pd_<name>.sh (DeepSeek-V4.1-Flash, AgentX, crusoe MI355X).
# Sourced, not run. Derived from s2_ix5034_c256.sh (InferenceX #5034 TP4 DPA4 EP4 c256 colocated, 249,096 tok/s/GPU).
# NOT RUN YET (written 2026-11-24, bash -n only). Plan + citations: research/sglang_pd_single_node_plan.md.
#
# Layout: one container per engine (yihou-dsv41-<tag>-p0/p1/d0/d1) + one router container (yihou-dsv41-<tag>-rt),
# all --network host, then the scored point through kit run_point.sh (official 3600 s, GPU denominator 8).
#
# Knobs (env, all optional):
#   PD_XFER      mooncake (default) | mori | mooncake_tcp (bring-up only, never a perf config)
#   PD_IB        RDMA device for BOTH roles (default ionic_2, = llying's working vLLM P2D2 choice). crusoe rails are
#                isolated (ionic_i reaches only ionic_i), so P and D must name the SAME device(s).
#   PD_MC_DISABLE_HIP  1 (default) forces Mooncake RDMA loopback instead of the same-host HIP IPC transport
#                (vLLM on crusoe: intermittent hipIpcOpenMemHandle 201 with HIP allowed; llying ran MC_DISABLE_HIP=1).
#   PD_MOUNT_HOST_IONIC 1 (default) = bind-mount the host ionic verbs provider (as sglang CI does on spur).
#   PD_BOUNDED_REPLAY 1 = pass --enable-decoder-swa-bounded-replay to both roles (accepted by the validator, but
#                "PD on ROCm has not been run with it" per the image source); default 0 (auto -> False under PD on ROCm).
#   PD_MODE      official (default) | fast;  PD_HEALTH_TRIES (240 x 15 s)
#   PD_GEM       1 = option 1b: KV pools in amdgpu GEM BOs (Infera libhip_gem_alloc.so via LD_PRELOAD + sglang overlay
#                SGLANG_MOONCAKE_CUSTOM_MEM_POOL=AMD_GEM), so KFD charges Mooncake-registered KV once, not twice
#                (debug/gem_alloc_plan.md). Needs PD_XFER=mooncake, PD_MC_DISABLE_HIP=1, no PD_MC_TE_FILTERS. Files from
#                PD_GEM_DIR (default /shared_nfs/yihou/dsv41_vllm_pd_20261119/ws/gem), copied to the local run dir at init.
set -uo pipefail

PD_IMG=${PD_IMG:-lmsysorg/sglang-rocm:v0.5.23-rocm10-mi35x-20261111}
PD_XFER=${PD_XFER:-mooncake}
PD_IB=${PD_IB:-ionic_2}
PD_MC_DISABLE_HIP=${PD_MC_DISABLE_HIP:-1}
PD_MOUNT_HOST_IONIC=${PD_MOUNT_HOST_IONIC:-1}
PD_BOUNDED_REPLAY=${PD_BOUNDED_REPLAY:-0}
PD_MODE=${PD_MODE:-official}
PD_HEALTH_TRIES=${PD_HEALTH_TRIES:-240}
PD_GEM=${PD_GEM:-0}
PD_GEM_DIR=${PD_GEM_DIR:-/shared_nfs/yihou/dsv41_vllm_pd_20261119/ws/gem}
PD_SGL_MC=/sgl-workspace/sglang/python/sglang/srt/disaggregation/mooncake   # image path of the overlaid files
PD_NAMES=()          # every container this launcher starts (stopped by exact name at the end)
PD_PREFILL_URLS=()   # "http://127.0.0.1:<port> <bootstrap>"
PD_DECODE_URLS=()
PD_METRICS=()
# Cross-node (2026-11-28, round 3): PD_HOST_IP = this node's IP for the URLs the router hands to the other node (bootstrap host);
# PD_REMOTE_PREFILL ("http://IP:port boot;...") / PD_REMOTE_DECODE ("http://IP:port;...") = engines started on the other node by
# its own launcher; PD_REMOTE_METRICS = their /metrics URLs (comma list); PD_GPUS = GPU denominator (all P + D GPUs, default 8).
PD_HOST_IP=${PD_HOST_IP:-127.0.0.1}
# lib3 (2026-11-30, = lib2 3a2d82b5 + PD_RT_EXTRA: extra router args + PD_P_SEF: prefill-only replacement of
# --enforce-shared-experts-fusion, e.g. PD_P_SEF=--disable-shared-experts-fusion -> P MoE key E=384 topk 6 = vLLM).
# lib2 (2026-11-30, copy of the NFS s3_pd_lib.sh md5 7814b92e): router port / prometheus port and the free-port check list are
# parameters, so two independent 4-GPU PD stacks (P2D2) can run side by side on one 8-GPU node with disjoint ports.
PD_RT_PORT=${PD_RT_PORT:-8000}; PD_RT_PROM=${PD_RT_PROM:-29000}
PD_ADV_IP=${PD_ADV_IP:-$(ip -o -4 route get 1.1.1.1 2>/dev/null | sed -E "s/.* src ([0-9.]+).*/\1/")}   # infera preflight refuses 127.0.0.1
PD_ETCD_PORT=${PD_ETCD_PORT:-23790}; PD_ETCD_PEER=${PD_ETCD_PEER:-23800}; PD_ETCD_IMG=${PD_ETCD_IMG:-quay.io/coreos/etcd:v3.5.14}

pd_init() {  # pd_init <tag>
  TAG=$1
  [[ "$TAG" =~ ^[a-z0-9][a-z0-9._-]{0,40}$ ]] || { echo "bad tag $TAG" >&2; exit 2; }
  if [ -d /shared_nfs/yihou ]; then   # crusoe
    source /shared_nfs/yihou/dsv41_vllm_pd_20261119/ws/scripts/kit/cru_env.sh; KIT=$DSV41_NFS_ROOT/ws/scripts/kit
    M=${SGL_MODEL:-/mnt/m2m_nobackup/yihou/dsv41_llying_repro/models/DeepSeek-V4.1-Flash}
    LBASE=${SGL_LOCAL:-/mnt/m2m_nobackup/yihou/dsv41_sgl}/$TAG
  else                                # openai (DCCS)
    export DSV41_NFS_ROOT=/perf_apps/yihou/dsv41_vllm_pd_20261119 DSV41_LOCAL_ROOT=/data/yihou/dsv41_vllm_pd_20261119
    KIT=/home/yihou/dev/git.16-19/infera.dsv41/yihou/dsv41_router_infera_20261210/scripts/kit
    M=${SGL_MODEL:-/data/yihou/dsv41_vllm_pd_20261119/models/DeepSeek-V4.1-Flash}
    LBASE=${SGL_LOCAL:-/data/yihou/dsv41_vllm_pd_20261119/sgl}/$TAG
  fi
  RUN=$DSV41_NFS_ROOT/runs/$TAG; mkdir -p "$RUN" "$LBASE"
  case "$RUN" in */yihou/*) ;; *) echo "RUN path without /yihou/" >&2; exit 2 ;; esac
  for n in p0 p1 d0 d1 rt client; do
    docker ps -a --format '{{.Names}}' | grep -qx "yihou-dsv41rt-$TAG-$n" && { echo "container yihou-dsv41rt-$TAG-$n exists" >&2; exit 2; }
  done
  cp "$0" "$RUN/" 2>/dev/null; cp "${BASH_SOURCE[0]}" "$RUN/" 2>/dev/null
  say "init tag=$TAG img=$PD_IMG xfer=$PD_XFER ib=$PD_IB mc_disable_hip=$PD_MC_DISABLE_HIP host_ionic=$PD_MOUNT_HOST_IONIC replay=$PD_BOUNDED_REPLAY gem=$PD_GEM"
  if [ "$PD_GEM" = 1 ]; then
    # hip_gem_alloc.c check_env aborts unless MC_DISABLE_HIP=1; with 0 HCAs (TE filters) nothing would carry the KV.
    [ "$PD_XFER" = mooncake ] && [ "$PD_MC_DISABLE_HIP" = 1 ] && [ -z "${PD_MC_TE_FILTERS:-}" ] \
      || { say "PD_GEM=1 needs PD_XFER=mooncake PD_MC_DISABLE_HIP=1 and no PD_MC_TE_FILTERS"; exit 2; }
    GEM_L=$LBASE/gem; mkdir -p "$GEM_L"   # local copy: frozen per run, not mmapped from NFS
    for f in libhip_gem_alloc.so overlay/new/utils.py overlay/new/conn.py; do
      [ -f "$PD_GEM_DIR/$f" ] || { say "PD_GEM=1: missing $PD_GEM_DIR/$f"; exit 2; }
      cp "$PD_GEM_DIR/$f" "$GEM_L/" || exit 2
    done
    say "gem files: $(cd "$GEM_L" && sha256sum libhip_gem_alloc.so utils.py conn.py | awk '{printf "%s=%s ", $2, substr($1,1,12)}')"
  fi
  # Ports must be free and below the ephemeral range (pd-agentx-tuning pitfalls-ops.md:99).
  for p in ${PD_PORTS:-6100 6200 6300 6400 17500 17600 17700 17800 28998 28999 26789 26790 26791 26792} $PD_RT_PORT $PD_RT_PROM; do
    ss -ltnH "sport = :$p" 2>/dev/null | grep -q . && { say "port $p busy"; exit 2; }
  done
}
say() { echo "$(date -u +%FT%TZ) $*" | tee -a "$RUN/s3.log"; }

# --pid host on engine containers: without it the 2nd RCCL instance on the node dies in p2p hipIpcGetMemHandle (invalid
# argument) = ROCm/rccl#2188 / rocm-systems#10609 ("pid fixes"); verified 11-24: two colocated SGLang servers fail with
# per-container PID ns (dbg-two-colo, also with --ipc private) and both come up with --pid host (dbg-two-colo-pidhost).
# PD_VIS: ROCR (default, = CI) | HIP -> which *_VISIBLE_DEVICES selects the GPUs. With ROCR, the 2nd engine on the node died in
# ncclCommInitRank (RCCL p2p hipIpcGetMemHandle invalid argument; s3a/s3a3/s3a4) while each engine alone came up (dbg-d-alone);
# the cookbook s1 test with HIP_VISIBLE_DEVICES coexisted with another container. Hypothesis, being tested.
# FORCE_QUERY_PREFILL_DP_RANK=1: router --dp-aware dispatches an explicit prefill dp_rank (keeps prefix affinity);
# with follow_bootstrap_room alone prefill rejected it (s3a8 smoke: 'follow_bootstrap_room conflict: dispatched to dp_rank 0
# but bootstrap_room ... implies dp_rank 2. Set SGLANG_DISAGGREGATION_FORCE_QUERY_PREFILL_DP_RANK=1 to allow mixed routing').
# Common engine env = s2 (CI config.yaml roles.agg.env) + PD timeouts + transfer env.
pd_envs() {  # pd_envs <gpus>
  ENVS=(PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 SGLANG_TIMEOUT_KEEP_ALIVE=900 SGLANG_DEFAULT_THINKING=1 SGLANG_DSV41_REASONING_EFFORT=high
    SGLANG_ENABLE_DSV41_ENGRAM_HOST_TABLE=1 SGLANG_DSV41_ENGRAM_HOST_TABLE_LAYOUT=shared SGLANG_USE_AITER=1 SGLANG_USE_ROCM700A=0
    TRITON_HIP_USE_ASYNC_COPY=0 ROCM_QUICK_REDUCE_QUANTIZATION=INT8 SGLANG_OPT_HIP_OPUS_SPARSE_PREFILL=true SGLANG_OPT_HIP_FLYDSL_MXFP8=1
    SGLANG_HIP_FP4_INDEXER_ROWGROUP=1 TORCH_BLAS_PREFER_HIPBLASLT=1 HSA_NO_SCRATCH_RECLAIM=0 GPU_MAX_HW_QUEUES=5 SGLANG_SHARED_EXPERT_TP1=1
    SGLANG_DP_SHARED_EXPERT_LOCAL=1 SGLANG_DP_USE_GATHERV=1 SGLANG_DP_USE_REDUCE_SCATTER=1 SGLANG_AITER_CAPTURE_COPY_IN=1
    SGLANG_HIP_DSV41_INDEX_K_PAGE8=1 SGLANG_SIMULATE_ACC_LEN=3.51 SGLANG_SIMULATE_ACC_METHOD=match-expected
    SGLANG_SIMULATE_ACC_TOKEN_MODE=real-draft-token SGLANG_CUDA_COREDUMP_BEFORE_CRASH=0 SGLANG_PYSPY_DUMP_BEFORE_CRASH=0
    SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT=3600 SGLANG_DISAGGREGATION_WAITING_TIMEOUT=3600
    SGLANG_DISAGGREGATION_FORCE_QUERY_PREFILL_DP_RANK=${PD_FORCE_QUERY_DP:-1}
    HF_HOME=/cache/hf XDG_CACHE_HOME=/cache/xdg TRITON_CACHE_DIR=/cache/triton ${PD_VIS:-ROCR}_VISIBLE_DEVICES=$1)
  # Persistent per-node Triton cache (2026-11-29): the per-run /cache/triton is cold every run, and a first-batch Triton JIT on one
  # rank (e.g. fp4_indexer build_prefill_schedule) stalled all DP ranks for minutes. PD_TRITON_CACHE=<node-local dir> reuses it.
  [ -n "${PD_TRITON_CACHE:-}" ] && ENVS+=(TRITON_CACHE_DIR=/tcache)
  [ -n "${PD_NCCL_DEBUG:-}" ] && ENVS+=(NCCL_DEBUG=$PD_NCCL_DEBUG)
  case "$PD_XFER" in
    mooncake|mooncake_tcp)
      # MC_RDMA_NOTIFY_ENABLED=0 / MC_HIP_KFD_PIN_FIX=0: as in llying's vLLM PD cmd; IX #5138 (notify exhausts ionic QP/MR tables);
      # KFD pin fix needs peer-mem which crusoe lacks (audit/AUDIT.md FIX NOW 1, 2026-11-27).
      ENVS+=(MC_GID_INDEX=1 MC_MAX_MR_SIZE=1073741824 MC_IB_TIMEOUT=18 MC_RDMA_NOTIFY_ENABLED=0 MC_HIP_KFD_PIN_FIX=0)
      [ "$PD_MC_DISABLE_HIP" = 1 ] && ENVS+=(MC_DISABLE_HIP=1)
      # PD_MC_TE_FILTERS=no_such_rdma_device -> Mooncake installs 0 HCAs (tcp + hip only): same-node KV goes over HIP IPC and is
      # not NIC-pinned, avoiding the KFD double count of registered VRAM seen on crusoe (debug/mooncake_mem_fix_options.md, option 1a).
      [ -n "${PD_MC_TE_FILTERS:-}" ] && ENVS+=(MC_TE_FILTERS=$PD_MC_TE_FILTERS)
      # PD_GEM=1 (option 1b): env required by hip_gem_alloc.c check_env (MOONCAKE_DISABLE_HIP_DMABUF 0, MC_HIP_KFD_PIN_FIX=0,
      # MC_DISABLE_HIP=1, the last two set above) + the overlay's AMD_GEM pool; one-page pin on the transfer NIC.
      [ "$PD_GEM" = 1 ] && ENVS+=(LD_PRELOAD=/usr/local/lib/libhip_gem_alloc.so INFERA_AMD_GEM_ALLOCATOR=/usr/local/lib/libhip_gem_alloc.so
        SGLANG_MOONCAKE_CUSTOM_MEM_POOL=AMD_GEM MOONCAKE_DISABLE_HIP_DMABUF=0 HIP_GEM_PIN_NIC=${PD_GEM_PIN_NIC:-$PD_IB}) ;;
    mori)
      ENVS+=(MORI_RDMA_DEVICES=$PD_IB MORI_IB_GID_INDEX=1 SGLANG_MORI_QP_PER_TRANSFER=4 SGLANG_MORI_NUM_WORKERS=4
        MORI_IO_QP_MAX_SEND_WR=16384 MORI_SHMEM_MODE=ISOLATION MORI_BOOTSTRAP_TIMEOUT=300) ;;
    *) say "bad PD_XFER=$PD_XFER"; exit 2 ;;
  esac
}

# Engine args shared by both roles (CI config.yaml roles.agg.args minus the colocated-only scheduler knobs
# --enable-prefill-delayer / --prefill-delayer-* / --prefill-decode-interval / --schedule-policy, which are set per role).
PD_COMMON="--model-path /models/DeepSeek-V4.1-Flash --served-model-name deepseek-ai/DeepSeek-V4.1-Flash --host 0.0.0.0 \
 --trust-remote-code --speculative-algorithm DSPARK --speculative-dspark-block-size 5 --enforce-shared-experts-fusion \
 --fp8-gemm-backend aiter --cuda-graph-backend-prefill disabled --reasoning-parser auto --tool-call-parser auto \
 --tokenizer-backend fastokens --tokenizer-worker-num 2 --image-processor-backend pil --watchdog-timeout 3600 --enable-metrics"

# pd_start <name> <prefill|decode> <gpus> <port> <nccl_port> <bootstrap_port> <engine_info_port> <role args...>
pd_start() {
  local name=$1 role=$2 gpus=$3 port=$4 nccl=$5 boot=$6 einfo=$7; shift 7
  local cname=yihou-dsv41rt-$TAG-$name L=$LBASE/$name R=$RUN/$name
  mkdir -p "$L/root" "$L/tmp" "$L/cache" "$R"
  pd_envs "$gpus"
  [ "${PD_ROUTER:-sgl}" = infera ] && ENVS+=(INFERA_ENGINE_READY_TIMEOUT=3600 INFERA_DEFAULT_KV_FP8=0)   # ready: wrapper default 1800 s; KV_FP8=0: keep the engine's own kv dtype default (wrapper forces fp8_e4m3 otherwise; seen in inf1 p0 log 12-10)
  # shellcheck disable=SC2206
  [ "$role" = decode ] && [ -n "${PD_D_ENV:-}" ] && ENVS+=($PD_D_ENV)   # per-role env override for debugging (later -e wins)
  # shellcheck disable=SC2206
  [ "$role" = prefill ] && [ -n "${PD_P_ENV:-}" ] && ENVS+=($PD_P_ENV)  # prefill-only env (e.g. -e SGLANG_USE_AITER_MOE_GU_ITLV=0)
  # PD_PIDHOST=0 (crusoe: docker-authz denies --pid=host): per-container PID namespaces; then PD_PID_OFFSET_<name> (e.g.
  # PD_PID_OFFSET_d0=30000) forks that many subshells before exec so rank PIDs do not collide across containers (KB handoff
  # samenode-pid-collision; verified on crusoe v3-070 2026-11-27: s2p-v3070-1127-g47pid ranks PID30436-9 passed RCCL init
  # beside a container with ranks PID434-437, where s2b with colliding PIDs died in ncclCommInitRank).
  local pidflag="--pid host"; [ "${PD_PIDHOST:-1}" = 0 ] && pidflag=""
  local offvar="PD_PID_OFFSET_$name" pidpre=""
  [ -n "${!offvar:-}" ] && pidpre="for i in \$(seq 1 ${!offvar}); do (:); done; "
  local D=(docker run -d --rm --name "$cname" --network host --ipc host $pidflag --device /dev/kfd --device /dev/dri --device /dev/infiniband
    --group-add video --cap-add SYS_PTRACE --cap-add IPC_LOCK --security-opt seccomp=unconfined --shm-size 64g
    --ulimit nofile=1048576:1048576 --ulimit memlock=-1 --label yihou.dsv41.tag=$TAG --label yihou.dsv41.role=$name
    -v "$M:/models/DeepSeek-V4.1-Flash:ro" -v "$L/root:/root" -v "$L/tmp:/tmp" -v "$L/cache:/cache" -v "$R:/yihou/run")
  [ -n "${PD_TRITON_CACHE:-}" ] && { mkdir -p "$PD_TRITON_CACHE"; D+=(-v "$PD_TRITON_CACHE:/tcache"); }
  [ -n "${SPUR_JOB_ID:-}" ] && D+=(--label "spur_job_id=$SPUR_JOB_ID")   # sglang CI: spur reaps untagged containers (2nd-hand)
  if [ "$PD_MOUNT_HOST_IONIC" = 1 ]; then
    # host ionic verbs provider only (kit serve.sh DOCKER_IONIC_PROVIDER, IX #5090): the image's provider rejects the host kernel ABI
    D+=(-v /usr/lib/x86_64-linux-gnu/libibverbs/libionic-rdmav34.so:/usr/lib/x86_64-linux-gnu/libibverbs/libionic-rdmav34.so:ro
        -v /etc/libibverbs.d/ionic.driver:/etc/libibverbs.d/ionic.driver:ro)
  fi
  if [ "$PD_GEM" = 1 ]; then
    D+=(-v "$LBASE/gem/libhip_gem_alloc.so:/usr/local/lib/libhip_gem_alloc.so:ro"
        -v "$LBASE/gem/utils.py:$PD_SGL_MC/utils.py:ro" -v "$LBASE/gem/conn.py:$PD_SGL_MC/conn.py:ro")
  fi
  # PD_VOLS: extra read-only bind mounts for every engine container, "src:dst src2:dst2" (e.g. a tuned aiter fmoe CSV into
  # sglang/srt/utils/aiter_tuned_configs/fmoe/, research/aiter_moe_tuning.md 5B)
  local v; for v in ${PD_VOLS:-}; do D+=(-v "$v:ro"); done
  for e in "${ENVS[@]}"; do D+=(-e "$e"); done
  local replay=""; [ "$PD_BOUNDED_REPLAY" = 1 ] && replay="--enable-decoder-swa-bounded-replay"
  local ib=""; [ "$PD_XFER" != mooncake_tcp ] && ib="--disaggregation-ib-device $PD_IB"
  # Log cap (2026-11-28, s5-p16d8 p0 flooded 34 GB of Mooncake CQ errors onto NFS): ulimit -f bounds server.log at
  # PD_LOG_CAP_KB (default 4 GiB). It applies to the log writer (cat) only: on the engine itself it broke startup, since
  # engram's shared host table ftruncate()s a >4 GiB file (OSError errno 27). When cat dies, the engine gets SIGPIPE.
  local common=$PD_COMMON; [ "$role" = prefill ] && [ -n "${PD_P_SEF:-}" ] && common=${common/--enforce-shared-experts-fusion/$PD_P_SEF}
  local launcher="sglang.launch_server" infargs=""
  if [ "${PD_ROUTER:-sgl}" = infera ]; then
    launcher="infera.engine.sglang"
    infargs="--discovery-backend etcd --etcd-endpoint 127.0.0.1:$PD_ETCD_PORT --request-transport http --kv-event-transport zmq --advertise-host $PD_ADV_IP"
    if [ "$role" = prefill ]; then
      PD_INF_PIDX=$(( ${PD_INF_PIDX:--1} + 1 ))
      infargs="$infargs --kv-events ${PD_INF_KV_EVENTS:-on} --kv-events-bind tcp://0.0.0.0:$(( 25557 + 8 * PD_INF_PIDX )) --kv-snapshot-port $(( 28801 + PD_INF_PIDX ))"
    else
      infargs="$infargs --kv-events off --no-enable-kv-events"
    fi
    infargs="$infargs ${PD_INF_WORKER_EXTRA:-}"
  fi
  local CMD="${pidpre}ibv_devices > /yihou/run/ibv_devices.txt 2>&1; python3 -m $launcher $common --port $port --nccl-port $nccl \
 --engine-info-bootstrap-port $einfo --disaggregation-mode $role --disaggregation-transfer-backend $PD_XFER $ib \
 --disaggregation-bootstrap-port $boot $replay $* $infargs 2>&1 | (ulimit -f ${PD_LOG_CAP_KB:-4194304}; exec cat > /yihou/run/server.log)"
  echo "$CMD" > "$R/cmd.txt"
  say "start $cname role=$role gpus=$gpus port=$port boot=$boot args: $*"
  "${D[@]}" --entrypoint bash "$PD_IMG" -c "$CMD" >> "$RUN/s3.log" || { say "docker run $cname failed"; pd_stop; exit 3; }
  PD_NAMES+=("$cname"); PD_METRICS+=("http://127.0.0.1:$port/metrics")
  if [ "$role" = prefill ]; then PD_PREFILL_URLS+=("http://$PD_HOST_IP:$port $boot"); else PD_DECODE_URLS+=("http://$PD_HOST_IP:$port"); fi
}

pd_add_remote() {  # append the other node's engines (already healthy, started by its own launcher) to the router lists
  local IFS=';' u
  for u in ${PD_REMOTE_PREFILL:-}; do [ -n "$u" ] && PD_PREFILL_URLS+=("$u"); done
  for u in ${PD_REMOTE_DECODE:-}; do [ -n "$u" ] && PD_DECODE_URLS+=("$u"); done
  IFS=','; for u in ${PD_REMOTE_METRICS:-}; do [ -n "$u" ] && PD_METRICS+=("$u"); done
  unset IFS
  say "remote engines: prefill=[${PD_REMOTE_PREFILL:-}] decode=[${PD_REMOTE_DECODE:-}]"
}

pd_wait_all() {  # wait for /health of every engine; abort if a container dies
  local u port c
  for u in "${PD_PREFILL_URLS[@]%% *}" "${PD_DECODE_URLS[@]}"; do
    port=${u##*:}
    for i in $(seq 1 "$PD_HEALTH_TRIES"); do
      curl -s -o /dev/null -f -m 5 "$u/health" && break
      for c in "${PD_NAMES[@]}"; do docker inspect -f '{{.State.Running}}' "$c" 2>/dev/null | grep -q true || { say "$c died during startup"; pd_stop; exit 4; }; done
      sleep 15
    done
    curl -s -o /dev/null -f -m 5 "$u/health" || { say "engine $u not healthy"; pd_stop; exit 4; }
    say "engine $u healthy"
  done
}

pd_etcd() {  # infera mode only: one etcd for discovery, started before the engines (they register at startup)
  [ "${PD_ROUTER:-sgl}" = infera ] || return 0
  local cname=yihou-dsv41rt-$TAG-etcd
  docker image inspect "$PD_ETCD_IMG" >/dev/null 2>&1 || docker pull "$PD_ETCD_IMG" >> "$RUN/s3.log" 2>&1
  docker run -d --rm --name "$cname" --network host --label yihou.dsv41.tag=$TAG --label yihou.dsv41.role=etcd --entrypoint /usr/local/bin/etcd \
    "$PD_ETCD_IMG" --data-dir /tmp/etcd --advertise-client-urls "http://127.0.0.1:$PD_ETCD_PORT" --listen-client-urls "http://127.0.0.1:$PD_ETCD_PORT" \
    --listen-peer-urls "http://127.0.0.1:$PD_ETCD_PEER" --initial-advertise-peer-urls "http://127.0.0.1:$PD_ETCD_PEER" \
    --initial-cluster "default=http://127.0.0.1:$PD_ETCD_PEER" >> "$RUN/s3.log" 2>&1 || { say "etcd start failed"; exit 3; }
  PD_NAMES+=("$cname")
  for i in $(seq 1 60); do curl -s -f -m 3 "http://127.0.0.1:$PD_ETCD_PORT/version" >/dev/null && break; sleep 2; done
  say "etcd: $(curl -s -m 3 http://127.0.0.1:$PD_ETCD_PORT/version)"
}

pd_router_infera() {  # infera.server --router-backend rust, workers from etcd
  local cname=yihou-dsv41rt-$TAG-rt
  local args="--host 0.0.0.0 --port $PD_RT_PORT --router-backend rust --discovery-backend etcd --etcd-endpoint 127.0.0.1:$PD_ETCD_PORT \
 --request-transport http --kv-event-transport zmq --router-tokenizer-path /models/DeepSeek-V4.1-Flash ${PD_INF_RT_ARGS:-}"
  echo "${PD_RT_ENV:+env $PD_RT_ENV }python3 -m infera.server $args" > "$RUN/router_cmd.txt"
  local D=(docker run -d --rm --name "$cname" --network host --ulimit nofile=1048576:1048576 --label yihou.dsv41.tag=$TAG --label yihou.dsv41.role=rt
    -v "$RUN:/yihou/run" -v "$M:/models/DeepSeek-V4.1-Flash:ro")
  say "router (infera): $args"
  "${D[@]}" --entrypoint bash "$PD_IMG" -c "${PD_RT_ENV:+env $PD_RT_ENV }python3 -m infera.server $args > /yihou/run/router.log 2>&1" >> "$RUN/s3.log" \
    || { say "router start failed"; pd_stop; exit 5; }
  PD_NAMES+=("$cname")
  for i in $(seq 1 120); do curl -s -o /dev/null -f -m 5 http://127.0.0.1:$PD_RT_PORT/health && break; sleep 5; done
  # every prefill registers only after infera's start-up KV probe to the decode ranks
  local want="decode prefill prefill" got=""
  for i in $(seq 1 180); do
    got=$(curl -s -m 10 http://127.0.0.1:$PD_RT_PORT/v1/workers | python3 -c 'import json,sys; print(*sorted(w.get("disagg_mode","?") for w in json.load(sys.stdin)["workers"]))' 2>/dev/null)
    [ "$got" = "$want" ] && break; sleep 10
  done
  curl -s -m 10 http://127.0.0.1:$PD_RT_PORT/v1/workers > "$RUN/workers.json"
  say "router workers: [$got] (want [$want])"
  [ "$got" = "$want" ] || { say "workers did not register"; pd_stop; exit 5; }
}

pd_router() {  # sglang-router PD mode (router_args.py @6be0d75: --pd-disaggregation --prefill URL BOOT --decode URL)
  [ "${PD_ROUTER:-sgl}" = infera ] && { pd_router_infera; return; }
  local args="--pd-disaggregation" u
  for u in "${PD_PREFILL_URLS[@]}"; do args="$args --prefill $u"; done
  for u in "${PD_DECODE_URLS[@]}"; do args="$args --decode $u"; done
  args="$args --host 0.0.0.0 --port $PD_RT_PORT --prometheus-port $PD_RT_PROM --prometheus-host 0.0.0.0 \
 --prefill-policy ${PD_RT_PPOL:-cache_aware} --decode-policy ${PD_RT_DPOL:-round_robin} --request-id-headers x-correlation-id --dp-aware \
 --connect-timeout-secs 900 --request-timeout-secs 14400 --disable-health-check --disable-retries --disable-circuit-breaker ${PD_RT_EXTRA:-}"
  local cname=yihou-dsv41rt-$TAG-rt
  echo "${PD_RT_ENV:+env $PD_RT_ENV }python3 -m sglang_router.launch_router $args" > "$RUN/router_cmd.txt"
  # --ulimit nofile: image default soft limit is 1024; at c512/c768 the router holds >1024 sockets (client + P + D) - suspected
  # cause of the 502 "error sending request" to P that aborted s3h/s3h2/s3k warmups (2026-11-27; EMFILE not logged, hypothesis).
  local D=(docker run -d --rm --name "$cname" --network host --ulimit nofile=1048576:1048576 --label yihou.dsv41.tag=$TAG --label yihou.dsv41.role=rt -v "$RUN:/yihou/run")
  [ -n "${SPUR_JOB_ID:-}" ] && D+=(--label "spur_job_id=$SPUR_JOB_ID")
  say "router: $args"
  "${D[@]}" --entrypoint bash "$PD_IMG" -c "${PD_RT_ENV:+env $PD_RT_ENV }python3 -m sglang_router.launch_router $args > /yihou/run/router.log 2>&1" >> "$RUN/s3.log" \
    || { say "router start failed"; pd_stop; exit 5; }
  PD_NAMES+=("$cname")
  for i in $(seq 1 120); do curl -s -o /dev/null -f -m 5 http://127.0.0.1:$PD_RT_PORT/v1/models && break; sleep 5; done
  say "router up? $(curl -s -m 10 http://127.0.0.1:$PD_RT_PORT/v1/models | head -c 200)"
}

pd_smoke() {  # one short chat through the router: proves P->D KV transfer before spending 1.5 h on a point
  local out
  out=$(curl -s -m 600 http://127.0.0.1:$PD_RT_PORT/v1/chat/completions -H 'Content-Type: application/json' \
    -d '{"model":"deepseek-ai/DeepSeek-V4.1-Flash","messages":[{"role":"user","content":"Say hello in five words."}],"max_tokens":32}')
  echo "$out" > "$RUN/smoke.json"
  say "smoke: $(echo "$out" | head -c 300)"
  echo "$out" | grep -q '"choices"' || { say "smoke failed; stopping"; pd_stop; exit 6; }
}

pd_point() {  # pd_point <conc> <ep for metadata>
  local conc=$1 ep=$2 IFS=,
  export KIT_CLIENT_IMAGE=$PD_IMG KIT_IMAGE_LABEL=$PD_IMG KIT_METRICS_URLS="${PD_METRICS[*]}" KIT_SERVER_LOG=$RUN/d0/server.log
  unset IFS
  export KIT_DP_ATTENTION=true KIT_EP=$ep KIT_DISAGG=true KIT_ROUTER_NAME=${PD_RT_NAME:-sglang-router} KIT_ROUTER_VERSION=${PD_RT_VER:-0.3.2} KIT_HEALTH_WAIT_S=1800
  export KIT_EXTRA_ENV="FRAMEWORK=sglang AIPERF_REQUIRED_SERVER_METRIC_PREFIX=sglang: AIPERF_HTTP_X_SMG_ROUTING_KEY_FROM_CORRELATION_ID=true AGENTIC_WARMUP_GRACE_PERIOD=3600 AIPERF_HTTP_TCP_USER_TIMEOUT=900000 AIPERF_HTTP_X_SESSION_ID_FROM_CORRELATION_ID=true"
  # GPU denominator 8 = all P + D GPUs; run_point keeps IS_MULTINODE=false so InferenceX takes num_gpus = TP env = 8.
  local ptag=${PT_TAG:-$TAG}
  bash "$KIT/run_point.sh" "$ptag" http://127.0.0.1:$PD_RT_PORT "$conc" "${PD_GPUS:-8}" "$PD_MODE" > "$RUN/point-$ptag.log" 2>&1 && rc=0 || rc=$?
  say "point $ptag rc=$rc; $(tail -n 3 "$RUN/point-$ptag.log" | tr '\n' ' ')"
}

pd_stop() {
  local c
  for c in "${PD_NAMES[@]}"; do case "$c" in yihou-dsv41rt-*) docker stop -t 60 "$c" >/dev/null 2>&1 || true ;; esac; done
  say "stopped: ${PD_NAMES[*]}"
}
