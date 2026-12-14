#!/usr/bin/env bash
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
# what: shared helpers for the DeepSeek-V4.1-Flash vLLM 1P1D kit (container, etcd, UMBP, router, health, reap).
# why : one place for the infera-way bring-up so every script stays small and consistent.
# how : sourced by engine/*.sh and preflight_rdma.sh; the cluster wrappers never source it.
set -uo pipefail

RED='\033[0;31m'; GRN='\033[0;32m'; YEL='\033[0;33m'; NC='\033[0m'
log(){ echo -e "${GRN}[dsv41]${NC} $*"; }
warn(){ echo -e "${YEL}[dsv41]${NC} $*" >&2; }
die(){ echo -e "${RED}[dsv41] ERROR:${NC} $*" >&2; exit 1; }

# what: fail fast if a required env var is unset/empty. why: a 10-minute cold start is a
# terrible place to discover a typo; every knob is set in cluster/<your-cluster>.sh.
require_env(){ local v="$1" d="${2:-}"; [ -n "${!v:-}" ] || die "env '$v' is required${d:+ ($d)}. Set it in cluster/<wrapper>.sh — see cluster/README.md."; }

# ---- defaults that are NOT cluster-specific ---------------------------------
: "${ETCD_PORT:=2379}"
: "${ETCD_IMAGE:=quay.io/coreos/etcd:v3.5.14}"
: "${ROUTER_PORT:=8100}"
: "${PREFILL_PORT:=30000}"
: "${DECODE_PORT:=30001}"
: "${CTR:=dsv41_pd}"
: "${SERVED:=deepseek-ai/DeepSeek-V4.1-Flash}"
# Host directory for every log; bind-mounted at the same path, so logs outlive the container.
: "${LOG_DIR:=/tmp/dsv41_pd}"
# Host directory for the UMBP server's sockets, bind-mounted at /umbp-host/umbp (the engine and the
# server are separate processes; this is the one path both see).
: "${UMBP_DIR:=/dev/shm/dsv41_umbp}"
UMBP_SOCK=unix:///umbp-host/umbp/standalone.grpc.sock

# What: run a command on a node. The local node runs it directly, so a single-node pair (and a
# wrapper launched on the node itself, e.g. under `srun`) needs no ssh at all.
SSH_CMD="${SSH_CMD:-ssh -o StrictHostKeyChecking=no}"
on(){ local h="$1"; shift; if [ "$h" = "$(hostname -s)" ] || [ "$h" = localhost ]; then bash -c "$*"; else $SSH_CMD "$h" "$*"; fi; }

# what: start the long-lived engine container (host net + GPU + RDMA), then sleep.
# why : every leg, the UMBP server and the router `docker exec` into it, so a leg restart is cheap.
# note: the vLLM image has no `render` group, so the host's numeric video/render gids are passed;
#       nofile is raised because the router holds client + prefill + decode connections per request.
start_container(){
  require_env INFERA_IMAGE "the engine image built by build_image.sh"
  require_env MODEL_MOUNT "host dir holding the weights, bind-mounted into the container"
  require_env KIT_DIR "this kit; mounted so the probes run inside the container"
  local gids=() g gid mx extra=()
  for g in video render; do gid=$(getent group "$g" | cut -d: -f3); [ -n "$gid" ] && gids+=(--group-add "$gid"); done
  # CTR_MOUNT_EXTRA: space-separated src:dst[:ro] mounts an experiment adds (e.g. a diagnostics hook).
  for mx in ${CTR_MOUNT_EXTRA:-}; do extra+=(-v "$mx"); done
  mkdir -p "$LOG_DIR" "$UMBP_DIR" && chmod 777 "$LOG_DIR" "$UMBP_DIR"
  docker rm -f "$CTR" >/dev/null 2>&1 || true
  docker run -d --name "$CTR" --network=host --ipc=host --shm-size=64G \
    --device=/dev/kfd --device=/dev/dri --device=/dev/infiniband "${gids[@]}" \
    --cap-add=SYS_PTRACE --cap-add=IPC_LOCK --security-opt seccomp=unconfined \
    --ulimit memlock=-1:-1 --ulimit nofile=1048576:1048576 \
    -v "$MODEL_MOUNT:$MODEL_MOUNT:ro" -v "$KIT_DIR:$KIT_DIR:ro" -v "$LOG_DIR:$LOG_DIR" -v "$UMBP_DIR:/umbp-host/umbp" \
    "${extra[@]}" --entrypoint '' "$INFERA_IMAGE" sleep infinity >/dev/null \
    || die "docker run failed for $CTR"
  log "container '$CTR' up ($INFERA_IMAGE)"
  docker exec "$CTR" cat /opt/infera/BUILD_INFO 2>/dev/null | sed 's/^/  /'
  # Zero devices is not an error to the engine — Mooncake falls back to a 5-20x slower
  # transport and the legs serve fine. Hence a warning, not a number to skim past.
  local nports
  nports=$(docker exec "$CTR" bash -c 'ibv_devinfo 2>/dev/null | grep -c PORT_ACTIVE; true' | tr -d '\r\n')
  echo "  RDMA PORT_ACTIVE visible in container: ${nports:-0}"
  [ "${nports:-0}" -gt 0 ] || warn "  NO RDMA device usable inside $CTR — KV will not move over RDMA (docker exec $CTR ibv_devinfo)."
}

# what: etcd on the prefill node. why: both legs and the router self-register here, so the
# router pairs P and D with no static worker list.
start_etcd(){
  local ip="${1:?etcd advertise ip}" name="${CTR}-etcd"
  docker rm -f "$name" >/dev/null 2>&1 || true
  docker run -d --name "$name" --network=host "$ETCD_IMAGE" etcd --data-dir /tmp/etcd \
    --advertise-client-urls "http://$ip:$ETCD_PORT" --listen-client-urls "http://0.0.0.0:$ETCD_PORT" \
    --listen-peer-urls "http://127.0.0.1:$((ETCD_PORT + 1))" \
    --initial-advertise-peer-urls "http://127.0.0.1:$((ETCD_PORT + 1))" \
    --initial-cluster "default=http://127.0.0.1:$((ETCD_PORT + 1))" >/dev/null || die "etcd start failed"
  for _ in $(seq 1 30); do
    curl -sf -m2 "http://$ip:$ETCD_PORT/health" >/dev/null 2>&1 && { log "etcd healthy ($ip:$ETCD_PORT)"; return 0; }
    sleep 1
  done
  die "etcd not healthy in 30s"
}

# what: the UMBP standalone server — the host-DRAM KV store the prefill leg's UMBPStoreConnector
#       writes to and reads prefix hits back from (InferenceX's c384 point: 449 GB, 4 KiB pages).
# why : P/D keeps one copy of every session's KV on each side; without a host tier the prefill
#       prefix cache evicts long agentic sessions as soon as the working set outgrows HBM.
# note: faulting in a ~450 GB pool on 4 KiB pages takes minutes; the binary ships inside MORI.
start_umbp(){
  local gb="${UMBP_GB:-449}"
  docker exec "$CTR" bash -c "pkill -f '[u]mbp_standalone_server'; rm -f /umbp-host/umbp/*" 2>/dev/null
  # UMBP_PRELOAD: the GEM allocator, when the prefill KV cache lives in GEM BOs — it is what lets the
  # server's hipIpcOpenMemHandle map them (see deploy/docker/native/hip_gem_alloc.c).
  # UMBP_GPUS: the prefill GPUs. A prefill rank reports its KV device by its own HIP index, so the
  # server must see the same GPUs in the same order (and touches no other job's GPU on a shared node).
  # UMBP_ENV_EXTRA: space-separated VAR=value pairs (no spaces inside a value) added to the server's environment.
  # UMBP_HUGEPAGES=1: back the pool with hugetlb pages (the host must have them reserved). The default pool is ordinary
  # pages registered for GPU access, which KFD tracks as userptr: any page migration under it (compaction) evicts the
  # server's GPU queues until the whole pool is revalidated, and prefill finds UMBP unavailable meanwhile.
  docker exec -d "$CTR" bash -c "P=\$(python3 -c 'import mori, os; print(os.path.dirname(mori.__file__))') && \
    ${UMBP_GPUS:+HIP_VISIBLE_DEVICES=$UMBP_GPUS CUDA_VISIBLE_DEVICES=$UMBP_GPUS} \
    UMBP_STANDALONE_ADDRESS=$UMBP_SOCK UMBP_DRAM_CAPACITY=$((gb * 1000000000)) UMBP_DRAM_USE_HUGEPAGES=${UMBP_HUGEPAGES:-0} \
    UMBP_SSD_ENABLED=0 MORI_UMBP_LOG_LEVEL=INFO LD_LIBRARY_PATH=\$P:\$LD_LIBRARY_PATH ${UMBP_PRELOAD:+LD_PRELOAD=$UMBP_PRELOAD} ${UMBP_ENV_EXTRA:-} \
    exec \$P/umbp_standalone_server $UMBP_SOCK > $LOG_DIR/umbp.log 2>&1"
  for i in $(seq 1 180); do
    grep -q '\[StandaloneServer\] listening' "$LOG_DIR/umbp.log" 2>/dev/null && { log "UMBP server listening (${gb} GB DRAM) after $((i * 10))s"; return 0; }
    docker exec "$CTR" pgrep -f umbp_standalone_server >/dev/null || { tail -5 "$LOG_DIR/umbp.log"; die "UMBP server died"; }
    sleep 10
  done
  die "UMBP server not listening in 1800s"
}

# what: the infera router, inside $CTR on the prefill node.
# why : the module is `infera.server`, NOT `infera.router` — the latter has no __main__.
# how : kv-aware with prefill session affinity: a session's turns stay on the prefill DP rank
#       that holds its prefix; the decode leg is one worker whose ranks vLLM balances itself.
start_router(){
  local ip="${1:?router bind ip}"
  [ "${ROUTER_KIND:-infera}" = vllm ] && { start_vllm_router "$ip"; return; }
  require_env TOKENIZER "tokenizer path the router loads for kv-aware routing"
  # [p]: a bare 'python3 -m infera.server' pattern matches this bash -c itself, which kill -9 then takes down
  # before the router is touched -- the old router keeps the port and the new one exits on EADDRINUSE.
  docker exec "$CTR" bash -c "pkill -9 -f '[p]ython3 -m infera.server'; pkill -9 -x infera-router; true"
  local i
  for i in $(seq 1 15); do
    docker exec "$CTR" pgrep -x infera-router > /dev/null || break
    sleep 1
  done
  docker exec "$CTR" pgrep -x infera-router > /dev/null && die "old infera-router still running in $CTR; not starting a second one"
  # INFERA_VLLM_MOONCAKE_SERIAL=1: post a request to decode only after its prefill finished. vLLM's
  # decode reserves the whole prompt's KV when a request arrives and starts its pull timeout
  # (VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT); dispatched concurrently, a long prefill queue (an AgentX
  # warmup burst at c768: ~800 cold 128k-token prompts on one DP2 prefill) fills decode with idle
  # reservations and times requests out before their prefill even starts.
  # ROUTER_RUST_LOG: e.g. info,infera_router::render_probe=debug to see the render-parity verdict.
  # DECODE_INPUT_DEMAND / DECODE_REQUEST_WEIGHT: the router chooses the decode DP rank by in-flight input tokens plus
  #   this many tokens per request the rank already holds (a DP decode step waits for its busiest rank).
  # ROUTER_PRELOAD: a library (path inside the container) preloaded into the router (debugging shims). The router
  #   listens with a backlog of 4096 itself (--listen-backlog / INFERA_ROUTER_LISTEN_BACKLOG): ~1,000 connections
  #   arrive at once at AgentX's warmup phase switch.
  # ROUTER_BIN: the router binary the launcher execs (INFERA_ROUTER_BIN), ahead of its bundled copy and PATH.
  docker exec -d -e INFERA_VLLM_MOONCAKE_SERIAL="${MOONCAKE_SERIAL:-1}" ${ROUTER_RUST_LOG:+-e RUST_LOG=$ROUTER_RUST_LOG} \
    ${ROUTER_PRELOAD:+-e LD_PRELOAD=$ROUTER_PRELOAD} ${ROUTER_BIN:+-e INFERA_ROUTER_BIN=$ROUTER_BIN} \
    "$CTR" bash -c "exec python3 -m infera.server \
    --host 0.0.0.0 --port $ROUTER_PORT --router-backend rust \
    --discovery-backend etcd --etcd-endpoint $ip:$ETCD_PORT \
    --request-transport http --kv-event-transport zmq \
    --router-policy kv-aware --router-tokenizer-path $TOKENIZER \
    --kv-prefill-overlap-weight ${KV_PREFILL_W:-20} --kv-decode-overlap-weight ${KV_DECODE_W:-2} \
    --session-affinity ${SESSION_AFFINITY:-prefill} --pd-prefill-guard-release completion \
    --decode-input-demand ${DECODE_INPUT_DEMAND:-on} --decode-request-weight ${DECODE_REQUEST_WEIGHT:-125000} \
    --timeout-keep-alive 600 ${ROUTER_EXTRA_ARGS:-} > $LOG_DIR/router.log 2>&1"
  wait_health "http://$ip:$ROUTER_PORT/health" 24 5 || { tail -30 "$LOG_DIR/router.log"; die "router did not come up"; }
  log "router up on :$ROUTER_PORT (rust, kv-aware, session affinity ${SESSION_AFFINITY:-prefill})"
}

# what: the vLLM router (PyPI vllm-router, unpacked on the host and mounted into $CTR at VR_PYTHONPATH)
#       in place of the infera router, on the same port. ROUTER_KIND=vllm selects it in start_router.
# how : InferenceX's vLLM PD flags: consistent_hash (X-Session-ID / X-Correlation-ID) for both legs,
#       the Mooncake connector (engine_id per DP rank from the prefill's bootstrap server), DP2 per leg
#       addressed with X-data-parallel-rank, 4 h request timeout, no retries. VR_POLICY / VR_P_POLICY /
#       VR_D_POLICY / VR_EXTRA_ARGS change the policy or add flags. Metrics on VR_PROM_PORT, not ROUTER_PORT.
start_vllm_router(){
  local ip="${1:?router bind ip}"
  require_env VR_PYTHONPATH "vllm-router package dir(s) inside the container"
  docker exec "$CTR" bash -c "pkill -9 -f '[v]llm_router.launch_router'; pkill -9 -f '[p]ython3 -m infera.server'; pkill -9 -x infera-router; true"
  local i
  for i in $(seq 1 15); do
    docker exec "$CTR" pgrep -f '[v]llm_router.launch_router' > /dev/null || break
    sleep 1
  done
  docker exec "$CTR" pgrep -f '[v]llm_router.launch_router' > /dev/null && die "old vllm-router still running in $CTR"
  docker exec -d -e PYTHONPATH="$VR_PYTHONPATH" ${ROUTER_PRELOAD:+-e LD_PRELOAD=$ROUTER_PRELOAD} \
    ${VR_RUST_LOG:+-e RUST_LOG=$VR_RUST_LOG} "$CTR" bash -c "exec python3 -m vllm_router.launch_router \
    --host 0.0.0.0 --port $ROUTER_PORT --vllm-pd-disaggregation --kv-connector mooncake \
    --prefill http://$PREFILL_IP:$PREFILL_PORT $((28390 + ${PORT_SHIFT:-0})) --decode http://${DECODE_IP:-$PREFILL_IP}:$DECODE_PORT \
    --intra-node-data-parallel-size ${VR_DP:-2} --policy ${VR_POLICY:-consistent_hash} \
    ${VR_P_POLICY:+--prefill-policy $VR_P_POLICY} ${VR_D_POLICY:+--decode-policy $VR_D_POLICY} \
    --request-timeout-secs 14400 --disable-retries \
    --prometheus-host 0.0.0.0 --prometheus-port ${VR_PROM_PORT:-28701} ${VR_EXTRA_ARGS:-} > $LOG_DIR/router.log 2>&1"
  wait_health "http://$ip:$ROUTER_PORT/health" 60 5 || { tail -30 "$LOG_DIR/router.log"; die "vllm-router did not come up"; }
  log "vllm-router up on :$ROUTER_PORT (policy ${VR_POLICY:-consistent_hash}${VR_P_POLICY:+ prefill $VR_P_POLICY}${VR_D_POLICY:+ decode $VR_D_POLICY}, $(docker exec "$CTR" bash -c "PYTHONPATH=$VR_PYTHONPATH python3 -c 'import vllm_router.version as v; print(v.__version__)'" 2>&1 | tail -1))"
}

# what: poll an HTTP endpoint until it answers. why: a leg's cold start is minutes and silence
# is NOT a hang. note: DO NOT grep a log for a ready line instead — a re-used log matches the
# PREVIOUS run's line and returns early.
wait_health(){
  local url="$1" tries="${2:-120}" gap="${3:-15}"
  for i in $(seq 1 "$tries"); do
    curl -sf -m5 "$url" >/dev/null 2>&1 && { log "$url serving after $((i * gap))s"; return 0; }
    sleep "$gap"
  done
  warn "$url did NOT answer within $((tries * gap))s"
  return 1
}

# what: kill the leg serving PORT (the infera wrapper and its whole vLLM process tree) and wait
#       for its GPUs to drain. why: the wrapper exits before its children, which keep VRAM and the
#       DP / Mooncake ports, and the next launch then dies at bind or OOMs on an idle-looking box.
reap_leg(){
  local port="${1:?port}"
  docker exec "$CTR" bash -c 'kt() { local c; for c in $(pgrep -P "$1"); do kt "$c"; done; kill -9 "$1" 2>/dev/null; }
    for p in $(pgrep -f -- "infera.engine.vllm.*--port '"$port"'( |$)"); do kt "$p"; done
    for _ in $(seq 1 30); do pgrep -f -- "--port '"$port"'( |$)" >/dev/null || exit 0; sleep 2; done
    echo "  WARNING: leg on :'"$port"' still present after 60s" >&2' 2>/dev/null || true
  sleep 10
  log "reaped the leg on :$port"
}
