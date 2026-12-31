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
: "${SERVED:=deepseek-ai/DeepSeek-V4.1-Flash}"
# One name per deployment: the engine container ($CTR), its etcd (${CTR}-etcd) and AgentX client (${CTR}-agentx), and
# the log and UMBP socket directories all derive from DEPLOYMENT, so two deployments on one node (another user's, or
# yours on other GPUs) never share one. Default: the user and both legs' GPUs, plus both legs' hosts when the legs run
# on two nodes (one host can then be the prefill node of one deployment and the decode node of another).
: "${KIT_OWNER:=${USER:-$(id -un)}}"
_kit_topo="p${PREFILL_GPUS:-}_d${DECODE_GPUS:-}"
if [ -n "${DECODE_NODE:-}" ] && [ "$DECODE_NODE" != "${PREFILL_NODE:-}" ]; then
  _kit_topo="${PREFILL_NODE:-}-p${PREFILL_GPUS:-}_${DECODE_NODE}-d${DECODE_GPUS:-}"
fi
_kit_topo=${_kit_topo//,/-}
: "${DEPLOYMENT:=dsv41_${KIT_OWNER//[^A-Za-z0-9_.-]/_}_${_kit_topo//[^A-Za-z0-9_.-]/_}}"
: "${CTR:=$DEPLOYMENT}"
# Host directory for every log; bind-mounted at the same path, so logs outlive the container.
: "${LOG_DIR:=/tmp/$DEPLOYMENT}"
# Host directory for the UMBP server's sockets, bind-mounted at /umbp-host/umbp (the engine and the
# server are separate processes; this is the one path both see).
: "${UMBP_DIR:=/dev/shm/${DEPLOYMENT}_umbp}"
UMBP_SOCK=unix:///umbp-host/umbp/standalone.grpc.sock

# Every container the kit starts carries these labels, and the kit force-removes only a container that carries them
# for KIT_OWNER: a name held by anything else (another user's container, another tool's) stops the kit instead.
KIT_LABELS=(--label infera.kit=vllm_1p1d_dsv41_flash --label "infera.kit.owner=$KIT_OWNER")
kit_owned(){
  [ "$(docker container inspect -f '{{index .Config.Labels "infera.kit"}}|{{index .Config.Labels "infera.kit.owner"}}' \
    "$1" 2>/dev/null)" = "vllm_1p1d_dsv41_flash|$KIT_OWNER" ]
}
# what: force-remove those of the named containers that exist. Checks every name first and dies, removing nothing, if
#       one of them is a container this kit did not start for KIT_OWNER.
kit_rm(){
  local c
  for c in "$@"; do
    if docker container inspect "$c" >/dev/null 2>&1 && ! kit_owned "$c"; then
      die "container '$c' exists but this kit did not start it for '$KIT_OWNER'; leaving it alone (set DEPLOYMENT to another name)"
    fi
  done
  for c in "$@"; do docker rm -f "$c" >/dev/null 2>&1; done
  return 0
}
# what: this deployment's teardown on one node: the UMBP server's sockets, then the engine and etcd containers.
#       Returns 2, listing this user's kit containers on the node, when neither container exists: the name follows the
#       GPU (and node) env, so a `down` run with other values than `up` finds nothing to tear down.
# note: the sockets are root's (the server runs as root in $CTR), so they go from inside the container, by a fixed path.
kit_down(){
  if ! docker container inspect "$CTR" >/dev/null 2>&1 && ! docker container inspect "${CTR}-etcd" >/dev/null 2>&1; then
    local mine
    mine=$(docker ps -a --filter label=infera.kit=vllm_1p1d_dsv41_flash --filter "label=infera.kit.owner=$KIT_OWNER" \
      --format '{{.Names}}' 2>/dev/null | paste -sd' ' -)
    warn "no container '$CTR' on $(hostname -s); this user's kit containers there: ${mine:-none}"
    return 2
  fi
  kit_owned "$CTR" && docker exec "$CTR" sh -c 'rm -f /umbp-host/umbp/*' >/dev/null 2>&1
  kit_rm "$CTR" "${CTR}-etcd"
}

# What: run a command on a node. The local node runs it directly, so a single-node pair (and a
# wrapper launched on the node itself, e.g. under `srun`) needs no ssh at all.
SSH_CMD="${SSH_CMD:-ssh -o StrictHostKeyChecking=no}"
on(){ local h="$1"; shift; if [ "$h" = "$(hostname -s)" ] || [ "$h" = localhost ]; then bash -c "$*"; else $SSH_CMD "$h" "$*"; fi; }

# what: is PATH a directory (`kit_mine dir PATH`) or a regular file, not a symlink (`kit_mine file PATH`), of this
#       user's own? The entry itself must be this user's too (stat without -L reads a symlink, not its target), so a
#       link someone else planted fails even when it points at this user's directory; a link the user made still works.
# note: numeric uid only: stat's %F type names are translated in non-English locales.
kit_mine(){
  [ "$(stat -c %u -- "$2" 2>/dev/null)" = "$(id -u)" ] && [ -O "$2" ] || return 1
  case "$1" in dir) [ -d "$2" ] ;; file) [ -f "$2" ] && [ ! -L "$2" ] ;; *) return 1 ;; esac
}
# what: create the directories the kit writes into and later reads back from (LOG_DIR and its subdirectories, UMBP_DIR).
#       Each must be this user's own directory (one of that name made by anyone else stops the kit, and so does a link
#       someone else planted to a directory of this user's, which would get the chmod). World-writable, since the
#       engines and the AgentX client (root in their containers) write there too, with the sticky bit, so no one else
#       can replace or remove an entry of ours.
kit_dir(){
  local d
  for d in "$@"; do
    # A trailing slash would make stat read the link's target instead of the link.
    while [ "$d" != / ] && [ "${d%/}" != "$d" ]; do d=${d%/}; done
    mkdir -p "$d" || die "cannot create $d"
    kit_mine dir "$d" || die "$d belongs to another user (or is a link someone else made); set DEPLOYMENT (or the directory) to one of your own"
    chmod 1777 "$d" || die "cannot chmod $d"
  done
}
# what: create each named file, in a kit_dir, afresh as an empty file of this user's own; every host-side write into a
#       kit_dir (`>`, `>>`, tee, python's open) goes to a name passed through here first.
# why : a kit_dir is world-writable, so another user can create any of the kit's fixed names first, and a plain `>`
#       follows a planted symlink (a `prefill.cmd` link to ~/.bashrc truncates ~/.bashrc) or writes into a planted file.
#       mktemp creates exclusively, and mv renames over whatever holds the name without following it (the user owns
#       the kit_dir, so the sticky bit allows that); from then on no one else can replace the entry. A planted
#       directory fails the mv and stops the kit. (fs.protected_symlinks / protected_regular block part of this only
#       where a host turns them on.) Not covered: the files the engines and the AgentX client write as root inside their
#       containers; a link planted at one of those names reaches only what that container mounts.
kit_file(){
  local f t
  for f in "$@"; do
    { t=$(mktemp "$f.XXXXXX") && chmod 644 "$t" && mv -fT -- "$t" "$f" && kit_mine file "$f"; } \
      || die "cannot create $f as a file of $(id -un)'s own"
  done
}

# what: `VAR=value ` words for those of the named variables that are set, each value shell-quoted (printf %q).
# why : a command string handed to `on` is parsed again by another shell (bash -c, or ssh); unquoted, a value loses its
#       quotes (the JSON in EXTRA_ENGINE_ARGS) and a `$` or backtick in it expands.
env_q(){ local v; for v in "$@"; do [ -n "${!v+x}" ] && printf '%s=%q ' "$v" "${!v}"; done; return 0; }

# The knobs start_umbp and start_router read. A remote prefill node inherits nothing, so up.sh and golden.sh pass them
# by name (env_q).
# shellcheck disable=SC2034  # used by up.sh and golden.sh
UMBP_KNOBS=(UMBP_POOL UMBP_HUGEPAGES UMBP_VMM_NUMA UMBP_ENV_EXTRA)
# shellcheck disable=SC2034
ROUTER_KNOBS=(KV_PREFILL_W KV_DECODE_W SESSION_AFFINITY MOONCAKE_SERIAL KV_DEFAULT_THINKING DECODE_INPUT_DEMAND
              DECODE_REQUEST_WEIGHT ROUTER_EXTRA_ARGS ROUTER_RUST_LOG ROUTER_PRELOAD)

# what: does something already accept TCP connections on ip:port? why: every readiness check below probes ip:port,
#       so a server already there (another deployment's) would pass as ours; check before starting one.
port_busy(){ timeout 3 bash -c "exec 3<>/dev/tcp/$1/$2" 2>/dev/null; }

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
  kit_dir "$LOG_DIR" "$UMBP_DIR"
  kit_rm "$CTR"
  docker run -d --name "$CTR" "${KIT_LABELS[@]}" --network=host --ipc=host --shm-size=64G \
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
  kit_rm "$name"
  port_busy "$ip" "$ETCD_PORT" && die "$ip:$ETCD_PORT is already in use; set ETCD_PORT"
  docker run -d --name "$name" "${KIT_LABELS[@]}" --network=host "$ETCD_IMAGE" etcd --data-dir /tmp/etcd \
    --advertise-client-urls "http://$ip:$ETCD_PORT" --listen-client-urls "http://0.0.0.0:$ETCD_PORT" \
    --listen-peer-urls "http://127.0.0.1:$((ETCD_PORT + 1))" \
    --initial-advertise-peer-urls "http://127.0.0.1:$((ETCD_PORT + 1))" \
    --initial-cluster "default=http://127.0.0.1:$((ETCD_PORT + 1))" >/dev/null || die "etcd start failed"
  for _ in $(seq 1 30); do
    [ "$(docker container inspect -f '{{.State.Running}}' "$name" 2>/dev/null)" = true ] \
      || { docker logs --tail 5 "$name" 2>&1; die "etcd ($name) exited"; }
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
  # The readiness wait below greps umbp.log for the server's listening line; the previous server's log moves to
  # umbp.prev.log first, or a re-run matches the old line before the new server has even started.
  docker exec "$CTR" bash -c "pkill -f '[u]mbp_standalone_server'; rm -f /umbp-host/umbp/*
    mv -f $(printf %q "$LOG_DIR/umbp.log") $(printf %q "$LOG_DIR/umbp.prev.log") 2>/dev/null; true" 2>/dev/null
  # UMBP_PRELOAD: the GEM allocator, when the prefill KV cache lives in GEM BOs — it is what lets the
  # server's hipIpcOpenMemHandle map them (see deploy/docker/native/hip_gem_alloc.c).
  # UMBP_GPUS: the prefill GPUs. A prefill rank reports its KV device by its own HIP index, so the
  # server must see the same GPUs in the same order (and touches no other job's GPU on a shared node).
  # UMBP_ENV_EXTRA: space-separated VAR=value pairs (no spaces inside a value) added to the server's environment.
  # UMBP's own pool is ordinary pages registered for GPU access, which KFD tracks as userptr: any page migration under it
  # (compaction) evicts the server's GPU queues until the whole pool is revalidated, and prefill finds UMBP unavailable
  # meanwhile. UMBP_POOL=vmm (default) preloads libumbp_vmm_pool.so, which backs the pool with HIP VMM host memory
  # instead, its chunks spread over the host's NUMA nodes (UMBP_VMM_NUMA=interleave; see
  # deploy/docker/native/umbp_vmm_pool.c). UMBP_POOL=register keeps UMBP's own pool.
  # UMBP_HUGEPAGES=1: back UMBP's own pool with hugetlb pages (the host must have them reserved; implies register).
  local preload="${UMBP_PRELOAD:-}" pool_env=""
  if [ "${UMBP_POOL:-vmm}" = vmm ] && [ "${UMBP_HUGEPAGES:-0}" != 1 ]; then
    preload="${preload:+$preload:}/usr/local/lib/libumbp_vmm_pool.so"
    pool_env="UMBP_VMM_NUMA=${UMBP_VMM_NUMA:-interleave}"
  fi
  docker exec -d "$CTR" bash -c "P=\$(python3 -c 'import mori, os; print(os.path.dirname(mori.__file__))') && \
    ${UMBP_GPUS:+HIP_VISIBLE_DEVICES=$UMBP_GPUS CUDA_VISIBLE_DEVICES=$UMBP_GPUS} \
    UMBP_STANDALONE_ADDRESS=$UMBP_SOCK UMBP_DRAM_CAPACITY=$((gb * 1000000000)) UMBP_DRAM_USE_HUGEPAGES=${UMBP_HUGEPAGES:-0} \
    UMBP_SSD_ENABLED=0 MORI_UMBP_LOG_LEVEL=INFO LD_LIBRARY_PATH=\$P:\$LD_LIBRARY_PATH ${preload:+LD_PRELOAD=$preload} $pool_env ${UMBP_ENV_EXTRA:-} \
    exec \$P/umbp_standalone_server $UMBP_SOCK > $(printf %q "$LOG_DIR/umbp.log") 2>&1"
  for i in $(seq 1 180); do
    grep -q '\[StandaloneServer\] listening' "$LOG_DIR/umbp.log" 2>/dev/null && { log "UMBP server listening (${gb} GB DRAM) after $((i * 10))s"; return 0; }
    docker exec "$CTR" pgrep -f umbp_standalone_server >/dev/null || { tail -5 "$LOG_DIR/umbp.log"; die "UMBP server died"; }
    sleep 10
  done
  die "UMBP server not listening in 1800s"
}

# what: the infera router, inside $CTR on the prefill node.
# why : the module is `infera.server`, NOT `infera.router` — the latter has no __main__.
# how : kv-aware: the router sends each request to the prefill DP rank whose cache holds most of its
#       prefix (session affinity off by default, SESSION_AFFINITY=prefill pins a session's turns).
start_router(){
  local ip="${1:?router bind ip}"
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
  port_busy "$ip" "$ROUTER_PORT" && die "$ip:$ROUTER_PORT is in use by something other than this deployment's router; set ROUTER_PORT"
  # MOONCAKE_SERIAL=1 (--vllm-mooncake-serial): post a request to decode only after its prefill finished. vLLM's
  # decode reserves the whole prompt's KV when a request arrives and starts its pull timeout
  # (VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT); dispatched concurrently, a long prefill queue (an AgentX
  # warmup burst at c768: ~800 cold 128k-token prompts on one DP2 prefill) fills decode with idle
  # reservations and times requests out before their prefill even starts.
  # ROUTER_RUST_LOG: e.g. info,infera_router::render_probe=debug to see the render-parity verdict.
  # DECODE_INPUT_DEMAND / DECODE_REQUEST_WEIGHT: the router chooses the decode DP rank by in-flight input tokens plus
  #   this many tokens per request the rank already holds (a DP decode step waits for its busiest rank).
  # ROUTER_PRELOAD: a library (path inside the container) preloaded into the router (debugging shims). The router
  #   binary listens with a backlog of 4096 by default (~1,000 connections arrive at once at AgentX's warmup phase
  #   switch); the kit does not change it (the binary's --listen-backlog / INFERA_ROUTER_LISTEN_BACKLOG are not
  #   forwarded by `python3 -m infera.server`, and this container gets no such env).
  local serial=""; [ "${MOONCAKE_SERIAL:-1}" = 1 ] && serial=--vllm-mooncake-serial
  # KV_DEFAULT_THINKING (1): render a DeepSeek-V4.1 chat that does not set thinking as vLLM does. vLLM's deepseek_v41
  #   renderer defaults to thinking mode (a "Reasoning Effort: 75 ..." line opens the system prompt, <think> closes the
  #   prompt); the router's default is off, and rendered that way no block hash matches the engine's.
  local thinking=--kv-default-thinking; [ "${KV_DEFAULT_THINKING:-1}" = 1 ] || thinking=--no-kv-default-thinking
  docker exec -d ${ROUTER_RUST_LOG:+-e RUST_LOG=$ROUTER_RUST_LOG} \
    ${ROUTER_PRELOAD:+-e LD_PRELOAD=$ROUTER_PRELOAD} \
    "$CTR" bash -c "exec python3 -m infera.server \
    --host 0.0.0.0 --port $ROUTER_PORT --router-backend rust \
    --discovery-backend etcd --etcd-endpoint $ip:$ETCD_PORT \
    --request-transport http --kv-event-transport zmq \
    --router-policy kv-aware --router-tokenizer-path $(printf %q "$TOKENIZER") \
    --kv-prefill-overlap-weight ${KV_PREFILL_W:-20} --kv-decode-overlap-weight ${KV_DECODE_W:-2} \
    --session-affinity ${SESSION_AFFINITY:-off} --pd-prefill-guard-release completion $serial $thinking \
    --decode-input-demand ${DECODE_INPUT_DEMAND:-on} --decode-request-weight ${DECODE_REQUEST_WEIGHT:-125000} \
    --timeout-keep-alive 600 ${ROUTER_EXTRA_ARGS:-} > $(printf %q "$LOG_DIR/router.log") 2>&1"
  wait_health "http://$ip:$ROUTER_PORT/health" 24 5 || { tail -30 "$LOG_DIR/router.log"; die "router did not come up"; }
  log "router up on :$ROUTER_PORT (rust, kv-aware, session affinity ${SESSION_AFFINITY:-off}${serial:+, serial Mooncake legs})"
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

# what: wait for the leg on PORT of node H to serve, polling from INSIDE the node's container. Its process must be alive
#       (checked first) and its /health must answer: a /health answer alone could come from another server on the port,
#       and a leg that died at start-up fails here at once instead of after READY_TIMEOUT.
wait_leg(){
  local h="$1" ip="$2" port="$3" role="$4" tries=$(( (${READY_TIMEOUT:-3600} + 14) / 15 )) i
  for i in $(seq 1 "$tries"); do
    if ! on "$h" "docker exec $CTR pgrep -f -- 'infera.engine.vllm.*--port $port( |\$)' >/dev/null"; then
      # || true: a log with no such line (a SIGKILLed leg) must not end an errexit caller before the warning.
      { grep -aE 'Error|error:|Traceback' "$LOG_DIR/$role.log" | tail -5; } || true
      warn "  $role leg died"; return 1
    fi
    if on "$h" "docker exec $CTR curl -sf -m5 http://$ip:$port/health >/dev/null 2>&1"; then
      log "  $role ($ip:$port) serving after $((i * 15))s"; return 0
    fi
    sleep 15
  done
  warn "  $role ($ip:$port) did NOT come up in $((tries * 15))s"; return 1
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
