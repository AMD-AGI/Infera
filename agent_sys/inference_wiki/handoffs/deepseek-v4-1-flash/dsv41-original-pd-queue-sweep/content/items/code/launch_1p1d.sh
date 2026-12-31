#!/usr/bin/env bash
# Start one recorded DeepSeek-V4.1 Flash vLLM 1P1D deployment on one node as the source kit did: the engine container,
# etcd, the UMBP standalone server, the prefill and decode legs from a Handoff's retained prefill.cmd and decode.cmd,
# then the Infera router. README.md next to this file lists the recorded values per Handoff.
# Derived from Infera 054985cc1e03 examples/vllm_1p1d_dsv41_flash (common.sh, engine/up.sh, engine/leg.sh), with the
# optional hooks the same kit has at Infera 8b65e8825, which later runs used (extra mounts, UMBP GPUs, preloads, env).
#   P_CMD D_CMD  retained prefill.cmd and decode.cmd: line 1 gives GPUs, port and memory mode, line 2 is the command
#   RUNTIME_ENV  the run's retained runtime.env: router port (AIPERF_SERVER_URL), UMBP pool GB (TOTAL_CPU_DRAM_GB)
#   NODE_IP      this node's data-plane address; it replaces the commands' documentation address 192.0.2.x
#   IMAGE MODEL_MOUNT TOKENIZER LOG_DIR UMBP_DIR  engine image, host weights dir (mounted at the same path), model dir
#                for the router, host log dir (the Mooncake topology files go there too), new host dir for the UMBP
#                socket. Export the commands' ${WIKI_PATH_NNN} aliases as paths inside the container.
#   Router: KV_PREFILL_W (20) KV_DECODE_W (2) SESSION_AFFINITY (prefill) MOONCAKE_SERIAL (1) ROUTER_PRELOAD
#           ROUTER_RUST_LOG ROUTER_EXTRA_ARGS. UMBP: UMBP_GPUS (prefill GPUs) UMBP_PRELOAD_EXTRA UMBP_ENV_EXTRA.
#           Container: CTR (dsv41_pd) CTR_MOUNT_EXTRA (src:dst[:ro] ...). RDMA_GPU_NICS: NIC of GPU index k at
#           position k (default: the command's Mooncake devices; a single device serves every GPU).
set -euo pipefail
: "${P_CMD:?}" "${D_CMD:?}" "${RUNTIME_ENV:?}" "${NODE_IP:?}" "${IMAGE:?}" "${MODEL_MOUNT:?}" "${TOKENIZER:?}"
: "${LOG_DIR:?}" "${UMBP_DIR:?}"
CTR=${CTR:-dsv41_pd} SOCK=unix:///umbp-host/umbp/standalone.grpc.sock
leg() { tail -1 "$1" | sed -E "s/192\.0\.2\.[0-9]+/$NODE_IP/g"; }
P_LINE=$(leg "$P_CMD") D_LINE=$(leg "$D_CMD")
read -r P_GPUS P_PORT < <(sed -nE '1s/.* GPUs ([0-9,]+) .* port ([0-9]+) .*/\1 \2/p' "$P_CMD")
read -r D_GPUS D_PORT < <(sed -nE '1s/.* GPUs ([0-9,]+) .* port ([0-9]+) .*/\1 \2/p' "$D_CMD")
ETCD_PORT=$(grep -oE -- '--etcd-endpoint [^ ]+' <<<"$P_LINE" | sed 's/.*://')
# etcd listens on loopback only (the recorded runs used the node address; on one node the legs and the router reach
# it the same way), so no other host can read or rewrite the worker registry.
P_LINE=$(sed -E "s#--etcd-endpoint [^ ]+#--etcd-endpoint 127.0.0.1:$ETCD_PORT#" <<<"$P_LINE")
D_LINE=$(sed -E "s#--etcd-endpoint [^ ]+#--etcd-endpoint 127.0.0.1:$ETCD_PORT#" <<<"$D_LINE")
ROUTER_PORT=$(sed -n 's/^AIPERF_SERVER_URL=.*://p' "$RUNTIME_ENV")
UMBP_GB=$(sed -n 's/^TOTAL_CPU_DRAM_GB=//p' "$RUNTIME_ENV")
wait_http() {
  local i
  for ((i = 0; i < $2; i++)); do curl -sf -m5 "$1" > /dev/null 2>&1 && return 0; sleep 5; done
  echo "no answer from $1" >&2; exit 1
}
# The container's root may map to an unprivileged user on network storage, so the two directories stay writable for
# all; the sticky bit, with the kernel's default protected_symlinks, keeps other users from replacing or redirecting
# the files written here. Prefer fresh directories under a parent only you can enter.
mkdir -p "$LOG_DIR" "$UMBP_DIR" && chmod 1777 "$LOG_DIR" "$UMBP_DIR"

# Engine container: every process below is a docker exec into it. nofile is raised for the router's connections.
gids=() extra=()
for g in video render; do gid=$(getent group "$g" | cut -d: -f3); [ -n "$gid" ] && gids+=(--group-add "$gid"); done
for m in ${CTR_MOUNT_EXTRA:-}; do extra+=(-v "$m"); done
docker run -d --name "$CTR" --network=host --ipc=host --shm-size=64G \
  --device=/dev/kfd --device=/dev/dri --device=/dev/infiniband "${gids[@]}" \
  --cap-add=SYS_PTRACE --cap-add=IPC_LOCK --security-opt seccomp=unconfined \
  --ulimit memlock=-1:-1 --ulimit nofile=1048576:1048576 \
  -v "$MODEL_MOUNT:$MODEL_MOUNT:ro" -v "$LOG_DIR:$LOG_DIR" -v "$UMBP_DIR:/umbp-host/umbp" \
  "${extra[@]}" --entrypoint '' "$IMAGE" sleep infinity

# etcd: both legs and the router register here, so the router pairs the legs with no static worker list.
docker run -d --name "$CTR-etcd" --network=host quay.io/coreos/etcd:v3.5.14 etcd --data-dir /tmp/etcd \
  --advertise-client-urls "http://127.0.0.1:$ETCD_PORT" --listen-client-urls "http://127.0.0.1:$ETCD_PORT" \
  --listen-peer-urls "http://127.0.0.1:$((ETCD_PORT + 1))" \
  --initial-advertise-peer-urls "http://127.0.0.1:$((ETCD_PORT + 1))" \
  --initial-cluster "default=http://127.0.0.1:$((ETCD_PORT + 1))"
wait_http "http://127.0.0.1:$ETCD_PORT/health" 6

# UMBP standalone server, when the prefill command names it: the host-DRAM KV pool both prefill ranks share. It maps
# the prefill KV cache over HIP IPC, so it preloads the GEM allocator when the prefill keeps that cache in GEM BOs.
if [[ $P_LINE == *UMBP_STANDALONE_ADDRESS=* ]]; then
  pre="" ug=${UMBP_GPUS-$P_GPUS}
  if [[ $(head -1 "$P_CMD") == *" mr=gem"* ]]; then pre=/usr/local/lib/libhip_gem_alloc.so; fi
  if [ -n "${UMBP_PRELOAD_EXTRA:-}" ]; then pre="${pre:+$pre:}$UMBP_PRELOAD_EXTRA"; fi
  docker exec -d "$CTR" bash -c "P=\$(python3 -c 'import mori, os; print(os.path.dirname(mori.__file__))') && \
    ${ug:+HIP_VISIBLE_DEVICES=$ug CUDA_VISIBLE_DEVICES=$ug} \
    UMBP_STANDALONE_ADDRESS=$SOCK UMBP_DRAM_CAPACITY=$((UMBP_GB * 1000000000)) UMBP_DRAM_USE_HUGEPAGES=0 \
    UMBP_SSD_ENABLED=0 MORI_UMBP_LOG_LEVEL=INFO LD_LIBRARY_PATH=\$P:\$LD_LIBRARY_PATH ${pre:+LD_PRELOAD=$pre} ${UMBP_ENV_EXTRA:-} \
    exec \$P/umbp_standalone_server $SOCK > $LOG_DIR/umbp.log 2>&1"
  for _ in $(seq 180); do grep -q '\[StandaloneServer\] listening' "$LOG_DIR/umbp.log" 2> /dev/null && break; sleep 10; done
  grep -q '\[StandaloneServer\] listening' "$LOG_DIR/umbp.log" || { echo "UMBP server not listening" >&2; exit 1; }
fi

# Legs, each from its retained command: the Mooncake topology file is rewritten as the kit wrote it (GPU index k uses
# NIC k, each socket half of the NICs), and the commands' path aliases are passed in from this shell.
envs=()
for v in ${!WIKI_PATH_@}; do envs+=(-e "$v=${!v}"); done
for role in prefill decode; do
  if [ $role = prefill ]; then line=$P_LINE gpus=$P_GPUS; else line=$D_LINE gpus=$D_GPUS; fi
  nics=${RDMA_GPU_NICS:-$(tr -d '\\' <<<"$line" | grep -o '"device_name":"[^"]*"' | head -1 | cut -d'"' -f4)}
  python3 - "$gpus" "$nics" "$LOG_DIR/mc-topo-$role.json" << 'PY'
import json, sys
gpus = [int(g) for g in sys.argv[1].split(",")]
nics = sys.argv[2].split(",")
nics = nics * 8 if len(nics) == 1 else nics
half = len(nics) // 2
t = {f"cuda:{i}": [[nics[g]], []] for i, g in enumerate(gpus)}
t.update({"cpu:0": [list(dict.fromkeys(nics[:half])), []], "cpu:1": [list(dict.fromkeys(nics[half:])), []]})
import os
with os.fdopen(os.open(sys.argv[3], os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, 0o644), "w") as f:
    json.dump(t, f)
PY
  line=$(sed -E "s#MC_CUSTOM_TOPO_JSON=[^ ]+#MC_CUSTOM_TOPO_JSON=$LOG_DIR/mc-topo-$role.json#" <<<"$line")
  docker exec -d "${envs[@]}" "$CTR" bash -c "$line > '$LOG_DIR/$role.log' 2>&1"
done
wait_http "http://$NODE_IP:$P_PORT/health" 720
wait_http "http://$NODE_IP:$D_PORT/health" 720

# Router, last, kv-aware over the legs it finds in etcd. INFERA_VLLM_MOONCAKE_SERIAL=1 posts a request to decode only
# after its prefill finished (the serial dispatch); ROUTER_PRELOAD is a library path inside the container.
docker exec -d -e INFERA_VLLM_MOONCAKE_SERIAL="${MOONCAKE_SERIAL:-1}" ${ROUTER_RUST_LOG:+-e RUST_LOG=$ROUTER_RUST_LOG} \
  ${ROUTER_PRELOAD:+-e LD_PRELOAD=$ROUTER_PRELOAD} \
  "$CTR" bash -c "exec python3 -m infera.server \
  --host 0.0.0.0 --port $ROUTER_PORT --router-backend rust \
  --discovery-backend etcd --etcd-endpoint 127.0.0.1:$ETCD_PORT \
  --request-transport http --kv-event-transport zmq \
  --router-policy kv-aware --router-tokenizer-path $TOKENIZER \
  --kv-prefill-overlap-weight ${KV_PREFILL_W:-20} --kv-decode-overlap-weight ${KV_DECODE_W:-2} \
  --session-affinity ${SESSION_AFFINITY:-prefill} --pd-prefill-guard-release completion \
  --timeout-keep-alive 600 ${ROUTER_EXTRA_ARGS:-} > $LOG_DIR/router.log 2>&1"
wait_http "http://$NODE_IP:$ROUTER_PORT/health" 24
echo "router http://$NODE_IP:$ROUTER_PORT, logs in $LOG_DIR"
