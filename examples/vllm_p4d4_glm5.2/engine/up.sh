#!/usr/bin/env bash
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
# Bring up the deployment on this node: etcd -> prefill (GPUs 0-3) and decode
# (GPUs 4-7) -> router. Each run gets a directory under $WORK_DIR/runs that
# records the settings used; smoke.sh, eval.sh, agentx.sh and down.sh write
# into it. InferenceX restarts the server for every benchmark point: run
# down.sh and up.sh again rather than reusing a deployment.
#
# Usage: bash engine/up.sh            (RUN_ID=<name> to name the run directory)
KIT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# shellcheck source=common.sh
source "$KIT/engine/common.sh"
[[ -d "$MODEL" ]] || die "MODEL is not a directory on this host: $MODEL"
if [[ -n "$SIM_ACCEPT_LEN" && "$SIM_ACCEPT_LEN" != "$(golden_al "$MTP_N")" ]]; then
    echo "warning: SIM_ACCEPT_LEN=$SIM_ACCEPT_LEN is not InferenceX's golden value for MTP_N=$MTP_N ($(golden_al "$MTP_N"))" >&2
fi
for c in "${CONTAINERS[@]}"; do
    ! docker inspect --type container "$c" >/dev/null 2>&1 || die "$c exists: bash engine/down.sh first"
done
# The driver returns a removed deployment's VRAM only after a while: wait (up to
# 15 minutes) until no GPU holds more than 4 GiB.
for ((i = 0; i < 90; i++)); do
    busy="$(for f in /sys/class/drm/card*/device/mem_info_vram_used; do echo $(($(cat "$f") >> 30)); done | awk '$1 > 4' | wc -l)"
    ((busy == 0)) && break
    ((i == 0)) && echo "waiting for $busy GPU(s) to free their VRAM"
    sleep 10
done
((busy == 0)) || die "$busy GPU(s) still hold more than 4 GiB of VRAM; check rocm-smi"

RUN_DIR="$WORK_DIR/runs/${RUN_ID:-$(date -u +%Y%m%dT%H%M%SZ)}"
mkdir -p "$RUN_DIR"
for var in "${KIT_VARS[@]}"; do
    printf '%s=%q\n' "$var" "${!var}"
done >"$RUN_DIR/engine-config.env"
echo "$RUN_DIR" >"$WORK_DIR/current_run"

echo "===== 1. etcd ====="
docker run -d --name "$CTR-etcd" --network host --entrypoint /usr/local/bin/etcd "$ETCD_IMAGE" \
    --advertise-client-urls "http://$NODE_IP:$ETCD_PORT" \
    --listen-client-urls "http://0.0.0.0:$ETCD_PORT" \
    --listen-peer-urls "http://127.0.0.1:$ETCD_PEER_PORT" \
    --initial-advertise-peer-urls "http://127.0.0.1:$ETCD_PEER_PORT" \
    --initial-cluster "default=http://127.0.0.1:$ETCD_PEER_PORT" >/dev/null
wait_health "http://$NODE_IP:$ETCD_PORT/version" "$CTR-etcd"

echo "===== 2. engines: prefill GPUs 0-3, decode GPUs 4-7 (cold start takes 10-15 minutes) ====="
bash "$KIT/engine/worker.sh" prefill
# Two containers creating the same named cache volume at once can fail.
sleep 30
bash "$KIT/engine/worker.sh" decode
wait_health "http://$NODE_IP:$PREFILL_PORT/health" "$CTR-prefill"
wait_health "http://$NODE_IP:$DECODE_PORT/health" "$CTR-decode"

echo "===== 3. router: kv-aware, session affinity on prefill picks, decode DP rank by demand ====="
read -ra router_extra <<<"$ROUTER_EXTRA_ARGS"
# --vllm-mooncake-serial: the router posts the decode leg only after the prefill
# has answered. The prefill reorders its queue (cache-aware admission); with both
# legs at once the decode could hold KV for requests the prefill has not started
# while the prefill holds finished KV the decode has not reserved.
docker run -d --name "$CTR-router" --network host --ulimit nofile=1048576:1048576 -v "$MODEL:$MODEL:ro" "$IMAGE" \
    python3 -m infera.server --host 0.0.0.0 --port "$ROUTER_PORT" --router-backend rust \
    --discovery-backend etcd --etcd-endpoint "$NODE_IP:$ETCD_PORT" \
    --request-transport http --kv-event-transport zmq --router-tokenizer-path "$MODEL" \
    --router-policy kv-aware --kv-prefill-overlap-weight 20 --kv-decode-overlap-weight 2 \
    --session-affinity prefill --pd-prefill-guard-release completion --decode-input-demand on \
    --decode-request-weight "$DECODE_REQUEST_WEIGHT" --vllm-mooncake-serial "${router_extra[@]}" >/dev/null
wait_health "$ROUTER_URL/health" "$CTR-router"
modes() {
    curl -sf -m 10 "$ROUTER_URL/v1/workers" | python3 -c \
        'import json, sys; print(*sorted(w["disagg_mode"] for w in json.load(sys.stdin)["workers"]))'
}
until [[ "$(modes 2>/dev/null)" == "decode prefill" ]]; do
    for c in "$CTR-prefill" "$CTR-decode"; do
        [[ "$(docker inspect -f '{{.State.Running}}' "$c")" == true ]] ||
            die "$c stopped before registering with the router; see: docker logs $c"
    done
    sleep 10
done
curl -sf -m 10 "$ROUTER_URL/v1/workers" >"$RUN_DIR/workers.json"
echo "===== up: $ROUTER_URL  SIM_ACCEPT_LEN=${SIM_ACCEPT_LEN:-real}  MTP_N=$MTP_N  run=$RUN_DIR ====="
