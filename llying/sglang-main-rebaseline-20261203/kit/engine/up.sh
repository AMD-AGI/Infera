#!/usr/bin/env bash
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
# Bring up the deployment from the prefill node: etcd -> two prefills here and
# the decode on the decode node -> router. Each run gets a directory under
# $WORK_DIR/runs that records the settings used; smoke.sh, eval.sh, agentx.sh
# and down.sh write into it.
#
# Usage: bash engine/up.sh            (RUN_ID=<name> to name the run directory)
KIT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# shellcheck source=common.sh
source "$KIT/engine/common.sh"
[[ -d "$MODEL" ]] || die "MODEL is not a directory on this host: $MODEL"
check_base_files
[[ "$DECODE_NODE_IP" == "$PREFILL_NODE_IP" ]] || check_base_files decode

RUN_DIR="$WORK_DIR/runs/${RUN_ID:-$(date -u +%Y%m%dT%H%M%SZ)}"
mkdir -p "$RUN_DIR"
for var in "${KIT_VARS[@]}"; do
    printf '%s=%q\n' "$var" "${!var}"
done >"$RUN_DIR/engine-config.env"
echo "$RUN_DIR" >"$WORK_DIR/current_run"

echo "===== 1. etcd ====="
docker run -d --name "$CTR-etcd" --network host --entrypoint /usr/local/bin/etcd "$ETCD_IMAGE" \
    --advertise-client-urls "http://$PREFILL_NODE_IP:$ETCD_PORT" \
    --listen-client-urls "http://0.0.0.0:$ETCD_PORT" \
    --listen-peer-urls "http://127.0.0.1:$ETCD_PEER_PORT" \
    --initial-advertise-peer-urls "http://127.0.0.1:$ETCD_PEER_PORT" \
    --initial-cluster "default=http://127.0.0.1:$ETCD_PEER_PORT" >/dev/null
wait_health "http://$PREFILL_NODE_IP:$ETCD_PORT/version" "$CTR-etcd"

prefills=()
for ((i = 0; i < PREFILL_WORKERS; i++)); do prefills+=("$CTR-prefill$i"); done
echo "===== 2. engines: $PREFILL_WORKERS prefill(s) here, $DECODE_WORKERS decode(s) on $DECODE_SSH (cold start takes 10-15 minutes) ====="
for ((i = 0; i < PREFILL_WORKERS; i++)); do bash "$KIT/engine/worker.sh" prefill "$i"; done
# The decode node reads the same env.sh; this invocation's settings ride along.
forward="$(sed 's/$/ /' "$RUN_DIR/engine-config.env" | tr -d '\n')"
for ((i = 0; i < DECODE_WORKERS; i++)); do
    on_decode "$forward bash $(printf %q "$KIT/engine/worker.sh") decode $i"
done
for ((i = 0; i < PREFILL_WORKERS; i++)); do
    wait_health "http://$PREFILL_NODE_IP:$((PREFILL_PORT + 256 * i))/health" "$CTR-prefill$i"
done
for ((i = 0; i < DECODE_WORKERS; i++)); do
    wait_health "http://$DECODE_NODE_IP:$((DECODE_PORT + 256 * i))/health" "${DECODE_CONTAINERS[$i]}" decode
done

echo "===== 3. router: kv-aware, session affinity on prefill picks ====="
read -ra router_extra <<<"$ROUTER_EXTRA_ARGS"
docker run -d --name "$CTR-router" --network host -v "$MODEL:$MODEL:ro" "$IMAGE" \
    python3 -m infera.server --host 0.0.0.0 --port "$ROUTER_PORT" --router-backend rust \
    --discovery-backend etcd --etcd-endpoint "$PREFILL_NODE_IP:$ETCD_PORT" \
    --request-transport http --kv-event-transport zmq --router-tokenizer-path "$MODEL" \
    --router-policy kv-aware --kv-prefill-overlap-weight 20 --kv-decode-overlap-weight 2 \
    --session-affinity prefill --pd-prefill-guard-release completion --decode-input-demand on \
    $([[ "$DECODE_REQUEST_WEIGHT" == 0 ]] || echo --decode-request-weight "$DECODE_REQUEST_WEIGHT") "${router_extra[@]}" >/dev/null
wait_health "$ROUTER_URL/health" "$CTR-router"
# A prefill registers only after infera's start-up probe has moved KV to every
# decode rank, a minute or more after its /health answers.
modes() {
    curl -sf -m 10 "$ROUTER_URL/v1/workers" | python3 -c \
        'import json, sys; print(*sorted(w["disagg_mode"] for w in json.load(sys.stdin)["workers"]))'
}
want="$(printf 'decode %.0s' "${DECODE_CONTAINERS[@]}")$(printf 'prefill %.0s' "${prefills[@]}")"
want="${want% }"
until [[ "$(modes 2>/dev/null)" == "$want" ]]; do
    for c in "${prefills[@]}"; do
        [[ "$(docker inspect -f '{{.State.Running}}' "$c")" == true ]] ||
            die "$c stopped before registering with the router; see: docker logs $c"
    done
    sleep 10
done
curl -sf -m 10 "$ROUTER_URL/v1/workers" >"$RUN_DIR/workers.json"
echo "router workers: $PREFILL_WORKERS prefill + $DECODE_WORKERS decode"
echo "===== up: $ROUTER_URL  SIM_ACCEPT_LEN=${SIM_ACCEPT_LEN:-real}  run=$RUN_DIR ====="
