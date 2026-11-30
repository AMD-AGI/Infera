#!/usr/bin/env bash
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
# Sourced by every script in engine/, never run directly. The caller sets KIT,
# the kit root.
# shellcheck disable=SC2034  # the scripts that source this file use the variables
set -euo pipefail
# shellcheck source=../env.sh
source "$KIT/env.sh"

die() { echo "$*" >&2; exit 1; }

for var in NODE_IP MODEL IMAGE WORK_DIR; do
    case "${!var}" in "<"*) die "edit env.sh: $var is still a placeholder" ;; esac
done
[[ "$GEM" == 0 || "$GEM" == 1 ]] || die "GEM must be 0 or 1"
derive_names() {
    ROUTER_URL="http://$NODE_IP:$ROUTER_PORT"
    CONTAINERS=("$CTR-agentx" "$CTR-eval" "$CTR-router" "$CTR-decode" "$CTR-prefill" "$CTR-etcd")
}
derive_names
# The env.sh settings of a deployment (not the benchmark ones): recorded per run.
KIT_VARS=(NODE_IP MODEL SERVED_MODEL IMAGE WORK_DIR RDMA_DEVICES MC_GID_INDEX GEM
    SIM_ACCEPT_LEN MTP_N DECODE_REQUEST_WEIGHT CPU_KV_BYTES PREFILL_EXTRA_ARGS DECODE_EXTRA_ARGS ROUTER_EXTRA_ARGS
    ETCD_PORT ETCD_PEER_PORT ROUTER_PORT PREFILL_PORT DECODE_PORT BOOTSTRAP_PORT DP_RPC_PORT ETCD_IMAGE CTR)

# InferenceX main at the commit the reference numbers used: AgentX client
# (infx.bench agentic), GSM8K (infx.bench eval) and the AL gate.
INFERENCEX_REPO="${INFERENCEX_REPO:-https://github.com/SemiAnalysisAI/InferenceX.git}"
INFERENCEX_REF="${INFERENCEX_REF:-d490919c996b5169a3e9345ae3c64e32ccfba357}"
IX="$WORK_DIR/cache/InferenceX"

# InferenceX's golden MTP acceptance length per draft length (glm-5.2 MTP).
golden_al() {
    case "$1" in 1) echo 1.84 ;; 2) echo 2.50 ;; 3) echo 2.99 ;; 4) echo 3.33 ;; 5) echo 3.61 ;; 6) echo 3.78 ;;
    7) echo 3.91 ;; 8) echo 4.06 ;; *) die "no golden AL for MTP_N=$1" ;; esac
}

# run_dir: the directory up.sh created for the current deployment.
run_dir() {
    [[ -f "$WORK_DIR/current_run" ]] || die "no run found: bash engine/up.sh first"
    cat "$WORK_DIR/current_run"
}

# load_run: set RUN_DIR and restore the settings up.sh recorded there. The
# environment of this invocation may differ from the one up.sh ran with (e.g.
# ROUTER_PORT=... bash engine/up.sh), so the names derived from them follow.
load_run() {
    RUN_DIR="$(run_dir)"
    # shellcheck source=/dev/null
    source "$RUN_DIR/engine-config.env"
    derive_names
}

# wait_health URL CONTAINER: poll URL until it answers; fail if CONTAINER stops.
wait_health() {
    local url="$1" container="$2" running
    until curl -sf -m 5 -o /dev/null "$url"; do
        running="$(docker inspect -f '{{.State.Running}}' "$container" 2>/dev/null || true)"
        [[ "$running" == true ]] || die "$container stopped while waiting for $url; see: docker logs $container"
        sleep 10
    done
}

# inferencex_checkout: InferenceX at INFERENCEX_REF in $IX.
inferencex_checkout() {
    if [[ ! -d "$IX/.git" ]]; then
        git clone --filter=blob:none "$INFERENCEX_REPO" "$IX"
        git -C "$IX" checkout --detach "$INFERENCEX_REF"
    fi
    [[ "$(git -C "$IX" rev-parse HEAD)" == "$INFERENCEX_REF" ]] ||
        die "InferenceX checkout $IX is not at $INFERENCEX_REF"
}
