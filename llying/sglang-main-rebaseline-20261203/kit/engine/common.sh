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

for var in PREFILL_NODE_IP DECODE_NODE_IP MODEL IMAGE WORK_DIR; do
    case "${!var}" in "<"*) die "edit env.sh: $var is still a placeholder" ;; esac
done
[[ "$PREFILL_WORKERS" == 1 || "$PREFILL_WORKERS" == 2 ]] || die "PREFILL_WORKERS must be 1 or 2"
[[ "$DECODE_WORKERS" == 1 || "$DECODE_WORKERS" == 2 ]] || die "DECODE_WORKERS must be 1 or 2"
[[ "$MTP_STEPS" == 3 || "$MTP_STEPS" == 4 || "$MTP_STEPS" == 5 ]] || die "MTP_STEPS must be 3, 4 or 5"
[[ "$DECODE_WORKERS" == 1 || "$DECODE_NODE_IP" != "$PREFILL_NODE_IP" ]] ||
    die "DECODE_WORKERS=2 needs its own decode node (DECODE_NODE_IP != PREFILL_NODE_IP)"
derive_names() {
    ROUTER_URL="http://$PREFILL_NODE_IP:$ROUTER_PORT"
    PREFILL_CONTAINERS=("$CTR-agentx" "$CTR-eval" "$CTR-router" "$CTR-prefill0" "$CTR-prefill1" "$CTR-etcd")
    DECODE_CONTAINER="$CTR-decode"
    DECODE_CONTAINERS=("$DECODE_CONTAINER")
    ((DECODE_WORKERS == 1)) || DECODE_CONTAINERS+=("$CTR-decode1")
}
derive_names
# The env.sh settings of a deployment (not the benchmark ones): recorded per
# run, and forwarded to the decode node.
KIT_VARS=(PREFILL_NODE_IP DECODE_NODE_IP DECODE_SSH MODEL SERVED_MODEL IMAGE WORK_DIR
    RDMA_DEVICES MC_GID_INDEX MOONCAKE_DISABLE_HIP_DMABUF PREFILL_WORKERS PREFILL0_GPUS PREFILL1_GPUS DECODE_GPUS DECODE_WORKERS DECODE1_GPUS
    SIM_ACCEPT_LEN MTP_STEPS DECODE_REQUEST_WEIGHT KF_KERNELS DRAFT_MOE_FP8
    PREFILL_EXTRA_ARGS DECODE_EXTRA_ARGS ROUTER_EXTRA_ARGS
    RECIPE HICACHE_SIZE_GB PREFILL_HICACHE KIT_NO_HOST_LIBIONIC PREFILL_MEM_CAP DECODE_MEM_CAP
    ENGINE_ENV_EXTRA PREFILL_ENV_EXTRA DECODE_ENV_EXTRA ENGINE_MOUNT_EXTRA PREFILL_MOUNT_EXTRA DECODE_MOUNT_EXTRA
    ETCD_PORT ETCD_PEER_PORT ROUTER_PORT PREFILL_PORT DECODE_PORT BOOTSTRAP_PORT
    KV_EVENTS_PORT KV_SNAPSHOT_PORT ETCD_IMAGE CTR)

# The SGLang tree of the image; patches/ holds whole-file copies of some of its
# files (README "Source patches").
SRT=/sgl-workspace/sglang/python/sglang/srt

INFERENCEX_REPO="${INFERENCEX_REPO:-https://github.com/SemiAnalysisAI/InferenceX.git}"
INFERENCEX_REF="${INFERENCEX_REF:-918524ff94045b3f091115f1051c22a8588edf2b}"
IX="$WORK_DIR/cache/InferenceX"

# on_decode COMMAND: run one shell command line on the decode node.
# DECODE_SSH=local (one-node deployment inside a job, where ssh is refused): run it here.
on_decode() { if [[ "$DECODE_SSH" == local ]]; then bash -c "$1"; else ssh -o BatchMode=yes "$DECODE_SSH" "$1"; fi; }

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

# wait_health URL CONTAINER [decode]: poll URL until it answers; fail if
# CONTAINER (on this node, or on the decode node) stops.
wait_health() {
    local url="$1" container="$2" where="${3:-}" running
    until curl -sf -m 5 -o /dev/null "$url"; do
        if [[ "$where" == decode ]]; then
            running="$(on_decode "docker inspect -f '{{.State.Running}}' $container" 2>/dev/null || true)"
        else
            running="$(docker inspect -f '{{.State.Running}}' "$container" 2>/dev/null || true)"
        fi
        [[ "$running" == true ]] ||
            die "$container stopped while waiting for $url; see: ${where:+ssh $DECODE_SSH }docker logs $container"
        sleep 10
    done
}

# check_base_files [decode]: the image (on this node, or on the decode node)
# holds the files patches/ replaces exactly as they were cut against
# (patches/BASE_MD5SUMS). A whole-file copy over any other version would
# silently drop that version's changes.
check_base_files() {
    local where="${1:-}" files cmd got
    # RECIPE=main mounts no patch over the image, so there is nothing to match.
    [[ "$RECIPE" != main ]] || return 0
    files="$(awk '{print $2}' "$KIT/patches/BASE_MD5SUMS" | tr '\n' ' ')"
    cmd="docker run --rm --network none --entrypoint sh $IMAGE -c 'cd $SRT && md5sum $files'"
    if [[ "$where" == decode ]]; then got="$(on_decode "$cmd")"; else got="$(bash -c "$cmd")"; fi ||
        die "cannot read the base files from $IMAGE${where:+ on the decode node}"
    diff <(sort -k2 <<<"$got") <(sort -k2 "$KIT/patches/BASE_MD5SUMS") >&2 ||
        die "$IMAGE${where:+ on the decode node} differs from patches/BASE_MD5SUMS (diff above): build it from deploy/docker/Dockerfile.sglang (README \"Image\")"
}

# inferencex_checkout: InferenceX at INFERENCEX_REF in $IX (AgentX and GSM8K).
inferencex_checkout() {
    if [[ ! -d "$IX/.git" ]]; then
        git clone --filter=blob:none "$INFERENCEX_REPO" "$IX"
        git -C "$IX" checkout --detach "$INFERENCEX_REF"
        git -C "$IX" submodule update --init --recursive
    fi
    [[ "$(git -C "$IX" rev-parse HEAD)" == "$INFERENCEX_REF" ]] ||
        die "InferenceX checkout $IX is not at $INFERENCEX_REF"
}
