#!/usr/bin/env bash
# Validate the Infera PR branch llying/vllm-p4d4-glm5.2 (worktree infera-pr-vllm-p4d4) on this node, the way its
# README says: CI-equivalent unit / Rust checks, the image from deploy/docker/Dockerfile.vllm.glm52, then the example kit
# as a user would run it: up (real acceptance) -> smoke -> eval (GSM8K C152 + AL gate) -> down -> up (SIM 3.33) ->
# AgentX C152 (3600 s) -> down.   pr_validate.sh [STEPS]   (default "ci image kit-eval kit-score")
set -uo pipefail
. /perf_apps/liyingli/bench_agentx/vllm-p4d4-aus-20261127/site/env.sh
SRC=/perf_apps/liyingli/bench_agentx/infera-pr-vllm-p4d4
NODE=${NODE:-$(hostname -s)}
P=$W/results/probe-$NODE   # GEM / NIC map decided by probe/probe_node.sh
GEM=$(cat "$P/gem" 2>/dev/null || echo 1)
GPU_NICS=$(awk '{print $2}' "$P/gpu-nic.txt" 2>/dev/null | paste -sd, -)
GPU_NICS=${GPU_NICS:-ionic_0,ionic_1,ionic_2,ionic_3,ionic_4,ionic_5,ionic_6,ionic_7}
O=$W/results/pr-validate-$(date -u +%m%d%H%M)
mkdir -p "$O"
STEPS=${1:-ci image kit-eval kit-score}
TAG=infera-vllm-glm52:pr-$(git -C "$SRC" rev-parse --short=8 HEAD)
log() { echo "$(ts) $NODE: $*" | tee -a "$O/summary.txt"; }
log "GEM=$GEM NICs=$GPU_NICS branch $(git -C "$SRC" rev-parse HEAD) steps: $STEPS"
# A private copy of the tree: the build context and the kit stay fixed while this runs.
T=/tmp/lyl-pr-src; rm -rf "$T"
git -C "$SRC" archive --format=tar HEAD | (mkdir -p "$T" && tar -x -C "$T")

for step in $STEPS; do case $step in
ci)
    pull_image python:3.10 > /dev/null; pull_image rust:latest > /dev/null
    docker run --rm -v "$T:/src" -w /src python:3.10 bash -c \
        'pip install -q -e ".[dev,gaie,projection]" && pytest -m "not slow and not integration" -q 2>&1 | tail -15' \
        > "$O/ci-pytest.log" 2>&1; log "ci pytest rc=$? $(tail -1 "$O/ci-pytest.log")"
    docker run --rm -v "$T:/src" -w /src/rust rust:latest bash -c \
        'rustup component add rustfmt clippy >/dev/null 2>&1; apt-get update -qq >/dev/null && apt-get install -y -qq libclang-dev protobuf-compiler >/dev/null 2>&1; cargo fmt --all -- --check && cargo clippy --locked --all-targets -- -D warnings && cargo test --locked 2>&1 | grep -E "^test result|FAILED|panicked"' \
        > "$O/ci-rust.log" 2>&1; log "ci rust rc=$? $(grep -c '^test result: ok' "$O/ci-rust.log") ok suites, $(grep -c FAILED "$O/ci-rust.log") FAILED"
    ;;
image)
    pull_image "$NIGHTLY_BASE" > /dev/null || { log "pull failed"; exit 1; }
    t0=$(date +%s)
    ( cd "$T" && DOCKER_BUILDKIT=1 docker build --progress plain -f deploy/docker/Dockerfile.vllm.glm52 -t "$TAG" . ) \
        > "$O/build.log" 2>&1; rc=$?
    log "build $TAG rc=$rc in $(( $(date +%s) - t0 )) s"; [[ $rc == 0 ]] || exit 1
    docker run --rm "$TAG" cat /opt/vllm-patches/applied.txt >> "$O/summary.txt"
    docker run --rm -v "$T:/src:ro" -w /tmp "$TAG" bash -c 'cp -r /src/tests /tmp/tests && cp /src/pyproject.toml /tmp/ && pip install -q pytest pytest-asyncio && \
        python3 -m pytest -q -p no:cacheprovider tests/unit/engine/test_vllm_gem_mooncake.py tests/unit/engine/test_vllm_server_arg_parser.py \
        tests/unit/router/test_kv_event_aware_policy.py tests/unit/router/test_vllm_mooncake_protocol.py tests/unit/server 2>&1 | tail -5' \
        > "$O/image-pytest.log" 2>&1; log "image pytest rc=$? $(tail -1 "$O/image-pytest.log")"
    ;;
kit-smoke|kit-eval|kit-score)
    docker image inspect "$TAG" > /dev/null 2>&1 || { log "no image $TAG"; exit 1; }
    K=$T/examples/vllm_p4d4_glm5.2
    IP=$(ip -o -4 route get 8.8.8.8 | awk '{for (i = 1; i < NF; i++) if ($i == "src") print $(i + 1)}')
    export NODE_IP=$IP MODEL IMAGE=$TAG WORK_DIR=$O/work GEM
    export RDMA_DEVICES=$GPU_NICS
    mkdir -p "$WORK_DIR"
    bash "$K/engine/check_node.sh" > "$O/check_node.txt" 2>&1
    bash "$K/engine/down.sh" > /dev/null 2>&1
    if [[ $step == kit-smoke ]]; then
        RUN_ID=smoke SIM_ACCEPT_LEN= bash "$K/engine/up.sh" > "$O/up-smoke.log" 2>&1 || { log "up (smoke) failed: $(tail -2 "$O/up-smoke.log" | tr '\n' ' ')"; bash "$K/engine/down.sh" > /dev/null 2>&1; continue; }
        log "up (real acceptance) ok; router args: $(docker inspect -f '{{join .Args " "}}' "${CTR:-glm52_p4d4}-router" | grep -o -- '--vllm-mooncake-serial')"
        bash "$K/engine/smoke.sh" > "$O/smoke.log" 2>&1; log "smoke rc=$? $(tail -1 "$O/smoke.log")"
    elif [[ $step == kit-eval ]]; then
        RUN_ID=eval SIM_ACCEPT_LEN= bash "$K/engine/up.sh" > "$O/up-eval.log" 2>&1 || { log "up (eval) failed: $(tail -2 "$O/up-eval.log" | tr '\n' ' ')"; bash "$K/engine/down.sh" > /dev/null 2>&1; continue; }
        log "up (real acceptance) ok"
        bash "$K/engine/smoke.sh" > "$O/smoke.log" 2>&1; log "smoke rc=$? $(tail -2 "$O/smoke.log" | tr '\n' ' ')"
        EVAL_CONC=152 bash "$K/engine/eval.sh" > "$O/eval.log" 2>&1; log "eval rc=$? $(tail -1 "$O/eval.log") $(grep -a -E 'exact_match' "$O/eval.log" | tail -2 | tr '\n' ' ') $(grep -a -i -E 'verdict|realized' "$O/eval.log" | tail -2 | tr '\n' ' ')"
    else
        RUN_ID=score SIM_ACCEPT_LEN=3.33 DECODE_REQUEST_WEIGHT=125000 bash "$K/engine/up.sh" > "$O/up-score.log" 2>&1 || { log "up (score) failed: $(tail -2 "$O/up-score.log" | tr '\n' ' ')"; bash "$K/engine/down.sh" > /dev/null 2>&1; continue; }
        log "up (SIM 3.33) ok"
        CONC=152 bash "$K/engine/agentx/agentx.sh" > "$O/agentx.log" 2>&1; log "agentx rc=$? $(grep -a -E 'Throughput per GPU|Interactivity|error rate' "$O/agentx.log" | tr '\n' ' ' | cut -c1-400)"
    fi
    bash "$K/engine/down.sh" > "$O/down-$step.log" 2>&1
    ;;
esac; done
log "done"
