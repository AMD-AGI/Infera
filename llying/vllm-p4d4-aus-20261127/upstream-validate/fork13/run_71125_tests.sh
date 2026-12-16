#!/usr/bin/env bash
# vllm-project/vllm#71125 tests on one node with >= 2 MI300X / MI355X GPUs and docker.
#   bash run_71125_tests.sh [OUT_DIR]
# Runs, in the ROCm nightly whose copies of the PR's files match the PR's merge base:
#   1. pr        : the PR's vllm/ diff applied; the whole tests/distributed/test_rocm_aiter_custom_ar.py
#                  (new test_rocm_aiter_ag_rs_only_in_uniform_full_graphs + the existing AITER AR / AG-RS tests)
#   2. before    : the same, but cuda_communicator.py left as on main (old gate); only the new test;
#                  expected to FAIL on its first case (uniform FULL graph took RCCL) = the regression the PR fixes
#   3. cpu       : tests/v1/cudagraph/test_cudagraph_manager.py (CPU-only, includes test_full_capture_marks_uniform_batches)
# Results: OUT_DIR/{pr,before,cpu}.log and OUT_DIR/summary.txt
set -uo pipefail
OUT=${1:-$PWD/out-71125-$(date +%m%d%H%M)}
REPO_URL=https://github.com/llying-001/vllm.git
BRANCH=llying/aiter-agrs-uniform-gate-main
HEAD_SHA=${HEAD_SHA:-0e5e6ad044}                       # PR head to test
BASE=${BASE:-98228786898db18e68df0d6a3965e1e3ea333823}                               # merge base of the PR head with main
NIGHTLY=${NIGHTLY:-a7969e711d0c399ab6e652d833873969d54ad5e4}   # no change to the PR's files between it and BASE
IMAGE=vllm/vllm-openai-rocm:nightly-$NIGHTLY
GPUS=${GPUS:-0,1}
mkdir -p "$OUT"; OUT=$(cd "$OUT" && pwd)
log() { echo "$(date -u +%FT%TZ) $*" | tee -a "$OUT/summary.txt"; }

SRC=$OUT/vllm-src
if [[ ! -d $SRC/.git ]]; then
    git clone -q --filter=blob:none --no-checkout https://github.com/vllm-project/vllm.git "$SRC" || exit 1
fi
git -C "$SRC" fetch -q "$REPO_URL" "$BRANCH" && git -C "$SRC" fetch -q origin main || { log "fetch failed"; exit 1; }
git -C "$SRC" -c advice.detachedHead=false checkout -q "$HEAD_SHA" || { log "checkout $HEAD_SHA failed"; exit 1; }
log "PR head $(git -C "$SRC" log -1 --format='%h %s'), base $BASE, image $IMAGE"
# The PR's files must be the same in the image's commit and in BASE.
drift=$(git -C "$SRC" diff --stat "$NIGHTLY" "$BASE" -- $(git -C "$SRC" diff --name-only "$BASE" HEAD) | tail -1)
[[ -z "$drift" ]] || { log "image commit differs from the base on the PR's files: $drift"; exit 1; }
git -C "$SRC" diff "$BASE" HEAD -- vllm > "$OUT/pr.diff"
git -C "$SRC" diff "$BASE" HEAD -- vllm ':!vllm/distributed/device_communicators/cuda_communicator.py' > "$OUT/before.diff"

docker pull -q "$IMAGE" > /dev/null || { log "pull failed"; exit 1; }
gids=(); for g in video render; do gid=$(getent group "$g" | cut -d: -f3 || true); [[ -n "$gid" ]] && gids+=(--group-add "$gid"); done

run() {   # run NAME DIFF PYTEST_ARGS...
    local name=$1 diff=$2; shift 2
    docker run --rm --network host --ipc host --shm-size 16g --device /dev/kfd --device /dev/dri "${gids[@]}" \
        --security-opt seccomp=unconfined -e HIP_VISIBLE_DEVICES="$GPUS" \
        -v "${TESTS_FROM:-$SRC}:/src:ro" -v "$OUT/$diff:/p.diff:ro" --entrypoint bash "$IMAGE" -c "
        set -e
        SP=\$(python3 -c 'import os, vllm; print(os.path.dirname(os.path.dirname(vllm.__file__)))')
        cd \$SP && { [ ! -s /p.diff ] || git apply --include='vllm/*' /p.diff; }
        # The nightly serving image has no test dependencies; the distributed tests launch ranks with Ray.
        # vLLM's ROCm test requirements pin ray 2.56.1; fall back to the newest ray if it has no wheel here.
        pip install -q pytest pytest-asyncio tblib > /dev/null 2>&1 || true
        pip install -q 'ray[default]==2.56.1' > /dev/null 2>&1 || pip install -q 'ray[default]' > /dev/null 2>&1 || true
        python3 -c 'import ray; print(\"ray\", ray.__version__)'
        cp -r /src/tests /tmp/tests && cd /tmp
        python3 -m pytest -v -s -p no:cacheprovider -rf $*" > "$OUT/$name.log" 2>&1
    log "$name rc=$?: $(grep -E '[0-9]+ (passed|failed|error)' "$OUT/$name.log" | tail -1)"
}

: > "$OUT/empty.diff"
run pr pr.diff tests/distributed/test_rocm_aiter_custom_ar.py
run before before.diff tests/distributed/test_rocm_aiter_custom_ar.py -k only_in_uniform_full_graphs
run cpu pr.diff tests/v1/cudagraph/test_cudagraph_manager.py
# Optional: the file's tests as on main (BASE), on the unpatched image, to tell PR failures from main ones.
if [[ "${RUN_MAIN:-0}" == 1 ]]; then
    [[ -d "$OUT/base-src" ]] || git -C "$SRC" worktree add -q --detach "$OUT/base-src" "$BASE"
    TESTS_FROM="$OUT/base-src" run main empty.diff tests/distributed/test_rocm_aiter_custom_ar.py
fi
log "done; expected: pr all passed, before 1 failed (uniform FULL graph took RCCL), cpu all passed, main (if run) all passed"
