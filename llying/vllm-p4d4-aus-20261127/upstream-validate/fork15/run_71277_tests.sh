#!/usr/bin/env bash
# vllm-project/vllm#71277 at local commit 0a51b892 (tests reworked for the 12-18 Copilot review): pre-commit + tests,
# on one node with >= 2 MI355X GPUs (gfx950), docker, uvx (or pre-commit) and access to GitHub / Docker Hub.
#   GPUS=0,1 bash run_71277_tests.sh [OUT_DIR]
# The commit is not pushed yet, so the code comes from the diff next to this script:
#   pr71277-head-0a51b892.diff   git diff <main 9c57e68c> <branch 0a51b892>, every file
# The PR's vllm/ files are the same in main 9c57e68c and in the ROCm nightly bbeefbde (checked below), so the
# diff applies to the nightly as is.
# Steps:
#   1. pre-commit : main 9c57e68c + the diff (= the branch), on the changed files
#   2. pr         : the nightly + CI's test dependencies (as run_71125_tests.sh) with the vllm/ diff applied; tests from
#                   the nightly's commit plus the PR's test file:
#                   - tests/kernels/moe/test_naive_dp_ep_mxfp4_dispatch.py (one-GPU tests + the new two-rank test)
#                   - the other tests of the two CI steps that run it: test_naive_dp_ep_dbo.py, and
#                     tests/distributed/test_mnnvl_alltoall.py::test_args_dispatch_combine
# Results: OUT_DIR/{pre-commit,pr}.log and OUT_DIR/summary.txt
set -uo pipefail
D=$(cd "$(dirname "$0")" && pwd)
OUT=${1:-$PWD/out-71277-$(date +%m%d%H%M)}
BASE=9c57e68c97abd6e5432533c9e3b5a623fd5d74c2
NIGHTLY=bbeefbde4d0914d96e92674cce4458e0bcce4b22
IMAGE=vllm/vllm-openai-rocm:nightly-$NIGHTLY
FULL=$D/pr71277-head-0a51b892.diff
GPUS=${GPUS:-0,1}
TESTS="tests/kernels/moe/test_naive_dp_ep_mxfp4_dispatch.py tests/kernels/moe/test_naive_dp_ep_dbo.py tests/distributed/test_mnnvl_alltoall.py::test_args_dispatch_combine"
PRECOMMIT=${PRECOMMIT:-uvx pre-commit}
mkdir -p "$OUT"; OUT=$(cd "$OUT" && pwd)
log() { echo "$(date -u +%FT%TZ) $*" | tee -a "$OUT/summary.txt"; }
[[ -s $FULL ]] || { log "missing $FULL"; exit 1; }
[[ $(tr ',' '\n' <<< "$GPUS" | grep -c .) -ge 2 ]] || { log "GPUS must name two GPUs (the two-rank test)"; exit 1; }

SRC=$OUT/vllm-src
if [[ ! -d $SRC/.git ]]; then
    git clone -q --filter=blob:none --no-checkout https://github.com/vllm-project/vllm.git "$SRC" || exit 1
fi
git -C "$SRC" fetch -q origin main || { log "fetch failed"; exit 1; }
for c in $BASE $NIGHTLY; do
    git -C "$SRC" cat-file -e "$c^{commit}" 2> /dev/null || { log "commit $c not in vLLM main"; exit 1; }
done

tree() {   # tree DIR COMMIT: a clean worktree of COMMIT at DIR
    [[ -d $1 ]] || git -C "$SRC" worktree add -q --detach "$1" "$2" || return 1
    git -C "$1" -c advice.detachedHead=false checkout -q -f "$2" && git -C "$1" clean -qfd
}

# 1. pre-commit on the branch's files.
HEADT=$OUT/head
tree "$HEADT" "$BASE" || { log "worktree $BASE failed"; exit 1; }
git -C "$HEADT" apply --index "$FULL" || { log "the diff does not apply to $BASE"; exit 1; }
files=$(git -C "$HEADT" diff --cached --name-only --diff-filter=ACMR | tr '\n' ' ')
(cd "$HEADT" && SKIP=signoff-commit $PRECOMMIT run --files $files) > "$OUT/pre-commit.log" 2>&1
log "pre-commit rc=$? on $(echo $files | wc -w) files: $(grep -c 'Passed$' "$OUT/pre-commit.log") passed; failed: $(grep 'Failed$' "$OUT/pre-commit.log" | sed 's/\.\.\..*//' | tr '\n' ';')"

# 2. Tests: the nightly's commit with the PR's files.
drift=$(git -C "$SRC" diff --stat "$NIGHTLY" "$BASE" -- $(git -C "$HEADT" diff --cached --name-only -- vllm) | tail -1)
[[ -z "$drift" ]] || { log "the nightly differs from the base on the PR's vllm/ files: $drift"; exit 1; }
NT=$OUT/nightly-tree
tree "$NT" "$NIGHTLY" || { log "worktree $NIGHTLY failed"; exit 1; }
git -C "$NT" apply --include='vllm/*' --include='tests/*' "$FULL" \
    || { log "the diff does not apply to $NIGHTLY"; exit 1; }
log "image $IMAGE; tests: $TESTS"

docker pull -q "$IMAGE" > /dev/null || { log "pull failed"; exit 1; }
# Test dependencies the way CI's `test-deps` stage adds them (see run_71125_tests.sh); built once per nightly.
TEST_IMAGE=vllm-test-deps:${NIGHTLY:0:12}
if ! docker image inspect "$TEST_IMAGE" > /dev/null 2>&1; then
    ctx=$OUT/test-deps-ctx; rm -rf "$ctx"; mkdir -p "$ctx"
    git -C "$SRC" show "$NIGHTLY:requirements/test/rocm.txt" > "$ctx/test-rocm.txt"
    cp -r "$NT/tests/vllm_test_utils" "$ctx/tu"
    cat > "$ctx/Dockerfile" <<DOCKERFILE
FROM $IMAGE
COPY test-rocm.txt /t.txt
COPY tu /tu
RUN sp="\$(python3 -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')" \\
    && pip freeze --path "\$sp" | sort > /tmp/shipped \\
    && uv pip install --system -c /etc/rocm-constraints.txt -r /t.txt /tu \\
    && ! pip freeze --path "\$sp" | sort | comm -23 /tmp/shipped - | grep . \\
    && rm -rf /t.txt /tu /tmp/shipped
ENV HSA_ENABLE_IPC_MODE_LEGACY=1
DOCKERFILE
    docker build -q -t "$TEST_IMAGE" "$ctx" > "$OUT/test-deps-build.log" 2>&1 \
        || { log "installing the test dependencies failed, see test-deps-build.log"; exit 1; }
fi
gids=(); for g in video render; do gid=$(getent group "$g" | cut -d: -f3 || true); [[ -n "$gid" ]] && gids+=(--group-add "$gid"); done

docker run --rm --network host --ipc host --shm-size 16g --device /dev/kfd --device /dev/dri "${gids[@]}" \
    --security-opt seccomp=unconfined -e HIP_VISIBLE_DEVICES="$GPUS" \
    -v "$NT:/src:ro" -v "$FULL:/p.diff:ro" --entrypoint bash "$TEST_IMAGE" -c "
    set -e
    SP=\$(python3 -c 'import os, vllm; print(os.path.dirname(os.path.dirname(vllm.__file__)))')
    cd \$SP && git apply --include='vllm/*' /p.diff
    cp -r /src/tests /tmp/tests && cd /tmp
    python3 -c 'import torch; print(\"torch\", torch.__version__, \"gpus\", torch.cuda.device_count())' || true
    python3 -m pytest -v -s -p no:cacheprovider -rfEs $TESTS" > "$OUT/pr.log" 2>&1
log "pr rc=$?: $(grep -E '[0-9]+ (passed|failed|error)' "$OUT/pr.log" | tail -1)"
log "two-rank test: $(grep -E 'test_mxfp4_dispatch_across_two_ranks (PASSED|FAILED|SKIPPED|ERROR)' "$OUT/pr.log" | tail -1)"
log "done; expected: pre-commit all passed; pr all passed with the two-rank test PASSED (not SKIPPED)"
