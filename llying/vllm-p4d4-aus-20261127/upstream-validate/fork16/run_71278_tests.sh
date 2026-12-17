#!/usr/bin/env bash
# vllm-project/vllm#71278 (stacked on #71277) at local commit 26d8ae0e: pre-commit + unit tests,
# on one node with >= 1 MI355X GPU (gfx950), docker, uvx (or pre-commit) and access to GitHub / Docker Hub.
#   bash run_71278_tests.sh [OUT_DIR]
# The branch is not pushed yet, so the code comes from the two diffs next to this script:
#   pr71278-head-26d8ae0e.diff             git diff <main da458e79> <branch 26d8ae0e>, every file
#   pr71278-vllm-on-nightly-12454414.diff  its vllm/ part applied three-way onto main 12454414 (the latest ROCm nightly);
#                                          the only difference is cuda_communicator's collections.abc import line
# Steps:
#   1. pre-commit : main da458e79 + the full diff (= the branch), on the changed files
#   2. pr         : the ROCm nightly 12454414 + CI's test dependencies (as run_71125_tests.sh) with the vllm/ diff applied;
#                   tests from the nightly's commit plus the PR's two new test files
#   3. base       : (RUN_BASE=1) the two existing test files on the unpatched test image, to tell PR failures from main's
# Results: OUT_DIR/{pre-commit,pr,base}.log and OUT_DIR/summary.txt
set -uo pipefail
D=$(cd "$(dirname "$0")" && pwd)
OUT=${1:-$PWD/out-71278-$(date +%m%d%H%M)}
BASE=da458e79719880a2acba4cfbd16151af369adc60
NIGHTLY=124544149d2b97548cbac09ded95dbe51da9255f
IMAGE=vllm/vllm-openai-rocm:nightly-$NIGHTLY
FULL=$D/pr71278-head-26d8ae0e.diff
VDIFF=$D/pr71278-vllm-on-nightly-12454414.diff
GPUS=${GPUS:-0}
NEW_TESTS="tests/kernels/moe/test_naive_dp_ep_mxfp4_dispatch_pack.py tests/kernels/moe/test_naive_dp_ep_mxfp4_dispatch.py"
OLD_TESTS="tests/kernels/moe/test_naive_dp_ep_dbo.py tests/kernels/moe/test_rocm_aiter_topk.py"
PRECOMMIT=${PRECOMMIT:-uvx pre-commit}
mkdir -p "$OUT"; OUT=$(cd "$OUT" && pwd)
log() { echo "$(date -u +%FT%TZ) $*" | tee -a "$OUT/summary.txt"; }
[[ -s $FULL && -s $VDIFF ]] || { log "missing $FULL or $VDIFF"; exit 1; }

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
git -C "$HEADT" apply --index "$FULL" || { log "the full diff does not apply to $BASE"; exit 1; }
files=$(git -C "$HEADT" diff --cached --name-only --diff-filter=ACMR | tr '\n' ' ')
(cd "$HEADT" && SKIP=signoff-commit $PRECOMMIT run --files $files) > "$OUT/pre-commit.log" 2>&1
log "pre-commit rc=$? on $(echo $files | wc -w) files: $(grep -c 'Passed$' "$OUT/pre-commit.log") passed; failed: $(grep 'Failed$' "$OUT/pre-commit.log" | sed 's/\.\.\..*//' | tr '\n' ';')"

# 2. Tests: the nightly's commit with the PR's vllm/ diff and new test files (tests are copied from here).
NT=$OUT/nightly-tree
tree "$NT" "$NIGHTLY" || { log "worktree $NIGHTLY failed"; exit 1; }
git -C "$NT" apply "$VDIFF" && git -C "$NT" apply --include='tests/*' "$FULL" \
    || { log "the diffs do not apply to $NIGHTLY"; exit 1; }
log "image $IMAGE; vllm/ diff $(grep -c '^diff --git' "$VDIFF") files; tests: $NEW_TESTS $OLD_TESTS"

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

run() {   # run NAME DIFF PYTEST_ARGS...
    local name=$1 diff=$2; shift 2
    docker run --rm --network host --ipc host --shm-size 16g --device /dev/kfd --device /dev/dri "${gids[@]}" \
        --security-opt seccomp=unconfined -e HIP_VISIBLE_DEVICES="$GPUS" \
        -v "$NT:/src:ro" -v "$diff:/p.diff:ro" --entrypoint bash "$TEST_IMAGE" -c "
        set -e
        SP=\$(python3 -c 'import os, vllm; print(os.path.dirname(os.path.dirname(vllm.__file__)))')
        cd \$SP && { [ ! -s /p.diff ] || git apply --include='vllm/*' /p.diff; }
        cp -r /src/tests /tmp/tests && cd /tmp
        python3 -c 'import aiter, torch; print(\"aiter\", getattr(aiter, \"__version__\", \"?\"), \"torch\", torch.__version__)' || true
        python3 -m pytest -v -s -p no:cacheprovider -rf $*" > "$OUT/$name.log" 2>&1
    log "$name rc=$?: $(grep -E '[0-9]+ (passed|failed|error)' "$OUT/$name.log" | tail -1)"
}

run pr "$VDIFF" $NEW_TESTS $OLD_TESTS
if [[ "${RUN_BASE:-0}" == 1 ]]; then
    : > "$OUT/empty.diff"
    run base "$OUT/empty.diff" $OLD_TESTS
fi
log "done; expected: pre-commit all passed, pr all passed (GPU tests of the two new files need gfx950 and AITER)"
