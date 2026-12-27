#!/usr/bin/env bash
# unit_rerun_t4.sh (12-16): body of queue/T4R/001-unit-rerun.sh. Reruns the unit tests of queue T4 (12-15), where all
# 591-596 failures were "Invalid repository ID or local directory specified: 'facebook/opt-125m'": the containers ran
# with HF_HUB_OFFLINE=1 and that model is in no cache on the nodes (/mnt/hf_cache included), so those runs say nothing
# about the code. Here the containers may download it (HF_HUB_OFFLINE=0; config and tokenizer, a few MB).
# Before each image's full run, SMOKE (two tests that build a scheduler on facebook/opt-125m, one of them ours) runs
# alone and the script stops if it does not pass, so a broken environment shows within minutes:
#   t4        : t4-try (a3546d60f7) tests against the tier-4 image's own package (as t4_build_unit.sh step 3);
#   t4up-pr   : t4-up (0aa1474d3c) in the nightly-44d image with its vllm/*.py files copied in (as t4up_unit.sh);
#   t4up-ctrl : the same for f3bce213d8 (without our 4 commits); a failure in both t4up passes comes from the image.
# Ruff is not repeated (12-15: rc=0 on both trees' 13 files). Lines go to summary.log as "psingle-unit t4r RUN: ...".
set -uo pipefail
W=/shared_nfs/liyingli/vllm-pd-dpsk/w-up
source $W/scripts/env.sh
T4SRC=/shared_nfs/liyingli/vllm-pd-dpsk/src/up/wt/t4-try
UPSRC=/shared_nfs/liyingli/vllm-pd-dpsk/src/up/wt/t4-up
T4_IMAGE=infera-vllm-dsv41:20b31117e8d0-nc0e35334-m89994346-p95daf6e5
T4_TAR=/shared_nfs/liyingli/images/${T4_IMAGE//[:\/]/_}.tar
NIMG=vllm/vllm-openai-rocm:nightly-44d15cc43dd72c1ef9eca8e37ff08704897eb7b8
NB=44d15cc43dd72c1ef9eca8e37ff08704897eb7b8
CTRL=f3bce213d8
RUN=${RUN:-t4r-unit-nojob}
LD=$W/logs/t4/$RUN; mkdir -p "$LD" && chmod 777 "$LD"
say() { echo "$(ts) psingle-unit t4r $RUN: $*" | tee -a $W/logs/summary.log; }
fail() { say "UNIT RERUN FAILED: $*"; exit 1; }
[[ $(git -C "$T4SRC" rev-parse --short=10 HEAD) == a3546d60f7 ]] || fail "t4-try is not at a3546d60f7"
[[ $(git -C "$UPSRC" rev-parse --short=10 HEAD) == 0aa1474d3c ]] || fail "t4-up is not at 0aa1474d3c"
git -C "$T4SRC" diff --quiet HEAD && git -C "$UPSRC" diff --quiet HEAD || fail "a worktree has local changes"
G="${PREFILL_GPUS:-0,1},${DECODE_GPUS:-2,3}"
gids=(); for x in video render; do gid=$(getent group "$x" | cut -d: -f3); [ -n "$gid" ] && gids+=(--group-add "$gid"); done

if ! docker image inspect "$T4_IMAGE" > /dev/null 2>&1; then
    t0=$SECONDS; timeout 1800 docker load -i "$T4_TAR" > /dev/null 2>&1
    docker image inspect "$T4_IMAGE" > /dev/null 2>&1 || fail "cannot load $T4_TAR"
    say "loaded $T4_IMAGE in $((SECONDS - t0)) s"
fi
if ! docker image inspect "$NIMG" > /dev/null 2>&1; then
    t0=$SECONDS; timeout 2400 docker pull -q "$NIMG" > "$LD/pull.log" 2>&1 || fail "cannot pull $NIMG"
    say "pulled $NIMG in $((SECONDS - t0)) s"
fi
ver=$(docker run --rm --entrypoint python3 "$NIMG" -c 'import vllm; print(vllm.__version__)' 2> /dev/null | tail -1)
[[ $ver == *g${NB:0:7}* ]] || fail "$NIMG reports vllm $ver, not ${NB:0:9}"

CT=$LD/ctrl; mkdir -p "$CT"
git -C "$UPSRC" archive "$CTRL" vllm tests pyproject.toml | tar -x -C "$CT" || fail "git archive $CTRL"
: > "$LD/files-none.txt"
git -C "$UPSRC" diff --name-only --diff-filter=AMR "$NB" HEAD -- 'vllm/*.py' > "$LD/files-pr.txt"
git -C "$UPSRC" diff --name-only --diff-filter=AMR "$NB" "$CTRL" -- 'vllm/*.py' > "$LD/files-ctrl.txt"
for r in HEAD "$CTRL"; do
    [[ -z $(git -C "$UPSRC" diff --name-only --diff-filter=D "$NB" "$r" -- vllm) ]] || fail "$r deletes vllm files"
done

T4_TESTS=(tests/v1/core/test_scheduler.py tests/v1/core/test_async_scheduler.py tests/v1/core/test_dp_prefill_hold.py
          tests/v1/core/test_prefix_caching.py tests/v1/core/test_priority_scheduler_random.py
          tests/v1/core/test_priority_preemption_bug.py tests/v1/core/test_prefix_replay.py
          tests/v1/core/test_deferred_block_free.py tests/v1/core/test_swa_inflight_window_free.py
          tests/v1/core/test_prefix_lm_scheduler.py tests/v1/core/test_output.py tests/v1/core/test_worker_slot_overflow.py
          tests/v1/kv_connector/unit/test_multi_connector.py tests/v1/kv_connector/unit/test_umbp_async_lookup.py
          tests/v1/kv_connector/unit/test_mooncake_connector.py tests/v1/kv_connector/unit/test_scheduler_kv_connector_override.py)
UP_TESTS=(tests/v1/core/test_scheduler.py tests/v1/core/test_async_scheduler.py tests/v1/core/test_dp_prefill_hold.py
          tests/v1/core/test_prefix_caching.py tests/v1/core/test_priority_scheduler_random.py
          tests/v1/kv_connector/unit/test_multi_connector.py tests/v1/kv_connector/unit/test_umbp_async_lookup.py
          tests/v1/kv_connector/unit/test_mooncake_connector.py)
SMOKE=(tests/v1/core/test_scheduler.py::test_add_requests
       tests/v1/core/test_scheduler.py::test_shortest_prefill_first_admits_shorter_prompt_first)
for t in "${T4_TESTS[@]}"; do [[ -f $T4SRC/$t ]] || fail "test file $t not in t4-try"; done
for t in "${UP_TESTS[@]}"; do [[ -f $UPSRC/$t ]] || fail "test file $t not in t4-up"; done

usum() { grep -aE '^(=+ )?[0-9]+ (passed|failed|error)|(passed|failed|skipped|error)(,| in )' "$1" | tail -1 | tr -s '=' | cut -c1-200; }
# run NAME IMAGE TREE FILES TEST...: copies the FILES list of TREE's vllm/*.py over the image's package (none for the
# tier-4 image, whose package is the tree's build), then runs TREE's tests.
run() {
    local name=$1 img=$2 tree=$3 files=$4 t0=$SECONDS rc; shift 4
    timeout 3600 docker run --rm --name lyl-dsv41-t4r-$name --network=host --shm-size=64G \
        --device=/dev/kfd --device=/dev/dri "${gids[@]}" --cap-add=SYS_PTRACE --security-opt seccomp=unconfined \
        --ulimit memlock=-1:-1 -e HIP_VISIBLE_DEVICES=$G -e CUDA_VISIBLE_DEVICES=$G -e VLLM_ROCM_USE_AITER=1 \
        -e PYTHONUNBUFFERED=1 -e HF_HUB_OFFLINE=0 -v "$tree":/tree:ro -v "$files":/files.txt:ro \
        --entrypoint bash "$img" -c '
          VD=$(python3 -c "import os, vllm; print(os.path.dirname(vllm.__file__))") || exit 3
          n=0; while read -r f; do mkdir -p "$(dirname "${VD%/vllm}/$f")"; cp "/tree/$f" "${VD%/vllm}/$f" || exit 3; n=$((n + 1)); done < /files.txt
          echo "copied $n files over $VD"
          mkdir -p /vllm-tests && cp -r /tree/tests /tree/pyproject.toml /vllm-tests/ && cd /vllm-tests
          pip install -q "pytest>=9.2.0" pytest-asyncio pytest-forked pytest-timeout tblib > /tmp/pip.log 2>&1 || tail -3 /tmp/pip.log
          python3 -m pytest -p no:cacheprovider -q -rfEs --timeout=900 "$@"' _ "$@" > "$LD/unit-$name.log" 2>&1
    rc=$?
    say "$name rc=$rc in $((SECONDS - t0)) s: $(usum "$LD/unit-$name.log")"
    return $rc
}
envfail() { grep -acE 'Invalid repository ID|LocalEntryNotFoundError|HF_HUB_OFFLINE|offline mode' "$1"; }

say "start: t4-try a3546d60f7 in $T4_IMAGE; t4-up 0aa1474d3c / $CTRL in vllm $ver; GPUs $G; HF_HUB_OFFLINE=0"
run smoke-t4 "$T4_IMAGE" "$T4SRC" "$LD/files-none.txt" -x "${SMOKE[@]}" \
    || fail "smoke-t4 did not pass: $(grep -aE -m1 '^E ' "$LD/unit-smoke-t4.log" | cut -c1-200)"
run t4 "$T4_IMAGE" "$T4SRC" "$LD/files-none.txt" "${T4_TESTS[@]}"
run smoke-t4up "$NIMG" "$UPSRC" "$LD/files-pr.txt" -x "${SMOKE[@]}" \
    || fail "smoke-t4up did not pass: $(grep -aE -m1 '^E ' "$LD/unit-smoke-t4up.log" | cut -c1-200)"
run t4up-pr "$NIMG" "$UPSRC" "$LD/files-pr.txt" "${UP_TESTS[@]}"
run t4up-ctrl "$NIMG" "$CT" "$LD/files-ctrl.txt" "${UP_TESTS[@]}"
for n in t4 t4up-pr t4up-ctrl; do
    grep -aE '^(FAILED|ERROR) ' "$LD/unit-$n.log" | sed 's/ - .*//' | sort > "$LD/fail-$n.txt"
done
only=$(comm -23 "$LD/fail-t4up-pr.txt" "$LD/fail-t4up-ctrl.txt" | wc -l)
say "done: t4 $(wc -l < "$LD/fail-t4.txt") failing; t4up $(wc -l < "$LD/fail-t4up-pr.txt") failing in pr, $(wc -l < "$LD/fail-t4up-ctrl.txt") in control, $only only in pr; environment errors (HF offline) t4/pr/ctrl: $(envfail "$LD/unit-t4.log")/$(envfail "$LD/unit-t4up-pr.log")/$(envfail "$LD/unit-t4up-ctrl.log")$( (( only )) && echo ' FAIL')"
exit 0
