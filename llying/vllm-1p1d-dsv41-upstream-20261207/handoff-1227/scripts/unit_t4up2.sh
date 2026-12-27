#!/usr/bin/env bash
# unit_t4up2.sh (12-17): unit tests and ruff for the tier-4 stack re-based on #73258's head 7a4bbc2d72 (12-15 22:36; one
# commit past f49512d282 that only touches tests/v1/core/test_scheduler.py). Worktree src/up/wt/t4-up2, HEAD ba8b00b4e2 =
# 7a4bbc2d72 + Yiranwu/vllm#2's 4 commits + our 4 commits, cherry-picked with identical patches (git range-diff), so its
# vllm/ is byte-identical to 0aa1474d3c (tested 12-16). Three passes over the same test files:
#   pr72397 : ba8b00b4e2, what #72397 will hold;
#   pr72396 : 556e1bbced = 7a4bbc2d72 + the preview, what #72396 will hold;
#   pr73258 : 7a4bbc2d72 alone.
# A failure only in pr72397 comes from our 4 commits; one in pr72396 but not pr73258 from the preview; one in all three
# from the image or the environment.
# Image: the newest vllm/vllm-openai-rocm nightly among 5ad6aec7fc (the main merged into #73258) and its first-parent
# ancestors back to 44d15cc43 (data/main-commits-t4up2.txt, newest first). Each pass copies the tree's vllm/*.py files
# that differ from that commit over the installed package (the stack deletes no vllm file). The fewer main commits
# between the nightly and 5ad6aec7fc, the fewer files are copied and the fewer csrc changes are missing from the image.
# HF_HUB_OFFLINE=0: the scheduler tests need facebook/opt-125m's config and tokenizer. Two tests (one of them ours) run
# first as a smoke check and stop the run if they fail.
# Lines go to summary.log as "psingle-unit t4up2 RUN: ..."; logs in logs/t4/RUN/.
#   GPUS=<physical ids> RUN=<name> [RESUME=1] bash scripts/unit_t4up2.sh        (from scripts/unit_t4up2.sbatch)
set -uo pipefail
W=/shared_nfs/liyingli/vllm-pd-dpsk/w-up
source $W/scripts/env.sh
SRC=/shared_nfs/liyingli/vllm-pd-dpsk/src/up/wt/t4-up2
HEADC=ba8b00b4e2 SPF=556e1bbced BASE=7a4bbc2d72
RUN=${RUN:-t4up2-nojob}
LD=$W/logs/t4/$RUN; mkdir -p "$LD" && chmod 777 "$LD"
say() { echo "$(ts) psingle-unit t4up2 $RUN: $*" | tee -a $W/logs/summary.log; }
fail() { say "UNIT T4UP2 FAILED: $*"; exit 1; }
[[ $(git -C "$SRC" rev-parse --short=10 HEAD) == "$HEADC" ]] || fail "t4-up2 is not at $HEADC"
git -C "$SRC" diff --quiet HEAD || fail "t4-up2 has local changes"
[[ $(git -C "$SRC" rev-parse --short=10 "$HEADC~4") == "$SPF" && $(git -C "$SRC" rev-parse --short=10 "$HEADC~8") == "$BASE" ]] \
    || fail "t4-up2 is not $BASE + 4 + 4 commits"
G=${GPUS:?GPUS=<physical GPU ids>}
gids=(); for x in video render; do gid=$(getent group "$x" | cut -d: -f3); [ -n "$gid" ] && gids+=(--group-add "$gid"); done

NB=; nchecked=0
while read -r sha; do
    nchecked=$((nchecked + 1))
    timeout 60 docker manifest inspect "vllm/vllm-openai-rocm:nightly-$sha" > /dev/null 2>&1 && { NB=$sha; break; }
done < $W/data/main-commits-t4up2.txt
[[ -n $NB ]] || fail "no nightly found among $nchecked main commits (44d15cc43 included): Docker Hub not reachable?"
IMG=vllm/vllm-openai-rocm:nightly-$NB
behind=$(git -C "$SRC" rev-list --count "$NB..5ad6aec7fc")
say "image: $IMG (candidate $nchecked, $behind main commits before 5ad6aec7fc)"
if ! docker image inspect "$IMG" > /dev/null 2>&1; then
    t0=$SECONDS; timeout 2400 docker pull -q "$IMG" > "$LD/pull.log" 2>&1 || fail "cannot pull $IMG"
    say "pulled $IMG in $((SECONDS - t0)) s"
fi
ver=$(docker run --rm --entrypoint python3 "$IMG" -c 'import vllm; print(vllm.__version__)' 2> /dev/null | tail -1)
[[ $ver == *g${NB:0:7}* ]] || fail "$IMG reports vllm $ver, not ${NB:0:9}"

for r in "$SPF" "$BASE"; do
    T=$LD/tree-$r; rm -rf "$T"; mkdir -p "$T"
    git -C "$SRC" archive "$r" vllm tests pyproject.toml | tar -x -C "$T" || fail "git archive $r"
done
for r in "$HEADC" "$SPF" "$BASE"; do
    [[ -z $(git -C "$SRC" diff --name-only --diff-filter=D "$NB" "$r" -- vllm) ]] || fail "$r deletes vllm files"
    git -C "$SRC" diff --name-only --diff-filter=AMR "$NB" "$r" -- 'vllm/*.py' > "$LD/files-$r.txt"
done

TESTS=(tests/v1/core/test_scheduler.py tests/v1/core/test_async_scheduler.py tests/v1/core/test_dp_prefill_hold.py
       tests/v1/core/test_prefix_caching.py tests/v1/core/test_priority_scheduler_random.py
       tests/v1/core/test_priority_preemption_bug.py tests/v1/core/test_prefix_replay.py
       tests/v1/core/test_deferred_block_free.py tests/v1/core/test_swa_inflight_window_free.py
       tests/v1/core/test_prefix_lm_scheduler.py tests/v1/core/test_output.py tests/v1/core/test_worker_slot_overflow.py
       tests/v1/kv_connector/unit/test_multi_connector.py tests/v1/kv_connector/unit/test_umbp_async_lookup.py
       tests/v1/kv_connector/unit/test_mooncake_connector.py tests/v1/kv_connector/unit/test_scheduler_kv_connector_override.py)
SMOKE=(tests/v1/core/test_scheduler.py::test_add_requests
       tests/v1/core/test_scheduler.py::test_shortest_prefill_first_admits_shorter_prompt_first)
for t in "${TESTS[@]}"; do [[ -f $SRC/$t ]] || fail "test file $t not in t4-up2"; done

usum() { grep -aE '^(=+ )?[0-9]+ (passed|failed|error)|(passed|failed|skipped|error)(,| in )' "$1" | tail -1 | tr -s '=' | cut -c1-200; }
complete() { tail -1 "$1" 2> /dev/null | grep -qE '[0-9]+ (passed|failed).* in [0-9.]+s'; }
# run NAME TREE FILES TEST...: copies the FILES list of TREE's vllm/*.py over the image's package, then runs TREE's tests.
# With RESUME=1 (a later job continuing the same RUN after a preemption), a pass whose log ends in pytest's summary line
# is kept, not run again.
run() {
    local name=$1 tree=$2 files=$3 t0=$SECONDS rc; shift 3
    if [[ ${RESUME:-0} == 1 && $name != smoke ]] && complete "$LD/unit-$name.log"; then
        say "$name kept from the earlier attempt: $(usum "$LD/unit-$name.log")"
        return 0
    fi
    timeout 3600 docker run --rm --name lyl-dsv41-t4up2-$name --network=host --shm-size=64G \
        --device=/dev/kfd --device=/dev/dri "${gids[@]}" --cap-add=SYS_PTRACE --security-opt seccomp=unconfined \
        --ulimit memlock=-1:-1 -e HIP_VISIBLE_DEVICES=$G -e CUDA_VISIBLE_DEVICES=$G -e VLLM_ROCM_USE_AITER=1 \
        -e PYTHONUNBUFFERED=1 -e HF_HUB_OFFLINE=0 -v "$tree":/tree:ro -v "$files":/files.txt:ro \
        --entrypoint bash "$IMG" -c '
          VD=$(python3 -c "import os, vllm; print(os.path.dirname(vllm.__file__))") || exit 3
          n=0; while read -r f; do mkdir -p "$(dirname "${VD%/vllm}/$f")"; cp "/tree/$f" "${VD%/vllm}/$f" || exit 3; n=$((n + 1)); done < /files.txt
          echo "copied $n files over $VD"
          mkdir -p /vllm-tests && cp -r /tree/tests /tree/pyproject.toml /vllm-tests/ && cd /vllm-tests
          pip install -q "pytest>=9.2.0" pytest-asyncio pytest-forked pytest-timeout tblib > /tmp/pip.log 2>&1 || tail -3 /tmp/pip.log
          python3 -m pytest -p no:cacheprovider -q -rfEs --timeout=900 "$@"' _ "$@" > "$LD/unit-$name.log" 2>&1
    rc=$?
    say "$name rc=$rc in $((SECONDS - t0)) s ($(wc -l < "$files") files copied): $(usum "$LD/unit-$name.log")"
    return $rc
}
envfail() { grep -acE 'Invalid repository ID|LocalEntryNotFoundError|GatedRepoError|401 Client Error|No module named .ray.' "$1"; }

say "start: t4-up2 $(git -C "$SRC" log --oneline -1 | cut -c1-70); vllm $ver; GPUs $G; HF_HUB_OFFLINE=0; RESUME=${RESUME:-0}"
run smoke "$SRC" "$LD/files-$HEADC.txt" -x "${SMOKE[@]}" \
    || fail "smoke did not pass: $(grep -aE -m1 '^E ' "$LD/unit-smoke.log" | cut -c1-200)"
run pr72397 "$SRC" "$LD/files-$HEADC.txt" "${TESTS[@]}"
run pr72396 "$LD/tree-$SPF" "$LD/files-$SPF.txt" "${TESTS[@]}"

mapfile -t LINT < <(git -C "$SRC" diff --name-only "$BASE" "$HEADC" -- '*.py')
docker run --rm --name lyl-dsv41-t4up2-lint --network=host -v "$SRC":/src:ro -w /src --entrypoint bash "$IMG" \
    -c 'pip install -q ruff==0.17.2 > /tmp/pip.log 2>&1 || tail -3 /tmp/pip.log
      ruff check --no-cache "$@"; a=$?; ruff format --check --no-cache "$@"; b=$?; echo "ruff check rc=$a format rc=$b"
      exit $((a | b))' _ "${LINT[@]}" > "$LD/lint.log" 2>&1
lrc=$?
say "ruff 0.17.2 on ${#LINT[@]} files of the preview and our commits: rc=$lrc ($(tail -1 "$LD/lint.log" | cut -c1-80))$( (( lrc )) && echo ' FAIL')"

run pr73258 "$LD/tree-$BASE" "$LD/files-$BASE.txt" "${TESTS[@]}"
for n in pr72397 pr72396 pr73258; do
    grep -aE '^(FAILED|ERROR) ' "$LD/unit-$n.log" | sed 's/ - .*//' | sort > "$LD/fail-$n.txt"
done
ours=$(comm -23 "$LD/fail-pr72397.txt" "$LD/fail-pr72396.txt" | wc -l)
preview=$(comm -23 "$LD/fail-pr72396.txt" "$LD/fail-pr73258.txt" | wc -l)
say "done: failing pr72397 / pr72396 / pr73258 = $(wc -l < "$LD/fail-pr72397.txt") / $(wc -l < "$LD/fail-pr72396.txt") / $(wc -l < "$LD/fail-pr73258.txt"); only with our commits $ours, only with the preview $preview; environment-error lines $(envfail "$LD/unit-pr72397.log") / $(envfail "$LD/unit-pr72396.log") / $(envfail "$LD/unit-pr73258.log")$( (( ours + preview )) && echo ' FAIL')"
exit 0
