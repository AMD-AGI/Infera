#!/usr/bin/env bash
# t4up_unit.sh (12-15): body of queue/T4/001-unit-t4up.sh. Best-effort unit tests of the upstream-shaped tier-4 branch
# llying-001:llying/exp-spf-on-73258 (worktree src/up/wt/t4-up, HEAD 0aa1474d3c = #73258 head f49512d282 + Yiranwu/vllm#2
# f3bce213d8 + our 4 commits ported). No ROCm image matches its main (#73258 merged main past nightly 44d15cc43, incl.
# csrc changes), so each pass starts the nightly-44d image and copies the tree's vllm/*.py files that differ from
# 44d15cc43 (added / modified / renamed; none deleted) over the installed package inside the throwaway container, then
# runs the scheduler / connector tests of that tree (CPU-level tests; the compiled ops stay 44d's):
#   pr      : t4-up HEAD (tests and package from it);
#   control : f3bce213d8, the same without our 4 commits (exported with git archive); a failure in both passes comes from
#             the 44d-compiled image, not from our commits; our new tests are expected to fail there.
# Then ruff 0.17.2 check + format --check on the .py files of our 4 commits (f3bce213d8..HEAD).
# Lines go to summary.log as "psingle-unit t4up RUN: ..."; logs in logs/t4/RUN/.
set -uo pipefail
W=/shared_nfs/liyingli/vllm-pd-dpsk/w-up
source $W/scripts/env.sh
SRC=/shared_nfs/liyingli/vllm-pd-dpsk/src/up/wt/t4-up
IMG=vllm/vllm-openai-rocm:nightly-44d15cc43dd72c1ef9eca8e37ff08704897eb7b8
NB=44d15cc43dd72c1ef9eca8e37ff08704897eb7b8
CTRL=f3bce213d8
RUN=${RUN:-t4up-nojob}
LD=$W/logs/t4/$RUN; mkdir -p "$LD" && chmod 777 "$LD"
say() { echo "$(ts) psingle-unit t4up $RUN: $*" | tee -a $W/logs/summary.log; }
[[ $(git -C "$SRC" rev-parse --short=10 HEAD) == 0aa1474d3c ]] || { say "FAIL: t4-up is not at 0aa1474d3c"; exit 1; }
git -C "$SRC" diff --quiet HEAD || { say "FAIL: t4-up has local changes"; exit 1; }
G="${PREFILL_GPUS:-0,1},${DECODE_GPUS:-2,3}"
gids=(); for x in video render; do gid=$(getent group "$x" | cut -d: -f3); [ -n "$gid" ] && gids+=(--group-add "$gid"); done
if ! docker image inspect "$IMG" > /dev/null 2>&1; then
    t0=$SECONDS; timeout 2400 docker pull -q "$IMG" > "$LD/pull.log" 2>&1
    rc=$?; say "pulled $IMG rc=$rc in $((SECONDS - t0)) s"; (( rc == 0 )) || { say "FAIL: cannot pull $IMG"; exit 1; }
fi
ver=$(docker run --rm --entrypoint python3 "$IMG" -c 'import vllm; print(vllm.__version__)' 2> /dev/null | tail -1)
[[ $ver == *g${NB:0:7}* ]] || { say "FAIL: $IMG reports vllm $ver, not ${NB:0:9}"; exit 1; }

# The control tree: f3bce213d8's vllm/ and tests/ (+ pyproject.toml), exported once.
CT=$LD/ctrl
if [[ ! -f $CT/.done ]]; then
    rm -rf "$CT"; mkdir -p "$CT"
    git -C "$SRC" archive "$CTRL" vllm tests pyproject.toml | tar -x -C "$CT" || { say "FAIL: git archive $CTRL"; exit 1; }
    touch "$CT/.done"
fi
TESTS=(tests/v1/core/test_scheduler.py tests/v1/core/test_async_scheduler.py tests/v1/core/test_dp_prefill_hold.py
       tests/v1/core/test_prefix_caching.py tests/v1/core/test_priority_scheduler_random.py
       tests/v1/kv_connector/unit/test_multi_connector.py tests/v1/kv_connector/unit/test_umbp_async_lookup.py
       tests/v1/kv_connector/unit/test_mooncake_connector.py)
pass() {  # pass NAME TREE REV
    local name=$1 tree=$2 rev=$3 t0=$SECONDS
    git -C "$SRC" diff --name-only --diff-filter=AMR "$NB" "$rev" -- 'vllm/*.py' > "$LD/files-$name.txt"
    [[ -z $(git -C "$SRC" diff --name-only --diff-filter=D "$NB" "$rev" -- vllm) ]] || { say "FAIL: $rev deletes vllm files"; return 1; }
    timeout 3600 docker run --rm --name lyl-dsv41-t4up-$name --network=host --shm-size=64G \
        --device=/dev/kfd --device=/dev/dri "${gids[@]}" --cap-add=SYS_PTRACE --security-opt seccomp=unconfined \
        --ulimit memlock=-1:-1 -e HIP_VISIBLE_DEVICES=$G -e CUDA_VISIBLE_DEVICES=$G -e VLLM_ROCM_USE_AITER=1 \
        -e PYTHONUNBUFFERED=1 -e HF_HUB_OFFLINE=1 -v "$tree":/tree:ro -v "$LD/files-$name.txt":/files.txt:ro \
        --entrypoint bash "$IMG" -c '
          VD=$(python3 -c "import os, vllm; print(os.path.dirname(vllm.__file__))") || exit 3
          n=0; while read -r f; do mkdir -p "$(dirname "${VD%/vllm}/$f")"; cp "/tree/$f" "${VD%/vllm}/$f" || exit 3; n=$((n + 1)); done < /files.txt
          echo "copied $n files over $VD"
          mkdir -p /vllm-tests && cp -r /tree/tests /tree/pyproject.toml /vllm-tests/ && cd /vllm-tests
          pip install -q "pytest>=9.2.0" pytest-asyncio pytest-forked pytest-timeout tblib > /tmp/pip.log 2>&1 || tail -3 /tmp/pip.log
          python3 -m pytest -p no:cacheprovider -q -rfEs --timeout=900 "$@"' _ "${TESTS[@]}" > "$LD/unit-$name.log" 2>&1
    local rc=$?
    say "$name ($rev, $(wc -l < "$LD/files-$name.txt") files copied) rc=$rc in $((SECONDS - t0)) s: $(grep -aE '^(=+ )?[0-9]+ (passed|failed|error)|(passed|failed|skipped|error)(,| in )' "$LD/unit-$name.log" | tail -1 | tr -s '=' | cut -c1-200)"
}
say "start: t4-up $(git -C "$SRC" log --oneline -1 | cut -c1-70), image vllm $ver, GPUs $G"
pass pr "$SRC" HEAD
pass control "$CT" "$CTRL"
mapfile -t LINT < <(git -C "$SRC" diff --name-only "$CTRL" HEAD -- '*.py')
docker run --rm --name lyl-dsv41-t4up-lint --network=host -v "$SRC":/src:ro -w /src --entrypoint bash "$IMG" \
    -c 'pip install -q ruff==0.17.2 > /tmp/pip.log 2>&1 || tail -3 /tmp/pip.log
      ruff check --no-cache "$@"; a=$?; ruff format --check --no-cache "$@"; b=$?; echo "ruff check rc=$a format rc=$b"
      exit $((a | b))' _ "${LINT[@]}" > "$LD/lint.log" 2>&1
lrc=$?
say "ruff 0.17.2 on ${#LINT[@]} files: rc=$lrc ($(tail -1 "$LD/lint.log" | cut -c1-80))$( (( lrc )) && echo ' FAIL')"
grep -aE '^(FAILED|ERROR) ' "$LD/unit-pr.log" | sed 's/ - .*//' | sort > "$LD/fail-pr.txt"
grep -aE '^(FAILED|ERROR) ' "$LD/unit-control.log" | sed 's/ - .*//' | sort > "$LD/fail-control.txt"
only=$(comm -23 "$LD/fail-pr.txt" "$LD/fail-control.txt" | wc -l)
say "done: $(wc -l < "$LD/fail-pr.txt") failing in pr, $(wc -l < "$LD/fail-control.txt") in control, $only only in pr$( (( only )) && echo ' FAIL')"
exit 0
