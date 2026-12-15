#!/usr/bin/env bash
# t4_build_unit.sh (12-15): body of queue/T4/000-build-unit.sh, run by queue_loop.sh on the queue job's node (RUN,
# PREFILL_GPUS, DECODE_GPUS set). Builds the experiment image the official way from kit-t4 = Infera 20b31117e (3e836a927
# with vllm-prs.txt's #72397 line replaced by llying-001:llying/exp-t4-on-899943466: #73258's 7 commits, Yiranwu/vllm#2's
# 4, and the connector lookahead rebuilt on them, 3), then checks it:
#   1. the built tag is T4_IMAGE; /opt/vllm/VLLM_BUILD_INFO lists 32 PR commits incl. the scheduler lookahead commit;
#   2. the image's copies of the vllm files the branch changes since the split comm stream fix (605ece3572) equal the
#      t4-try worktree (so its tests match the package); the u16 / rope overlay base files equal the image (the u16 arm
#      mounts them over it);
#   3. vLLM unit tests from t4-try (tests/ read-only), in the image on the job's 4 GPUs; ruff 0.17.2 (vLLM's pre-commit
#      version) check + format --check on the files of the 4 rebuilt commits (lyl-t4-base..t4-try HEAD);
#   4. aiter fused Q RoPE branch (src/up/aiter-dev/rope, cee731e16 on main c2f0c639c): black 26.10.1 --check and ruff 0.16.0
#      check (aiter's pre-checks.yaml versions) on its 3 changed files, and on main's copies of them (control);
#   5. docker save to images/<tag>.tar.
# 1, 2 or 5 failing writes queue/T4/PAUSE (the rounds behind this entry need the image) and exits 1. Unit test failures
# and lint findings are reported (FAIL line, rc 1) but do not pause the queue: the image still deploys.
# Last line: "psingle-unit t4 RUN: T4 BUILD OK <tag> ..." or "... T4 FAILED: <why>".
set -uo pipefail
W=/shared_nfs/liyingli/vllm-pd-dpsk/w-up
source $W/scripts/env.sh
KIT=/shared_nfs/liyingli/vllm-pd-dpsk/kit-t4
SRC=/shared_nfs/liyingli/vllm-pd-dpsk/src/up/wt/t4-try
ASRC=/shared_nfs/liyingli/vllm-pd-dpsk/src/up/aiter-dev/rope
T4_IMAGE=infera-vllm-dsv41:20b31117e8d0-nc0e35334-m89994346-p95daf6e5
T4_TAR=/shared_nfs/liyingli/images/${T4_IMAGE//[:\/]/_}.tar
Q=$W/queue/T4
RUN=${RUN:-t4-nojob}
LD=$W/logs/t4/$RUN; mkdir -p "$LD" && chmod 777 "$LD"
say() { echo "$(ts) psingle-unit t4 $RUN: $*" | tee -a $W/logs/summary.log; }
fail() { say "T4 FAILED: $*"; touch "$Q/PAUSE"; exit 1; }
g=$(cut -d, -f1 <<<"${PREFILL_GPUS:-}")
[[ $g =~ ^[0-7]$ ]] || fail "no PREFILL_GPUS from the queue job"
G="$PREFILL_GPUS,$DECODE_GPUS"
gids=(); for x in video render; do gid=$(getent group "$x" | cut -d: -f3); [ -n "$gid" ] && gids+=(--group-add "$gid"); done

# 1. build
git -C "$KIT" diff --quiet HEAD || fail "kit-t4 has local changes"
[[ $(git -C "$KIT" rev-parse --short=12 HEAD) == 20b31117e8d0 ]] || fail "kit-t4 is not at 20b31117e8d0"
say "start: kit $(git -C "$KIT" log --oneline -1 | cut -c1-80), expect $T4_IMAGE, GPUs $G"
if docker image inspect "$T4_IMAGE" > /dev/null 2>&1; then
    say "$T4_IMAGE already on this node: not rebuilt"
else
    # 12-15 17:36 on v3-225: build_image.sh's first step (GitHub API compare, unauthenticated) got 403 within a second,
    # while the same build passed on v3-001 at 17:11. Such a failure is retried after 15 min, at most 4 attempts.
    for try in 1 2 3 4; do
        t0=$SECONDS
        ( cd "$KIT" && VLLM_SOURCE=main HIP_VISIBLE_DEVICES=$g bash examples/vllm_1p1d_dsv41_flash/build_image.sh ) > "$LD/build.log" 2>&1
        rc=$?
        tag=$(tail -1 "$LD/build.log")
        (( rc != 0 && SECONDS - t0 < 60 && try < 4 )) && grep -q 'returned error: 403' "$LD/build.log" || break
        cp "$LD/build.log" "$LD/build-try$try.log"
        say "build attempt $try: GitHub returned 403 in $((SECONDS - t0)) s; retrying in 15 min"
        sleep 900
    done
    say "build rc=$rc in $(( (SECONDS - t0) / 60 )) min; last line: $(cut -c1-120 <<<"$tag")"
    grep -E '^\[build\]' "$LD/build.log"
    (( rc == 0 )) || fail "build_image.sh rc=$rc: $(tail -3 "$LD/build.log" | tr '\n' ' ' | cut -c1-300)"
    [[ "$tag" == "$T4_IMAGE" ]] || fail "built tag $tag, expected $T4_IMAGE"
fi
docker run --rm --entrypoint cat "$T4_IMAGE" /opt/vllm/VLLM_BUILD_INFO > "$LD/vllm_build_info" 2>&1
n=$(head -1 "$LD/vllm_build_info" | grep -oE '\+ [0-9]+ PR commits' | grep -oE '[0-9]+')
[[ "$n" == 32 ]] || fail "VLLM_BUILD_INFO lists ${n:-?} PR commits, expected 32"
grep -q 'Ask the KV connector for hits ahead of admission' "$LD/vllm_build_info" || fail "VLLM_BUILD_INFO lacks the scheduler lookahead commit"
grep -q 'Split AG/RS: plain stream for the collectives when compute has all CUs' "$LD/vllm_build_info" || fail "VLLM_BUILD_INFO lacks the split comm stream fix"
say "VLLM_BUILD_INFO: $n PR commits, lookahead + split comm stream fix present"

# 2. image files vs the t4-try worktree and the overlay bases
VD=$(docker run --rm --entrypoint python3 "$T4_IMAGE" -c 'import os, vllm; print(os.path.dirname(vllm.__file__))' 2> /dev/null | tail -1)
[[ $VD == */vllm ]] || fail "cannot locate the vllm package in $T4_IMAGE ($VD)"
R=${VD%/vllm}
tmp=$(mktemp -d /tmp/t4-$RUN.XXXX)
bad=0; nf=0
while read -r f; do
    nf=$((nf + 1))
    docker run --rm --entrypoint cat "$T4_IMAGE" "$R/$f" > "$tmp/x" 2> /dev/null
    cmp -s "$SRC/$f" "$tmp/x" || { echo "  image DIFFERS from t4-try: $f"; bad=$((bad + 1)); }
done < <(git -C "$SRC" diff --name-only 605ece3572 HEAD -- vllm)
opath() {
    case $1 in
        vllm__aiter_ops.py) echo vllm/_aiter_ops.py ;;
        vllm_envs.py) echo vllm/envs.py ;;
        vllm_distributed_device_communicators_*) echo vllm/distributed/device_communicators/${1#vllm_distributed_device_communicators_} ;;
        vllm_model_executor_layers_fused_moe_experts_*) echo vllm/model_executor/layers/fused_moe/experts/${1#vllm_model_executor_layers_fused_moe_experts_} ;;
        vllm_model_executor_layers_fused_moe_prepare_finalize_*) echo vllm/model_executor/layers/fused_moe/prepare_finalize/${1#vllm_model_executor_layers_fused_moe_prepare_finalize_} ;;
        vllm_model_executor_layers_fused_moe_*) echo vllm/model_executor/layers/fused_moe/${1#vllm_model_executor_layers_fused_moe_} ;;
        vllm_models_deepseek_v41_amd_*) echo vllm/models/deepseek_v41/amd/${1#vllm_models_deepseek_v41_amd_} ;;
        vllm_models_deepseek_v4_amd_*) echo vllm/models/deepseek_v4/amd/${1#vllm_models_deepseek_v4_amd_} ;;
        *) return 1 ;;
    esac
}
no=0
for ov in u16 rope; do
    for f in "$W/overlay/$ov/base"/*; do
        no=$((no + 1)); b=$(basename "$f"); p=$(opath "$b") || { echo "  $ov: unmapped $b"; bad=$((bad + 1)); continue; }
        docker run --rm --entrypoint cat "$T4_IMAGE" "/opt/vllm/$p" > "$tmp/x" 2> /dev/null
        cmp -s "$f" "$tmp/x" || { echo "  $ov overlay base DIFFERS from the image: $p"; bad=$((bad + 1)); }
    done
done
rm -rf "$tmp"
(( nf == 19 )) || fail "$nf vllm files listed from t4-try (git diff --name-only 605ece3572 a3546d60f7 -- vllm lists 19)"
(( bad == 0 )) || fail "$bad image file(s) differ (see the entry's .out)"
say "image = t4-try for $nf vllm files; $no u16/rope overlay base files equal the image"

# 5 first (the rounds behind this entry load the tar if the image leaves the node)
if [[ ! -s "$T4_TAR" ]]; then
    t0=$SECONDS
    timeout 1800 docker save -o "$T4_TAR.part" "$T4_IMAGE" && mv "$T4_TAR.part" "$T4_TAR" || { rm -f "$T4_TAR.part"; fail "docker save failed"; }
    say "saved $T4_TAR ($(du -h "$T4_TAR" | cut -f1)) in $((SECONDS - t0)) s"
else
    say "$T4_TAR already exists ($(du -h "$T4_TAR" | cut -f1)): not overwritten"
fi

# 3. vLLM unit tests + ruff
TESTS=(tests/v1/core/test_scheduler.py tests/v1/core/test_async_scheduler.py tests/v1/core/test_dp_prefill_hold.py
       tests/v1/core/test_prefix_caching.py tests/v1/core/test_priority_scheduler_random.py
       tests/v1/core/test_priority_preemption_bug.py tests/v1/core/test_prefix_replay.py
       tests/v1/core/test_deferred_block_free.py tests/v1/core/test_swa_inflight_window_free.py
       tests/v1/core/test_prefix_lm_scheduler.py tests/v1/core/test_output.py tests/v1/core/test_worker_slot_overflow.py
       tests/v1/kv_connector/unit/test_multi_connector.py tests/v1/kv_connector/unit/test_umbp_async_lookup.py
       tests/v1/kv_connector/unit/test_mooncake_connector.py tests/v1/kv_connector/unit/test_scheduler_kv_connector_override.py)
for t in "${TESTS[@]}"; do [[ -f $SRC/$t ]] || fail "test file $t not in t4-try"; done
t0=$SECONDS
timeout 3600 docker run --rm --name lyl-dsv41-t4-unit --network=host --shm-size=64G \
    --device=/dev/kfd --device=/dev/dri "${gids[@]}" --cap-add=SYS_PTRACE --security-opt seccomp=unconfined \
    --ulimit memlock=-1:-1 -e HIP_VISIBLE_DEVICES=$G -e CUDA_VISIBLE_DEVICES=$G -e VLLM_ROCM_USE_AITER=1 \
    -e PYTHONUNBUFFERED=1 -e HF_HUB_OFFLINE=1 -v "$SRC/tests":/vllm-tests/tests:ro \
    -v "$SRC/pyproject.toml":/vllm-tests/pyproject.toml:ro -w /vllm-tests \
    --entrypoint bash "$T4_IMAGE" -c 'pip install -q "pytest>=9.2.0" pytest-asyncio pytest-forked pytest-timeout tblib > /tmp/pip.log 2>&1 || tail -3 /tmp/pip.log
      python3 -c "import importlib.util as u; print(\"mori importable:\", u.find_spec(\"mori\") is not None)"
      python3 -m pytest -p no:cacheprovider -q -rfEs --timeout=900 "$@"' _ "${TESTS[@]}" > "$LD/unit.log" 2>&1
urc=$?
usum=$(grep -aE '^(=+ )?[0-9]+ (passed|failed|error)|(passed|failed|skipped|error)(,| in )' "$LD/unit.log" | tail -1 | tr -s '=' | cut -c1-200)
if (( urc == 0 )); then say "unit tests rc=0 in $((SECONDS - t0)) s: $usum; $(grep -a 'mori importable' "$LD/unit.log")"
else say "unit tests FAIL rc=$urc in $((SECONDS - t0)) s: $usum; see $LD/unit.log"; fi
mapfile -t LINT < <(git -C "$SRC" diff --name-only lyl-t4-base HEAD -- '*.py')
(( ${#LINT[@]} )) || fail "no files listed for ruff"
docker run --rm --name lyl-dsv41-t4-lint --network=host -v "$SRC":/src:ro -w /src --entrypoint bash "$T4_IMAGE" \
    -c 'pip install -q ruff==0.17.2 > /tmp/pip.log 2>&1 || tail -3 /tmp/pip.log
      ruff check --no-cache "$@"; a=$?; ruff format --check --no-cache "$@"; b=$?; echo "ruff check rc=$a format rc=$b"
      exit $((a | b))' _ "${LINT[@]}" > "$LD/lint-vllm.log" 2>&1
lrc=$?
say "vLLM ruff 0.17.2 on ${#LINT[@]} files: rc=$lrc ($(tail -1 "$LD/lint-vllm.log" | cut -c1-80))$( (( lrc )) && echo ' FAIL')"

# 4. aiter black + ruff, branch and main
AFILES=(aiter/ops/triton/_gluon_kernels/gfx950/attention/sparse_mla_fp8.py aiter/ops/triton/attention/sparse_mla.py
        op_tests/triton_tests/attention/test_sparse_mla.py)
[[ $(git -C "$ASRC" rev-parse --short=9 HEAD) == cee731e16 ]] || fail "aiter worktree is not at cee731e16"
AM=$LD/aiter-main; mkdir -p "$AM"
git -C "$ASRC" show c2f0c639c:pyproject.toml > "$AM/pyproject.toml" || fail "cannot read aiter main pyproject.toml"
for f in "${AFILES[@]}"; do mkdir -p "$AM/$(dirname "$f")"; git -C "$ASRC" show "c2f0c639c:$f" > "$AM/$f" || fail "cannot read aiter main $f"; done
git -C "$ASRC" show HEAD:pyproject.toml | cmp -s - "$AM/pyproject.toml" || say "aiter pyproject.toml differs between main and the branch"
docker run --rm --name lyl-dsv41-t4-alint --network=host -v "$ASRC":/branch:ro -v "$AM":/main:ro --entrypoint bash "$T4_IMAGE" \
    -c 'pip install -q black==26.10.1 ruff==0.16.0 > /tmp/pip.log 2>&1 || tail -3 /tmp/pip.log
      for d in /branch /main; do echo "== $d"; cd $d
        black --check --diff "$@"; echo "black rc=$?"
        ruff check --no-cache "$@"; echo "ruff rc=$?"
      done' _ "${AFILES[@]}" > "$LD/lint-aiter.log" 2>&1
say "aiter lint (black 26.10.1 / ruff 0.16.0): $(grep -aE '^(== |black rc|ruff rc)' "$LD/lint-aiter.log" | tr '\n' ' ')"

if (( urc == 0 && lrc == 0 )); then say "T4 BUILD OK $T4_IMAGE (unit $usum)"; exit 0; fi
say "T4 BUILD OK $T4_IMAGE but checks FAIL: unit rc=$urc, vLLM ruff rc=$lrc"
exit 1
