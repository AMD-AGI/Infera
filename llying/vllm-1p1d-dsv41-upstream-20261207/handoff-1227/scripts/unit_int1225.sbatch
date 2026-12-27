#!/usr/bin/env bash
#SBATCH -J lyl-nogpu-unit-int1225
#SBATCH -p amd-spur-v2
#SBATCH -N 1
#SBATCH --gres gpu:2
#SBATCH -c 32
#SBATCH --mem 200G
#SBATCH -t 03:00:00
#SBATCH -D /tmp
#SBATCH -o /shared_nfs/liyingli/vllm-pd-dpsk/w-up/logs/job-%j.out
# Unit tests and ruff for the recipe's PRs on the 12-25 nightly (12-25): commit REV (default exp/int-1225b) of src/up/vllm.
# Its vllm/*.py files that differ from the nightly's 22b45754a are copied over the installed package; the same test
# files then run on the nightly as shipped with 22b45754a's tests (control). A test that fails only in the first pass
# comes from our changes. The job name starts with lyl-nogpu- (the user's idle-GPU watchdog skips it; hence -t 3 h).
#   REV=<commit> sbatch -A amd-agentx -q amd-agentx-qos --export=ALL,REV=<commit> scripts/unit_int1225.sbatch
set -uo pipefail
W=/shared_nfs/liyingli/vllm-pd-dpsk/w-up; cd "$W" || exit 0
source scripts/env.sh
R=/shared_nfs/liyingli/vllm-pd-dpsk/src/up/vllm NB=22b45754ab
IMG=vllm/vllm-openai-rocm@sha256:59fa59d672fc96b8a771e070bc4990b307d5b7995661430a6e8542d4c799e43a
REV=$(git -C $R rev-parse --short=10 "${REV:-exp/int-1225b}^{commit}") || exit 1
G=${ROCR_VISIBLE_DEVICES:-${CUDA_VISIBLE_DEVICES:-${GPU_DEVICE_ORDINAL:-}}}
RUN=cr-INT-unit-$REV-$(date -u +%m%dT%H%M); LD=$W/logs/int1225/$RUN; mkdir -p "$LD" && chmod 777 "$LD"
say() { echo "$(ts) unit-int1225 $RUN: $*" | tee -a $W/logs/summary.log; }
fail() { say "UNIT FAILED: $*"; exit 1; }
trap 'docker ps -a --format "{{.Names}}" | grep "^lyl-dsv41-int1225-" | xargs -r docker rm -f > /dev/null 2>&1' EXIT TERM INT
gids=(); for x in video render; do gid=$(getent group "$x" | cut -d: -f3); [ -n "$gid" ] && gids+=(--group-add "$gid"); done
pull_image "$IMG" > "$LD/pull.log" 2>&1; docker image inspect "$IMG" > /dev/null 2>&1 || fail "no image: $(tail -1 "$LD/pull.log")"
ver=$(docker run --rm --entrypoint python3 "$IMG" -c 'import vllm; print(vllm.__version__)' 2> /dev/null | tail -1)
[[ $ver == *g${NB:0:7}* ]] || fail "$IMG reports vllm $ver"
[[ -z $(git -C $R diff --name-only --diff-filter=D $NB $REV -- vllm) ]] || fail "$REV deletes vllm files"
[[ -z $(git -C $R diff --name-only $NB $REV -- csrc cmake CMakeLists.txt rust) ]] || fail "$REV changes native code"
for r in $REV $NB; do mkdir -p "$LD/tree-$r"; git -C $R archive "$r" vllm tests pyproject.toml | tar -x -C "$LD/tree-$r" || fail "git archive $r"; done
git -C $R diff --name-only --diff-filter=AMR $NB $REV -- 'vllm/*.py' > "$LD/files-$REV.txt"; : > "$LD/files-$NB.txt"
mapfile -t TESTS < <( { git -C $R diff --name-only --diff-filter=AMR $NB $REV -- 'tests/*/test_*.py' 'tests/**/test_*.py'
    cd "$LD/tree-$REV" && ls tests/v1/kv_connector/unit/test_umbp*.py tests/v1/kv_connector/unit/test_mooncake*.py tests/v1/core/test_prefix_replay.py tests/v1/core/test_deferred_block_free.py; } | sort -u)
usum() { grep -aE '(passed|failed|skipped|error)(,| in )' "$1" | tail -1 | tr -s '=' | cut -c1-200; }
run() {  # run NAME REV TEST...
    local name=$1 r=$2 t0=$SECONDS rc; shift 2
    timeout 5000 docker run --rm --name lyl-dsv41-int1225-$name --network=host --shm-size=64G \
        --device=/dev/kfd --device=/dev/dri "${gids[@]}" --cap-add=SYS_PTRACE --security-opt seccomp=unconfined \
        --ulimit memlock=-1:-1 -e HIP_VISIBLE_DEVICES=$G -e CUDA_VISIBLE_DEVICES=$G -e VLLM_ROCM_USE_AITER=1 \
        -e PYTHONUNBUFFERED=1 -e HF_HUB_OFFLINE=0 -v "$LD/tree-$r":/tree:ro -v "$LD/files-$r.txt":/files.txt:ro \
        --entrypoint bash "$IMG" -c '
          VD=$(python3 -c "import os, vllm; print(os.path.dirname(vllm.__file__))" 2> /dev/null | tail -1); [ -n "$VD" ] || exit 3
          n=0; while read -r f; do mkdir -p "$(dirname "${VD%/vllm}/$f")"; cp "/tree/$f" "${VD%/vllm}/$f" || exit 3; n=$((n + 1)); done < /files.txt
          echo "copied $n files over $VD"
          mkdir -p /vllm-tests && cp -r /tree/tests /tree/pyproject.toml /vllm-tests/ && cd /vllm-tests
          pip install -q --break-system-packages "pytest>=9.2.0" pytest-asyncio pytest-forked pytest-timeout tblib > /tmp/pip.log 2>&1 || tail -3 /tmp/pip.log
          python3 -c "import ray" 2> /dev/null || pip install -q --break-system-packages ray >> /tmp/pip.log 2>&1 || tail -3 /tmp/pip.log
          python3 -m pytest -p no:cacheprovider -q -rfEs --timeout=900 "$@"' _ "$@" > "$LD/unit-$name.log" 2>&1
    rc=$?; say "$name rc=$rc in $((SECONDS - t0)) s: $(usum "$LD/unit-$name.log")"; return $rc
}
say "start on $(hostname -s) job ${SLURM_JOB_ID:-?} GPUs $G: $REV, $(wc -l < "$LD/files-$REV.txt") vllm files over $ver, ${#TESTS[@]} test files"
run smoke $REV -x tests/v1/core/test_scheduler.py::test_add_requests tests/v1/core/test_scheduler.py::test_shortest_prefill_first_admits_shorter_prompt_first \
    || fail "smoke: $(grep -aE -m1 '^E ' "$LD/unit-smoke.log" | cut -c1-220)"
run pr $REV "${TESTS[@]}"
CT=(); for t in "${TESTS[@]}"; do [[ -f $LD/tree-$NB/$t ]] && CT+=("$t"); done
run ctrl $NB "${CT[@]}"
mapfile -t LINT < <(git -C $R diff --name-only --diff-filter=AMR $NB $REV -- '*.py')
docker run --rm --name lyl-dsv41-int1225-lint --network=host -v "$LD/tree-$REV":/src:ro -w /src --entrypoint bash "$IMG" -c \
    'pip install -q --break-system-packages ruff==0.17.2 > /tmp/pip.log 2>&1 || tail -3 /tmp/pip.log
     ruff check --no-cache "$@"; a=$?; ruff format --check --no-cache "$@"; b=$?; echo "ruff check rc=$a format rc=$b"' _ "${LINT[@]}" > "$LD/lint.log" 2>&1
say "lint: $(tail -1 "$LD/lint.log" | cut -c1-120)"
for n in pr ctrl; do grep -aE '^(FAILED|ERROR) ' "$LD/unit-$n.log" | sed 's/ - .*//' | sort > "$LD/fail-$n.txt"; done
say "END: failing pr $(wc -l < "$LD/fail-pr.txt"), control $(wc -l < "$LD/fail-ctrl.txt"), only in pr $(comm -23 "$LD/fail-pr.txt" "$LD/fail-ctrl.txt" | wc -l): $(comm -23 "$LD/fail-pr.txt" "$LD/fail-ctrl.txt" | sed 's/.*:://' | paste -sd' ' | cut -c1-600)"
