#!/usr/bin/env bash
# pr_unit.sh SPEC RUN (crusoe, 12-14): the PR's unit tests in the nightly image of the spec, the format of the "Unit
# tests" section of vllm#71125 / #71277. Two passes on the job's GPUs (AB_GPUS, default 0,1,4,5):
#   pr      : the PR's files (OVL/pr, PR_FILES) mounted over the installed vllm package, after the same base check as
#             pr_ab5.sh (the image's copies must equal OVL/base; new files must not exist in the image);
#   control : the image as shipped, the same test files (new tests are expected to fail or error there).
# The test files come from the PR branch's worktree (UNIT_SRC/tests, read-only at /vllm-tests/tests; it merged the
# nightly's vLLM commit, so tests and package match). pytest is installed in the container when the image lacks it.
# Own IPC / PID namespaces (crusoe's docker-authz denies --pid=host).
# Output: logs/prab/RUN/unit-{pr,control}.log and a "psingle-unit" line per pass in summary.log.
set -uo pipefail
W=/shared_nfs/liyingli/vllm-pd-dpsk/w-up; source $W/scripts/env.sh
SPEC=$1 RUN=$2
PR_FILES=(); UNIT_TESTS=(); UNIT_SRC=""
# shellcheck disable=SC1090
source "$SPEC"
(( ${#UNIT_TESTS[@]} )) && [[ -d $UNIT_SRC/tests ]] || { echo "spec has no UNIT_TESTS / UNIT_SRC"; exit 2; }
LD=$W/logs/prab/$RUN; mkdir -p $LD && chmod 777 $LD
say() { echo "$(ts) psingle-unit $RUN: $*" | tee -a $W/logs/summary.log; }
gids=(); for g in video render; do gid=$(getent group "$g" | cut -d: -f3); [ -n "$gid" ] && gids+=(--group-add "$gid"); done
docker image inspect $IMG >/dev/null 2>&1 || { say "image $IMG missing"; exit 2; }
VD=$(docker run --rm --entrypoint python3 $IMG -c 'import os, vllm; print(os.path.dirname(vllm.__file__))' 2>/dev/null | tail -1)
[ -n "$VD" ] || { say "cannot locate the vllm package in $IMG"; exit 2; }
bad=0; MNT=()
for f in "${PR_FILES[@]}"; do
  n=vllm_${f//\//_}
  [ -f $OVL/pr/$n ] || { say "overlay file $OVL/pr/$n missing"; exit 2; }
  if [ -f $OVL/base/$n ]; then
    docker run --rm --entrypoint cat $IMG $VD/$f > $LD/unit_img_$n 2>/dev/null
    cmp -s $LD/unit_img_$n $OVL/base/$n || { echo "BASE MISMATCH $f"; bad=1; }
  else
    docker run --rm --entrypoint test $IMG ! -e $VD/$f || { echo "NEW FILE EXISTS IN IMAGE $f"; bad=1; }
  fi
  MNT+=(-v $OVL/pr/$n:$VD/$f:ro)
done
[ $bad = 0 ] || { say "image files do not match the PR's base; not running"; exit 3; }
G=${AB_GPUS:-0,1,4,5}
pass() {  # pass NAME mounts...
  local name=$1; shift
  local t0=$SECONDS
  docker run --rm --name lyl-dsv41-ab-unit-$name --network=host --shm-size=64G \
    --device=/dev/kfd --device=/dev/dri "${gids[@]}" --cap-add=SYS_PTRACE --security-opt seccomp=unconfined \
    --ulimit memlock=-1:-1 -e HIP_VISIBLE_DEVICES=$G -e CUDA_VISIBLE_DEVICES=$G -e VLLM_ROCM_USE_AITER=1 \
    -e PYTHONUNBUFFERED=1 -e HF_HUB_OFFLINE=1 -v $UNIT_SRC/tests:/vllm-tests/tests:ro -w /vllm-tests "$@" \
    --entrypoint bash $IMG -c 'python3 -c "import pytest" 2>/dev/null || pip install -q pytest pytest-asyncio >/dev/null 2>&1;
      python3 -m pytest -p no:cacheprovider -q -rfEs "$@"' _ "${UNIT_TESTS[@]}" > $LD/unit-$name.log 2>&1
  local rc=$?
  say "$name rc=$rc in $((SECONDS - t0)) s: $(grep -aE '^(=+ )?[0-9]+ (passed|failed|error)|(passed|failed|skipped|error)(,| in )' $LD/unit-$name.log | tail -1 | tr -s '=' | cut -c1-200)"
}
say "image $IMG, GPUs $G, $((${#MNT[@]} / 2)) PR files, tests ${UNIT_TESTS[*]}"
pass pr "${MNT[@]}"
pass control
