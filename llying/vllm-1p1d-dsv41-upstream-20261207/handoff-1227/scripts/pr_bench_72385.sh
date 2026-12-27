#!/usr/bin/env bash
# pr_bench_72385.sh RUN GPUS (crusoe, 12-15 02:47): the collective-time table in vllm#72385's description, re-measured
# with the fork's fixed code: overlay pr72385-44d = fork llying/exp-72385-on-44d15cc 938ddf9691 (PR head a2e9f8a155 +
# follow-up 6e4f92e571 + main 44d15cc43), mounted over the nightly 44d image after the same base check as pr_unit.sh.
# The benchmark is the description's script unchanged (scripts/bench_72385_combine.py, 2 ranks on GPUS); it runs twice
# in a row for the run-to-run spread. Its bf16 reduce-scatter column is the same code path as at a2e9f8a155, so it
# also shows whether this node matches the description's numbers.
# Output: logs/prab/RUN/bench-{1,2}.log and "psingle-bench" lines in summary.log.
set -uo pipefail
W=/shared_nfs/liyingli/vllm-pd-dpsk/w-up; source $W/scripts/env.sh
RUN=$1 G=$2
PR_FILES=(); UNIT_SRC=""
# shellcheck disable=SC1090
source $W/ab/pr72385-44d.spec
LD=$W/logs/prab/$RUN; mkdir -p $LD && chmod 777 $LD
say() { echo "$(ts) psingle-bench $RUN: $*" | tee -a $W/logs/summary.log; }
gids=(); for g in video render; do gid=$(getent group "$g" | cut -d: -f3); [ -n "$gid" ] && gids+=(--group-add "$gid"); done
docker image inspect $IMG >/dev/null 2>&1 || { say "image $IMG missing"; exit 2; }
VD=$(docker run --rm --entrypoint python3 $IMG -c 'import os, vllm; print(os.path.dirname(vllm.__file__))' 2>/dev/null | tail -1)
[ -n "$VD" ] || { say "cannot locate the vllm package in $IMG"; exit 2; }
bad=0; MNT=()
for f in "${PR_FILES[@]}"; do
  n=vllm_${f//\//_}
  [ -f $OVL/pr/$n ] || { say "overlay file $OVL/pr/$n missing"; exit 2; }
  if [ -f $OVL/base/$n ]; then
    docker run --rm --entrypoint cat $IMG $VD/$f > $LD/bench_img_$n 2>/dev/null
    cmp -s $LD/bench_img_$n $OVL/base/$n || { echo "BASE MISMATCH $f"; bad=1; }
  else
    docker run --rm --entrypoint test $IMG ! -e $VD/$f || { echo "NEW FILE EXISTS IN IMAGE $f"; bad=1; }
  fi
  MNT+=(-v $OVL/pr/$n:$VD/$f:ro)
done
[ $bad = 0 ] || { say "image files do not match the PR's base; not running"; exit 3; }
say "image $IMG, GPUs $G, $((${#MNT[@]} / 2)) PR files ($(sed -n 's/^head //p' $OVL/SOURCE | cut -c1-10)), tests from $UNIT_SRC"
for rep in 1 2; do
  t0=$SECONDS
  docker run --rm --name lyl-dsv41-bench-72385 --network=host --shm-size=64G \
    --device=/dev/kfd --device=/dev/dri "${gids[@]}" --cap-add=SYS_PTRACE --security-opt seccomp=unconfined \
    --ulimit memlock=-1:-1 -e HIP_VISIBLE_DEVICES=$G -e CUDA_VISIBLE_DEVICES=$G -e PYTHONUNBUFFERED=1 \
    -e HF_HUB_OFFLINE=1 -e PYTHONPATH=/vllm-tests -v $UNIT_SRC/tests:/vllm-tests/tests:ro \
    -v $W/scripts/bench_72385_combine.py:/vllm-tests/bench_combine.py:ro -w /vllm-tests "${MNT[@]}" \
    --entrypoint bash $IMG -c 'python3 -c "import pytest" 2>/dev/null || pip install -q pytest > /tmp/pip.log 2>&1 || tail -3 /tmp/pip.log
      python3 bench_combine.py' > $LD/bench-$rep.log 2>&1
  rc=$?
  say "rep $rep rc=$rc in $((SECONDS - t0)) s, $(grep -c '^tokens/rank' $LD/bench-$rep.log) of 5 sizes"
  grep '^tokens/rank' $LD/bench-$rep.log | while read -r l; do say "rep $rep $l"; done
  (( rc == 0 )) || break
done
