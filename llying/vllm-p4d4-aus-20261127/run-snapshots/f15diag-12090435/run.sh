#!/usr/bin/env bash
set -uo pipefail
D=$(cd "$(dirname "$0")" && pwd)
W=/perf_apps/liyingli/bench_agentx/vllm-p4d4-aus-20261127
WT=/perf_apps/liyingli/bench_agentx/upstream/vllm-fork15-main
IMAGE=vllm/vllm-openai-rocm:nightly-9bf3920799299413edbed2e23ad1f216dc5e0e91
O=$W/results/f15review-$(date -u +%m%d%H%M); mkdir -p $O; chmod 777 $O
git -C $WT -c gc.auto=0 diff ${BASE:?} HEAD -- vllm > $O/vllm.diff
. $W/site/env.sh; pull_image $IMAGE > $O/pull.log 2>&1 || exit 1
gids=(); for g in video render; do gid=$(getent group $g | cut -d: -f3 || true); [[ -n "$gid" ]] && gids+=(--group-add $gid); done
docker run --rm --device /dev/kfd --device /dev/dri "${gids[@]}" --security-opt seccomp=unconfined -e HIP_VISIBLE_DEVICES=0 \
  -v $D:/d:ro -v $O:/o -v $O/vllm.diff:/p.diff:ro --entrypoint bash $IMAGE -c "
  SP=\$(python3 -c 'import os,vllm;print(os.path.dirname(os.path.dirname(vllm.__file__)))'); cd \$SP && git apply --include='vllm/*' /p.diff || exit 3
  cd /tmp && python3 /d/${SCRIPT:-diag.py} ${ARGS:-}" > $O/out.log 2>&1
echo "rc=$? $O"; grep -v "^\[aiter\]\|Warning\|warn" $O/out.log | tail -40
