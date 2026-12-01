#!/usr/bin/env bash
# Run topk_bench.py on one GPU in the de7cf7f8 nightly with fork PR #17's branch files bind-mounted.
set -uo pipefail
D=$(cd "$(dirname "$0")" && pwd)
W=/perf_apps/liyingli/bench_agentx/vllm-p4d4-aus-20261127
PR=/perf_apps/liyingli/bench_agentx/upstream/vllm-fork17
BASE=de7cf7f8cb5dc47d2e65207e0fabbe2c8f0d73b3
IMAGE=vllm/vllm-openai-rocm:nightly-rocm100-$BASE
O=$W/results/topk-bench-$(date -u +%m%d%H%M); mkdir -p "$O"; chmod 777 "$O"
left=$(docker ps -q); [[ -n "$left" ]] && docker rm -f $left > /dev/null 2>&1
. "$W/site/env.sh"; pull_image "$IMAGE" > "$O/pull.log" 2>&1 || exit 1
SP=$(docker run --rm --entrypoint python3 "$IMAGE" -c 'import os, vllm; print(os.path.dirname(os.path.dirname(vllm.__file__)))')
m=(); while read -r st f; do m+=(-v "$PR/$f:$SP/$f:ro"); done < <(git -C "$PR" diff --name-status "$BASE" HEAD -- vllm)
gids=(); for g in video render; do gid=$(getent group "$g" | cut -d: -f3 || true); [[ -n "$gid" ]] && gids+=(--group-add "$gid"); done
docker run --rm --device /dev/kfd --device /dev/dri "${gids[@]}" --security-opt seccomp=unconfined -e HIP_VISIBLE_DEVICES=0 \
    -e VLLM_ROCM_USE_AITER=1 -e VLLM_ROCM_USE_TRITON_INDEXER_DECODE_TOPK=1 -v topk-cache:/root/.cache \
    "${m[@]}" -v "$D:/b:ro" -v "$O:/o" --entrypoint python3 "$IMAGE" /b/topk_bench.py /o/topk.json > "$O/run.log" 2>&1
echo "rc=$? $O"; grep '^{' "$O/run.log"
