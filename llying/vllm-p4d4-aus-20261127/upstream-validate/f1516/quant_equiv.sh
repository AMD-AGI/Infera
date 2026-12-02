#!/usr/bin/env bash
set -uo pipefail
D=$(cd "$(dirname "$0")" && pwd)
W=/perf_apps/liyingli/bench_agentx/vllm-p4d4-aus-20261127
IMAGE=vllm/vllm-openai-rocm:nightly-1b7ddf0ef7cf16fe6fd4e6adc7c2a7f596518e84
O=$W/results/quant-equiv-$(date -u +%m%d%H%M); mkdir -p "$O"; chmod 777 "$O"
left=$(docker ps -q); [[ -n "$left" ]] && docker rm -f $left > /dev/null 2>&1
. "$W/site/env.sh"; pull_image "$IMAGE" > "$O/pull.log" 2>&1 || exit 1
gids=(); for g in video render; do gid=$(getent group "$g" | cut -d: -f3 || true); [[ -n "$gid" ]] && gids+=(--group-add "$gid"); done
docker run --rm --device /dev/kfd --device /dev/dri "${gids[@]}" --security-opt seccomp=unconfined -e HIP_VISIBLE_DEVICES=0 \
    -v "$D:/b:ro" -v "$O:/o" --entrypoint bash "$IMAGE" -c 'pip show amd-aiter 2>/dev/null | head -2; python3 /b/quant_equiv.py /o/equiv.json' > "$O/run.log" 2>&1
echo "rc=$? $O"; cat "$O/run.log" | grep -v "^ \|Warning" | tail -40
