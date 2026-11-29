#!/usr/bin/env bash
# Run scripts/d_fp8_dispatch_test.py on GPUs 6,7 of the given node inside the engine image (2 ranks, torchrun).
#   srun --jobid=<job> --overlap -w <node> -N1 bash scripts/d_fp8_dispatch_test.sh <name> [VAR=value ...]
# VAR=value pairs go into the container (SIZES, REPLAYS, MOE_REPLAYS, MOE, LAYERS, TIME_REPLAYS, DEBUG_HIP_GRAPH_CLASSIC_PATH=1, ...).
W=/perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w
NAME=${1:?name}; shift
IMAGE=${IMAGE:-infera-vllm-dsv41:054985cc1e03-nightly-9c1d45c2}
envs=(); for kv in "$@"; do envs+=(-e "$kv"); done
gids=(); for g in video render; do gid=$(getent group "$g" | cut -d: -f3); [ -n "$gid" ] && gids+=(--group-add "$gid"); done
timeout 840 docker run --rm --name "lyl-d8d-$NAME" --device /dev/kfd --device /dev/dri "${gids[@]}" --network host \
    --ipc host -e HIP_VISIBLE_DEVICES=6,7 "${envs[@]}" -v /perf_apps:/perf_apps \
    --entrypoint python3 "$IMAGE" -m torch.distributed.run --nproc_per_node 2 --master_port $((30500 + RANDOM % 1000)) \
    "$W/scripts/d_fp8_dispatch_test.py"
rc=$?; docker rm -f "lyl-d8d-$NAME" >/dev/null 2>&1; exit $rc
