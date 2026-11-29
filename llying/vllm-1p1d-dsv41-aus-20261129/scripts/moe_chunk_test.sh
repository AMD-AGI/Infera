#!/usr/bin/env bash
# Run scripts/moe_chunk_test.py on GPUs 6,7 of the given node inside the engine image (2 ranks, torchrun).
#   srun --jobid=<job> --overlap -w <node> -N1 bash scripts/moe_chunk_test.sh <name> [VAR=value ...]
# VAR=value pairs go into the container (QUANT, TEST, INTER, LAYERS, TRACE_DIR, VPD_P_MOE_CHUNK_*, GPU_MAX_HW_QUEUES).
W=/perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w
NAME=${1:?name}; shift
IMAGE=${IMAGE:-infera-vllm-dsv41:054985cc1e03-nightly-9c1d45c2}
envs=(); for kv in "$@"; do envs+=(-e "$kv"); done
gids=(); for g in video render; do gid=$(getent group "$g" | cut -d: -f3); [ -n "$gid" ] && gids+=(--group-add "$gid"); done
timeout 900 docker run --rm --name "lyl-mchunk-$NAME" --device /dev/kfd --device /dev/dri "${gids[@]}" --network host \
    --ipc host -e HIP_VISIBLE_DEVICES=6,7 -e MASTER_PORT=$((29500 + RANDOM % 1000)) "${envs[@]}" -v /perf_apps:/perf_apps \
    --entrypoint python3 "$IMAGE" -m torch.distributed.run --nproc_per_node 2 --master_port $((29500 + RANDOM % 1000)) \
    "$W/scripts/moe_chunk_test.py"
