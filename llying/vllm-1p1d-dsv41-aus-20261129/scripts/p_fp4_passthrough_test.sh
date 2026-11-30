#!/usr/bin/env bash
# Run scripts/p_fp4_passthrough_test.py in the engine image on HIP GPUs ${GPUS:-2,3} of the given node.
#   srun --jobid=<job> --overlap -w <node> -N1 bash scripts/p_fp4_passthrough_test.sh <name> <nproc 1|2> [VAR=value ...]
# nproc 1: aiter-level tests on the first GPU (python); nproc 2: torchrun 2 ranks (vLLM DP2 path). Never GPUs 0,1,4,5.
W=/perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w
NAME=${1:?name}; NP=${2:?nproc}; shift 2
GPUS=${GPUS:-2,3}
case "$GPUS" in 2,3|6,7|2|3|6|7) ;; *) echo "GPUS must be 2,3 or 6,7"; exit 2;; esac
IMAGE=${IMAGE:-infera-vllm-dsv41:054985cc1e03-nightly-9c1d45c2}
envs=(); for kv in "$@"; do envs+=(-e "$kv"); done
gids=(); for g in video render; do gid=$(getent group "$g" | cut -d: -f3); [ -n "$gid" ] && gids+=(--group-add "$gid"); done
if [ "$NP" = 1 ]; then run=(python3 -u); else run=(python3 -m torch.distributed.run --nproc_per_node 2 --master_port $((31500 + RANDOM % 1000))); fi
timeout 870 docker run --rm --name "lyl-p4p-$NAME" --device /dev/kfd --device /dev/dri "${gids[@]}" --network host \
    --ipc host --memory 30g -e HIP_VISIBLE_DEVICES="$GPUS" -e PYTHONPATH= "${envs[@]}" -v /perf_apps:/perf_apps -w /tmp \
    --entrypoint "${run[0]}" "$IMAGE" "${run[@]:1}" "$W/scripts/p_fp4_passthrough_test.py" 2>&1 | tee "$W/logs/p-fp4-pass/$NAME.log"
rc=${PIPESTATUS[0]}; docker rm -f "lyl-p4p-$NAME" >/dev/null 2>&1; exit $rc
