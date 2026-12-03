#!/usr/bin/env bash
# Run scripts/p_smla_rope_test.py (instr/p_smla_rope.py = vllm#67800 + aiter#7997) in the engine image on one HIP GPU
# ${GPUS:-2} of the given node, with instr/vendor/aiter7997-b7c8a1cc mounted at /opt/vpd/aiter7997-b7c8a1cc as the arm
# (arms/k02-psmla-rope.sh) does. Only $W is mounted (read-only; no /perf_apps): the test needs no model.
#   srun --jobid=<job> --overlap -w <node> -N1 bash scripts/p_smla_rope_test.sh <name> [VAR=value ...]
# crusoe: any GPU of our own job (the queue passes one of its GPUs). Log: logs/p-smla-rope/<name>.log. VAR=value pairs go into the container
# (e.g. NS=2048,16384 TIME_NS=16384 REPS=10).
W=/perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w
NAME=${1:?name}; shift
GPUS=${GPUS:-2}
case "$GPUS" in [0-7]) ;; *) echo "GPUS must be one GPU index 0-7"; exit 2;; esac
IMAGE=${IMAGE:-infera-vllm-dsv41:054985cc1e03-nightly-9c1d45c2}
envs=(); for kv in "$@"; do envs+=(-e "$kv"); done
gids=(); for g in video render; do gid=$(getent group "$g" | cut -d: -f3); [ -n "$gid" ] && gids+=(--group-add "$gid"); done
mkdir -p "$W/logs/p-smla-rope"
timeout 1500 docker run --rm --name "lyl-psr-$NAME" --device /dev/kfd --device /dev/dri "${gids[@]}" --network host \
    --ipc host --memory 60g -e HIP_VISIBLE_DEVICES="$GPUS" -e PYTHONPATH= -e PYTHONDONTWRITEBYTECODE=1 "${envs[@]}" \
    -v "$W:$W:ro" -v "$W/instr/vendor/aiter7997-b7c8a1cc:/opt/vpd/aiter7997-b7c8a1cc:ro" -w /tmp \
    --entrypoint python3 "$IMAGE" -u "$W/scripts/p_smla_rope_test.py" 2>&1 | tee "$W/logs/p-smla-rope/$NAME.log"
rc=${PIPESTATUS[0]}; docker rm -f "lyl-psr-$NAME" >/dev/null 2>&1; exit $rc
