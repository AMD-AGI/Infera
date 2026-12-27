#!/usr/bin/env bash
# Run scripts/p_engram_prefetch_test.py (instr/p_engram_prefetch.py = vllm#64500 ported to ROCm: Engram host-table rows
# gathered by CPU threads and staged on the GPU for the eager-prefill lookups) in the engine image on one HIP GPU
# ${GPUS:-2} of the given node. Only $W is mounted (read-only; no /perf_apps): the test needs no model (synthetic
# tables with DSV4.1-Flash Engram dims in HIP VMM host memory, 2 x TABLE_GIB GiB, default 2 x 16).
#   srun --jobid=<job> --overlap -w <node> -N1 bash scripts/p_engram_prefetch_test.sh <name> [VAR=value ...]
# crusoe: any GPU of our own job (the queue passes one of its GPUs). Log: logs/p-engram-prefetch/<name>.log. VAR=value
# pairs go into the container (e.g. TABLE_GIB=64 TABLE=pinned THREADS_LIST=8,16 VPD_P_ENGRAM_PREFETCH_THREADS=16).
W=/shared_nfs/liyingli/vllm-pd-dpsk/w-up
NAME=${1:?name}; shift
GPUS=${GPUS:-2}
case "$GPUS" in [0-7]) ;; *) echo "GPUS must be one GPU index 0-7"; exit 2;; esac
IMAGE=${IMAGE:-infera-vllm-dsv41:054985cc1e03-nightly-9c1d45c2}
envs=(); for kv in "$@"; do envs+=(-e "$kv"); done
gids=(); for g in video render; do gid=$(getent group "$g" | cut -d: -f3); [ -n "$gid" ] && gids+=(--group-add "$gid"); done
mkdir -p "$W/logs/p-engram-prefetch"
timeout 1800 docker run --rm --name "lyl-pep-$NAME" --device /dev/kfd --device /dev/dri "${gids[@]}" --network host \
    --ipc host --memory 96g -e HIP_VISIBLE_DEVICES="$GPUS" -e PYTHONPATH= -e PYTHONDONTWRITEBYTECODE=1 "${envs[@]}" \
    -v "$W:$W:ro" -w /tmp --entrypoint python3 "$IMAGE" -u "$W/scripts/p_engram_prefetch_test.py" 2>&1 \
    | tee "$W/logs/p-engram-prefetch/$NAME.log"
rc=${PIPESTATUS[0]}; docker rm -f "lyl-pep-$NAME" >/dev/null 2>&1; exit $rc
