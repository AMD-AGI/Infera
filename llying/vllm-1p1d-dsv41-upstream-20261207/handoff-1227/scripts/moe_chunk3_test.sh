#!/usr/bin/env bash
# Run scripts/moe_chunk3_test.py (instr/p_moe_chunk3.py, k26) on two GPUs of this node inside the engine image
# (2 ranks = DP2 like the P engine, torchrun). Prints "RESULT PASS|FAIL" last; log also in logs/moe-chunk3-test/<name>.log.
#   GPUS=<a>,<b> bash scripts/moe_chunk3_test.sh <name> [VAR=value ...]
#   (on a job node: srun --jobid=<job> --overlap -w <node> -N1 env GPUS=6,7 bash scripts/moe_chunk3_test.sh <name>)
# GPUS: two distinct HIP indices 0-7 (required). VAR=value pairs go into the container: TEST (all|exact|bench),
# BENCH_N (16384,5000), ITERS (40), SLEEP_MS (4), BENCH_EXPERTS (aiter|gemm), SKEW (0.6), SHEXP (real|standin),
# SPLIT (27,46,27), GPU_MAX_HW_QUEUES (e.g. 1 = aux and comm streams forced onto one high-priority HW queue, as the
# k92 P trace showed in the engine), VPD_P_MOE_CHUNK_*.
# Only $W is mounted (read-only); nothing from /perf_apps.
set -uo pipefail
W=/shared_nfs/liyingli/vllm-pd-dpsk/w-up
NAME=${1:?usage: GPUS=<a>,<b> bash scripts/moe_chunk3_test.sh <name> [VAR=value ...]}; shift
GPUS=${GPUS:?set GPUS=<a>,<b> (two HIP indices 0-7)}
[[ $GPUS =~ ^[0-7],[0-7]$ && ${GPUS%,*} != "${GPUS#*,}" ]] || { echo "GPUS=$GPUS: need two distinct indices 0-7, e.g. GPUS=6,7" >&2; exit 2; }
IMAGE=${IMAGE:-infera-vllm-dsv41:054985cc1e03-nightly-9c1d45c2}
envs=(); for kv in "$@"; do [[ $kv == *=* ]] || { echo "bad VAR=value: $kv" >&2; exit 2; }; envs+=(-e "$kv"); done
gids=(); for g in video render; do gid=$(getent group "$g" | cut -d: -f3); [ -n "$gid" ] && gids+=(--group-add "$gid"); done
LOG=$W/logs/moe-chunk3-test/$NAME.log
mkdir -p "$(dirname "$LOG")"
PORT=$((29500 + RANDOM % 1000))
echo "moe_chunk3_test $NAME: GPUS=$GPUS image $IMAGE port $PORT env ${*:-none} -> $LOG"
timeout 1800 docker run --rm --name "lyl-mchunk3-$NAME" --device /dev/kfd --device /dev/dri "${gids[@]}" \
    --network host --ipc host -e HIP_VISIBLE_DEVICES="$GPUS" -e PYTHONDONTWRITEBYTECODE=1 "${envs[@]}" \
    -v "$W:$W:ro" --entrypoint python3 "$IMAGE" -m torch.distributed.run --nproc_per_node 2 --master_port "$PORT" \
    "$W/scripts/moe_chunk3_test.py" 2>&1 | tee "$LOG"
rc=${PIPESTATUS[0]}
grep -q "^RESULT PASS" "$LOG" && exit 0
echo "moe_chunk3_test $NAME: no RESULT PASS (docker rc $rc)" >&2
exit 1
