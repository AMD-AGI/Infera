#!/usr/bin/env bash
# Run scripts/d_aiter_ag_test.py (instr/d_aiter_ag.py: decode dp-group all_gatherv -> aiter custom IPC AG inside CUDA
# graphs) on two GPUs of this node inside the engine image (2 ranks = decode DP2, torchrun, no model weights).
# Prints "RESULT PASS|FAIL" last; log also in logs/d-aiter-ag-test/<name>.log.
#   GPUS=<a>,<b> bash scripts/d_aiter_ag_test.sh <name> [VAR=value ...]
#   (on a job node: srun --jobid=<job> --overlap -w <node> -N1 env GPUS=6,7 bash scripts/d_aiter_ag_test.sh <name>)
# VAR=value pairs go into the container: SIZES (48,512,1024,1536), LAYERS (43), REPLAYS (20), TIME_REPLAYS (200),
# VPD_D_AITER_AG_CONSENSUS (1), VPD_D_AITER_AG_REQUIRE_CTX (1), VPD_D_AITER_AG_LOG_N (4), AITER_* knobs.
# Only $W is mounted (read-only).
set -uo pipefail
W=/shared_nfs/liyingli/vllm-pd-dpsk/w-up
NAME=${1:?usage: GPUS=<a>,<b> bash scripts/d_aiter_ag_test.sh <name> [VAR=value ...]}; shift
GPUS=${GPUS:?set GPUS=<a>,<b> (two HIP indices 0-7)}
[[ $GPUS =~ ^[0-7],[0-7]$ && ${GPUS%,*} != "${GPUS#*,}" ]] || { echo "GPUS=$GPUS: need two distinct indices 0-7, e.g. GPUS=6,7" >&2; exit 2; }
IMAGE=${IMAGE:-infera-vllm-dsv41:054985cc1e03-nightly-9c1d45c2}
envs=(); for kv in "$@"; do [[ $kv == *=* ]] || { echo "bad VAR=value: $kv" >&2; exit 2; }; envs+=(-e "$kv"); done
gids=(); for g in video render; do gid=$(getent group "$g" | cut -d: -f3); [ -n "$gid" ] && gids+=(--group-add "$gid"); done
LOG=$W/logs/d-aiter-ag-test/$NAME.log
mkdir -p "$(dirname "$LOG")"
PORT=$((29500 + RANDOM % 1000))
echo "d_aiter_ag_test $NAME: GPUS=$GPUS image $IMAGE port $PORT env ${*:-none} -> $LOG"
timeout 1200 docker run --rm --name "lyl-daag-$NAME" --device /dev/kfd --device /dev/dri "${gids[@]}" \
    --network host --ipc host -e HIP_VISIBLE_DEVICES="$GPUS" -e PYTHONDONTWRITEBYTECODE=1 "${envs[@]}" \
    -v "$W:$W:ro" --entrypoint python3 "$IMAGE" -m torch.distributed.run --nproc_per_node 2 --master_port "$PORT" \
    "$W/scripts/d_aiter_ag_test.py" 2>&1 | tee "$LOG"
rc=${PIPESTATUS[0]}
docker rm -f "lyl-daag-$NAME" >/dev/null 2>&1
grep -q "^RESULT PASS" "$LOG" && exit 0
echo "d_aiter_ag_test $NAME: no RESULT PASS (docker rc $rc)" >&2
exit 1
