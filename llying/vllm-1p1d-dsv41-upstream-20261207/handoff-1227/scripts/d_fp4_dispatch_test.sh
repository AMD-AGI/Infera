#!/usr/bin/env bash
# Run scripts/d_fp4_dispatch_test.py (instr/d_fp4_dispatch.py: decode MoE dispatch as an MXFP4 all-gather expanded to
# MXFP8 for the a8w4 experts, vs d_fp8_dispatch and option B a4w4, eager + CUDA graphs) on two GPUs of this node inside
# the engine image (2 ranks = decode DP2, torchrun, random weights of the decode MoE shape, ~12 GB per GPU).
# Prints "RESULT PASS|FAIL" last; log also in logs/d-fp4-dispatch-test/<name>.log.
#   GPUS=<a>,<b> bash scripts/d_fp4_dispatch_test.sh <name> [VAR=value ...]
#   (on a job node: srun --jobid=<job> --overlap -w <node> -N1 env GPUS=6,7 bash scripts/d_fp4_dispatch_test.sh <name>)
# VAR=value pairs go into the container: MS (1024,2048,2560 gathered tokens), LAYERS (10), TIME_REPLAYS (50),
# REPLAYS (30), OPT_B (1), REF (1), QUANTS (triton,hip), VPD_D_FP4_DISPATCH_MIN_TOKENS (256), AITER_* knobs.
# Only $W is mounted (read-only).
set -uo pipefail
W=/shared_nfs/liyingli/vllm-pd-dpsk/w-up
NAME=${1:?usage: GPUS=<a>,<b> bash scripts/d_fp4_dispatch_test.sh <name> [VAR=value ...]}; shift
GPUS=${GPUS:?set GPUS=<a>,<b> (two HIP indices 0-7)}
[[ $GPUS =~ ^[0-7],[0-7]$ && ${GPUS%,*} != "${GPUS#*,}" ]] || { echo "GPUS=$GPUS: need two distinct indices 0-7, e.g. GPUS=6,7" >&2; exit 2; }
_img=${IMAGE:-}
source "$W/scripts/env.sh"  # IMAGE (the engine image); an IMAGE from the caller wins
IMAGE=${_img:-$IMAGE}
envs=(); for kv in "$@"; do [[ $kv == *=* ]] || { echo "bad VAR=value: $kv" >&2; exit 2; }; envs+=(-e "$kv"); done
gids=(); for g in video render; do gid=$(getent group "$g" | cut -d: -f3); [ -n "$gid" ] && gids+=(--group-add "$gid"); done
LOG=$W/logs/d-fp4-dispatch-test/$NAME.log
mkdir -p "$(dirname "$LOG")"
PORT=$((29500 + RANDOM % 1000))
echo "d_fp4_dispatch_test $NAME: GPUS=$GPUS image $IMAGE port $PORT env ${*:-none} -> $LOG"
timeout 1800 docker run --rm --name "lyl-d4d-$NAME" --device /dev/kfd --device /dev/dri "${gids[@]}" \
    --network host --ipc host -e HIP_VISIBLE_DEVICES="$GPUS" -e PYTHONDONTWRITEBYTECODE=1 "${envs[@]}" \
    -v "$W:$W:ro" --entrypoint python3 "$IMAGE" -m torch.distributed.run --nproc_per_node 2 --master_port "$PORT" \
    "$W/scripts/d_fp4_dispatch_test.py" 2>&1 | tee "$LOG"
rc=${PIPESTATUS[0]}
docker rm -f "lyl-d4d-$NAME" >/dev/null 2>&1
grep -q "^RESULT PASS" "$LOG" && exit 0
echo "d_fp4_dispatch_test $NAME: no RESULT PASS (docker rc $rc)" >&2
exit 1
