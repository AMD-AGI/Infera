#!/usr/bin/env bash
# Run scripts/d_a4w4_dispatch_test.py (instr/d_a4w4_dispatch.py: decode MoE on aiter's a4w4 experts with a capture-safe
# MXFP4 all-gather passthrough, vs today's a8w4 + d_fp8_dispatch; plus the a4w4 tuned-row sweep per decode M) on two GPUs
# of this node inside the engine image (2 ranks = decode DP2, torchrun, random weights of the decode MoE shape).
# Prints "RESULT PASS|FAIL" last; log also in logs/d-a4w4-dispatch-test/<name>.log. Takes ~10-30 min (FlyDSL JIT per row).
#   GPUS=<a>,<b> bash scripts/d_a4w4_dispatch_test.sh <name> [VAR=value ...]
#   (on a job node: srun --jobid=<job> --overlap -w <node> -N1 env GPUS=6,7 bash scripts/d_a4w4_dispatch_test.sh <name>)
# VAR=value pairs go into the container: MS (1024,1536,2048,2070,2304,2560,3072), MS_NUM, SMALL (2,6,48,256,512),
# LAYERS (10), TIME_REPLAYS (30), REPLAYS (20), SWEEP (1), SWEEP_F16IN (0), ROW_TOL (0.02), QUANT (triton|hip),
# VPD_D_A4W4_MIN_TOKENS (513), AITER_CONFIG_FMOE=$W/tune/dmoe/map4096to2048/tuned_fmoe.csv (k33's a8w4 baseline rows).
# Only $W is mounted (read-only).
set -uo pipefail
W=/shared_nfs/liyingli/vllm-pd-dpsk/w-up
NAME=${1:?usage: GPUS=<a>,<b> bash scripts/d_a4w4_dispatch_test.sh <name> [VAR=value ...]}; shift
GPUS=${GPUS:?set GPUS=<a>,<b> (two HIP indices 0-7)}
[[ $GPUS =~ ^[0-7],[0-7]$ && ${GPUS%,*} != "${GPUS#*,}" ]] || { echo "GPUS=$GPUS: need two distinct indices 0-7, e.g. GPUS=6,7" >&2; exit 2; }
_img=${IMAGE:-}
source "$W/scripts/env.sh"  # IMAGE (the engine image); an IMAGE from the caller wins
IMAGE=${_img:-$IMAGE}
envs=(); for kv in "$@"; do [[ $kv == *=* ]] || { echo "bad VAR=value: $kv" >&2; exit 2; }; envs+=(-e "$kv"); done
gids=(); for g in video render; do gid=$(getent group "$g" | cut -d: -f3); [ -n "$gid" ] && gids+=(--group-add "$gid"); done
LOG=$W/logs/d-a4w4-dispatch-test/$NAME.log
mkdir -p "$(dirname "$LOG")"
PORT=$((29500 + RANDOM % 1000))
echo "d_a4w4_dispatch_test $NAME: GPUS=$GPUS image $IMAGE port $PORT env ${*:-none} -> $LOG"
timeout 3000 docker run --rm --name "lyl-da4-$NAME" --device /dev/kfd --device /dev/dri "${gids[@]}" \
    --network host --ipc host -e HIP_VISIBLE_DEVICES="$GPUS" -e PYTHONDONTWRITEBYTECODE=1 "${envs[@]}" \
    -v "$W:$W:ro" --entrypoint python3 "$IMAGE" -m torch.distributed.run --nproc_per_node 2 --master_port "$PORT" \
    "$W/scripts/d_a4w4_dispatch_test.py" 2>&1 | tee "$LOG"
rc=${PIPESTATUS[0]}
docker rm -f "lyl-da4-$NAME" >/dev/null 2>&1
grep -q "^RESULT PASS" "$LOG" && exit 0
echo "d_a4w4_dispatch_test $NAME: no RESULT PASS (docker rc $rc)" >&2
exit 1
