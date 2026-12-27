#!/usr/bin/env bash
# Run scripts/d_moe_overlap_test.py (instr/d_moe_overlap.py: decode MoE FP8 combine overlapped with GEMM2 split by output
# columns, on top of k39's d_a4w4_dispatch + a4w4 experts + fp8_combine_g) on two GPUs of this node inside the engine
# image (2 ranks = decode DP2, torchrun, random a4w4 weights of the decode MoE shape). Checks layout / numerics / graph
# replay, then times the whole MoE layer (dispatch + experts + combine) stock vs overlap vs split-only in CUDA graphs.
# Prints "RESULT PASS|FAIL" last (correctness) and "RESULT timing ..." / "RESULT saved us/layer ..." lines; log also in
# logs/d-moe-overlap-test/<name>.log. Takes ~10-20 min.
#   GPUS=<a>,<b> bash scripts/d_moe_overlap_test.sh <name> [VAR=value ...]
#   (on a job node: srun --jobid=<job> --overlap -w <node> -N1 env GPUS=6,7 bash scripts/d_moe_overlap_test.sh <name>)
# VAR=value pairs go into the container: MS (1024,1536,2048,2560), LAYERS (12), TIME_REPLAYS (30), ROUNDS (3), REPLAYS (10),
# SHEXP (1), TOL (2e-3), TARGET_US (40), QUANT (triton|hip), VPD_D_MOE_OVERLAP_K (2), VPD_D_MOE_OVERLAP_MIN_TOKENS
# (1024), VPD_D_MOE_OVERLAP_KICK (1), VPD_D_MOE_OVERLAP_PRIO (hi|normal), AITER_CONFIG_FMOE (default k39's
# $W/tune/dmoe/a4map4096to2048s/tuned_fmoe.csv), DEBUG_HIP_GRAPH_CLASSIC_PATH=1 (classic graph executor).
# Only $W is mounted (read-only).
set -uo pipefail
W=/shared_nfs/liyingli/vllm-pd-dpsk/w-up
NAME=${1:?usage: GPUS=<a>,<b> bash scripts/d_moe_overlap_test.sh <name> [VAR=value ...]}; shift
GPUS=${GPUS:?set GPUS=<a>,<b> (two HIP indices 0-7)}
[[ $GPUS =~ ^[0-7],[0-7]$ && ${GPUS%,*} != "${GPUS#*,}" ]] || { echo "GPUS=$GPUS: need two distinct indices 0-7, e.g. GPUS=6,7" >&2; exit 2; }
_img=${IMAGE:-}
source "$W/scripts/env.sh"  # IMAGE (the engine image); an IMAGE from the caller wins
IMAGE=${_img:-$IMAGE}
envs=(); for kv in "$@"; do [[ $kv == *=* ]] || { echo "bad VAR=value: $kv" >&2; exit 2; }; envs+=(-e "$kv"); done
gids=(); for g in video render; do gid=$(getent group "$g" | cut -d: -f3); [ -n "$gid" ] && gids+=(--group-add "$gid"); done
LOG=$W/logs/d-moe-overlap-test/$NAME.log
mkdir -p "$(dirname "$LOG")"
PORT=$((29500 + RANDOM % 1000))
echo "d_moe_overlap_test $NAME: GPUS=$GPUS image $IMAGE port $PORT env ${*:-none} -> $LOG"
timeout 3000 docker run --rm --name "lyl-dmot-$NAME" --device /dev/kfd --device /dev/dri "${gids[@]}" \
    --network host --ipc host -e HIP_VISIBLE_DEVICES="$GPUS" -e PYTHONDONTWRITEBYTECODE=1 "${envs[@]}" \
    -v "$W:$W:ro" --entrypoint python3 "$IMAGE" -m torch.distributed.run --nproc_per_node 2 --master_port "$PORT" \
    "$W/scripts/d_moe_overlap_test.py" 2>&1 | tee "$LOG"
rc=${PIPESTATUS[0]}
docker rm -f "lyl-dmot-$NAME" >/dev/null 2>&1
grep -q "^RESULT PASS" "$LOG" && exit 0
echo "d_moe_overlap_test $NAME: no RESULT PASS (docker rc $rc)" >&2
exit 1
