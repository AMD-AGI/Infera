#!/usr/bin/env bash
# GPU unit test of instr/engram_xleg.py (analysis/engram-cross-leg-share.zh-CN.md §5.2): see engram_xleg_test.py.
# Run ON the node (it starts its own container, never touches wiki-replay-dsv41* containers), e.g.
#   srun --jobid=ALLOCATION_ID --overlap -w node-001 -N1 bash $W/scripts/engram_xleg_test.sh
# Env: XLEG_C_GPU (2, socket 0) XLEG_D_GPU (6, socket 1) XLEG_ROWS_SCALE (1 = the real 2 x 94.42 GiB tables)
#      XLEG_NUMA (p) XLEG_MODE (all | numa: only the NUMA placement timing) XLEG_ROCR (0; 1: numa mode with ROCR_VISIBLE_DEVICES=<gpu>) OUT (default $W/logs/xleg-test-<time>). Needs ~400 GiB of free host memory at scale 1.
set -uo pipefail
source "$(dirname "$0")/env.sh"
OUT=${OUT:-$W/logs/xleg-test-$(date -u +%m%dT%H%M)}
CTRT=wiki-replay-xleg-test-$$
mkdir -p "$OUT" && chmod 777 "$OUT"
echo "$(ts) engram_xleg test -> $OUT (container $CTRT, image $IMAGE)"
docker ps --format '{{.Names}}' | grep -q '^wiki-replay-dsv41' && echo "note: wiki-replay-dsv41* containers are running (left alone)"
gids=(); for g in video render; do gid=$(getent group "$g" | cut -d: -f3); [[ -n "$gid" ]] && gids+=(--group-add "$gid"); done
cleanup() { docker exec "$CTRT" bash -c "rm -rf /dev/shm/vpd_engram_xleg/test-*" >/dev/null 2>&1; docker rm -f "$CTRT" >/dev/null 2>&1; }
trap cleanup EXIT
docker run -d --name "$CTRT" --network=host --ipc=host --device=/dev/kfd --device=/dev/dri "${gids[@]}" \
    --cap-add=SYS_PTRACE --cap-add=IPC_LOCK --security-opt seccomp=unconfined \
    --ulimit memlock=-1:-1 --ulimit nofile=1048576:1048576 \
    -v "$W:$W" --entrypoint '' "$IMAGE" sleep infinity >/dev/null || { echo "docker run failed"; exit 1; }
docker exec -e PYTHONDONTWRITEBYTECODE=1 -e XLEG_OUT="$OUT" -e XLEG_INSTR="$W/instr" \
    -e XLEG_C_GPU="${XLEG_C_GPU:-2}" -e XLEG_D_GPU="${XLEG_D_GPU:-6}" -e XLEG_ROWS_SCALE="${XLEG_ROWS_SCALE:-1}" \
    -e XLEG_NUMA="${XLEG_NUMA:-p}" -e XLEG_MODE="${XLEG_MODE:-all}" -e XLEG_ROCR="${XLEG_ROCR:-0}" "$CTRT" python3 "$W/scripts/engram_xleg_test.py" driver "$OUT" 2>&1 | tee "$OUT/driver.log"
rc=${PIPESTATUS[0]}
echo "$(ts) rc=$rc"
exit "$rc"
