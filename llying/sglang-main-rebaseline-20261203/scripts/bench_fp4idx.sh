#!/usr/bin/env bash
# Queue entry: 1-GPU FP4 vs FP8 indexer sanity / micro-bench (scripts/bench_fp4idx.py) on the B0 image, with the
# decode role's mounts of config/B0bestixpggdf-fp4idx.env (patches-fp4idx and everything under it).
#   bench_fp4idx.sh NAME [ARGS...]
set -uo pipefail
W=/home/liyingli/bench_agentx/sglang-main-20261203
name=${1:?name}; shift
O=$W/results/$name; mkdir -p "$O"
read -r IMAGE IMAGE_TAR < "$W/image/image-main.txt"
CTR=lyl-fp4idx-bench
say() { echo "$(date -u +%FT%TZ) [$name] $*" | tee -a "$W/results/summary.txt" >> "$O/summary.txt"; }
say "start on $(hostname -s), image $IMAGE"
docker image inspect "$IMAGE" > /dev/null 2>&1 || docker load -i "$IMAGE_TAR" > /dev/null 2>&1 || { say "image load failed"; exit 1; }
docker rm -f "$CTR" > /dev/null 2>&1
mounts=$(source "$W/config/B0bestixpggdf-fp4idx.env" > /dev/null 2>&1; echo "$DECODE_MOUNT_EXTRA")
margs=(); for m in $mounts; do margs+=(-v "$m"); done
timeout 1500 docker run --rm --name "$CTR" --network host --ipc host \
    --device /dev/kfd --device /dev/dri --group-add video --group-add render \
    --security-opt seccomp=unconfined -e HIP_VISIBLE_DEVICES=0 "${margs[@]}" \
    -v "$W/scripts/bench_fp4idx.py:/bench_fp4idx.py:ro" \
    --entrypoint python3 "$IMAGE" /bench_fp4idx.py "$@" > "$O/bench.txt" 2>&1
rc=$?
tail -n 40 "$O/bench.txt" | while read -r l; do say "$l"; done
say "end rc=$rc"
exit $rc
