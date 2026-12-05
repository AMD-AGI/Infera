#!/usr/bin/env bash
# Queue entry: 1-GPU micro-bench of the dense online FP8 patch (patches-dfp8/quark.py) on the B0 image.
#   bench_dense_fp8.sh NAME [M ...]
set -uo pipefail
W=/home/liyingli/bench_agentx/sglang-main-20261203
name=${1:?name}; shift
O=$W/results/$name; mkdir -p "$O"
read -r IMAGE IMAGE_TAR < "$W/image/image-main.txt"
CTR=lyl-dfp8-bench
say() { echo "$(date -u +%FT%TZ) [$name] $*" | tee -a "$W/results/summary.txt" >> "$O/summary.txt"; }
say "start on $(hostname -s), image $IMAGE"
docker image inspect "$IMAGE" > /dev/null 2>&1 || docker load -i "$IMAGE_TAR" > /dev/null 2>&1 || { say "image load failed"; exit 1; }
docker rm -f "$CTR" > /dev/null 2>&1
S=/sgl-workspace/sglang/python/sglang
timeout 1200 docker run --rm --name "$CTR" --network host --ipc host \
    --device /dev/kfd --device /dev/dri --group-add video --group-add render \
    --security-opt seccomp=unconfined -e HIP_VISIBLE_DEVICES=0 \
    -v "$W/patches-dfp8/quark.py:$S/srt/layers/quantization/quark/quark.py:ro" \
    -v "$W/scripts/bench_dense_fp8.py:/bench_dense_fp8.py:ro" \
    --entrypoint python3 "$IMAGE" /bench_dense_fp8.py "$@" > "$O/bench.txt" 2>&1
rc=$?
grep -E "^(device|shape|fused|q_b|o_proj|mlp|per decode)" "$O/bench.txt" | while read -r l; do say "$l"; done
((rc == 0)) || { say "failed rc=$rc: $(tail -3 "$O/bench.txt" | tr '\n' ' ')"; exit $rc; }
say "end"
