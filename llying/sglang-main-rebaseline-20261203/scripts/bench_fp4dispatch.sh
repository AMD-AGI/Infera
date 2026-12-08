#!/usr/bin/env bash
# Queue entry: 4-GPU bench of one GLM-5.2 MoE layer's DP gather + MoE + combine, bf16 gather vs the packed MXFP4
# gather of patches-fp4dispatch (scripts/bench_fp4dispatch.py), on the B0 image with the decode role's mounts of
# config/B0bestixpggdf-fp4idx-tk-fp4d.env. Runs the CPU unit test first.
#   bench_fp4dispatch.sh NAME [ARGS...]      e.g. bench_fp4dispatch.sh fp4d-bench --tokens 16,56,64
set -uo pipefail
W=/home/liyingli/bench_agentx/sglang-main-20261203
name=${1:?name}; shift
O=$W/results/$name; mkdir -p "$O"
read -r IMAGE IMAGE_TAR < "$W/image/image-main.txt"
CTR=lyl-fp4d-bench
say() { echo "$(date -u +%FT%TZ) [$name] $*" | tee -a "$W/results/summary.txt" >> "$O/summary.txt"; }
say "start on $(hostname -s), image $IMAGE"
(cd "$W/patches-fp4dispatch" && python3 -I tests/test_fp4dispatch_cpu.py) > "$O/cpu_test.txt" 2>&1 \
    || { say "CPU unit test failed"; tail -n 20 "$O/cpu_test.txt" | while read -r l; do say "$l"; done; exit 1; }
docker image inspect "$IMAGE" > /dev/null 2>&1 || docker load -i "$IMAGE_TAR" > /dev/null 2>&1 || { say "image load failed"; exit 1; }
docker rm -f "$CTR" > /dev/null 2>&1
mounts=$(source "$W/config/B0bestixpggdf-fp4idx-tk-fp4d.env" > /dev/null 2>&1; echo "$DECODE_MOUNT_EXTRA")
margs=(); for m in $mounts; do margs+=(-v "$m"); done
timeout 2400 docker run --rm --name "$CTR" --network host --ipc host --shm-size 16g \
    --device /dev/kfd --device /dev/dri --group-add video --group-add render \
    --security-opt seccomp=unconfined -e HIP_VISIBLE_DEVICES=0,1,2,3 "${margs[@]}" \
    -v "$W/scripts/bench_fp4dispatch.py:/bench_fp4dispatch.py:ro" \
    -v "$W/patches-fp4dispatch/srt/models/deepseek_common/amd/routed_mxfp4_gather.py:/fp4d/routed_mxfp4_gather.py:ro" \
    --entrypoint python3 "$IMAGE" /bench_fp4dispatch.py --module /fp4d/routed_mxfp4_gather.py "$@" > "$O/bench.txt" 2>&1
rc=$?
grep -v "^\[aiter\]" "$O/bench.txt" | tail -n 40 | while read -r l; do say "$l"; done
say "end rc=$rc"
exit $rc
