#!/usr/bin/env bash
# Queue entry: 1-GPU FP4 prefill indexer logits bench, patches-fp4idx-tk (old) vs patches-fp4idx-tk2 (new) (scripts/bench_fp4_prefill_logits.py) on the B0 image,
# with the prefill role's mounts and SGLANG_* env of config/B0bestixpggdf-fp4idx-tk2.env; patches-fp4idx-tk/fp4_index_hip.py is mounted apart as the old path.
#   bench_fp4_prefill_logits.sh NAME [ARGS...]
set -uo pipefail
W=/home/liyingli/bench_agentx/sglang-main-20261203
name=${1:?name}; shift
O=$W/results/$name; mkdir -p "$O"
read -r IMAGE IMAGE_TAR < "$W/image/image-main.txt"
CTR=lyl-fp4logits-bench
say() { echo "$(date -u +%FT%TZ) [$name] $*" | tee -a "$W/results/summary.txt" >> "$O/summary.txt"; }
say "start on $(hostname -s), image $IMAGE"
docker image inspect "$IMAGE" > /dev/null 2>&1 || docker load -i "$IMAGE_TAR" > /dev/null 2>&1 || { say "image load failed"; exit 1; }
docker rm -f "$CTR" > /dev/null 2>&1
mounts=$(source "$W/config/B0bestixpggdf-fp4idx-tk2.env" > /dev/null 2>&1; echo "$PREFILL_MOUNT_EXTRA")
envs=$(source "$W/config/B0bestixpggdf-fp4idx-tk2.env" > /dev/null 2>&1; echo "$PREFILL_ENV_EXTRA")
margs=(); for m in $mounts; do margs+=(-v "$m"); done
eargs=(); for e in $envs; do [[ "$e" == SGLANG_* ]] && eargs+=(-e "$e"); done
timeout 1800 docker run --rm --name "$CTR" --network host --ipc host \
    --device /dev/kfd --device /dev/dri --group-add video --group-add render \
    --security-opt seccomp=unconfined -e HIP_VISIBLE_DEVICES=0 "${eargs[@]}" "${margs[@]}" \
    -v "$W/scripts/bench_fp4idx.py:/fp4bench/bench_fp4idx.py:ro" \
    -v "$W/scripts/bench_fp4_prefill_logits.py:/fp4bench/bench_fp4_prefill_logits.py:ro" \
    -v "$W/patches-fp4idx-tk/kernels/ops/attention/dsa/fp4_index_hip.py:/fp4bench/old/fp4_index_hip.py:ro" \
    --entrypoint python3 "$IMAGE" /fp4bench/bench_fp4_prefill_logits.py "$@" > "$O/bench.txt" 2>&1
rc=$?
tail -n 40 "$O/bench.txt" | while read -r l; do say "$l"; done
say "end rc=$rc"
exit $rc
