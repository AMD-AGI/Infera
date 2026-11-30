#!/usr/bin/env bash
# Run scripts/${SCRIPT:-gemm2_variant_bench.py} in the engine image on one GPU (6 or 7 only) of the held AUS node.
#   srun --jobid=37064 --overlap -w smci355-ccs-aus-n10-29 -N1 bash scripts/gemm2_variant_bench.sh <gpu> <tag> [bench args...]
W=/perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w
GPU=$1; TAG=$2; shift 2
case "$GPU" in 6|7) ;; *) echo "GPU must be 6 or 7"; exit 2;; esac
IMAGE=infera-vllm-dsv41:054985cc1e03-nightly-9c1d45c2
gids=(); for g in video render; do gid=$(getent group "$g" | cut -d: -f3); [ -n "$gid" ] && gids+=(--group-add "$gid"); done
mkdir -p "$W/logs/gemm2-variants"
timeout 870 docker run --rm --name "lyl-g2t-$TAG" --ipc=host --network=host --device=/dev/kfd --device=/dev/dri "${gids[@]}" \
    -e HIP_VISIBLE_DEVICES="$GPU" -e PYTHONPATH= -e SKEW="${SKEW:-0.6}" -e TOKENS="${TOKENS:-32768,20000,16384,12000}" -e VARIANT="${VARIANT:-1}" \
    -v "$W/scripts:$W/scripts:ro" -v "$W/instr:$W/instr:ro" -w /tmp \
    --entrypoint python3 "$IMAGE" -u "$W/scripts/${SCRIPT:-gemm2_variant_bench.py}" "$@" 2>&1 | tee "$W/logs/gemm2-variants/$TAG.log"
