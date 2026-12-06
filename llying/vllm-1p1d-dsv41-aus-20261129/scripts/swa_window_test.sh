#!/usr/bin/env bash
# Run an option-B (instr/umbp_swa_window.py) test in the engine image on one HIP GPU (GPU=2 or 3 only; 0,1,4,5 belong
# to live rounds), as container lyl-swa-test-<name>. Mounts: $W read-only, scratch dir (SCRATCH, default
# <round dir>/scratch/swa-test) read-write; no network; no model weights.
#   srun --jobid=<job> --overlap -w <node> -N1 bash scripts/swa_window_test.sh <name> <test.py> [VAR=value ...]
# Log: logs/swa-window/<name>.log. VAR=value pairs go into the container.
# MOUNT_MODEL=1 adds the model read-only (T6 only) and MEM (default 48g) sets the container memory limit; T6 needs
# MEM=300g (Engram tables in host memory): run it only on a node without a live round.
W=/perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w
SCRATCH=${SCRATCH:-/perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/scratch/swa-test}
NAME=${1:?name}; TEST=${2:?test.py}; shift 2
GPU=${GPU:-2}
case "$GPU" in 2|3) ;; *) echo "GPU must be 2 or 3"; exit 2;; esac
IMAGE=${IMAGE:-infera-vllm-dsv41:054985cc1e03-nightly-9c1d45c2}
envs=(); for kv in "$@"; do envs+=(-e "$kv"); done
gids=(); for g in video render; do gid=$(getent group "$g" | cut -d: -f3); [ -n "$gid" ] && gids+=(--group-add "$gid"); done
model=(); [ "${MOUNT_MODEL:-0}" = 1 ] && model=(-v /perf_apps/data/models/DeepSeek-V4.1-Flash:/perf_apps/data/models/DeepSeek-V4.1-Flash:ro)
mkdir -p "$W/logs/swa-window" "$SCRATCH"
timeout ${TIMEOUT:-1500} docker run --rm --name "lyl-swa-test-$NAME" --device /dev/kfd --device /dev/dri "${gids[@]}" \
    --network none --memory "${MEM:-48g}" --shm-size 16g -e HIP_VISIBLE_DEVICES="$GPU" -e PYTHONPATH= -e PYTHONDONTWRITEBYTECODE=1 \
    -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -e VPD_SCRATCH="$SCRATCH" -e VPD_W="$W" "${envs[@]}" \
    -v "$W:$W:ro" -v "$SCRATCH:$SCRATCH" "${model[@]}" -w /tmp \
    --entrypoint python3 "$IMAGE" -u "$W/scripts/$TEST" 2>&1 | tee "$W/logs/swa-window/$NAME.log"
rc=${PIPESTATUS[0]}; docker rm -f "lyl-swa-test-$NAME" >/dev/null 2>&1; exit $rc
