#!/usr/bin/env bash
# Run scripts/d_moe_variant_bench.py (decode MoE GEMM1/GEMM2 aiter variant search, single GPU per process) in the engine
# image on the GPUs in GPUS. The token list is split round-robin over the GPUs (one container per GPU; every variant of
# one M runs on the same GPU). A process that dies (e.g. a GPU memory fault from an unsupported variant) is restarted up
# to 3 times with the variant named by its last "TRY <M> <id>" line added to DMV_SKIP and the finished Ms removed.
#   on a node of a running job:  srun --jobid=<job> --overlap -w <node> -N1 env GPUS=0,1,2,3 \
#                                    bash /shared_nfs/liyingli/vllm-pd-dpsk/w-up/scripts/d_moe_variant_bench.sh <tag> [bench args]
#   inside an sbatch job: GPUS defaults to $ROCR_VISIBLE_DEVICES (else 0).
# Env: GPUS, TOKENS (1024,1536,2048,2560,3072), DOCKER_TIMEOUT (3600 s per container), IMAGE. Bench args go to the .py
# (e.g. --skew 0, --kinds g2, --variants ..., --reps 30). Logs: w/logs/d-moe-variants/<tag>/gpu<N>[.try<k>].log;
# the SUMMARY lines of all GPUs are printed at the end.
set -uo pipefail
W=/shared_nfs/liyingli/vllm-pd-dpsk/w-up
source "$W/scripts/env.sh"
TAG=${1:?usage: GPUS=0,1,2,3 bash scripts/d_moe_variant_bench.sh <tag> [bench args...]}; shift
GPUS=${GPUS:-${ROCR_VISIBLE_DEVICES:-0}}
TOKENS=${TOKENS:-1024,1536,2048,2560,3072}
LOGD=$W/logs/d-moe-variants/$TAG
mkdir -p "$LOGD"
docker image inspect "$IMAGE" > /dev/null 2>&1 || { echo "-- loading $IMAGE_TAR"; timeout 1800 docker load -i "$IMAGE_TAR" > /dev/null 2>&1; }
docker image inspect "$IMAGE" > /dev/null 2>&1 || { echo "image $IMAGE unavailable" >&2; exit 1; }
gids=(); for g in video render; do gid=$(getent group "$g" | cut -d: -f3); [ -n "$gid" ] && gids+=(--group-add "$gid"); done
IFS=, read -ra G <<< "$GPUS"
IFS=, read -ra T <<< "$TOKENS"
echo "== $(ts) d_moe_variant_bench $TAG on $(hostname -s): GPUS=$GPUS TOKENS=$TOKENS args: $* -> $LOGD"

run_gpu() {  # <gpu> <comma token list> [bench args]
    local gpu=$1 toks=$2; shift 2
    local skip="" try log last done_ms left
    for try in 0 1 2 3; do
        log=$LOGD/gpu$gpu.log; ((try)) && log=$LOGD/gpu$gpu.try$try.log
        timeout "${DOCKER_TIMEOUT:-3600}" docker run --rm --name "lyl-dmv-$TAG-g$gpu" --ipc=host --network=host \
            --device=/dev/kfd --device=/dev/dri "${gids[@]}" -e HIP_VISIBLE_DEVICES="$gpu" -e PYTHONDONTWRITEBYTECODE=1 \
            -e PYTHONPATH= -e DMV_SKIP="$skip" -v "$W/scripts:$W/scripts:ro" -v "$W/instr:$W/instr:ro" -w /tmp \
            --entrypoint python3 "$IMAGE" -u "$W/scripts/d_moe_variant_bench.py" --tokens "$toks" "$@" > "$log" 2>&1
        grep -q "^DONE" "$log" && return 0
        last=$(grep "^TRY " "$log" | tail -1 | awk '{print $3}')
        done_ms=$(grep -o "^SUMMARY M=[0-9]*" "$log" | cut -d= -f2 | paste -sd' ')
        left=$(tr , '\n' <<< "$toks" | grep -vxF -f <(tr ' ' '\n' <<< "${done_ms:-none}") | paste -sd,)
        echo "-- $(ts) gpu $gpu try $try ended without DONE (last TRY: ${last:-none}; finished M: ${done_ms:-none})"
        [[ -z $left ]] && return 0
        [[ -z $last || $last == default ]] && return 1
        skip=${skip:+$skip,}$last; toks=$left
        docker rm -f "lyl-dmv-$TAG-g$gpu" > /dev/null 2>&1
    done
    return 1
}

pids=()
for i in "${!G[@]}"; do
    toks=(); for j in "${!T[@]}"; do (( j % ${#G[@]} == i )) && toks+=("${T[j]}"); done
    ((${#toks[@]})) || continue
    tl=$(IFS=,; echo "${toks[*]}")
    echo "   gpu ${G[i]}: M=$tl"
    run_gpu "${G[i]}" "$tl" "$@" & pids+=($!)
done
rc=0; for p in "${pids[@]}"; do wait "$p" || rc=1; done
echo "== $(ts) finished rc=$rc"
grep -h "^SUMMARY" "$LOGD"/gpu*.log | sort -t= -k2 -n
exit $rc
