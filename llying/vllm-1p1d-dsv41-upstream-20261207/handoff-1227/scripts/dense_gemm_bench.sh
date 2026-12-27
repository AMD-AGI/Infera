#!/usr/bin/env bash
# Run scripts/dense_gemm_bench.py (dense MXFP8 GEMM config search, DeepSeek-V4.1-Flash P/D shapes, one GPU per process) in
# the engine image, then build + verify the aiter tuned-CSV override from the winners. Shapes are split round-robin over
# the GPUs (one container per GPU). A container that dies (e.g. a GPU memory fault from a bad kernel config) is restarted
# up to 3 times with the candidate of its last "TRY <shape> <M> <label>" line added to DGB_SKIP; finished (shape, M)
# pairs are kept in done-<gpu>.txt and skipped on restart.
#   on a node of a running job:  srun --jobid=<job> --overlap -w <node> -N1 env GPUS=0,1,2,3 \
#                                    bash /shared_nfs/liyingli/vllm-pd-dpsk/w-up/scripts/dense_gemm_bench.sh <tag> [bench args]
#   inside an sbatch job / queue entry: GPUS defaults to $ROCR_VISIBLE_DEVICES (else 0).
# Env: GPUS, SHAPES (wqa_wkv,wq_b,wo_a,wo_b,shexp_gate_up,shexp_down,engram_wkv,idx_wq_b), DOCKER_TIMEOUT (7200 s per
# container), IMAGE (env.sh). Bench args go to the .py (e.g. --side D, --ms 992,1024, --space full, --rounds 16, --router).
# Output: w/tune/dense/<tag>/{gpu<N>[.try<k>].log, winners-gpu<N>.csv, *_override.csv, emit.log, verify.log}; the SUMMARY /
# EST lines and the ENV line to put into an arm (P_ENV_X / D_ENV_X + EXTRA_MOUNTS) are printed at the end.
set -uo pipefail
W=/shared_nfs/liyingli/vllm-pd-dpsk/w-up
source "$W/scripts/env.sh"
TAG=${1:?usage: GPUS=0,1,2,3 bash scripts/dense_gemm_bench.sh <tag> [bench args...]}; shift
GPUS=${GPUS:-${ROCR_VISIBLE_DEVICES:-0}}
SHAPES=${SHAPES:-wq_b,wo_a,wo_b,wqa_wkv,shexp_gate_up,shexp_down,engram_wkv,idx_wq_b}
OUT=$W/tune/dense/$TAG
mkdir -p "$OUT"
docker image inspect "$IMAGE" > /dev/null 2>&1 || { echo "-- loading $IMAGE_TAR"; timeout 1800 docker load -i "$IMAGE_TAR" > /dev/null 2>&1; }
docker image inspect "$IMAGE" > /dev/null 2>&1 || { echo "image $IMAGE unavailable" >&2; exit 1; }
gids=(); for g in video render; do gid=$(getent group "$g" | cut -d: -f3); [ -n "$gid" ] && gids+=(--group-add "$gid"); done
IFS=, read -ra G <<< "$GPUS"
IFS=, read -ra S <<< "$SHAPES"
echo "== $(ts) dense_gemm_bench $TAG on $(hostname -s): GPUS=$GPUS SHAPES=$SHAPES args: $* -> $OUT"

drun() {  # <name> <gpu> <log> [docker -e ...] -- <py args>
    local name=$1 gpu=$2 log=$3; shift 3
    local envs=(); while [[ $# -gt 0 && $1 != -- ]]; do envs+=(-e "$1"); shift; done; shift
    timeout "${DOCKER_TIMEOUT:-7200}" docker run --rm --name "$name" --ipc=host --network=host \
        --device=/dev/kfd --device=/dev/dri "${gids[@]}" -e HIP_VISIBLE_DEVICES="$gpu" -e PYTHONDONTWRITEBYTECODE=1 \
        -e PYTHONPATH= "${envs[@]}" -v "$W/scripts:$W/scripts:ro" -v "$OUT:$OUT" -w /tmp \
        --entrypoint python3 "$IMAGE" -u "$W/scripts/dense_gemm_bench.py" "$@" > "$log" 2>&1
}

run_gpu() {  # <gpu> <comma shape list> [bench args]
    local gpu=$1 shapes=$2; shift 2
    local skip="" try log last
    for try in 0 1 2 3; do
        log=$OUT/gpu$gpu.log; ((try)) && log=$OUT/gpu$gpu.try$try.log
        drun "lyl-dgb-$TAG-g$gpu" "$gpu" "$log" "DGB_SKIP=$skip" -- \
            --shapes "$shapes" --out "$OUT" --tag "gpu$gpu" "$@"
        grep -q "^DONE" "$log" && return 0
        last=$(grep "^TRY " "$log" | tail -1 | cut -d' ' -f2-)   # "<shape> <M> <label>"
        echo "-- $(ts) gpu $gpu try $try ended without DONE (last TRY: ${last:-none})"
        [[ -z $last ]] && return 1
        read -r s m l <<< "$last"
        [[ $l == default* ]] && return 1
        skip=${skip:+$skip,}$s/$m/$l
        docker rm -f "lyl-dgb-$TAG-g$gpu" > /dev/null 2>&1
    done
    return 1
}

pids=()
for i in "${!G[@]}"; do
    sl=(); for j in "${!S[@]}"; do (( j % ${#G[@]} == i )) && sl+=("${S[j]}"); done
    ((${#sl[@]})) || continue
    shl=$(IFS=,; echo "${sl[*]}")
    echo "   gpu ${G[i]}: $shl"
    run_gpu "${G[i]}" "$shl" "$@" & pids+=($!)
done
rc=0; for p in "${pids[@]}"; do wait "$p" || rc=1; done
echo "== $(ts) bench finished rc=$rc"
grep -h "^SUMMARY\|^EST" "$OUT"/gpu*.log | sort

# Override tables from the winners (CSV-applicable rows only), then verify them through aiter's own lookup with the env set.
if ls "$OUT"/winners-*.csv > /dev/null 2>&1; then
    drun "lyl-dgb-$TAG-emit" "${G[0]}" "$OUT/emit.log" -- --emit-override "$OUT"
    cat "$OUT/emit.log"
    envs=()
    [[ -r $OUT/a8w8_blockscale_mxscale_bpreshuffle_override.csv ]] && \
        envs+=("AITER_CONFIG_GEMM_A8W8_BLOCKSCALE_MXSCALE_BPRESHUFFLE=$OUT/a8w8_blockscale_mxscale_bpreshuffle_override.csv")
    [[ -r $OUT/batched_gemm_a8w8_blockscale_mxscale_bpreshuffle_override.csv ]] && \
        envs+=("AITER_CONFIG_BATCHED_GEMM_A8W8_BLOCKSCALE_MXSCALE_BPRESHUFFLE=$OUT/batched_gemm_a8w8_blockscale_mxscale_bpreshuffle_override.csv")
    if ((${#envs[@]})); then
        drun "lyl-dgb-$TAG-verify" "${G[0]}" "$OUT/verify.log" "${envs[@]}" -- --verify-override "$OUT"
        grep "^VERIFY" "$OUT/verify.log"
    fi
else
    echo "-- no winners: the engine's tuned rows stay (nothing to override)"
fi
exit $rc
