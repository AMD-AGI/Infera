#!/usr/bin/env bash
# Cross-model validation of an upstream vLLM PR on DeepSeek-V3-0324 (FP8, needs all 8 GPUs): the ROCm nightly
# c0e35334 vs the same image with the PR's files (its commits cherry-picked onto c0e35334) bind-mounted, one arm after
# the other on the same node, in ARMS order. Layouts from the vLLM recipes (recipes.vllm.ai/deepseek-ai/DeepSeek-V3-0324):
#   MODE=dpa: "8xMI355X (DPA+TP)" -- --data-parallel-size 8 --tensor-parallel-size 1 (MoE dispatch on the DP group: AITER AG/RS, vllm#71125)
#   MODE=ep:  DP8 + --enable-expert-parallel with VLLM_ROCM_USE_AITER_FUSION_SHARED_EXPERTS=1 (the MI355X recipe's fused shared experts;
#             AG/RS dispatch on the EP group, vllm#69616)
# The engine's own DP load balancing replaces the recipe's vllm-router (requests go straight to the engine, as in vllm#48247).
#   PR=<worktree> MODE=dpa|ep ARMS="main pr pr main" STEPS="smoke gsm8k bench" OUT=<dir> v3_seq.sh
set -uo pipefail
D=$(cd "$(dirname "$0")" && pwd)
W=/perf_apps/liyingli/bench_agentx/vllm-p4d4-aus-20261127
PR=${PR:?PR worktree}
BASE=c0e35334b8c4c904f45bd41eea3035a6634377d4
IMAGE=vllm/vllm-openai-rocm:nightly-$BASE
MODEL=/perf_apps/data/models/DeepSeek-V3-0324
SERVED=dsv3
MODE=${MODE:?dpa|ep}
ARMS=${ARMS:-main pr}
STEPS=${STEPS:-smoke gsm8k bench}
PORT=28701
O=${OUT:?OUT}
mkdir -p "$O"; chmod 777 "$O"
log() { echo "$(date -u +%FT%TZ) $(hostname -s): $*" | tee -a "$O/summary.txt"; }
trap 'docker rm -f v3-eng v3-gsm8k > /dev/null 2>&1' EXIT
trap 'exit 143' TERM INT
log "mode=$MODE arms=[$ARMS] steps=[$STEPS]; PR $(basename "$PR") $(git -C "$PR" -c gc.auto=0 rev-parse --short HEAD) on $IMAGE"
left=$(docker ps -q); [[ -n "$left" ]] && { log "removing leftover containers: $(docker ps --format '{{.Names}}' | tr '\n' ' ')"; docker rm -f $left > /dev/null 2>&1; }
. "$W/site/env.sh"
SERVED=dsv3   # after env.sh, which sets its own
pull_image "$IMAGE" > "$O/pull.log" 2>&1 || { log "pull failed"; exit 1; }
SP=$(docker run --rm --entrypoint python3 "$IMAGE" -c 'import os, vllm; print(os.path.dirname(os.path.dirname(vllm.__file__)))')
OVERLAY=()
while read -r f; do
    a=$(docker run --rm --entrypoint md5sum "$IMAGE" "$SP/$f" | cut -d' ' -f1)
    b=$(git -C "$PR" -c gc.auto=0 show "$BASE:$f" | md5sum | cut -d' ' -f1)
    [[ "$a" == "$b" ]] || { log "image $f differs from $BASE"; exit 1; }
    OVERLAY+=(-v "$PR/$f:$SP/$f:ro")
done < <(git -C "$PR" -c gc.auto=0 diff --name-only "$BASE" HEAD -- vllm)
log "overlay: $(( ${#OVERLAY[@]} / 2 )) files (image copies match $BASE)"
gids=(); for g in video render; do gid=$(getent group "$g" | cut -d: -f3 || true); [[ -n "$gid" ]] && gids+=(--group-add "$gid"); done
env_extra=(); par=(--data-parallel-size 8 --tensor-parallel-size 1)
[[ $MODE == ep ]] && { par+=(--enable-expert-parallel); env_extra=(-e VLLM_ROCM_USE_AITER_FUSION_SHARED_EXPERTS=1); }

up() {   # up ARM TAG
    local m=(); [[ $1 == pr ]] && m=("${OVERLAY[@]}")
    docker rm -f v3-eng > /dev/null 2>&1
    docker run -d --name v3-eng --network host --ipc host --shm-size 32g \
        --device /dev/kfd --device /dev/dri "${gids[@]}" --cap-add SYS_PTRACE --security-opt seccomp=unconfined \
        --ulimit memlock=-1:-1 --ulimit nofile=65536:65536 -v "$MODEL:$MODEL:ro" -v v3-cache:/root/.cache "${m[@]}" \
        -e VLLM_ROCM_USE_AITER=1 -e VLLM_ENGINE_READY_TIMEOUT_S=1800 "${env_extra[@]}" \
        --entrypoint vllm "$IMAGE" serve "$MODEL" --served-model-name "$SERVED" --trust-remote-code --host 0.0.0.0 \
        --port $PORT "${par[@]}" --max-model-len 16384 --gpu-memory-utilization 0.8 > /dev/null || return 1
    nohup docker logs -f v3-eng > "$O/$2.log" 2>&1 &
    local t0; t0=$(date +%s)
    until curl -sf -m 5 "http://127.0.0.1:$PORT/v1/models" > /dev/null; do
        [[ "$(docker inspect -f '{{.State.Running}}' v3-eng 2>/dev/null)" == true ]] || { log "$2 engine stopped"; tail -40 "$O/$2.log" >> "$O/summary.txt"; return 1; }
        (( $(date +%s) - t0 > 3600 )) && { log "$2 not ready"; return 1; }
        sleep 15
    done
    log "$2 up after $(( $(date +%s) - t0 )) s; AITER AG/RS lines: $(grep -a -c 'Using AITER custom AG/RS' "$O/$2.log"); $(grep -a -o -m1 'Using [A-Za-z]*All2AllManager' "$O/$2.log"); fused shared experts: $(grep -a -c -i 'fused shared expert\|fusion_shared\|shared experts fused' "$O/$2.log") lines"
}
down() {
    local i
    docker logs v3-eng 2>&1 | gzip > "$O/$1.full.log.gz"; docker rm -f v3-eng > /dev/null 2>&1
    for i in $(seq 90); do busy=$(for f in /sys/class/drm/card*/device/mem_info_vram_used; do echo $(( $(cat "$f") >> 30 )); done | awk '$1 > 4' | wc -l); (( busy == 0 )) && return; sleep 10; done
}

declare -A done_once
i=0
for arm in $ARMS; do
    i=$((i+1)); tag="$i-$arm"
    up "$arm" "$tag" || { down "$tag"; continue; }
    for step in $STEPS; do case $step in
    smoke)
        PREFILL_NUM_WORKERS=0 LONG_PREFIX_REPEATS=1200 timeout 900 python3 "$D/smoke.py" "http://127.0.0.1:$PORT" "$SERVED" "$O/$tag-smoke" > "$O/$tag-smoke.out" 2>&1
        log "$tag smoke: $(grep -c '"passed": true' "$O/$tag-smoke.out") / $(grep -c '"passed"' "$O/$tag-smoke.out")" ;;
    gsm8k)
        [[ -n "${done_once[$arm]:-}" ]] && continue
        g=$O/$tag-gsm8k; mkdir -p $g; chmod 777 $g
        timeout ${GSM8K_TIMEOUT:-3600} docker run --rm --name v3-gsm8k --network host -v "$g:/out" -v "$MODEL:$MODEL:ro" -v xm-pip:/root/.cache/pip --entrypoint bash "$IMAGE" -c "
            python3 -m venv --system-site-packages /tmp/v >/dev/null && . /tmp/v/bin/activate && pip install -q 'lm-eval[api]' >/out/pip.log 2>&1
            lm_eval --model local-completions --tasks gsm8k --num_fewshot 5 --output_path /out \
              --model_args model=$SERVED,tokenizer=$MODEL,base_url=http://127.0.0.1:$PORT/v1/completions,tokenized_requests=False,num_concurrent=256,max_retries=1,timeout=600" \
            > "$g/lm_eval.log" 2>&1
        rc=$?; docker rm -f v3-gsm8k > /dev/null 2>&1   # a timed-out client keeps running
        log "$tag gsm8k rc=$rc: $(grep -a 'exact_match' "$g/lm_eval.log" | tr -s ' ' | tr '\n' ';' | head -c 300)" ;;
    bench)
        b=$O/$tag-1k1k; mkdir -p $b; chmod 777 $b
        docker run --rm --network host -v "$b:/out" -v "$MODEL:$MODEL:ro" --entrypoint vllm "$IMAGE" bench serve \
            --backend vllm --base-url "http://127.0.0.1:$PORT" --endpoint /v1/completions --model "$SERVED" --tokenizer "$MODEL" \
            --trust-remote-code --dataset-name random --random-input-len 1024 --random-output-len 1024 --ignore-eos \
            --seed 5678 --max-concurrency 128 --num-prompts 1280 --num-warmups 256 --percentile-metrics ttft,tpot,itl,e2el \
            --save-result --result-dir /out --result-filename bench.json > "$b/bench.log" 2>&1
        log "$tag 1k1k c128: $(python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); print("tpot_p50 %.2f ms, tpot_mean %.2f, itl_p50 %.2f, ttft_p50 %.0f ms, out_tok/s %.0f, completed %d, failed %d" % (d["median_tpot_ms"], d["mean_tpot_ms"], d["median_itl_ms"], d["median_ttft_ms"], d["output_throughput"], d["completed"], d.get("failed", 0)))' "$b/bench.json" 2>&1)" ;;
    esac; done
    done_once[$arm]=1
    down "$tag"
done
log done
