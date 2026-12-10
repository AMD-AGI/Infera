#!/usr/bin/env bash
# Cross-model validation of an upstream vLLM PR on DeepSeek-V4.1-Flash (one 8-GPU MI355X node): the ROCm nightly
# c0e35334 vs the same image with the PR's files (its commits cherry-picked onto c0e35334) bind-mounted.
# Arms side by side: main on GPUs 0-3, PR on 4-7 (ROUND 2 swaps). `vllm serve` DP4 x TP1, AITER, fused shared experts.
#   PR=<worktree> MODE=agrs|ep STEPS="smoke gsm8k bench" ROUNDS="1 2" dsv41_ab.sh
#   MODE=agrs: no EP (MoE dispatch / combine on the DP group: the AITER AG/RS path, vllm#71125)
#   MODE=ep:   --enable-expert-parallel (AG/RS dispatch on the EP group with fused shared experts, vllm#69616)
set -uo pipefail
D=$(cd "$(dirname "$0")" && pwd)
W=/perf_apps/liyingli/bench_agentx/vllm-p4d4-aus-20261127
PR=${PR:?PR worktree}
BASE=c0e35334b8c4c904f45bd41eea3035a6634377d4
IMAGE=vllm/vllm-openai-rocm:nightly-$BASE
MODEL=/perf_apps/data/models/DeepSeek-V4.1-Flash
SERVED=dsv41
MODE=${MODE:?agrs|ep}
STEPS=${STEPS:-smoke gsm8k bench}
O=${OUT:?OUT}
mkdir -p "$O"; chmod 777 "$O"
log() { echo "$(date -u +%FT%TZ) $(hostname -s): $*" | tee -a "$O/summary.txt"; }
trap 'docker rm -f xm-a xm-b > /dev/null 2>&1' EXIT
trap 'exit 143' TERM INT
log "mode=$MODE steps=$STEPS rounds=${ROUNDS:-1}; PR $(basename "$PR") $(git -C "$PR" -c gc.auto=0 rev-parse --short HEAD) on $IMAGE"
left=$(docker ps -q); [[ -n "$left" ]] && { log "removing leftover containers: $(docker ps --format '{{.Names}}' | tr '\n' ' ')"; docker rm -f $left > /dev/null 2>&1; }
. "$W/site/env.sh"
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
par=(--data-parallel-size 4 --tensor-parallel-size 1)
[[ $MODE == ep ]] && par+=(--enable-expert-parallel)

up() {   # up NAME GPUS PORT RPC ARM
    local m=(); [[ $5 == pr ]] && m=("${OVERLAY[@]}")
    docker rm -f "$1" > /dev/null 2>&1
    flock /tmp/xm-docker-run.lock docker run -d --name "$1" --network host --ipc host --shm-size 32g \
        --device /dev/kfd --device /dev/dri "${gids[@]}" --cap-add SYS_PTRACE --security-opt seccomp=unconfined \
        --ulimit memlock=-1:-1 --ulimit nofile=65536:65536 -v "$MODEL:$MODEL:ro" -v xm-cache:/root/.cache "${m[@]}" \
        -e HIP_VISIBLE_DEVICES="$2" -e PYTHONHASHSEED=0 -e SAFETENSORS_FAST_GPU=1 -e HSA_NO_SCRATCH_RECLAIM=1 \
        -e VLLM_ROCM_USE_AITER=1 -e VLLM_ROCM_USE_AITER_FUSION_SHARED_EXPERTS=1 -e NCCL_IB_DISABLE=1 \
        -e VLLM_ENGINE_READY_TIMEOUT_S=3600 \
        --entrypoint vllm "$IMAGE" serve "$MODEL" --served-model-name "$SERVED" --trust-remote-code --host 0.0.0.0 \
        --port "$3" --data-parallel-rpc-port "$4" "${par[@]}" --moe-backend aiter --kv-cache-dtype fp8 \
        --tokenizer-mode deepseek_v4 --reasoning-parser deepseek_v4 --max-model-len 9472 --max-num-seqs 256 \
        --max-num-batched-tokens 8192 --compilation-config '{"max_cudagraph_capture_size":256}' > /dev/null || return 1
    nohup docker logs -f "$1" > "$O/$R-$1.log" 2>&1 &
}
wait_up() {
    local t0; t0=$(date +%s)
    until curl -sf -m 5 "http://127.0.0.1:$2/v1/models" > /dev/null; do
        [[ "$(docker inspect -f '{{.State.Running}}' "$1" 2>/dev/null)" == true ]] || { log "$1 stopped"; tail -40 "$O/$R-$1.log" >> "$O/summary.txt"; return 1; }
        (( $(date +%s) - t0 > 3600 )) && { log "$1 not ready"; return 1; }
        sleep 15
    done
    log "$1 up after $(( $(date +%s) - t0 )) s; AITER AG/RS lines: $(grep -a -c 'Using AITER custom AG/RS' "$O/$R-$1.log"); $(grep -a -o -m1 'Using [A-Za-z]*All2AllManager' "$O/$R-$1.log"); $(grep -a -o -m1 'Overriding to [A-Z_]*\|cudagraph_mode[^,]*' "$O/$R-$1.log" | head -1)"
}
bench() {   # bench PORT OUTDIR N IN OUTLEN CONC
    mkdir -p "$2"; chmod 777 "$2"
    docker run --rm --network host -v "$2:/out" -v "$MODEL:$MODEL:ro" --entrypoint vllm "$IMAGE" bench serve \
        --backend vllm --base-url "http://127.0.0.1:$1" --endpoint /v1/completions --model "$SERVED" --tokenizer "$MODEL" \
        --tokenizer-mode deepseek_v4 --trust-remote-code --dataset-name random --random-input-len "$4" --random-output-len "$5" \
        --random-range-ratio 0 --num-prompts "$3" --max-concurrency "$6" --ignore-eos --seed 0 \
        --percentile-metrics ttft,tpot,itl,e2el --save-result --save-detailed --result-dir /out --result-filename bench.json \
        > "$2/bench.log" 2>&1
}
gsm8k() {   # gsm8k PORT OUTDIR: lm_eval local-completions, 5-shot, full test set
    mkdir -p "$2"; chmod 777 "$2"
    timeout 4500 docker run --rm --network host -v "$2:/out" -v xm-pip:/root/.cache/pip --entrypoint bash "$IMAGE" -c "
        python3 -m venv --system-site-packages /tmp/v >/dev/null && . /tmp/v/bin/activate && pip install -q 'lm-eval[api]' >/out/pip.log 2>&1
        lm_eval --model local-completions --tasks gsm8k --num_fewshot 5 --output_path /out \
          --model_args model=$SERVED,base_url=http://127.0.0.1:$1/v1/completions,tokenized_requests=False,num_concurrent=64,max_retries=1,timeout=600" \
        > "$2/lm_eval.log" 2>&1
    echo "rc=$? $(grep -a 'exact_match' "$2/lm_eval.log" | tr -s ' ' | tr '\n' ';')"
}

for R in ${ROUNDS:-1}; do
    if [[ $R == 1 ]]; then declare -A ARM=([a]=main [b]=pr); else declare -A ARM=([a]=pr [b]=main); fi
    up xm-a 0,1,2,3 28501 29501 "${ARM[a]}"; sleep 30; up xm-b 4,5,6,7 28601 29601 "${ARM[b]}"
    wait_up xm-a 28501 && wait_up xm-b 28601 || continue
    log "round $R: GPUs 0-3 = ${ARM[a]}, GPUs 4-7 = ${ARM[b]}"
    st=$STEPS; [[ $R != 1 ]] && st=${STEPS2:-$STEPS}
    for step in $st; do case $step in
    smoke)
        for s in a b; do port=$([[ $s == a ]] && echo 28501 || echo 28601)
            PREFILL_NUM_WORKERS=0 LONG_PREFIX_REPEATS=700 timeout 900 python3 "$D/smoke.py" "http://127.0.0.1:$port" "$SERVED" "$O/$R-smoke-${ARM[$s]}" > "$O/$R-smoke-${ARM[$s]}.out" 2>&1
            log "round $R smoke ${ARM[$s]}: $(grep -c '"passed": true' "$O/$R-smoke-${ARM[$s]}.out") / $(grep -c '"passed"' "$O/$R-smoke-${ARM[$s]}.out")"
        done ;;
    gsm8k)
        g_a=$(gsm8k 28501 "$O/$R-gsm8k-${ARM[a]}") & pa=$!; g_b=$(gsm8k 28601 "$O/$R-gsm8k-${ARM[b]}") & pb=$!; wait $pa $pb
        for s in a b; do log "round $R gsm8k ${ARM[$s]}: $(grep -a 'exact_match' "$O/$R-gsm8k-${ARM[$s]}/lm_eval.log" | tr -s ' ' | tr '\n' ';' | head -c 300)"; done ;;
    bench)
        for c in ${CONCS:-64 128 256}; do
            n=$(( c * 4 ))
            bench 28501 "$O/$R-1k1k-c$c/a" $n 1024 1024 $c & p1=$!; bench 28601 "$O/$R-1k1k-c$c/b" $n 1024 1024 $c & p2=$!; wait $p1 $p2
            for s in a b; do
                log "round $R 1k1k c$c ${ARM[$s]}: $(python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); print("tpot_p50 %.2f ms, itl_p50 %.2f, ttft_p50 %.0f ms, out_tok/s %.0f, completed %d, failed %d" % (d["median_tpot_ms"], d["median_itl_ms"], d["median_ttft_ms"], d["output_throughput"], d["completed"], d.get("failed", 0)))' "$O/$R-1k1k-c$c/$s/bench.json" 2>&1)"
            done
        done ;;
    esac; done
    for s in a b; do docker logs xm-$s 2>&1 | gzip > "$O/$R-xm-$s.full.log.gz"; done
    docker rm -f xm-a xm-b > /dev/null 2>&1
    for i in $(seq 60); do busy=$(for f in /sys/class/drm/card*/device/mem_info_vram_used; do echo $(( $(cat "$f") >> 30 )); done | awk '$1 > 4' | wc -l); (( busy == 0 )) && break; sleep 10; done
done
log done
