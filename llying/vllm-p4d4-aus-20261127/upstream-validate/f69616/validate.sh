#!/usr/bin/env bash
# Upstream-style re-validation of vllm-project/vllm#69616 (fused shared experts once per token under DP + EP with the
# AG/RS dispatch) on one 8-GPU MI355X node. Image = the ROCm nightly of 1b7ddf0e (its copies of the PR's files match
# the PR's base); PR arm = the same image with the PR's vLLM files bind-mounted. GLM-5.2-MXFP4 `vllm serve` DP4 x TP1
# + --enable-expert-parallel, AITER fused shared experts on, MTP 3. Main on GPUs 0-3, PR on 4-7, at the same time.
#   validate.sh [STEPS]   STEPS default "unit e2e"
set -uo pipefail
D=$(cd "$(dirname "$0")" && pwd)
W=/perf_apps/liyingli/bench_agentx/vllm-p4d4-aus-20261127
PR=/perf_apps/liyingli/bench_agentx/upstream/vllm-69616
BASE=1b7ddf0ef7cf16fe6fd4e6adc7c2a7f596518e84
IMAGE=vllm/vllm-openai-rocm:nightly-$BASE
MODEL=/perf_apps/data/models/GLM-5.2-MXFP4
SERVED=glm5.2-mxfp4
O=${OUT:-$W/results/f69616-validate}
mkdir -p "$O"; chmod 777 "$O"
log() { echo "$(date -u +%FT%TZ) $(hostname -s): $*" | tee -a "$O/summary.txt"; }
trap 'docker rm -f f69-main f69-pr > /dev/null 2>&1' EXIT
trap 'exit 143' TERM INT
STEPS=${1:-${STEPS:-unit e2e}}
log "steps: $STEPS; PR $(git -C "$PR" rev-parse --short HEAD) (base $(git -C "$PR" rev-parse --short HEAD~1)) on image $IMAGE"
left=$(docker ps -q); [[ -n "$left" ]] && { log "removing leftover containers: $(docker ps --format '{{.Names}}' | tr '\n' ' ')"; docker rm -f $left > /dev/null 2>&1; }
. "$W/site/env.sh"
pull_image "$IMAGE" > "$O/pull.log" 2>&1 || { log "pull failed"; exit 1; }
SP=$(docker run --rm --entrypoint python3 "$IMAGE" -c 'import os, vllm; print(os.path.dirname(os.path.dirname(vllm.__file__)))')
OVERLAY=()
while read -r f; do
    a=$(docker run --rm --entrypoint md5sum "$IMAGE" "$SP/$f" | cut -d' ' -f1)
    b=$(git -C "$PR" show "$BASE:$f" | md5sum | cut -d' ' -f1)
    [[ "$a" == "$b" ]] || { log "image $f differs from $BASE"; exit 1; }
    OVERLAY+=(-v "$PR/$f:$SP/$f:ro")
done < <(git -C "$PR" diff --name-only HEAD~1 HEAD -- vllm)
log "overlay: $(( ${#OVERLAY[@]} / 2 )) files (image copies match $BASE)"
gids=(); for g in video render; do gid=$(getent group "$g" | cut -d: -f3 || true); [[ -n "$gid" ]] && gids+=(--group-add "$gid"); done
TESTS="tests/kernels/moe/test_rocm_aiter_topk.py tests/model_executor/layers/test_fused_shared_expert.py tests/kernels/moe/test_naive_dp_ep_dbo.py tests/quantization/test_online_shared_expert_fusion.py"

up() {   # up NAME GPUS PORT RPC ARM
    local m=(); [[ $5 == pr ]] && m=("${OVERLAY[@]}")
    docker rm -f "$1" > /dev/null 2>&1
    flock /tmp/f69-docker-run.lock docker run -d --name "$1" --network host --ipc host --shm-size 32g \
        --device /dev/kfd --device /dev/dri "${gids[@]}" --cap-add SYS_PTRACE --security-opt seccomp=unconfined \
        --ulimit memlock=-1:-1 --ulimit nofile=65536:65536 -v "$MODEL:$MODEL:ro" -v f69-cache:/root/.cache "${m[@]}" \
        -e HIP_VISIBLE_DEVICES="$2" -e PYTHONHASHSEED=0 -e SAFETENSORS_FAST_GPU=1 -e HSA_NO_SCRATCH_RECLAIM=1 \
        -e VLLM_ROCM_USE_AITER=1 -e VLLM_ROCM_USE_AITER_FUSION_SHARED_EXPERTS=1 -e NCCL_IB_DISABLE=1 \
        -e VLLM_ENGINE_READY_TIMEOUT_S=3600 \
        --entrypoint vllm "$IMAGE" serve "$MODEL" --served-model-name "$SERVED" --trust-remote-code --host 0.0.0.0 \
        --port "$3" --data-parallel-size 4 --tensor-parallel-size 1 --data-parallel-rpc-port "$4" --enable-expert-parallel \
        --kv-cache-dtype fp8_e4m3 --enable-prefix-caching --block-size 64 --max-num-seqs 128 \
        --max-num-batched-tokens 8192 --speculative-config '{"method":"mtp","num_speculative_tokens":3}' \
        --reasoning-parser glm45 --tool-call-parser glm47 --enable-auto-tool-choice > /dev/null || return 1
    nohup docker logs -f "$1" > "$O/$1.log" 2>&1 &
}
wait_up() {
    local t0; t0=$(date +%s)
    until curl -sf -m 5 "http://127.0.0.1:$2/v1/models" > /dev/null; do
        [[ "$(docker inspect -f '{{.State.Running}}' "$1" 2>/dev/null)" == true ]] || { log "$1 stopped"; tail -30 "$O/$1.log" >> "$O/summary.txt"; return 1; }
        (( $(date +%s) - t0 > 3600 )) && { log "$1 not ready"; return 1; }
        sleep 15
    done
    log "$1 up after $(( $(date +%s) - t0 )) s; $(grep -a -o -m1 'Using [A-Za-z]*All2AllManager\|AgRs[A-Za-z]*' "$O/$1.log" | head -1)"
}

for step in $STEPS; do case $step in
unit)
    for arm in main pr; do
        m=(); [[ $arm == pr ]] && m=("${OVERLAY[@]}")
        for t in $TESTS; do
            n=$(basename "$t" .py)
            docker run --rm --device /dev/kfd --device /dev/dri "${gids[@]}" --security-opt seccomp=unconfined \
                -v "$PR/tests:/src-tests:ro" "${m[@]}" --entrypoint bash "$IMAGE" -c \
                "pip install -q pytest pytest-asyncio tblib >/dev/null 2>&1; cp -r /src-tests /tmp/tests; cd /tmp &&
                 python3 -m pytest -q -p no:cacheprovider -rf --tb=line $t 2>&1 | tail -40" < /dev/null > "$O/unit-$arm-$n.log" 2>&1
            log "unit $arm $n: $(grep -E '[0-9]+ (passed|failed|error)' "$O/unit-$arm-$n.log" | tail -1)"
        done
    done ;;
e2e)
    # EVAL_ARMS=pr: only the PR server (e.g. to redo its eval).
    if [[ " ${EVAL_ARMS:-main pr} " == *" main "* ]]; then up f69-main 0,1,2,3 28301 29301 main; sleep 30; fi
    up f69-pr 4,5,6,7 28401 29401 pr
    { [[ " ${EVAL_ARMS:-main pr} " != *" main "* ]] || wait_up f69-main 28301; } && wait_up f69-pr 28401 || continue
    for a in ${EVAL_ARMS:-main pr}; do
        port=$([[ $a == main ]] && echo 28301 || echo 28401)
        PREFILL_NUM_WORKERS=0 timeout 1800 python3 "$D/smoke.py" "http://127.0.0.1:$port" "$SERVED" "$O/smoke-$a" > "$O/smoke-$a.out" 2>&1
        log "smoke $a: $(grep -c '"passed": true' "$O/smoke-$a.out") / $(grep -c '"passed"' "$O/smoke-$a.out") passed"
    done
    for a in ${EVAL_ARMS:-main pr}; do   # one at a time: the eval client containers have fixed names
        port=$([[ $a == main ]] && echo 28301 || echo 28401)
        MTP_N=3 IMAGE=$IMAGE timeout 5400 bash "$W/kit/eval.sh" "$O/eval-$a" "http://127.0.0.1:$port" 64 "http://127.0.0.1:$port" > "$O/eval-$a.log" 2>&1
        # A timed-out eval leaves its client containers (fixed names) running.
        docker rm -f vpd-eval-gsm8k vpd-eval-algate > /dev/null 2>&1
        log "eval $a: rc=$? $(grep -a -h -E 'exact_match' "$O/eval-$a/gsm8k.log" 2>/dev/null | tail -2 | tr '\n' ' ') AL $(grep -a -h -o '"acceptance_length": [0-9.]*\|"status": "[a-z-]*"' "$O"/eval-$a/al-gate/*.json 2>/dev/null | tr '\n' ' ')"
    done
    for a in ${EVAL_ARMS:-main pr}; do docker logs f69-$a 2>&1 | gzip > "$O/f69-$a.full.log.gz"; done
    docker rm -f f69-main f69-pr > /dev/null 2>&1 ;;
esac; done
log done
