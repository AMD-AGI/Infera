#!/usr/bin/env bash
# Upstream-style validation of the AITER DP AG/RS uniform-gate PR (llying-001/vllm#13 rewrite) on one 8-GPU MI355X node.
# Baseline = the official ROCm nightly of vLLM 217c2e30; PR arm = the same image with the PR's three changed files
# bind-mounted over the installed vllm (nothing else differs). GLM-5.2-MXFP4, aggregated `vllm serve`, DP4 x TP1,
# MTP 3, fp8 KV, FULL_DECODE_ONLY (the model's default on ROCm).
#   validate.sh [STEPS]   STEPS default "unit r1 r2"
#   unit  pytest the PR's two test files on main (expected: new cases fail) and with the PR
#   r1    main on GPUs 0-3 + PR on 4-7: GSM8K (1,319, InferenceX eval) on both, then the 104 x 64K/4K decode bench on both
#   branches  unit tests + ruff 0.17.2 for the other fork PR branches (../branches/unit.sh)
#   r2    swapped GPU halves: decode bench again, then a 1k/1k sweep (conc 4 16 32 64 128) on both at once
set -uo pipefail
D=$(cd "$(dirname "$0")" && pwd)
W=/perf_apps/liyingli/bench_agentx/vllm-p4d4-aus-20261127
PR=/perf_apps/liyingli/bench_agentx/upstream/vllm-fork13-217c2e30
BASE=217c2e30eac02c272966b9606c5f3368fd4d08a2
IMAGE=vllm/vllm-openai-rocm:nightly-$BASE
MODEL=/perf_apps/data/models/GLM-5.2-MXFP4
SERVED=glm5.2-mxfp4
FILES="vllm/forward_context.py vllm/v1/worker/gpu/cudagraph_utils.py vllm/distributed/device_communicators/cuda_communicator.py"
O=${OUT:-$W/results/fork13v2-validate-$(date -u +%m%d%H%M)}
mkdir -p "$O"; chmod 777 "$O"
log() { echo "$(date -u +%FT%TZ) $(hostname -s): $*" | tee -a "$O/summary.txt"; }
STEPS=${1:-unit r1 r2 branches}
log "steps: $STEPS; PR $(git -C "$PR" rev-parse --short HEAD) on $BASE"
# This is an exclusive allocation: containers still running here are other jobs' leftovers holding GPU memory.
left=$(docker ps -q); if [[ -n "$left" ]]; then
    log "removing leftover containers: $(docker ps --format '{{.Names}} ({{.Image}}, {{.Status}})' | tr '\n' ';')"
    docker rm -f $left > /dev/null 2>&1
fi

. "$W/site/env.sh"   # pull_image: anonymous retry when the stored Docker Hub token has expired
pull_image "$IMAGE" > "$O/pull.log" 2>&1 || { log "pull failed"; exit 1; }
SP=$(docker run --rm --entrypoint python3 "$IMAGE" -c 'import os, vllm; print(os.path.dirname(os.path.dirname(vllm.__file__)))')
# The image's copies of the changed files must be the PR's base.
for f in $FILES; do
    a=$(docker run --rm --entrypoint md5sum "$IMAGE" "$SP/$f" | cut -d' ' -f1)
    b=$(git -C "$PR" show "$BASE:$f" | md5sum | cut -d' ' -f1)
    [[ "$a" == "$b" ]] || { log "image $f differs from $BASE ($a vs $b)"; exit 1; }
done
log "image files match $BASE (SP=$SP)"
OVERLAY=""; for f in $FILES; do OVERLAY+=" -v $PR/$f:$SP/$f:ro"; done

gids=(); for g in video render; do gid=$(getent group "$g" | cut -d: -f3 || true); [[ -n "$gid" ]] && gids+=(--group-add "$gid"); done

up() {   # up NAME GPUS PORT RPC ARM(main|pr)
    local name=$1 gpus=$2 port=$3 rpc=$4 arm=$5 mounts=()
    [[ $arm == pr ]] && read -ra mounts <<< "$OVERLAY"
    docker rm -f "$name" > /dev/null 2>&1
    flock /tmp/f13-docker-run.lock docker run -d --name "$name" --network host --ipc host --shm-size 32g \
        --device /dev/kfd --device /dev/dri "${gids[@]}" --cap-add SYS_PTRACE --security-opt seccomp=unconfined \
        --ulimit memlock=-1:-1 --ulimit nofile=65536:65536 -v "$MODEL:$MODEL:ro" -v f13-cache:/root/.cache "${mounts[@]}" \
        -e HIP_VISIBLE_DEVICES="$gpus" -e PYTHONHASHSEED=0 -e SAFETENSORS_FAST_GPU=1 -e HSA_NO_SCRATCH_RECLAIM=1 \
        -e VLLM_ROCM_USE_AITER=1 -e VLLM_ROCM_USE_AITER_FUSION_SHARED_EXPERTS=1 -e NCCL_IB_DISABLE=1 \
        -e VLLM_ENGINE_READY_TIMEOUT_S=3600 \
        --entrypoint vllm "$IMAGE" serve "$MODEL" --served-model-name "$SERVED" --trust-remote-code --host 0.0.0.0 \
        --port "$port" --data-parallel-size 4 --tensor-parallel-size 1 --data-parallel-rpc-port "$rpc" \
        --kv-cache-dtype fp8_e4m3 --enable-prefix-caching --block-size 64 --max-num-seqs 128 \
        --max-num-batched-tokens 8192 --speculative-config '{"method":"mtp","num_speculative_tokens":3}' \
        --reasoning-parser glm45 --tool-call-parser glm47 --enable-auto-tool-choice > /dev/null || return 1
    nohup docker logs -f "$name" > "$O/$name.log" 2>&1 &
}
wait_up() {   # wait_up NAME PORT
    local t0; t0=$(date +%s)
    until curl -sf -m 5 "http://127.0.0.1:$2/v1/models" > /dev/null; do
        [[ "$(docker inspect -f '{{.State.Running}}' "$1" 2>/dev/null)" == true ]] || { log "$1 stopped"; tail -30 "$O/$1.log" >> "$O/summary.txt"; return 1; }
        (( $(date +%s) - t0 > 3600 )) && { log "$1 not ready"; return 1; }
        sleep 15
    done
    log "$1 up after $(( $(date +%s) - t0 )) s; AITER AG/RS lines: $(grep -a -c 'Using AITER custom AG/RS' "$O/$1.log"); $(grep -a -o -m1 'Overriding to [A-Z_]*' "$O/$1.log")"
}
bench() {   # bench NAME PORT OUTDIR N IN OUTLEN
    local out=$3; mkdir -p "$out"; chmod 777 "$out"
    docker run --rm --network host -v "$out:/out" -v "$MODEL:$MODEL:ro" --entrypoint vllm "$IMAGE" bench serve \
        --backend vllm --base-url "http://127.0.0.1:$2" --endpoint /v1/completions --model "$SERVED" --tokenizer "$MODEL" \
        --trust-remote-code --dataset-name random --random-input-len "$5" --random-output-len "$6" --random-range-ratio 0 \
        --num-prompts "$4" --max-concurrency "$7" --ignore-eos --seed "${SEED:-0}" --percentile-metrics ttft,tpot,itl,e2el \
        --save-result --save-detailed --result-dir /out --result-filename bench.json > "$out/bench.log" 2>&1
}
decode_ab() {   # decode_ab TAG: the 104 x 64K/4K decode-dominated bench on both engines at once
    # wait for the two benches only: the `docker logs -f` followers started by up() never exit
    bench f13-a 28101 "$O/$1/a" 104 65536 4096 104 & p1=$!; bench f13-b 28201 "$O/$1/b" 104 65536 4096 104 & p2=$!; wait $p1 $p2
    for s in a b; do
        r=$(python3 "$D/decode_window.py" "$O/$1/$s/bench.json" 2>/dev/null)
        log "$1 ${ARM[$s]}: $r"
    done
}
down() { docker rm -f f13-a f13-b > /dev/null 2>&1; for i in $(seq 90); do
    busy=$(for f in /sys/class/drm/card*/device/mem_info_vram_used; do echo $(( $(cat "$f") >> 30 )); done | awk '$1 > 4' | wc -l)
    (( busy == 0 )) && return; sleep 10; done; }
declare -A ARM

for step in $STEPS; do case $step in
branches)
    OUT=$O/branches bash "$D/../branches/unit.sh" > "$O/branches.log" 2>&1
    log "branches: $(grep -c 'rc=0' "$O/branches/summary.txt" 2>/dev/null) ok lines; see branches/summary.txt" ;;
unit)
    for arm in main pr; do
        m=(); [[ $arm == pr ]] && read -ra m <<< "$OVERLAY"
        docker run --rm -v "$PR/tests:/src-tests:ro" "${m[@]}" --entrypoint bash "$IMAGE" -c \
            'pip install -q pytest pytest-asyncio >/dev/null 2>&1; cp -r /src-tests /tmp/tests; cd /tmp &&
             python3 -m pytest -q -p no:cacheprovider tests/v1/cudagraph/test_cudagraph_manager.py tests/distributed/test_aiter_ag_rs_gate.py 2>&1 | tail -8' \
            > "$O/unit-$arm.log" 2>&1
        log "unit $arm: $(tail -1 "$O/unit-$arm.log")"
    done ;;
r1|r2)
    down
    if [[ $step == r1 ]]; then ARM=([a]=main [b]=pr); else ARM=([a]=pr [b]=main); fi
    up f13-a 0,1,2,3 28101 29101 "${ARM[a]}"; sleep 30; up f13-b 4,5,6,7 28201 29201 "${ARM[b]}"
    wait_up f13-a 28101 && wait_up f13-b 28201 || { down; continue; }
    log "$step: GPUs 0-3 = ${ARM[a]}, GPUs 4-7 = ${ARM[b]}"
    if [[ $step == r1 ]]; then
        for s in a b; do   # one at a time: the eval client containers have fixed names
            port=$([[ $s == a ]] && echo 28101 || echo 28201)
            MTP_N=3 IMAGE=$IMAGE bash "$W/kit/eval.sh" "$O/eval-${ARM[$s]}" "http://127.0.0.1:$port" 64 "http://127.0.0.1:$port" \
                > "$O/eval-${ARM[$s]}.log" 2>&1
            log "eval ${ARM[$s]}: $(tail -1 "$O/eval-${ARM[$s]}.log") $(grep -a -h -E 'exact_match,strict' "$O/eval-${ARM[$s]}/gsm8k.log" | tail -1) AL $(grep -a -h -o '"acceptance_length": [0-9.]*\|"status": "[a-z-]*"' "$O"/eval-${ARM[$s]}/al-gate/*.json 2>/dev/null | tr '\n' ' ')"
        done
    fi
    decode_ab "decode-$step"
    if [[ $step == r2 ]]; then
        for c in 4 16 32 64 128; do
            n=$(( c * 10 < 64 ? 64 : c * 10 ))
            bench f13-a 28101 "$O/1k1k-c$c/a" $n 1024 1024 $c & p1=$!; bench f13-b 28201 "$O/1k1k-c$c/b" $n 1024 1024 $c & p2=$!; wait $p1 $p2
            for s in a b; do
                log "1k1k c$c ${ARM[$s]}: $(python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); print("tpot_p50 %.2f ms, itl_p50 %.2f, ttft_p50 %.0f ms, out_tok/s %.0f, failed %d" % (d["median_tpot_ms"], d["median_itl_ms"], d["median_ttft_ms"], d["output_throughput"], d.get("failed", 0)))' "$O/1k1k-c$c/$s/bench.json" 2>&1)"
            done
        done
    fi
    for s in a b; do docker logs f13-$s 2>&1 | gzip > "$O/$step-f13-$s.full.log.gz"; done
    down ;;
esac; done
log done
