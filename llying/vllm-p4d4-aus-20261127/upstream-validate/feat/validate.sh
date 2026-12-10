#!/usr/bin/env bash
# Flag A/B of the opt-in fork PRs (#15 MXFP4 dispatch, #16 packed dispatch, #17 Triton decode top-k) on one
# 8-GPU MI355X node. Image = the ROCm nightly of vLLM de7cf7f8 with the branch's vllm files (de7cf7f8..HEAD,
# i.e. the C0 stack + the PR) bind-mounted; both arms run that same code and differ only in the PR's env flag
# (off = the PR's default). GLM-5.2-MXFP4 `vllm serve`, DP4 x TP1, MTP 3, fp8 KV, FULL_DECODE_ONLY.
#   WT=<worktree> validate.sh "ROUND ..."   ROUND = name:cfgA:cfgB[:opt,...], cfgA on GPUs 0-3, cfgB on 4-7
#   cfg: off | f15 | f16 (= f15 + pack) | f17     opt: eval (GSM8K + AL gate on both), 1k1k (conc sweep), mx (MXFP4 indexer K cache),
#        skew (decode bench inputs uniform in 64K x [0.05, 1.95], outputs fixed: same mean, rows of very different lengths)
set -uo pipefail
D=$(cd "$(dirname "$0")" && pwd)
W=/perf_apps/liyingli/bench_agentx/vllm-p4d4-aus-20261127
PR=${WT:?WT=worktree}
# IMAGE_SHA: the nightly's commit; DIFF_BASE: the commit the branch's own changes start from (its files that
# exist in the image must match the image's copies).
BASE=${IMAGE_SHA:-de7cf7f8cb5dc47d2e65207e0fabbe2c8f0d73b3}
IMAGE=${IMAGE:-vllm/vllm-openai-rocm:nightly-rocm100-$BASE}
DIFF_BASE=${DIFF_BASE:-$BASE}
MODEL=/perf_apps/data/models/GLM-5.2-MXFP4
SERVED=glm5.2-mxfp4
O=${OUT:-$W/results/feat-ab-$(basename "$PR")-$(date -u +%m%d%H%M)}
mkdir -p "$O"; chmod 777 "$O"
log() { echo "$(date -u +%FT%TZ) $(hostname -s): $*" | tee -a "$O/summary.txt"; }
# scancel / preemption stop this script but not the engine containers: remove them on the way out.
trap 'docker rm -f ft-a ft-b > /dev/null 2>&1' EXIT
trap 'exit 143' TERM INT
declare -A CFG=([off]="" [f15]="VLLM_ROCM_USE_AITER_MOE_FP4_DISPATCH=1"
    [f16]="VLLM_ROCM_USE_AITER_MOE_FP4_DISPATCH=1 VLLM_ROCM_USE_AITER_MOE_FP4_DISPATCH_PACK=1"
    [f17]="VLLM_ROCM_USE_TRITON_INDEXER_DECODE_TOPK=1")
# Configs that differ in engine args instead of env: the MXFP4 indexer cache with the MTP draft following the
# target (dauto) or kept at FP8 (dfp8).
declare -A CFG_ARGS=([dauto]='{"indexer_kv_dtype":"mxfp4"}' [dfp8]='{"indexer_kv_dtype":"mxfp4","draft_indexer_kv_dtype":"fp8"}')
log "rounds: $1; $(basename "$PR") $(git -C "$PR" rev-parse --short HEAD) (changes from $DIFF_BASE) on image $IMAGE"
left=$(docker ps -q); if [[ -n "$left" ]]; then
    log "removing leftover containers: $(docker ps --format '{{.Names}} ({{.Image}}, {{.Status}})' | tr '\n' ';')"
    docker rm -f $left > /dev/null 2>&1
fi
. "$W/site/env.sh"
pull_image "$IMAGE" > "$O/pull.log" 2>&1 || { log "pull failed"; exit 1; }
SP=$(docker run --rm --entrypoint python3 "$IMAGE" -c 'import os, vllm; print(os.path.dirname(os.path.dirname(vllm.__file__)))')
git -C "$PR" diff "$DIFF_BASE" HEAD -- vllm > "$O/vllm.diff"
OVERLAY=()
while read -r st f; do
    if [[ $st == M ]]; then
        a=$(docker run --rm --entrypoint md5sum "$IMAGE" "$SP/$f" | cut -d' ' -f1)
        b=$(git -C "$PR" show "$BASE:$f" | md5sum | cut -d' ' -f1)
        [[ "$a" == "$b" ]] || { log "image $f differs from $BASE"; exit 1; }
    fi
    src=$PR/$f
    # PROBE_DIR: validation-only copies of some of the branch's files (e.g. with extra logging) mounted instead.
    [[ -n "${PROBE_DIR:-}" && -f "$PROBE_DIR/$f" ]] && { src=$PROBE_DIR/$f; log "probe copy for $f"; }
    OVERLAY+=(-v "$src:$SP/$f:ro")
done < <(git -C "$PR" diff --name-status "$DIFF_BASE" HEAD -- vllm)
log "overlay: $(( ${#OVERLAY[@]} / 2 )) files (image copies match $BASE)"
gids=(); for g in video render; do gid=$(getent group "$g" | cut -d: -f3 || true); [[ -n "$gid" ]] && gids+=(--group-add "$gid"); done

up() {   # up NAME GPUS PORT RPC CFG MX
    local name=$1 env=() extra=()
    for kv in ${CFG[$5]:-}; do env+=(-e "$kv"); done
    [[ $6 == 1 ]] && extra=(--attention-config '{"indexer_kv_dtype":"mxfp4"}')
    [[ -n "${CFG_ARGS[$5]:-}" ]] && extra=(--attention-config "${CFG_ARGS[$5]}")
    docker rm -f "$name" > /dev/null 2>&1
    flock /tmp/feat-docker-run.lock docker run -d --name "$name" --network host --ipc host --shm-size 32g \
        --device /dev/kfd --device /dev/dri "${gids[@]}" --cap-add SYS_PTRACE --security-opt seccomp=unconfined \
        --ulimit memlock=-1:-1 --ulimit nofile=65536:65536 -v "$MODEL:$MODEL:ro" -v feat-cache:/root/.cache "${OVERLAY[@]}" \
        -e HIP_VISIBLE_DEVICES="$2" -e PYTHONHASHSEED=0 -e SAFETENSORS_FAST_GPU=1 -e HSA_NO_SCRATCH_RECLAIM=1 \
        -e VLLM_ROCM_USE_AITER=1 -e VLLM_ROCM_USE_AITER_FUSION_SHARED_EXPERTS=1 -e NCCL_IB_DISABLE=1 \
        -e VLLM_ENGINE_READY_TIMEOUT_S=3600 "${env[@]}" \
        --entrypoint vllm "$IMAGE" serve "$MODEL" --served-model-name "$SERVED" --trust-remote-code --host 0.0.0.0 \
        --port "$3" --data-parallel-size 4 --tensor-parallel-size 1 --data-parallel-rpc-port "$4" \
        --kv-cache-dtype fp8_e4m3 --enable-prefix-caching --block-size 64 --max-num-seqs 128 \
        --max-num-batched-tokens 8192 --speculative-config '{"method":"mtp","num_speculative_tokens":3}' \
        --reasoning-parser glm45 --tool-call-parser glm47 --enable-auto-tool-choice "${extra[@]}" > /dev/null || return 1
    nohup docker logs -f "$name" > "$O/$R-$name.log" 2>&1 &
}
wait_up() {
    local t0; t0=$(date +%s)
    until curl -sf -m 5 "http://127.0.0.1:$2/v1/models" > /dev/null; do
        [[ "$(docker inspect -f '{{.State.Running}}' "$1" 2>/dev/null)" == true ]] || { log "$1 stopped"; tail -30 "$O/$R-$1.log" >> "$O/summary.txt"; return 1; }
        (( $(date +%s) - t0 > 3600 )) && { log "$1 not ready"; return 1; }
        sleep 15
    done
    log "$1 up after $(( $(date +%s) - t0 )) s; $(grep -a -o 'GPU KV cache size: [0-9,]* tokens' "$O/$R-$1.log" | sort | uniq -c | tr '\n' ' ')"
}
bench() {   # bench PORT OUTDIR N IN OUTLEN CONC
    mkdir -p "$2"; chmod 777 "$2"
    docker run --rm --network host -v "$2:/out" -v "$MODEL:$MODEL:ro" --entrypoint vllm "$IMAGE" bench serve \
        --backend vllm --base-url "http://127.0.0.1:$1" --endpoint /v1/completions --model "$SERVED" --tokenizer "$MODEL" \
        --trust-remote-code --dataset-name random --random-input-len "$4" --random-output-len "$5" --random-range-ratio "${RRR:-0}" \
        --num-prompts "$3" --max-concurrency "$6" --ignore-eos --seed "${SEED:-0}" --percentile-metrics ttft,tpot,itl,e2el \
        --save-result --save-detailed --result-dir /out --result-filename bench.json > "$2/bench.log" 2>&1
}
down() { docker rm -f ft-a ft-b > /dev/null 2>&1; for i in $(seq 90); do
    busy=$(for f in /sys/class/drm/card*/device/mem_info_vram_used; do echo $(( $(cat "$f") >> 30 )); done | awk '$1 > 4' | wc -l)
    (( busy == 0 )) && return; sleep 10; done; }

for round in $1; do
    IFS=: read -r R ca cb opts <<< "$round"; opts=",${opts:-},"
    # Preemption requeues the job with the same OUT: finished rounds are kept.
    [[ -e "$O/$R.done" ]] && { log "$R already done"; continue; }
    mx=0; [[ $opts == *,mx,* ]] && mx=1
    declare -A ARM=([a]=$ca [b]=$cb)
    down
    up ft-a 0,1,2,3 28101 29101 "$ca" $mx; sleep 30; up ft-b 4,5,6,7 28201 29201 "$cb" $mx
    wait_up ft-a 28101 && wait_up ft-b 28201 || { down; continue; }
    log "$R: GPUs 0-3 = $ca, GPUs 4-7 = $cb, mxfp4 indexer=$mx"
    if [[ $opts == *,eval,* ]]; then
        for s in a b; do
            port=$([[ $s == a ]] && echo 28101 || echo 28201); e="$O/$R-eval-${ARM[$s]}"
            ls "$e"/al-gate/*.json > /dev/null 2>&1 && grep -q "strict-match" "$e/gsm8k.log" 2>/dev/null && { log "$R eval ${ARM[$s]} kept from an earlier attempt"; continue; }
            MTP_N=3 IMAGE=$IMAGE bash "$W/kit/eval.sh" "$e" "http://127.0.0.1:$port" 64 "http://127.0.0.1:$port" > "$e.log" 2>&1
            log "$R eval ${ARM[$s]}: $(tail -1 "$e.log") $(grep -a -h -E 'exact_match,strict' "$e/gsm8k.log" | tail -1) AL $(grep -a -h -o '"acceptance_length": [0-9.]*\|"status": "[a-z-]*"' "$e"/al-gate/*.json 2>/dev/null | tr '\n' ' ')"
        done
    fi
    rrr=0; [[ $opts == *,skew,* ]] && rrr='{"input": 0.95, "output": 0}'
    # A bench killed with its server (preemption) still writes bench.json, with every request failed: keep only clean runs.
    ok_bench() { python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); sys.exit(0 if d.get("completed") and not d.get("failed") else 1)' "$1" 2>/dev/null; }
    if ok_bench "$O/$R-decode/a/bench.json" && ok_bench "$O/$R-decode/b/bench.json"; then log "$R decode kept from an earlier attempt"; else
    RRR=$rrr bench 28101 "$O/$R-decode/a" 104 65536 4096 104 & p1=$!; RRR=$rrr bench 28201 "$O/$R-decode/b" 104 65536 4096 104 & p2=$!; wait $p1 $p2
    for s in a b; do log "$R decode ${ARM[$s]}: $(python3 "$D/decode_window.py" "$O/$R-decode/$s/bench.json" 2>&1 | tail -1)"; done
    fi
    if [[ $opts == *,1k1k,* ]]; then
        for c in 16 64 128; do
            ok_bench "$O/$R-1k1k-c$c/a/bench.json" && ok_bench "$O/$R-1k1k-c$c/b/bench.json" && continue
            n=$(( c * 10 ))
            bench 28101 "$O/$R-1k1k-c$c/a" $n 1024 1024 $c & p1=$!; bench 28201 "$O/$R-1k1k-c$c/b" $n 1024 1024 $c & p2=$!; wait $p1 $p2
            for s in a b; do
                log "$R 1k1k c$c ${ARM[$s]}: $(python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); print("tpot_p50 %.2f ms, itl_p50 %.2f, ttft_p50 %.0f ms, out_tok/s %.0f, failed %d" % (d["median_tpot_ms"], d["median_itl_ms"], d["median_ttft_ms"], d["output_throughput"], d.get("failed", 0)))' "$O/$R-1k1k-c$c/$s/bench.json" 2>&1)"
            done
        done
    fi
    for s in a b; do docker logs ft-$s 2>&1 | gzip > "$O/$R-ft-$s.full.log.gz"; done
    down
    touch "$O/$R.done"
done
log done
