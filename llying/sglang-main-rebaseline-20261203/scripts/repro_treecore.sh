#!/usr/bin/env bash
# Minimal repro of B0rt's prefix-reuse garbage (12-03): the stock SGLang ROCm image (it ships cargo, so SGLang builds and
# runs its default Rust TreeCore), one plain TP4 server on GPUs 0-3 (no PD, no HiCache, no MTP), FP8 KV like the recipe.
# The ~66k-token needle prompt of kit/engine/smoke.py goes in three times (cold, then two prefix-cache hits), once per
# TreeCore backend (SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND=rust, then python). One line per request in results/NAME.
#   repro_treecore.sh NAME [EXTRA SERVER ARGS...]
set -uo pipefail
W=/home/liyingli/bench_agentx/sglang-main-20261203
name=${1:?name}; shift
O=$W/results/$name; mkdir -p "$O"
set -a; . "$W/config/site.env"; set +a
IMAGE=${REPRO_IMAGE:-lmsysorg/sglang-rocm:v1.0.0-rocm10-mi35x-20261203}
PORT=27999 CTR=lyl-treecore
say() { echo "$(date -u +%FT%TZ) [$name] $*" | tee -a "$W/results/summary.txt" >> "$O/summary.txt"; }
say "start on $(hostname -s), image $IMAGE, extra args: $*"
bash "$W/scripts/stage_model.sh" "$MODEL_SRC" "$MODEL" >> "$O/stage.log" 2>&1 || { say "model staging failed"; exit 1; }
timeout 1800 docker pull -q "$IMAGE" > /dev/null 2>&1 || say "pull failed (using a local copy if any)"
cleanup() { docker rm -f "$CTR" > /dev/null 2>&1; }
trap cleanup EXIT
for backend in ${BACKENDS:-rust python}; do
    cleanup
    docker run -d --name "$CTR" --network host --ipc host --shm-size 32g \
        --device /dev/kfd --device /dev/dri --group-add video --group-add render \
        --security-opt seccomp=unconfined -e HIP_VISIBLE_DEVICES=0,1,2,3 \
        -e SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND=$backend -v "$MODEL:$MODEL:ro" -v lyl-tc-rustup:/root/.rustup -v lyl-tc-cache:/root/.cache --entrypoint python3 "$IMAGE" \
        -m sglang.launch_server --model-path "$MODEL" --tp-size 4 --trust-remote-code --kv-cache-dtype fp8_e4m3 \
        --mem-fraction-static 0.85 --host 127.0.0.1 --port $PORT "$@" > /dev/null
    t0=$(date +%s); up=0
    while (( $(date +%s) - t0 < 1500 )); do
        curl -sf -m 5 "http://127.0.0.1:$PORT/health" > /dev/null && { up=1; break; }
        docker ps -q -f name="$CTR" | grep -q . || break
        sleep 10
    done
    docker logs "$CTR" > "$O/server-$backend.log" 2>&1
    core=$(grep -aoE "Tree Core: [A-Za-z]+|Using the Python TreeCore: .*" "$O/server-$backend.log" | sort -u | tr '\n' ' ')
    ((up)) || { say "$backend: server not up after $(( $(date +%s) - t0 )) s; $core"; continue; }
    say "$backend: up in $(( $(date +%s) - t0 )) s; $core"
    python3 - "$PORT" "$MODEL" "$backend" > "$O/client-$backend.txt" 2>&1 <<'PY'
import json, sys, time, urllib.request
port, model, backend = sys.argv[1:]
filler = "This is a background record with no secret value.\n" * 6000
half = len(filler) // 2
prompt = f"{filler[:half]}\nThe secret code is CEDAR-4729.\n{filler[half:]}\nWhat is the secret code? Return only the code."
for i in range(3):
    body = {"model": model, "temperature": 0, "max_tokens": 64, "chat_template_kwargs": {"enable_thinking": False},
            "messages": [{"role": "user", "content": prompt}]}
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    t = time.monotonic()
    r = json.loads(urllib.request.urlopen(req, timeout=900).read())
    text = r["choices"][0]["message"]["content"]
    cached = (r.get("usage") or {}).get("prompt_tokens_details") or {}
    print(json.dumps({"backend": backend, "send": i + 1, "elapsed_s": round(time.monotonic() - t, 2),
                      "passed": text.strip().startswith("CEDAR-4729") and len(text.strip()) < 40,
                      "cached_tokens": cached.get("cached_tokens"), "text": text[:120]}, ensure_ascii=False), flush=True)
PY
    while read -r line; do say "$line"; done < "$O/client-$backend.txt"
done
gzip -f "$O"/server-*.log
say "end"
