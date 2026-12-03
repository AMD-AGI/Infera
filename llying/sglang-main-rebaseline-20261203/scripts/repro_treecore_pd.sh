#!/usr/bin/env bash
# PD repro of B0rt's prefix-reuse garbage with the stock SGLang ROCm image only (no Infera, no Mooncake #5584, no
# sglang #50938): prefill TP4 on GPUs 0-3 and decode TP4 on GPUs 4-7 of this node, KV over Mooncake TCP
# (MOONCAKE_PROTOCOL=tcp: the stock image's Mooncake cannot do RDMA on crusoe). No router: the client sends each
# request to both servers with one bootstrap room, as the PD router does. The ~66k-token needle prompt goes in three
# times per TreeCore backend (rust, then python), FP8 KV like the recipe. /root/.rustup and /root/.cache persist in named
# volumes: rust/rust-toolchain.toml pins a toolchain the image does not have, and a fresh container's first cargo query
# downloads it, which can outlast SGLang's 10 s probe and silently select the Python TreeCore on some ranks.
#   [PREFILL_ARGS=...] [DECODE_ARGS=...] repro_treecore_pd.sh NAME [EXTRA ARGS FOR BOTH SERVERS...]
set -uo pipefail
W=/home/liyingli/bench_agentx/sglang-main-20261203
name=${1:?name}; shift
O=$W/results/$name; mkdir -p "$O"
set -a; . "$W/config/site.env"; set +a
IMAGE=${REPRO_IMAGE:-lmsysorg/sglang-rocm:v1.0.0-rocm10-mi35x-20261203}
PP=27991 DP=27992 BOOT=27993
say() { echo "$(date -u +%FT%TZ) [$name] $*" | tee -a "$W/results/summary.txt" >> "$O/summary.txt"; }
say "start on $(hostname -s), image $IMAGE, extra args: $*; prefill: ${PREFILL_ARGS:-}; decode: ${DECODE_ARGS:-}"
bash "$W/scripts/stage_model.sh" "$MODEL_SRC" "$MODEL" >> "$O/stage.log" 2>&1 || { say "model staging failed"; exit 1; }
timeout 1800 docker pull -q "$IMAGE" > /dev/null 2>&1 || say "pull failed (using a local copy if any)"
cleanup() { docker rm -f lyl-tc-prefill lyl-tc-decode > /dev/null 2>&1; }
trap cleanup EXIT
# Both containers share the host IPC namespace (RCCL's hipIpcGetMemHandle fails without it), and RCCL names shared
# memory after process ids, which start low in every container: the decode burns 30,000 pids first so its ranks never
# collide with the prefill's (as the kit does, README note 4).
start() {  # role gpus port backend [args...]
    local role=$1 gpus=$2 port=$3 backend=$4 burn=""; shift 4
    [[ $role == decode ]] && burn='i=0; while [ $i -lt 30000 ]; do ( : ); i=$((i + 1)); done; '
    docker run -d --name "lyl-tc-$role" --network host --ipc host --shm-size 32g \
        --device /dev/kfd --device /dev/dri --group-add video --group-add render \
        --cap-add SYS_PTRACE --cap-add IPC_LOCK --ulimit memlock=-1:-1 --ulimit nofile=65536:65536 \
        --security-opt seccomp=unconfined -e HIP_VISIBLE_DEVICES=$gpus -e MOONCAKE_PROTOCOL=tcp -e NCCL_IB_DISABLE=1 -e NCCL_IGNORE_CPU_AFFINITY=1 -e HSA_NO_SCRATCH_RECLAIM=1 -e HIP_FORCE_DEV_KERNARG=1 -e NCCL_DEBUG=WARN \
        -e SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND=$backend -v "$MODEL:$MODEL:ro" -v lyl-tc-rustup:/root/.rustup -v lyl-tc-cache:/root/.cache --entrypoint bash "$IMAGE" -c \
        "$burn"'exec python3 -m sglang.launch_server "$@"' _ --model-path "$MODEL" --tp-size 4 --trust-remote-code --kv-cache-dtype fp8_e4m3 \
        --mem-fraction-static 0.85 --host 127.0.0.1 --port "$port" --disaggregation-mode "$role" \
        --disaggregation-transfer-backend mooncake "$@" > /dev/null
}
for backend in ${BACKENDS:-rust python}; do
    cleanup
    start prefill 0,1,2,3 $PP "$backend" --disaggregation-bootstrap-port $BOOT "$@" ${PREFILL_ARGS:-}
    start decode 4,5,6,7 $DP "$backend" "$@" ${DECODE_ARGS:-}
    t0=$(date +%s); up=0
    while (( $(date +%s) - t0 < 1500 )); do
        curl -sf -m 5 "http://127.0.0.1:$PP/health" > /dev/null && curl -sf -m 5 "http://127.0.0.1:$DP/health" > /dev/null && { up=1; break; }
        [[ -n "$(docker ps -q -f name=lyl-tc-prefill)" && -n "$(docker ps -q -f name=lyl-tc-decode)" ]] || break
        sleep 10
    done
    for r in prefill decode; do docker logs "lyl-tc-$r" > "$O/$r-$backend.log" 2>&1; done
    core=$(grep -ahoE "Tree Core: [A-Za-z]+|Using the Python TreeCore: .*|Radix cache is disabled[a-z ]*" "$O/prefill-$backend.log" "$O/decode-$backend.log" | sort -u | tr '\n' ' ')
    ((up)) || { say "$backend: servers not up after $(( $(date +%s) - t0 )) s; $core"; continue; }
    say "$backend: up in $(( $(date +%s) - t0 )) s; $core"
    python3 - "$PP" "$DP" "$BOOT" "$backend" > "$O/client-$backend.txt" 2>&1 <<'PY'
import json, random, sys, threading, time, urllib.request
pp, dp, boot, backend = sys.argv[1:]
filler = "This is a background record with no secret value.\n" * 6000
half = len(filler) // 2
prompt = f"{filler[:half]}\nThe secret code is CEDAR-4729.\n{filler[half:]}\nQuestion: What is the secret code?\nAnswer: The secret code is"
def post(port, body, out, key):
    req = urllib.request.Request(f"http://127.0.0.1:{port}/generate", json.dumps(body).encode(), {"Content-Type": "application/json"})
    try:
        out[key] = json.loads(urllib.request.urlopen(req, timeout=900).read())
    except Exception as e:
        out[key] = {"error": repr(e)}
for i in range(3):
    body = {"text": prompt, "sampling_params": {"temperature": 0, "max_new_tokens": 24},
            "bootstrap_host": "127.0.0.1", "bootstrap_port": int(boot), "bootstrap_room": random.randrange(1 << 62)}
    out, t = {}, time.monotonic()
    th = [threading.Thread(target=post, args=(p, body, out, k)) for p, k in ((pp, "prefill"), (dp, "decode"))]
    [x.start() for x in th]; [x.join() for x in th]
    d = out.get("decode", {})
    text = d.get("text", d.get("error", ""))
    cached = (d.get("meta_info") or {}).get("cached_tokens")
    print(json.dumps({"backend": backend, "send": i + 1, "elapsed_s": round(time.monotonic() - t, 2),
                      "passed": "CEDAR-4729" in text[:20], "cached_tokens": cached, "text": text[:100]}, ensure_ascii=False), flush=True)
PY
    while read -r line; do say "$line"; done < "$O/client-$backend.txt"
done
gzip -f "$O"/*.log 2>/dev/null
say "end"
exit 0
