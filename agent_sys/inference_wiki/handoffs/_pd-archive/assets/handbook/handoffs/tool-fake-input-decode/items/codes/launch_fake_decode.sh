#!/usr/bin/env bash
# Launch a fake-input decode server: a real SGLang HTTP server in PD decode mode with the `fake` KV transfer
# backend (no prefill server, no RDMA, no bootstrap server). Merged and desensitized from the three launchers
# that ran on GLM-5.2 (TP8/EP1 long-context, TP4/EP4 short, TP8/EP8 DPA C256); every knob below appeared in one
# of them. Run on the GPU node (docker needs the HOST daemon).
#
#   WS=${WORK}/fake_decode ROUND=r01 MODE=decode bash launch_fake_decode.sh     # unforced bring-up
#   WS=... ROUND=r02 MODE=sim TP=4 EP=4 CONC=16 CGBS=16 MEM=0.85 bash launch_fake_decode.sh
#   WS=... ROUND=r21 MODE=sim TP=8 EP=8 DPA=1 CONC=64 CGBS=8 SKIP_WARMUP=1 DPGRAPH_FIX=1 CLIENT_ROOM_FIX=1 \
#       DPA_MTP_FIX=seedoff bash launch_fake_decode.sh
#
# MODE: mix (no PD flags; real-context smoke), decode (fake D, unforced acceptance), sim (fake D + simulated
# acceptance 3.61; the env is read at import, so switching needs a restart).
# For a NEW model: replace the model-specific flags in MODEL_ARGS (DSA backends, parsers, MTP shape) with the
# production decode-leg flags of that model, and expect your own fake-only fixes in ${WS}/source/.
set -euo pipefail

WS=${WS:?workspace root}
ROUND=${ROUND:?round name}
MODE=${MODE:-sim}
IMAGE=${IMAGE:?pinned image (digest)}
MODEL_DIR=${MODEL_DIR:?model dir}
TP=${TP:-8}
EP=${EP:-1}
DPA=${DPA:-0}            # 1 = --enable-dp-attention --dp-size $TP
CONC=${CONC:-16}         # --max-running-requests: GLOBAL (divided by dp size under DPA)
CGBS=${CGBS:-$CONC}      # --cuda-graph-max-bs: PER DP RANK under DPA
MEM=${MEM:-0.85}         # 0.96 was used for the 289652-token c16 point; 0.85 elsewhere
PORT=${PORT:-31816}
NAME=${NAME:-fake-decode-${ROUND}}
NGPU=${NGPU:-8}
SKIP_WARMUP=${SKIP_WARMUP:-0}      # 1 needed with DPA: built-in PD warmup desynchronised DP ranks
CUSTOM_AR=${CUSTOM_AR:-1}          # DPA rounds ran with 0 (--disable-custom-all-reduce)
AITER_AR_FUSION=${AITER_AR_FUSION:-1}
DPGRAPH_FIX=${DPGRAPH_FIX:-0}      # mount the eagle_worker_v2 DP-attention lockstep fix
DPA_MTP_FIX=${DPA_MTP_FIX:-seedoff}
CLIENT_ROOM_FIX=${CLIENT_ROOM_FIX:-0}  # mount the patched benchmark client (client runs in this container)

[[ "$ROUND" =~ ^[A-Za-z0-9][A-Za-z0-9_.-]*$ ]] || { echo "bad round name" >&2; exit 2; }
R="$WS/rounds/$ROUND"
[[ ! -e "$R/container-id.txt" ]] || { echo "round already launched: $R" >&2; exit 2; }
mkdir -p "$R" "$WS/cache/jit" "$WS/cache/triton" "$WS/cache/torch" "$WS/cache/hf"
if docker container inspect "$NAME" >/dev/null 2>&1; then echo "container $NAME exists; stop it explicitly" >&2; exit 2; fi
# --network host: a port collision silently attaches the client to somebody else's server.
if ss -ltn 2>/dev/null | awk '{print $4}' | grep -qE "[:.]$PORT\$"; then echo "port $PORT busy" >&2; exit 2; fi

# GPU idle gate through the HOST docker daemon (namespace views of a scheduler exec showed no render nodes).
docker run --rm --name "$NAME-probe" --device=/dev/kfd --device=/dev/dri --entrypoint bash "$IMAGE" \
  -c 'rocm-smi --showmemuse' > "$R/gpu-before.txt" 2>&1
python3 - "$R/gpu-before.txt" "$NGPU" <<'PY'
import re, sys
s = open(sys.argv[1]).read()
x = [int(v) for v in re.findall(r'GPU Memory Allocated \(VRAM%\):\s*(\d+)', s)]
if len(x) != int(sys.argv[2]) or max(x) > 2:
    raise SystemExit(f'GPU idle gate failed: {x}; no server launched')
PY

SRC=/sglang/python/sglang
MOUNTS=(-v "$WS/source/dsa_utils_fake_fix.py:$SRC/srt/layers/attention/dsa/utils.py:ro")
if [ "$MODE" != mix ]; then
  MOUNTS+=(-v "$WS/source/kv_cache_configurator_fake_fix.py:$SRC/srt/mem_cache/kv_cache_configurator.py:ro")
  MOUNTS+=(-v "$WS/source/eagle_disaggregation_fake_fix.py:$SRC/srt/speculative/eagle_disaggregation.py:ro")
fi
if [ "$DPGRAPH_FIX" = 1 ]; then MOUNTS+=(-v "$WS/source/eagle_worker_v2_dpgraph_fix.py:$SRC/srt/speculative/eagle_worker_v2.py:ro"); fi
if [ "$CLIENT_ROOM_FIX" = 1 ]; then MOUNTS+=(-v "$WS/source/serving_fake_room_fix.py:$SRC/benchmark/serving.py:ro"); fi

PD_ARGS=()
if [ "$MODE" != mix ]; then PD_ARGS=(--disaggregation-mode decode --disaggregation-transfer-backend fake); fi
ENV=(-e "DPA_MTP_FIX=$DPA_MTP_FIX")
if [ "$MODE" = sim ]; then
  ENV+=(-e SGLANG_SIMULATE_ACC_LEN=3.61 -e SGLANG_SIMULATE_ACC_METHOD=match-expected
        -e SGLANG_SIMULATE_ACC_TOKEN_MODE=real-draft-token)
fi
DP_ARGS=(); if [ "$DPA" = 1 ]; then DP_ARGS=(--enable-dp-attention --dp-size "$TP"); fi
TUNE=()
if [ "$CUSTOM_AR" != 1 ]; then TUNE+=(--disable-custom-all-reduce); fi
if [ "$AITER_AR_FUSION" = 1 ]; then TUNE+=(--enable-aiter-allreduce-fusion); fi
if [ "$SKIP_WARMUP" = 1 ]; then TUNE+=(--skip-server-warmup); fi

# GLM-5.2-specific model flags (replace for a new model).
MODEL_ARGS=(--kv-cache-dtype fp8_e4m3 --dsa-prefill-backend flydsl --dsa-decode-backend flydsl
  --dsa-topk-backend aiter --enable-fused-qk-norm-rope --tool-call-parser glm47 --reasoning-parser glm45
  --speculative-algorithm EAGLE --speculative-num-steps 5 --speculative-eagle-topk 1 --speculative-num-draft-tokens 6)

CMD=(python3 -m sglang.launch_server --model-path "$MODEL_DIR" --served-model-name model --trust-remote-code
  --host 0.0.0.0 --port "$PORT" --tp "$TP" --ep-size "$EP" "${DP_ARGS[@]}" "${MODEL_ARGS[@]}"
  --chunked-prefill-size 32768 --mem-fraction-static "$MEM"
  --max-running-requests "$CONC" --cuda-graph-max-bs "$CGBS"
  --watchdog-timeout 1800 --enable-metrics --decode-log-interval 10
  "${PD_ARGS[@]}" "${TUNE[@]}")
printf '%q ' "${CMD[@]}" > "$R/server-command.txt"; echo >> "$R/server-command.txt"
date -u +%FT%TZ > "$R/start-time.txt"

docker run -d --name "$NAME" -w / --network host --ipc=host --shm-size 32g \
  --device=/dev/kfd --device=/dev/dri --group-add video --group-add render \
  --security-opt seccomp=unconfined --ulimit memlock=-1:-1 \
  -v "$WS:$WS" -v "$MODEL_DIR:$MODEL_DIR:ro" \
  -v "$WS/cache/jit:/jit-cache" -e AITER_JIT_DIR=/jit-cache \
  -v "$WS/cache/triton:/triton-cache" -e TRITON_CACHE_DIR=/triton-cache \
  -v "$WS/cache/torch:/torch-cache" -e TORCHINDUCTOR_CACHE_DIR=/torch-cache \
  -v "$WS/cache/hf:/hf_cache" -e HF_HOME=/hf_cache \
  -e SGLANG_OPT_USE_TOPK_V2=false -e SGLANG_TIMEOUT_KEEP_ALIVE=900 \
  -e AITER_USE_FLYDSL_MOE_SORTING=1 -e SGLANG_OPT_USE_JIT_KERNEL_GROUPED_TOPK=1 \
  -e PYTHONNOUSERSITE=1 -e PYTHONDONTWRITEBYTECODE=1 \
  "${ENV[@]}" "${MOUNTS[@]}" "$IMAGE" "${CMD[@]}" > "$R/container-id.txt"
docker inspect "$NAME" > "$R/container-inspect.json"
echo "started $NAME mode=$MODE tp=$TP ep=$EP dpa=$DPA conc=$CONC cgbs=$CGBS mem=$MEM port=$PORT"
