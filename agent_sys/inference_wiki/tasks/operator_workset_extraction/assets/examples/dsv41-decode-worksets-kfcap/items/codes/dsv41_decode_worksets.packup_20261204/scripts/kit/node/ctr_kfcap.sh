#!/bin/bash
# INSIDE the image (detached container `wiki-artifact-dsv41kf-kfcap`, GPUs 4-7, started by launch_node.sh): capture job #1 for
# the MoE routing + indexer worksets. 1) stage the model to node-local disk (same rule/path as stage_model.sh of the
# contributor repro kit: skip when .complete matches), 2) real-text DSPARK decode with the D engine's flags and CUDA graphs
# off (capture/kfcap_engine.py, hooks capture/sitecustomize.py), 3) mark DONE (node-local + NFS) for the chained MoE /
# indexer campaigns and the burn waiter. Writes only under $FR, $MODEL and $NS. Deletes nothing.
set -uo pipefail
: "${FR:?}"; : "${NS:?}"; : "${KFCAP:?}"; : "${MODEL:?}"; : "${MODEL_SRC:?}"; : "${KFCAP_HF_HOME:?}"
export HOME=$FR/home TMPDIR=$FR/tmp PYTHONDONTWRITEBYTECODE=1 TRITON_CACHE_DIR=$FR/cache/triton_kfcap
K=$FR/kit
mkdir -p "$KFCAP" "$NS/kfcap"
st() { echo "$(date -u +%FT%TZ) $*" | tee -a "$KFCAP/kfcap.log" > "$NS/kfcap/phase.txt"; }
[ -f "$KFCAP/DONE" ] && { st "DONE already present (nothing to do)"; exit 0; }
# model source: MODEL_SRC (first-hand e2e kit path) else MODEL_SRC_ALT (11-20 handoff note); must have config.json and
# every safetensors shard its index names
pick_src() {
  local c
  for c in "$MODEL_SRC" "${MODEL_SRC_ALT:-}"; do
    [ -n "$c" ] && [ -f "$c/config.json" ] || continue
    local idx=$c/model.safetensors.index.json n_want n_have
    n_have=$(ls "$c"/*.safetensors 2>/dev/null | wc -l)
    n_want=$([ -f "$idx" ] && python3 -c 'import json,sys; print(len(set(json.load(open(sys.argv[1]))["weight_map"].values())))' "$idx" || echo "$n_have")
    if [ "$n_have" -gt 0 ] && [ "$n_have" = "$n_want" ]; then echo "$c $n_have"; return 0; fi
    echo "model source $c: config.json present, shards $n_have of $n_want" >&2
  done
  return 1
}
src=$(pick_src) || { st "MODEL_SRC_FAIL neither $MODEL_SRC nor ${MODEL_SRC_ALT:-<unset>} has config.json + all shards"; exit 2; }
MODEL_SRC=${src% *}
st "model source $MODEL_SRC (${src##* } shards)"
want=$(find "$MODEL_SRC" -type f ! -path '*/.cache/*' -printf '%s\n' | awk '{s += $1} END {print s}')
if [ -f "$MODEL/.complete" ] && [ "$(cat "$MODEL/.complete")" = "$want" ]; then
  st "model already staged at $MODEL"
else
  st "MODEL_COPY $MODEL_SRC -> $MODEL ($((want / 1000000000)) GB; 24 parallel cp)"
  mkdir -p "$MODEL"
  (cd "$MODEL_SRC" && find . -type d ! -path './.cache*' -printf '%P\n' | while read -r d; do [ -n "$d" ] && mkdir -p "$MODEL/$d"; done)
  (cd "$MODEL_SRC" && find . -type f ! -path './.cache/*' -printf '%P\n') | xargs -P 24 -I{} cp --preserve=timestamps "$MODEL_SRC/{}" "$MODEL/{}"
  got=$(find "$MODEL" -type f ! -name .complete -printf '%s\n' | awk '{s += $1} END {print s}')
  [ "$got" = "$want" ] || { st "MODEL_COPY_FAIL ($got of $want bytes)"; exit 2; }
  echo "$want" > "$MODEL/.complete"
fi
st "ENGINE capture run (waves ${KFCAP_WAVES:-default})"
ENG=(--model-path "$MODEL" --trust-remote-code --speculative-algorithm DSPARK --speculative-dspark-block-size 5
     --enforce-shared-experts-fusion --fp8-gemm-backend aiter --cuda-graph-backend-prefill disabled
     --enable-decoder-swa-bounded-replay --engram-config '{"placement":"cpu"}' --tensor-parallel-size 4
     --attn-dp-size 4 --expert-parallel-size 4 --enable-dp-lm-head --enable-dp-attention-local-control-broadcast
     --mem-fraction-static 0.84 --swa-prefix-tails 0 --max-running-requests 1024 --chunked-prefill-size 65536
     --disable-decode-cuda-graph --watchdog-timeout 3600)
PYTHONPATH=$K/capture${PYTHONPATH:+:$PYTHONPATH} MAINTAINER_KFCAP_DIR=$KFCAP \
  MAINTAINER_KFCAP_IDX_ROWS=${KFCAP_IDX_ROWS:-6,12,24,48,72,96,120,144,192,240} MAINTAINER_KFCAP_IDX_N=${KFCAP_IDX_N:-1} \
  python3 -P "$K/capture/kfcap_engine.py" --out "$KFCAP" --hf-home "$KFCAP_HF_HOME" ${KFCAP_WAVES:+--waves $KFCAP_WAVES} \
  -- "${ENG[@]}" >> "$KFCAP/kfcap.log" 2>&1
rc=$?
nr=$(ls "$KFCAP"/route.*.pt 2>/dev/null | wc -l); ni=$(ls "$KFCAP"/idx.*.pt 2>/dev/null | wc -l)
# provenance: every case's source is this real-text infer_engine run; waves that did not finish are listed so missing
# long-L indexer shapes can be filled from tool3 (random-token prefixes; cases then must say so)
python3 - "$KFCAP" > "$NS/kfcap/PROVENANCE.md" 2>&1 <<'PY'
import json, pathlib, sys, collections
d = pathlib.Path(sys.argv[1])
log = json.loads((d / "kfcap_engine.json").read_text()) if (d / "kfcap_engine.json").is_file() else {"waves": []}
print("# kfcap provenance: source = in-process sglang.Engine (infer_engine.py pattern), D flags, real AgentX text")
print("waves finished (L:n, prefill s, decode s):", [(w["L"], w["n"], round(w["prefill_s"]), round(w["decode_s"])) for w in log["waves"]])
c = collections.Counter((p.name.split(".")[1], p.name.split(".")[4]) for p in d.glob("idx.*.pt"))
print("indexer chains by (kind, max compressed length):", dict(sorted(c.items())))
print("routing row counts:", sorted(int(p.name.split(".R")[1][:-3]) for p in d.glob("route.*.pt")))
PY
if [ "$nr" -gt 0 ] && [ "$ni" -gt 0 ]; then
  [ "$rc" = 0 ] || st "PARTIAL engine rc=$rc: using what was captured (see $NS/kfcap/PROVENANCE.md)"
  python3 "$K/capture/route_convert.py" "$KFCAP" "$KFCAP/routing_preview.pt" > "$NS/kfcap/routing_stats.md" 2>&1
  du -sh "$KFCAP" > "$NS/kfcap/size.txt"
  touch "$KFCAP/DONE" "$NS/kfcap/DONE"
  st "DONE route files $nr, indexer chains $ni"
else
  st "CAPTURE_FAIL rc=$rc route files $nr indexer chains $ni (see $KFCAP/kfcap.log)"
  exit 3
fi
