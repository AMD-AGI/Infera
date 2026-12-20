#!/usr/bin/env bash
# Drive a fake-input decode server with SGLang's own serving benchmark (`--fake-prefill`), exact ISL/OSL.
# Runs INSIDE the server container (PYTHONPATH=/sglang/python: the editable package failed to import otherwise),
# detached, with console output tee'd to the round dir so a dropped scheduler session does not lose the run.
#
#   WS=... ROUND=r09 NAME=fake-decode-r09 ISL=10000 OSL=500 N=128 CONC=16 bash bench_fake_decode.sh
#   # DPA server with the client room fix mounted: add FAKE_DP_SIZE=8
#
# Dataset: a LOCAL synthetic prompt file avoids a ShareGPT download; `--tokenize-prompt` + `--random-range-ratio 1`
# force every prompt to exactly ISL tokens. The client does NOT resample beyond the file: a 160-entry file
# silently caps --num-prompts at 160 (paid for twice at C=256). Size the file >= N + warmup.
set -euo pipefail
WS=${WS:?workspace root}
ROUND=${ROUND:?round name}
NAME=${NAME:?server container name}
MODEL_DIR=${MODEL_DIR:?model dir}
ISL=${ISL:-10000}; OSL=${OSL:-500}; N=${N:-128}; CONC=${CONC:-16}; WARMUP=${WARMUP:-16}
PORT=${PORT:-31816}
FAKE_DP_SIZE=${FAKE_DP_SIZE:-0}
DATASET=${DATASET:-$WS/reference/synthetic_prompts_512.json}
R="$WS/rounds/$ROUND"; mkdir -p "$R"
[[ ! -e "$R/benchmark.jsonl" ]] || { echo "refusing to overwrite $R/benchmark.jsonl" >&2; exit 2; }
NENT=$(python3 -c 'import json,sys; print(len(json.load(open(sys.argv[1]))))' "$DATASET")
if [ "$NENT" -lt "$((N + WARMUP))" ]; then echo "dataset has $NENT entries < N+WARMUP; repeat entries first" >&2; exit 2; fi

CMD=(python3 -m sglang.benchmark.serving --backend sglang --host 127.0.0.1 --port "$PORT"
  --model "$MODEL_DIR" --dataset-name random --dataset-path "$DATASET"
  --tokenize-prompt --random-input-len "$ISL" --random-output-len "$OSL" --random-range-ratio 1
  --num-prompts "$N" --max-concurrency "$CONC" --warmup-requests "$WARMUP"
  --fake-prefill --output-details --output-file "$R/benchmark.jsonl")
printf '%q ' "${CMD[@]}" > "$R/benchmark-command.txt"; echo >> "$R/benchmark-command.txt"
docker exec -d -e PYTHONPATH=/sglang/python -e PYTHONDONTWRITEBYTECODE=1 -e FAKE_DP_SIZE="$FAKE_DP_SIZE" "$NAME" \
  bash -lc "set -o pipefail; $(printf '%q ' "${CMD[@]}") > $(printf '%q' "$R/bench-console.log") 2>&1; \
            echo \$? > $(printf '%q' "$R/bench-exit-code.txt")"
echo "benchmark started detached; watch $R/bench-console.log, then: docker logs $NAME > $R/server-final.log 2>&1"
