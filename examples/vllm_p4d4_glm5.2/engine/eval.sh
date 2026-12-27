#!/usr/bin/env bash
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
# InferenceX's accuracy checks, run as InferenceX runs them (infx/evals/EVALS.md
# at INFERENCEX_REF), through the router from a throwaway client container of
# the same image. Run them on a deployment with real MTP acceptance.
#   1. GSM8K: `python3 -m infx.bench eval` = lm-eval chat completions, the full
#      1,319-question test set, 5-shot, greedy, EVAL_CONC requests in flight
#      (InferenceX: the curve's highest benchmark concurrency); then
#      `infx.evals.validate_scores` (floor 0.90). Output: <run>/eval/gsm8k/.
#   2. AL gate: `python3 -m infx.bench al-gate` replays the golden SPEED-Bench
#      coding prompts; the acceptance length measured from the engines'
#      counters must sit within 0.95-1.05 x the golden value for MTP_N.
#      Output: <run>/eval/al-gate/.
#
# Usage: bash engine/eval.sh     (SKIP_AL_GATE=1 for GSM8K only)
KIT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# shellcheck source=common.sh
source "$KIT/engine/common.sh"
load_run
inferencex_checkout
[[ -z "$SIM_ACCEPT_LEN" ]] || die "this deployment forces MTP acceptance ($SIM_ACCEPT_LEN): restart it with SIM_ACCEPT_LEN empty"

out="$RUN_DIR/eval"
cache="$WORK_DIR/cache/eval"
mkdir -p "$out/gsm8k" "$out/al-gate" "$out/tmp" "$cache"
metrics="http://$NODE_IP:$PREFILL_PORT/metrics,http://$NODE_IP:$DECODE_PORT/metrics"
# The image installs packages as root into its system python: the client gets
# a writable venv on top. TMPDIR stays short: AIPerf's Unix socket paths must
# fit in 107 bytes.
common=(--rm --network host --user "$(id -u):$(id -g)" -w "$IX/inferencex-e2e"
    -v "$IX:$IX:ro" -v "$MODEL:$MODEL:ro" -v "$out:$out" -v "$cache:/cache" -v "$out/tmp:/ax-tmp"
    -e HOME=/cache -e XDG_CACHE_HOME=/cache -e UV_CACHE_DIR=/cache/uv -e TMPDIR=/ax-tmp
    -e "MODEL=$MODEL" -e "MODEL_PATH=$MODEL" -e "MODEL_NAME=$SERVED_MODEL" -e MODEL_PREFIX=glm5.2
    -e FRAMEWORK=vllm -e PRECISION=fp4 -e SPEC_DECODING=mtp -e EVAL_ONLY=true -e IS_MULTINODE=true
    -e OPENAI_API_KEY=EMPTY -e RUNNER_TYPE=mi355x -e "IMAGE=$IMAGE" --entrypoint bash)
venv='python3 -m venv --system-site-packages /cache/venv >/dev/null && . /cache/venv/bin/activate && export PYTHONSAFEPATH=1 PYTHONPATH=$PWD'

echo "===== GSM8K at concurrency $EVAL_CONC ====="
g_rc=0
docker run --name "$CTR-eval" "${common[@]}" "$IMAGE" -c "$venv && \
    python3 -m infx.bench eval --endpoint '$ROUTER_URL' --concurrency '$EVAL_CONC' --stage-to '$out/gsm8k' && \
    python3 -m infx.evals.validate_scores --meta-env '$out/gsm8k/meta_env.json' --results-glob '$out/gsm8k/results*.json'" \
    2>&1 | tee "$out/gsm8k.log" || g_rc=$?

a_rc=skipped
if [[ "${SKIP_AL_GATE:-0}" != 1 ]]; then
    echo "===== AL gate (MTP_N=$MTP_N, golden $(golden_al "$MTP_N")) ====="
    a_rc=0
    docker run --name "$CTR-eval" "${common[@]}" -e AL_GATE=true \
        -e AL_GATE_CURVE=glm-5.2-fp8__mtp__native__default-default -e "AL_GATE_DRAFT_TOKENS=$MTP_N" \
        -e "AL_GATE_DATASET=$out/al-gate/speedbench_coding.jsonl" -e "AL_GATE_OUTPUT_DIR=$out/al-gate" \
        -e THINKING_MODE=thinking_on -e RESULT_FILENAME=al_gate -e "SERVED_MODEL_NAME=$SERVED_MODEL" \
        -e "AIPERF_SERVER_URL=$ROUTER_URL" -e "AIPERF_SERVER_METRICS_URLS=$metrics" \
        "$IMAGE" -c "$venv && python3 -m infx.bench.speedbench --output-dir '$out/al-gate' && python3 -m infx.bench al-gate" \
        2>&1 | tee "$out/al-gate.log" || a_rc=$?
    # The gate itself is report-only (exits 0 below or above the band, or without
    # counters): require its verdict.
    verdict="$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1])).get("status", "missing"))' \
        "$out/al-gate/al_gate_al_gate.json" 2>/dev/null || echo missing)"
    echo "AL gate verdict: $verdict"
    [[ "$a_rc" != 0 || "$verdict" == pass ]] || a_rc=1
fi
echo "gsm8k_rc=$g_rc al_gate_rc=$a_rc" | tee "$out/eval-rc.txt"
[[ "$g_rc" == 0 && "$a_rc" != [1-9]* ]]
