#!/usr/bin/env bash
# Excerpt: replay a VARIABLE AgentX trace (InferenceX 6d6d296c / AIPerf 754356e9, Chat API) against a fake-input
# decode server. Desensitized from the GLM-5.2 follow-up (2026-09-10, TP4/EP4/DP1, c1, 600 s window).
# What matters: (1) the fake bootstrap fields must be forwarded EXPLICITLY into `docker exec` (setting
# AIPERF_EXTRA_INPUTS in the invoking shell was not enough: the InferenceX wrapper did not pass it through);
# (2) live fake outputs must not feed later turns (recorded history only); (3) a guard in AIPerf
# endpoints/openai_chat.py rejects per-turn overrides of bootstrap_* (turn.extra_body overrides endpoint.extra).
set -euo pipefail
WS=${WS:?workspace}; ROUND=${1:?round}; CONC=${2:-1}; DURATION=${3:-120}
NAME=${NAME:?fake decode container}; PORT=${PORT:-31826}; MODEL_DIR=${MODEL_DIR:?model dir}
OUT="$WS/rounds/$ROUND"; mkdir -p "$OUT"
FAKE_HOST=$(docker exec "$NAME" env PYTHONPATH=/sglang/python python3 -c \
  'from sglang.srt.disaggregation.utils import FAKE_BOOTSTRAP_HOST as h; print(h)')
# Assert the server is what the label says before sending traffic.
curl -fsS "http://127.0.0.1:$PORT/server_info" > "$OUT/server-info.json"
python3 - "$OUT/server-info.json" "$CONC" <<'PY'
import json, sys
a = json.load(open(sys.argv[1])); a = a.get('server_args', a)
assert a['disaggregation_mode'] == 'decode' and a['disaggregation_transfer_backend'] == 'fake'
assert not a['enable_hierarchical_cache'] and int(a['max_running_requests']) == int(sys.argv[2])
PY
# AIPerf builds a Unix IPC socket path under TMPDIR; a long workspace path exceeded the limit -> mount a short
# /ax-tmp in the SERVER container at launch (-v "$WS/cache/client-tmp:/ax-tmp").
docker exec \
  -e GLM52_FAKE_AGENTX=1 -e GLM52_FAKE_AGENTX_AUDIT_DIR="$OUT" \
  -e AIPERF_EXTRA_INPUTS="bootstrap_host:${FAKE_HOST} bootstrap_room:0" \
  -e AIPERF_DATASET_WEKA_LIVE_ASSISTANT_RESPONSES=0 \
  -e MODEL="$MODEL_DIR" -e TP=4 -e EP_SIZE=4 -e DP_ATTENTION=false -e SPEC_DECODING=mtp \
  -e CONC="$CONC" -e DURATION="$DURATION" -e PORT="$PORT" \
  -e AIPERF_SERVER_METRICS_URLS="http://localhost:$PORT/metrics" \
  -e AIPERF_WARMUP_REQUESTS_PER_LANE=1 -e AIPERF_UNSAFE_OVERRIDE=true \
  -e TMPDIR=/ax-tmp -e AGENTIC_OUTPUT_DIR="$OUT" -e RESULT_FILENAME="agentx_conc$CONC" \
  "$NAME" bash -c 'set -e; out=$1; ix=$2
      source "$ix/benchmarks/benchmark_lib.sh"
      resolve_trace_source; build_replay_cmd "$out"; run_agentic_replay_and_write_outputs "$out"' \
  _ "$OUT" "$WS/client/InferenceX"
# Note: the pinned AgentX scenario injects ignore_eos=true; per-turn budgets stay variable.
# Note: bootstrap_room:0 is fine only without DP attention (see client_fake_room.excerpt.py.txt).
# Afterwards: do not trust the raw AIPerf aggregate alone (disagg=false label, rank-summed KV pool,
# cancelled request dropped, completed-request span != phase wall). Recompute from per-request audit records.
