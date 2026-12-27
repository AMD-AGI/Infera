#!/usr/bin/env bash
# Modified for the Infera Knowledge release. See the PD task PROMOTION.tsv.
# Run ONE profiled internal-decode point inside the owned container, snapshotting what ran.
#
# Modelled on the earlier TP8/EP8/DPA C128 workspace's scripts/run_decode.sh: same
# image-digest + owner assertions, same code snapshot, same launch_status.json, same refusal
# to clobber an existing iteration directory. Differences: the measurement knobs are pinned
# to the packup's C=256 EP8 point and --profile is added.
# The Infera guide checks that the result path is writable on both sides of the bind.
# It reserves each point and records the selected benchmark source only.
#
# A profiled run is NOT a performance measurement. TPOT / throughput from the emitted
# result_kb.json must not be quoted as performance; use the non-profiled packup numbers.
#
# Usage:
#   bash run_profile.sh [--dry-run] ITERATION [extra benchmark args...]
# Environment overrides (all optional):
#   CONC=256 ISL=70000 OSL=10000 ACCEPT=3.61 MEMFRAC=0.85 WARMUP=10
#   MAX_STEPS=40 PROFILE_START=20 PROFILE_NUM=5 PROFILE_RANKS=0 EP_SIZE=8
#   GRAPH=on|off          off appends --disable-cuda-graph
#   GRAPH_PACKET_CAPTURE  when set, exported as DEBUG_CLR_GRAPH_PACKET_CAPTURE
#   CAPTURE_PROFILE=1     adds --enable-profile-cuda-graph --profile-graph-capture-trace
set -euo pipefail

TOOL_ROOT=$(cd "$(dirname "$0")/.." && pwd -P)   # this tool's root; holds bench/
BENCH_ROOT=${BENCH_ROOT:-$TOOL_ROOT}         # where bench/profile_decode.py lives
WS=${WS:-$PWD}                               # workspace for outputs; defaults to the cwd
source "$TOOL_ROOT/scripts/output_workspace.sh"

CONTAINER=${CONTAINER:-kb-glm52-decode}
IMAGE=${IMAGE:?set IMAGE to the pinned image digest (sha256:...)}
MODEL=${MODEL:-${MODEL_DIR:?set MODEL_DIR}}

# Measurement knobs: the packup's C=256 EP8 point, unchanged. Only --max-steps is reduced,
# which is what makes a profiling run affordable; it does not alter the measurement basis.
CONC=${CONC:-256}
ISL=${ISL:-70000}
OSL=${OSL:-10000}
ACCEPT=${ACCEPT:-3.61}
MEMFRAC=${MEMFRAC:-0.85}
WARMUP=${WARMUP:-10}
EP_SIZE=${EP_SIZE:-8}
MAX_STEPS=${MAX_STEPS:-40}
PROFILE_START=${PROFILE_START:-20}
PROFILE_NUM=${PROFILE_NUM:-5}
PROFILE_RANKS=${PROFILE_RANKS:-0}
GRAPH=${GRAPH:-on}

DRY_RUN=0
if [[ "${1:-}" == --dry-run ]]; then DRY_RUN=1; shift; fi
if [[ $# -lt 1 ]]; then
    printf 'Usage: [CONC=...] [GRAPH=on|off] bash %s [--dry-run] ITERATION [benchmark arguments...]\n' "$0" >&2
    exit 2
fi
ITERATION=$1; shift
[[ "$ITERATION" =~ ^[A-Za-z0-9][A-Za-z0-9_-]*$ ]] || { printf 'Invalid iteration name: %s\n' "$ITERATION" >&2; exit 2; }
[[ "$CONTAINER" =~ ^kb-[A-Za-z0-9_-]+$ ]] || exit 2
(( CONC % 8 == 0 )) || { printf 'CONC must be divisible by dp_size=8: %s\n' "$CONC" >&2; exit 2; }
# MAX_STEPS=0 means "run the full OSL" (profile_decode.py's own semantics), so it always
# covers the window; only a positive bound has to reach past it.
(( MAX_STEPS == 0 || MAX_STEPS >= PROFILE_START + PROFILE_NUM )) || {
    printf 'MAX_STEPS=%s ends before the profile window closes at %s\n' "$MAX_STEPS" "$((PROFILE_START + PROFILE_NUM))" >&2; exit 2; }

OUT="$(tool3_output_root)/$ITERATION"

ARGS=(--tp-size 8 --ep-size "$EP_SIZE" --enable-dp-attention
      --batch-size "$CONC" --max-running-requests "$CONC"
      --input-len "$ISL" --output-len "$OSL" --accept-length "$ACCEPT"
      --warmup-steps "$WARMUP" --max-steps "$MAX_STEPS"
      --enable-aiter-allreduce-fusion --enable-fused-qk-norm-rope
      --mem-fraction-static "$MEMFRAC"
      --profile --profile-start-step "$PROFILE_START" --profile-num-steps "$PROFILE_NUM"
      --profile-ranks "$PROFILE_RANKS")
[[ "$GRAPH" == off ]] && ARGS+=(--disable-cuda-graph)
[[ "${CAPTURE_PROFILE:-0}" == 1 ]] && ARGS+=(--enable-profile-cuda-graph --profile-graph-capture-trace)

INNER=(python3 "$OUT/bench_snapshot/profile_decode.py" --model-path "$MODEL" "${ARGS[@]}" "$@" --result-dir "$OUT")
printf -v INNER_CMD '%q ' "${INNER[@]}"
PREFIX=""
if [[ -n "${GRAPH_PACKET_CAPTURE:-}" ]]; then
    printf -v PREFIX 'export DEBUG_CLR_GRAPH_PACKET_CAPTURE=%q; ' "$GRAPH_PACKET_CAPTURE"
fi
if [[ "${CAPTURE_PROFILE:-0}" == 1 ]]; then
    # decode_cuda_graph_runner._post_process_after_profile() dumps
    # `cuda_graph_runner_memory_usage.pickle` into the CWD unconditionally. With the
    # usual `-w /` that is EPERM for a non-root user and kills capture outright, so
    # capture-profile runs get a writable CWD. All eight ranks write that one filename,
    # so the surviving pickle belongs to whichever rank wrote last; the per-rank
    # key_averages tables go to runtime.log and the capture traces are rank-namespaced.
    printf -v PREFIX '%scd %q; ' "$PREFIX" "$OUT/graph_capture_cwd"
fi
printf -v LIVE_LOG '%q' "$OUT/runtime.log"
# runtime.log carries multi-megabyte single-line tqdm bars: write it to a file, never a pipe to tail.
CMD=(docker exec -w / "$CONTAINER" bash -lc "set -o pipefail; ${PREFIX}$INNER_CMD > $LIVE_LOG 2>&1")

if [[ "$DRY_RUN" == 1 ]]; then
    printf 'Benchmark command: %s%s\n' "$PREFIX" "$INNER_CMD"
    printf '%q ' "${CMD[@]}"; printf '\n'; exit 0
fi

# Assert the container really is the pinned image and ours, before anything is measured.
IMAGE_ID=$(tool3_image_id "$IMAGE")
test "$(docker inspect -f '{{.Image}}' "$CONTAINER")" = "$IMAGE_ID"
test "$(docker inspect -f '{{index .Config.Labels "owner"}}' "$CONTAINER")" = "$USER"
check_tool3_output_mount "$CONTAINER" "$OUT"
BENCH=$(cd -- "$BENCH_ROOT/bench" && pwd -P)
test -f "$BENCH/profile_decode.py"
SOURCE_CHECKOUT=$(tool3_source_checkout "$BENCH")
reserve_tool3_iteration "$OUT"
[[ "${CAPTURE_PROFILE:-0}" == 1 ]] && mkdir -p "$OUT/graph_capture_cwd"
printf '%q ' "${CMD[@]}" > "$OUT/command.txt"; printf '\n' >> "$OUT/command.txt"
snapshot_tool3_source "$OUT" "$BENCH" "$SOURCE_CHECKOUT"
docker inspect "$CONTAINER" > "$OUT/container-inspect.json"
printf '{"graph":"%s","conc":%s,"ep_size":%s,"max_steps":%s,"profile_start":%s,"profile_num":%s,"graph_packet_capture":"%s","capture_profile":"%s"}\n' \
    "$GRAPH" "$CONC" "$EP_SIZE" "$MAX_STEPS" "$PROFILE_START" "$PROFILE_NUM" \
    "${GRAPH_PACKET_CAPTURE:-unset}" "${CAPTURE_PROFILE:-0}" > "$OUT/profile_run_knobs_kb.json"

START=$(date +%s)
# Positive start marker, not only a failure record: without this, "no news" from outside is
# indistinguishable between "still running" and "died before launch". launch_status.json only
# appears on exit, so a run that never starts leaves no trace in the iteration dir at all.
printf '{"started_at":"%s","started_epoch":%s,"pid":%s,"graph":"%s","conc":%s,"max_steps":%s,"profile_window":[%s,%s]}\n' \
    "$(date -Is)" "$START" "$$" "$GRAPH" "$CONC" "$MAX_STEPS" "$PROFILE_START" "$((PROFILE_START + PROFILE_NUM))" \
    > "$OUT/launch_started.json"
set +e
"${CMD[@]}" > "$OUT/console.log" 2>&1
STATUS=$?
set -e
printf '{"exit_code":%s,"launch_wall_seconds":%s,"is_performance_measurement":false}\n' \
    "$STATUS" "$(( $(date +%s) - START ))" > "$OUT/launch_status.json"
exit "$STATUS"
