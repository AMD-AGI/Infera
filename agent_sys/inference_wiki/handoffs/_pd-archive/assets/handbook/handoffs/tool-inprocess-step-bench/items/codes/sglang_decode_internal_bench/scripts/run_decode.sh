#!/usr/bin/env bash
# Modified for the Infera Knowledge release. See the PD task PROMOTION.tsv.
# Run one internal-decode point inside the owned container, snapshotting exactly what ran.
# Adapted from the pack-up's scripts/run_decode.sh: the cluster job-exec wrapper and the queue/node guards
# are dropped (bare-metal host); the image-digest and owner assertions on the container are kept.
# The Infera guide checks that the result path is writable on both sides of the bind.
# It reserves each point and records the selected benchmark source only.
set -euo pipefail

TOOL_ROOT=$(cd "$(dirname "$0")/.." && pwd -P)   # this tool's root; holds bench/
BENCH_ROOT=${BENCH_ROOT:-$TOOL_ROOT}         # where bench/profile_decode.py lives
WS=${WS:-$PWD}                               # workspace for outputs; defaults to the cwd
source "$TOOL_ROOT/scripts/output_workspace.sh"

CONTAINER=${CONTAINER:-kb-glm52-decode}
IMAGE=${IMAGE:?set IMAGE to the pinned image digest (sha256:...)}
MODEL=${MODEL:-${MODEL_DIR:?set MODEL_DIR}}

DRY_RUN=0
if [[ "${1:-}" == --dry-run ]]; then DRY_RUN=1; shift; fi
if [[ $# -lt 1 ]]; then
    printf 'Usage: [CONTAINER=...] bash %s [--dry-run] ITERATION [benchmark arguments...]\n' "$0" >&2
    exit 2
fi
ITERATION=$1; shift
[[ "$ITERATION" =~ ^[A-Za-z0-9][A-Za-z0-9_-]*$ ]] || { printf 'Invalid iteration name: %s\n' "$ITERATION" >&2; exit 2; }
[[ "$CONTAINER" =~ ^kb-[A-Za-z0-9_-]+$ ]] || exit 2

OUT="$(tool3_output_root)/$ITERATION"
INNER=(python3 "$OUT/bench_snapshot/profile_decode.py" --model-path "$MODEL" "$@" --result-dir "$OUT")
printf -v INNER_CMD '%q ' "${INNER[@]}"
printf -v LIVE_LOG '%q' "$OUT/runtime.log"
CMD=(docker exec -w / "$CONTAINER" bash -lc "set -o pipefail; $INNER_CMD 2>&1 | tee $LIVE_LOG")

if [[ "$DRY_RUN" == 1 ]]; then
    printf 'Benchmark command: %s\n' "$INNER_CMD"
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
printf '%q ' "${CMD[@]}" > "$OUT/command.txt"; printf '\n' >> "$OUT/command.txt"
snapshot_tool3_source "$OUT" "$BENCH" "$SOURCE_CHECKOUT"
docker inspect "$CONTAINER" > "$OUT/container-inspect.json"

START=$(date +%s)
set +e
"${CMD[@]}" > "$OUT/console.log" 2>&1
STATUS=$?
set -e
printf '{"exit_code":%s,"launch_wall_seconds":%s}\n' "$STATUS" "$(( $(date +%s) - START ))" > "$OUT/launch_status.json"
exit "$STATUS"
