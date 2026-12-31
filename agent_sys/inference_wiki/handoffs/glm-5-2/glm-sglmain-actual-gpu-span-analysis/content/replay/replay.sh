#!/bin/sh
# Regenerate each observation file into a new directory under TMPDIR and compare
# it with the retained file, which stays unchanged. Exit non-zero on a difference.
set -eu
cd "$(dirname "$0")/../.."
wiki=$(cd ../../.. && pwd)
: "${TMPDIR:?Set TMPDIR to the task's writable scratch directory before replay.}"
out=$(mktemp -d "$TMPDIR/gpu-span-replay.XXXXXX")
status=0
for input in content/replay/*.trace.json; do
    base=${input%.trace.json}
    output="$out/${base##*/}-observations.json"
    python3 -I -B "$wiki/utils/profile_spans.py" "$input" --config "${base}-config.json" --json "$output"
    if cmp -s "$output" "${base}-observations.json"; then
        echo "reproduced: ${base}-observations.json"
    else
        echo "DIFFERS: ${base}-observations.json"
        status=1
    fi
done
echo "Replay outputs: $out"
exit "$status"
