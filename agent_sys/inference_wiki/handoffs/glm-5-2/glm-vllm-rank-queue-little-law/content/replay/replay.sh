#!/bin/sh
# Regenerate the observations into a new directory under TMPDIR and compare them
# with the retained file, which stays unchanged. Exit non-zero on a difference.
set -eu
cd "$(dirname "$0")/../.."
: "${TMPDIR:?Set TMPDIR to the task's writable scratch directory before replay.}"
out=$(mktemp -d "$TMPDIR/rank-queue-replay.XXXXXX")
python3 -I -B ../../../utils/residence.py content/replay/samples.tsv.gz 1970-01-01 00:00:00 00:19:50 3.0992 --engine vllm --expect-ranks prefill=0 --expect-ranks decode=0,1,2,3 --json "$out/observations.json"
echo "Replay outputs: $out"
if cmp -s "$out/observations.json" content/replay/observations.json; then
    echo "reproduced: content/replay/observations.json"
else
    echo "DIFFERS: content/replay/observations.json"
    exit 1
fi
