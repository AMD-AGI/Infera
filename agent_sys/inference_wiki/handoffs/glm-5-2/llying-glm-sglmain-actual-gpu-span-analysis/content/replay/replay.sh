#!/bin/sh
set -eu
cd "$(dirname "$0")/../.."
wiki=$(cd ../../.. && pwd)
for input in content/replay/*.trace.json; do
    base=${input%.trace.json}
    python3 -I "$wiki/utils/profile_spans.py" "$input" --config "${base}-config.json" --json "${base}-observations.json"
done
