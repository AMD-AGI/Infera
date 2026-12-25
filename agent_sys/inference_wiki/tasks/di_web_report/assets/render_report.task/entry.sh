#!/bin/sh
# SPDX-License-Identifier: Apache-2.0
set -eu

asset_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
output="${AGENT_SYS_OUTPUT_WEB_REPORT:?set the handoff output directory}"
items="$output/items"

mkdir -p "$items/result" "$items/env" "$items/script"
cp "$asset_dir/handoff.md" "$output/README.md"
cp "$asset_dir/sweep.csv" "$items/result/sweep.csv"
cp "$asset_dir/evidence.json" "$items/result/evidence.json"
cp "$asset_dir/render.py" "$items/script/render.py"
cp "$asset_dir/reproduce.sh" "$items/command"
chmod +x "$items/command"
{
    printf "# Producing environment\n\n"
    printf "Run date (UTC) %s\n\n" "$(date -u +%F)"
    printf "CPU architecture %s\n\n" "$(uname -m)"
    python3 -VV
} > "$items/env/environment.md"
"$items/command" "$items/result"
