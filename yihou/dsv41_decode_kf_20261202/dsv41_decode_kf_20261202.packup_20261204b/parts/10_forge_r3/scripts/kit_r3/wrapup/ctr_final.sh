#!/bin/bash
# INSIDE the remeasure container (root). usage: ctr_final.sh OP GPU
# Fresh sealed re-measure of the op's Forge best (engine HEAD) on GPU into $FR/remeasure_final/$OP. Deletes nothing.
set -uo pipefail
: "${FR:?}"; : "${NS:?}"
OP=$1; export HIP_VISIBLE_DEVICES=$2
export HOME=$FR/home TMPDIR=$FR/tmp PATH=$FR/venv/bin:$FR/home/.local/bin:$PATH PYTHONDONTWRITEBYTECODE=1
export FORGE_PYTHON=$FR/venv/bin/python TRITON_CACHE_DIR=$FR/cache/triton_final_$2
K=$FR/kit; E=$FR/runs/$OP/engine; WS=$FR/runs/$OP/ws
sha=$(git -C "$E" rev-parse HEAD); D=$FR/remeasure_final/$OP/$sha
mkdir -p "$D/src" "$NS/remeasure_final"
git -C "$E" archive "$sha" | tar -x -C "$D/src"
entry=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["entry"])' "$D/src/EDITABLE_SOURCES.json")
git -C "$E" show --stat --format='%H %s' "$sha" > "$D/commit.txt" 2>&1
ts() { date -u +%FT%TZ; }
if ! "$WS/run_correctness.sh" --impl "$D/src/$entry" --json "$D/cand_corr.json" > "$D/corr.log" 2>&1; then
  echo "$(ts) $OP ${sha:0:10} FINAL correctness FAILED" >> "$NS/remeasure_final/FINAL.log"; exit 1; fi
"$WS/run_performance.sh" --json "$D/base1.json" > "$D/base1.log" 2>&1 \
 && "$WS/run_performance.sh" --impl "$D/src/$entry" --json "$D/cand.json" > "$D/cand.log" 2>&1 \
 && "$WS/run_performance.sh" --json "$D/base2.json" > "$D/base2.log" 2>&1 \
 || { echo "$(ts) $OP ${sha:0:10} FINAL perf run FAILED" >> "$NS/remeasure_final/FINAL.log"; exit 1; }
python3 "$K/node/kfkit.py" compare "$D/base1.json" "$D/cand.json" "$D/base2.json" "$D/cand_corr.json" "$D/compare.json" > "$D/compare.log" 2>&1
cp "$D/compare.json" "$NS/remeasure_final/${OP}_${sha:0:10}.json"
echo "$(ts) $OP ${sha:0:10} GPU$2 | $(tail -1 "$D/compare.log")" >> "$NS/remeasure_final/FINAL.log"
