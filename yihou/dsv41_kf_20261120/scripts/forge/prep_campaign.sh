#!/bin/bash
# Build one campaign dir under $FORGE_ROOT/runs/<op>/engine, following agent-sys-kernel-forge 30_run_forge.sh:
# an isolated git workspace holding the editable baseline module at the edit_target path (aiter/ops/mega_mhc.py,
# seeded from the Definition's `baseline`) AND the protected workset harness at engine/.infera_forge_workset.
# The generated forge_driver.py measures <its workset's parent>/aiter/ops/mega_mhc.py only when its workset dir is
# named .infera_forge_workset; with the workset outside the engine it timed the baseline against itself
# (2026-11-24: every KEEP of the first campaigns was noise). usage: prep_campaign.sh OP
set -euo pipefail
OP=${1:?op}; R=${FORGE_ROOT:?}; C=$R/runs/$OP; E=$C/engine
mkdir -p "$C"
if [ ! -d "$E/.git" ]; then
  mkdir -p "$E/aiter/ops"
  cp -a "$R/ws" "$E/.infera_forge_workset"
  python3 - "$E/.infera_forge_workset/definitions/mhc/$OP.json" "$E/aiter/ops/mega_mhc.py" <<'PY'
import json, sys
open(sys.argv[2], "w").write(json.load(open(sys.argv[1]))["baseline"])
PY
  git -C "$E" init -q
  git -C "$E" config user.name "${GIT_AUTHOR_NAME:-yihou}"
  git -C "$E" config user.email "${GIT_AUTHOR_EMAIL:-yihou@amd.com}"
  git -C "$E" config commit.gpgsign false
  # driver-adjacent invocation_spec.json + /forge_experiments/ and /.stop in .git/info/exclude
  python3 "$R/prepare_forge_workspace.py" --workspace "$E" --operator "$OP"
  printf '__pycache__/\n*.pyc\n*.log\nbuild/\n' >> "$E/.git/info/exclude"
  git -C "$E" add -A
  git -C "$E" commit -q -m "baseline: aiter mega_mhc (image 9c1d45c2) + workset run() + protected harness"
  git -C "$E" checkout -q -b "forge/$OP"
fi
echo "$C"
