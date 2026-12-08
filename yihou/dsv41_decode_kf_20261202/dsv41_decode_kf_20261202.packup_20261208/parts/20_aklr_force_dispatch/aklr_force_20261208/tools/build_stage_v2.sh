#!/usr/bin/env bash
# build_stage_v2.sh: assemble the NFS force dir v2 layout (force_20261208b) locally, in a NEW dir
# /var/tmp/yihou/aklr_force_20261208/stage_v2_<stamp>/force_20261208b, from this workspace + the scratch bundle (same bundle
# as v1); prints the stage path. Never deletes.
set -euo pipefail
F=$(cd "$(dirname "$0")/.." && pwd); S=/var/tmp/yihou/aklr_force_20261208
ST=$S/stage_v2_$(date -u +%Y%m%d-%H%M%S)/force_20261208b; mkdir -p "$ST/src"
tar -C "$F" -c kit_force_v2 measured_rid6 measured_merged measured_force measured_rid6.sha256 measured_merged.sha256 measured_force.sha256 \
  tools sim_dispatch.out.json RUNPLAN.md | tar -C "$ST" -x
cp "$S/aklr_force_20261208.bundle" "$S/aklr_force_20261208.heads" "$ST/src/"
(cd "$ST" && find . -type f ! -name SHA256SUMS | sort | xargs sha256sum > SHA256SUMS)
echo "$ST"
