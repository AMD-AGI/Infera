#!/usr/bin/env bash
# calib_smoke.sh [lcp=$CAL_LCP] [gpu=0]  (node host side; gap_pass.sh step calib_smoke; blocking, <= 15 min, ONE GPU)
# 1-GPU torch CUDA-graph probe of the fork json-tool in the AKLR run image with exactly the D mounts/env of the arms
# (fork SDK bind-mounted read-only over every image librocprofiler-sdk.so.1 listed in image_facts.env, LD_LIBRARY_PATH =
# /calib/build/lib + the image's). Gating: probe mode window must PASS validate_probe.py (G1-G5: replays visible with
# the same K >= 3 kernels each, phase rule, stop works, names, timing). Mode capture is informative only.
# Output $LCP/out/smoke-<stamp>/ (smoke.log, validate-*.json). Exit 0 = PASS. Never deletes.
set -uo pipefail
K=$(cd "$(dirname "$0")/../.." && pwd); source "$K/env.sh"
LCP=${1:-$CAL_LCP}; G=${2:-${SMOKE_GPU:-0}}   # v3b: default GPU 0 (GPUs 6,7 carry the idle-guard burn)
F=$LCP/image_facts.env
[ -f "$LCP/build/BUILD_OK" ] && [ -f "$F" ] || { say "calib_smoke: no build at $LCP"; exit 1; }
IMG_LD=$(grep -m1 '^IMG_LD_LIBRARY_PATH=' "$F" | cut -d= -f2-); SOS=$(grep -m1 '^SDK_SO_REAL=' "$F" | cut -d= -f2-)
FORK=$(grep -m1 '^FORK_SO=' "$F" | cut -d= -f2-)
S=$(stamp); O=$LCP/out/smoke-$S; mkdir -p "$O"
docker_common "yihou-dsv41-aklr-calib-smoke-$S" "$G"
for so in $SOS; do DOCKER_ARGS+=(-v "$FORK:$so:ro"); done
DOCKER_ARGS+=(-v "$LCP:/lcp" -v "$K/calib:/kitcal:ro" -e OUT="/lcp/out/smoke-$S" -e PYTHONNOUSERSITE=1 -e TMPDIR="/lcp/out/smoke-$S"
  -e LD_LIBRARY_PATH="/lcp/build/lib${IMG_LD:+:$IMG_LD}" -e HOME="/lcp/out/smoke-$S")
say "calib_smoke: GPU $G, mounts over: $SOS"
timeout 900 docker run --rm --ulimit core=0 "${DOCKER_ARGS[@]}" --entrypoint bash "$IMG" /kitcal/node/in_container_smoke.sh > "$O/smoke.log" 2>&1; rc=$?
say "calib_smoke: rc=$rc ($O/smoke.log): $(grep -E '^(window|capture|multiwin)' "$O/smoke.log" | tr '\n' ' ')"
exit $rc
