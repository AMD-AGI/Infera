#!/usr/bin/env bash
# calib_build_only.sh  (node side, via launch.sh <job> calib_build_only.sh; gap kit v3b, 2026-12-09)
# CPU-only build of the calibrated rocprofiler-sdk fork into $CAL_LCP, safe to run NEXT TO a running pass:
#   - no GPU devices (calib_build.sh's container has no --device), no wait for / no look at other passes or containers,
#     touches only its own container yihou-dsv41-aklr-calib-build-<stamp> (--rm) and files under $CAL_LCP and $RES;
#   - the image must already be on the node (no pull); --cpu-shares 256 and JOBS (default 16 here) keep it light.
# gap_pass.sh step calib_build then finds the verified build and skips (calib_build.sh flock: if this is still running,
# gap_pass waits for it). Markers in $RES/calib_build_only.log: CALIB_BUILD_OK / CALIB_BUILD_FAIL <why>. Never deletes.
set -uo pipefail
K=$(cd "$(dirname "$0")" && pwd); source "$K/env.sh"
mkdir -p "$RES/calib"; exec > >(tee -a "$RES/calib_build_only.log") 2>&1
echo $$ > "$RES/calib_build_only.pid"
say "calib_build_only start host=$HOST lcp=$CAL_LCP kit=$K"
docker image inspect "$IMG" > /dev/null 2>&1 || { say "CALIB_BUILD_FAIL image $IMG not on the node"; sync_results; exit 1; }
JOBS=${JOBS:-16} bash "$K/calib/node/calib_build.sh" "$CAL_LCP"; rc=$?
cp "$CAL_LCP/image_facts.env" "$CAL_LCP/build/BUILD_OK" "$RES/calib/" 2> /dev/null; cp "$CAL_LCP/logs/build.log" "$RES/calib/build.log" 2> /dev/null
if [ "$rc" = 0 ]; then say "CALIB_BUILD_OK $(grep -m1 '^FORK_SO=' "$CAL_LCP/image_facts.env")"; else say "CALIB_BUILD_FAIL calib_build rc=$rc (see $CAL_LCP/logs/build.log)"; fi
sync_results; exit "$rc"
