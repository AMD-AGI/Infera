#!/bin/bash
# Step 0a (THIS host, has GitHub access; no GPU): materialise the fork's rocprofiler-sdk source with its
# submodules and pack it for the node (crusoe nodes may have no internet [unverified]).
# Output: research/calib_profiler/stage/rocprof-sdk-src.tar.gz (+ cmake/ninja wheels), then the leader copies
# research/calib_profiler/ (without repo/) to NFS /shared_nfs/yihou/muse_agentx_opt_20261027/calib_profiler/.
# R = the kit directory (this script's directory) unless set; the fork clone must be at $R/repo:
#   git clone --filter=blob:none --no-checkout https://github.com/jiejingzhangamd/rocm-systems "$R/repo"
set -euo pipefail
R=${R:-$(cd "$(dirname "$0")" && pwd)}
[ -d "$R/repo/.git" ] || { echo "no fork clone at $R/repo (see header)"; exit 1; }
cd "$R/repo"
BRANCH=${BRANCH:-diag/rocm72-capture-node-map-v35}
timeout 600 git sparse-checkout init --cone
timeout 600 git sparse-checkout set projects/rocprofiler-sdk shared
timeout 1800 git checkout -f "$BRANCH"
git rev-parse HEAD | tee "$R/stage.HEAD.txt"
for m in googletest fmt ptl cereal filesystem perfetto elfio yaml-cpp json sqlite pybind11 gotcha abseil-cpp; do
  timeout 1800 git submodule update --init --depth 1 -- "projects/rocprofiler-sdk/external/$m" \
    || timeout 3600 git submodule update --init -- "projects/rocprofiler-sdk/external/$m"
done
mkdir -p "$R/stage/wheels"
timeout 1800 tar --exclude=.git -czf "$R/stage/rocprof-sdk-src.tar.gz" projects/rocprofiler-sdk shared
# cmake >= 3.24 is required [F: CMakeLists.txt]; stage wheels in case the image has an older cmake.
timeout 600 python3 -m pip download --only-binary=:all: --platform manylinux2014_x86_64 --python-version 3.12 \
  -d "$R/stage/wheels" 'cmake>=3.24,<4' ninja || echo "wheel download failed (only needed if image cmake < 3.24)"
sha256sum "$R/stage/rocprof-sdk-src.tar.gz" | tee "$R/stage/SHA256"
ls -la "$R/stage" "$R/stage/wheels"
