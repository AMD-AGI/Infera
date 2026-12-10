#!/bin/bash
# Runs INSIDE a throwaway container of the AKLR run image (no GPU), started by calib_build.sh. Builds the fork
# rocprofiler-sdk + json-tool into /lcp/build (= $CAL_LCP/build on the node) and writes /lcp/image_facts.env.
# gap kit (2026-12-09) = part 1_measure calibprof/node/in_container_build.sh with paths /lcp (node-local build dir),
# /stage (NFS source + wheels, read only) and the image-facts file added at the end. Build steps unchanged.
set -uo pipefail
SRC=/lcp/${SRC_SUB:?set by calib_build.sh}/projects/rocprofiler-sdk
B=/lcp/build
mkdir -p "$B" /lcp/logs
echo "=== image facts"
cat /opt/rocm/.info/version 2>/dev/null; ls -la /opt/rocm/lib/librocprofiler-sdk.so* /opt/rocm/lib/librocprofiler-register.so* 2>&1
/opt/rocm/bin/rocprofv3 --help 2>&1 | grep -i -E 'attach|collection-period' | head -5
python3 -c "import sys,torch; print(sys.version); print(torch.__version__, torch.version.hip)"
python3 -c "import sitecustomize; print('image sitecustomize:', sitecustomize.__file__)" 2>&1 | tail -1
cmake --version | head -1; which hipcc g++ gcc; g++ --version | head -1
dpkg -l libdw-dev libelf-dev libdrm-dev 2>&1 | grep -E '^(ii|un)|no packages' || true
echo "=== deps"
need_cmake=$(python3 - <<'EOF'
import re,subprocess
try:
    v=re.search(r'(\d+)\.(\d+)',subprocess.check_output(['cmake','--version'],text=True)).groups()
    print(0 if (int(v[0]),int(v[1]))>=(3,24) else 1)
except Exception: print(1)
EOF
)
if [ "$need_cmake" = 1 ]; then
  python3 -m pip install --no-index --find-links /stage/wheels 'cmake>=3.24' ninja || { echo "FAIL: cmake>=3.24 unavailable"; exit 2; }
  hash -r; cmake --version | head -1
fi
# dsv41 nightly (ROCm 10 TheRock image): hsakmt-config needs NUMA (libnuma-dev + a FindNUMA module), libdrm for hsa.
if ! dpkg -s libdw-dev >/dev/null 2>&1 || ! dpkg -s libelf-dev >/dev/null 2>&1 || ! dpkg -s libnuma-dev >/dev/null 2>&1 || ! dpkg -s libdrm-dev >/dev/null 2>&1; then
  timeout 600 apt-get update -qq && timeout 900 apt-get install -y -qq libdw-dev libelf-dev libnuma-dev libdrm-dev \
    || { echo "FAIL: libdw-dev/libelf-dev missing and apt unavailable (stop condition S0-deps)"; exit 3; }
fi
echo "=== configure"
MODS=/lcp/cmake_mods; mkdir -p "$MODS"
cat > "$MODS/FindNUMA.cmake" <<'EOM'
find_path(NUMA_INCLUDE_DIR numa.h)
find_library(NUMA_LIBRARY numa)
include(FindPackageHandleStandardArgs)
find_package_handle_standard_args(NUMA DEFAULT_MSG NUMA_LIBRARY NUMA_INCLUDE_DIR)
if(NUMA_FOUND AND NOT TARGET numa::numa)
  add_library(numa::numa UNKNOWN IMPORTED)
  set_target_properties(numa::numa PROPERTIES IMPORTED_LOCATION "${NUMA_LIBRARY}" INTERFACE_INCLUDE_DIRECTORIES "${NUMA_INCLUDE_DIR}")
endif()
set(NUMA_LIBRARIES ${NUMA_LIBRARY})
set(NUMA_INCLUDE_DIRS ${NUMA_INCLUDE_DIR})
EOM
cmake -S "$SRC" -B "$B" -DCMAKE_BUILD_TYPE=RelWithDebInfo -DCMAKE_PREFIX_PATH=/opt/rocm -DCMAKE_MODULE_PATH="$MODS" \
  -DCMAKE_INSTALL_PREFIX=/lcp/install \
  -DROCPROFILER_BUILD_TESTS=ON -DROCPROFILER_BUILD_SAMPLES=OFF -DROCPROFILER_BUILD_DOCS=OFF \
  -DROCPROFILER_BUILD_WERROR=OFF -DGPU_TARGETS=gfx950 -DCMAKE_HIP_ARCHITECTURES=gfx950 \
  > "$B/../logs/cmake-configure.log" 2>&1 || { tail -60 "$B/../logs/cmake-configure.log"; echo "FAIL: configure"; exit 4; }
echo "=== build json-tool (pulls in librocprofiler-sdk)"
cmake --build "$B" --target rocprofiler-sdk-json-tool --parallel "${JOBS:-32}" \
  > "$B/../logs/build-jsontool.log" 2>&1 || { tail -80 "$B/../logs/build-jsontool.log"; echo "FAIL: build"; exit 5; }
echo "=== optional: rocprofv3 tool library (best effort)"
cmake --build "$B" --target rocprofiler-sdk-tool --parallel "${JOBS:-32}" > "$B/../logs/build-tool.log" 2>&1 \
  && echo "rocprofv3 tool built" || echo "rocprofv3 tool target not built (not needed for the json-tool path)"
echo "=== checks"
ls -la "$B/lib/librocprofiler-sdk.so"* "$B/lib/rocprofiler-sdk/librocprofiler-sdk-json-tool.so"* || exit 6
nm -D "$B/lib/rocprofiler-sdk/librocprofiler-sdk-json-tool.so" | grep -E 'json_tool_(start|stop|pause_until_graph|finalize_idle_worker)'
nm -D "$B/lib/librocprofiler-sdk.so" | grep rocprofiler_experimental_set_dispatch_strict_window
python3 "$SRC/tests/graph-attribution-experiments/validate_scoped_strict.py" "$B/lib/librocprofiler-sdk.so" \
  || echo "WARN: validate_scoped_strict did not PASS (strict window is not used in this plan)"
ldd "$B/lib/rocprofiler-sdk/librocprofiler-sdk-json-tool.so" | grep -E 'rocprofiler|amdhip|hsa'
echo "${SRC_SHA256:?}" > "$B/SOURCE_SHA256"
echo "=== image facts for the D mounts (gap kit)"
SOS=$(find /opt /usr -name 'librocprofiler-sdk.so.1' 2>/dev/null | xargs -r readlink -f | sort -u | tr '\n' ' ')
SITE=$(python3 -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')
{ echo "IMG_LD_LIBRARY_PATH=${LD_LIBRARY_PATH:-}"; echo "SDK_SO_REAL=$SOS"; echo "SITE=$SITE"
  echo "ROCM_VERSION=$(cat /opt/rocm/.info/version 2>/dev/null | head -1)"; echo "ROCM_REAL=$(readlink -f /opt/rocm)"
  echo "TORCH=$(python3 -c 'import torch; print(torch.__version__, torch.version.hip)' 2>/dev/null | tr ' ' '_')"
  # v3b: FORK_SO written here as a HOST path (the file is root-owned; the host cannot append, 12-09 v3-117 calib_build_only)
  FR=$(readlink -f "$B/lib/librocprofiler-sdk.so.1"); [ -n "${LCP_HOST:-}" ] && [ -f "$FR" ] && echo "FORK_SO=${LCP_HOST}${FR#/lcp}"; } > /lcp/image_facts.env.tmp
cat /lcp/image_facts.env.tmp
sha256sum "$B/lib/librocprofiler-sdk.so" "$B/lib/rocprofiler-sdk/librocprofiler-sdk-json-tool.so" | tee "$B/BUILD_OK"
mv /lcp/image_facts.env.tmp /lcp/image_facts.env
echo "source archive sha256 $SRC_SHA256 ($SRC_SUB)"
echo "BUILD DONE"
