#!/usr/bin/env bash
# build_mooncake_v0314.sh (12-11): runs INSIDE `docker build` (scripts/mc4540/Dockerfile) on top of
# infera-vllm-dsv41:054985cc1e03-dsv41f-8a13616 (Python 3.14, pip mooncake-transfer-engine-rocm 0.3.14).
# Rebuilds Mooncake's transfer-engine Python extension from the v0.3.14 source + two of our upstream PRs and
# replaces the engine.so that `import mooncake.engine` loads (vLLM's MooncakeConnector only uses mooncake.engine;
# mooncake/_store*.so is left as shipped, WITH_STORE=OFF):
#   Mooncake#4540  MC_RDMA_WRITE_PREFER_DEST_NIC=1: a WRITE into a peer GPU uses the HCA the PEER's topology picks for
#                  that GPU, same-named HCA on both hosts (implies MC_ENABLE_DEST_DEVICE_AFFINITY). This is the name
#                  #4540 merged under; the kit's deploy/docker/patches/mooncake_cpp/rdma_dest_local_rail.diff is an older
#                  draft of the same PR (MC_ENABLE_DEST_LOCAL_RAIL) against Mooncake main faae8dd4 and does NOT apply
#                  to v0.3.14.
#   Mooncake#4541  MC_IB_TIMEOUT: RC ACK timeout exponent (4.096 us * 2^n), default stays 14.
#   zz-v0314-gpu-prefix-include: one #include that the #4540 backport needs on v0.3.14.
# Recipe = the GLM team's vLLM v0.34.0 image build (sglang-pd-glm/infera/llying/vllm-image-v0340-20261117/
# build_mooncake.sh, image infera-vllm:v0340-0c5e5e89; diffs copied byte-for-byte into ./patches), with: Python
# pinned to this image's python3 (3.14), timeouts/retries on every network step, a source-commit check, an ldd check,
# and a before/after list of the MC_* knobs the extension knows.
# NETWORK (same as the GLM build): apt (archive.ubuntu.com) for build deps, `git clone` of github.com/kvcache-ai/Mooncake
# @ v0.3.14 + its extern/pybind11 submodule, and cmake FetchContent of yalantinglibs (github). MC_SRC_TGZ=<file in the
# build context> skips the clone (a tarball of a v0.3.14 checkout WITH submodules; FetchContent still needs github).
set -euo pipefail
MC_ROOT=${MC_ROOT:-/tmp/mooncake-src}
MC_REF=${MC_REF:-v0.3.14}
MC_SHA=${MC_SHA:-e1ea5d31bb5e46ff2df9f90e7c2fbaf52fcdee8c}   # v0.3.14 as cloned by the GLM build (11-17); empty = no check
MC_GPU_ARCH=${MC_GPU_ARCH:-gfx950}
PATCH_DIR=${PATCH_DIR:-/tmp/mc-patches}
say() { echo "[mc-build] $*"; }
retry() { local n=$1 t=$2 i; shift 2; for ((i = 1; i <= n; i++)); do timeout "$t" "$@" && return 0; say "attempt $i/$n failed: $*"; sleep 10; done; return 1; }
PY=$(command -v python3)
say "python $($PY -c 'import sys; print(sys.version.split()[0])') at $PY, EXT_SUFFIX $($PY -c 'import sysconfig; print(sysconfig.get_config_var("EXT_SUFFIX"))')"
DEST=$($PY -c 'import mooncake, os; print(os.path.join(os.path.dirname(mooncake.__file__), "engine.so"))')
[ -f "$DEST" ] || { say "ERROR: no $DEST in the base image"; exit 1; }
say "base mooncake: $(pip show mooncake-transfer-engine-rocm mooncake-transfer-engine 2>/dev/null | awk '/^(Name|Version)/ {printf "%s ", $2}') -> $DEST"

# ---- ROCm path (the base built hip_gem_alloc against ${ROCM_PATH:-/opt/rocm}) ----
R=${ROCM_PATH:-/opt/rocm}
[ -e /opt/rocm ] || { [ -d "$R" ] && ln -s "$R" /opt/rocm; }
[ -e /opt/rocm/include/hip/hip_runtime.h ] || { say "ERROR: no /opt/rocm/include/hip/hip_runtime.h (ROCM_PATH=${ROCM_PATH:-unset})"; exit 1; }

# ---- build deps: the GLM list, plus anything this base lacks (each optional name only if apt knows it) ----
export DEBIAN_FRONTEND=noninteractive
retry 3 600 apt-get update -y
pkgs=(libgoogle-glog-dev libgflags-dev libjsoncpp-dev libunwind-dev libboost-all-dev libssl-dev libyaml-cpp-dev
      libcurl4-openssl-dev libzstd-dev liburing-dev libjemalloc-dev libzmq3-dev pybind11-dev binutils git
      libibverbs-dev libnuma-dev libfmt-dev pkg-config)
for p in libmsgpack-dev libmsgpack-cxx-dev; do apt-cache show "$p" > /dev/null 2>&1 && { pkgs+=("$p"); break; }; done
command -v cmake > /dev/null || pkgs+=(cmake)
command -v ninja > /dev/null || pkgs+=(ninja-build)
command -v g++ > /dev/null || pkgs+=(build-essential)
ok=(); for p in "${pkgs[@]}"; do apt-cache show "$p" > /dev/null 2>&1 && ok+=("$p") || say "apt has no $p (skipped)"; done
retry 2 1200 apt-get install -y --no-install-recommends "${ok[@]}"
rm -rf /var/lib/apt/lists/*
say "cmake $(cmake --version | head -1 | awk '{print $3}'), ninja $(ninja --version), $(g++ --version | head -1)"
$PY - <<'EOF'
import os, sysconfig
inc = sysconfig.get_paths()["include"]
if not os.path.exists(os.path.join(inc, "Python.h")):
    raise SystemExit(f"[mc-build] ERROR: no Python.h in {inc} (python3 dev headers missing)")
print("[mc-build] Python.h in", inc)
EOF

# ---- source ----
rm -rf "$MC_ROOT"
export GIT_TERMINAL_PROMPT=0
if [ -n "${MC_SRC_TGZ:-}" ] && [ -s "$MC_SRC_TGZ" ]; then
    mkdir -p "$MC_ROOT" && tar -xzf "$MC_SRC_TGZ" -C "$MC_ROOT" --strip-components=1
    say "source from $MC_SRC_TGZ"
else
    retry 3 900 git clone --depth 1 --branch "$MC_REF" https://github.com/kvcache-ai/Mooncake.git "$MC_ROOT" \
        || { rm -rf "$MC_ROOT"; say "ERROR: git clone of Mooncake $MC_REF failed"; exit 1; }
    (cd "$MC_ROOT" && retry 3 900 git submodule update --init --recursive --depth 1) || { say "ERROR: submodules"; exit 1; }
fi
cd "$MC_ROOT"
head=$(git rev-parse HEAD 2>/dev/null || echo unknown)
say "Mooncake $head ($MC_REF); submodules: $(git submodule status 2>/dev/null | awk '{printf "%s@%s ", $2, substr($1, 1, 12)}')"
if [ -n "$MC_SHA" ] && [ "$head" != "$MC_SHA" ]; then say "ERROR: $MC_REF is $head, expected $MC_SHA (tag moved?)"; exit 1; fi
for p in "$PATCH_DIR"/*.diff; do
    git apply "$p" || { say "ERROR: $(basename "$p") does not apply to $head"; exit 1; }
    say "applied $(basename "$p") ($(sha256sum "$p" | cut -c1-12))"
done

# ---- configure + build only the engine extension ----
export PYTORCH_ROCM_ARCH=$MC_GPU_ARCH GPU_ARCHS=$MC_GPU_ARCH AMDGPU_TARGETS=$MC_GPU_ARCH HIP_ARCHITECTURES=$MC_GPU_ARCH
pb=$($PY -c 'import pybind11; print(pybind11.get_cmake_dir())' 2>/dev/null || true)
export CMAKE_PREFIX_PATH="/opt/rocm:/opt/rocm/lib/cmake${pb:+:$pb}:${CMAKE_PREFIX_PATH:-}"
mkdir -p build && cd build
# yalantinglibs comes in through FetchContent (mooncake-common/FindYLT.cmake) since v0.3.14 -> network.
timeout 1800 cmake .. -DCMAKE_BUILD_TYPE=Release -DUSE_HIP=ON -DUSE_HIP_DMABUF=ON -DUSE_ETCD=OFF -DENABLE_MULTI_PROTOCOL=ON \
    -DWITH_STORE=OFF -DWITH_STORE_RUST=OFF -DWITH_EP=OFF -DBUILD_UNIT_TESTS=OFF -DBUILD_EXAMPLES=OFF \
    -DCMAKE_HIP_ARCHITECTURES="$MC_GPU_ARCH" \
    -DPython3_EXECUTABLE="$PY" -DPython_EXECUTABLE="$PY" -DPYTHON_EXECUTABLE="$PY" \
    -GNinja > /tmp/mooncake-cmake.log 2>&1 || { tail -100 /tmp/mooncake-cmake.log; say "ERROR: cmake configure failed"; exit 1; }
grep -iE "dmabuf|hsa-runtime|HIP support|Python|pybind11" /tmp/mooncake-cmake.log | head -20 || true
target="engine$($PY -c 'import sysconfig; print(sysconfig.get_config_var("EXT_SUFFIX"))')"
if ! timeout 3600 ninja "$target" > /tmp/mooncake-ninja.log 2>&1; then
    say "ninja $target failed (tail below); retrying the CMake target name 'engine'"
    tail -20 /tmp/mooncake-ninja.log
    timeout 3600 ninja engine > /tmp/mooncake-ninja.log 2>&1 || { tail -100 /tmp/mooncake-ninja.log; say "ERROR: ninja failed"; exit 1; }
fi
SO=$(find "$MC_ROOT/build" -name "$target" -type f | head -1)
[ -n "$SO" ] || { say "ERROR: no $target under build/ (found: $(find "$MC_ROOT/build" -name 'engine*.so' | tr '\n' ' '))"; exit 1; }
say "built $SO ($(du -h "$SO" | cut -f1))"

# ---- install over the pip build (keep it next to it) ----
[ -e "$DEST.pypi-0.3.14" ] || cp "$DEST" "$DEST.pypi-0.3.14"
cp "$SO" "$DEST"
ASIO=$(find "$MC_ROOT/build" -name 'libasio.so*' -type f | head -1)
[ -n "$ASIO" ] && cp "$ASIO" "$(dirname "$DEST")/" && say "copied $(basename "$ASIO")"
# Unresolved shared libs: copy any that the build tree produced to /usr/local/lib, then require none missing.
miss=$(ldd "$DEST" | awk '/not found/ {print $1}')
for l in $miss; do f=$(find "$MC_ROOT/build" -name "$l" | head -1); [ -n "$f" ] && cp "$f" /usr/local/lib/ && say "copied $l to /usr/local/lib"; done
ldconfig
miss=$(ldd "$DEST" | awk '/not found/ {print $1}' | tr '\n' ' ')
[ -z "$miss" ] || { say "ERROR: $DEST has unresolved libs: $miss"; exit 1; }

# ---- checks: required knobs, and which MC_* knobs the pip build knew that this one does not (and vice versa) ----
$PY - "$DEST" "$DEST.pypi-0.3.14" <<'EOF'
import re, sys
new, old = (open(p, "rb").read() for p in sys.argv[1:3])
need = [b"MC_RDMA_WRITE_PREFER_DEST_NIC", b"MC_IB_TIMEOUT", b"MC_DISABLE_HIP", b"ibv_reg_dmabuf_mr",
        b"hsa_amd_portable_export_dmabuf", b"MC_ENABLE_DEST_DEVICE_AFFINITY", b"MC_CUSTOM_TOPO_JSON", b"MC_GID_INDEX"]
missing = [n.decode() for n in need if n not in new]
if missing:
    sys.exit(f"[mc-build] ERROR: new engine.so lacks {missing}")
print("[mc-build] engine.so has", " ".join(n.decode() for n in need))
knobs = lambda d: {m.decode() for m in re.findall(rb"(?<![A-Z0-9_])MC_[A-Z0-9_]{3,}", d)}
kn, ko = knobs(new), knobs(old)
print("[mc-build] MC knobs only in the pip build:", " ".join(sorted(ko - kn)) or "none")
print("[mc-build] MC knobs only in the new build:", " ".join(sorted(kn - ko)) or "none")
EOF
$PY -c "from mooncake.engine import TransferEngine; print('[mc-build] import ok')"
cd / && rm -rf "$MC_ROOT" /tmp/mooncake-cmake.log /tmp/mooncake-ninja.log
say "MC_BUILD_DONE $head"
