#!/usr/bin/env bash
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
# Rebuild the Mooncake transfer engine that the vLLM ROCm image installs from PyPI
# (mooncake-transfer-engine-rocm 0.3.14) from the v0.3.14 source plus the patches in
# deploy/docker/patches/mooncake_v0314/, and replace the engine extension the Python package loads:
#   Mooncake#4540  MC_RDMA_WRITE_PREFER_DEST_NIC: a WRITE into a peer GPU goes through the HCA the peer's
#                  topology prefers for that GPU, the same-named HCA on both ends. Needed where ionic_k only
#                  reaches ionic_k, and for a same-host transfer, which is an RDMA loopback on one NIC.
#   Mooncake#4541  MC_IB_TIMEOUT: RC ACK timeout exponent (the receiving ionic drops frames under back-pressure).
#   zz-v0314-gpu-prefix-include: the include #4540 needs on v0.3.14 (GPU_PREFIX comes from cuda_alike.h).
# The PyPI 0.3.14 build has neither PR (checked 2026-11-17). This is the vLLM counterpart of build_mooncake_sglang.sh, whose
# diffs do not apply to v0.3.14. Used by Dockerfile.vllm.glm52.
set -euo pipefail
MC_ROOT=${MC_ROOT:-/tmp/mooncake-src}
MC_REF=${MC_REF:-v0.3.14}
MC_GPU_ARCH=${MC_GPU_ARCH:-gfx950}
PATCH_DIR=${PATCH_DIR:-/tmp/mc-patches}
rm -rf "$MC_ROOT"
git clone --filter=blob:none --no-checkout https://github.com/kvcache-ai/Mooncake.git "$MC_ROOT"
cd "$MC_ROOT"
git fetch --depth=1 origin "refs/tags/$MC_REF:refs/tags/$MC_REF"
git checkout --detach "$MC_REF"
git submodule update --init --recursive --depth=1
echo "[mc-build] Mooncake $(git rev-parse HEAD) ($MC_REF)"
for p in "$PATCH_DIR"/*.diff; do git apply "$p"; echo "[mc-build] applied $(basename "$p")"; done
export PYTORCH_ROCM_ARCH=$MC_GPU_ARCH GPU_ARCHS=$MC_GPU_ARCH AMDGPU_TARGETS=$MC_GPU_ARCH HIP_ARCHITECTURES=$MC_GPU_ARCH
export CMAKE_PREFIX_PATH="/opt/rocm:/opt/rocm/lib/cmake:$(python3 -c 'import pybind11; print(pybind11.get_cmake_dir())'):${CMAKE_PREFIX_PATH:-}"
# yalantinglibs comes in through FetchContent (mooncake-common/FindYLT.cmake) since v0.3.14.
mkdir -p build && cd build
cmake .. -DUSE_HIP=ON -DUSE_HIP_DMABUF=ON -DUSE_ETCD=OFF -DENABLE_MULTI_PROTOCOL=ON -DWITH_STORE=OFF \
    -DWITH_STORE_RUST=OFF -DWITH_EP=OFF -DBUILD_UNIT_TESTS=OFF -DBUILD_EXAMPLES=OFF \
    -DCMAKE_HIP_ARCHITECTURES="$MC_GPU_ARCH" -GNinja > /tmp/mooncake-cmake.log 2>&1 ||
    { tail -80 /tmp/mooncake-cmake.log >&2; exit 1; }
grep -iE "dmabuf|hsa-runtime|HIP support" /tmp/mooncake-cmake.log || true
target="engine$(python3 -c 'import sysconfig; print(sysconfig.get_config_var("EXT_SUFFIX"))')"
ninja "$target" > /tmp/mooncake-ninja.log 2>&1 || { tail -80 /tmp/mooncake-ninja.log >&2; exit 1; }
SO=$(find "$MC_ROOT/build" -name "$target" | head -1)
DEST=$(python3 -c 'import mooncake, os; print(os.path.join(os.path.dirname(mooncake.__file__), "engine.so"))')
cp "$DEST" "$DEST.pypi-0.3.14"
cp "$SO" "$DEST"
ASIO=$(find "$MC_ROOT/build" -name libasio.so | head -1)
[ -n "$ASIO" ] && cp "$ASIO" "$(dirname "$DEST")/"
python3 - "$DEST" <<'EOF'
import sys
data = open(sys.argv[1], "rb").read()
need = [b"MC_RDMA_WRITE_PREFER_DEST_NIC", b"MC_IB_TIMEOUT", b"MC_DISABLE_HIP", b"ibv_reg_dmabuf_mr",
        b"hsa_amd_portable_export_dmabuf", b"MC_ENABLE_DEST_DEVICE_AFFINITY"]
missing = [n.decode() for n in need if n not in data]
if missing:
    sys.exit(f"[mc-build] ERROR: {sys.argv[1]} lacks {missing}")
print("[mc-build] engine.so has", ", ".join(n.decode() for n in need))
EOF
python3 -c "from mooncake.engine import TransferEngine; print('[mc-build] import ok')"
cd / && rm -rf "$MC_ROOT"
