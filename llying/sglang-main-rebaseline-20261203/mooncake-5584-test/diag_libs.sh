#!/usr/bin/env bash
# Which ROCm libraries the image's own Mooncake engine and our build resolve to (duplicate LLVM / comgr diagnosis).
#   diag_libs.sh BUILDS OUT_FILE
B=${1:?} OUT=${2:?}
img=$(cat "$B/rocm10-image.txt"); tag=${img##*:}; P=$B/$tag/build-tests/pkg
docker run --rm --entrypoint bash -v "$B:$B:ro" "$img" -c "
set -x
ls -la /opt | head -20; ls -d /opt/rocm* ; readlink -f /opt/rocm
python3 -c 'import mooncake, os; print(os.path.dirname(mooncake.__file__))'
mc=\$(python3 -c 'import mooncake, os; print(os.path.dirname(mooncake.__file__))')
ls \$mc
echo == stock engine; ldd \$mc/engine*.so | grep -E 'amdhip|hsa|comgr|rocm|LLVM|not found'
echo == ours; cp -r $P /tmp/ours; cp $B/$tag/build-tests/lib*.so /tmp/ours/; ldd /tmp/ours/engine*.so | grep -E 'amdhip|hsa|comgr|rocm|LLVM|not found'
grep -E 'HIP|hsa|ROCM|rocm' $B/$tag/build-tests/cmake.log | head -30
python3 -c 'import torch; print(torch.__file__)'; ldd \$(python3 -c 'import torch, os; print(os.path.join(os.path.dirname(torch.__file__), \"lib\", \"libtorch_hip.so\"))') | grep -E 'amdhip|hsa|comgr' | head
" > "$OUT" 2>&1
