#!/bin/bash
# Build aiter main 826369e9a's MoE router top-k module (module_moe_topk_kfmain.so) against the AKLR v0.5.23 image's aiter
# (285579b6). Contract with aklr-node's chain_env.sh (12-05): runs INSIDE a one-off container of the arm's image with this
# dir's node-local copy at /ovl (rw):  bash /ovl/build_topk_0523.sh /ovl/topk
# Writes the .so into <out dir> (mounted on D at /kfov5_topk by mounts.txt) plus build_topk_main.log and
# smoke_topk_main.json. Build tree in the container's /cache, /out (ephemeral). Exit 0 only on SHIM_LOAD_OK + the .so.
# If it fails: run the arm without topk (env.txt KFOV_OPS=smla,mhc,gemm and drop the topk line in mounts.txt). Deletes nothing.
set -uo pipefail
O=${1:?out dir}; mkdir -p "$O" /cache /out
# 12-05 fix (alk6 07:40Z, same bug as v3-182 12-04): the build runs `import aiter` with AITER_JIT_DIR=$DST/jit, where
# aiter then looks for module_aiter_core and tries to JIT-build it (fails). Seed $DST/jit with copies of the image's
# prebuilt aiter JIT modules first (cp -n: never overwrite).
IMGJIT=$(env -u AITER_JIT_DIR python3 - 2>/dev/null <<'PY' | tail -1
import glob, os, aiter.jit.core as c
cands = [c.get_user_jit_dir(), os.path.join(os.path.dirname(c.__file__)), os.path.join(c.AITER_ROOT_DIR, "aiter", "jit")]
print(next((d for d in cands if glob.glob(os.path.join(d, "module_aiter_core*.so"))), cands[0]))
PY
)
[ -d "$IMGJIT" ] && ls "$IMGJIT"/*.so >/dev/null 2>&1 || { echo "TOPK_0523_FAILED: image aiter JIT dir not found ($IMGJIT)"; exit 1; }
mkdir -p /cache/aiter_topk_main/jit && cp -n "$IMGJIT"/*.so /cache/aiter_topk_main/jit/
echo "seeded /cache/aiter_topk_main/jit with $(ls "$IMGJIT"/*.so | wc -l) prebuilt modules from $IMGJIT"
env -u KFOV_OPS MAIN_SRC=/ovl/aiter_main_826369e9a_topk OV=/ovl/ab_overlay6 DST=/cache/aiter_topk_main OUT=/out/topk_build \
  SMOKE=1 SMOKE_GPU="${SMOKE_GPU:-0}" bash /ovl/ab_overlay6/build_topk_main.sh
rc=$?
cp /out/topk_build/build_topk_main.log /out/topk_build/*.json "$O/" 2>/dev/null
SO=/cache/aiter_topk_main/jit/module_moe_topk_kfmain.so
if [ "$rc" = 0 ] && grep -q SHIM_LOAD_OK /out/topk_build/build_topk_main.log && [ -f "$SO" ]; then
  cp "$SO" "$O/" && echo "TOPK_0523_OK"; exit 0
fi
echo "TOPK_0523_FAILED rc=$rc"; exit 1
