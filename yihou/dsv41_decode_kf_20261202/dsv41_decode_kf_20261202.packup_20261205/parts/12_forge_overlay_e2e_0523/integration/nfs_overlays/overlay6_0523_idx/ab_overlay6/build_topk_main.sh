#!/usr/bin/env bash
# Build ONLY aiter main 826369e9a's module_moe_topk (MoE router top-k gating) under the different module name
# module_moe_topk_kfmain, inside the image container (lmsysorg/sglang-rocm:v1.0.0-rocm10-mi35x-20261201, aiter 581579ab),
# with the IMAGE's aiter JIT machinery (same hipcc flags, same pybind11 ABI as the image's module_aiter_core) pointed at
# main's csrc via AITER_META_DIR. The image's aiter install is not modified; nothing outside $DST and $OUT is written.
# Deletes nothing. Re-running reuses a complete $DST/meta (marker file) and lets aiter's ninja rebuild incrementally.
#
# Usage (inside the container):
#   MAIN_SRC=<dir holding main's csrc/ and 3rdparty/ck_helper/ at 826369e9a>   (e.g. an NFS copy of ab_overlay5/ref/aiter_main_826369e9a)
#   OV=<dir holding _ov_topk.py, topk_main_manifest.sha256, smoke_topk_main.py>  (this kit dir)
#   bash $OV/build_topk_main.sh
# Optional: DST (default /cache/aiter_topk_main), OUT (default /out/topk_main_build), MAX_JOBS (default 32),
#           SMOKE=1 to run smoke_topk_main.py on GPU 0 after the build (needs a visible gfx950 GPU), CK_DIR_OVERRIDE.
set -euo pipefail

: "${MAIN_SRC:?set MAIN_SRC to the aiter main 826369e9a checkout (csrc/ + 3rdparty/ck_helper/)}"
: "${OV:?set OV to the ab_overlay5 kit dir}"
DST="${DST:-/cache/aiter_topk_main}"
OUT="${OUT:-/out/topk_main_build}"
MD=module_moe_topk_kfmain
META="$DST/meta"
JIT="$DST/jit"
case "$DST" in /cache/*) ;; *) echo "DST must be under /cache" >&2; exit 2 ;; esac
case "$OUT" in /out/*) ;; *) echo "OUT must be under /out" >&2; exit 2 ;; esac
mkdir -p "$OUT" "$JIT"
LOG="$OUT/build_topk_main.log"
exec > >(tee -a "$LOG") 2>&1
echo "== $(date -u +%FT%TZ) build_topk_main: MAIN_SRC=$MAIN_SRC DST=$DST OUT=$OUT"

# 1 image identity (no env override yet): image aiter location, its CK dir, module_moe_topk presence
IMG_INFO="$(python3 - <<'EOF'
import os, aiter.jit.core as c
print(f"AITER_ROOT={c.AITER_ROOT_DIR}")
print(f"AITER_CSRC={c.AITER_CSRC_DIR}")
print(f"CK={c.CK_3RDPARTY_DIR}")
print(f"JITDIR={c.get_user_jit_dir()}")
EOF
)"
echo "$IMG_INFO"
IMG_CK="${CK_DIR_OVERRIDE:-$(echo "$IMG_INFO" | sed -n 's/^CK=//p')}"
[ -d "$IMG_CK/include/ck_tile" ] || { echo "image CK dir $IMG_CK has no include/ck_tile" >&2; exit 3; }
( cd "$(echo "$IMG_INFO" | sed -n 's/^AITER_ROOT=//p')" && git rev-parse HEAD 2>/dev/null || echo "image aiter: no .git" )

# 2 stage main's sources (manifest-verified) into $META: only csrc/ and 3rdparty/ck_helper/ (no aiter/ python package,
#   so AITER_META_DIR on sys.path can never shadow the image's aiter). No 3rdparty/composable_kernel here: CK_DIR
#   points at the image's CK (main pins CK 39483cc, the image 96afae1; topk only needs ck_tile/core.hpp via
#   aiter_hip_common.h with ENABLE_CK=1 -- see BUILD_NOTE_topk.md).
if [ ! -f "$META/.staged_ok" ]; then
  [ -e "$META" ] && { echo "$META exists without .staged_ok (partial stage); pick another DST" >&2; exit 4; }
  mkdir -p "$META"
  ( cd "$MAIN_SRC" && sha256sum -c --quiet "$OV/topk_main_manifest.sha256" ) || { echo "MAIN_SRC is not 826369e9a (manifest)" >&2; exit 5; }
  ( cd "$MAIN_SRC" && awk '{print $2}' "$OV/topk_main_manifest.sha256" | tar -cf - -T - ) | tar -xf - -C "$META"
  ( cd "$META" && sha256sum -c --quiet "$OV/topk_main_manifest.sha256" )
  echo "826369e9ab3fd2a52a88239122901512c6e6262d" > "$META/.staged_ok"
fi

# 3 build with the image's aiter, AITER_META_DIR -> main's csrc; output .so and build tree under $JIT
AITER_META_DIR="$META" AITER_JIT_DIR="$JIT" CK_DIR="$IMG_CK" GPU_ARCHS=gfx950 PYTORCH_ROCM_ARCH=gfx950 \
MAX_JOBS="${MAX_JOBS:-32}" ENABLE_CK=1 HOME="$DST/home" KFOV_MD="$MD" KFOV_META="$META" \
python3 - <<'EOF'
import os, sys, time
import aiter.jit.core as core
md, meta = os.environ["KFOV_MD"], os.environ["KFOV_META"]
print("image aiter.jit.core:", core.__file__)
print("AITER_CSRC_DIR:", core.AITER_CSRC_DIR, "CK:", core.CK_3RDPARTY_DIR, "JIT:", core.get_user_jit_dir())
assert core.AITER_CSRC_DIR == f"{meta}/csrc", "AITER_META_DIR not honoured"
assert not os.path.exists(f"{meta}/aiter"), "meta must not carry a python aiter package"
a = core.get_args_of_build("module_moe_topk")      # image config == main config for this module (diffed)
srcs = a["srcs"]
print("srcs:", srcs, "torch_exclude:", a["torch_exclude"])
assert srcs and all(s.startswith(f"{meta}/csrc/") and os.path.exists(s) for s in srcs), srcs   # build_module skips missing
assert a["torch_exclude"] is True and not a["blob_gen_cmd"] and not a["flags_extra_hip"]
t = time.time()
core.build_module(md_name=md, srcs=srcs, flags_extra_cc=a["flags_extra_cc"], flags_extra_hip=a["flags_extra_hip"],
                  flags_extra_hip_per_source=a.get("flags_extra_hip_per_source", {}), blob_gen_cmd=a["blob_gen_cmd"],
                  extra_include=a["extra_include"], extra_ldflags=a.get("extra_ldflags"), verbose=True,
                  is_python_module=True, is_standalone=False, torch_exclude=a["torch_exclude"],
                  third_party=a["third_party"])
so = os.path.join(core.get_user_jit_dir(), f"{md}.so")
assert os.path.isfile(so), so
print(f"BUILT {so} in {time.time() - t:.0f}s; offload archs {sorted(core._so_offload_archs(so))}")
print("pybind11 ABI key:", core._so_pybind11_abi_key(so))
EOF

# 4 static checks against the image (no GPU): ABI key == image module_aiter_core's, gfx950 code present, PyInit name,
#   and nothing else got built into $JIT (an image module missing from the image would have been JIT-built from main).
ls -la "$JIT"
EXTRA=$(ls "$JIT"/*.so | grep -v "/$MD.so$" || true)
[ -z "$EXTRA" ] || echo "WARNING other modules were built into $JIT (not used by the shim): $EXTRA"
[ "$(nm -D --defined-only "$JIT/$MD.so" | grep -c "PyInit_$MD")" -ge 1 ] || { echo "no PyInit_$MD" >&2; exit 6; }   # grep -c: no early pipe close under pipefail
nm -C "$JIT/$MD.so" 2>/dev/null | grep -m3 "topk_gating_kernel_opt_vwave" || echo "INFO: vwave host stub not in nm (stripped?); check with the profile"
PYTHONPATH="$OV" KFOV_TOPK_SO="$JIT/$MD.so" python3 - <<'EOF'
import json, _ov_topk as T
E = T.load_entry()
T._load_so(E.path)       # ABI / arch checks only; no kernel launch
print("SHIM_LOAD_OK", json.dumps(T.INFO))
EOF

# 5 optional GPU smoke: main vs image on the decode row counts (ids exact / as sets, weights)
if [ "${SMOKE:-0}" = 1 ]; then
  PYTHONPATH="$OV" KFOV_TOPK_SO="$JIT/$MD.so" HIP_VISIBLE_DEVICES="${SMOKE_GPU:-0}" python3 "$OV/smoke_topk_main.py" \
    --out "$OUT/smoke_topk_main.json"
fi
echo "== $(date -u +%FT%TZ) build_topk_main done: $JIT/$MD.so"
