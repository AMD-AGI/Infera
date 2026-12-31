# Sourced by the node-side calib profiler scripts (host side of node A, run via ${NODE_EXEC} <job>).
# Adapted 2026-12-02 for dsv41 decode measure (was Muse node B).
OWNER_TAG=${OWNER_TAG:-wiki-artifact}                           # your own name tag: container prefix + scratch-dir guard
: "${NFS_ROOT:?set NFS_ROOT: your own dir on the cluster shared NFS}"
: "${NODE_SCRATCH:?set NODE_SCRATCH: your own dir on node-local disk (contains OWNER_TAG)}"
export OWNER_TAG NFS_ROOT NODE_SCRATCH
NFS=${NFS_ROOT}/dsv41_decode_kf
CP=$NFS/calib_profiler                                  # staged copy of measure/calibprof (no repo/)
DISK=${NODE_SCRATCH}/dsv41_decode_kf
LCP=$DISK/calib_profiler                                # node-local: src-*/ build/ out/ logs/
IMG=lmsysorg/sglang-rocm:v1.0.0-rocm10-mi35x-20261201   # nightly D image, ROCm 10.0.0, id sha256:324984b577c0...
C_CP=/maintainer/runtime/calib_profiler           # fixed in-container mount point (not a host path)
C_SDK=/maintainer/local/calib_profiler/build
ROCM_LIB=/opt/venv/lib/python3.12/site-packages/_rocm_sdk_devel/lib   # image LD_LIBRARY_PATH (/opt/rocm -> _rocm_sdk_devel)
# ROCm 10 TheRock wheels: torch loads _rocm_sdk_core/lib, whose librocprofiler-register refuses (glog FATAL,
# registration.cpp:233) a ROCPROFILER_REGISTER_LIBRARY that differs from its sibling librocprofiler-sdk.so.1. So the fork SDK
# is bind-mounted read-only over the wheel SDK in both lib dirs and ROCPROFILER_REGISTER_LIBRARY stays unset (smoke 15:33).
WHEEL_CORE=/opt/venv/lib/python3.12/site-packages/_rocm_sdk_core/lib
WHEEL_DEVEL=/opt/venv/lib/python3.12/site-packages/_rocm_sdk_devel/lib
case "$LCP" in *"$OWNER_TAG"*) ;; *) echo "LCP not in a $OWNER_TAG dir"; exit 1 ;; esac
