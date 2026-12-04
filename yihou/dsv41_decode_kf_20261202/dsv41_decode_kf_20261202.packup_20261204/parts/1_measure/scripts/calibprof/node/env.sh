# Sourced by the node-side calib profiler scripts (host side of crsuse2-m2m-v3-200, run via spur exec 377723).
# Adapted 2026-12-02 for dsv41 decode measure (was Muse v3-180).
NFS=/shared_nfs/yihou/dsv41_decode_kf
CP=$NFS/calib_profiler                                  # staged copy of measure/calibprof (no repo/)
DISK=/mnt/m2m_nobackup/yihou/dsv41_decode_kf
LCP=$DISK/calib_profiler                                # node-local: src-*/ build/ out/ logs/
IMG=lmsysorg/sglang-rocm:v1.0.0-rocm10-mi35x-20261201   # nightly D image, ROCm 10.0.0, id sha256:324984b577c0...
C_CP=/yihou/runtime/calib_profiler
C_SDK=/yihou/local/calib_profiler/build
ROCM_LIB=/opt/venv/lib/python3.12/site-packages/_rocm_sdk_devel/lib   # image LD_LIBRARY_PATH (/opt/rocm -> _rocm_sdk_devel)
# ROCm 10 TheRock wheels: torch loads _rocm_sdk_core/lib, whose librocprofiler-register refuses (glog FATAL,
# registration.cpp:233) a ROCPROFILER_REGISTER_LIBRARY that differs from its sibling librocprofiler-sdk.so.1. So the fork SDK
# is bind-mounted read-only over the wheel SDK in both lib dirs and ROCPROFILER_REGISTER_LIBRARY stays unset (smoke 15:33).
WHEEL_CORE=/opt/venv/lib/python3.12/site-packages/_rocm_sdk_core/lib
WHEEL_DEVEL=/opt/venv/lib/python3.12/site-packages/_rocm_sdk_devel/lib
case "$LCP" in *yihou*) ;; *) echo "LCP not in a yihou dir"; exit 1 ;; esac
