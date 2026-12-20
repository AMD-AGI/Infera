# arm ${WIKI_PATH_012}
# R4 plus Engram tables in HIP VMM host memory on both legs (VLLM_ROCM_ENGRAM_HIP_VMM, an opt-in in vLLM) instead of
# a /dev/shm file registered with cudaHostRegister. The /dev/shm pages are ordinary movable pages that KFD tracks as
# userptr: every migration under the 2 x 94 GiB tables (direct compaction, khugepaged) makes KFD evict the process's
# GPU queues until the whole range is revalidated, and every GPU stall in hangB0 coincided with such migrations.
# Driver-allocated VMM host memory is not migrated and is mapped with 2 MiB pages. Numerics unchanged.
# shellcheck disable=SC1091
source ${WIKI_PATH_013}
P_ENV_X+=(VLLM_ROCM_ENGRAM_HIP_VMM=1)
D_ENV_X+=(VLLM_ROCM_ENGRAM_HIP_VMM=1)

# pipeline11 diagnostics
P_ENV_X+=(VLLM_UVA_VMM=1 VLLM_UVA_VMM_MIN_BYTES=1048576) D_ENV_X+=(VLLM_UVA_VMM=1 VLLM_UVA_VMM_MIN_BYTES=1048576)
P_ENV_X+=(LD_PRELOAD=/usr/local/lib/libhip_gem_alloc.so:${WIKI_PATH_030} HOSTALLOC_LOG_DIR=${WIKI_PATH_031}) D_ENV_X+=(LD_PRELOAD=/usr/local/lib/libhip_gem_alloc.so:${WIKI_PATH_030} HOSTALLOC_LOG_DIR=${WIKI_PATH_031})
P_ENV_X+=(VPD_STEPLOG_DIR=${WIKI_PATH_032}) D_ENV_X+=(VPD_STEPLOG_DIR=${WIKI_PATH_033} VPD_STEPLOG_FLUSH_S=0 VPD_STEPLOG_BEGIN=1)
P_ARGS_X+=(--profiler-config '{"profiler":"torch","torch_profiler_dir":"${WIKI_PATH_034}","torch_profiler_with_stack":false}')
D_ARGS_X+=(--profiler-config '{"profiler":"torch","torch_profiler_dir":"${WIKI_PATH_035}","torch_profiler_with_stack":false}')
