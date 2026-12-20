# arm ${WIKI_PATH_011}
# R4 plus Engram tables in HIP VMM host memory on both legs (VLLM_ROCM_ENGRAM_HIP_VMM, an opt-in in vLLM) instead of
# a /dev/shm file registered with cudaHostRegister. The /dev/shm pages are ordinary movable pages that KFD tracks as
# userptr: every migration under the 2 x 94 GiB tables (direct compaction, khugepaged) makes KFD evict the process's
# GPU queues until the whole range is revalidated, and every GPU stall in hangB0 coincided with such migrations.
# Driver-allocated VMM host memory is not migrated and is mapped with 2 MiB pages. Numerics unchanged.
# shellcheck disable=SC1091
source ${WIKI_PATH_002}
P_ENV_X+=(VLLM_ROCM_ENGRAM_HIP_VMM=1)
D_ENV_X+=(VLLM_ROCM_ENGRAM_HIP_VMM=1)

# pipeline_hang2 diagnostics
P_ENV_X+=(VPD_STEPLOG_DIR=${WIKI_PATH_012}) D_ENV_X+=(VPD_STEPLOG_DIR=${WIKI_PATH_013})
P_ARGS_X+=(--profiler-config '{"profiler":"torch","torch_profiler_dir":"${WIKI_PATH_014}","torch_profiler_with_stack":false}')
D_ARGS_X+=(--profiler-config '{"profiler":"torch","torch_profiler_dir":"${WIKI_PATH_015}","torch_profiler_with_stack":false}')
