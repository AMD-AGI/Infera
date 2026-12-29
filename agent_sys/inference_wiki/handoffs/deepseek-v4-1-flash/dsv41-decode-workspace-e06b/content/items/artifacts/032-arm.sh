# arm ${WIKI_PATH_030}
# c30 (12-01, cluster B) = c22 + decode --max-num-batched-tokens 4096 (kit default 16384): a decode step carries at most ~2,000
# tokens at k=4, so most of the 16k activation budget reserved by the profiling run is wasted; the memory goes to decode
# KV, the limit past c832 (vllm-feature-survey #2). Same change as c19 / c21, on the c22 base.
source ${WIKI_PATH_001}
D_ARGS_X+=(--max-num-batched-tokens 4096)

# pipeline11 diagnostics
P_ENV_X+=(AUX_STREAM_PRIORITY=1)
P_ENV_X+=(VLLM_UVA_VMM=1 VLLM_UVA_VMM_MIN_BYTES=1048576) D_ENV_X+=(VLLM_UVA_VMM=1 VLLM_UVA_VMM_MIN_BYTES=1048576)
P_ENV_X+=(VPD_STEPLOG_DIR=${WIKI_PATH_031}) D_ENV_X+=(VPD_STEPLOG_DIR=${WIKI_PATH_032} VPD_STEPLOG_FLUSH_S=0 VPD_STEPLOG_BEGIN=1)
