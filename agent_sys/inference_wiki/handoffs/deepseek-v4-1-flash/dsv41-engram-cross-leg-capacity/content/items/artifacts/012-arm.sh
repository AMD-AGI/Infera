# arm ${WIKI_PATH_012}
# a08b (12-06, cluster B) = a08 with UMBP 800 GB (g03's pool): isolates the cost of one shared Engram copy (decode reads it
# from the prefill socket; prefill's own lookups unchanged) from the pool-size gain. Compare with a05 (g03) at c1152:
# throughput, D ITL / TPOT, P full-step time; card1 GTT should drop by ~189 GiB (1,134 -> ~945).
A08_UMBP_GB=800
source ${WIKI_PATH_013}

# pipeline11 diagnostics
P_ENV_X+=(AUX_STREAM_PRIORITY=1)
P_ENV_X+=(VLLM_UVA_VMM=1 VLLM_UVA_VMM_MIN_BYTES=1048576) D_ENV_X+=(VLLM_UVA_VMM=1 VLLM_UVA_VMM_MIN_BYTES=1048576)
P_ENV_X+=(VPD_STEPLOG_DIR=${WIKI_PATH_014}) D_ENV_X+=(VPD_STEPLOG_DIR=${WIKI_PATH_015} VPD_STEPLOG_FLUSH_S=0 VPD_STEPLOG_BEGIN=1)
