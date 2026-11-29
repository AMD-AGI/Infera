# b6 + the OffloadingConnector's self-describing KV events (medium CPU), for the media-aware router (router_bin2:
# a block stays routable to a rank while its host-tier copy lives, so session moves keep finding their prefix).
# Run with ROUTER_CAP=r125 ROUTER_BIN_DIR=router_bin2 UMBP=0 SMOKE_MIN_OK=7 (pipeline18 / run_pair5).
source /home/liyingli/bench_agentx/vllm-dsv41-crusoe-20261123/arms/b6.sh
_off="{\"kv_connector\":\"OffloadingConnector\",\"kv_role\":\"kv_both\",\"kv_connector_extra_config\":{\"cpu_bytes_to_use\":${P_OFFLOAD_BYTES:-224000000000},\"eviction_policy\":\"lru\",\"self_describing_kv_events\":true}}"
P_ARGS_X+=(--kv-transfer-config "{\"kv_connector\":\"MultiConnector\",\"kv_role\":\"kv_producer\",\"kv_load_failure_policy\":\"recompute\",\"kv_connector_extra_config\":{\"connectors\":[$_mc,$_off]}}")
