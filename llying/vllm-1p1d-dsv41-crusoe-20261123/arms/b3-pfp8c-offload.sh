# b3-pfp8c with vLLM's OffloadingConnector (write-through CPU tier, LRU) in place of UMBP on prefill
# (ANALYSIS 8.2: the GLM-5.2 recipe's tier, and the prerequisite for prefill PP since UMBP rejects PP).
# Run with UMBP=0 (no UMBP server). Each DP engine owns its pool (world_size = TP x PP = 1): 2 x 224 GB = UMBP's 449 GB.
# The region is mmap + hipHostRegister (KFD userptr): only for nodes without co-tenants until ported to HIP VMM.
source /home/liyingli/bench_agentx/vllm-dsv41-crusoe-20261123/arms/b3-pfp8c.sh
_mc="{\"kv_connector\":\"MooncakeConnector\",\"kv_connector_module_path\":\"infera.engine.vllm.gem_mooncake\",\"kv_role\":\"kv_producer\",\"kv_connector_extra_config\":{\"num_workers\":10,\"device_name\":\"${RDMA_IB_DEVICES:-}\",\"canonical_kv\":true}}"
_off="{\"kv_connector\":\"OffloadingConnector\",\"kv_role\":\"kv_both\",\"kv_connector_extra_config\":{\"cpu_bytes_to_use\":${P_OFFLOAD_BYTES:-224000000000},\"eviction_policy\":\"lru\"}}"
P_ARGS_X+=(--kv-transfer-config "{\"kv_connector\":\"MultiConnector\",\"kv_role\":\"kv_producer\",\"kv_load_failure_policy\":\"recompute\",\"kv_connector_extra_config\":{\"connectors\":[$_mc,$_off]}}")
P_ENV_X+=(VPD_OFFLOAD_CANONICAL=1)  # instr/offload_canonical.py: the aiter sparse MLA that fp8_e4m3 needs stays on
