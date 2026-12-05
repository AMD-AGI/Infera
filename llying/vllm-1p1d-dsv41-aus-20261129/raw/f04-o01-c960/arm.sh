# arm /perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w/arms/o01-k24-offload.sh
# o01 (12-04, AUS) = k24 with the prefill host KV tier swapped from UMBP (MORI umbp_standalone_server, ONE 800 GB pool
# shared by both P DP ranks, eager write-through over gRPC) to vLLM's OffloadingConnector (in-process CPU tier, write-
# through on_compute with dedup in the scheduler-side manager, LRU, ONE PRIVATE pool per P DP engine) + router session
# affinity ON. B side of the host-tier A/B; A = k24 + UMBP_GB=800 + SESSION_AFFINITY=off (auto_resume f02).
# Same host budget: world_size per DP engine = TP x PP = 1 (cpu/spec.py:124-150), so cpu_bytes_to_use is per P rank:
# 2 x 400e9 = 800e9 bytes = UMBP_GB=800 (InferenceX cap 1.5 TB for 4 of 8 GPUs). Analysis + run command:
# analysis/offloading-connector-ab.zh-CN.md. Crusoe precedent on the same image (b3-pfp8c-offload / b5b): R29 +1.1% vs
# UMBP (both affinity on, c768), R36 547,168 with offload_vmm3; private pools + affinity OFF collapse to ~250k
# (R33/R34) -> this arm forces SESSION_AFFINITY=prefill.
# - offload_canonical: OffloadingConnector keeps base only_restores_canonical_kv()=False -> MultiConnector reports a
#   foreign KV writer -> rocm.py:95-109 turns the aiter sparse MLA off, which fp8_e4m3 KV needs. The module declares it
#   canonical (it restores only whole blocks this engine wrote, same layout).
# - offload_vmm3: the CPU tier tensors (gpu_worker.py:880 torch.zeros(pin_memory=True) = hipHostMalloc / KFD userptr on
#   ROCm, spec.py:211-216) become HIP VMM host memory, 2 GiB chunks interleaved over the NUMA nodes (UMBP_POOL=vmm's
#   equivalent; offload_vmm2 on one node caused R33-A's compaction storm).
# - UMBP=0: no UMBP server; leg.sh sets the P KV config to Mooncake only and the --kv-transfer-config below (appended
#   last) replaces it. SMOKE_MIN_OK=7: the smoke "prefill wired to UMBP" check is skipped without UMBP.
# - p_spf (from k01) stays on but its waiting-queue sort and lookahead need UMBP hits (p_spf.py:59-74): without UMBP only
#   `running` / kv_holding are sorted. That loss is part of what this A/B measures.
# Check in prefill.log: "[offload_canonical] patched" and "[offload_vmm3] patched ... / CPU offload tensor ... in HIP VMM
# host memory (NUMA interleave)" on both P ranks; NO "VLLM_ROCM_USE_AITER_TRITON_SPARSE_MLA is ignored"; up.log/router.log
# session affinity prefill.
source /perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w/arms/k24-k23-k2.sh
if [[ "${SESSION_AFFINITY:-prefill}" != prefill ]]; then
    echo "[o01] SESSION_AFFINITY=${SESSION_AFFINITY} -> prefill (private CPU tiers collapse without affinity, R33/R34)" >&2
fi
export UMBP=0 SMOKE_MIN_OK=7 SESSION_AFFINITY=prefill
for _m in offload_canonical offload_vmm3; do
    [[ " ${EXTRA_INSTR:-} " == *" $_m "* ]] || EXTRA_INSTR="${EXTRA_INSTR:-} $_m"
done
# Same Mooncake member as leg.sh's $MOONCAKE on the prefill leg (kv_producer, canonical_kv).
_mc="{\"kv_connector\":\"MooncakeConnector\",\"kv_connector_module_path\":\"infera.engine.vllm.gem_mooncake\",\"kv_role\":\"kv_producer\",\"kv_connector_extra_config\":{\"num_workers\":10,\"device_name\":\"${RDMA_IB_DEVICES:-}\",\"canonical_kv\":true}}"
# Per P DP engine. No block_size / blocks_per_chunk: one 128-token GPU block per CPU chunk (offloading/config.py:106).
_off="{\"kv_connector\":\"OffloadingConnector\",\"kv_role\":\"kv_both\",\"kv_connector_extra_config\":{\"cpu_bytes_to_use\":${P_OFFLOAD_BYTES:-400000000000},\"eviction_policy\":\"lru\"}}"
P_ARGS_X+=(--kv-transfer-config "{\"kv_connector\":\"MultiConnector\",\"kv_role\":\"kv_producer\",\"kv_load_failure_policy\":\"recompute\",\"kv_connector_extra_config\":{\"connectors\":[$_mc,$_off]}}")
P_ENV_X+=(VPD_OFFLOAD_CANONICAL=1 VPD_OFFLOAD_VMM3=1 VPD_OFFLOAD_VMM_NUMA=interleave)

# pipeline11 diagnostics
P_ENV_X+=(AUX_STREAM_PRIORITY=1)
P_ENV_X+=(VLLM_UVA_VMM=1 VLLM_UVA_VMM_MIN_BYTES=1048576) D_ENV_X+=(VLLM_UVA_VMM=1 VLLM_UVA_VMM_MIN_BYTES=1048576)
P_ENV_X+=(VPD_STEPLOG_DIR=/perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w/logs/f04-o01-c960/steplog-p) D_ENV_X+=(VPD_STEPLOG_DIR=/perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w/logs/f04-o01-c960/steplog-d VPD_STEPLOG_FLUSH_S=0 VPD_STEPLOG_BEGIN=1)
