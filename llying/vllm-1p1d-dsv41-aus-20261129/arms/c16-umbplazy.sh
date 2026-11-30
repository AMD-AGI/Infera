# c16 (11-30, AUS) = c15 + UMBP lazy offload on the prefill (vllm .../kv_connector/v1/umbp/scheduler.py lazy_offload):
# no store at prefill; blocks near the eviction end of the GPU free queue (window lazy_offload_max_blocks, default from
# max_num_batched_tokens) are written to the UMBP pool before eviction -- the HiCache write-back analogue (eager = write-
# through). The eager store writes ~4.2 TB/h vs ~1.6 TB/h loaded (b04). Risk: blocks evicted before they are offloaded
# -> more recompute at c832's cache pressure. Compare with d02 (same node): UMBP store bytes, P local_compute, P full step.
source /perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w/arms/c15-pfp4pass.sh
UMBP_EXTRA_JSON='"lazy_offload":true'
