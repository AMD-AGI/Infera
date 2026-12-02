# c31 (12-01, AUS) = c30 + UMBP lazy offload (HiCache write-back analogue; analysis/host-kv-tier-vs-hicache.zh-CN.md:
# ~91% of write-through stores repeat blocks already in the pool, each taking a gRPC call and the server's exclusive
# write lock that blocks both ranks' loads / lookups). Risk: blocks evicted before offload -> more recompute.
# Compare with e06b (same node, c896): P local_compute %, UMBP store calls / bytes, kv_fetch stages, TTFT.
source /shared_nfs/liyingli/vllm-pd-dpsk/w/arms/c30-dmnbt-np.sh
UMBP_EXTRA_JSON='"lazy_offload":true'
