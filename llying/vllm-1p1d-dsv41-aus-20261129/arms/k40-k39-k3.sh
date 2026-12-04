# k40 (12-04, crusoe) = k39 with DSpark k=3 (golden AL 2.90) instead of k=2 (2.43). k38 changed the decode cost structure
# (MoE expert GEMMs -15..-20%: the per-step fixed part shrank, the per-token part dominates more) -> re-check k (k=3 vs k=2 was
# +0.35% for k=2 on k23). Needs DMOE_A4_TAG. GATE forced by k38.
source /shared_nfs/liyingli/vllm-pd-dpsk/w/arms/k39-k38-k27p.sh
export SPEC_K=3 GOLDEN_AL=2.90
