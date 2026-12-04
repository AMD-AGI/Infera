# k36 (12-04, crusoe) = k33 (k24 + decode aiter MoE table 4096->2048 row) + k27's prefill change (max-num-batched-tokens 32768
# + prefill GMU 0.93: P time per token -15%, E/130). At c1024 P queued 37 avg (A/230): once k33 removes the decode step jump at
# 341 req/rank, the decode batch can grow and P headroom is needed. Needs DMOE_TAG (see k33).
source /shared_nfs/liyingli/vllm-pd-dpsk/w/arms/k33-k24-dmoecsv.sh
P_ARGS_X+=(--max-num-batched-tokens 32768)
export PREFILL_GMU=0.93
