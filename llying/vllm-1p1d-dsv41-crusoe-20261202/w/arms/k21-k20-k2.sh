# k21 (12-03, crusoe) = k20 rebuilt for DSpark k=2 (golden AL 2.43; InferenceX golden_al_distribution thinking_on 2 -> 2.43): decode
# max-num-seqs 512, max-num-batched-tokens = 512 x (k+1) = 1536 (= the indexer workspace rows, k20's rule), graph cap 1536
# (= 512 requests at k=2). Replaces k17 (built on k18, whose workspace rows < recompute chunk -> decode OOM). k=4 -> 3 cut the
# decode time per output token 2.9% (A/140 vs A/110); k=3 -> 2 estimated ~-1% per token (fixed part weighs more) -> measure.
# Gate: GATE=1 + decode num_speculative_tokens 2 / synthetic 2.43.
source /shared_nfs/liyingli/vllm-pd-dpsk/w/arms/k11-k10-k3.sh
export SPEC_K=2 GOLDEN_AL=2.43
D_ARGS_X+=(--max-num-seqs 512 --max-num-batched-tokens 1536 --max-cudagraph-capture-size 1536)
