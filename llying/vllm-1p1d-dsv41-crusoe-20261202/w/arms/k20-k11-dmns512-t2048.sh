# k20 (12-03, crusoe) = k11 + decode --max-num-seqs 512 + --max-num-batched-tokens 2048 + --max-cudagraph-capture-size 2048:
# k15 with the decode token budget equal to the indexer workspace rows. k18 (k11 + k15: S=512, T=4096, k=3) reserves the
# lane-0 indexer decode-logits workspace for rows = min(T, S x (k+1)) = 2048 but chunks a preempted request's local
# recompute at T=4096 tokens -> the workspace has to grow at run time into memory already given to KV ->
# hipErrorLaunchOutOfResources, twice at the same minute of the c992 warmup (A/160). With T = S x (k+1) = 2048 the
# workspace is sized for every step it can see. Graph cap 2048 tokens = 512 requests at k=3 (vLLM requires capture <= T).
# Cost: recompute / mixed-step chunks of 2048 tokens (more steps for a long preempted request). Check: "Available KV cache
# memory" ~ k18's (~+8% vs k11), no OOM over the whole run, decode steps without a FULL graph stay ~0%.
source /shared_nfs/liyingli/vllm-pd-dpsk/w/arms/k11-k10-k3.sh
D_ARGS_X+=(--max-num-seqs 512 --max-num-batched-tokens 2048 --max-cudagraph-capture-size 2048)
