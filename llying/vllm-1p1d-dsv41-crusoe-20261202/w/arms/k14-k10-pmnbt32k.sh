# k14 (12-03, crusoe) = k10 + prefill --max-num-batched-tokens 16384 -> 32768. At k10 @ c960 prefill queues ~22 requests
# per rank (p90 52, queue time mean 1.8 s) and every full step is 16,384 tokens; a 32k step amortises the per-step fixed
# cost (MoE all-gather / reduce-scatter launch, gloo DP sync, Engram, scheduler) over twice the tokens. r12 (11-24, 32k)
# was void (UMBP unavailable 29% of the scored window). Risk: prefill activation memory doubles (P runs eager, GMU 0.95,
# KV usage only ~4% at c960) -> watch for OOM. Expect: P full-step time per token down, P queue / TTFT down.
source /shared_nfs/liyingli/vllm-pd-dpsk/w/arms/k10-k09-k08.sh
P_ARGS_X+=(--max-num-batched-tokens 32768)
