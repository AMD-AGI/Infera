### Result

**Duplicate check.** No other open PR generalizes #70331. #64930 (pure-TP microbatches) and #68535 (AG/RS in CUDA DBO) are different mechanisms.

**PD serving, the deployment this PR targets: +3.0% throughput, TTFT about halved.** DeepSeek-V4.1-Flash 1P1D on one MI355X node: the prefill instance is DP2 on two GPUs, the decode instance DP2 on the other two, KV over Mooncake RDMA. The workload is a multi-turn agent trace at 1152 concurrent sessions for about 105 minutes (prefix-cache hit rate 0.98); the score is total tokens/s per GPU over the whole run. With this PR the prefill instance sets `VLLM_ROCM_MOE_SPLIT_AG_RS=1 VLLM_ROCM_MOE_SPLIT_AG_RS_CHUNKS=3 VLLM_ROCM_MOE_SPLIT_AG_RS_MIN_TOKENS=4096 VLLM_ROCM_MOE_SPLIT_AG_RS_SHARED_EXPERTS=1`; without it, those four are unset. Everything else is identical, with default HIP queues on both instances.

| | With this PR (6 runs, 3 nodes) | Without (1 run, a 4th node) |
|---|---|---|
| Total throughput, tok/s/GPU | 842,331–853,339, mean 847,824 | 822,207 (**−3.0%**) |
| TTFT p50 / p90 | 3.69–4.18 / 9.48–11.88 s | 7.21 / 18.54 s |
| Prefill tokens/s per prefill rank | 66,624–67,935, mean 67,375 | 64,368 / 64,640 (−4.3%) |
| Mean decode requests per decode step | 344–360 | 313–314 |
| GSM8K (200 questions) | 0.960–0.985 | 0.975 |

- The with-PR runs are within ±0.65% of their mean across three nodes; the run without the PR is 3.0% below the mean, about 4.6 times that spread. It is one run, on another node, so the size of the difference is approximate.
- How it adds up: the prefill instance is saturated at this concurrency (the median step is a full 32k-token step in every run). Without the split it prefills about 4% slower, requests wait longer for their first token, and fewer of them are decoding at any time, so total throughput drops.
- Needle-in-a-haystack at 16k / 64k / 128k context (32 questions each) passed in every run.
- The stack under test is vLLM `899943466` plus our other open PRs (#72388, #72385, #72389, #72384, #72381, #72396, #72397, and an earlier version of #74895 on decode only), the Mooncake fixes it needs (#63998, #72215, #71195, #69230), and a fused Q RoPE kernel not yet upstream. This PR's code in that stack is identical to `e2af0ab6c9` (no diff under `vllm/model_executor/layers/fused_moe/`). Every run was preceded by a warm-up run on the same allocation, which was discarded.
