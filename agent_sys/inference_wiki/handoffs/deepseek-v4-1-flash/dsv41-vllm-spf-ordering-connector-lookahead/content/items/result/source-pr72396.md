**PD serving: with this PR and #72397, +3.6% throughput and TTFT p50 / p90 −56% / −56%.** DeepSeek-V4.1-Flash 1P1D on one MI355X node (prefill DP2 on two GPUs, decode DP2 on the other two, KV over Mooncake RDMA, UMBP host KV tier on the prefill engine). The workload is a multi-turn agent trace at 1152 concurrent sessions for about 105 minutes; the score is total tokens/s per GPU over the whole run. "On" is this PR plus #72397 on #73258 (`--scheduling-policy shortest_prefill_first`, UMBP `lookup_prefetch_limit` 8); "off" is FCFS without the prefetch, on main's scheduler without #73258.

| | Off (FCFS) | On (this PR + #72397) |
|---|---|---|
| Total throughput, tok/s/GPU | 826,862 | 856,943 (**+3.6%**) |
| TTFT p50 / p90 | 7.11 / 17.83 s | 3.12 / 7.79 s |
| Steady window (1200–2400 s), tok/s/GPU | 876,035 | 890,944 |
| Mean decode requests per decode step | 327–328 | 362–372 |
| GSM8K (200 questions) | 0.975 | 0.975 |

- How it adds up: at this concurrency the prefill engine is saturated. Serving short prefills first cuts the time to first token; the agent clients are closed-loop, so they send their next turns sooner and more requests are decoding at any time.
- The two runs are on different nodes, each after a discarded warm-up run. Six runs of a third setup on three nodes spread ±0.65% around their mean, so the +3.6% is well outside node-to-node variation. That third setup is the earlier version of the two PRs (their previous commits, on main's scheduler), with the same settings: 842,331–853,339 tok/s/GPU, TTFT p50 / p90 3.69–4.18 / 9.48–11.88 s. This version is not slower than the earlier one.
- This PR alone, without #72397's lookahead, was not measured on this code. On a prefill engine with an external KV tier it should change little: a runtime-patch version of the earlier policy without the lookahead never reordered the waiting queue in this deployment, because the external hits of queued requests stay unknown until admission reaches them.
- The rest of the stack, identical in both runs: vLLM `899943466` plus our other PRs (#72388, #72385, #72389, #72384, #72394, #72381 (closed since, no measurable gain), and an earlier version of #74895 on decode only), the Mooncake fixes it needs (#63998, #72215, #71195, #69230), and a fused Q RoPE kernel not yet upstream. #73258's FCFS is meant to behave as main's; the "off" run used main's, so that was not checked separately.
