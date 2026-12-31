1: # Cluster B C80 vs maintainer C80 after aligning the settings
2: 
3: This round is complete. Kept the user-chosen cross-rank setting, and used 3600-second profiling, 10 extra warm-ups per lane, P/D max-running and graph cap 256, grouped-topk=1. Runner exit code 0; the formal profiling had 9724 valid completions, no error records, 13 cancelled at wind-down.
4: 
5: This single run measured, relative to maintainer's stable C80: per-GPU total throughput 5.14% higher, output throughput 3.47% higher; TTFT median 4.08% lower, but P90 4.29% higher; ITL median 10.42% lower, P90 14.43% lower. The values are now close to the maintainer baseline, so the earlier unaligned 20-minute result can no longer be used to infer a cluster throughput gap. A single run with several settings changed at once does not prove the independent gain of any one optimization, nor that cross-rank is better than same-rank.
6: 
7: ## Comparison basis
8: 
9: The reference is the final stable round of `maintainer/glm52.p8d8.agentx-sweep.packup_20260920/results/c080/agentx_conc80.json` (19513 token/s/GPU); the superseded old 19575 round in the report is not used.
10: 
11: All values are read from the profiling-only `request_metrics` in the aggregated JSON; ITL uses `latency.itl`, without mixing in full-response ITL. The throughput duration includes the wind-down of successful requests. Input token throughput includes cache-hit tokens and does not equal fully recomputed tokens.
12: 
13: Machine-readable values and percentages: [aligned-comparison.json](aligned-comparison.json).
14: 
15: | Metric | maintainer C80 | Cluster B previous HiCache round (unaligned) | Cluster B this round (aligned) | This round vs maintainer |
16: |---|---:|---:|---:|---:|
17: | Input+output throughput/GPU, token/s | 19513.23 | 16891.12 | 20517.14 | +5.14% |
18: | Input throughput, token/s | 309689.01 | 268271.40 | 325664.14 | +5.16% |
19: | Output throughput, token/s | 2522.60 | 1986.49 | 2610.07 | +3.47% |
20: | Mean QPS | 2.61329 | 2.18730 | 2.68147 | +2.61% |
21: | TTFT p50, s | 5.69374 | 4.31090 | 5.46158 | -4.08% |
22: | TTFT p90, s | 22.12360 | 19.05189 | 23.07297 | +4.29% |
23: | ITL p50, ms | 14.88 | 11.96 | 13.33 | -10.42% |
24: | ITL p90, ms | 21.27 | 16.19 | 18.20 | -14.43% |
25: | E2E p50, s | 16.23218 | 11.71181 | 15.15837 | -6.62% |
26: | Profiling valid completions | 9483 | 2688 | 9724 | totals over different durations are not compared |
27: | Aggregation duration, s | 3629.29877 | 1229.15378 | 3627.30692 | about the same |
28: 
29: Relative to our previous HiCache test, this round's per-GPU total throughput is +21.47% and output throughput +31.39%; at the same time TTFT p50 is +26.69% and P90 +21.11%. With a fuller load, both throughput and latency can rise, so no single metric can be picked to judge which is better.
30: 
31: ## The actual load is closer
32: 
33: The table below comes from the means of `Effective * Concurrency` exported by AIPerf for each round:
34: 
35: | Metric | maintainer | Cluster B previous HiCache round | Cluster B after alignment |
36: |---|---:|---:|---:|
37: | Mean effective total concurrency | 63.99 | 43.55 | 61.63 |
38: | Mean effective Decode concurrency | 37.72 | 23.59 | 34.68 |
39: | Mean effective Prefill concurrency | 26.27 | 19.96 | 26.96 |
40: 
41: Mean input length: maintainer 118523 tokens, this round 121481; mean output length: 965.44 vs 973.62 tokens. Although both are called C80, the actual replay phase and effective concurrency differ before and after alignment. This round is better suited for a numerical comparison with the maintainer long window, but it is still not a fully equal-environment experiment.
42: 
43: ## Settings and remaining differences
44: 
45: Aligned:
