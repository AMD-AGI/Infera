10: - Throughput aligned within 1%: Output token/s/GPU 171.43 vs 171.95 (−0.30%), Total −1.03%, completed requests
11:   10,644 vs 10,728 (−0.78%), cancelled 11 vs 11, errors 0 vs 0. Same workload (mean actual input −0.25%,
12:   output +0.49%).
13: - Median latency close: TTFT p50 +5.9% (3.40 vs 3.21 s), ITL p50 −2.1%.
14: - Tail slightly higher: TTFT p90 +8.2% (8.45 vs 7.81 s), ITL p90 +6.4% (21.45 vs 20.16 ms).
15: - Each side has only one run; cluster B's own run-to-run variation has not been measured, so a difference of a few percentage points cannot be attributed to the cluster.
40: | D allocation wait | 1.8 | 41.7 | requests blocked by the D KV budget 3 → 40 |
44: The P side is faster or flat, transfer is flat; the difference is concentrated on the D side: 40 requests (0.4%) waited for allocation because of the D KV budget, which made P's
45: bootstrap wait longer; this is consistent in direction with the higher TTFT tail. The reason the D-side KV is tighter cannot be determined from a single run (D local reuse
46: 2.9 pp lower and a slightly slower D generation tail may both be related). Total cache hit rate 96.17% vs 96.24%, P's host-hit share
47: 0.76% vs 2.01%, with the device hit correspondingly higher.
