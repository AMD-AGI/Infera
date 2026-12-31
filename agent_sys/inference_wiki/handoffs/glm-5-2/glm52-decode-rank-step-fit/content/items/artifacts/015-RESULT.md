21: - On v0.5.22 C88, 1 extra request on the busiest rank ≈ 1.05M extra tokens (v0.5.21 C176: 170k–190k); 180,000 underweights the request count; in group B the request count busiest / mean is still
22:   1.47 / 1.82. The next group uses 1,000,000.
26: ## 1. Why decode is still unbalanced under R2 (analysis before the experiment)
27: 
28: Under DP attention the 8 decode ranks synchronize every step, and all requests in a step experience the same step time, so **the p90 of interactivity corresponds to the step time at peak-load moments**,
29: i.e. the moments when the busiest rank is at a high level. Fit to the decode logs of two cluster B 2P1D C176 runs (v0.5.21, R2 on, one `#running-req` / `#token` line per rank every 40 steps, binned by 3 s)
30: (fitted with `scripts/decode_step_fit.py`):
31: 
32: | Run | ms per step = | R² | 1 request on the busiest rank ≈ tokens |
33: |---|---|---|---|
34: | a5-pmtp C176 | 23.2 + 0.83·busiest requests + 4.85·busiest context(M) + 0.169·total requests + 0.238·total context(M) | 0.934 | 170,743 |
35: | a4-spf2 C176 | 22.9 + 0.80·busiest requests + 4.19·busiest context(M) + 0.192·total requests + 0.250·total context(M) | 0.941 | 192,255 |
36: 
37: Per-rank balance in the same window (a5-pmtp):
38: 
39: | | Mean | Busiest / mean, median | Busiest / mean, p90 |
40: |---|---|---|---|
41: | Running requests / rank | 10.27 (busiest median 15, p90 19) | 1.42 | 1.67 |
42: | Context tokens / rank | — | 1.08 | 1.17 |
43: 
44: - **R2 balances tokens well, but not the request count**: R2's cost is only "reserved input tokens + this request's tokens", so one rank can match the volume of another rank's single long request with several short requests.
45: - The step time is sensitive to both the request count and the context of the busiest rank: 1 extra request ≈ 170k–190k extra tokens. So scoring by "tokens + weight × request count" with weight ≈ 180k
46:   is the linear cost that minimizes the predicted time of the busiest rank; Dynamo's `decode_blocks + w × active_requests` has the same form, with w = 8192 blocks on GB300
47:   (request count dominates).
48: - With these coefficients, fully balanced request counts at C176 (busiest 15 → 10) would save about 4 ms / step (−6%); C88 is relatively more unbalanced (cluster A v0.5.22: mean 6.7,
49:   busiest median 11 / p90 16); the gain depends on the coefficients on v0.5.22, to be refitted on the reproduction run's logs.
50: 
51: ## 2. Results
52: 
53: | Run | prefill MTP | router | Window | tok/s/GPU | Requests / rps | intvty p50 / p90 | ITL p50 / p90 (ms) | TTFT p50 / p90 / mean (s) |
54: |---|---|---|---|---|---|---|---|---|
55: | PR 210 1P1D C88 (cluster A, README) | No | Image (R2) | 3600 s | 27,453 | 9,970 / 2.75 | 49.1 / 42.8 | 20.4 / 23.4 | 4.94 / 9.45 / 7.29 |
56: | **ka8-pmtp-w180k** (Cluster B node-001 + node-002) | Yes | New, weight 180,000 | 1800 s | **27,577** | 5,234 / 2.91 | **85.0 / 74.4** | 11.8 / 13.4 | 5.46 / 11.49 / 8.77 |
57: | **ka9-pmtp-w0** (Cluster B node-003 + node-004, control) | Yes | New, weight 0 (= R2) | 1800 s | **26,462** | 5,160 | **75.8 / 55.7** | 13.2 / 17.9 | 5.5 / 11.1 / 8.3 |
58: | **ka9-pmtp-w1m** (same deployment as above) | Yes | New, weight 1,000,000 | 1800 s | **27,186** | 5,184 | **86.5 / 79.6** | 11.6 / 12.6 | 5.6 / 12.0 / 9.6 |
59: 
60: The two ka9 runs are formal AgentX summaries (`agentx_conc88.json`); `records_summary.py` computes 26,620 / 27,452 from the per-request records, 0.6–1.0% above the formal values,
61: a difference in accounting; the A/B direction is the same. The flush checks of both runs passed; 0 decode transfer failures inside the measurement window (the two reported by the periodic check are in the wind-down phase outside the window).
62: 
63: | decode (measurement window) | Mean running per rank | Busiest median / p90 | Requests busiest / mean | Context busiest / mean | Median per step | Steps with busiest ≥ 10 |
64: |---|---|---|---|---|---|---|
65: | ka9-pmtp-w0 | 4.66 | 8 / 11 | 1.67 / 2.13 | 1.23 / 1.44 | 44.4 ms | 1,825 step-time samples, 52–69 ms |
66: | ka9-pmtp-w1m | 3.95 | 6 / 8 | 1.50 / 1.81 | 1.52 / 1.84 | 41.2 ms | None |
67: | **ka9-pmtp-w0** (Cluster B node-003 + node-004) | Yes | New, weight 0 (= PR 210's R2) | 1800 s | **26,462** (26,620 from records) | 5,160 / 2.84 | **75.8 / 55.7** | 13.2 / 18.0 | 5.46 / 11.09 / 8.29 |
68: | **ka9-pmtp-w1m** (same deployment as above, right after w0) | Yes | New, weight 1,000,000 | 1800 s | **27,186** (27,452 from records) | 5,184 / 2.86 | **86.5 / 79.6** | 11.6 / 12.6 | 5.61 / 12.01 / 9.50 |
69: 
70: **Same-deployment A/B: w1m vs w0** (same node pair, same set of engines, only the router weight changed, flush before each run, flush checks of both runs passed): p90 interactivity 55.7 → 79.6 (**+43%**),
71: p50 75.8 → 86.5 (+14%), ITL p90 18.0 → 12.6 ms (−30%), throughput +2.7%; **TTFT got worse**: p50 +3%, p90 +8%, mean 8.29 → 9.50 s (+15%).
72: Busiest-rank running count median / p90 8 / 11 → 6 / 8; under w1m the busiest rank never exceeded 9 again (w0 often reached 10–14); the cost is worse context balance (busiest / mean 1.23 / 1.44 →
73: 1.52 / 1.84). Possible cause of the worse TTFT: KV piles up more on a few ranks, and the KV transfers routed by destination rank and the decode-side pre-allocation queue up (to be investigated).
110: Step-time fit (v0.5.22, C88, 593 bins of 3 s, R² 0.863): `ms per step = 20.6 + 1.70·busiest requests + 1.63·busiest context(M) + 0.219·total requests − 0.05·total context(M)`,
111: 1 request on the busiest rank ≈ 1,046,000 tokens. Per-step time by the busiest rank's running count: @4 31.9, @5 35.6, @6 40.9, @7 42.1, @8 43.4, @9 49.2 ms.
