385: ## 1j. s9 (s7b + Python router round-robin, no tokenize) = 36,923 tok/s/GPU, best so far
386: 
387: | | s7b | s8 (4 API servers) | **s9 (round-robin)** | sglang |
388: |---|---|---|---|---|
389: | tok/s/GPU | 30,091 | 31,384 | **36,923** | 53,351 |
390: | req/s | 2.511 | 2.609 | 3.001 | 3.469 |
391: | Completed / dropped | 4,593 / 5 | 4,770 / 6 | 5,489 / 3 | 12,582 / 1 (3600 s) |
392: | Interactivity p50 / p90 | 59.4 / 42.3 | 57.7 / 43.4 | 52.2 / 42.0 | 69.9 / 60.8 |
393: | TTFT p50 / p90 / mean (s) | 28.5 / 41.8 / 26.3 | 23.9 / 42.7 / 24.3 | **6.79 / 31.8 / 12.4** | 4.20 / 9.23 / 5.65 |
394: 
395: - Router `/metrics` responds in about 15 ms (s8 > 60 s). The prefill segment measured by the router: p50 3.37 s (s8 14.6 s), mean 13.5 s; router TTFT p50 7.8 s, mean 19.7 s (`results/s9/ttft_breakdown.txt`).
396: - New queueing point: **decode engine mean queueing 6.3 s** (s8 0.5 s) — round-robin ignores load, so long-context requests are unevenly distributed across the decode ranks; prefill engine queueing 3.9 s.
397: - Hit rate unchanged (about 5% computed fresh during the measurement period). Throughput is 69% of sglang's.
398: - **s10 (Rust router + serial vLLM Mooncake, kv-aware with the same parameters as sglang) = 36,265 tok/s/GPU**, 2% from s9 (within variation); TTFT p50 / p90 / mean
399:   6.02 / 23.2 / 11.3 s (better tail than s9), interactivity 49.9 / 35.8, 5,401 / 6; router CPU about 24%, `/metrics` about 10 ms. The router is no longer the bottleneck.
400: - **Correction**: s10 picks the decode rank by load, yet decode engine mean queueing is still 5.08 s (s9 6.3 s), so decode queueing is not caused by round-robin imbalance.
