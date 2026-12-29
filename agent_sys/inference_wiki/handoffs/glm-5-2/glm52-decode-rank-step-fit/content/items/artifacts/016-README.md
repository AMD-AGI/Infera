1000: **4+8 C88 + balancing result (`c88-1023T0854`, scored 09:17–10:17, outputs in `results/pp4-ck8k-rb-c88/`, including `/metrics`)**: the periodic check found no errors and no GPU jobs of other users.
1001: 
1002: | 4+8 C88 | tok/s/GPU | Requests per second | Completed / invalid | intvty p50 / p90 | ITL p50 / p90 (ms) | TTFT p50 / p90 / mean (s) | API hit (theoretical) |
1003: |---|---|---|---|---|---|---|---|
1004: | R2 (10-21, `pp4-ck8k-c88`) | 29,071 | 2.870 | 10,408 / 4 | 64.7 / 50.7 | 15.5 / 19.7 | 4.55 / 12.10 / 8.11 | 96.36% (96.68%) |
1005: | **R2 + balancing (weight 1,000,000)** | **31,088 (+6.9%)** | 2.995 | 10,862 / 4 | **84.1 / 71.7 (+41%)** | 11.9 / 13.9 | 4.81 / 11.49 / 8.64 | 96.47% (96.75%) |
1006: 
1007: - **The gain comes entirely from the decode load distribution**: at equal busiest load the per-step time is the same at every level (@8 44 / 44, @9 51 / 52, @11 61 / 64 ms); busiest-rank running median / p90 9 / 15 → 6 / 8, reaching at most 11
1008:   (19 under R2); total running on decode, median 46 → 36 (each token is faster, so at the same concurrency fewer requests sit in decode).
1009: - **KV has ample headroom** (`decode_kv.py`): pool 32.2M, mean usage 30%, busiest rank p50 / p90 0.47 / 0.58, no rank > 0.9, no waiting for pre-allocation, no retraction; the busiest rank by request count and the busiest rank by KV
1010:   are the same rank only 11% of the time (balancing spreads KV more unevenly, but it is far from the cap).
1011: - **Throughput +6.9%**: each turn is faster → requests per second 2.87 → 3.00, hitting the upper bound of a single PP4 prefill (full chunk 445 ms, newly computed 13.0k tok/s, mean queue 11.2, queueing in 88% of 10 s bins;
1012:   8.7 / 81% under R2). 4+8 has already topped out around C88; more concurrency only adds queueing.
1013: - **Frontier**: this point simultaneously dominates C64 (27.3k @ 66.0), C88 and C112 of 4+8 R2, and the dip at p90 48.6–66 disappears. New frontier 2P C176 38.4k @ 43.2 → 4+4 C80 37.3k @ 44.3 →
