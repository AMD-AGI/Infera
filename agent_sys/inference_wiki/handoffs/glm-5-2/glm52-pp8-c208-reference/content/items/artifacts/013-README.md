37: ### 2.1 P8D8 C208 (`results/score-p8d8-gemfix-c208.txt`, gate smoke 6/6, probe 195/200, 16k 32/32 + 31/32, acceptance length 3.62)
51: prefill compared with cluster B (`scripts/pp_stage_time.py`, same method as section 4b of `BOTTLENECK-PP8-20261109`; `results/pp8-prefill-stages.txt`):
52: 
53: | C208, full measured hour | this cluster | Cluster B 11-09 (node-003 → node-004, same prefill config) |
54: |---|---|---|
55: | New tokens / requests / cached tokens per batch | 7,752 / 2.90 / 256k | 7,749 / 2.85 / 250k |
56: | PP0 median batch interval (p10 / p90) | 332 (160 / 647) ms | 326 (165 / 651) ms |
57: | Per-stage time (adjacent-stage medians) | 268–374 ms | 261–369 ms |
58: | prefill fresh compute | 19,196 tok/s | 19,276 tok/s |
59: 
60: Conclusion: the gap comes from node-to-node variation in prefill fresh compute (REVIEW-20261112 records, for the same config on different nodes, prefill per chunk 323 vs 362 ms), not a slowness specific to this cluster;
61: the full prefill chunk of single-node P4D4 (320 / 329 ms) also matches cluster B (331 ms). After the fix, KV traffic is spread over 8 rails, 15–22 TB each, with no transfer failures;
62: retransmissions and ECN are still on the high side (receiver-side backpressure frame drops on cluster A, `../cross-rank-rca-20260921/`), and the wait for transfer is about 10% longer than on cluster B.
