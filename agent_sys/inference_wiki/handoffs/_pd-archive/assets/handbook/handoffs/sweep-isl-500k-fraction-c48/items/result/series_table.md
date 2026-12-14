# 500K-fraction series, C=48, TP8 / EP1 / DPA — tables (copied from the pack-up result files, 2026-09-16)

## Per point

| point | share | run order | TPOT ms | elapsed s | tok/s | tok/s/GPU | reserved tok/rank | per request | launch wall s | exit |
|---|---|---|---|---|---|---|---|---|---|---|
| s2_pct0 | 0 % | 2 | 10.483232870209031 | 104.83 | 4578.74 | 572.34 | 480,384 | 80,064 | 199 | 0 |
| s6_pct16 | 16.7 % | 6 | 10.726163716008887 | 107.26 | 4475.04 | 559.38 | 3,060,096 | 510,016 | 202 | 0 |
| s4_pct33 | 33.3 % | 4 | 10.81614452250069 | 108.16 | 4437.81 | 554.73 | 3,060,096 | 510,016 | 202 | 0 |
| s1_pct50 | 50 % | 1 | 11.075611527194269 | 110.76 | 4333.85 | 541.73 | 3,060,096 | 510,016 | 206 | 0 |
| s7_pct66 | 66.7 % | 7 | 11.225538496905937 | 112.26 | 4275.96 | 534.50 | 3,060,096 | 510,016 | 207 | 0 |
| s3_pct83 | 83.3 % | 3 | 11.317546062299517 | 113.18 | 4241.20 | 530.15 | 3,060,096 | 510,016 | 209 | 0 |
| s5_pct100 | 100 % | 5 | 11.640128784999252 | 116.40 | 4123.67 | 515.46 | 3,060,096 | 510,016 | 211 | 0 |
| w3 warm-up (discarded) | 100 % | before series | 11.625686325493735 | 116.26 | 4128.79 | 516.10 | — | — | 635 | 0 |

Common to every point: `complete=True`, `verify_iterations=2768`, `useful_output_tokens=480000`,
`realized_accept_length=3.6134393063583814`, `target_graph_iterations=2768`, `local_batch_size=6`,
`moe_a2a_backend=none`, `max_memory_allocated_bytes=253355502592`, `page_size=64`, `speculative_reserve=12`,
`target_initialized_bytes=165614400000`, `draft_initialized_bytes=2458176000` (0 % and 100 % read).

## ISL realization (did the mix land?)

| intended | 500K/rank | 70K/rank | context_min/max (iteration 1, live batch) | tokens/rank | verdict |
|---|---|---|---|---|---|
| 0 % | 0/6 | 6/6 | 70004 / 70004 | 420,000 | OK |
| 16.7 % | 1/6 | 5/6 | 70004 / 500004 | 850,000 | OK |
| 33.3 % | 2/6 | 4/6 | 70004 / 500004 | 1,280,000 | OK |
| 50 % | 3/6 | 3/6 | 70004 / 500004 | 1,710,000 | OK |
| 66.7 % | 4/6 | 2/6 | 70004 / 500004 | 2,140,000 | OK |
| 83.3 % | 5/6 | 1/6 | 70004 / 500004 | 2,570,000 | OK |
| 100 % | 6/6 | 0/6 | 500004 / 500004 | 3,000,000 | OK |

Mechanisms behind "OK" (code read in the bench): `validate_worker_progress` (bench/batch_state.py) checks
`new_lens == prev + accept` elementwise against the worker's `new_seq_lens` every iteration;
`lens_digest` (bench/topology.py, rolling `(d*1000003 + v + 1) mod 2^61-1`) is all-gathered across all 8 ranks
every iteration; `input_lens` has 48 entries (8 ranks x 6) at every point. The per-request vector itself is not
logged (only min / max / digest).

## Kernel identity (every point)

`FlyDSL sparse MLA decode declined` x16 (8 ranks x draft + decode). `Loading tilelang libs` x8 is printed by every
rank in every run and is not a marker; the executed fallback (TileLang, by the dispatch code) is not logged.
Representative: `FlyDSL sparse MLA decode declined: q shape (6, 64, 576), need (seq, 8 or 16, 576)` (decode) and
`q shape (36, 64, 576)` (draft, 6 requests x 6 draft tokens).
