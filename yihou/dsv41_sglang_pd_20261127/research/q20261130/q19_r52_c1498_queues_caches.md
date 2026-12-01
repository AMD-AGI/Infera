# q19: r52 c1498 queue buckets and cache capacity/usage (2P1D p2d4, crusoe v3-219), window 05:16:06-05:36:40Z

Source: stages.txt (15 s /metrics scrape of 6100/6300/6200), summarised by scripts/ana/stages_window.py ->
results/r52_c1498/stages_window_0516_0536.txt; capacities from p0/d0 server.log. All first-hand.

## Queues per DP rank (mean / p90 over 81 samples)
| engine | bootstrap q | waiting q (num_queue_reqs) | inflight (KV send) | running | D prealloc q | D transfer q |
|---|---|---|---|---|---|---|
| p0 dp0/dp1 | 133/193, 146/212 | 206/261, 194/243 | 1.4, 1.1 | 1.9, 1.8 | - | - |
| p1 dp0/dp1 | 150/219, 135/207 | 191/238, 204/259 | 1.2, 1.0 | 2.0, 1.8 | - | - |
| d0 dp0-3 | - | 0 | - | 14.7-16.8 (p90 32-42) | 141 (p90 204-205) | 202-204 (p90 249-251) |

## Stage latency histograms (delta over the window; bucket-edge quantiles)
| stage | n | mean s | p50 <= | p90 <= | p99 <= |
|---|---|---|---|---|---|
| P prefill_bootstrap (waits for D prealloc) | 5,881 + 5,576 | 53.5 / 57.2 | 0.5 / 1.4 | 173 | 280 |
| P queue_time (waiting queue) | 5,431 + 5,139 | 23.8 / 24.9 | 0.2 | 10-15 | 700 |
| P prefill_forward | 5,433 + 5,140 | 1.12 / 1.15 | 0.86 | 3.6 | 5.9 |
| P chunked_prefill (per chunk) | 6,344 + 6,236 | 0.43 | 0.53 | 0.86 | 0.86 |
| P prefill_transfer_kv_cache | 5,434 + 5,139 | 0.21 / 0.11 | 0.5 / 0.01 | 0.53 | 0.86 |
| D decode_bootstrap | 11,457 | 55.1 | 0.003 | 173 | 280 |
| D decode_transferred | 10,574 | 25.5 | 1.4 | 15.5 | 735 |
| D kv_transfer_alloc_ms | 11,457 | 55,111 ms | 2 | inf | inf |

## Caches per P DP rank
- GPU KV (device pool): max_total_num_tokens 42,648,320 per P engine rank; token_usage mean 0.02 (only active requests are counted;
  radix-cached prefixes are not part of this gauge).
- CPU HiCache host pool: 63,972,352 tokens per rank (= 1.5 x 42.6M), write_through; used 63,965,000 (99.99%) the whole window.
  Bytes: 129.6 GB per rank (swa 36.9 + c1 32.75 + c2 49.13 + indexers 10.9).
- cache_hit_rate gauge (per-batch, noisy): mean 0.30-0.35, p50 0, p90 0.89-0.93. P computed share from batch lines: 20.6-21.9%.
- Client view: prefix_cache_hit 78.9%, unique tokens served 412M by 05:36Z.
## D
- device pool 102,296,832 tokens over 4 DP ranks; token_usage mean 0.46-0.50, prealloc_full_token_usage 0.43-0.48 (almost all of the
  used D KV is pre-allocated for transfer-queue requests); D rows 256/rank = running + transfer.

## Reading (observation; mechanism partly from code read earlier)
- P bootstrap queue (~140/rank) is as large as P's waiting queue: P requests wait ~55 s mean (p90 173 s) for D pre-allocation, and D
  cannot pre-allocate because its 256 rows per rank are held by transfer-queue requests that are still waiting at P. This is a
  coupled backlog between P and D created by D early allocation + a fixed D row budget.
- P waiting queue time mean 24 s, p99 700 s; prefill_forward itself ~1.1 s.
