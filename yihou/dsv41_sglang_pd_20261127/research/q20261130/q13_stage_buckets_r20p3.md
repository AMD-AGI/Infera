# Q13 - SGLang PD request states and per-window latency bucket distributions in the e2e AgentX run (2026-11-30)

Run: best config `s12-v3037r20-p3-c768f` (P4D4, c768). Scope PD only. Code = sglang 6be0d75 (definitions and stamps: q12 section 2).

## 1. Every request state / queue SGLang exposes in PD (P and D), and where each is observable
| engine | state / queue | length: log field / gauge | time: histogram (stage label) |
|---|---|---|---|
| P | grammar queue (structured output) | - / `num_grammar_queue_reqs` (0 here) | - |
| P | bootstrap queue (waiting for D handshake + D alloc) | `#bootstrap-req` / `num_prefill_bootstrap_queue_reqs` | `per_stage{prefill_bootstrap}` |
| P | waiting queue (bootstrapped, waiting for compute) | `#queue-req` / `num_queue_reqs` | `queue_time_seconds` (no per_stage label) |
| P | optimistic prefill (only with optimistic attempts / prefill_complete) | `#optimistic-req` (0 here) | - |
| P | chunked prefill in progress (per chunk) | `#new-seq/#new-token`, chunked req | `per_stage{chunked_prefill}` (per chunk) |
| P | prefill forward (all chunks of a request) | running = current batch (`num_running_reqs`) | `per_stage{prefill_forward}` |
| P | inflight (forward done, KV being sent) | `#inflight-req` / `num_prefill_inflight_queue_reqs` | `per_stage{prefill_transfer_kv_cache}`, `kv_transfer_latency_ms` |
| P | KV transfer sub-steps | - | `kv_transfer_bootstrap_ms`, `kv_transfer_alloc_ms` |
| P/D | paused, retracted | `num_paused_reqs`, `#retracted-req` / `num_retracted_reqs` (0 here) | - |
| D | prepare (receive -> prealloc queue) | - | `per_stage{decode_prepare}` |
| D | prealloc queue (handshake + KV alloc) | `#prealloc-req` / `num_decode_prealloc_queue_reqs` | `per_stage{decode_bootstrap}` |
| D | transfer queue (KV allocated, waiting for P's KV; spans P's queue+forward+send under early allocation) | `#transfer-req` / `num_decode_transfer_queue_reqs` | `per_stage{decode_transferred}` |
| D | host-receive queue (only if host-receive threshold < 1) | `num_decode_host_receive_queue_reqs` (0) | - |
| D | deferred KV release | `num_decode_deferred_kv_release_reqs` | `decode_deferred_kv_release_seconds` |
| D | waiting queue (KV arrived, waiting for a decode slot) | `#queue-req` / `num_queue_reqs` | `per_stage{decode_waiting}` |
| D | first output (prebuilt batch) | - | `per_stage{fake_output}` |
| D | running decode | `#running-req` / `num_running_reqs` | per-request decode time: not exported per stage |
| - | not observable in our data | router queue, P tokenizer -> scheduler | - |

## 2. Per 5-minute window, bucket distribution (share of requests completing the stage in that window)
Only the histograms that were scraped every 5 s in this run are available per window (`gauges.txt`: `queue_time_seconds`,
`kv_transfer_*`). The per_stage histograms were not in that scrape; from r24/r25 on they are scraped every 15 s
(`runs/chain/scrape_stages.sh`, file `runs/<tag>/stages.txt`), so r24/r25 get this table for every stage.
Tool: `scripts/analysis/stagebuckets.py` (NFS `$N/analysis/stagebuckets.py`).

### port 6100  queue_time_seconds  stage=-  (requests completing the stage per window; bucket bounds approximate)
| window (min) | phase | n | <10ms | 10-100ms | 0.1-0.5s | 0.5-1s | 1-2s | 2-5s | 5-10s | 10-30s | 30-60s | 60-120s | 120-300s | >300s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0-5 | - | 405 | 2% | 40% | 8% |  |  | 4% | 2% | 7% | 18% | 17% | 2% |  |
| 5-10 | warmup | 304 |  |  |  |  |  |  |  |  |  | 3% | 72% | 26% |
| 10-15 | warmup | 162 |  |  |  |  |  |  |  |  |  |  |  | 100% |
| 15-20 | warmup | 99 |  |  |  |  |  |  |  |  |  |  |  | 100% |
| 20-25 | warmup | 413 | 2% | 39% | 13% | 1% | 3% | 8% | 9% | 11% |  |  |  | 13% |
| 25-30 | warmup | 334 |  |  |  |  |  |  |  | 10% | 16% | 16% | 55% | 3% |
| 30-35 | warmup | 692 | 53% | 21% | 2% | 2% | 3% | 2% | 3% | 3% | 1% |  |  | 11% |
| 35-40 | profiling | 4550 | 10% | 78% | 1% | 2% | 2% | 3% | 2% | 2% | 1% | 0% | 0% |  |
| 40-45 | profiling | 4434 |  | 88% | 0% | 2% | 2% | 3% | 1% | 0% | 1% | 1% | 2% | 0% |
| 45-50 | profiling | 4563 |  | 88% | 1% | 2% | 2% | 2% | 1% | 1% | 0% | 0% | 1% | 1% |
| 50-55 | profiling | 4032 |  | 86% | 2% | 2% | 2% | 2% | 2% | 1% | 0% | 0% | 1% | 2% |


### port 6100  kv_transfer_latency_ms  stage=-  (requests completing the stage per window; bucket bounds approximate)
| window (min) | phase | n | <10ms | 10-100ms | 0.1-0.5s | 0.5-1s | 1-2s | 2-5s | 5-10s | 10-30s | 30-60s | 60-120s | 120-300s | >300s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0-5 | warmup | 465 | 19% | 2% | 62% | 17% |  | 1% |  |  |  |  |  |  |
| 5-10 | warmup | 265 | 24% |  | 56% | 20% |  | 0% |  |  |  |  |  |  |
| 10-15 | warmup | 151 | 26% | 6% | 32% | 36% |  |  |  |  |  |  |  |  |
| 15-20 | warmup | 91 | 5% | 21% | 12% | 62% |  |  |  |  |  |  |  |  |
| 20-25 | warmup | 507 | 6% | 12% | 25% | 36% |  | 20% |  |  |  |  |  |  |
| 25-30 | warmup | 255 | 24% |  | 75% | 2% |  |  |  |  |  |  |  |  |
| 30-35 | warmup | 1556 | 23% | 27% | 39% | 11% |  |  |  |  |  |  |  |  |
| 35-40 | profiling | 4491 | 15% | 40% | 24% | 21% |  | 1% |  |  |  |  |  |  |
| 40-45 | profiling | 4500 | 16% | 39% | 29% | 15% |  | 0% |  |  |  |  |  |  |
| 45-50 | profiling | 4602 | 15% | 44% | 27% | 14% |  | 0% |  |  |  |  |  |  |
| 50-55 | profiling | 3066 | 16% | 43% | 25% | 16% |  | 0% |  |  |  |  |  |  |


### port 6100  kv_transfer_bootstrap_ms  stage=-  (requests completing the stage per window; bucket bounds approximate)
| window (min) | phase | n | <10ms | 10-100ms | 0.1-0.5s | 0.5-1s | 1-2s | 2-5s | 5-10s | 10-30s | 30-60s | 60-120s | 120-300s | >300s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0-5 | warmup | 465 | 51% | 48% | 0% | 0% |  |  |  |  |  |  |  |  |
| 5-10 | warmup | 265 | 17% | 83% |  |  |  |  |  |  |  |  |  | 0% |
| 10-15 | warmup | 151 | 6% | 94% |  |  |  |  |  |  |  |  |  |  |
| 15-20 | warmup | 91 | 11% | 89% |  |  |  |  |  |  |  |  |  |  |
| 20-25 | warmup | 507 | 66% | 30% | 1% | 2% |  | 0% |  |  |  |  |  |  |
| 25-30 | warmup | 255 | 69% | 29% | 1% | 0% |  | 0% |  |  |  |  |  |  |
| 30-35 | warmup | 1556 | 92% | 1% | 5% | 1% |  | 0% |  |  |  |  |  |  |
| 35-40 | profiling | 4491 | 87% | 2% | 6% | 4% |  | 0% |  |  |  |  |  | 0% |
| 40-45 | profiling | 4500 | 89% | 0% | 7% | 3% |  | 0% |  |  |  |  |  |  |
| 45-50 | profiling | 4602 | 89% | 0% | 8% | 3% |  |  |  |  |  |  |  |  |
| 50-55 | profiling | 3066 | 90% | 0% | 7% | 3% |  | 0% |  |  |  |  |  |  |


## 3. Per phase (warmup / profiling), bucket distribution of every per_stage histogram
Source: client `server_metrics_export.json` (aiperf phase-level histogram deltas, summed over the 4 DP ranks).

| phase | engine | stage | n | <10ms | 10-100ms | 0.1-0.5s | 0.5-1s | 1-2s | 2-5s | 5-10s | 10-30s | 30-60s | 60-120s | 120-300s | >300s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| warmup | D | decode_bootstrap | 1783 | 100% | 0% |  |  |  |  |  |  |  |  |  |  |
| warmup | D | decode_prepare | 1783 | 100% |  |  |  |  |  |  |  |  |  |  |  |
| warmup | D | decode_transferred | 1783 |  |  |  | 0% | 8% | 15% | 4% | 4% | 5% | 13% | 21% | 30% |
| warmup | D | decode_waiting | 1783 | 100% |  |  |  |  |  |  |  |  |  |  |  |
| warmup | D | fake_output | 1783 | 100% |  |  |  |  |  |  |  |  |  |  |  |
| warmup | P | chunked_prefill | 13718 |  |  | 1% | 89% | 10% | 0% | 0% |  |  |  |  |  |
| warmup | P | prefill_bootstrap | 1783 | 37% | 60% | 2% | 1% | 0% |  |  |  | 0% |  |  |  |
| warmup | P | prefill_forward | 1783 |  |  |  | 2% | 20% | 26% | 38% | 12% | 1% |  |  |  |
| warmup | P | prefill_transfer_kv_cache | 1783 | 13% | 10% | 1% | 69% | 6% | 2% |  |  |  |  |  |  |
| profiling | D | decode_bootstrap | 18605 | 100% |  |  |  |  |  |  |  |  |  |  |  |
| profiling | D | decode_prepare | 18605 | 100% |  |  |  |  |  |  |  |  |  |  |  |
| profiling | D | decode_transferred | 18166 |  |  |  | 1% | 59% | 32% | 4% | 2% | 0% | 1% | 1% | 1% |
| profiling | D | decode_waiting | 18166 | 100% |  |  |  |  |  |  |  |  |  |  |  |
| profiling | D | fake_output | 18166 | 100% |  |  |  |  |  |  |  |  |  |  |  |
| profiling | P | chunked_prefill | 9936 |  |  | 2% | 80% | 18% | 0% |  |  |  |  |  |  |
| profiling | P | prefill_bootstrap | 18605 | 89% | 1% | 0% | 9% | 0% | 0% |  |  |  |  |  |  |
| profiling | P | prefill_forward | 18186 |  |  |  | 14% | 76% | 6% | 4% | 0% |  |  |  |  |
| profiling | P | prefill_transfer_kv_cache | 18166 | 7% | 49% | 1% | 42% | 1% | 0% |  |  |  |  |  |  |

## 4. Remaining full appendix
All 9 per-window tables (P and D, incl. kv_transfer_alloc/bootstrap/speed/size and D queue_time): `stagebuckets.py` output for r20-p3,
reproduce with `python3 $N/analysis/stagebuckets.py $N/runs/s12-v3037r20-p3-c768f/gauges.txt --prof <profile_export.jsonl> --bin 300`.
