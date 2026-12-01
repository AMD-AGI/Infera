# Q10 - Request distribution over SGLang PD queues/states per time window, current best config (2026-11-30)

Run: `s12-v3037r20-p3-c768f` (best FAST score 208,814 tok/s/GPU; P4D4 on crusoe v3-037: P TP4 DPA4 EP4 SPF + HiCache 1.5 + P3 overlay,
D TP4 DPA4, c768). Source: `runs/s12-v3037r20-p3-c768f/gauges.txt` (5 s scrapes of P :6100 and D :6200 /metrics) and the client's
`runs/s12-v3037r20-p3-c768f-c768/bench/aiperf_artifacts/profile_export.jsonl`. Tool: `scripts/analysis/qreport.py` (NFS
`$N/analysis/qreport.py`), bin 300 s. Values = engine total over the 4 DP ranks, mean over the scrapes in the window [FH arithmetic].

Metric meanings (code, sglang 6be0d75 `metrics_reporter.py`, cited in kvcmp/metric_semantics.md lines 75-86):
- P `num_queue_reqs` = WAITING list: bootstrapped, waiting for prefill compute (:1444-1446).
- P `num_prefill_bootstrap_queue_reqs` = PD_BOOTSTRAP list: waiting for the D handshake/allocation before P may compute (:1449-1451).
- P `num_running_reqs` = requests in the CURRENT prefill forward batch (P never populates running_batch); a batch snapshot, not a list.
- P `num_prefill_inflight_queue_reqs` = PD_SENDING list: forward done, KV send not yet confirmed (:1452-1454).
- D `num_decode_prealloc_queue_reqs` = waiting for D KV allocation (:1458-1460).
- D `num_decode_transfer_queue_reqs` = D KV allocated, waiting for P's KV to arrive (:1461-1463). With bootstrap-time allocation this list
  holds a request from bootstrap on, i.e. WHILE it is still queued/computing on P: the same request is counted in P queue AND D transfer.
- D `num_running_reqs` = decode batch size at report; `num_queue_reqs`, `retracted`, `paused`, host_receive, deferred_kv_release = 0 here.

Phases (client): warmup +3.0..+34.1 min, profiling +34.2..+54.6 min (from scrape t0).

### P (port 6100), engine total over DP ranks, mean per window
| window (min) | phase | client completed-in-flight* | queue | prefill_bootstrap_queue | running | prefill_inflight_queue |
|---|---|---|---|---|---|---|
| 0-5 | - | 294 | 216.8 | 0.0 | 2.0 | 1.4 |
| 5-10 | warmup | 458 | 443.8 | 0.0 | 4.5 | 0.9 |
| 10-15 | warmup | 234 | 224.5 | 0.0 | 4.2 | 0.5 |
| 15-20 | warmup | 104 | 97.2 | 0.0 | 4.3 | 0.3 |
| 20-25 | warmup | 24 | 48.9 | 0.1 | 4.9 | 2.0 |
| 25-30 | warmup | 216 | 200.8 | 0.0 | 4.4 | 0.9 |
| 30-35 | warmup | 36 | 25.3 | 0.1 | 5.4 | 2.8 |
| 35-40 | profiling | 201 | 90.8 | 1.1 | 11.8 | 11.2 |
| 40-45 | profiling | 381 | 428.1 | 0.9 | 11.9 | 10.6 |
| 45-50 | profiling | 281 | 448.6 | 0.9 | 11.4 | 10.3 |
| 50-55 | profiling | 220 | 450.3 | 0.6 | 10.5 | 9.3 |
| 55-60 | - | 0 | 0.0 | 0.0 | 0.0 | 0.0 |

### D (port 6200), engine total over DP ranks, mean per window
| window (min) | phase | client completed-in-flight* | decode_prealloc_queue | decode_transfer_queue | running | queue | retracted | paused | decode_host_receive_queue | decode_deferred_kv_release |
|---|---|---|---|---|---|---|---|---|---|---|
| 0-5 | - | 324 | 0.0 | 244.5 | 1.8 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| 5-10 | warmup | 458 | 0.0 | 716.0 | 5.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| 10-15 | warmup | 234 | 0.0 | 716.0 | 5.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| 15-20 | warmup | 104 | 0.0 | 716.0 | 5.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| 20-25 | warmup | 24 | 0.0 | 615.5 | 4.3 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| 25-30 | warmup | 216 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| 30-35 | warmup | 36 | 0.0 | 8.4 | 7.4 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| 35-40 | profiling | 201 | 0.0 | 115.9 | 152.1 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| 40-45 | profiling | 381 | 0.0 | 451.2 | 179.8 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| 45-50 | profiling | 281 | 0.0 | 472.3 | 150.1 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| 50-55 | profiling | 220 | 0.0 | 475.3 | 147.1 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| 55-60 | - | 0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| 60-65 | - | 0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |

\* client column = requests in profile_export.jsonl with start <= t < end (completed records only; export has no cancelled records).
It is BELOW the server-side total (D transfer + D running ~620 in profiling) - why is not established (candidate: client timestamps vs
server admission; check by joining router request logs).

## Observations (no mechanism claimed)
- Profiling, steady (40-55 min): of ~620 requests inside the PD system, ~470 (76%) sit in D's transfer queue, i.e. waiting for P;
  on P ~450 are in the WAITING list, ~11 in the prefill batch, ~10 sending KV; D decodes ~150 (37/rank).
- P bootstrap queue ~1 and D prealloc queue 0 throughout: no request waited for D memory; D admission is not KV-bound.
- Warmup 5-25 min: D transfer queue reads exactly 716.0 and running 5.0 for 15+ min while P's queue drains 444 -> 49: D gauges look
  frozen while D is idle (they update with D scheduler reports); treat D warmup values as unreliable.
