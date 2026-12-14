# Gap decomposition: ppda1 (our 4+4 stack) vs the reference kit, AgentX C80 (2026-10-23)

Both sides: PP4xTP1 prefill + TP4/DPA4 decode, simulated acceptance 3.61, InferenceX 918524ff, 3600 s window,
score per GPU over 8 GPUs. Server-side histograms are cumulative (include warm-up). Single run each.

## Client side

| metric | ours (ppda1) | reference |
|---|---|---|
| score tok/s/chip | 34,288 | 37,310 |
| completed requests | 8,605 | 9,264 |
| qps | 2.372 | 2.553 |
| TTFT mean / p90 s | 9.10 / 22.95 | 5.53 / 10.83 |
| e2e - TTFT s | 19.36 | 19.31 |
| TPOT / ITL ms | 20.0 | 20.3 |

## Decode stage histograms per DP rank (mean seconds; count)

| stage | dp0 ours / ref | dp1 ours / ref | dp2 ours / ref | dp3 ours / ref |
|---|---|---|---|---|
| decode_bootstrap | 3.6886 / 1.1930 | 7.4469 / 0.9648 | 5.1956 / 1.6512 | 3.5973 / 1.2181 |
| decode_transferred | 6.9338 / 7.2057 | 7.4038 / 6.7719 | 6.9351 / 7.9166 | 7.4422 / 7.1627 |
| decode_waiting | 0.0026 / 0.0002 | 0.0001 / 0.0001 | 0.0095 / 0.0001 | 0.0015 / 0.0002 |
| fake_output | 0.0582 / 0.0006 | 0.0582 / 0.0005 | 0.0585 / 0.0005 | 0.0585 / 0.0006 |
| request count (decode_bootstrap) | 2,379 / 2,708 | 2,379 / 2,923 | 2,379 / 2,152 | 2,379 / 2,418 |

Decode ITL mean: 0.0198 s on both sides.

## Prefill stage histograms per PP rank (mean seconds)

| stage | pp0 ours / ref | pp1 ours / ref | pp2 ours / ref | pp3 ours / ref |
|---|---|---|---|---|
| queue_time | 3.2115 / 3.1582 | 3.1053 / 3.0244 | 3.0463 / 2.9329 | 2.9622 / 2.8133 |
| prefill_forward | 2.2639 / 2.2518 | 2.2265 / 2.2145 | 2.1886 / 2.1729 | 2.0815 / 2.0704 |
| prefill_transfer_kv_cache | 2.0519 / 2.1469 | 1.9780 / 2.0797 | 1.9172 / 2.0284 | 1.8705 / 1.9912 |
| prefill_bootstrap | 4.9976 / 1.2480 | 5.0158 / 1.2274 | 5.0334 / 1.2089 | 5.0504 / 1.1937 |

`prefill_bootstrap` differs by about the same amount as decode `decode_bootstrap`; that it is the same wait seen from
the prefill side is an inference (not checked in code).

## Prealloc-queue attribution (ours, 5 s samples of decode /metrics)

| condition among rank-samples with prealloc queue > 0 | share |
|---|---|
| own rank token_usage >= 0.9 | 75.8 % |
| another rank token_usage < 0.8 with an empty queue | 93.4 % |
| own rank at the running cap | 0.3 % |

Prealloc queue (sum over ranks): mean 10.7 / max 52 (ours, /metrics every 5 s) vs mean 1.6 / max 25 (reference,
log lines in 10 s bins) — different sampling methods; the gap is far larger than the method difference.

## Ruled out (equal within noise or shown not binding)

| candidate | evidence |
|---|---|
| decode KV pool size | 3.04M vs 3.00M tokens per rank (+1.4 % ours) |
| decode running cap / graph coverage | queued rank at the cap in 0.3 % of samples; every running bs captured |
| KV transfer | per-request transfer 2.7-4.8 vs 1.9-3.2 GB/s (ours faster); transfer stage equal |
| prefill | same queue, forward and transfer stage times; HiCache 260 vs 250 GB no visible effect |
| router R1 guard release / session affinity | code read: cannot change any pick with one prefill worker |
