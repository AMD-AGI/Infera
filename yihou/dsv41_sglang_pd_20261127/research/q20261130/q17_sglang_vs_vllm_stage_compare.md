# q17: SGLang r47 vs vLLM llying-repro (489,954) - per-stage comparison, 2026-12-01 03:50Z

Sources (first-hand):
- vLLM: /shared_nfs/yihou/dsv41_vllm_pd_20261119/llying_repro/w/logs/pd1p1d-c640-r4-a4w4p-1124T1544 (analysis/compare.txt,
  agentx-c640/agentx_conc640_conc640.json, prefill.cmd). 1P1D, 4 GPUs, c640.
- SGLang: /shared_nfs/yihou/dsv41_vllm_pd_20261119/runs/s16-v3160r47-1p1d-cap2-mr480-m085d084 (p0/d0 server.log Prefill/Decode
  batch lines in the measurement window 00:00-00:20Z = 1200 s; client.log). 1P1D, 4 GPUs, c640. Score 171,196.9.

| stage | vLLM repro | SGLang r47 |
|---|---|---|
| P uncached prefill per P GPU (per DP rank) | ~40k tok/s (computed 280M over the run, 2 P GPUs; earlier baseline 39-43k) | 39.3k tok/s (47.2M new tokens per rank / 1200 s) |
| P prompt tokens computed (cache miss share) | ~3.9% (P prompt 7.10B = GPU hit 5.85B + CPU/UMBP hit ~0.97B + computed 0.28B) | 12.2% (new 94.4M vs cached 676.8M over both ranks) |
| prefix hit reported | P engines 0.82/0.83 GPU; overall 0.980 incl. UMBP external tier | client server-metric 90.6% -> 88.0% over the window, falling |
| P host tier | UMBPStoreConnector (UMBP_STANDALONE_ADDRESS, umbp=1) in a MultiConnector with Mooncake | HiCache ratio 1.5: ~130 GB host per P rank (swa 36.9 + c1 32.8 + c2 49.1 + indexers); cpu_kv_usage 100% all window |
| D running reqs per rank | 208.6 avg (p50 225) | DP0 83.9, DP1 23.0 |
| D KV usage | 0.59-0.60 avg | DP0 0.63, DP1 0.86; pre-allocated share 0.42 / 0.80 |
| D waiting / transfer | waiting 3.8; D queue time 0.44 s | transfer queue 120 / 149, prealloc queue 78 / 154 |
| D decode throughput per rank | ~208 x 3.5 / 0.11 s ITL (estimate) | 5,134 / 1,438 gen tok/s |
| P queue | waiting 28-30, P queue time mean 3.7 s | #queue-req mean 130 per rank |

Reading (what the numbers show; mechanism not proven):
- P compute per GPU is at parity. SGLang computes ~3x the share of prompt tokens (12.2% vs ~3.9%), so at equal P speed it can
  admit ~1/3 the requests. That ratio matches the ~3x score gap.
- The SGLang host tier is full (cpu_kv_usage 100%) and the hit rate falls through the window; vLLM uses an external UMBP tier.
- The D symptoms (KV held by transfer/prealloc, low running) sit behind a P backlog (queue ~130 per rank): requests wait at P
  while D has already pre-allocated for them.
Open: exact vLLM UMBP capacity; SGLang hit breakdown device vs host; whether a larger HiCache ratio alone closes it.
Constraint: UMBP was ruled out by the 11-30 04:20Z user decision (allowed only if the KB shows GLM-5.2/Muse used it).
