# q16: r48l warmup-tail hang (v3-171, 2026-12-01 01:45-01:56Z) - first-hand log facts, cause open

Run dir /shared_nfs/yihou/dsv41_vllm_pd_20261119/runs/s16-v3171r48l-2p1d-cap2lr-mr480-m085d084 (logs kept).
- Client: 1985 warmup requests sent, 1983 returned, 2 in flight from ~01:45Z to the stop at 01:56Z; all GPUs 0%.
- Router (router.log, ANSI stripped): 1986 chat "started processing" (1985 + smoke), 1984 "finished". The two unfinished requests are
  request_id 3d3d8090-7fdd-48df-a5a7-15025e4b4811 and 749e5b45-f12e-4912-9013-b92e77f82eee, both started 01:33:59Z. The same ids'
  previous turns ran 01:12:31 -> 01:31:00 and 01:12:32 -> 01:33:57 (x-correlation-id is reused across turns of a session).
- Router chat latency over the 1984 finished: p50 169 s, p90 683 s, p99 1158 s, max 1285 s (latency field in us; smoke 3.8 s).
  So a 22-min-old request is not by itself outside the warmup distribution; the abnormal part is that no engine was working on it.
- Engines: p0 994 + p1 990 = 1984 chat 200 lines, d0 1984, no non-200 (= 1983 warmup + smoke). So neither P nor D logged a response
  for the two requests. (sglang/uvicorn access line timing for the PD prefill leg not verified: it may be written at response start
  or end.) Last P Prefill batch lines (01:44-01:45Z) show #queue-req 0 #bootstrap-req 0.
- Router startup ERRORs: AddTokenizer / tokenizer_registration "Failed to download tokenizer" at 01:10:03-04Z (same class seen at boot;
  effect on routing not checked).
- Not known: whether the router ever dispatched the two requests to P/D, and where they waited. Next time (watchdog WTAIL): live P/D
  /metrics per DP, router /workers loads, and P /v1/loads at trigger time.
