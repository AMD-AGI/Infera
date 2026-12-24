- r24 (<recorded-node>) done: P2D2 c640, B vLLM-aligned MoE 114,797 vs A 110,499 tok/s/GPU (+3.9%), GSM8K 0.895 / 0.885; TTFT p50 1.60 / 2.38 s,
  p90 244 / 225 s (very long tail). r24-B queues (profiling, per rank p50): P queue 183, P bootstrap 192, D prealloc 334, D transfer 188,
  D running 13 -> in P2D2 D's KV is held by early (bootstrap-time) allocations of requests still waiting on P.
- Serving traces r24 (8 steps TP0): gemm1_a4w4_port 1,275 us/call (= vLLM 1,240), RCCL 1.57 ms/call B vs 1.74 A (in-process 1.52, vLLM 1.59),
  sparse MLA 2.52 ms/call (vLLM 1.06) -> attention is the remaining kernel gap; port workflow running.
- In-process kernel tables (<recorded-node>, tool2 --trace added to both engines' prefill): MoE / RCCL / mHC on par; sparse MLA 2,501 vs 1,057 us.

## 2026-11-30 08:20-09:15Z (leader)
- r26pc slot A (r24-B config, P2D2 c640) 144,886 vs the same config in r24 slot B 114,797 (+26%); here the other slot was mostly idle.
