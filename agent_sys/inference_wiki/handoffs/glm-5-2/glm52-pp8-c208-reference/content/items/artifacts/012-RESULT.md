335: - **2 × PP4 → 1 × PP8** (not tested): the benefit is a single radix tree + HiCache (8 × 250 GB), avoiding the duplicate caching of two instances (if the +8.5% fresh compute above can be recovered, that is throughput when prefill-limited);
336:   weights per GPU halved (about 51 GB), the prefill device KV pool roughly doubles, less load-back. Cost: an 8-stage pipeline needs ≥ 8 chunks in flight to avoid bubbles (essentially full when queued, which is 92% of the time); longer pipeline latency in single-request TTFT;
337:   7 inter-stage activation transfers per chunk (8,192 × 6,144 × 2 B, about 100 MB each, about 1–2 ms on XGMI, negligible against about 160 ms of compute per stage); PP8 has never run on this stack (the PP-related patches were all validated with PP4). Expected −3% to +5%.
484: - **1P(PP8) + 1D (TP8 / DP8 decode) C208 56,593** (11-06 23:36, node-001 → node-002, 16 GPUs, pkg kit + fdbafb60, K3 / 2.99): highest so far.
485: 
486: | Config (C208, 16 GPUs) | Throughput | Interactivity p50 / p90 | TTFT p50 / p90 | prefill fresh compute / mean queue | decode busiest rank median / p90 |
487: |---|---|---|---|---|---|
488: | 2P1D (2 × PP4 prefill, SPF) | 54,094 | 77.2 / 65.7 | 4.16 / 8.01 s | — / 6, 6 | — |
489: | 1P(PP8) + 1D | **56,593** | 86.0 / 70.9 | 7.50 / 14.47 s | 20,453 tok/s / 52.6 | 12 / 17 |
490: 
491:   Throughput +4.6%, interactivity p90 +7.9%, TTFT p90 +81% (the single PP8 prefill has a queue 92% of the time). At the same interactivity, about 13% higher than the 4+4 frontier (interpolated about 49,990).
492:   PP8 gate (11-05 23:44): smoke 6/6, probe 0.985, 16k 32/32 + 31/32, acceptance length 3.60.
497: - `MC_DISABLE_HIP=1` committed (347b9b38, README note 12); C104 52,409 (same-node baseline 53,057, -1.2%, single run).
498: - `MTP_STEPS` (K3 / K4 / K5, the sweep sets the acceptance length from the golden table) and `DECODE_WORKERS=2` (1P2D) committed (bf61a7c7, 11-06 21:35).
499: - v2 two-node 4+4 C104 53,055 (11-07, node-008 → node-003): pkg kit two-node 53,666 (-1.1%), v2 single-node 52,409 (+1.2%); v2 has no regression on two nodes.
