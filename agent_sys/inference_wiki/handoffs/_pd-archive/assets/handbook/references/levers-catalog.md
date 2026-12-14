# Select a lever by measured mechanism

| Change | Consider when | Watch while testing |
|---|---|---|
| Concurrency, admission, scheduling or prefill cadence | Offered load fails to keep desired stages full, or long waits change request circulation | In-flight work, queue age, completed-turn mix, TTFT, ISL and per-ranked policy |
| KV pool sizing, memory fraction, weight placement, offload | A device or host arena saturates or spills | Model/draft footprint, scratch and pinned memory, prefix boundaries and per-group hit/eviction |
| Prefix lifecycle and write policy | Admitted requests recompute despite reusable history, or copies dominate | Match at admission, usable checkpoint boundary, group residency, actual load-back and store cost |
| Chunk size, mixed phases, prefill/communication overlap | Extend cadence or waiting limits throughput | Kernel engagement, step wall time, all-rank collective order, long-gap rate and correctness |
| TP/EP/PP/DP/DCP or replica layout | Capacity, skew or interconnect dominates | KV heads per rank and replication, GPU denominator, collective wait, per-stage/page fit, draft path |
| P:D ratio, router, transfer backend and placement | A PD leg queues or transfer CPU/GPU time is exposed | Latency of each queue state, transfer bytes and NIC/rank balance, session affinity |
| Speculative draft/depth | Per-token decode is large and accepted work remains stable | Real acceptance, wasted draft cost, graph and proposal path, end-to-end quality |
| Kernel dispatch, work-list, tuned GEMM, EP balance | Current profile shows spend on repeatable site/shape | Match live shape, correct output, numerical tolerance, JIT, peer wait and next-stage work |
| Runtime or stability workaround | Crashes or bimodal steps correlate with an effective env/default or deployment change | Healthy same-node control, failure count and isolated throughput measurement |

Re-evaluate leverage after baseline, runtime or layout changes. Improving device hit alone can add host stalls or reduce the number of useful sessions that finish. The evidence index supplies examples by topology and outcome.

Detailed GLM-5.2 version with commands, values and incidents: [levers-catalog.md](../handoffs/glm52-case-study/items/references/levers-catalog.md).
