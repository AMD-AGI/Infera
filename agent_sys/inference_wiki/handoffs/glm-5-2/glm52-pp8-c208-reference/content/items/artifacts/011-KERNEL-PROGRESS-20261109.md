448:   - decode step time at the same load −1~−2 ms (bs 16–26, about −3~−4%), interactivity +6%, consistent with the trace prediction (absorb −0.95 ms/step + fused2 −0.45~−0.57 ms/step).
449:   - Throughput unchanged: 4+4 C104 is prefill-limited at this point (prefill waiting 3.17 → 4.73, time slices with a queue 70% → 77%, TTFT mean +0.6 s). decode got faster,
450:     and requests leave decode earlier, but prefill is not faster, so throughput stays flat and TTFT rises slightly. **On TP4 this set of changes buys only interactivity, not throughput**; to raise throughput, prefill must get faster,
451:     or concurrency must go up, trading the interactivity headroom for throughput (e.g. check whether C112 / C120 stay within the interactivity constraint).
960:     |---|---|---|---|---|
961:     | 11-06 22:27 | production PP8 | node-001 → node-002 | 56,593 | 324 ms |
962:     | 11-09 12:25 | kopt (with KV cap) | node-003 → node-004 | 53,341 | 339 ms |
963:     | 11-09 17:44 | kopt-nocap (64c) | node-005 → node-006 | 56,595 | 323 ms |
964:     | 11-10 21:40 | mt4q2 (recomputed) | node-005 → node-007 | 54,407 | 358 ms |
965:     | 11-11 08:22 | kopt-nocap | node-003 → node-004 | 54,506 | 362 ms |
966: 
