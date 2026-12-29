448:   - decode step time at the same load −1~−2 ms (bs 16–26, about −3~−4%), interactivity +6%, consistent with the trace prediction (absorb −0.95 ms/step + fused2 −0.45~−0.57 ms/step).
449:   - Throughput unchanged: 4+4 C104 is prefill-limited at this point (prefill waiting 3.17 → 4.73, time slices with a queue 70% → 77%, TTFT mean +0.6 s). decode got faster,
450:     and requests leave decode earlier, but prefill is not faster, so throughput stays flat and TTFT rises slightly. **On TP4 this set of changes buys only interactivity, not throughput**; to raise throughput, prefill must get faster,
451:     or concurrency must go up, trading the interactivity headroom for throughput (e.g. check whether C112 / C120 stay within the interactivity constraint).
