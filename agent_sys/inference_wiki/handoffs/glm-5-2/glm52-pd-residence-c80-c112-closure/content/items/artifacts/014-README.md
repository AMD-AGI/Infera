732: - **C192 is dominated by C176**: throughput −4.2%, p90 interactivity −2%, TTFT p90 +44% (mean +88%), consistent with cluster B (−4.7%). The peak of 2P(PP4)+1D is at C176.
733: - **prefill saturates**: share of time with queueing on the two instances 44% / 59% → **92% / 92%**, mean queue 1.56 / 2.35 → 8.85 / 8.15; newly computed 23.6k → 24.4k tok/s (+3.5%, topped out),
734:   while the two instances are actually more balanced (12.8k / 11.6k).
735: - **decode running is unchanged**: total median 102 (C176 102), busiest rank 18 / 23, per-step time still on the plateau (@18 76 ms). The extra 16 concurrent requests all turn into queueing.
736: - **decode KV is filled by in-flight requests**: requests waiting for KV transfer 25.5 → **46.3**; mean usage 0.66 → 0.77, busiest rank p50 / p90 0.76 / 0.87 → 0.89 / 0.98 (including pre-allocation
737:   p90 1.52), time with some rank > 0.9: 5% → **44%**, max waiting for pre-allocation: 3 → 20. Mechanism: decode pre-allocates KV for a request at handshake, and prefill starts computing only after it gets the decode destination address,
738:   so requests queued in prefill already hold decode KV but produce no tokens. The decode KV pressure is a result of prefill saturation, not of more requests running on decode.
739: - **TTFT got worse in every bucket**: < 2k p50 / p90 3.77 / 7.87 → 4.76 / 10.11 s; 8–32k 6.47 / 18.99 → 10.67 / 46.84 s; ≥ 32k 14.8 / 53.0 → 35.3 / **205** s.
740: - **Conclusion**: C192 hits two limits at once: the capacity of the two PP4 prefills, and the decode KV held by in-flight requests. Going higher with 2P(PP4)+1D first needs more prefill capacity (e.g. 3P);
741:   expanding decode KV (DCP) can only relieve the latter. To be discussed tomorrow.
