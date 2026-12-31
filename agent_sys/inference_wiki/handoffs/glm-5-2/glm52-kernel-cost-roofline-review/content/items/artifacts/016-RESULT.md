102: - **Idle before the verify graph 0.59 → 0.03 ms/step**: the `.item()` in `select()` is gone (prediction holds); idle per step at most 1.9 ms (predicted 1.5–2 ms).
103: - **00:20 correction**: the extra idle stretch of about 34–47 ms on DP0 (and on DP1 the second time) is at the start of the trace (the first step after the profile starts: the first `hipGraphLaunch` 6.9 ms, followed by
104:   the `hipEventSynchronize` of `process_batch_result_decode` waiting for it); it is the startup overhead of the capture itself, not a stall once every 40 steps; during that period the GPU had kernels running at all other times.
105:   After removing the first 60 ms of the trace, **the 8 traces show 0.52–0.83 ms idle per step** (DP0 0.83 / 0.59, DP1 0.74 / 0.59, DP2 0.74 / 0.58, DP3 0.71 / 0.52), about 1.3–2% of the step time.
106:   (Whether the 39 ms stall in the 10-30 trace is the same kind of startup overhead cannot be re-checked: that trace is not on this cluster.)
107: - The remaining idle is mainly the per-round CPU sync of DP attention: the GPU has gaps during `dp_attn.exchange_sync_rows` (gloo gather), 0–5 times in 40 steps, about 3 ms each (about 0.25–0.4 ms/step).
108:   The scheduler thread spends 39–50 ms in this gather each time (a whole step: the ranks wait here in lockstep for the slowest one); most of the time this overlaps with the previous step's GPU work, and idle shows up only when the GPU finishes first.
109: - **Assessment**: the gain in the inter-graph idle direction has been captured by the fix; removing all of the rest would save only about 0.5 ms/step (about +0.4% end-to-end), so no further investment.
250: | Fit | 21.3 + 0.70·busiest-rank requests + 1.66·busiest-rank context(M) + … | 17.8 + 0.80·busiest-rank requests + 0.64·busiest-rank context(M) + … |
251: | Weights per GPU (main model + NextN) | 113 + 6.9 GB | 74.2 + 4.6 GB |
252: | Read volume per step (1 verify + 3 draft steps and draft_extend, 4 NextN passes in total) | about 140 GB | about 88 GB |
253: | Bandwidth lower bound | about 21.6 ms | about 13.6 ms |
254: | Fixed overhead (intercept) minus the lower bound | **≈ 0 (already on the bandwidth roofline)** | **about +4 ms (TP8 kernels / communication did not get the benefit of halving the weights)** |
255: 
256: - The fixed part of TP4 is already on the bandwidth roofline: reducing it further is only possible by reading fewer bytes (dense layers in FP8: about 24 GB → 12 GB per GPU, about −1.8 ms; PTPC true FP8 has already halved the draft experts, around −1.4 ms, consistent with +1.6%)
