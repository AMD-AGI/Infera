4: 
5: ## 1. Data sources and definitions
6: 
7: - **1P1D c384 / c768**: the two runs of this study, data in `raw/<run ID>/`. The two runs use different configurations (see section 5 of the experiment report): c384 uses concurrent dispatch, P uses dmabuf 0.82, kv-aware does not hit; c768 uses serial dispatch, P/D both use GEM 0.9, kv-aware fixed.
8: - **agg c384 (reproduction)**: the same nightly reproduced with the InferenceX recipe (2 GPUs, DP2 + UMBP + vllm-router), with full engine metrics; it serves as the engine-side reference for InferenceX; data in `reference/agg-ix-dp2-umbp-c384-1120T0515/`.
9: - **InferenceX c384**: public API, 2026-11-21 curve, also `nightly-9c1d45c2`, client-side metrics only, see `reference/inferencex_dsv41flash_mi355x_vllm_agentx.json`.
10: 
11: Definitions:
12: - Engine metrics come from AIPerf's `server_metrics_export.csv`. **Histogram rows have one more column than the header**: in order count, count_rate, sum, sum_rate, mean, p1…p99, and finally the bucket counts. The p50/p90 in this document are obtained by merging the buckets of all ranks of the same role and interpolating linearly; the mean is sum/count (`scripts/compare_runs.py`). Gauge rows align with the header.
13: - Percentiles cannot be added; **only means can be added segment by segment**, so the TTFT breakdown uses means.
14: - The router's TTFT histogram tops out at a 30 s bucket (the request duration is 60 s), so the router-side p90 at c768 is truncated; only the mean is used.
15: - Client ITL is AIPerf's (e2e − TTFT)/(output tokens − 1); the engine-side "time per step" is the time of one decode iteration; with MTP each step emits about 3.5 tokens on average.
16: 
17: ## 2. Overall metrics
48: 
49: | Stage | 1P1D c384 (concurrent dispatch) | **1P1D c768 (serial dispatch)** | agg c384 (reproduction) |
50: |---|---|---|---|
51: | Client → router starts dispatch (difference of means) | 0.16 | 0.18 | ≈ 0 |
52: | ① P queueing | 0.29 / 3.33 (1.20) | **13.86 / 29.79 (15.40)** | 0.93 / 3.40 (1.49) |
53: | ② P processing (incl. UMBP load) | 0.59 / 0.98 (0.64) | 0.87 / 1.30 (0.93) | 0.66 / 1.04 (0.74) |
54: | ③ P done → D emits first token | mean about 0.44 | 0.66 / 5.73 (1.96) | N/A |
55: |  of which D queueing | overlaps ①② | 0.43 / 5.58 (1.75) | — |
56: |  of which Mooncake KV transfer | 0.010 / 0.030 (0.013) | 0.013 / 0.040 (0.016) | — |
57: | ④ D processing (first token → last token) | 8.1 / 42.3 (18.1) | 12.4 / 67.9 (28.2) | 20.9 / 113.0 (47.0) |
58: |  time per step p50 / p90 | 0.062 / 0.073 | 0.117 / 0.144 | 0.093 / 0.395 |
59: | ⑤ D done → client receives end | ≈ 0 | ≈ 0 | ≈ 0 |
60: 
61: - c384 uses concurrent dispatch: D already receives the request when P starts and waits in place for the KV, so D's queueing overlaps ①②, and ③ can only be estimated as "D's mean TTFT − P's mean TTFT".
62: - ⑤ has no per-request engine data and is estimated from means (client first-to-last token interval − engine decode time); all three groups are within ±0.9 s and negative, mainly from differences in measurement definitions, and are treated as about 0.
63: 
64: **Mean TTFT breakdown**:
65: 
66: | | Client → router | P queueing | P processing | D queueing + first step | Router and engine front ends | Total |
67: |---|---|---|---|---|---|---|
68: | 1P1D c768 | 0.18 (1%) | **15.40 (83%)** | 0.93 (5%) | 1.96 (11%) | ≈ 0.02 | 18.51 |
69: | agg c384 | ≈ 0 | 1.49 (67%) | 0.74 (33%) | — | — | 2.23 |
70: 
71: ## 5. Prefill-side cache composition
72: 
73: | | 1P1D c384 | 1P1D c768 |
74: |---|---|---|
75: | Prompt tokens processed by P | 5.40e9 | 6.69e9 |
76: | GPU prefix hit | 77.6% | 59.1% |
77: | UMBP hit | 18.8% | 36.7% |
78: | Recompute needed | 3.6% (about 54k tok/s, 2 GPUs combined) | 4.2% (about 78k tok/s) |
79: 
80: ## 6. Main findings
81: 
82: 1. **c768 is saturated; the bottleneck is prefill queueing.** Each P rank processes only about 4 requests at a time, with about 116 queued; 83% of the mean TTFT is P queueing. Per-request P processing time is only 0.3 s more than at c384, yet queueing time rises from 1.2 s to 15.4 s.
83: 2. **P is not computing many new tokens.** About 96% of prompt tokens hit the cache; only about 4% are actually recomputed. What limits P throughput is the fixed per-request overhead: long contexts averaging 120k tokens, and the KV moved back from UMBP.
84: 3. **The working set exceeds P's GPU cache.** From c384 to c768, the GPU hit rate drops from 77.6% to 59.1% and the UMBP hit rate rises from 18.8% to 36.7%, while per-request P processing time rises in step from 0.64 s to 0.93 s (+46%). Meanwhile P's KV usage is only about 9%, which shows that few requests are in processing and most of the space on the GPU serves as prefix cache.
85: 4. **D's KV has also reached its cap, but it is not currently the main queueing point.** D KV usage p90 is 0.997 and time per step rises from 62 ms to 117 ms; but D's mean queueing is only 1.75 s, about 11% of TTFT.
86: 5. **Neither KV transfer nor the router is a bottleneck.** Mooncake transfer p90 40 ms; router plus the two engine front ends about 20 ms; client to router about 0.2 s.
91: The five points have identical configurations (serial dispatch, P/D GEM 0.9, kv-aware fixed, hyper 1.12.0), each a fresh deployment, all on node-001.
92: 
93: | | c512 | c576 | **c640** | c768 | c892 |
94: |---|---|---|---|---|---|
95: | run ID | `pd1p1d-c512-1123T0954` | `pd1p1d-c576-1123T1148` | `pd1p1d-c640-1123T0714` | `pd1p1d-c768-hyper-1121T1745` | `pd1p1d-c892-1123T0458` |
96: | Total throughput tok/s/GPU | 413,765 | 445,346 | **471,698** | 459,183 | 400,567 |
97: | Output throughput tok/s/GPU | 3,200 | 3,353 | 3,549 | 3,475 | 3,116 |
98: | TTFT p50 / p90 (s) | 2.17 / 8.58 | 2.81 / 10.94 | **5.20 / 15.88** | 16.96 / 31.75 | 42.89 / 73.69 |
99: | TTFT mean (s) | 3.89 | 4.85 | 7.35 | 18.51 | 47.75 |
100: | ITL p50 / p90 (ms) | 27.1 / 29.0 | 28.8 / 29.9 | 29.1 / 30.6 | 30.5 / 32.8 | 27.3 / 29.9 |
101: | Per-user decode p50 (tok/s) | 36.9 | 34.7 | 34.4 | 32.8 | 36.6 |
102: | End-to-end p50 / p90 (s) | 14.6 / 59.9 | 16.4 / 66.3 | 19.5 / 68.9 | 32.9 / 85.3 | 59.1 / 118.0 |
103: | P GPU prefix hit / UMBP hit / recompute | 82.3% / 13.9% / 3.8% | 77.4% / 18.9% / 3.8% | 73.2% / 22.9% / 3.9% | 59.1% / 36.7% / 4.2% | 22.0% / 73.2% / 5.0% |
104: | Prompt tokens processed by P (1 h) | 5.98e9 | 6.46e9 | 6.84e9 | 6.69e9 | 5.84e9 |
105: | P per rank in processing / queued (mean) | 2.9 / 17 | 3.2 / 24 | 3.8 / 43 | 3.9 / 116 | 3.7 / 299 |
106: | P queueing / processing time (mean, s) | 2.40 / 0.75 | 3.27 / 0.79 | 5.62 / 0.88 | 15.40 / 0.93 | 45.92 / 0.97 |
107: | P completed requests (1 h) | 47,878 | 51,098 | 54,553 | 54,056 | 47,111 |
108: | D per rank in processing / queued (mean) | 162 / 2.6 | 187 / 2.8 | 202 / 3.5 | 210 / 13 | 151 / 2.6 |
109: | D KV usage mean (rank0 / rank1) | 0.64 / 0.62 | 0.74 / 0.73 | 0.79 / 0.76 | 0.81 / 0.80 | 0.59 / 0.58 |
110: | D time per step p50 (ms) | 89 | 97 | 107 | 117 | 85 |
111: | Mooncake transfer p90 (ms) | 38 | 41 | 44 | 40 | 46 |
112: 
113: Mean TTFT breakdown: c640 is P queueing 5.62 s (76%) + P processing 0.88 s (12%) + D queueing and first step 0.62 s (8%) + the rest about 0.2 s;
114: c892 is P queueing 45.92 s (96%).
115: 
116: **Interpretation:**
117: 
118: 1. **c640 and c768 are on the same plateau.** The number of requests P completes in an hour is almost the same (54,553 vs 54,056); both have hit the prefill processing cap; the extra 128 sessions of c768 only queue in front of P, TTFT rises from 5 s to 17 s, and throughput does not increase. c640's 2.7% advantage comes from a higher P GPU prefix hit rate (73% vs 59%) and slightly shorter per-request processing time, but the gap is within single-run fluctuation (c768 fluctuates within 389k–504k across 10-minute slices), so it is better regarded as equal throughput, with clearly better latency at c640.
119: 2. **c892 falls off the plateau.** The session working set far exceeds the KV capacity of about 60 million tokens on P's two GPUs; P's GPU hit rate drops to 22%, and 73% of prefixes are moved back from UMBP; P's internal concurrency drops slightly and each request is slightly slower, P's completion count falls 13%, and total throughput falls 12.8% by comparison. Decode is actually more idle because P cannot keep it fed (151 per rank, 85 ms per step).
120: 3. **Bottleneck and optimization direction**: above c640, throughput is limited by prefill—its compute capacity and GPU prefix cache capacity; decode has headroom. When adjusting the PD ratio, add resources to prefill first.
121: 4. **Knee location**: from c512 to c576 and from c576 to c640, λ grows about 6.8% for every additional 64 concurrency (13.15 → 14.04 → 14.99); it is still rising linearly at c640 and only flattens from c640 → c768 (14.85). So at c640 prefill is not yet fully saturated, and both the knee and the throughput peak lie within c640–c768 (see section 8 for the method).
122: 
123: ## 8. Judging prefill saturation, and the effective decode batch size
124: 
125: ### 8.1 Definition of λ
126: 
127: λ is the number of requests the prefill engine completes per second during the formal scoring period: λ = N / Δt.
128: 
129: - **N**: the sum, over the two DP ranks on the P port (30000), of the count increments of the `vllm:request_queue_time_seconds` histogram within the scoring window—vLLM records one observation per completed request. Under serial dispatch the P-side request ends after the first token is generated (P side `max_tokens=1`), so N is also the number of requests P hands to D. P's `request_prefill_time` count, P's `vllm:request_success` counter and D's `request_decode_time` count agree with it (at c892 D has 48 fewer, which are requests still in decode when the window ends).
130: - **Δt**: the engine-metrics window of the formal scoring phase recorded by AIPerf (`start_time`–`end_time` in `server_metrics_export.json`); it is 3,640 s for all four points (3,600 s of scoring plus wind-down).
131: 
132: | | c512 | c576 | c640 | c768 | c892 |
133: |---|---|---|---|---|---|
134: | Metrics window (UTC) | 10:42:47–11:43:27 | 12:40:18–13:40:58 | 08:12:42–09:13:22 | 18:51:04–19:51:44 | 06:08:40–07:09:20 |
135: | P completions N | 47,878 | 51,098 | 54,553 | 54,056 | 47,111 |
136: | **λ (requests/s)** | **13.15** | **14.04** | **14.99** | **14.85** | **12.94** |
137: 
138: λ is a one-hour average; the boundary effect at the two ends of the window (requests that start during warm-up and complete during scoring are counted; those that start during scoring and are unfinished when the window ends are not) is no more than 1%. Total throughput is approximately λ × mean input length, so c640 and c768 have almost the same λ, and the 2.7% throughput difference comes from the mean input length (125k vs 124k tokens).
139: 
140: ### 8.2 Little's Law
141: 
142: Little's Law: in a system that is stable over the long term, **the average number of items in the system L = the average arrival rate λ × the average time W each item spends in the system**. It was first stated as an empirical rule by Philip M. Morse in 1958, and John D. C. Little gave a general proof in 1961 ("A Proof for the Queuing Formula: L = λW", *Operations Research* 9(3): 383–387). It does not depend on the arrival distribution, the service-time distribution or the scheduling policy; it only requires the system to be stable (long-term arrival rate equals departure rate) and the means to exist. It is the most commonly used conservation relation in queueing theory and performance analysis.
143: 
144: Applied to this test: treat D (or P) as the system and requests as the items; under serial dispatch D's arrival rate is exactly P's completion rate λ.
145: 
146: | | c512 | c576 | c640 | c768 | c892 |
147: |---|---|---|---|---|---|
148: | D per rank in processing L (measured) | 162.4 | 187.3 | 201.7 | 210.5 | 151.3 |
149: | λ × D mean decode time ÷ 2 | 161.8 | 186.7 | 201.0 | 209.7 | 150.8 |
150: | D per rank in processing + queued (measured) | 165.0 | 190.1 | 205.1 | 223.8 | 153.9 |
151: | λ × D mean end-to-end time ÷ 2 | 165.3 | 190.6 | 205.6 | 224.3 | 154.3 |
152: | P per rank in processing + queued (measured) | 19.5 | 27.2 | 47.2 | 119.6 | 302.2 |
153: | λ × (P mean queueing + processing time) ÷ 2 | 20.7 | 28.6 | 48.7 | 121.2 | 303.4 |
154: 
155: The D-side error is within 1%, the P side within 1–6% (queue timing and gauge sampling use slightly different definitions).
156: 
157: ### 8.3 Effective decode batch size versus concurrency
158: 
159: | Per rank | c512 | c576 | c640 | c768 | c892 |
160: |---|---|---|---|---|---|
161: | D in processing (mean, p50 / p90) | 162 (173 / 200) | 187 (201–202 / 221–222) | 202 (216 / 246) | 210 (220–225 / 257–264) | 151 (158–160 / 221) |
162: | D queued | 2.6 | 2.8 | 3.5 | 13 | 2.6 |
163: | D KV usage mean | 0.63 | 0.73 | 0.78 | 0.81 | 0.58 |
164: | D time per step p50 (ms) | 89 | 97 | 107 | 117 | 85 |
165: | D mean decode time (s) | 24.6 | 26.6 | 26.8 | 28.2 | 23.3 |
166: 
167: By Little's Law, D's effective batch size = λ × the time each request spends on D. As concurrency increases: while P is not saturated, λ rises and D's batch size rises with it (c512→c640: 162→202); once P saturates, λ is flat and D's batch size is essentially flat (c640→c768: 202→210; the increase comes from each step slowing down and decode time lengthening as batches grow, not from λ), and the extra sessions pile up in front of P (P queued 87→231); when P's capacity drops, D's batch size drops (c892: 151).
168: 
169: **So "concurrency increases but D's effective batch size no longer grows" is a valid criterion for P saturation**, equivalent to "λ no longer grows", and it can be observed directly on the decode side. The precondition is that D itself has not hit its cap first (KV full or maximum concurrency reached)—in that case D's batch size is also flat, and one has to look at which side the queue piles up on: at c768 D KV usage p90 has already reached 99.7% and D queued rose from 3.5 to 13, so both sides are close to their caps.
170: 
171: ### 8.4 Why c512 already has queueing while prefill is not saturated
172: 
173: | | c512 | c576 | c640 | c768 | c892 |
174: |---|---|---|---|---|---|
175: | Requests P processes concurrently (two ranks combined) | 5.8 | 6.5 | 7.6 | 7.9 | 7.3 |
176: | P queued (two ranks combined) | 33 | 48 | 87 | 231 | 597 |
177: | Fraction of time the P queue is empty | 5.0% | 3.5% | 1.8% | 1.5% | 0.3% |
178: | P queueing time / processing time (mean, s) | 2.40 / 0.75 (3.2×) | 3.27 / 0.79 (4.1×) | 5.62 / 0.88 (6.4×) | 15.40 / 0.93 (16.6×) | 45.92 / 0.97 (47×) |
179: | P GPU prefix hit | 82.3% | 77.4% | 73.2% | 59.1% | 22.0% |
180: | Coefficient of variation of arrivals per second / max arrivals in one second | 0.51 / 324 | 0.52 / 365 | 0.54 / 416 | 0.62 / 483 | 0.81 / 562 |
181: 
182: At c512 P's queue is non-empty 95% of the time, but λ (13.15) has not yet reached the plateau (about 15). Reasons:
183: 
184: 1. **Uneven arrivals**: a sub-agent spawns several requests at once, and several sessions enter their next turn at the same time; on average 13 per second, at most 324 in one second.
185: 2. **High variance in per-request work**: most requests only need to recompute a few hundred tokens, while a few cold-start long prompts need to compute more than a hundred thousand tokens, filling several consecutive steps.
186: 3. **Low P parallelism**: each rank processes only 3–4 requests at a time.
187: 
188: With low parallelism, high service-time variance and bursty arrivals, queueing is frequent even when average utilization is below 100% (in queueing theory, waiting time grows with ρ/(1−ρ) together with the service-time coefficient of variation). So "whether the queue is empty" and "whether P is idle" cannot be used to judge saturation here.
189: 
190: **Judging whether prefill is saturated, in order of reliability:**
191: 
192: 1. Whether λ is still growing with concurrency (needs at least two concurrency points): c512→c640 grows, c640→c768 flat.
193: 2. Whether D's effective batch size is still growing with concurrency (section 8.3), provided D has not hit its cap first.
194: 3. How fast P queueing time grows relative to processing time: 3.2× → 6.4× → 16.6× → 47×, clearly superlinear beyond c640.
195: 
196: ### 8.5 Location of the throughput peak
197: 
198: The peak lies between c640 and c768, estimated at about c672–c704:
199: 
200: - λ versus concurrency: 13.15 (c512) → 14.04 (c576) → 14.99 (c640) → 14.85 (c768) → 12.94 (c892). Up to c640 it grows about 6.8% for every additional 64 concurrency, c640 → c768 is flat, and the knee lies between the two.
