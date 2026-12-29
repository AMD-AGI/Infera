9: **The main queueing limit of C80 is in the Prefill service/scheduling path. The preferred explanation: heavy-tailed miss work, executed with a 4K chunk per rank and with unfinished requests continuing first, produces long service occupancy and waits for new requests. The current evidence does not support attributing the main C80 bottleneck to insufficient total Decode KV capacity, nor to active Prefill KV filling the physical pool.**
10: 
11: Here "Prefill service" includes kernels, TP/DP coordination, CPU scheduling and cache operations; it does not mean that the matrix compute units have been proven to reach their peak. The 4K chunk has been confirmed by the configuration and the code, and the multi-round occupancy of long-miss requests has been confirmed by the trace; but "how much throughput a larger chunk would gain" still needs a single-variable experiment. The mere existence of this candidate parameter cannot be treated as a performance defect.
12: 
13: Key evidence:
14: 
15: 1. C80 has a mean of 14.97 Prefill waiting requests and a mean queueing time of 5.576 s; D allocation averages only 0.034 s, and queueing after D KV-ready is about 0.00013 s. The location of the queueing is clear.
16: 2. P's non-evictable KV takes on average **7.44%** of capacity, evictable cache about **92.43%**. Nearly 100% resident does not mean that active capacity is exhausted; when the same rank has queueing, reclaimable KV still averages **2.995M tokens**.
17: 3. D's overall mean KV usage is **35.94%**; 38/9651 valid requests (0.394%) directly recorded a KV admission rejection. With these requests removed, the P queue mean is still **5.569 s**. Local D KV hot spots exist, but they cannot explain the widespread P waits in C80.
18: 4. In C80, requests with miss≥32K are only **332, 3.44%**, yet contribute **24.49M, 41.58%** of the miss tokens; each goes through **18.80 chunks** on average, with a mean Prefill forward envelope of **19.13 s**. The forward of miss<1K requests is still about **1.85 s**, which suggests that the fixed per-round service overhead/synchronization cost is worth investigating; the time cannot be explained linearly by the miss token count alone.
19: 5. In C112 the same heavy-tail group contributes **43.65M, 57.03%** of the miss tokens. This group adds 19.16M miss tokens, more than the overall net increase of 17.63M; the total of the other groups actually falls. The degradation is not just "32 more lanes opened".
242: | miss/request | C80 requests | C80 forward mean, s | C112 requests | C112 forward mean, s |
243: |---|---:|---:|---:|---:|
244: | <1K | 2,384 | 1.848 | 2,490 | 2.388 |
245: | 1K–4K | 4,699 | 2.205 | 4,308 | 2.826 |
246: | 4K–8K | 1,256 | 3.047 | 1,144 | 3.871 |
247: | 8K–32K | 980 | 5.266 | 929 | 6.835 |
248: | ≥32K | 332 | 19.134 | 450 | 30.941 |
249: 
250: The mean chunk count per request of the long-miss group rose from 18.80 to 24.57, with a maximum of 163/232; the mean chunk completion interval of this group is 1.018/1.259 s. The sum of all chunk durations of this group matches the forward envelope to within 0.001ms, which shows that these long durations really span multiple service rounds and are not just one anomalous outer span.
254: Heavy-tail workload evidence:
255: 
256: | Metric | C80 | C112 |
257: |---|---:|---:|
258: | Share of miss≥32K requests | 3.44% | 4.83% |
259: | This group's share of all miss tokens | 41.58% | 57.03% |
260: | Share of miss tokens of the top 5% of requests by miss | 48.58% | 57.71% |
261: | Mean miss tokens per request | 6,103.6 | 8,210.8 |
262: | Actual P compute token rate, independent counter | 16,473/s | 21,388/s |
290: | Stage | C80 cohort demand | C80 gauge mean | C112 cohort demand | C112 gauge mean |
291: |---|---:|---:|---:|---:|
292: | P waiting | 14.948 | 14.966 | 58.021 | 58.433 |
293: | D prealloc/alloc wait | 0.091 | 0.089 | 2.054 | 2.146 |
294: | D transfer wait | 25.255 | 25.271 | 72.571 | 72.557 |
295: | D generation | 35.206 | 35.420 | 32.399 | 32.616 |
296: 
297: The closeness shows that the request timelines and the queue sampling are self-consistent in magnitude. The increase in D waiting-for-KV and the increase in P waiting are not two unrelated pieces of work; the same requests occupy both the P queue and D KV space.
298: 
299: ### 6.2 token-seconds: why D is fuller while running actually decreases
300: 
301: D has prefix reuse disabled, so input-token residency can serve as a proxy:
302: 
303: ```text
304: K_stage ≈ Σ(input_tokens_i × duration_in_stage_i) / 3600
305: ```
306: 
307: | D KV usage, million tokens | C80 | C112 | Change |
308: |---|---:|---:|---:|
309: | transfer-wait proxy | 3.101 | 8.634 | +5.533 |
310: | generation proxy | 5.405 | 4.654 | −0.751 |
311: | Combined proxy of both | 8.506 | 13.288 | +4.782 |
312: | Measured KV used gauge mean | 8.636 | 13.473 | +4.837 |
313: 
314: The proxy does not include output growth, page rounding, extra reservation, warmup carry-in and cancelled requests, and it uses the full cohort duration, so it cannot claim exact per-page attribution; but both its total and its change are quite close to the independent gauge. This adds one piece of empirical evidence beyond "D KV is fuller, so D must be the first cause": **the growth mainly happens while waiting for upstream, and the contribution of generation residency falls.**
315: 
316: The mechanism chain can be written as:
317: 
318: ```text
319: Heavy-tail miss service demand / slow-cache-tier work increases
320:   → P chunk service and first queueing get longer
321:   → D has allocated the full input KV and cannot release it while waiting for P
322:   → local D KV hot spots and the admission long tail increase
323:   → P bootstrap waits for D receive space (optimistic=0), forming feedback
324:   → fewer requests enter generation, so running/ITL can drop
325: ```
326: 
327: This supports the physical mechanism in the feedback direction; it cannot prove which internal sub-stage degraded first at the moment of switching to C112. Its warmup had already built up pressure, and in the first 10 minutes of profiling both the P queue and allocation were already elevated.
331: ### Prefill
332: 
333: For C80/C112, complete samples in which "one rank has a queue while another rank has queue=running=0" occur at the same time are only 1.74%/0.79%; the C112 full-hour miss-token CV actually fell from 0.129 to 0.070, while the mean queue of every rank rose. The main problem does not fit the simple explanation "only one rank is busy, and the other seven can take work for long periods".
334: 
335: However, the full-hour CV cannot rule out second-scale heavy-tail hot spots, chunk continuation priority, different context compute costs and TP/DP waits. What can be optimized is the **estimated remaining work and wait age**, not merely evening out the request count. Relaxing cache affinity may make the queues more even, but would hurt throughput through more misses.
