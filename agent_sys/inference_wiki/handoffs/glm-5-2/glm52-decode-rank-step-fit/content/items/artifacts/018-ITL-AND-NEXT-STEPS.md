5: **The existing data support this: a larger actual running batch on D is the main explanation for the ITL increase.** This means more requests are generating; the configured concurrency target, max-running-requests and MTP parameters did not change. After grouping by identical requests and similar load, the ITL difference essentially disappears; but this is an observational historical comparison and cannot precisely decompose the causal contribution of each factor.
28: | Matched subset | Pairs | G0 mean ITL | This run's mean ITL | Observation |
29: |---|---:|---:|---:|---|
30: | This run's total D running load at least 8 more than G0 | 1,501 | 13.30ms | 15.98ms | Higher load, and ITL is also higher |
31: | This run's total D running load at least 8 fewer than G0 | 689 | 15.09ms | 13.12ms | Lower load, and ITL is actually lower |
32: | Total D load difference ≤2, this rank's load difference ≤0.5 | 203 | 12.88ms | 12.82ms | Under similar load the difference essentially disappears |
33: | Previous condition plus KV usage difference ≤10% | 112 | 13.19ms | 13.17ms | Still no clear ITL difference |
34: 
35: Within this run, further restricted to input 32K–128K and output 512–2048 tokens, the ITL by range of the mean total D running load during generation is as follows:
36: 
37: | Total D running load range | Requests | Mean ITL |
38: |---|---:|---:|
39: | ≤16 | 36 | 8.32ms |
40: | 16–32 | 192 | 11.15ms |
41: | 32–48 | 829 | 13.97ms |
42: | 48–64 | 271 | 16.25ms |
43: | >64 | 83 | 18.44ms |
44: 
45: Together, this evidence supports the batch-load explanation. Limitations: `num_running_reqs` is sampled about every 2 seconds and is not the exact executed batch or CUDA graph bucket of each GPU step; the similar-load filter has a selection effect, and the load itself is also affected by generation time. KV used includes requests waiting for KV and cannot be taken as the total context of a pure generation batch. The D nodes differ between the two runs, so effects of hardware state and of other context composition still cannot be ruled out.
