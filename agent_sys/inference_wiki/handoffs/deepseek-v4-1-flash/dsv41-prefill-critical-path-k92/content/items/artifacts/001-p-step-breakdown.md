3: Data:
4: - k92 P kernel trace: `w/logs/cr-A-025-k92-pprof-diag-1202T1333/trace-p/*.json.gz`. The `1203T1333` directory named in the task does not exist; it is actually `1202T1333`. The config is c30 (without k01/k02), with rocprofiler on.
5: - k11 c960 per-step records: `w/logs/cr-A-150-k11-c960-formal-1203T0941/steplog-p/*.csv`.
6: - P trace summaries under the cluster B workload: `raw/d05-*/analysis/trace-trace-p-*`.
7: 
8: Tool: the newly written `scripts/p_step_breakdown.py`, a streaming parser, memory < 1 GB. Usage: `python3 -I scripts/p_step_breakdown.py TRACE --steps 1,2,3`.
9: 
10: ## 0. Conclusions
11: 
12: - **Critical path of a full P step** (3 warm 16k steps in the trace, averaged over the two ranks, span 218.3 ms):
13: 
14:   | Part | ms/step | Share |
15:   |---|---|---|
16:   | MoE GEMM | 67 | 31% |
17:   | Dense GEMM | 41 | 19% |
18:   | Main-queue idle wait within the MoE section | ≈30 | 14% |
19:   | sparse MLA | 19 | 9% |
20:   | mHC | 18 | 8% |
21: 
22:   Main-queue idle wait within the MoE section: the main queue waits for RCCL, for the blocked shared experts, and for quant, about 30 ms in total.
23: - **The largest and cheapest waste is at the "head" and "tail" of the MoE layers.** In each of the 20 full-token MoE layers, the main queue has two idle waits:
24:   - Head: routing top-k → first gemm1, **1.02–1.12 ms**;
25:   - Tail: last gemm2 → residual add, **0.64–0.68 ms**.
26: 
27:   About 34 ms/step in total. About 0.44 ms of the head is the **shared experts**: they and the `p_moe_chunk2` comm stream land on **the same hardware queue (queue 2 in the trace)**, queued ahead of the first chunk's dispatch (quant + AG1), delaying AG1.
28: - **Ranked candidates** (none needs an image rebuild; the first 3 are Python module changes):
29: 
30:   | # | Item | Expected ms / 16k step | Effort |
31:   |---|---|---|---|
32:   | 1 | Move the shared experts into the MoE head / tail idle windows: gate_up during AG1, down during RS3, both on the main stream | **−5…−9** (−2…−4%) | change `p_moe_chunk2` + `SharedExperts`, about 1 day |
33:   | 2 | Move the next chunk's MoE sort earlier, onto the comm stream (after AG) | −3…−4 | medium: aiter `fused_moe` has to be split into "sort + 2stages" |
34:   | 3 | Unequal chunk lengths: small first and last chunks, a large middle chunk, each chunk still in the 16384 bucket | −3…−4 | small: the bounds in `p_moe_chunk2` |
35:   | 4 | Move the AG1 of hidden ahead of routing (overlapping with the routing GEMM / top-k) | −2…−4 | medium-high, overlaps with #1 |
36:   | 5 | P routing top-k also goes through Triton `dsv4_topk` (`d_topk_single`, env change only) | −1…−2 | config change only → `arms/k25-k23-ptopk1.sh` |
37: 
38:   1+2+3 total about −10…−16 ms (full P step −4…−7%).
39: - **None of the config-only items gives a large gain.**
40:   - `MOE_CHUNKS=4`: 8192 tokens per chunk, which falls into the bm64 row of the tuning table; at the bm64 per-token cost measured in the 11.4k steps, MoE GEMM grows about +10% (+6–7 ms), more than the roughly 4 ms saved at the head / tail.
41:   - `MOE_CHUNKS=2`: AG1 and RS both double; worse.
42:   - comm stream at normal priority: it may land on the same queue as the main stream; 1.9 ms slower per layer in the cluster B microbenchmark.
43:   - So only the arm for #5 was written; its gain is small.
44: 
45: ## 1. Breakdown of a 16,384-token full step (k92 trace, c30, fresh prompts)
46: 
47: Accounting:
48: - Each elementary time interval is counted once. When the main queue (queue 6) has a kernel, the interval goes to that kernel's category.
49: - When the main queue is idle while other queues compute, the interval goes to the "[main queue idle]" column.
50: - When only RCCL is running, it counts as "exposed communication". When nothing runs, it counts as "GPU idle".
51: - So the rows add up to the step time. "kernel sum" is the sum of the raw kernel times, including the overlapped parts.
52: - Numbers are the average of rank0 / rank1.
53: 
54: | Category | kernel sum ms | critical path ms | Share | Notes |
55: |---|---|---|---|---|
56: | Dense GEMM (mxfp8 FlyDSL / bmm) | 40.8 | 40.8 | 18.7% | Large only on the 20 full-token layers. Per step: wq_b `mxpsh_128x256` 13.8, wo_a `bmm_a8w8` 10.4, wo_b `k8192` 9.7, Engram `k6144` 3.8 (1.9 ms per Engram layer), wq_a/wkv `k5120` 2.7 |
57: | MoE GEMM2 (a4w4 bm128 atomic) | 36.0 | 36.0 | 16.5% | 60 per step (20 layers × 3 chunks), about 0.6 ms each |
58: | MoE GEMM1 (a4w4 bm128) | 30.9 | 30.9 | 14.1% | 60 per step, about 0.52–0.6 ms each |
59: | **MoE exposed communication (AG / FP8 send-recv)** | 60.8 | **19.7** | **9.0%** | 3 AG + 3 combine per layer, 68% already hidden. The exposed parts are AG1 (about 0.31 ms), RS3 (about 0.57 ms), and the DP skew absorbed by layer 0 (rank0's first AG 2.5 ms) |
60: | sparse MLA | 19.1 | 19.1 | 8.7% | Fresh prompts. Grows with longer context (see §1.2) |
61: | mHC (mega_mhc / hc_prenorm / mhc_pre / post) | 18.1 | 18.1 | 8.3% | 2 mega_mhc per full layer, about 0.4 ms each |
62: | GPU idle | 10.3 | 10.3 | 4.7% | Almost all in the roughly 11 ms of metadata preparation at the start of the step (CPU-side gloo DP sync 2.6 ms, etc.). The smoke requests arrive serially, so it is not covered by async scheduling; in production it is most likely covered by the previous step (see §1.3) |
63: | **Exposed shared experts (aux queue)** | 13.4 | **8.9** | **4.0%** | About 0.66 ms per layer, of which about 0.44 ms falls in the main-queue idle wait |
64: | attention preprocessing (FullCache: qnorm / RoPE / KV insert) | 7.6 | 7.6 | 3.5% | k02 already removed its Q pass (enabled in production) |
65: | MoE sort (opus sorting + mxfp4 sort) | 6.9 | 6.9 | 3.1% | About 0.09–0.19 ms per chunk, on the main queue, between GEMMs |
66: | MoE routing (gate GEMM Cijk + topkGatingSoftplusSqrt) | 5.1 | 5.1 | 2.3% | top-k 0.108 ms per full layer |
67: | Other small kernels (metadata / elementwise / Triton) | 5.7 | 5.7 | 2.6% | rank1 about 4 ms more than rank0 |
68: | Activation quantization mxfp8 (`_kernel`) | 2.2 | 2.2 | 1.0% | |
69: | indexer | 1.9 | 1.9 | 0.9% | Fresh prompts. Grows with longer context |
70: | MoE residual add (bf16 add) | 1.7 | 1.7 | 0.8% | |
71: | Exposed FP8 combine quant / dequant-add | 4.9 | 0.9 | 0.4% | |
72: | Exposed MXFP4 dispatch quant | 2.9 | 0.8 | 0.3% | |
73: | Engram postprocessing / hashing | 0.8 | 0.8 | 0.4% | |
74: | Engram lookup | 7.0 / 11.9 | 0.25 | 0.1% | On healthy nodes almost entirely hidden on side queue 4 |
75: | compressor / SWA, norm, small bf16 GEMM | 0.8 | 0.8 | 0.4% | |
76: | sampler / lm_head | ≈0 | ≈0 | 0% | P emits only 1 token per request; no visible sampling kernel |
77: | **Total (step span)** | | **218.3** | 100% | |
78: 
79: Structure notes:
80: - Log `model.py:744`: "Decoder SWA bounded replay". In layer 20 only the KV write covers all tokens; the rest of layer 20 and layers 21–39 run only the last 128 tokens of each request.
81: - So a step has only **20 full-token layers** (each layer's MoE split into 3 chunks). The MoE of the remaining 20 "replay layers" takes only about 0.07 ms per layer, without chunking; their AG/RS are about 0.01 ms each.
82: - The earlier estimates of "43 layers × …" in the docs are too high by about a factor of two. The "saves X ms per layer × 43" of p-fp4-passthrough and p-smla-rope should become × 20.
83: 
84: ### 1.1 Timeline of one full-token MoE layer (rank0, layer 1, relative to step start, ms)
85: 
86: ```
87: 34.49  main: Cijk routing gate GEMM 0.11 → 34.60 topk 0.10
88: 34.49  q2  : [shared experts] mxfp8 quant 0.08 → gate_up k5120 0.38 → silu 0.04 → down k2304 0.17   (until 35.15)
89: 35.16  q2  : dispatch quant 0.03 → AG1 0.31 → quant → AG2 0.32 → quant → AG3 0.60      ← AG1 delayed by about 0.45 ms by the shared experts
90: 35.52  main: sort(chunk1) 0.19 → gemm1 0.67 → gemm2 0.65 → sort → gemm1 0.60 → gemm2 0.63 → sort → gemm1 0.59 → gemm2 0.62
