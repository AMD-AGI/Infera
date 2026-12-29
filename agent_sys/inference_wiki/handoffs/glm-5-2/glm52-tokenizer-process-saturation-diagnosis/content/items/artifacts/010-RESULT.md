216: 8. **decode `--tokenizer-worker-num 4` (only decode restarted; prefill was restarted afterwards as well, to clear a transfer-channel failure)**:
217:    - C144: **25,269 tok/s/GPU (+13.6%)**, TTFT p50/p90 2.1/5.4 s (11.4/20.4), P50 / P90 interactivity 47.4 / 39.6; decode effective concurrency 66 → 86,
218:      running per rank 8.0 → 10.3. This run was the first after the restart; decode steps were 3–8% slower than in the warmed-up state, so the numbers are on the conservative side.
219:    - C160: **28,479 tok/s/GPU (+12.7%)**, output +7.0%, completed requests +7.4% (mean input +5%), P50 / P90 interactivity 49.4 / 44.7, KV 0.68.
220:    - C176: **30,562 tok/s/GPU (+7.3%)**, output +4.0%, completed requests +4.6% (mean input +2.6%), P50 / P90 interactivity 48.9 / 44.7, TTFT p50/p90 3.1/11.1 s;
221:      decode effective concurrency 92.1, running per rank 11.0, KV 0.76, KV>90% 37.7%, prealloc wait 0.52 (decode KV allocation wait 0.97 s), prefill arrival→completion 5.6 s.
222:      Throughput is still rising, but decode KV starts to become a constraint; at 09:32–09:33 one slice failure caused a cascade of transfer failures (about 10).
223:    - TTFT segments (sampler): before the fix, C176 prefill arrival→completion 5.9 s, decode TTFT 34.4 s, decode main process CPU 101%; after the fix, C144 is 3.1 / 2.9 s respectively,
224:      the 4 tokenizer workers total CPU 106% (busiest 29%).
   300	- Each sglang server has one HTTP + TokenizerManager process (single-threaded asyncio, GIL-bound, uses at most one core), one scheduler per DP rank, and one detokenizer.
   301	  Ingress: parse the request JSON, apply the chat template, tokenize (decode also has to do this once for the full prompt). Egress: receive each step's increments from the detokenizer, assemble SSE chunks, JSON-serialize, write back to the connection.
   302	- Decode carries all the streaming output: 60–90 streams, one step every 40–70 ms; with `stream_interval=1` each running request emits one output event per step, over a thousand per second; at the same time 4–5 long prompts arrive per second.
   303	  Once the single thread is saturated (measured 101%), events queue up in asyncio / ZMQ, and both the first token and later tokens are delayed. Each AgentX lane sends its next turn only after receiving the response, so the system settles on a plateau,
   304	  while the GPUs of both prefill and decode are not busy. Prefill does not stream output and its requests are spread over 3 instances, so its main process uses only 30–48%.
   305	- `--tokenizer-worker-num 4` starts 4 independent processes that share the connections. C144 / C160 / C176 total 106% / 117% / 125%, the busiest one 29% / 35% / 36%, ample headroom.
   306	- Scope: it only helps when that single process is close to saturation (load ∝ request rate × number of requests streaming at the same time), and has no side effects; it does nothing for the prefill bottleneck itself. In phase 1, the
   307	  "decode saturation" was in fact mainly this process saturating; between-group comparisons under the same conditions remain valid, but items such as R1 may behave differently under tok4. For whether this depends on AgentX's closed-loop mode, see §5.2.
   323	- **decode**: the log has one line per rank every 40 steps; the time difference between adjacent lines ÷ 40 = time per step. With DP executing in lockstep, each step is set by the busiest rank, so steps are grouped by "running count of the busiest rank within the same 3 s"
   324	  and the median is taken (table E). Output per rank per second ≈ running count × 3.61 ÷ time per step: with 8–14 running it stays at 650–720 tok/s, essentially flat (with long contexts, time per step is roughly proportional to the total
   325	  context in the batch). Limitations: this is the busiest rank's output, and the average is only about 75% of it; the acceptance length is a fixed simulated value; "flat" does not mean total throughput cannot rise at all (C160 reached output +7% through fuller ranks).
   486	| MTP acceptance length | simulated 3.61 | official golden AL: GLM-5.2 MTP 5 = 3.61, the PR checklist requires this value |
