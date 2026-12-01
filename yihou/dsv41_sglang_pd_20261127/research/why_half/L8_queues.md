# L8 - Queueing, scheduling and routing structure (SGLang PD s6-p16d8 vs vLLM PD)

Lens 8 of the "why half" study, written 2026-11-29. Tags: **[FH]** = I read the code line / data file / log (pointer given);
**[2H]** = arithmetic, inference, or taken from another lens file. No GPU was used; all run data was read on the crusoe
login node via `spur_remote.sh`, only summaries came back. Helper scripts and their raw outputs (inputs to this report):
`why_half/L8_scripts/{mdiff.py,gauges.py,hist.py,lanes.py,pbatch.awk}` and `*.out` next to them.

Process note: one stray file was written on the crusoe login node, `/tmp/yihou_mdiff.py` (a copy of `mdiff.py`, created by an
`echo | base64 -d >` in my first command). It is outside a yihou directory. I did not delete it (task rule: delete nothing).

Run and windows (all s6-p16d8, 4 P engines x TP4 DPA4 EP4 = 16 P DP ranks on 16 GPUs, 2 D engines = 8 D ranks on 8 GPUs):
- **W3** = c2048 profiling window 23:22:30Z-00:22:51Z (gauges, logs). **W1** = last 26 min of the c1536 profiling window
  22:15:00-22:40:57Z (gauges start 22:14:57Z). **PT** = whole c2048 point (metrics_before/after dumps 22:50Z -> 00:32Z,
  includes warmup; warmup requests have OSL 1 and never appear on D, see 7).
- Code: SGLang `6be0d75` copy at `debug/sglang_6be0d75/` (paths below relative to `python/sglang/srt/` unless they start with
  `sgl-model-gateway/`). The gateway copy matches the router binary in the run: router.log cites `pd_router.rs:1294`
  ("Client disconnected...") and `server.rs:792` ("Starting router on"), which are the macro lines in the copy [FH].

---

## 0. Headline (observations only)

1. **P is the saturated stage; the queue grows only at P input.** c1536 -> c2048 (+33% sessions): P waiting 59-66 ->
   179-185 per engine, P running 9-9.5 -> 9.4-10 (flat), P inflight 9-10 -> 10-11 (flat), P batches per rank per second
   1.92 -> 1.96, P uncached tok/s per GPU 31.2k -> 31.0k, D running 355-374 -> 385-391 per engine, qps 43.14 -> 45.50 (+5.5%)
   [FH gauges.out, pbatch.out, ledger lines]. Per the llm-pd-bottleneck-finder rule (state 1 deep and growing, state 2 shallow,
   D running 38% of its row cap, D prealloc ~0) this reads **prefill-bound** (section 5).
2. **The P waiting queue is a starvation tail, not a uniform backlog.** P `queue_time` (wait-queue entry -> first forward)
   over PT: p50 0.031-0.032 s, p90 0.7-1.9 s, mean 8.7-14.8 s, p99 308-467 s per rank. Requests that waited > 100 s are 2.3%
   of requests and carry ~91% of all queue time [FH hist.out]. Client TTFT agrees: p50 1.87 s, mean 10.2 s, std 90 s; the
   1.28% of profiled requests with TTFT > 100 s hold on average 331 lanes during their TTFT [FH lanes_c2048.out].
   Policy is `shortest-prefill-first` with no aging (sort key = uncached work, then entry time) [FH
   `managers/schedule_policy.py:406-423`].
3. **The largest factor in the per-GPU gap that this lens can see is uncached prefill tokens per request**: SGLang P computes
   ~10.9k uncached tokens per request (9.4% of input) vs vLLM ~4.3% of input (~5.4k), and vs the trace's theoretical 3.5%
   (~4.0k) [2H from FH counters, section 4]. A closed-form check reproduces the measured qps/GPU of both stacks from
   (P uncached tok/s per P GPU) x (P GPU share) / (uncached tokens per request) [2H, section 4.3].
4. **Per-GPU concurrency is lower in SGLang, not higher.** c1536/24 GPUs = 64 sessions/GPU, c2048 = 85/GPU, vLLM R14 c704/4 =
   176/GPU [2H]. Closed-loop cycle time per turn is the same in both (SGLang c2048 2048/45.50 = 45.0 s; vLLM R14 704/15.4 =
   45.6 s) [2H]. SGLang cannot carry more sessions per GPU because P saturates at ~1.9 req/s per GPU (item 1).

---

## 1. Why "running" is ~9-10 per P engine (2.4 per rank)

| quantity | value | pointer |
|---|---|---|
| CLI | `--chunked-prefill-size 65536 --max-running-requests 512` | [FH p0/cmd.txt] |
| effective per DP rank | chunk 65536 / attn_dp 4 = **16,384**; `max_prefill_tokens=16384`; `max_running_requests=128` | [FH `arg_groups/parallel_hook.py:344-352`; p0/server.log "max_total_num_tokens=82510336, chunked_prefill_size=16384, max_prefill_tokens=16384, max_running_requests=128"] |
| `#running-req` on P | Prefill batch lines print `#running-req: 0` always (no decode on P) -> the gauge "running" = requests in the current prefill batch | [FH pbatch.out `running_avg=0.00`; gauges] |
| new seqs per batch (W3) | 2.25-2.69 per rank | [FH pbatch.out] |
| new tokens per batch (W3) | 15,551-15,983 per rank; **82-90% of batches are full 16k chunks** (W1: 86-94%) | [FH pbatch.out] |
| batch cadence (W3) | 7,031-7,205 batches per rank in 3,621 s = **0.50-0.51 s per batch** | [FH pbatch.out; 2H division] |
| P uncached rate (W3) | 110.0-114.9 M tokens per rank / 3,621 s = **30.4-31.7k tok/s per P GPU**; 16-rank total 1,796.9 M = 496k tok/s | [FH pbatch.out `new_tok_total`; 2H sum] |
| P idle while work waits | samples (5.5 s) with some rank `running==0 && waiting>0`: **0/663** (W3), 0/291 (W1) | [FH gauges.out] |

Reading: the P forward is bounded by the 16,384-token per-rank budget, not by request rows. With ~12k uncached tokens per
admitted request the budget fits ~2.4 requests; raising `max-running-requests` cannot change running count [2H from FH].
The number to compare is token throughput per GPU: SGLang 31.0k uncached tok/s at 0.51 s per (mostly full) 16k batch vs
vLLM 42.8k (R14) / 38.9-40.0k (repro) at 332-346 ms per full 16k step [FH llying_latest.md:80, run_data_timesplit.md:55;
2H ratio 1.38x / 1.47-1.54x per step]. What fills the 0.51 s is not in this lens (P trace needed).

## 2. DP-rank balance inside each engine

| item | W3 value | pointer |
|---|---|---|
| P waiting per rank (mean) | 40.7-48.0; mean spread (max-min over 4 ranks) 8.4-11.7, p95 15-21 | [FH gauges.out] |
| P rank at 0 while another >= 5 | 1-4 of 663 samples per engine | [FH gauges.out] |
| P uncached tokens per rank (PT) | p0 163.3-167.7 M (spread 2.7%), p1 161.9-169.3 M | [FH mdiff_c2048.out `prefill_effective_tokens_total[input]`] |
| P requests per rank (PT) | p0 11,900-13,594 (spread 14%) | [FH mdiff_c2048.out queue_time n] |
| P batches per rank (W3) | within 1% inside each engine (DP-attention lockstep) | [FH pbatch.out] |
| D requests per rank (PT) | **exactly 23,603-23,604 on every one of the 8 D ranks** (round robin) | [FH mdiff_c2048.out D kv_transfer_alloc_ms n] |
| D running per rank | 95.0-98.7 mean; spread mean 16.8, p95 31 | [FH gauges.out] |

Reading: rank imbalance is small on both sides. Upper bound of lockstep waste on P from short batches:
1 - 15,800/16,384 = ~3.6% [2H]. The engine-side `--load-balance-method follow_bootstrap_room` is only the fallback; the
router's `data_parallel_rank` wins [FH via sglang_pd_code.md §1.1, `managers/data_parallel_controller.py:853-890`].

## 3. Router: P selection, D selection, leg dispatch

Router command [FH runs/s6-p16d8/router_cmd.txt]: `--prefill-policy cache_aware --decode-policy round_robin --dp-aware`,
no session key; router.log start line: `CacheAware { cache_threshold: 0.3, balance_abs_threshold: 64,
balance_rel_threshold: 1.5, eviction_interval_secs: 60, max_tree_size: 67108864 }` [FH router.log line 2].

**P selection (cache_aware)** [FH `sgl-model-gateway/src/policies/cache_aware.rs:387-470`]:
- With `--dp-aware` each (engine, rank) is a separate worker/tenant (URL `...@rank`, seen in router.log) -> 16 P tenants.
- If `max_load - min_load > 64` AND `max_load > 1.5 x min_load` -> pure min-load pick, cache ignored (:412-423).
- Else prefix match of the full conversation text (`extract_text_for_routing`, all messages; `pd_router.rs:1053-1072`)
  against an approximate char tree; match rate > 0.3 -> the matching tenant, else min-load (random tie-break) (:437-466).
  Every pick inserts the request text under the chosen tenant (:468).
- `load()` of a P worker is a router-side in-flight count: a guard taken at dispatch, and for streaming responses a guard
  attached to the response body, i.e. the P worker stays "loaded" for the whole decode stream [FH `pd_router.rs:691, 1307-1309`;
  `core/worker.rs:1147-1174`].
- Tree eviction every 60 s keeps each **tenant** at <= 67,108,864 chars (LRU leaves) [FH `policies/tree.rs:718-778`,
  `cache_aware.rs:128-143`]. For comparison each P rank's engine KV pool holds 82.5 M tokens [FH metrics
  `max_total_num_tokens`]. At an assumed ~3.5 chars/token the router tree per tenant covers ~19 M tokens, i.e. less history than
  the engine still caches [2H; chars/token not measured].
- The router failed to load its tokenizer (72 ERROR lines, HF download) [FH router.log]; cache_aware works on text, so this
  is not shown to matter.
- **Which branch fired per request is not logged** (router.log only has start/finish lines and 418 "Client disconnected"
  lines) [FH router.log grep]. Router metrics (:29000) were not scraped.

**vLLM (reference)**: Infera Rust router, exact per-DP-rank prefix from engine KV events (`-20*hits + active + recent`) plus
session affinity on `X-Session-ID` (TTL 3600 s) [FH via vllm_pd_code.md:56-57, 78]; and P has a UMBP host tier shared by
both P ranks that supplied 0.568 of hits (GPU 0.412) [FH via BASELINE.md §2]. SGLang P has 16 rank-local radix caches and
no host tier (no HiCache) [FH server_args `enable_hierarchical_cache` not set; metrics `host_hit` = 0].

**D selection**: round robin over 8 D tenants, load- and KV-blind; exact equal counts confirm it (section 2).

**Leg dispatch** [FH `pd_router.rs:679-800`]: P and D legs are sent concurrently from one task; D preallocates on arrival
(`disaggregation_decode_allocation_policy: early`) and P computes only after D has preallocated
(`optimistic_prefill_attempts: 0`) [FH p0/server.log server_args; sglang_pd_code.md §1.2]. vLLM posts D only after the P
reply [FH via vllm_pd_code.md:43, 82].

## 4. Session affinity / prefix locality and its weight in the gap

### 4.1 Measured
| item | value | pointer |
|---|---|---|
| prefix hit (harness) vs theoretical | c1536 0.9077 vs 0.9676; c2048 0.9002 vs 0.9653 | [FH point-s6-p16d8-c*.log] |
| P per-rank hit (PT) | device_hit/(device_hit+input) e.g. p0 r0 1,365.3/(1,365.3+166.0) = 0.892 | [FH mdiff_c2048.out; 2H ratio] |
| computed (uncached) share of input, W3 | 496.2k uncached tok/s / 5.29 M client input tok/s = **9.4%** -> **~10.9k uncached tokens per request** at 45.50 qps | [FH pbatch.out, inferencex_result.json; 2H] |
| vLLM R14 computed share | **4.29%** of input (~5.4k per request at ~126k ISL) | [FH via llying_latest.md:87; 2H per request] |
| theoretical computed share | 1-0.9653 = 3.47% (~4.0k per request) | [2H] |
| P KV pool per rank | full pool 82.5 M tokens, ~all evictable (available 17-32k); SWA/window pool **968,448 tokens**, ~all evictable | [FH metrics_after_0/4: kv_*/swa_*/window_* tokens] |
| P evictions (PT) | 155-159 M tokens per rank (~26k tok/s), 9,900-10,000 events per rank | [FH metrics before/after `evicted_tokens_total`, `eviction_duration_seconds_count`] |
| `--swa-prefix-tails 2048` on P | | [FH p0/cmd.txt] |

So SGLang recomputes ~2.7x the theoretical uncached work and ~2.0x vLLM's per request [2H].

### 4.2 Who starves (client per-request view, c2048 profiling records, 165,142)
`lanes.py` groups requests by a perfect-cache uncached estimate (ISL minus previous turn's ISL+OSL in the same
`conversation_id`) [FH lanes_c2048.out]:
- TTFT > 100 s: 2,109 requests; their perfect-cache uncached estimate p50 **0** (p90 893), turn index p50 18, ISL p50
  167k (all requests: ISL p50 92k). 1,950 of them are in the `unc < 2000` bucket.
- By ISL: ISL >= 262k -> 5.06% have TTFT > 100 s (32% of all TTFT time); ISL 32-64k -> 0.33%.
- Turn 0: 2.85% > 100 s; turns 2-5: 0.48%.
- P log `Experimental shortest-prefill-first: queue=.. shortest_uncached=..` (every 128th sort per rank): W3 p50 1.5-2.1k,
  **p90 88k-238k** - at >= 10% of sampled sorts, even the shortest waiting request on that rank needs >= 88k uncached tokens
  [FH pbatch.out; code `schedule_policy.py:247-257`].
- `#pending-token` (sum of full seqlen of waiting requests, `load_inquirer.py:61-79`) / `#queue-req` = 187k-286k tokens per
  waiting request in W3 vs ISL mean 116k [FH pbatch.out] - the queue holds the longest contexts.

Reading (inference, not settled): requests that would be cheap under perfect locality wait hundreds of seconds, and SPF
only delays a request when its *actual* uncached work at the chosen rank is large; so these requests most likely missed their
prefix at the P rank they were sent to (different rank than the previous turn, or prefix/SWA tail evicted, possibly while
waiting - the match is recomputed at every sort, `schedule_policy.py:358-404`) [2H]. Which of these dominates is **open**.

### 4.3 Closed-form check (per GPU, [2H] on the FH inputs above)
qps/GPU = (uncached tok/s per P GPU) x (P GPUs / all GPUs) / (uncached tokens per request):
- SGLang c2048: 31.0k x 16/24 / 10.9k = **1.90** (measured 45.50/24 = 1.896).
- vLLM R14: 42.8k x 2/4 / 5.4k = **3.96** (measured ~3.86).
- Factor split of the ~2.08x: uncached tokens per request 2.0x, P rate per P GPU 1.38x, P GPU share 0.75x (in SGLang's
  favour). The input-token score adds the ISL difference (126k vs 116-123k) to reach 2.25x.
This identifies the factors; it does not say what each lever would return once P stops being the bound.

## 5. Bottleneck-finder table (llm-pd-bottleneck-finder, SGLang mapping), sums over 4 DP ranks per engine

| state | counter | W1 c1536 (per engine) | W3 c2048 (per engine) | read |
|---|---|---|---|---|
| 1 P input | `num_queue_reqs` (P) | 58.7-65.8 mean | 178.8-184.5 mean, p95 243-261 | **deep, grows with c** |
| 2 P outbound | `num_prefill_inflight_queue_reqs` (P) | 8.9-9.8 | 10.2-11.2 mean, p95 15-16 (bursts to 82-126) | shallow |
| P in batch | `num_running_reqs` (P) | 8.9-9.4 | 9.4-10.0 | token-budget bound (1) |
| 3 D admission | `num_decode_prealloc_queue_reqs` | 0 | d0 0.1, d1 5.9 (p95 53, max 95; ranks 1,3) | ~empty, d1 bursts |
| 4 D transfer-in | `num_decode_transfer_queue_reqs` | 159-164 | 397-406 (p95 529-575) | mirror of P backlog |
| 5 D running | `num_running_reqs` (D) | 355-374 (89-96/rank of 256) | 385-391 (95-99/rank of 256 = **38%**) | headroom |
| D gen | `gen_throughput` | 21.2-21.5k tok/s | 22.1k tok/s | flat |
[FH gauges.out; D row cap 256/rank = `max_running_requests=256` in d0 log]

Reasoning: state 1 is the only deep queue and it is the one that grew with concurrency; state 2 stays at ~2.5/rank, so KV
transfer is not the bound (same verdict pattern as the skill's worked example); D running is flat at ~38% of rows and D gen
flat. State 4 tracks state 1 (W3: P waiting+running+inflight 4 engines ~800 vs D transfer queue ~803) because D preallocates
at bootstrap and then waits for P (section 6). Verdict: **prefill-bound** [2H from FH table].

Window note: the c2048 averages quoted in the task brief and in `mooncake_retry_knobs.md` (P waiting 148.8-161.1 per engine)
cover 23:22:30Z -> ~23:45Z only; the W3 values above (178.8-184.5) cover the full profiling window to 00:22:51Z. P waiting
kept rising after 23:45Z; both are time-averages of the same gauges [FH gauges.out vs mooncake_retry_knobs.md].

### 5b. Same queues, vLLM side by side (per P rank; vLLM P rank = 1 GPU, SGLang P DP rank = 1 GPU)

| per P rank | SGLang c2048 W3 | SGLang c1536 W1 | vLLM R14 c704 | vLLM repro c640 | pointer |
|---|---|---|---|---|---|
| waiting (mean) | 40.7-48.0 | 8.4-24.1 | 67-72 (p90 ~150) | 28.5-30.3 | [FH gauges.out; llying_latest.md:84] |
| running / reqs per step | 2.4 (2.25-2.69 new seqs/batch) | 2.1-2.7 | 3.7-3.8 (3.5 reqs/step) | 3.3-3.4 | [FH pbatch.out; llying_latest.md:81,84] |
| tokens per step | 15,551-15,983 mean | | 14,469 mean, p50 16,384 | 11,171 mean, p50 16,384 | [FH pbatch.out; llying_latest.md:81] |
| step cadence | 0.50-0.51 s | | 332 ms mean | 274 ms mean | [FH; llying_latest.md:81] |
| server P queue time mean | 8.7-14.8 s (PT, per rank) | | 8.63 s (TTFT 9.52 s) | 3.67 s | [FH hist.out; llying_latest.md:85] |

Reading: vLLM P is also a deep input queue with a few requests per 16k-token step; at the reference point vLLM carries a
*deeper* P queue per rank (67-72) than SGLang does (41-48) and a similar mean P queue time. So "P waiting >> P running" is
common to both stacks and is not by itself the difference; the per-rank differences in this table are requests per step
(3.5 vs 2.4, i.e. fewer uncached tokens per request in vLLM, section 4) and step time (0.33 vs 0.51 s) [2H from FH].
Definition caveat: vLLM "waiting" is the vLLM scheduler waiting list per DP engine; SGLang `num_queue_reqs` is the per-rank
wait queue, which under early prealloc admits a request only after D preallocation (bootstrap queue is separate) [2H, not
checked whether vLLM's list includes requests in KV-connector wait states].

Per-request stage view (PT, P side) [FH mdiff_c2048.out `per_stage_req_latency_seconds`]: prefill_bootstrap mean 0.62-1.15 s
(p50 1 ms, p99 14-29 s); queue (above); prefill_forward mean 1.34-1.45 s (p50 1.13-1.14 s); prefill_transfer_kv_cache mean
0.65-2.60 s (p50 0.40-0.42 s, p99 9-92 s). D side: decode_transferred mean 13.3-15.8 s, p50 1.48-1.53 s, p99 383-429 s (it
spans P queue + forward + transfer under early prealloc).

## 6. Concurrent dispatch + early D preallocation vs vLLM serial dispatch

Observed consequences [FH unless marked]:
- D transfer queue ~100/rank mirrors the P backlog; D "pre-allocated usage" 0.24-0.29 vs "full token usage" 0.39-0.46
  (d0 Decode batch lines 23:28Z) -> ~60% of D KV in use is reserved for requests still waiting at P [2H ratio].
- D rows are shared by running + transfer + prealloc (256/rank, `disaggregation_decode_extra_slots: 0`) [FH d0 server_args;
  sglang_pd_code.md §1.4]. W3 per-rank running ~97 + transfer ~100 = ~197 mean; p95 sums exceed 256 on d1 [2H from FH
  gauges]. d1 ranks 1/3 show prealloc queue mean 2.2/3.7 (max 51/71) and D `kv_transfer_alloc_ms` mean 683-2,000 ms (p90 up to
  the 2,500 ms histogram cap); d0 r3 mean 1,663 ms [FH mdiff_c2048.out]. Because P waits for D prealloc
  (`optimistic_prefill_attempts=0`), this delay lands in P `prefill_bootstrap` (p99 14-29 s) [2H link].
- vLLM D sees only finished prefills and runs ~204 requests/rank (R14) [FH via BASELINE.md §2].
Effect on throughput of switching to serial-like admission (`--disaggregation-decode-allocation-policy prefill_complete`,
`--optimistic-prefill-attempts N`, or router `--decode-dispatch-limit`) is **not measured**.

## 7. KV-failure bursts and the session blacklist

PT counters [FH mdiff_c2048.out]: P `num_transfer_failed_reqs_total` p0 117, p1 158, p2 25, p3 74; P
`num_bootstrap_failed_reqs_total` 64-103 per engine; P aborted 100-137 per engine; D transfer failed 720 (d0), 409 (d1);
D aborted 507/504; `failed_session_recoveries_total` 1-4 per P engine. Client: 442 `InvalidInferenceResultError`
(0.27% of 165,142 profiled) [FH inferencex_result.json]. c1536 counts are several times lower (P bootstrap failed 1-6 per
rank) [FH mdiff_c1536.out]. Mechanism (one failure blacklists the decode session; later chunks to it fail until a probe
succeeds, 12 s observed) is in `mooncake_retry_knobs.md` [FH there]. Measured score cost: not isolated; the errored requests
are 0.27% of requests [2H].

Other observation: c2048 warmup requests have OSL 1 (`profile_export.jsonl` warmup records) and D logged no Decode batch
22:41-23:21Z [FH]; the warmup does not exercise D. Client in-flight (from per-request start/end) is 237-542 in profiling
minutes 0-4, jumps to 1,923 in minute 5 (P waiting jumps to ~1,000 total), then decays to ~1,200 by minute 30 [FH
lanes_c2048.out]; at minute 30 the servers hold ~1,600 distinct requests (P 4 x ~190 + D running ~800) vs ~1,240 client
in-flight [2H; requests still open at window end are absent from the jsonl, so late minutes are censored]. The
server-minus-client excess is unexplained.

## 8. What is settled, what is open

Settled by this data:
- P is the saturated stage at c1536 and c2048; P running ~2.4/rank is the 16,384-token per-rank budget; P DP ranks and D ranks
  are balanced; KV transfer queue (state 2) is shallow; D runs at ~38% of rows.
- The P wait is a heavy tail under SPF (p50 32 ms, p99 300-470 s, 2.3% of requests carry ~91% of queue time).
- SGLang P recomputes ~9.4% of input (~2.7x theoretical, ~2.2x vLLM's 4.29%).

Open, with the measurement that settles each:
1. **Why uncached is 2.7x theory**: misroute vs eviction vs SWA-tail truncation vs eviction-while-waiting. Settle with a
   per-request P log (rid, conversation root id, chosen engine@rank, matched prefix tokens, uncached tokens) joined to the
   previous turn's engine@rank; plus router debug logging of the branch taken (imbalanced / match>0.3 / min-load) or a
   :29000 scrape. A/B: router `consistent_hashing` keyed on a per-conversation `X-SMG-Routing-Key` (or the Infera router) vs
   cache_aware at the same c.
2. **Does SPF starvation cost throughput** or only reorder TTFT while P stays saturated? A/B `--schedule-policy hrrn` (token-based aging, exists in this code,
   `schedule_policy.py:169,244-246`) / `lpm` / `fcfs` at c1536, compare qps, P uncached per request, and TTFT tail.
3. **Does early D prealloc cost anything** while P-bound? A/B `prefill_complete` allocation or `--decode-dispatch-limit`.
4. **Router tree vs engine pool**: chars/token of this trace (to size 67,108,864 chars per tenant in tokens) and whether
   raising `max_tree_size` changes hit rate.
5. **Host tier**: whether P HiCache (shared or per rank) recovers misses the way UMBP does in vLLM (0.568 of vLLM hits).
6. The excess of server-held requests over client in-flight (section 7): per-request server timestamps by rid
   (`x-correlation-id` is forwarded) vs client records.
7. What fills SGLang's 0.51 s per 16k P batch vs vLLM's 0.33-0.35 s (P trace; other lens).
