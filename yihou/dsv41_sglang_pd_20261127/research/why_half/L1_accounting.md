# L1 - Per-GPU accounting and Little's law: SGLang s6-p16d8 vs vLLM PD (R14 / our R5 repro)

Written 2026-11-29. Read-only analysis of historical runs; nothing was run on a GPU.
Tags: **[FH]** read by me in the named file / command output; **[2H]** arithmetic on FH numbers, inference, or second-hand.

## 0. Sources and windows

| id | run | window (aiperf profiling phase) | files [FH] |
|---|---|---|---|
| S15 | SGLang s6-p16d8 c1536 OFFICIAL, 24 GPUs (P 16 = p0..p3 TP4 DPA4 EP4, D 8 = d0,d1), 223,694.9 tok/s/GPU | 2026-11-28 21:40:18 -> 22:40:58Z (3629.9 s) | crusoe `runs/s6-p16d8-c1536/bench/aiperf_artifacts/{profile_export_aiperf.json, profile_export.jsonl, server_metrics_export.csv}` |
| S20 | same servers, c2048, 222,254.9 tok/s/GPU | 23:22:22 -> 00:23:02Z | `runs/s6-p16d8-c2048/bench/aiperf_artifacts/...` |
| V5 | vLLM PD our repro of llying R5 config, c640, 4 GPUs (P DP2 GPUs 0,1; D DP2 GPUs 2,3), 489,954 tok/s/GPU | 11-24 17:07 -> 18:08Z | `llying_repro/w/logs/pd1p1d-c640-r4-a4w4p-1124T1544/agentx-c640/{agentx_conc640_conc640.json, result/conc_640/aiperf_artifacts/*}` |
| V14 | vLLM R14 c704, 503,150 tok/s/GPU (llying) | 11-25 17:03Z + 3600 s | numbers only, via `research/llying_latest.md` section 3 [2H for me; FH for that lens] |

All crusoe paths are under `/shared_nfs/yihou/dsv41_vllm_pd_20261119/`, read through `spur_remote.sh` on the login node.
Server-side SGLang numbers come from aiperf's own profiling-window export (`server_metrics_export.csv`: gauge = window avg,
counter = window delta, histogram = window delta), summarised by `l1_scripts/smx_csv.py` -> `l1_scripts/smx_s6_c1536_c2048.txt`.
Per-request client timings: `l1_scripts/lanes.py` -> `l1_scripts/lanes_out3.txt`. Bucket distributions: `l1_scripts/hist_buckets.py`.
The counter "window" in the CSV is ~3641 s (e.g. p0 input 4.36991e8 / 120,029 tok/s) [FH], ~0.3% longer than the client window.
V14 per-request quantities (request count, uncached tokens/request) are not available to me; V5 is the per-request comparator.

---

## 1. Headline identity (how 1.80 vs 3.86 qps/GPU arises)

Input tokens are ~99.2% of the score, so tok/s/GPU ~ qps/GPU x ISL [2H, RD section 1]. ISL is similar (S15 123.5k, V5 126.0k) [FH].

**Closed-loop form** (per session: cycle = request latency L + idle time between requests per lane):

| | sessions/GPU | L mean (client) | idle per request (lanes) | cycle | qps/GPU = sessions/GPU / cycle |
|---|---|---|---|---|---|
| V5 c640 | 160 | 31.91 s | 9.55 s (147.4 idle lanes / 15.44 qps) | 41.5 s | **3.86** (FH 15.44/4) |
| V14 c704 | 176 | n/a | n/a | n/a | ~3.9-4.0 [2H, not computed] |
| S15 c1536 | 64 | 22.57 s | 13.08 s (562.7 / 43.0) | 35.7 s | **1.79** (FH 43.0/24) |
| S20 c2048 | 85.3 | 26.82 s | 18.25 s (828.0 / 45.36) | 45.1 s | **1.89** (FH 45.36/24) |

[FH: L, qps, in-flight from `profile_export_aiperf.json` and `lanes_out3.txt` (busy lane-seconds / span: V5 492.6, S15 973.3,
S20 1220.0 in flight); arithmetic 2H.]

- At c1536 a SGLang session cycles **faster** than a vLLM session (35.7 s vs 41.5 s); the per-GPU qps gap is entirely the
  2.5x fewer sessions per GPU (64 vs 160) [2H]. "Much higher concurrency" is 1536 vs 640-704 in total, but per GPU SGLang
  runs 64 sessions vs 160-176 [FH config, 2H division].
- Adding sessions does not convert into qps: c1536 -> c2048 is +33% sessions/GPU, +5.5% qps, because the cycle grew 9.4 s
  (TTFT mean +4.2 s, idle per request +5.2 s) [FH/2H]. The added in-flight requests (+247) went mostly into the long-TTFT tail:
  lanes held by requests with TTFT > 60 s were 139 (S15) -> 340 (S20) (sum of TTFT of those requests / 3630 s) [FH lanes_out3, 2H].
  This is the signature of a saturated stage upstream of first token; section 3 shows it is P.

**Service-rate form** (P is saturated, section 3): qps = N_P x (computed prefill tok/s per P GPU) / (uncached tokens per request).

| | computed tok/s per P GPU | uncached tok / request | req/s per P GPU | P share of GPUs | qps/GPU |
|---|---|---|---|---|---|
| V5 | 39,190 / 40,199 (rank 0/1) [FH steplog via llying_latest] | 4,977 [FH `vllm:request_prefill_kv_computed_tokens` mean, port 31300]; 4,995 = 279.9M computed / 56,038 req [FH json] | 7.72 [FH 15.44/2] | 2/4 | 3.86 |
| V14 | 42,865 / 42,822 [FH via llying_latest] | not available (computed fraction 4.29% of input) | n/a | 2/4 | ~3.9-4.0 |
| S15 | **29,865** [FH: sum P `prefill_effective_tokens{mode=input}` 1.7458e9 / 3641 s / 16] | **11,092** [FH: 1.7458e9 / 156,853 P requests] | **2.69** | 16/24 | 1.80 |
| S20 | **30,954** [FH, same method] | **10,881** | **2.84** | 16/24 | 1.90 |

Ratio S15/V5 per GPU [2H]: 0.453 (computed) = 0.757 (tok/s per P GPU, 29.9k/39.6k) x 0.449 (uncached per request, 4.98k/11.09k)
x 1.333 (P share 0.667/0.5); measured 1.79/3.86 = 0.464 (residual from ISL/window differences).
**The largest single factor is uncached tokens per request (2.2x more in SGLang), then the per-P-GPU compute rate (1.32x
vs V5, 1.43x vs V14). The P-heavier GPU split (2:1 vs 1:1) works in SGLang's favour.** [2H on FH inputs]

Arithmetic identities only (not predictions; they assume P stays the only bound and D keeps up): with V5's 4.98k uncached
tokens/request at S20's own 30.95k tok/s per P GPU the identity gives 6.2 req/s per P GPU x 16/24 = 4.1 qps/GPU; with V5's
39.6k tok/s per P GPU at S20's 10.9k uncached/request it gives 3.6 x 16/24 = 2.4 qps/GPU [2H].

---

## 2. Stage-by-stage residence budget per request (means; lanes = rate x time, Little's law)

Rates: S15 43.0 req/s (client) / 43.08 (P side, 156,853 P requests / 3641 s); V5 15.44 req/s.

| stage | V5 c640 mean time | V5 lanes (total / per GPU) | S15 c1536 mean time | S15 lanes (total / per GPU) | source |
|---|---|---|---|---|---|
| client idle between requests (conc - in flight) | 9.55 s | 147.4 / 36.9 | 13.08 s | 562.7 / 23.4 | [FH lanes_out3; 2H division] |
| client think gap within a conversation (next credit - prev turn end), for reference | p50 2.32 s, p90 44.0 s, p99 300 s, mean 23.1 s | (not lane-time, see 4.3) | p50 2.35 s, p90 37.5 s, p99 300 s, mean 21.1 s | | [FH lanes_out3] |
| router + client send | credit_to_start not read for V5 | | credit_to_start 1.08 ms mean | ~0 | [FH aiperf json]; router-internal time **not measured** in either stack |
| P bootstrap (SGLang: wait for D prealloc handshake) | n/a (serial legs, no D prealloc) | | 0.153 s mean (p50 ~1 ms, p90 at the 0.5 s bucket edge) | 6.6 / 0.27 | [FH `per_stage_req_latency_seconds{stage=prefill_bootstrap}`] |
| P queue (waiting) | 3.46 / 3.88 s (rank 0/1), p50 1.46-1.56 s | ~57 / 28 per P GPU (gauge 27.4/29.1 per rank) | 3.98 s mean; **90% of requests wait < 50 ms, 5% > 5 s, 1% > 60 s, 0.1% > 1000 s** | 171 (sum of queue-time / 3641 s); gauge sum 216 / 13.5 per P rank | [FH `queue_time_seconds` P histograms, buckets via hist_buckets.py; gauge `num_queue_reqs`] |
| P compute | prefill time 0.754 / 0.763 s | 3.4 running per P rank | `prefill_forward` 1.325 s (p50 ~1.0 s) + `chunked_prefill` 0.58 s x 0.675 non-final chunks per request (= 0.39 s; whether forward already includes it is not checked) | running 2.3 per P rank (9.3 per engine) | [FH per-stage histograms; gauge `num_running_reqs`] |
| P chunks per request | 16,384-token steps; tokens/step mean 11,171 (V5), 14,469 (V14) | | chunked_prefill_size 16,384 per rank [FH p0 server.log]; 1.675 forward chunks per request on average [2H: 26,578 chunk records / 39,398 requests, p0]; 1.92 forward passes/s per rank, ~15.6k uncached tokens per pass [2H: 28,005 prefill passes per engine / 4 / 3641 s] | | [FH counters] |
| KV transfer | `mooncake_xfer_time` 27 ms mean (transport op only; 423 MB per xfer) | in_progress 0.5-0.6 | `prefill_transfer_kv_cache` 0.453 s mean (p50 ~0.49 s); 213 MB/request mean; P inflight 2.6 per rank | 19.5 / 0.8 | [FH; definitions differ: vLLM op time vs SGLang queue-entry-to-retire] |
| D wait for KV (SGLang D preallocates at bootstrap, so this overlaps all P stages) | D queue 0.44 s | waiting 3.8 per D rank | `decode_transferred` 5.6 s mean (p50 ~1.39 s) | transfer queue 293 total = 36.6 per D rank | [FH D histograms, gauge `num_decode_transfer_queue_reqs`] |
| **TTFT (client)** | **5.33 s** (p50 3.21) | 82 / 20.5 | **6.02 s** (p50 1.88) | 258.8 / 10.8 (aiperf effective prefill concurrency) | [FH aiperf json] |
| decode (OSL x ITL) | 26.58 s = 954 tok x 27.98 ms | 409 / 102; D running 208.4 per D rank | 16.55 s = 966 tok x 16.3 ms (accept 3.51, ~57-60 ms per step) | 711.6 / 29.7; D running 91.4 per D rank | [FH aiperf json, D gauges] |
| **end-to-end (client)** | **31.91 s** | 491-493 / 123 | **22.57 s** | 970.6-973.3 / 40.4 | [FH] |

Consistency checks [2H]: S15 P side: waiting+running+inflight+bootstrap = 54+9.3+10.3+1.7 = 75.3 per engine / 10.77 req/s
per engine = 7.0 s vs P `e2e_request_latency` mean 6.59 s [FH]. D side: 731.4 running / 43.13 req/s = 17.0 s vs client decode
16.55 s. P stage means sum to 5.9-6.3 s vs client TTFT 6.02 s; P e2e (6.59 s) exceeds client TTFT and D-side TTFT (5.83 / 5.66 s)
by ~0.6-0.9 s - not reconciled (different request sets / windows / what P e2e includes after the transfer); open.

### Per-GPU and per-rank summary

| quantity | V5 c640 | V14 c704 | S15 c1536 | S20 c2048 |
|---|---|---|---|---|
| sessions per GPU | 160 | 176 | 64 | 85.3 |
| in flight per GPU (client) | 123 | n/a | 40.4 | 50.7 |
| idle lanes fraction (steady 10-min bins) | 15-20% (in flight 513-541 of 640) | n/a | 27-36% (in flight 986-1129 of 1536, bins 2-5) | 23-44% (1153-1568 of 2048) |
| qps per GPU | 3.86 | ~3.9-4.0 [2H] | 1.79 | 1.89 |
| prefix hit (computed / prompt) | 96.0% (3.96% computed) | 95.7% (4.29%) | **91.0%** | **90.6%** |
| theoretical hit (aiperf) | 96.67% | 96.7% | 96.76% | 96.53% |
| uncached tok / request | 4,977-4,995 (1.19x theory 4,199) | n/a | **11,092 (2.77x theory 4,006)** | **10,881 (2.70x theory 4,033)** |
| computed prefill tok/s per P GPU | 39.2k / 40.2k | 42.9k / 42.8k | 29.9k | 31.0k |
| P waiting per P rank | 27.4 / 29.1 | 67-72 | 13.5 | 45.1 |
| P running per P rank | 3.4 | 3.7-3.8 | 2.3 | 2.4 |
| D running per D rank | 208.4 | 203.9 | 91.4 | 96.7 |
| D decode step | 87.3 ms mean at ~180-210 reqs | 83.8 ms | ~60 ms at ~92 reqs [2H: 16.7 decode graph passes/s per rank = 242,832 / 4 / 3641 s] | ~60 ms |
| output tok/s per D GPU | 7,362 | 7,582 | 5,283 (42,266 / 8) | 5,497 (43,978 / 8) |
| D token usage | 0.59-0.60 | 0.58 | 0.32-0.33 | 0.42-0.45 |

[FH: V5/V14 rows from llying_latest section 3 and RD section 2a; S rows from `smx_s6_c1536_c2048.txt`, `lanes_out3.txt`; ratios 2H.]

---

## 3. Which stage holds (or caps) the concurrency

**3.1 The missing per-GPU concurrency sits in decode, but decode is not the stage that caps qps.** Per GPU, V5 has 123 in
flight vs S15 40.4; 72 of the 83 missing are decode lanes (102 vs 29.7) [2H]. By Little's law decode lanes per GPU =
qps/GPU x decode time = 3.86 x 26.6 s vs 1.79 x 16.55 s [2H]. SGLang D is not saturated: D waiting 0, prealloc queue
~0, running 92-97 per rank vs a 256/rank cap, token usage 0.33-0.45 [FH gauges]. From c1536 to c2048 D running rose only 5%
(91.4 -> 96.7 per rank) while P waiting per rank tripled (13.5 -> 45.1) and P computed tok/s rose 3.6% [FH]. By the
bottleneck-finder criterion (P queue grows, D flat) **P is the saturated stage** at c2048, and already queueing at c1536 [2H].

**3.2 P saturates at 2.7-2.85 requests/s per P GPU vs 7.72 for vLLM (2.7x)** [FH/2H, section 1 table]. Two measured parts:

a) **Uncached tokens per request: 10.9-11.1k vs 5.0k (2.2x).** The excess is in a heavy tail, not in the body [FH bucket
   distributions, `hist_buckets.py` on `sglang:uncached_prompt_tokens_histogram` (P, S15) and `vllm:request_prefill_kv_computed_tokens` (P, V5)]:

| uncached tokens per request | SGLang S15 (n=156,853) | vLLM V5 (n=56,241) |
|---|---|---|
| <= 5,000 | 80.3% of requests | 83.5% |
| > 100,000 | **2.95%** (4,628 req) | **0.54%** (305 req) |
| share of computed tokens from requests > 100k [2H, bin midpoints] | ~62% | ~23% |
| share from requests > 40k (SGLang) / > 50k (vLLM) [2H] | ~74% (5.0% of requests) | ~37% (1.4%) |

   Turn-0 requests are 12.1% of S15 (ISL mean 19.5k) and 12.5% of V5 (ISL mean 20.6k) [FH lanes_out3], so cold first turns
   are the same in both and cannot produce the tail; the >100k-uncached requests are later turns whose long prefix was not
   reused on the P rank they ran on [2H inference]. Why is **not measured** here. P cache facts [FH, S15 P gauges, p0]:
   full pool 82.5M tokens per rank, of which ~68M evictable (cached) and 11-14M free on average; SWA pool 968,448 tokens
   per rank, ~936k evictable and only 12-16k free on average (`--swa-prefix-tails 2048`); `evicted_tokens` 57.7-63.1k tok/s
   per engine at c1536 and ~117k at c2048 (about half to all of the computed rate) [FH counters]. Router: `cache_aware`
   prefill policy over 4 P workers with `--dp-aware`, P `--load-balance-method follow_bootstrap_room`, no session key
   [FH `runs/s6-p16d8/router_cmd.txt`, `p0/cmd.txt`]. No host KV tier on P; vLLM serves part of its hits from UMBP
   (428 GB) [FH BASELINE].
b) **Computed tok/s per P GPU: 29.9-31.0k vs 39.2-40.2k (V5) / 42.8k (V14), i.e. 0.70-0.79x.** S15 P passes: ~15.6k uncached
   tokens per forward per rank, ~520 ms per pass cycle (2H: 3641 s / 7,000 passes per rank); scheduler `run_batch` 84% and
   `get_next_batch_to_run` 12% of rank time, idle < 1% [FH `scheduler_stage_seconds`, `scheduler_idle_seconds`]. vLLM: 346 ms
   p50 for a full 16,384-token step (V5), 332 ms mean (V14) [FH via lenses]. Pass definitions differ (SGLang cycle includes
   scheduler CPU time); the composition of the SGLang P pass is not measured in this lens.

**3.3 P queue time is tail-dominated, and the tail grows with concurrency.** S15: 90% of P requests wait < 50 ms, 1% > 60 s
[FH buckets]. Client TTFT > 60 s: S15 1.0% of requests carry 54% of all TTFT seconds (505,917 of 942,035 s); S20 1.5% carry
73% (1,236,069 of 1,687,562 s); V5 16 requests, 1,017 s [FH lanes_out3]. By ISL bucket (S15): TTFT mean 3.1-5.7 s below
200k, 8.7 s for 200-400k, 38.1 s for >= 400k (p99 879 s); V5: 4.9-6.9 s, flat across buckets [FH]. P runs
`--schedule-policy shortest-prefill-first` [FH p0/cmd.txt]; vLLM P scheduling is not compared here. The >60 s TTFT set also
contains small requests (ISL p10 2,986; 26% turn-0) [FH], so prefill-length starvation alone does not describe the whole tail;
time distribution: S20's first profiling 10-min bin holds 1,254 of 2,546 such requests (warmup->profiling transition) [FH].
Mechanism open (section 5).

**3.4 KV transfer and router are not where the lanes are.** Transfer ~0.45 s per request = ~19.5 lanes in total (0.8 per GPU);
P bootstrap 0.15 s = 6.6 lanes; credit-to-start 1 ms [FH/2H]. D transfer queue (293 at S15, 803 at S20) is the D-side mirror of
requests still in P (D preallocates at bootstrap) [FH gauges; 2H reading consistent with `mooncake_retry_knobs.md`].

---

## 4. Definition differences and caveats

1. "Uncached tokens" = SGLang P `prefill_effective_tokens{mode=input}` (retract re-counts excluded) vs vLLM P
   `request_prefill_kv_computed_tokens` / `prompt_by_source.computed`; both are tokens the P forward computed [FH metric help
   strings]. Whether SGLang's counter includes chunk re-processing or bounded-replay recompute was not code-checked.
2. Per-step times: SGLang "pass cycle" (window / passes) vs vLLM steplog step dt - not the same definition.
3. Idle lanes: in-flight counted from completed records only, so the first and last 10-min bins undercount (all three runs show
   it); steady bins used where stated. The within-conversation think-gap distributions are nearly identical in both stacks
   (p50 2.3 s), yet idle lanes per request differ (13.1-18.3 s vs 9.6 s) - section 5 Q3.
4. S15/S20 include a few hundred transfer failures and aborts (D `num_transfer_failed_reqs` 119+126 at S15, 384+409 at S20;
   client errors 72 / 442 dropped) [FH]; their lane cost was not separated.
5. V14 per-request numbers are not available; V5 (c640, R5 config) is the per-request comparator. V14's P waiting (67-72/rank)
   is ~2.4x V5's, so V14 holds more lanes in P queue than V5 [FH via llying_latest].
6. A copy of the first metrics summary was also written to `/tmp/l1_smx.txt` on this host by mistake (outside the allowed
   directory); it is a duplicate of `l1_scripts/smx_s6_c1536_c2048.txt` and was left in place (no deletes allowed).

## 5. Open questions (with the measurement that settles each)

1. **Why are 2.95% of SGLang P requests >100k-uncached (vs 0.54% on vLLM)?** Candidates on record: P radix eviction (full and
   SWA pools near-full, eviction at ~50-100% of compute rate), router/DP-rank affinity (`cache_aware` + `follow_bootstrap_room`,
   no session key), no host tier. Settle with: per-request join of client `x_correlation_id` (router forwards it via
   `--request-id-headers`) to the P rank that served it, previous-turn rank and cached-token count (needs request-level P logging);
   and an A/B on the same servers with session-affinity routing or `--swa-prefix-tails` changed, reading `uncached tok/request`.
2. **What limits the SGLang P pass to ~30k tok/s per GPU?** Settle with a P-rank torch/rocprof trace of steady passes
   (attention / MoE / indexer / comm / idle), compared with llying's R14 P profile (L2/L6 lenses).
3. **Why are 27-44% of SGLang lanes idle (steady bins) vs 15-20% for vLLM, with the same think-gap distribution?** Settle with aiperf's
   agentx credit accounting (what holds a credit while no request is in flight: inter-turn delay, suspended parent, delayed
   child) - code read of aiperf 1.0.14 agentx scheduler plus per-credit timelines.
4. **What makes the >60 s TTFT tail (incl. small requests)?** Settle with per-request P stage timestamps for the tail requests
   (queue vs bootstrap vs transfer retry/blacklist), and an A/B of `--schedule-policy` (fcfs vs shortest-prefill-first) at c1536.
5. P `e2e_request_latency` mean (6.59 s) exceeds client and D TTFT means by ~0.6-0.9 s; settle by reading what the P e2e
   histogram spans in the image's `disaggregation/prefill.py`.
