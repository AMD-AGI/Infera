# WHY_HALF: why SGLang PD at "higher concurrency" reaches < 1/2 of vLLM PD (DSv4.1-Flash, MI355X, AgentX)

Synthesis of lenses L1-L8 in this directory, revised 2026-11-29 after adversarial verification (two verifiers per key claim,
C1-C8) and the completeness review in CRITIC.md. Tags: [FH] = a lens, a verifier or this file read the log/code/data line named
in the pointer; [2H] = arithmetic, inference or second-hand. Verification status per key claim: **confirmed** (both verifiers
re-derived it), **partially** (numbers hold, wording/definition/window problem), **unsupported**, **refuted**.
Lens pointers: L1 = L1_accounting.md, L2 = L2_prefill_rate.md, L3 = L3_sglang_code.md, L4 = L4_decode.md, L5 = L5_model.md,
L6 = L6_traces.md, L7 = L7_public.md, L8 = L8_queues.md, CR = CRITIC.md.
Runs: S15 = SGLang s6-p16d8 c1536 OFFICIAL (223,694.9 tok/s/GPU, 24 GPUs, window 21:40:18-22:40:18Z); S20 = same at c2048
(222,254.9, window 23:22:22-00:22:22Z); R14 = llying vLLM 1P1D c704 (503,150, 4 GPUs); V5 = our vLLM repro c640 (489,954).

---

## 1. Answer (as far as evidence goes)

- **Per GPU, SGLang runs fewer sessions, not more** (C1 confirmed, both verifiers). 1536/24 = 64 and 2048/24 = 85.3
  sessions/GPU vs 640/4 = 160 (V5) and 704/4 = 176 (R14) [FH ledger.csv, benchmark_command.txt, 6 server.logs tp_size 4,
  V5 json num_gpus 4, R14 summary.txt; 2H division]. Same client (aiperf agentx), same session-slot concurrency definition,
  same 3600 s window + warmup grace, all P+D GPUs counted on both sides; router CPU not counted on SGLang.
- **In both stacks prefill (P) is the saturated stage** (C5 confirmed): P waiting >> P running, D never queues
  [FH; L1, L4, L8]. Score/GPU is therefore set by P service rate.
- **Accounting decomposition of the 2.249x gap** (C2 partially: arithmetic confirmed, but the per-side "closure" is circular,
  see 2.2): (A) P share of GPUs 0.750 (in SGLang's favour) x (B) uncached prefill tok/s per P GPU 1.433 x (C) f = uncached /
  client input tokens 2.093 = 2.250 [2H on FH]. A and B are measured directly; C is the residual of A x B against input/GPU.
- **The largest factor is uncached tokens per request** (C3: one verifier confirmed, one partially; core holds):
  SGLang 11,092 vs V5 4,995 uncached tokens/request = 2.22x [FH both]. Caveat: vLLM P counts 13.7% of its prompt tokens as
  hits from an external (host) KV tier; SGLang P has no host tier (host_hit = 0) [FH V5 json, S15 metrics].
- **Per-P-GPU rate is 1.25-1.43x lower in SGLang, matching a ~1.45x slower full-chunk cadence** (C4 confirmed / partially;
  rates and cadence stand, wording of "batch fill" corrected in 2.4).
- **Raising concurrency adds queue, not qps** (C5 confirmed, C6 partially): c1536 -> c2048 is +33% sessions, +5.5% qps; the
  extra sessions sit mostly in the P queue; the finer split ("starvation tail vs idle lanes") is window-confounded (sec. 3).
- **The ~2x gap also exists without PD** [FH root CLAUDE.md, L7 sec. 0; CR E]: SGLang colocated TP4 DPA4 EP4 c256 249,096 (CI)
  / 250,044 (repro) > SGLang PD 223,695; vLLM colocated DEP8 c1024 515,633 (CI) ~= vLLM PD 503,150. Shapes and sessions/GPU
  differ (64 vs 128) [2H]. So PD-specific items (transfer, prealloc) are not where the 2x lives, and single-node colocated A/Bs
  can carry much of the factor-B/C work [2H].

**Not established**: (a) *why* SGLang computes ~2x more uncached tokens per request. The GPU P cache holds ~5-7x the live working
set (sec. 2.2), which argues against raw capacity and for placement (routing) or SWA-tail loss; none attributed. (b) *what*
fills SGLang's ~507 ms full 16k P batch vs vLLM's ~346 ms - no SGLang serving trace exists [FH, C7 confirmed]. These two
measurements are the key to the breakthrough.

---

## 2. Gap decomposition

### 2.1 Score = qps/GPU x ISL

| | qps/GPU | client ISL | input tok/s/GPU | score |
|---|---|---|---|---|
| R14 | ~3.86 [2H task note; not FH - CR E] | ~129.4k [2H: 1,997,434 input tok/s (FH llying_latest.md §3) / 15.44 qps] | 499,359 [2H: 1,997,434 / 4] | 503,150 [FH] |
| V5 | 3.86 [FH 15.44/4; L1] | 126.0k [FH; L1] | 486,273 [2H: 1,945,091/4] | 489,954 [FH] |
| S15 | 1.7975 [FH 43.14/24] | 123.5k [FH run_point.log 123,534.5] | ~221.96k [2H] | 223,694.9 [FH] |
| S20 | 1.896 [FH 45.50/24] | 116.3k [FH; L2] | ~220.5k [2H] | 222,254.9 [FH] |

Gap R14/S15 = 503,150 / 223,694.9 = **2.249** [2H]. R14 qps is approximate (equals V5's 3.86; source not FH), so the qps/ISL
split of R14 is not first-hand. Output tokens are 0.75% (R14) and ~0.78% (S15) of the score [2H]: not a factor.

### 2.2 Service-rate split (main decomposition, vs R14) - C2: partially

| factor | vLLM R14 | SGLang S15 | ratio vLLM/SGLang | tag | status |
|---|---|---|---|---|---|
| A. P share of GPUs | 2/4 = 0.500 | 16/24 = 0.667 | **0.750** (favours SGLang) | FH config | confirmed |
| B. uncached prefill tok/s per P GPU (3600 s mean) | 42,844 (rank 0/1 42,865/42,822, steplog real steps) | 29,897 (p0..p3 30,038/30,048/29,683/29,818; 'Prefill batch' #new-token; 1,722,060,852 tok) | **1.433** | FH both (re-parsed by verifiers); 2H ratio | confirmed |
| C. f = uncached / client input | 4.29% (85,687 / 1,997,434) | 8.98% (478,350 / 5.330M) | **2.093** | 2H on FH sums | residual, see below |
| product A x B x C | | | **2.250** | 2H | |
| measured score ratio | | | **2.249** | FH | |

**Circularity (verifier finding).** On both sides f is derived from the same uncached rate U and client input rate I that the
identity recombines, so (P/N) x (U/P) / (U/I) = I/N holds by construction. The "closes within 0.05%" check only shows score ~=
input/GPU (output ~0.75%); it does not independently confirm C. Independent support for f exists: SGLang batch-level hit 0.911
-> ~8.9%; P lifetime counters 10.1% incl. warmup; P histogram 1.7623e9 / 156,853 = 11,235 tok/req (f 9.08%); V5
prompt_by_source.computed gives f = 3.96% [FH; L2, C3 verifiers]. An R14 per-request computed counter would settle C for R14.

Window/definition flags: vLLM client input uses aiperf duration 3629.9 s vs steplog 3600 s (~0.8%); SGLang window contains a
~4.5% empty-start ramp, vLLM's not checked; "uncached" = SGLang #new-token vs vLLM steplog computed tokens - code equivalence
not checked (Q8). Whether any uncached compute happens outside P (e.g. D-side bounded replay) is not measured; it would not
change the identity but would change what f means.

**Factor C per request (C3).** SGLang: P `prefill_effective_tokens` input sum **1.7398e9** (draft said 1.7458e9: transcription
typo; 11,092 unaffected) / 156,853 P requests (num_requests deltas 40,207 + 38,584 + 39,415 + 38,647) = **11,092** [FH S15
server_metrics_export.csv]. Cross-check histogram 11,235-11,261 (within 1.5%: chunk re-processing does not inflate it much).
V5: 279,920,303 computed / 56,038 requests = **4,995** [FH V5 json]. Ratio **2.22x**. R14: 0.0429 x ~129.4k = ~5,550 [2H; R14 ISL
not FH-checked]. Both counters are prompt - cached per finished request (vLLM loggers.py:1326-1330, cached = local + external;
SGLang metrics_collector.py:1681 in the local checkout, image source not verified; prefill_effective_tokens has no definition in
either local source) [FH code].
Definition difference: vLLM P counts 0.971e9 external_kv_transfer (host tier) tokens = 13.7% of its 7.10e9 P prompt tokens as
hits (~57% of its cached tokens); SGLang P host_hit = 0 [FH V5 json, S15 metrics]. How much of the 2.22x that tier explains is
not settled (A/B: SGLang P with HiCache, or vLLM without offload). Page size 256 adds up to 255 tokens/request (~1% of 11.1k)
on SGLang [2H; CR E].

**Trace floor (corrected).** Like-for-like: S15 f 8.96-8.98% vs its floor 3.24% (theo 0.9676) = **2.77x**; S20 9.37% vs 3.47%
(theo 0.9653) = **2.70x**; V5 3.96% vs its own floor 3.33% (theo 0.96667) = **1.19x**; R14 4.29% / ~3.3% = ~1.30x (2H). The draft's
"2.6x" mixed c1536 f with the c2048 floor, and "vLLM 1.24-1.32x" divided vLLM f by SGLang's floors [verifier findings].

**Capacity arithmetic (CR B).** SGLang P GPU cache 82.5M tokens/rank x 16 = 1.32B tokens [FH max_total_num_tokens=82510336];
live context at c1536 ~1536 x 123.5k = ~190M [2H]; pools full and evicting ~26k tok/s/rank [L1]. GPU cache ~5-7x the live
working set (upper bound, includes finished conversations) [2H]. vLLM: 2 x 38.2M GPU + UMBP host tier for ~91M live [FH
summary.log; 2H]. SGLang has ~14x vLLM's GPU P cache and still ~2x worse f [2H] - points at placement/duplication or SWA-tail
loss, not capacity. Not settled.

### 2.3 Cross-check against V5 (qps form, L1)

qps/GPU S15/V5 = 0.464 measured; factors 0.757 (P rate 29.9k/39.6k) x 0.449 (uncached/request 4.98k/11.09k) x 1.333 (share) =
0.453 [2H on FH; L1 §1]. Residual 2.4%. Same ranking. Note: the V5 P rate has two parses on record, 39,190/40,199 (llying_latest.md,
re-derived 39,188/40,197 by a verifier) and 38,871/40,012 (data/vllm_p_steplog_ts.json, 3630 s window) [FH].

### 2.4 Inside factor B (per-P-GPU rate 1.43x) - C4: confirmed / partially; C7: confirmed / partially

| sub-factor | numbers | tag | status |
|---|---|---|---|
| full-chunk cadence | SGLang interval between 'Prefill batch' lines, batches >= 16,000 tok with non-empty queue: p50 507.5 ms (p10 484, p90 551; n = 92,187) at c1536, 502 ms at c2048. vLLM full 16,384-tok steps: dt p50 343-346 ms (V5), wall interval between consecutive full steps 352-355 ms; R14 347 ms is p50 over *all* steps. -> **~1.45x** under either vLLM definition. | FH (re-parsed); 2H ratio | confirmed; mixed vLLM statistics flagged |
| batch fill (corrected wording) | 85-87% of SGLang batches carry >= 16,000 tokens; mean 15.3-16.0k of 16,384 (94-97%); only 33-36% exactly 16,384. vLLM mean tok/step 14,469 (R14, 88%), 11,171-13,593 (repro, 68-83%). Draft's "85-87% full on both" was wrong. | FH | corrected |
| window-start ramp | first 4-5 min at 9.9-19.5k tok/s/GPU -> ~4.5% of S15 window rate; vLLM not checked | FH; 2H | open (Q10) |
| DP-rank imbalance | per-rank rate within -2.1/+1.4% | FH | |
| chunk size | 16,384 per DP rank on both (SGLang 65536 adjusted to 16384 per p0 log; vLLM max-num-batched-tokens 16384) | FH | confirmed |
| context per batch | vLLM full chunks ctx_sum p50 252k vs SGLang lower bound 162-183k | FH | known difference |
| what the 507 ms contains | synthetic SGLang forward at serving shape 436.05/438.59 ms (layer.<rest> = mHC boundary + row transport + collectives 185.6, routed MoE 106.75, attention 83.3; graph replay per op, balanced routing, prefix <= 16k, max over ranks). vLLM serving P trace (V5 repro, not R14): DP0 3 steps 342.6 ms, DP1 10 steps 317.2 ms (comm 124, dense GEMM 58.9, routed MoE 52-53, sparse MLA 23, mHC 18). | FH; 2H comparison | confirmed numbers |
| unattributed SGLang serving time | **~68-71 ms** = full-chunk p50 507 ms - synthetic 436-439 ms. The draft's 84 ms subtracted 436 from the ~520 ms mean interval over *all* batches (mean 15.6k tok) - different definition. Token-scaling the synthetic to 15.6k would raise the all-batch gap toward ~106 ms [2H]. Either way it is log cadence at 1 s resolution, not GPU time. | 2H | corrected |
| comm comparison caveat | SGLang 185.6 ms is a residual incl. mHC compute and DP-attention row transport; vLLM 124 ms is nccl only incl. peer wait, mHC separate (18 ms). Not like-for-like. | 2H | flagged |
| model FLOPs | equal (~19 GFLOP/uncached token, bounded replay ON); both 9-13% of a peak-rate ideal | 2H | |

**a4w4 prefill MoE (corrected, CR A).** The draft's "-5.6..-6.4%" (L5) is a filtered saturated-minute P rate. The e2e A/Bs show:
v3219 a8w4 183,690.8 -> a4w4 176,342.1 (-4.0%); v3021 186,197.7 -> 187,875.3 (+0.9%); official s3v 196,113.9 vs s3r a4w4-tuned
195,322.9 (-0.4%) [FH ledger]. State as **null within node-to-node spread (+-4%)**, not -6%.

### 2.5 Factors not material at this operating point

| item | numbers | tag |
|---|---|---|
| decode | D `#queue-req` 0 in 12,118/12,118 (d0) and 12,525/12,525 (d1) Decode batch lines (24,348 in-window); running 91.4 -> 96.7/rank (smx) or 88 -> 94 (batch lines), 36-38% of cap 256; KV usage 0.24-0.43 (max 0.56). Note: "D waiting 0" is nearly guaranteed by construction (decode.py:4340-4380 moves the whole waiting queue into running while running < cap); the stronger evidence is prealloc ~0 (1/12,303 lines at c1536, 357/12,045 at c2048) and running at ~38% of cap. | FH (C5 confirmed) |
| decode transfer queue | 165/160 -> 396/405 per engine (gauges); tracks P-side backlog per D rank (~36 at c1536, ~100 at c2048) because D preallocates early | FH; 2H |
| decode per-step cost | SGLang ~26.5 + 0.36 ms x reqs vs vLLM 21.1 + 0.335 ms x reqs -> +15% at 94 reqs/rank; off the critical path while P-bound | 2H fit on FH |
| spec decode | both accept len ~3.51 | FH |
| KV transfer | ~19.5 lanes total (0.8/GPU), queue-to-retire 0.45 s/request | 2H Little on FH |
| errors / aborts | S20: 442 client errors = 0.27%; P transfer failures 25-158/engine, D 720 (d0) / 409 (d1) | FH |
| p3 silent freezes | 31.1 s in S20 window (~0.2%); 112 s freeze in S20 warmup | FH; 2H |

Bound together to a few percent [2H]. Open: D spare capacity at ~2x qps was never probed; at c2048 running+transfer reaches the
cap in 3.7% of lines (L8) - effect on P admission unmeasured (C5 verifier).

---

## 3. Why higher concurrency did not help

1. **Per GPU it is not higher** (C1 confirmed). At c1536 a SGLang session cycles faster (22.57 s latency + 13.08 s idle =
   35.7 s) than a V5 session (31.91 + 9.55 = 41.5 s) [FH aiperf + lanes_out3; L1]; qps/GPU = 64/35.7 = 1.79 vs 160/41.5 = 3.86 [2H].
2. **P is saturated, so extra sessions turn into queue** (C5 confirmed). c1536 -> c2048: sessions +33.3%, qps 43.143 -> 45.499
   (+5.5%) [FH ledger]; P batches/rank/s 1.926 -> 1.963 (p0) [FH]; P uncached rate 29.9k -> 31.0k/P GPU (+3.6%) [FH]; P running
   2.3 -> 2.4/rank; D running +5%. P waiting per rank **13.5 -> 45.1-45.3** (server_metrics_export full-window averages, same
   definition both sides; gauges per-rank 40.7-48.0 at c2048) [FH smx_s6_c1536_c2048.txt:9-12,377-380]. Correction: the draft's
   "59-66 per engine" for c1536 is from gauges.txt, which starts 22:14:57Z and covers only the last ~26 min of the c1536 window
   (14.7-16.5/rank); it does not pair with 13.5. Comparing the same late window would widen the gap, not close it [2H]. No 5 s
   sample (0/663) had an idle P rank while work waited [FH; L8].
3. **Where the extra sessions sit (C6: one confirmed, one partially - downgraded to "partially")**. Full-window client lane
   accounting: in-flight 973 -> 1,220 (+247); lanes held by TTFT > 60 s requests 139 -> 340 (+201); "idle" lanes 563 -> 828
   (+265) [FH lanes_out3]. Steady window (min 10-50): in-flight 1,043 -> 1,322; idle 493 -> 726; TTFT>60 s lanes 160 -> 380 [FH
   verifier re-parse] - shape persists. Confounds: (i) the c2048 window is a transient - in-flight per minute jumps to 1,923 at
   minute 5 and decays to 701 at minute 59; 1,254 of 2,546 TTFT>60 s requests start in the first 10 min (396 at c1536); (ii)
   "idle lanes" is a residual (conc - busy/span) that also counts lanes busy with filtered-out warmup requests and requests
   censored at window end; think-gap lanes are unchanged (788 -> 791) and at c1536 exceed idle lanes, so idle and gap metrics
   are not one consistent definition; (iii) D running gain is not pinned (+39 partial-window gauges, +48 decode_stats, +84
   steady gauges) but is small next to the in-flight gain. Conclusion kept: extra sessions did not go into decode. The split
   between "starvation tail" and "client idle" is **not established**.
4. **The P queue has a starvation tail** (C6 partially). c2048 only, metric snapshots 22:50Z-00:32Z (incl. warmup and
   post-window; count 188,121 vs 165,142 profiled): P queue_time p50 ~31 ms (interpolated in the 10-50 ms bucket), p99 308-467 s
   per rank; waits > 100 s are **2.43%** of requests and carry ~91% of queue time (bucket-midpoint approximation) [FH hist.out].
   c1536: p99 128-254 s, > 100 s = 1.60% [FH verifier]. TTFT > 60 s: 1.0% / 54% of TTFT time (S15), 1.5% / 73% (S20); V5 has 16
   such requests [FH; L1]. Code: SPF sort key = (in-batch duplicate-prefix deprioritised, uncached work, wait_queue_entry_time),
   no aging; LPM/HRRN fall back to FCFS for long queues, SPF does not [FH schedule_policy.py:311-322,406-423 in sglang_6be0d75;
   image = this commit per sglang_pd_code.md, not re-checked]. Starved requests: perfect-cache uncached estimate p50 0, turn p50
   18, ISL p50 167k [FH; L8] - long late-turn requests that appear to miss at the chosen P rank [2H, not settled].
5. vLLM is also P-queue-bound (R14 P waiting 67-72/rank vs running 3.7-3.8) [FH llying_latest.md §3]. The difference is what each
   P step retires (3.5 req/step at 332 ms vs 2.4 req/step at ~510 ms) [FH; L8] = factors B and C.

Unexplained: SGLang idle per request 13.1-18.3 s vs V5 9.6 s with matching think gaps (p50 2.35 vs 2.32 s) [FH; L1] - possibly
the residual-definition issue in item 3; server holds ~1,600 requests vs ~1,240 client in-flight at minute 30 of S20 [FH; L8].

---

## 4. Ranked levers (hypotheses; identity effects are not predictions)

Identity results assume P stays the only bound and D/transfer keep up (unmeasured). Noise band: same-config FAST deltas between
nodes reach +-4% (CR A/E); single runs below that are not resolved [2H].

| # | lever | identity effect if fully achieved | experiment |
|---|---|---|---|
| 1 | **Cut uncached tokens/request** (factor C, 2.0-2.2x). (a) **Session-sticky P routing**: the SGLang client already sends `X-SMG-Routing-Key` from x_correlation_id (`AIPERF_HTTP_X_SMG_ROUTING_KEY_FROM_CORRELATION_ID=true`); cache_aware ignores it, `consistent_hashing` reads it [FH client_docker_cmd.txt, vllm_pd_code.md:62; CR B]. vLLM router runs `session_affinity: Prefill`, TTL 3600 s [FH V5 runtime.env/router.log]. The key is near-per-conversation (mean 2.89 distinct ids over ~19.4 turns, first 30k records incl. warmup) [FH CR]. (b) **HiCache on P**: works on ROCm V4.1 - s9-v3158b-hicr15 197,292.0 vs s8f1 best 185,335.3 (+6.5%, P4D4 c768 FAST, different nodes, n=1, above the +-4% band only marginally) [FH ledger rows 149,151]. (c) SWA-tail capacity: `--swa-prefix-tails 2048`, SWA pool 968,448 tok/rank -> ~473 tails/rank; `swa_full_tokens_ratio` 0.8 (default) [FH server_args; 2H]. (d) router balance override (abs 64 / rel 1.5) with P load counting the decode stream. | f 8.98% -> 4.29% at today's P rate: ~468-492k input tok/s/GPU [2H] | Turn on `--enable-cache-report` + request-time-stats first (per-request cached tokens in the client jsonl). Then P4D4 c768 A/Bs reading uncached tok/request, not only score: (a) `--prefill-policy consistent_hashing --dp-aware` vs cache_aware (watch P waiting spread: no load term); (b) read the pending s9 HiCache runs' uncached tok/request and host_hit; (c) `--swa-full-tokens-ratio` up, `--swa-prefix-tails 4096`; (d) `--balance-abs-threshold` very high. |
| 2 | **Raise per-P-GPU prefill rate** (factor B, 1.43x). Candidates: pageable H2D at deepseek_v4_backend_hip_radix.py:2266 on every non-idle target extend forward (C8 confirmed); routed MoE 106.7 ms synthetic vs 52-53 ms vLLM serving (L6); untuned 32768-token fused_moe tuple (L3); EP4 gatherv/RS + mHC 185.6 ms vs vLLM comm 124 + mHC 18 (not like-for-like); **2-GPU P engine (TP2 DPA2 EP2)** - halves the gathered buffer, also removes the 4-GPU granularity blocking P:D re-splits [CR C]; MoE comm/overlap flags all off (`moe_a2a_backend none`, TBO/SBO off, aiter allreduce fusion off) [FH server_args]; eager prefill launch cost; Engram on CPU; DSPARK cost on P; host CPU on P/router nodes (never measured). | 29.9k -> 42.8k at today's f: ~318k [2H] | **P serving trace first**: POST /start_profile on one P engine (4 DP ranks, ~20 EXTEND steps), split MoE, dense, MLA, indexer, gatherv/RS, mHC, Engram, GPU idle between and inside forwards. Cheap A/Bs: line 2266 -> async_h2d; tuned 32768 MoE config; py-spy + mpstat/pidstat on P scheduler, tokenizer, router. Synthetic DPA2 vs DPA4 at 16k tok/rank. Colocated single-node A/Bs can carry this [2H]. |
| 3 | ~~Replace shortest-prefill-first~~ **refuted as stated**: hrrn 60,341.3 and lpm 58,706.0 vs SPF best 185,335.3 (~-68%, TTFT p90 ~625-640 s, P4D4 c768 FAST, n=1 each, different nodes) [FH ledger rows 150,152; CR A]. Why they collapse is not read. Remaining open: an **aging variant of SPF** (bounded wait). | unknown | SPF + aging (bounded max wait) A/B: qps, uncached tok/request, TTFT p99. |
| 1+2 | both | ~610-700k if D keeps up [2H] | only after 1 and 2 individually. |
| 4 | **D readiness for higher qps**: early D preallocation (60% of D KV reserved for requests still at P; cap hit in 3.7% of S20 lines) | none now; binding after 1/2 [2H] | `--disaggregation-decode-allocation-policy` A/B; D capacity probe at 150-256 reqs/rank. |
| 5 | P:D re-split after 1/2 | at most +9% now [2H] | Existing points (not normalised): P6D2 145,419.5 (single node c768; ran, contrary to BASELINE.md "failed"), P4D4 FAST ~175-185k, P12D4 170,837.0 (16 GPUs c768), P16D8 S5 203,533.8 FAST / S15 223,694.9 [FH ledger]. P6D2 < P4D4 contradicts a pure "P only" reading at that shape; its D gauges are unread. |
| 6 | Window ramp / freezes / transfer failures | ~2.5-4.5%, ~0.2%, ~0.3% [2H] | per-minute vLLM steplog; py-spy on p3 during a freeze; read s6-p16d8-c.hang1/.hang2. |

Do not expect from: raising P --max-running-requests (token budget limits P; L8; the ledger pmr512 pair differs in other flags,
CR A); more concurrency (sec. 3); decode tuning while P-bound (L4); larger chunk (s3x cp32k 150,847.6 vs same-day P4D4 FAST
~175-185k, n=1 [FH ledger]). a4w4 prefill MoE: null within noise (2.4), not a negative.

---

## 5. Verification status of key claims

| id | claim | status | verifier reasons (short) |
|---|---|---|---|
| C1 | per GPU SGLang runs 64/85 sessions vs vLLM 160/176 | confirmed (2/2) | config, commands, GPU counts all re-read; same client/definition |
| C2 | 2.249 = 0.750 x 1.433 x 2.093 | partially (1 confirmed, 1 partially) | arithmetic exact; per-side closure circular; C is a residual; ~0.8% window mismatch; #new-token vs steplog-computed not code-checked |
| C3 | uncached tok/request 11,092 vs 4,995 (2.22x) is the largest factor | partially (1 confirmed, 1 partially) | 1.7458e9 typo -> 1.7398e9; floor ratios mixed runs/floors (fixed); vLLM host-tier hits 13.7% of P prompt tokens, SGLang none |
| C4 | per-P-GPU rate 1.25-1.43x lower; cadence ~1.45x | confirmed / partially | rates and cadence re-parsed; "85-87% full on both" wrong wording; vLLM statistics mixed (V5 full-chunk dt vs R14 all-step p50) |
| C5 | P saturated, D not; +33% sessions -> +5.5% qps | confirmed (2/2) | 59-66/engine vs 13.5/rank from different windows; D waiting 0 nearly by construction |
| C6 | extra concurrency went to starvation tail and idle lanes | partially (1 confirmed, 1 partially) | c2048 window transient; idle lanes a residual; queue-time window includes warmup; 2.43% not 2.3%; c2048 only |
| C7 | no SGLang serving trace; synthetic 436-439 ms; ~84 ms unattributed | partially (1 confirmed, 1 partially) | absence confirmed in searched paths only (node local disks unchecked); 84 ms mixed all-batch mean with full-chunk p50 -> ~68-71 ms |
| C8 | pageable H2D at hip_radix.py:2266 on every prefill forward | confirmed (verdict text truncated) | code read: torch.tensor from host list, no pin/non_blocking; scope = non-idle target extend forwards with bounded replay ON |

---

## 6. Open questions and the measurement that settles each

| Q | question | settling measurement |
|---|---|---|
| Q1 | Why is SGLang's uncached tokens/request 2.0-2.2x vLLM's? (2.95% of P requests > 100k uncached vs 0.54%, ~62% vs ~23% of computed tokens; L1) | `--enable-cache-report` + request-time-stats; join correlation id -> P rank, cached/uncached, previous turn's rank; split misses into (different rank) / (same rank, evicted) / (same rank, SWA tail missing); bin miss rate by time since previous turn (eviction predicts rising miss with gap, misrouting predicts none). Then lever-1 A/Bs. |
| Q2 | What fills SGLang's ~507 ms full-chunk P batch vs vLLM's ~346 ms (incl. ~68-71 ms over the synthetic forward)? | /start_profile on one P engine at S15 load, 4 ranks aligned, full 16k steps only; GPU idle between and within step[EXTEND] spans. |
| Q3 | How much of the 2.22x is vLLM's host-tier hits (13.7% of P prompt tokens)? | read pending s9 HiCache runs' uncached tok/request; or vLLM without offload. |
| Q4 | Does a missing SWA tail force full recompute under bounded replay? | code read of radix/SWA match path in 6be0d75; SWA eviction counter (only evicted_tokens_total exists). |
| Q5 | Does the line-2266 H2D sync leave the GPU idle per batch? | async_h2d A/B (P batches/s/rank) or Q2 trace gap before each forward. |
| Q6 | Why do hrrn/lpm collapse to ~60k? Would SPF + aging help? | read s9 hrrn/lpm P gauges and logs; SPF-aging A/B. |
| Q7 | Is SGLang routed MoE ~2x vLLM's per 16k step in serving? | Q2 trace + synthetic runs of both at equal tokens/GPU. |
| Q8 | Is f definition-exact (#new-token vs steplog computed; vLLM SWA recompute on hit; page rounding)? | code read of both counters; compare SGLang engine counter vs #new-token sum over the same window. |
| Q9 | Is the c1536->c2048 extra concurrency in the P tail or client idle? | recompute lanes/TTFT>60 s lanes/queue-time percentiles on min 20-50 of both runs, counting warmup and censored requests as busy, with metric snapshots bracketing that sub-window. |
| Q10 | Does vLLM's window also start with a 4-5 min ramp? | per-minute computed tok/s from R14/V5 steplog; aiperf timeslices on both. |
| Q11 | Can D + transfer carry ~2x qps? Does P waiting include requests blocked on D prealloc? | D capacity probe (150-256 reqs/rank); split P bootstrap queue vs waiting queue from gauges; prealloc-policy A/B. |
| Q12 | Scheduler stage split: run_batch 84% / get_next 12% (L1) vs 70% / 23% (L3) | same-window recompute from scheduler_stage_seconds_total. |

---

## 7. What the critic found missing (CRITIC.md; follow-ups)

- **Ledger runs not used** [FH ledger]: hrrn/lpm (-68%, folded into lever 3), HiCache +6.5% (lever 1b), a4w4 e2e null (2.4),
  P6D2 145k / P12D4 170.8k (lever 5), cp32k 150.8k (do-not-expect), pmr512 pair (differs in other flags). Follow-up: read the
  pending s9 runs (base, base2, hicr15 on v3168/v3055, hic200, hrrn-hicr15) and s8-p24d8-c2048/c2560 for uncached tok/request,
  host_hit and P rate, not only score.
- **Factor C analysis gaps**: router flag A/B for consistent_hashing (header already sent); working-set arithmetic (added 2.2);
  SWA-tail capacity and `swa_full_tokens_ratio`; per-request attribution knobs off (`enable_cache_report`,
  `log_schedule_decisions`, `enable_request_time_stats_logging`, `kv_events_config`); time-since-previous-turn vs miss; router
  :29000 never scraped; `enable_session_radix_cache` / `enable_streaming_session` not ruled in or out; whether queued requests'
  matched prefixes are lock-protected (inc_lock_ref timing).
- **Factor B levers**: 2-GPU P engine; MoE comm/overlap flags; eager prefill launch cost; Engram on CPU; DSPARK on P; host CPU
  on P/router nodes; overlap-schedule A/B (low priority).
- **Unread data**: ionic NIC counters (`resp_rx_dup_request` 536.6M, `req_tx_retry_excd_err` 18 on v3-136; diff 2118 vs 2317 vs
  D transfer failures 720/409); `s6-p16d8-c.hang1/.hang2`; s5-p16d8 vs s6 cmd/gauges diff; s6f*/s8f1 node spread (noise band);
  workload_distribution_summary.txt vs vLLM's; aiperf timeslices; second vLLM repro 1127T0351; vLLM router pick lines (SGLang
  has no equivalent - asymmetry).
- **Framing**: colocated gap (added to sec. 1); P queue not split into D-prealloc-blocked vs compute-waiting (Q11); page-size
  rounding (2.2); no noise band (added to sec. 4 header, still unmeasured); R14 qps not FH.
- **Rule hygiene**: L1 wrote `/tmp/l1_smx.txt`, and a C7 verifier wrote `/tmp/yihou_c7.py`, both outside the allowed directory;
  neither deleted - for the user to decide.

Definition flags carried in this file: SGLang cadence = log-line interval vs vLLM steplog step/interval; SGLang synthetic forward
vs vLLM serving trace (V5, not R14); R14 qps and per-request numbers not FH (V5 used as per-request comparator); gauges.txt covers
only the last ~26 min of the c1536 window.
