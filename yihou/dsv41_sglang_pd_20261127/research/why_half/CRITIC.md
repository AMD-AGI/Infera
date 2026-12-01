# CRITIC - completeness review of WHY_HALF.md and lenses L1-L8 (2026-11-29)

Scope: what is missing to answer "why SGLang PD at higher total concurrency reaches < 1/2 of vLLM PD". Tags as in WHY_HALF:
[FH] = I read the file/line named; [2H] = arithmetic or inference. Crusoe paths are relative to
`/shared_nfs/yihou/dsv41_vllm_pd_20261119/` and were read via `spur_remote.sh` on the login node.
Ordered by expected weight for the answer (factor C first, then B, then framing/hygiene).

## A. Existing data that contradicts or already answers something in WHY_HALF

- **Lever 3 (replace shortest-prefill-first) is no longer "unknown".** Ledger rows written after the lenses: `s9-v3055-hrrn-c768f`
  60,341.3 and `s9-v3138-lpm-c768f` 58,706.0 tok/s/GPU vs `s8f1-v3055-best-c768f` 185,335.3 (P4D4, c768, FAST 1230 s, single run
  each, different nodes) [FH `results/ledger.csv` rows 149-152]. Both alternatives are ~-68% [2H]. Do: fold into WHY_HALF sec. 4
  row 3 and Q5; the remaining open part is only an *aging* variant of SPF (bounded wait), not fcfs/lpm/hrrn.
- **HiCache on ROCm V4.1 works (L7 Q2 / lever 1c "unverified").** `s9-v3158b-hicr15-c768f` (`--enable-hierarchical-cache
  --hicache-ratio 1.5`, P4D4 c768 FAST) = 197,292.0 vs 185,335.3 best FAST (+6.5%, different nodes, n=1) [FH ledger row 151;
  flags from `runs/s9-v3158b-hicr15-c768f/p0/cmd.txt`]. More s9 runs (base, base2, hicr15 on v3168/v3055, hic200, hrrn-hicr15) and
  `s8-p24d8-c2048/c2560` were still running/without score at read time [FH `ls runs/`, point logs empty]. Do: when they finish,
  read P `uncached tok/request`, `host_hit`, and P rate from their `gauges.txt`/metrics, not only the score - the question is
  whether HiCache moves factor C, and by how much per % of hit.
- **a4w4 "5-6% slower" (L5 sec. 3.2, WHY_HALF 2.4 / "do not expect") is not what the e2e A/Bs show.** Same-node pairs: v3219 a8w4
  183,690.8 -> a4w4 176,342.1 (-4.0%); v3021 186,197.7 -> 187,875.3 (+0.9%); official s3v 196,113.9 vs s3r a4w4-tuned 195,322.9
  (-0.4%); s3y a4w4p 190,661.4 FAST [FH ledger]. L5's P rate per GPU fell while the v3021 score rose, so per-minute P rate in
  "saturated minutes" and score disagree on the same run [2H]. Do: state a4w4 as "null within node-to-node spread (+-4%)",
  not "-6%"; and note that L5's metric is a filtered-minute rate.
- **P:D ratio already has data points WHY_HALF does not use**: `s3p-v3215b-p6d2` 145,419.5 (single node, P6D2 ran, contrary to
  BASELINE.md:108 "P6D2 failed"); `s4x-p12d4` 170,837.0 on 16 GPUs c768; `s5-p16d8-c1536` 203,533.8 FAST [FH ledger rows].
  Do: add a P:D table (per GPU, same concurrency per GPU where possible) to sec. 4 row 5; P6D2 < P4D4 on one node contradicts a
  pure "P is the only bound" reading at that shape and needs its D gauges checked.
- **Chunk size has data**: `s3x-v3073-cp32k-c768f` 150,847.6 vs same-day FAST P4D4 ~175-185k [FH ledger]. Do: cite it in the
  chunk-size lever (larger chunk not a win as measured, n=1) instead of leaving chunk untested.
- **P max-running**: `s3q ... pmr512` 185,483.9 vs `s3r2` 175,109.6 (different config sets) [FH ledger]; consistent with L8's
  "row cap does not limit" only if the pair differs in nothing else. Do: say which flags differ before citing.

## B. Factor C (uncached tokens/request, 2.0-2.2x) - analysis gaps

- **The routing-key header is already sent; only the router policy ignores it.** SGLang client env has
  `AIPERF_HTTP_X_SMG_ROUTING_KEY_FROM_CORRELATION_ID=true` [FH `runs/s6-p16d8-c1536/bench/client_docker_cmd.txt`]; vLLM client has
  `AIPERF_HTTP_X_SESSION_ID_FROM_CORRELATION_ID=true` and the Infera router runs `session_affinity: Prefill`, TTL 3600 s,
  `kv_prefill_overlap_weight: 20.0` [FH `llying_repro/w/logs/pd1p1d-c640-r4-a4w4p-1124T1544/agentx-c640/runtime.env`, `.../router.log`
  line 1]. In the first 30,000 S15 records, multi-turn conversations (1,505, mean 19.4 turns) carry a mean of 2.89 distinct
  `x_correlation_id` values, 394 of them exactly one [FH python over `profile_export.jsonl` head, includes warmup]. So the key is
  near-per-conversation, and sglang_router `consistent_hashing` (which reads X-SMG-Routing-Key, vllm_pd_code.md:62) is a pure
  router-flag A/B. Do: (1) find what changes the correlation id inside a conversation (sub-agent branch? resume?) by reading
  aiperf agentx; (2) A/B `--prefill-policy consistent_hashing` (with `--dp-aware`) vs cache_aware on P4D4 c768 first, reading
  uncached tok/request; (3) note that consistent hashing has no load term - check P waiting spread.
- **No working-set / duplication arithmetic.** P full pool 82.5M tokens/rank x 16 = 1.32B tokens; live context at c1536 ~1536 x
  ~123.5k = ~190M tokens [2H on FH `max_total_num_tokens=82510336`, ISL mean 123,534 from `workload_distribution_summary.txt`].
  Pools are ~full (68M evictable per rank, L1) and evicting ~26k tok/s/rank, i.e. the GPU cache holds ~5-7x the live working set
  (upper bound: includes finished conversations) [2H]. vLLM holds 2 x 38.2M GPU + UMBP for ~704 x 129k = ~91M live [FH summary.log
  "KV tokens/rank: prefill 38,199,294"; 2H]. SGLang has ~14x vLLM's GPU P cache and still 2x worse f. Do: put this in WHY_HALF
  B/C; it argues against "capacity" and for "placement/duplication or SWA-tail loss" [2H]. Settle by counting distinct
  conversations served per P rank (needs per-rid log, below).
- **SWA-tail capacity not quantified, and its knob not named.** SWA pool 968,448 tokens/rank with `--swa-prefix-tails 2048` ->
  ~473 retained tails per rank if all were tails [2H]; `swa_full_tokens_ratio` = 0.8 (not explicitly set) [FH p0/server.log
  server_args]. Under bounded replay a prefix without its SWA tail is unusable, so a tail eviction turns a ~0-token request into
  a full recompute - the same shape as the 2.95% >100k-uncached tail (L1) [2H hypothesis]. Do: (1) code-read whether a missing
  tail forces full recompute or a partial match in the image's radix/SWA path; (2) A/B `--swa-full-tokens-ratio` (larger SWA share)
  and `--swa-prefix-tails` 4096; (3) look for a SWA-specific eviction counter (only `evicted_tokens_total` exists in
  `metrics_after_0.txt` [FH grep]).
- **Per-request attribution knobs exist but are off.** `enable_cache_report False`, `log_schedule_decisions False`,
  `enable_request_time_stats_logging False`, `log_requests False`, `kv_events_config None` [FH p0/server.log server_args line].
  With `--enable-cache-report` the client jsonl would carry cached tokens per request (today it has only `usage_prompt_tokens`
  [FH jsonl record]), enough to split misses by conversation/turn/time-since-last-turn without new server logging. Do: turn on
  cache-report + request-time-stats on the next run; also scrape router :29000 (L8 notes it was never scraped).
- **Time-since-previous-turn vs miss is not analysed.** Eviction predicts miss rate rising with the gap since the previous turn;
  misrouting predicts no dependence. The client jsonl already has `credit_issued_ns`/`request_end_ns` per turn [FH]; once cached
  tokens are available, bin miss by gap. Without cache-report, proxy: bin TTFT>60 s requests by gap (L8 4.2 binned by ISL/turn only).
- **Router load semantics vs balance override not quantified.** P worker load counts the whole decode stream (L8 [FH
  `pd_router.rs:1307-1309`]); with ~94 D-resident requests/D rank spread over 16 P tenants that adds ~47 per tenant [2H], against
  abs threshold 64 / rel 1.5. How often cache is overridden is unknown. Do: router metrics or a one-line log in the override
  branch; or set `--balance-abs-threshold` very high in an A/B.
- **SGLang session features unused and not discussed**: `enable_session_radix_cache False`, `enable_streaming_session False`,
  `radix_eviction_policy lru` [FH server_args]. Do: one code read each on whether they apply to PD prefill; list as lever or rule out.
- **Starvation-while-queued eviction**: L8 notes match is recomputed at each sort; whether a queued request's matched prefix is
  lock-protected is not stated. Do: code-read `schedule_policy.py` / radix `inc_lock_ref` timing for waiting requests.

## C. Factor B (per-P-GPU rate, 1.43x) - levers not considered

- **Prefill instance shape.** vLLM P is DP2 x TP1 with MoE-TP over 2 ranks (AG+RS) [FH via L5 K3, L6 header]; SGLang P is DPA4/EP4
  with gatherv of 4 x 16k = 64k tokens into every rank [FH L3 sec. 2.4]. Comm/mHC transport is the largest synthetic item
  (185.6 ms of 436-439, L6). A 2-GPU SGLang P engine (TP2 DPA2 EP2) halves the gathered buffer and also removes the 4-GPU
  granularity that blocks P:D re-splits (WHY_HALF row 5). Not in WHY_HALF. Do: synthetic first (L6 6b tool at 16k tok/rank,
  DPA2 vs DPA4), then a P8-as-4xTP2 engine A/B.
- **MoE comm backend / overlap flags all off and not evaluated**: `moe_a2a_backend none`, `enable_two_batch_overlap False`,
  `enable_single_batch_overlap False`, `enable_aiter_allreduce_fusion False`, `enable_fused_moe_sum_all_reduce False`,
  `enable_quant_communications False`, `boundary_reduction rs+rsv` [FH server_args]. Do: list which are supported for DSv4 on
  ROCm in 6be0d75 (code read), then synthetic A/B per flag on the comm/mHC component.
- **Prefill eager mode**: `cuda_graph_backend_prefill disabled` [FH]. CPU launch cost per 16k step unmeasured. Do: in the Q2 trace,
  measure GPU idle between kernels inside a forward, not only between forwards.
- **Engram placement**: `engram_config {'placement': 'cpu', 'replication': 'per_node'}` on P [FH server_args]. L5 estimates only
  bandwidth (0.38 GB/s) [2H]; latency/sync of a host gather inside the forward is not measured. Do: Q2 trace marker; check a GPU
  placement option exists.
- **DSPARK on P cost is [2H] "~0" (L5 K10)**. P runs `speculative_attention_mode prefill`, draft model path = target [FH server_args].
  Do: measure in Q2 trace; or A/B P without DSPARK if D can accept (L7 notes vLLM issue #69993: dspark must be set on P for KV
  group parity - check SGLang's equivalent).
- **Host CPU never measured on SGLang P/router nodes** (tokenizer manager with `tokenizer_worker_num 2`, fastokens; router
  inserting ~123k-token texts into its tree at 43 qps; scheduler `get_next_batch` 12-23%). vLLM repro has `host-monitor.txt`
  [FH ls]; SGLang runs have none [FH ls]. Do: `mpstat`/`pidstat` per process + py-spy dump on P scheduler, tokenizer, router.
- **Overlap scheduler**: ON (L3); no `--disable-overlap-schedule` A/B. Low priority; list it.

## D. Data sources not read by any lens

- `runs/s6-p16d8/nic_crsuse2-m2m-v3-{027,136}_{2118,2317}.txt`: ionic counters, e.g. v3-136 21:18 `req_rx_dup_response`
  55,973,627, `resp_rx_dup_request` 536,620,169, `req_rx_pkt_seq_err` 102,659, `req_tx_retry_excd_err` 18 [FH]. Do: diff
  2118 vs 2317 per node and relate retry-exceeded to the D transfer failures (720/409) and the session blacklist (L8 sec. 7).
- `runs/s6-p16d8-c.hang1/`, `.hang2/` (p3, d1) - relevant to the p3 freezes (L2). Do: read their s3.log/server.log tails.
- `runs/s5-p16d8*` (203.5k FAST c1536) as a differential reference for s6 (223.7k OFFICIAL): which flags changed s5->s6 and what
  that did to f and P rate. Do: diff `s5-p16d8/p0/cmd.txt` vs `s6-p16d8/p0/cmd.txt` and the two gauges.
- `runs/s6f*-…-best-c768f` (single-node FAST, three node families) and `s8f1-*`: per-node spread of the same config; needed to
  size what delta is real (WHY_HALF ranks levers without a noise band).
- `bench/workload_distribution_summary.txt` (S15 ISL median 92,115, p90 257,219, OSL mean 966) [FH] vs the vLLM equivalent: the
  served ISL distribution itself shifts when long sessions starve; compare both.
- `bench/aiperf_artifacts/profile_export_aiperf_timeslices.*` (time-sliced client metrics) - would answer Q10-like ramp
  questions on the client side for both stacks.
- `llying_repro/w/logs/pd1p1d-c640-r4-a4w4p-1127T0351/` (second vLLM repro on v3-070 with trace-p/trace-d, steplog, umbp.log) -
  not referenced; a second vLLM sample of P cadence and UMBP hit share.
- vLLM `.../1124T1544/router.log` pick lines (`cache_hits`, `picked ...#dpN`) allow counting session-affinity vs kv-aware picks
  [FH line format]; the SGLang side lacks the equivalent - an asymmetry to state.

## E. Framing / definition gaps

- **Colocated comparison is missing.** SGLang colocated TP4 DPA4 EP4 c256 = 249,096 (CI) / 250,044 (repro) > SGLang PD 223,695;
  vLLM colocated DEP8 c1024 515,633 (CI) ~= vLLM PD 503,150 [FH root CLAUDE.md, L7 sec. 0]. So the ~2x exists without PD [2H;
  shapes and sessions/GPU differ: 64 vs 128]. Do: add to sec. 1; it means single-node colocated A/Bs (cheaper) can carry the
  factor-B and factor-C work, and PD-specific items (transfer, prealloc) are second-order.
- **"P is the only bound" vs D prealloc**: P computes only after D preallocates (`optimistic_prefill_attempts 0`) [FH server_args];
  whether P `waiting` includes requests blocked on D bootstrap/prealloc is not separated in WHY_HALF. Do: split P queue into
  bootstrap-queue vs waiting-queue from gauges (both exist in the bottleneck-finder mapping).
- **f definition, page granularity**: SGLang `page_size 256` [FH server_args] -> up to 255 recomputed tokens per request (~1% of
  11.1k) [2H]; and whether `prefill_effective_tokens` counts bounded-replay tail rows (Q8). Do: settle Q8 before quoting 2.09x to
  three digits.
- **Noise band absent.** Lever effects are identities; measured FAST deltas between nodes reach +-4% (A above). Do: add a
  same-config spread line (s6f*/s8f1/s4a pairs) so later A/Bs are judged against it.
- **R14 vs V5 mix**: factor C uses R14 for the score and V5 for per-request counts (flagged); the R14 qps "~3.86 [task note]" in sec. 2.1
  equals V5's 3.86 [FH WHY_HALF table]; its source is not first-hand. Do: compute R14 qps from llying_latest.md / llying's logs.

## F. Rule hygiene

- L1 sec. 4 item 6 records a file written outside the allowed directory: `/tmp/l1_smx.txt` on this host [FH
  L1_accounting.md:179-180]. Not deleted (rules). Do: report to the user; leave deletion to them.
